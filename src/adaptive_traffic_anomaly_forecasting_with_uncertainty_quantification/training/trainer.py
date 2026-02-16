"""
Training pipeline for adaptive traffic anomaly forecasting with MLflow integration.
"""

import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..models.model import AdaptiveTrafficModel
from ..evaluation.metrics import TrafficMetrics
from ..utils.config import Config

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping utility to prevent overfitting."""

    def __init__(
        self,
        patience: int = 7,
        min_delta: float = 0.0,
        restore_best_weights: bool = True
    ):
        """Initialize early stopping.

        Args:
            patience: Number of epochs to wait before stopping.
            min_delta: Minimum change to qualify as improvement.
            restore_best_weights: Whether to restore best weights.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights

        self.best_loss = float('inf')
        self.counter = 0
        self.best_weights = None
        self.early_stop = False

    def __call__(
        self,
        val_loss: float,
        model: nn.Module
    ) -> bool:
        """Check if training should stop early.

        Args:
            val_loss: Validation loss.
            model: Model to potentially save weights from.

        Returns:
            True if training should stop.
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.early_stop = True
            if self.restore_best_weights and self.best_weights is not None:
                model.load_state_dict(self.best_weights)
                logger.info("Restored best model weights")

        return self.early_stop


class ModelCheckpoint:
    """Model checkpoint utility for saving best models."""

    def __init__(
        self,
        filepath: str,
        monitor: str = 'val_loss',
        mode: str = 'min',
        save_best_only: bool = True,
        save_weights_only: bool = False
    ):
        """Initialize model checkpoint.

        Args:
            filepath: Path to save model.
            monitor: Metric to monitor.
            mode: 'min' or 'max' for the monitored metric.
            save_best_only: Whether to only save best models.
            save_weights_only: Whether to save only model weights.
        """
        self.filepath = Path(filepath)
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.save_weights_only = save_weights_only

        self.best_score = float('inf') if mode == 'min' else float('-inf')
        self.filepath.parent.mkdir(parents=True, exist_ok=True)

    def __call__(
        self,
        metrics: Dict[str, float],
        model: nn.Module,
        optimizer: optim.Optimizer,
        epoch: int
    ) -> bool:
        """Save model if conditions are met.

        Args:
            metrics: Dictionary of metrics.
            model: Model to save.
            optimizer: Optimizer to save.
            epoch: Current epoch.

        Returns:
            True if model was saved.
        """
        current_score = metrics.get(self.monitor, None)
        if current_score is None:
            logger.warning(f"Metric {self.monitor} not found in metrics")
            return False

        is_best = False
        if self.mode == 'min' and current_score < self.best_score:
            self.best_score = current_score
            is_best = True
        elif self.mode == 'max' and current_score > self.best_score:
            self.best_score = current_score
            is_best = True

        if not self.save_best_only or is_best:
            save_dict = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics,
                'best_score': self.best_score
            }

            if not self.save_weights_only:
                save_dict['model'] = model

            torch.save(save_dict, self.filepath)
            logger.info(f"Saved {'best ' if is_best else ''}model to {self.filepath}")
            return True

        return False


class TrafficModelTrainer:
    """Comprehensive trainer for adaptive traffic anomaly forecasting model."""

    def __init__(
        self,
        model: AdaptiveTrafficModel,
        config: Config,
        device: Optional[torch.device] = None,
        experiment_name: str = "adaptive_traffic_forecasting"
    ):
        """Initialize the trainer.

        Args:
            model: The adaptive traffic model to train.
            config: Configuration object.
            device: Device to use for training.
            experiment_name: MLflow experiment name.
        """
        self.model = model
        self.config = config
        self.device = device if device else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )

        # Move model to device
        self.model = self.model.to(self.device)

        # Initialize optimizer
        self.optimizer = self._setup_optimizer()

        # Initialize scheduler
        self.scheduler = self._setup_scheduler()

        # Initialize evaluation metrics
        self.metrics_calculator = TrafficMetrics()

        # Initialize early stopping and checkpointing
        self.early_stopping = EarlyStopping(
            patience=config.training.patience,
            min_delta=config.training.min_delta,
            restore_best_weights=True
        )

        self.model_checkpoint = ModelCheckpoint(
            filepath="checkpoints/best_model.pt",
            monitor="val_loss",
            mode="min",
            save_best_only=True
        )

        # MLflow setup
        self.experiment_name = experiment_name
        self._setup_mlflow()

        # Training state
        self.current_epoch = 0
        self.training_history = []

        logger.info(f"Trainer initialized on device: {self.device}")
        logger.info(f"Model has {self.model.count_parameters()} parameters")

    def _setup_optimizer(self) -> optim.Optimizer:
        """Setup optimizer based on configuration.

        Returns:
            Configured optimizer.
        """
        optimizer_name = self.config.training.optimizer.lower()

        if optimizer_name == "adamw":
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay
            )
        elif optimizer_name == "adam":
            optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                weight_decay=self.config.training.weight_decay
            )
        elif optimizer_name == "sgd":
            optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.config.training.learning_rate,
                momentum=0.9,
                weight_decay=self.config.training.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")

        logger.info(f"Initialized {optimizer_name} optimizer")
        return optimizer

    def _setup_scheduler(self) -> Optional[lr_scheduler._LRScheduler]:
        """Setup learning rate scheduler.

        Returns:
            Configured scheduler or None.
        """
        scheduler_name = self.config.training.scheduler.lower()

        if scheduler_name == "cosine":
            scheduler = lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.training.num_epochs,
                eta_min=self.config.training.learning_rate * 0.01
            )
        elif scheduler_name == "cosine_warmup":
            scheduler = lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=self.config.training.warmup_epochs,
                eta_min=self.config.training.learning_rate * 0.01
            )
        elif scheduler_name == "step":
            scheduler = lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.training.num_epochs // 3,
                gamma=0.1
            )
        elif scheduler_name == "plateau":
            scheduler = lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=self.config.training.patience // 2
            )
        elif scheduler_name == "none":
            scheduler = None
        else:
            raise ValueError(f"Unknown scheduler: {scheduler_name}")

        if scheduler:
            logger.info(f"Initialized {scheduler_name} scheduler")
        return scheduler

    def _setup_mlflow(self) -> None:
        """Setup MLflow experiment tracking."""
        try:
            mlflow.set_experiment(self.experiment_name)
            logger.info(f"MLflow experiment set: {self.experiment_name}")
        except Exception as e:
            logger.warning(f"MLflow setup failed: {e}")

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train for one epoch.

        Args:
            train_loader: Training data loader.

        Returns:
            Dictionary with training metrics.
        """
        self.model.train()
        epoch_losses = []
        epoch_metrics = {
            "forecasting": [],
            "anomaly": [],
            "uncertainty": [],
            "total": []
        }

        pbar = tqdm(train_loader, desc=f"Training Epoch {self.current_epoch}")

        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            x = batch['x'].to(self.device)
            y = batch['y'].to(self.device)
            anomaly_labels = batch['anomaly_labels'].to(self.device)
            # edge_index and edge_weights are the same for all samples; take first
            edge_index = batch['edge_index'][0].to(self.device)
            edge_weights = batch['edge_weights'][0].to(self.device)

            # Get temporal features if available
            temporal_features = batch.get('temporal_features')
            if temporal_features is not None:
                temporal_features = temporal_features.to(self.device)

            # Forward pass
            predictions = self.model(
                x, edge_index, edge_weights, temporal_features
            )

            # Prepare targets
            targets = {
                "forecasting": y,
                "anomaly": anomaly_labels
            }

            # Compute loss
            loss, loss_components = self.model.compute_loss(predictions, targets)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            if self.config.training.gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.gradient_clip_norm
                )

            self.optimizer.step()

            # Update metrics
            epoch_losses.append(loss.item())
            for key, value in loss_components.items():
                if key in epoch_metrics:
                    epoch_metrics[key].append(value.item())

            # Update progress bar
            if batch_idx % self.config.experiment.log_every_n_steps == 0:
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "lr": f"{self.optimizer.param_groups[0]['lr']:.6f}"
                })

        # Calculate epoch averages
        train_metrics = {
            "train_loss": np.mean(epoch_losses),
            "train_forecasting_loss": np.mean(epoch_metrics["forecasting"]) if epoch_metrics["forecasting"] else 0.0,
            "train_anomaly_loss": np.mean(epoch_metrics["anomaly"]) if epoch_metrics["anomaly"] else 0.0,
            "train_uncertainty_loss": np.mean(epoch_metrics["uncertainty"]) if epoch_metrics["uncertainty"] else 0.0,
            "learning_rate": self.optimizer.param_groups[0]['lr']
        }

        return train_metrics

    def validate_epoch(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate for one epoch.

        Args:
            val_loader: Validation data loader.

        Returns:
            Dictionary with validation metrics.
        """
        self.model.eval()
        epoch_losses = []
        epoch_metrics = {
            "forecasting": [],
            "anomaly": [],
            "uncertainty": [],
            "total": []
        }

        # For comprehensive evaluation
        all_forecasting_true = []
        all_forecasting_pred = []
        all_anomaly_true = []
        all_anomaly_pred = []
        all_anomaly_scores = []
        all_lower_bounds = []
        all_upper_bounds = []

        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f"Validation Epoch {self.current_epoch}")

            for batch in pbar:
                # Move batch to device
                x = batch['x'].to(self.device)
                y = batch['y'].to(self.device)
                anomaly_labels = batch['anomaly_labels'].to(self.device)
                # edge_index and edge_weights are the same for all samples; take first
                edge_index = batch['edge_index'][0].to(self.device)
                edge_weights = batch['edge_weights'][0].to(self.device)

                # Get temporal features if available
                temporal_features = batch.get('temporal_features')
                if temporal_features is not None:
                    temporal_features = temporal_features.to(self.device)

                # Forward pass
                predictions = self.model(
                    x, edge_index, edge_weights, temporal_features
                )

                # Prepare targets
                targets = {
                    "forecasting": y,
                    "anomaly": anomaly_labels
                }

                # Compute loss
                loss, loss_components = self.model.compute_loss(predictions, targets)

                # Update metrics
                epoch_losses.append(loss.item())
                for key, value in loss_components.items():
                    if key in epoch_metrics:
                        epoch_metrics[key].append(value.item())

                # Collect predictions for comprehensive evaluation
                all_forecasting_true.append(y.cpu().numpy())
                all_forecasting_pred.append(predictions["forecasting"].cpu().numpy())
                all_anomaly_true.append(anomaly_labels.cpu().numpy())

                # Convert anomaly predictions to probabilities
                anomaly_probs = torch.sigmoid(predictions["anomaly"])
                all_anomaly_pred.append((anomaly_probs > 0.5).float().cpu().numpy())
                all_anomaly_scores.append(anomaly_probs.cpu().numpy())

                all_lower_bounds.append(predictions["lower_bounds"].cpu().numpy())
                all_upper_bounds.append(predictions["upper_bounds"].cpu().numpy())

        # Concatenate all predictions
        all_forecasting_true = np.concatenate(all_forecasting_true, axis=0)
        all_forecasting_pred = np.concatenate(all_forecasting_pred, axis=0)
        all_anomaly_true = np.concatenate(all_anomaly_true, axis=0)
        all_anomaly_pred = np.concatenate(all_anomaly_pred, axis=0)
        all_anomaly_scores = np.concatenate(all_anomaly_scores, axis=0)
        all_lower_bounds = np.concatenate(all_lower_bounds, axis=0)
        all_upper_bounds = np.concatenate(all_upper_bounds, axis=0)

        # Flatten for evaluation
        forecasting_true_flat = all_forecasting_true.flatten()
        forecasting_pred_flat = all_forecasting_pred.flatten()
        anomaly_true_flat = all_anomaly_true.flatten()
        anomaly_pred_flat = all_anomaly_pred.flatten()
        anomaly_scores_flat = all_anomaly_scores.flatten()
        lower_bounds_flat = all_lower_bounds.flatten()
        upper_bounds_flat = all_upper_bounds.flatten()

        # Comprehensive evaluation
        comprehensive_metrics = self.metrics_calculator.evaluate_comprehensive(
            forecasting_true_flat,
            forecasting_pred_flat,
            anomaly_true_flat,
            anomaly_pred_flat,
            lower_bounds_flat,
            upper_bounds_flat,
            anomaly_scores_flat,
            confidence_levels=self.config.evaluation.confidence_levels,
            detection_horizons=self.config.evaluation.early_detection_horizons
        )

        # Basic validation metrics
        val_metrics = {
            "val_loss": np.mean(epoch_losses),
            "val_forecasting_loss": np.mean(epoch_metrics["forecasting"]) if epoch_metrics["forecasting"] else 0.0,
            "val_anomaly_loss": np.mean(epoch_metrics["anomaly"]) if epoch_metrics["anomaly"] else 0.0,
            "val_uncertainty_loss": np.mean(epoch_metrics["uncertainty"]) if epoch_metrics["uncertainty"] else 0.0
        }

        # Add comprehensive metrics
        for key, value in comprehensive_metrics.items():
            val_metrics[f"val_{key}"] = value

        return val_metrics

    def calibrate_uncertainty(self, val_loader: DataLoader) -> None:
        """Calibrate uncertainty quantification on validation set.

        Args:
            val_loader: Validation data loader for calibration.
        """
        self.model.eval()
        uncertainty_scores = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Calibrating uncertainty"):
                # Move batch to device
                x = batch['x'].to(self.device)
                edge_index = batch['edge_index'][0].to(self.device)
                edge_weights = batch['edge_weights'][0].to(self.device)

                # Get temporal features if available
                temporal_features = batch.get('temporal_features')
                if temporal_features is not None:
                    temporal_features = temporal_features.to(self.device)

                # Forward pass
                predictions = self.model(
                    x, edge_index, edge_weights, temporal_features
                )

                # Collect uncertainty scores
                uncertainty_scores.append(predictions["uncertainty"].cpu())

        # Concatenate and calibrate
        all_scores = torch.cat(uncertainty_scores, dim=0)
        self.model.conformal_predictor.calibrate(all_scores)

        logger.info("Uncertainty quantification calibrated")

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: Optional[int] = None
    ) -> Dict[str, List[float]]:
        """Train the model.

        Args:
            train_loader: Training data loader.
            val_loader: Validation data loader.
            num_epochs: Number of epochs (uses config if not provided).

        Returns:
            Training history dictionary.
        """
        if num_epochs is None:
            num_epochs = self.config.training.num_epochs

        logger.info(f"Starting training for {num_epochs} epochs")

        # Start MLflow run
        with mlflow.start_run(run_name=self.config.experiment.run_name):
            # Log configuration
            mlflow.log_params({
                "num_epochs": num_epochs,
                "batch_size": self.config.training.batch_size,
                "learning_rate": self.config.training.learning_rate,
                "hidden_dim": self.config.model.hidden_dim,
                "num_layers": self.config.model.num_layers,
                "optimizer": self.config.training.optimizer,
                "scheduler": self.config.training.scheduler
            })

            best_val_loss = float('inf')
            training_start_time = time.time()

            for epoch in range(num_epochs):
                self.current_epoch = epoch
                epoch_start_time = time.time()

                # Training phase
                train_metrics = self.train_epoch(train_loader)

                # Validation phase
                val_metrics = self.validate_epoch(val_loader)

                # Combine metrics
                epoch_metrics = {**train_metrics, **val_metrics}

                # Learning rate scheduling
                if self.scheduler:
                    if isinstance(self.scheduler, lr_scheduler.ReduceLROnPlateau):
                        self.scheduler.step(val_metrics["val_loss"])
                    else:
                        self.scheduler.step()

                # Model checkpointing
                self.model_checkpoint(
                    epoch_metrics, self.model, self.optimizer, epoch
                )

                # Early stopping
                if self.early_stopping(val_metrics["val_loss"], self.model):
                    logger.info(f"Early stopping at epoch {epoch}")
                    break

                # Update best validation loss
                if val_metrics["val_loss"] < best_val_loss:
                    best_val_loss = val_metrics["val_loss"]

                # Log metrics
                epoch_time = time.time() - epoch_start_time
                self.training_history.append(epoch_metrics)

                # MLflow logging - filter out NaN values
                clean_metrics = {k: v for k, v in epoch_metrics.items()
                                if isinstance(v, (int, float)) and not np.isnan(v)}
                try:
                    mlflow.log_metrics(clean_metrics, step=epoch)
                except Exception as e:
                    logger.warning(f"Failed to log metrics to MLflow: {e}")

                # Log epoch summary
                logger.info(
                    f"Epoch {epoch + 1}/{num_epochs} - "
                    f"Train Loss: {train_metrics['train_loss']:.4f}, "
                    f"Val Loss: {val_metrics['val_loss']:.4f}, "
                    f"Time: {epoch_time:.2f}s"
                )

                # Log target metrics if available
                if epoch % 10 == 0:  # Log every 10 epochs
                    target_metrics = self.metrics_calculator.compute_target_metrics(epoch_metrics)
                    if target_metrics:
                        logger.info("Target Metrics:")
                        for key, value in target_metrics.items():
                            logger.info(f"  {key}: {value:.4f}")

            # Calibrate uncertainty on validation set
            logger.info("Calibrating uncertainty quantification...")
            self.calibrate_uncertainty(val_loader)

            # Final model save
            final_model_path = "models/final_model.pt"
            os.makedirs(os.path.dirname(final_model_path), exist_ok=True)
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'config': self.config,
                'training_history': self.training_history,
                'best_val_loss': best_val_loss
            }, final_model_path)

            # Log model to MLflow
            try:
                mlflow.pytorch.log_model(
                    self.model,
                    "model"
                )
            except Exception as e:
                logger.warning(f"Failed to log model to MLflow: {e}")

            training_time = time.time() - training_start_time
            logger.info(f"Training completed in {training_time:.2f} seconds")

            return self.training_history

    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """Evaluate the model on test set.

        Args:
            test_loader: Test data loader.

        Returns:
            Dictionary with test metrics.
        """
        self.model.eval()

        # Collect all predictions and targets
        all_forecasting_true = []
        all_forecasting_pred = []
        all_anomaly_true = []
        all_anomaly_pred = []
        all_anomaly_scores = []
        all_lower_bounds = []
        all_upper_bounds = []

        with torch.no_grad():
            pbar = tqdm(test_loader, desc="Testing")

            for batch in pbar:
                # Move batch to device
                x = batch['x'].to(self.device)
                y = batch['y'].to(self.device)
                anomaly_labels = batch['anomaly_labels'].to(self.device)
                # edge_index and edge_weights are the same for all samples; take first
                edge_index = batch['edge_index'][0].to(self.device)
                edge_weights = batch['edge_weights'][0].to(self.device)

                # Get temporal features if available
                temporal_features = batch.get('temporal_features')
                if temporal_features is not None:
                    temporal_features = temporal_features.to(self.device)

                # Forward pass
                predictions = self.model(
                    x, edge_index, edge_weights, temporal_features
                )

                # Collect predictions
                all_forecasting_true.append(y.cpu().numpy())
                all_forecasting_pred.append(predictions["forecasting"].cpu().numpy())
                all_anomaly_true.append(anomaly_labels.cpu().numpy())

                # Convert anomaly predictions to probabilities
                anomaly_probs = torch.sigmoid(predictions["anomaly"])
                all_anomaly_pred.append((anomaly_probs > 0.5).float().cpu().numpy())
                all_anomaly_scores.append(anomaly_probs.cpu().numpy())

                all_lower_bounds.append(predictions["lower_bounds"].cpu().numpy())
                all_upper_bounds.append(predictions["upper_bounds"].cpu().numpy())

        # Concatenate all predictions
        all_forecasting_true = np.concatenate(all_forecasting_true, axis=0)
        all_forecasting_pred = np.concatenate(all_forecasting_pred, axis=0)
        all_anomaly_true = np.concatenate(all_anomaly_true, axis=0)
        all_anomaly_pred = np.concatenate(all_anomaly_pred, axis=0)
        all_anomaly_scores = np.concatenate(all_anomaly_scores, axis=0)
        all_lower_bounds = np.concatenate(all_lower_bounds, axis=0)
        all_upper_bounds = np.concatenate(all_upper_bounds, axis=0)

        # Flatten for evaluation
        forecasting_true_flat = all_forecasting_true.flatten()
        forecasting_pred_flat = all_forecasting_pred.flatten()
        anomaly_true_flat = all_anomaly_true.flatten()
        anomaly_pred_flat = all_anomaly_pred.flatten()
        anomaly_scores_flat = all_anomaly_scores.flatten()
        lower_bounds_flat = all_lower_bounds.flatten()
        upper_bounds_flat = all_upper_bounds.flatten()

        # Comprehensive evaluation
        test_metrics = self.metrics_calculator.evaluate_comprehensive(
            forecasting_true_flat,
            forecasting_pred_flat,
            anomaly_true_flat,
            anomaly_pred_flat,
            lower_bounds_flat,
            upper_bounds_flat,
            anomaly_scores_flat,
            confidence_levels=self.config.evaluation.confidence_levels,
            detection_horizons=self.config.evaluation.early_detection_horizons
        )

        # Log metrics
        self.metrics_calculator.log_metrics(test_metrics)

        # Get target metrics
        target_metrics = self.metrics_calculator.compute_target_metrics(test_metrics)
        logger.info("=== Final Target Metrics ===")
        for key, value in target_metrics.items():
            logger.info(f"{key}: {value:.4f}")

        return test_metrics

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if 'training_history' in checkpoint:
            self.training_history = checkpoint['training_history']

        logger.info(f"Loaded checkpoint from {checkpoint_path}")

    def save_model(self, filepath: str) -> None:
        """Save model to file.

        Args:
            filepath: Path to save model.
        """
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'training_history': self.training_history
        }

        torch.save(save_dict, filepath)
        logger.info(f"Saved model to {filepath}")