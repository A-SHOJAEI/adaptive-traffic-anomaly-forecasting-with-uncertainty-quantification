#!/usr/bin/env python3
"""
Training script for adaptive traffic anomaly forecasting model.

This script handles the complete training pipeline including:
- Data loading and preprocessing
- Model initialization
- Training with MLflow tracking
- Model evaluation and saving

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/custom.yaml --resume checkpoints/latest.pt
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.data.loader import PEMSBayDataLoader
from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.models.model import AdaptiveTrafficModel
from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.training.trainer import TrafficModelTrainer
from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.utils.config import Config


def setup_logging(log_level: str = "INFO") -> None:
    """Setup logging configuration.

    Args:
        log_level: Logging level.
    """
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("training.log")
        ]
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Train adaptive traffic anomaly forecasting model"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to configuration file"
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/pems_bay",
        help="Directory containing PEMS-BAY data"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for models and results"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (cuda/cpu/auto)"
    )

    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (overrides config)"
    )

    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="MLflow experiment name (overrides config)"
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="MLflow run name"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run without training (for testing setup)"
    )

    return parser.parse_args()


def setup_device(device_arg: str) -> torch.device:
    """Setup training device.

    Args:
        device_arg: Device argument from command line.

    Returns:
        PyTorch device.
    """
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    logging.info(f"Using device: {device}")

    if device.type == "cuda":
        logging.info(f"GPU: {torch.cuda.get_device_name(device)}")
        logging.info(f"Memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.1f} GB")

    return device


def create_data_loaders(config: Config, data_dir: str) -> Tuple[DataLoader, DataLoader, DataLoader, PEMSBayDataLoader]:
    """Create data loaders for training, validation, and testing.

    Args:
        config: Configuration object.
        data_dir: Data directory path.

    Returns:
        Tuple of (train_loader, val_loader, test_loader, data_loader).
    """
    logging.info("Creating data loaders...")

    # Initialize data loader
    data_loader = PEMSBayDataLoader(
        data_dir=data_dir,
        sequence_length=config.data.sequence_length,
        prediction_horizon=config.data.prediction_horizon,
        batch_size=config.training.batch_size,
        num_workers=4,
        preprocessor_config={
            "normalization_method": config.data.normalization_method,
            "missing_value_threshold": config.data.missing_value_threshold,
            "distance_threshold": config.data.distance_threshold,
            "top_k_neighbors": config.data.top_k_neighbors
        }
    )

    # Prepare data
    data_loader.prepare_data(
        train_ratio=config.data.train_ratio,
        val_ratio=config.data.val_ratio,
        test_ratio=config.data.test_ratio,
        include_temporal_features=config.data.include_temporal_features,
        temporal_features=config.data.temporal_features
    )

    # Get data loaders
    train_loader, val_loader, test_loader = data_loader.get_dataloaders()

    # Log dataset information
    metadata = data_loader.metadata
    logging.info(f"Dataset loaded: {metadata['num_sensors']} sensors")
    logging.info(f"Train samples: {metadata['train_samples']}")
    logging.info(f"Validation samples: {metadata['val_samples']}")
    logging.info(f"Test samples: {metadata['test_samples']}")
    logging.info(f"Anomaly ratio: {metadata['anomaly_ratio']:.3f}")

    return train_loader, val_loader, test_loader, data_loader


def create_model(config: Config, metadata: dict) -> AdaptiveTrafficModel:
    """Create and initialize the model.

    Args:
        config: Configuration object.
        metadata: Dataset metadata.

    Returns:
        Initialized model.
    """
    logging.info("Creating model...")

    model = AdaptiveTrafficModel(
        num_sensors=metadata['num_sensors'],
        sequence_length=config.data.sequence_length,
        prediction_horizon=config.data.prediction_horizon,
        input_dim=1,  # Traffic speed
        temporal_feature_dim=metadata['num_temporal_features'],
        hidden_dim=config.model.hidden_dim,
        num_layers=config.model.num_layers,
        num_heads=config.model.num_heads,
        dropout=config.model.dropout,
        graph_conv_type=config.model.graph_conv_type,
        temporal_encoder_type=config.model.temporal_encoder_type,
        activation=config.model.activation,
        use_residual=config.model.use_residual,
        use_layer_norm=config.model.use_layer_norm,
        forecasting_head_dim=config.model.forecasting_head_dim,
        anomaly_head_dim=config.model.anomaly_head_dim,
        conformal_alpha=config.model.conformal_alpha,
        ensemble_size=config.model.ensemble_size
    )

    logging.info(f"Model created with {model.count_parameters()} parameters")
    return model


def main():
    """Main training function."""
    args = parse_args()
    setup_logging(args.log_level)

    logging.info("Starting adaptive traffic anomaly forecasting training...")
    logging.info(f"Arguments: {vars(args)}")

    try:
        # Load configuration
        config = Config.from_yaml(args.config)

        # Validate configuration
        config.validate()

        # Override configuration with command line arguments
        if args.seed is not None:
            config.training.seed = args.seed
        if args.experiment_name is not None:
            config.experiment.experiment_name = args.experiment_name
        if args.run_name is not None:
            config.experiment.run_name = args.run_name

        # Validate configuration
        config.validate()
        config.set_seed()

        # Setup device
        device = setup_device(args.device)

        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create data loaders
        train_loader, val_loader, test_loader, data_loader = create_data_loaders(
            config, args.data_dir
        )

        if args.dry_run:
            logging.info("Dry run completed successfully")
            return

        # Create model
        model = create_model(config, data_loader.metadata)

        # Create trainer
        trainer = TrafficModelTrainer(
            model=model,
            config=config,
            device=device,
            experiment_name=config.experiment.experiment_name
        )

        # Resume from checkpoint if specified
        if args.resume:
            logging.info(f"Resuming from checkpoint: {args.resume}")
            trainer.load_checkpoint(args.resume)

        # Train model
        start_time = time.time()
        training_history = trainer.train(train_loader, val_loader)
        training_time = time.time() - start_time

        logging.info(f"Training completed in {training_time:.2f} seconds")

        # Evaluate on test set
        logging.info("Evaluating on test set...")
        test_metrics = trainer.evaluate(test_loader)

        # Save final model
        final_model_path = output_dir / "final_model.pt"
        trainer.save_model(str(final_model_path))

        # Save configuration
        config_save_path = output_dir / "config.yaml"
        config.save_yaml(str(config_save_path))

        # Save test results
        import json
        results_path = output_dir / "test_results.json"
        with open(results_path, 'w') as f:
            json.dump(test_metrics, f, indent=2)

        # Print summary
        logging.info("=== Training Summary ===")
        logging.info(f"Final model saved to: {final_model_path}")
        logging.info(f"Configuration saved to: {config_save_path}")
        logging.info(f"Test results saved to: {results_path}")
        logging.info(f"Total training time: {training_time:.2f} seconds")

        # Print target metrics
        from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.evaluation.metrics import TrafficMetrics
        metrics_calculator = TrafficMetrics()
        target_metrics = metrics_calculator.compute_target_metrics(test_metrics)

        logging.info("=== Target Metrics Achievement ===")
        target_goals = {
            'mae': 1.8,
            'mape': 0.04,
            'anomaly_f1': 0.85,
            'coverage_90': 0.9,
            'interval_width': 12.0,
            'early_detection_minutes': 15
        }

        for metric, goal in target_goals.items():
            if metric in target_metrics:
                achieved = target_metrics[metric]
                status = "✓" if (
                    (metric in ['mae', 'mape', 'interval_width', 'early_detection_minutes'] and achieved <= goal) or
                    (metric in ['anomaly_f1', 'coverage_90'] and achieved >= goal)
                ) else "✗"
                logging.info(f"{metric}: {achieved:.4f} (goal: {goal}) {status}")

    except Exception as e:
        logging.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()