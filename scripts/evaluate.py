#!/usr/bin/env python3
"""
Evaluation script for adaptive traffic anomaly forecasting model.

This script handles comprehensive model evaluation including:
- Model loading from checkpoints
- Test set evaluation
- Detailed metrics calculation
- Visualization generation
- Results comparison

Usage:
    python scripts/evaluate.py --model models/final_model.pt --data-dir data/pems_bay
    python scripts/evaluate.py --model models/best_model.pt --config configs/default.yaml --output-dir results
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch.utils.data import DataLoader

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.data.loader import PEMSBayDataLoader
from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.models.model import AdaptiveTrafficModel
from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.evaluation.metrics import TrafficMetrics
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
            logging.FileHandler("evaluation.log")
        ]
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate adaptive traffic anomaly forecasting model"
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to trained model file"
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to configuration file (if not saved in model)"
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
        default="evaluation_results",
        help="Output directory for evaluation results"
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (cuda/cpu/auto)"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for evaluation (overrides config)"
    )

    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save detailed predictions for analysis"
    )

    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate visualization plots"
    )

    parser.add_argument(
        "--compare-baselines",
        action="store_true",
        help="Compare with baseline models"
    )

    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )

    return parser.parse_args()


def load_model_and_config(model_path: str, config_path: Optional[str] = None) -> Tuple[AdaptiveTrafficModel, Config]:
    """Load model and configuration.

    Args:
        model_path: Path to model file.
        config_path: Optional path to config file.

    Returns:
        Tuple of (model, config).
    """
    logging.info(f"Loading model from: {model_path}")

    checkpoint = torch.load(model_path, map_location='cpu')

    # Load configuration
    if config_path:
        config = Config.from_yaml(config_path)
    elif 'config' in checkpoint:
        config = checkpoint['config']
    else:
        raise ValueError("No configuration found. Please provide --config argument.")

    # Validate configuration
    config.validate()

    # Extract model architecture parameters from config
    model_config = {
        'num_sensors': 325,  # Will be updated from data metadata
        'sequence_length': config.data.sequence_length,
        'prediction_horizon': config.data.prediction_horizon,
        'input_dim': 1,
        'temporal_feature_dim': 0,  # Will be updated from data metadata
        'hidden_dim': config.model.hidden_dim,
        'num_layers': config.model.num_layers,
        'num_heads': config.model.num_heads,
        'dropout': config.model.dropout,
        'graph_conv_type': config.model.graph_conv_type,
        'temporal_encoder_type': config.model.temporal_encoder_type,
        'activation': config.model.activation,
        'use_residual': config.model.use_residual,
        'use_layer_norm': config.model.use_layer_norm,
        'forecasting_head_dim': config.model.forecasting_head_dim,
        'anomaly_head_dim': config.model.anomaly_head_dim,
        'conformal_alpha': config.model.conformal_alpha,
        'ensemble_size': config.model.ensemble_size
    }

    # Create model (will be updated with correct dimensions later)
    model = AdaptiveTrafficModel(**model_config)

    # Load state dict
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    logging.info(f"Model loaded with {model.count_parameters()} parameters")
    return model, config


def evaluate_model(
    model: AdaptiveTrafficModel,
    test_loader: DataLoader,
    device: torch.device,
    save_predictions: bool = False
) -> Tuple[Dict[str, float], Optional[Dict[str, np.ndarray]]]:
    """Evaluate model on test set.

    Args:
        model: Trained model.
        test_loader: Test data loader.
        device: Device to use.
        save_predictions: Whether to save detailed predictions.

    Returns:
        Tuple of (metrics, predictions).
    """
    logging.info("Starting model evaluation...")
    model.eval()
    model = model.to(device)

    # Collect all predictions and targets
    all_forecasting_true = []
    all_forecasting_pred = []
    all_anomaly_true = []
    all_anomaly_pred = []
    all_anomaly_scores = []
    all_lower_bounds = []
    all_upper_bounds = []
    all_uncertainties = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            if batch_idx % 100 == 0:
                logging.info(f"Processing batch {batch_idx + 1}/{len(test_loader)}")

            # Move batch to device
            x = batch['x'].to(device)
            y = batch['y'].to(device)
            anomaly_labels = batch['anomaly_labels'].to(device)
            edge_index = batch['edge_index'].to(device)
            edge_weights = batch['edge_weights'].to(device)

            # Get temporal features if available
            temporal_features = batch.get('temporal_features')
            if temporal_features is not None:
                temporal_features = temporal_features.to(device)

            # Forward pass
            predictions = model(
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
            all_uncertainties.append(predictions["uncertainty"].cpu().numpy())

    # Concatenate all predictions
    predictions_dict = {
        "forecasting_true": np.concatenate(all_forecasting_true, axis=0),
        "forecasting_pred": np.concatenate(all_forecasting_pred, axis=0),
        "anomaly_true": np.concatenate(all_anomaly_true, axis=0),
        "anomaly_pred": np.concatenate(all_anomaly_pred, axis=0),
        "anomaly_scores": np.concatenate(all_anomaly_scores, axis=0),
        "lower_bounds": np.concatenate(all_lower_bounds, axis=0),
        "upper_bounds": np.concatenate(all_upper_bounds, axis=0),
        "uncertainty": np.concatenate(all_uncertainties, axis=0)
    }

    # Flatten arrays for evaluation
    forecasting_true_flat = predictions_dict["forecasting_true"].flatten()
    forecasting_pred_flat = predictions_dict["forecasting_pred"].flatten()
    anomaly_true_flat = predictions_dict["anomaly_true"].flatten()
    anomaly_pred_flat = predictions_dict["anomaly_pred"].flatten()
    anomaly_scores_flat = predictions_dict["anomaly_scores"].flatten()
    lower_bounds_flat = predictions_dict["lower_bounds"].flatten()
    upper_bounds_flat = predictions_dict["upper_bounds"].flatten()

    # Calculate comprehensive metrics
    metrics_calculator = TrafficMetrics()
    metrics = metrics_calculator.evaluate_comprehensive(
        forecasting_true_flat,
        forecasting_pred_flat,
        anomaly_true_flat,
        anomaly_pred_flat,
        lower_bounds_flat,
        upper_bounds_flat,
        anomaly_scores_flat,
        confidence_levels=[0.8, 0.9, 0.95],
        detection_horizons=[1, 5, 10, 15, 30]
    )

    logging.info("Model evaluation completed")

    return metrics, predictions_dict if save_predictions else None


def create_visualizations(
    predictions: Dict[str, np.ndarray],
    metrics: Dict[str, float],
    output_dir: Path
) -> None:
    """Create visualization plots.

    Args:
        predictions: Dictionary of predictions and targets.
        metrics: Evaluation metrics.
        output_dir: Output directory.
    """
    logging.info("Creating visualizations...")

    # Set style
    plt.style.use('seaborn-v0_8')
    sns.set_palette("husl")

    # Create visualizations directory
    viz_dir = output_dir / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)

    # 1. Forecasting performance scatter plot
    plt.figure(figsize=(10, 8))

    # Sample data for visualization (use subset for performance)
    sample_size = min(10000, len(predictions["forecasting_true"].flatten()))
    indices = np.random.choice(
        len(predictions["forecasting_true"].flatten()),
        sample_size,
        replace=False
    )

    true_sample = predictions["forecasting_true"].flatten()[indices]
    pred_sample = predictions["forecasting_pred"].flatten()[indices]

    plt.scatter(true_sample, pred_sample, alpha=0.5, s=1)
    plt.plot([true_sample.min(), true_sample.max()],
             [true_sample.min(), true_sample.max()], 'r--', lw=2)
    plt.xlabel('True Values')
    plt.ylabel('Predicted Values')
    plt.title('Forecasting Performance')
    plt.grid(True, alpha=0.3)

    # Add metrics text
    mae = metrics.get('forecasting_mae', 0)
    mape = metrics.get('forecasting_mape', 0)
    r2 = metrics.get('forecasting_r2', 0)
    plt.text(0.05, 0.95, f'MAE: {mae:.3f}\nMAPE: {mape:.3f}\nR²: {r2:.3f}',
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(viz_dir / "forecasting_scatter.png", dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Uncertainty quantification plot
    plt.figure(figsize=(12, 6))

    # Take a time series segment for visualization
    segment_length = 500
    start_idx = np.random.randint(0, len(predictions["forecasting_true"].flatten()) - segment_length)
    time_range = range(start_idx, start_idx + segment_length)

    true_values = predictions["forecasting_true"].flatten()[time_range]
    pred_values = predictions["forecasting_pred"].flatten()[time_range]
    lower_bounds = predictions["lower_bounds"].flatten()[time_range]
    upper_bounds = predictions["upper_bounds"].flatten()[time_range]

    plt.plot(true_values, label='True', linewidth=1.5, alpha=0.8)
    plt.plot(pred_values, label='Predicted', linewidth=1.5, alpha=0.8)
    plt.fill_between(range(len(true_values)), lower_bounds, upper_bounds,
                     alpha=0.3, label='Uncertainty Interval')

    plt.xlabel('Time Steps')
    plt.ylabel('Traffic Speed')
    plt.title('Uncertainty Quantification Example')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Add coverage info
    coverage_90 = metrics.get('uncertainty_coverage_0.9', 0)
    plt.text(0.02, 0.98, f'Coverage (90%): {coverage_90:.3f}',
             transform=plt.gca().transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(viz_dir / "uncertainty_example.png", dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Anomaly detection ROC curve
    from sklearn.metrics import roc_curve, auc

    plt.figure(figsize=(8, 8))

    anomaly_true_flat = predictions["anomaly_true"].flatten()
    anomaly_scores_flat = predictions["anomaly_scores"].flatten()

    if len(np.unique(anomaly_true_flat)) > 1:  # Only if we have both classes
        fpr, tpr, _ = roc_curve(anomaly_true_flat, anomaly_scores_flat)
        roc_auc = auc(fpr, tpr)

        plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Anomaly Detection ROC Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Add metrics
        f1_score = metrics.get('anomaly_f1', 0)
        precision = metrics.get('anomaly_precision', 0)
        recall = metrics.get('anomaly_recall', 0)

        plt.text(0.6, 0.2, f'F1: {f1_score:.3f}\nPrecision: {precision:.3f}\nRecall: {recall:.3f}',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout()
        plt.savefig(viz_dir / "anomaly_roc.png", dpi=300, bbox_inches='tight')
        plt.close()

    # 4. Metrics summary heatmap
    target_metrics = {
        'MAE': metrics.get('forecasting_mae', 0),
        'MAPE': metrics.get('forecasting_mape', 0),
        'Anomaly F1': metrics.get('anomaly_f1', 0),
        'Coverage 90%': metrics.get('uncertainty_coverage_0.9', 0),
        'Interval Width': metrics.get('uncertainty_mean_interval_width', 0)
    }

    # Normalize metrics for visualization
    target_goals = {'MAE': 1.8, 'MAPE': 0.04, 'Anomaly F1': 0.85,
                   'Coverage 90%': 0.9, 'Interval Width': 12.0}

    normalized_scores = []
    labels = []
    for metric, value in target_metrics.items():
        if metric in target_goals:
            goal = target_goals[metric]
            if metric in ['MAE', 'MAPE', 'Interval Width']:
                # Lower is better
                score = max(0, 1 - (value / goal))
            else:
                # Higher is better
                score = min(1, value / goal)
            normalized_scores.append(score)
            labels.append(f"{metric}\n{value:.3f}")

    plt.figure(figsize=(10, 3))
    sns.heatmap([normalized_scores],
                xticklabels=labels,
                yticklabels=['Achievement'],
                annot=True,
                fmt='.2f',
                cmap='RdYlGn',
                vmin=0, vmax=1,
                cbar_kws={'label': 'Goal Achievement'})

    plt.title('Target Metrics Achievement')
    plt.tight_layout()
    plt.savefig(viz_dir / "metrics_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()

    logging.info(f"Visualizations saved to {viz_dir}")


def save_results(
    metrics: Dict[str, float],
    predictions: Optional[Dict[str, np.ndarray]],
    output_dir: Path
) -> None:
    """Save evaluation results.

    Args:
        metrics: Evaluation metrics.
        predictions: Optional predictions dictionary.
        output_dir: Output directory.
    """
    # Save metrics
    with open(output_dir / "metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)

    # Save target metrics comparison
    target_goals = {
        'mae': 1.8,
        'mape': 0.04,
        'anomaly_f1': 0.85,
        'coverage_90': 0.9,
        'interval_width': 12.0,
        'early_detection_minutes': 15
    }

    metrics_calculator = TrafficMetrics()
    target_metrics = metrics_calculator.compute_target_metrics(metrics)

    comparison = {}
    for metric, goal in target_goals.items():
        if metric in target_metrics:
            achieved = target_metrics[metric]
            if metric in ['mae', 'mape', 'interval_width', 'early_detection_minutes']:
                meets_goal = achieved <= goal
            else:
                meets_goal = achieved >= goal

            comparison[metric] = {
                'achieved': achieved,
                'goal': goal,
                'meets_goal': meets_goal,
                'ratio': achieved / goal if goal > 0 else 0
            }

    with open(output_dir / "target_metrics.json", 'w') as f:
        json.dump(comparison, f, indent=2)

    # Save predictions if requested
    if predictions:
        predictions_file = output_dir / "predictions.npz"
        np.savez_compressed(predictions_file, **predictions)
        logging.info(f"Predictions saved to {predictions_file}")

    logging.info(f"Results saved to {output_dir}")


def main():
    """Main evaluation function."""
    args = parse_args()
    setup_logging(args.log_level)

    logging.info("Starting model evaluation...")
    logging.info(f"Arguments: {vars(args)}")

    try:
        # Setup device
        if args.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(args.device)

        logging.info(f"Using device: {device}")

        # Create output directory
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load model and config
        model, config = load_model_and_config(args.model, args.config)

        # Override batch size if specified
        if args.batch_size:
            config.training.batch_size = args.batch_size

        # Create data loader
        data_loader = PEMSBayDataLoader(
            data_dir=args.data_dir,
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

        # Update model dimensions based on actual data
        metadata = data_loader.metadata
        model.num_sensors = metadata['num_sensors']
        model.temporal_feature_dim = metadata['num_temporal_features']

        # Get test loader
        _, _, test_loader = data_loader.get_dataloaders()

        # Evaluate model
        metrics, predictions = evaluate_model(
            model, test_loader, device, args.save_predictions
        )

        # Log results
        logging.info("=== Evaluation Results ===")
        metrics_calculator = TrafficMetrics()
        metrics_calculator.log_metrics(metrics)

        # Save results
        save_results(metrics, predictions, output_dir)

        # Create visualizations
        if args.visualize and predictions:
            create_visualizations(predictions, metrics, output_dir)

        logging.info("Evaluation completed successfully")

    except Exception as e:
        logging.error(f"Evaluation failed: {e}")
        raise


if __name__ == "__main__":
    main()