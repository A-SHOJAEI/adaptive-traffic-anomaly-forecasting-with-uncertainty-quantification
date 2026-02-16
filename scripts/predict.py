#!/usr/bin/env python3
"""
Inference script for adaptive traffic anomaly forecasting.

Loads a trained model and performs predictions on sample input data.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.data.loader import (
    PEMSBayDataLoader,
)
from src.adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.models.model import (
    AdaptiveTrafficModel,
)
from src.adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.utils.config import (
    Config,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_model(model_path: str, device: torch.device):
    """Load trained model from checkpoint.

    Args:
        model_path: Path to model checkpoint.
        device: Device to load model on.

    Returns:
        Tuple of (model, config).
    """
    logger.info(f"Loading model from {model_path}")

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Invalid checkpoint format. Expected dict with 'model_state_dict' key.")

    # Extract configuration from checkpoint
    if "config" not in checkpoint:
        raise ValueError("Checkpoint does not contain configuration. Cannot reconstruct model.")

    saved_config = checkpoint["config"]
    model_config = saved_config.model
    data_config = saved_config.data

    # Infer model dimensions from state dict
    state_dict = checkpoint["model_state_dict"]

    # Infer temporal_feature_dim from input projection layer
    temporal_feature_dim = 0
    if "backbone.input_projection.weight" in state_dict:
        total_input_dim = state_dict["backbone.input_projection.weight"].shape[1]
        temporal_feature_dim = total_input_dim - 1  # Subtract input_dim=1

    logger.info(f"Model configuration:")
    logger.info(f"  Hidden dim: {model_config.hidden_dim}")
    logger.info(f"  Num layers: {model_config.num_layers}")
    logger.info(f"  Temporal feature dim: {temporal_feature_dim}")
    logger.info(f"  Sequence length: {data_config.sequence_length}")
    logger.info(f"  Prediction horizon: {data_config.prediction_horizon}")

    # Create model
    model = AdaptiveTrafficModel(
        num_sensors=50,  # Will be updated from data
        sequence_length=data_config.sequence_length,
        prediction_horizon=data_config.prediction_horizon,
        input_dim=1,
        temporal_feature_dim=temporal_feature_dim,
        hidden_dim=model_config.hidden_dim,
        num_layers=model_config.num_layers,
        num_heads=model_config.num_heads,
        dropout=model_config.dropout,
        graph_conv_type=model_config.graph_conv_type,
        temporal_encoder_type=model_config.temporal_encoder_type,
        activation=model_config.activation,
        use_residual=model_config.use_residual,
        use_layer_norm=model_config.use_layer_norm,
        forecasting_head_dim=model_config.forecasting_head_dim,
        anomaly_head_dim=model_config.anomaly_head_dim,
        conformal_alpha=model_config.conformal_alpha,
        ensemble_size=model_config.ensemble_size,
    )

    # Load state dict
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    logger.info(f"Model loaded successfully with {model.count_parameters():,} parameters")

    return model, saved_config


def predict_on_sample(
    model: AdaptiveTrafficModel,
    dataloader,
    device: torch.device,
    num_samples: int = 5,
) -> None:
    """Run inference on sample data.

    Args:
        model: Trained model.
        dataloader: Data loader.
        device: Device to run inference on.
        num_samples: Number of samples to predict.
    """
    logger.info(f"Running inference on {num_samples} samples")

    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= num_samples:
                break

            # Move batch to device
            x = batch["x"].to(device)
            edge_index = batch["edge_index"].to(device)
            edge_weights = batch.get("edge_weights")
            if edge_weights is not None:
                edge_weights = edge_weights.to(device)

            # Get temporal features if available
            temporal_features = batch.get("temporal_features")
            if temporal_features is not None:
                temporal_features = temporal_features.to(device)

            # Run inference
            outputs = model(x, edge_index, edge_weights, temporal_features)

            # Extract predictions
            forecast = outputs["forecasting"]
            anomaly = outputs["anomaly"]
            lower_bounds = outputs["lower_bounds"]
            upper_bounds = outputs["upper_bounds"]

            # Print sample prediction
            logger.info(f"\nSample {batch_idx + 1}:")
            logger.info(f"  Input shape: {x.shape}")
            logger.info(f"  Forecast shape: {forecast.shape}")
            logger.info(f"  Forecast mean: {forecast.mean().item():.4f}")
            logger.info(f"  Forecast std: {forecast.std().item():.4f}")
            logger.info(f"  Anomaly probability mean: {torch.sigmoid(anomaly).mean().item():.4f}")
            logger.info(f"  Prediction interval width: {(upper_bounds - lower_bounds).mean().item():.4f}")

            # Print first sensor prediction details
            logger.info(f"\n  First sensor predictions (first 3 timesteps):")
            logger.info(f"    Forecast: {forecast[0, :3, 0].cpu().numpy()}")
            logger.info(f"    Lower bound: {lower_bounds[0, :3, 0].cpu().numpy()}")
            logger.info(f"    Upper bound: {upper_bounds[0, :3, 0].cpu().numpy()}")

    logger.info("\nInference complete!")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Run inference with trained traffic forecasting model"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/final_model.pt",
        help="Path to trained model checkpoint",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/fast_train.yaml",
        help="Path to config file (for data loading)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/pems_bay",
        help="Path to data directory",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
        help="Number of samples to predict on",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to run on",
    )

    args = parser.parse_args()

    # Check if model exists
    if not Path(args.model).exists():
        logger.error(f"Model file not found: {args.model}")
        logger.info("Please train a model first using: python scripts/train.py")
        return

    # Set device
    device = torch.device(args.device)
    logger.info(f"Using device: {device}")

    # Load model (config is embedded in checkpoint)
    model, saved_config = load_model(args.model, device)

    # Load config for data loading
    config = Config.from_yaml(args.config)
    config.validate()

    # Create dataloader for test set
    logger.info("Loading test data...")
    data_loader = PEMSBayDataLoader(
        data_dir=args.data_dir,
        sequence_length=saved_config.data.sequence_length,
        prediction_horizon=saved_config.data.prediction_horizon,
        batch_size=32,
        num_workers=4,
        preprocessor_config={
            "normalization_method": saved_config.data.normalization_method,
            "missing_value_threshold": saved_config.data.missing_value_threshold,
            "distance_threshold": saved_config.data.distance_threshold,
            "top_k_neighbors": saved_config.data.top_k_neighbors
        }
    )

    # Prepare data
    data_loader.prepare_data(
        train_ratio=saved_config.data.train_ratio,
        val_ratio=saved_config.data.val_ratio,
        test_ratio=saved_config.data.test_ratio,
        include_temporal_features=saved_config.data.include_temporal_features,
        temporal_features=saved_config.data.temporal_features
    )

    _, _, test_loader = data_loader.get_dataloaders()

    # Run predictions
    predict_on_sample(model, test_loader, device, args.num_samples)


if __name__ == "__main__":
    main()
