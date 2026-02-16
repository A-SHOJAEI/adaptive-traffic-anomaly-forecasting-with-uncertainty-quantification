"""Configuration management for the adaptive traffic forecasting system."""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)


@dataclass
class DataConfig:
    """Data loading and preprocessing configuration."""
    dataset_path: str = "data/pems_bay"
    sequence_length: int = 12
    prediction_horizon: int = 12
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    missing_value_threshold: float = 0.3
    normalization_method: str = "standard"
    graph_construction_method: str = "distance"
    distance_threshold: float = 0.1
    top_k_neighbors: int = 10
    include_temporal_features: bool = True
    temporal_features: List[str] = field(default_factory=lambda: ["hour", "day_of_week", "month"])


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    hidden_dim: int = 64
    num_layers: int = 3
    num_heads: int = 8
    dropout: float = 0.1
    graph_conv_type: str = "gcn"
    temporal_encoder_type: str = "transformer"
    activation: str = "relu"
    use_residual: bool = True
    use_layer_norm: bool = True
    forecasting_head_dim: int = 32
    anomaly_head_dim: int = 16
    uncertainty_method: str = "conformal"
    conformal_alpha: float = 0.1
    ensemble_size: int = 5


@dataclass
class TrainingConfig:
    """Training configuration."""
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_epochs: int = 200
    patience: int = 20
    min_delta: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    warmup_epochs: int = 10
    gradient_clip_norm: float = 1.0
    loss_weights: Dict[str, float] = field(default_factory=lambda: {
        "forecasting": 1.0,
        "anomaly": 0.5,
        "uncertainty": 0.3
    })
    anomaly_detection_threshold: float = 0.5
    use_class_weights: bool = True
    seed: int = 42


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    metrics: List[str] = field(default_factory=lambda: [
        "mae", "mse", "mape", "rmse", "smape"
    ])
    anomaly_metrics: List[str] = field(default_factory=lambda: [
        "precision", "recall", "f1", "auc", "average_precision"
    ])
    uncertainty_metrics: List[str] = field(default_factory=lambda: [
        "coverage", "interval_width", "calibration_error"
    ])
    confidence_levels: List[float] = field(default_factory=lambda: [0.8, 0.9, 0.95])
    early_detection_horizons: List[int] = field(default_factory=lambda: [5, 10, 15, 30])
    visualization_samples: int = 100


@dataclass
class ExperimentConfig:
    """Experiment tracking configuration."""
    experiment_name: str = "adaptive_traffic_forecasting"
    run_name: Optional[str] = None
    tags: Dict[str, str] = field(default_factory=dict)
    log_every_n_steps: int = 50
    save_checkpoint_every_n_epochs: int = 10
    keep_n_checkpoints: int = 5
    log_predictions: bool = True
    log_model: bool = True


@dataclass
class Config:
    """Main configuration class."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    @classmethod
    def from_yaml(cls, config_path: str) -> 'Config':
        """Load configuration from YAML file.

        Args:
            config_path: Path to the YAML configuration file.

        Returns:
            Config object with loaded parameters.

        Raises:
            FileNotFoundError: If config file doesn't exist.
            yaml.YAMLError: If config file is malformed.
        """
        config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        try:
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)

            logger.info(f"Loaded configuration from {config_path}")
            return cls.from_dict(config_dict)

        except yaml.YAMLError as e:
            logger.error(f"Error parsing YAML configuration: {e}")
            raise

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create Config from dictionary.

        Args:
            config_dict: Dictionary containing configuration parameters.

        Returns:
            Config object.
        """
        # Extract nested configurations
        data_config = DataConfig(**config_dict.get('data', {}))
        model_config = ModelConfig(**config_dict.get('model', {}))
        training_config = TrainingConfig(**config_dict.get('training', {}))
        evaluation_config = EvaluationConfig(**config_dict.get('evaluation', {}))
        experiment_config = ExperimentConfig(**config_dict.get('experiment', {}))

        return cls(
            data=data_config,
            model=model_config,
            training=training_config,
            evaluation=evaluation_config,
            experiment=experiment_config
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert Config to dictionary.

        Returns:
            Dictionary representation of the configuration.
        """
        return {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'evaluation': self.evaluation.__dict__,
            'experiment': self.experiment.__dict__
        }

    def save_yaml(self, config_path: str) -> None:
        """Save configuration to YAML file.

        Args:
            config_path: Path to save the configuration file.
        """
        config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, indent=2)

        logger.info(f"Saved configuration to {config_path}")

    def validate(self) -> None:
        """Validate configuration parameters.

        Raises:
            ValueError: If configuration parameters are invalid.
        """
        # Validate data configuration
        if self.data.train_ratio + self.data.val_ratio + self.data.test_ratio != 1.0:
            raise ValueError("Train, validation, and test ratios must sum to 1.0")

        if self.data.sequence_length <= 0 or self.data.prediction_horizon <= 0:
            raise ValueError("Sequence length and prediction horizon must be positive")

        # Validate model configuration
        if self.model.hidden_dim <= 0:
            raise ValueError("Hidden dimension must be positive")

        if self.model.num_layers <= 0:
            raise ValueError("Number of layers must be positive")

        if not 0 <= self.model.dropout <= 1:
            raise ValueError("Dropout rate must be between 0 and 1")

        # Validate training configuration
        if self.training.batch_size <= 0:
            raise ValueError("Batch size must be positive")

        if self.training.learning_rate <= 0:
            raise ValueError("Learning rate must be positive")

        if self.training.num_epochs <= 0:
            raise ValueError("Number of epochs must be positive")

        # Validate evaluation configuration
        for level in self.evaluation.confidence_levels:
            if not 0 < level < 1:
                raise ValueError(f"Confidence level {level} must be between 0 and 1")

        logger.info("Configuration validation passed")

    def setup_logging(self, log_level: str = "INFO") -> None:
        """Setup logging configuration.

        Args:
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        """
        log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format=log_format,
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler("training.log")
            ]
        )

        logger.info(f"Logging setup complete with level: {log_level}")

    def set_seed(self) -> None:
        """Set random seeds for reproducibility."""
        import random
        import numpy as np
        import torch

        random.seed(self.training.seed)
        np.random.seed(self.training.seed)
        torch.manual_seed(self.training.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.training.seed)
            torch.cuda.manual_seed_all(self.training.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        logger.info(f"Random seeds set to {self.training.seed}")


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from file or use default.

    Args:
        config_path: Optional path to configuration file.

    Returns:
        Config object.
    """
    if config_path is None:
        # Use default configuration
        return Config()

    return Config.from_yaml(config_path)