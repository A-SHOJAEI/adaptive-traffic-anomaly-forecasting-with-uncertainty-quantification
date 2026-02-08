"""
Spatio-temporal graph neural network model with multi-task learning
for traffic forecasting and anomaly detection.
"""

import logging
import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, TransformerConv
from torch_geometric.nn.pool import global_mean_pool

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer layers."""

    def __init__(self, d_model: int, max_len: int = 5000):
        """Initialize positional encoding.

        Args:
            d_model: Model dimension.
            max_len: Maximum sequence length.
        """
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() *
            (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply positional encoding.

        Args:
            x: Input tensor with shape (seq_len, batch_size, d_model).

        Returns:
            Tensor with positional encoding added.
        """
        return x + self.pe[:x.size(0), :]


class GraphConvolutionalLayer(nn.Module):
    """Graph convolutional layer with multiple types of convolutions."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        conv_type: str = "gcn",
        num_heads: int = 8,
        dropout: float = 0.1,
        activation: str = "relu"
    ):
        """Initialize graph convolutional layer.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            conv_type: Type of graph convolution ('gcn', 'gat', 'transformer').
            num_heads: Number of attention heads (for GAT/Transformer).
            dropout: Dropout probability.
            activation: Activation function name.
        """
        super().__init__()

        self.conv_type = conv_type

        if conv_type == "gcn":
            self.conv = GCNConv(in_channels, out_channels)
        elif conv_type == "gat":
            self.conv = GATConv(
                in_channels, out_channels // num_heads,
                heads=num_heads, dropout=dropout, concat=True
            )
        elif conv_type == "transformer":
            self.conv = TransformerConv(
                in_channels, out_channels // num_heads,
                heads=num_heads, dropout=dropout, concat=True
            )
        else:
            raise ValueError(f"Unknown conv_type: {conv_type}")

        self.dropout = nn.Dropout(dropout)

        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "swish":
            self.activation = nn.SiLU()
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features with shape (num_nodes, in_channels).
            edge_index: Edge indices with shape (2, num_edges).
            edge_weights: Optional edge weights.

        Returns:
            Output node features.
        """
        if self.conv_type == "gcn":
            x = self.conv(x, edge_index, edge_weights)
        else:
            x = self.conv(x, edge_index)

        x = self.activation(x)
        x = self.dropout(x)
        return x


class TemporalEncoder(nn.Module):
    """Temporal encoder using transformer or LSTM."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
        encoder_type: str = "transformer"
    ):
        """Initialize temporal encoder.

        Args:
            input_dim: Input dimension.
            hidden_dim: Hidden dimension.
            num_layers: Number of layers.
            num_heads: Number of attention heads (for transformer).
            dropout: Dropout probability.
            encoder_type: Type of encoder ('transformer', 'lstm', 'gru').
        """
        super().__init__()

        self.encoder_type = encoder_type
        self.hidden_dim = hidden_dim

        if encoder_type == "transformer":
            self.pos_encoding = PositionalEncoding(hidden_dim)

            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer, num_layers=num_layers
            )

        elif encoder_type == "lstm":
            self.lstm = nn.LSTM(
                input_dim, hidden_dim, num_layers,
                batch_first=True, dropout=dropout, bidirectional=False
            )
        elif encoder_type == "gru":
            self.gru = nn.GRU(
                input_dim, hidden_dim, num_layers,
                batch_first=True, dropout=dropout, bidirectional=False
            )
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")

        # Input projection if needed
        if input_dim != hidden_dim and encoder_type == "transformer":
            self.input_projection = nn.Linear(input_dim, hidden_dim)
        else:
            self.input_projection = None

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor with shape (batch_size, seq_len, input_dim).
            mask: Optional attention mask.

        Returns:
            Encoded features.
        """
        if self.encoder_type == "transformer":
            if self.input_projection is not None:
                x = self.input_projection(x)

            # Add positional encoding
            x = x.transpose(0, 1)  # (seq_len, batch_size, hidden_dim)
            x = self.pos_encoding(x)
            x = x.transpose(0, 1)  # (batch_size, seq_len, hidden_dim)

            x = self.transformer(x, src_key_padding_mask=mask)

        elif self.encoder_type == "lstm":
            x, _ = self.lstm(x)
        elif self.encoder_type == "gru":
            x, _ = self.gru(x)

        return x


class SpatioTemporalGraphNetwork(nn.Module):
    """Spatio-temporal graph neural network for traffic modeling."""

    def __init__(
        self,
        num_sensors: int,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
        graph_conv_type: str = "gcn",
        temporal_encoder_type: str = "transformer",
        activation: str = "relu",
        use_residual: bool = True,
        use_layer_norm: bool = True
    ):
        """Initialize spatio-temporal graph network.

        Args:
            num_sensors: Number of traffic sensors.
            input_dim: Input feature dimension.
            hidden_dim: Hidden dimension.
            num_layers: Number of graph convolution layers.
            num_heads: Number of attention heads.
            dropout: Dropout probability.
            graph_conv_type: Type of graph convolution.
            temporal_encoder_type: Type of temporal encoder.
            activation: Activation function.
            use_residual: Whether to use residual connections.
            use_layer_norm: Whether to use layer normalization.
        """
        super().__init__()

        self.num_sensors = num_sensors
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_residual = use_residual
        self.use_layer_norm = use_layer_norm

        # Input projection
        self.input_projection = nn.Linear(input_dim, hidden_dim)

        # Graph convolutional layers
        self.graph_layers = nn.ModuleList()
        for i in range(num_layers):
            layer_in_dim = hidden_dim
            layer_out_dim = hidden_dim

            self.graph_layers.append(
                GraphConvolutionalLayer(
                    layer_in_dim, layer_out_dim,
                    conv_type=graph_conv_type,
                    num_heads=num_heads,
                    dropout=dropout,
                    activation=activation
                )
            )

        # Layer normalization
        if use_layer_norm:
            self.layer_norms = nn.ModuleList([
                nn.LayerNorm(hidden_dim) for _ in range(num_layers)
            ])

        # Temporal encoder
        self.temporal_encoder = TemporalEncoder(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=2,
            num_heads=num_heads,
            dropout=dropout,
            encoder_type=temporal_encoder_type
        )

        # Output layer normalization
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input features with shape (batch_size, seq_len, num_sensors, input_dim).
            edge_index: Graph edge indices.
            edge_weights: Optional edge weights.

        Returns:
            Spatio-temporal features with shape (batch_size, seq_len, num_sensors, hidden_dim).
        """
        batch_size, seq_len, num_sensors, input_dim = x.shape

        # Reshape for processing: (batch_size * seq_len, num_sensors, input_dim)
        x = x.view(batch_size * seq_len, num_sensors, input_dim)

        # Input projection
        x = self.input_projection(x)  # (batch_size * seq_len, num_sensors, hidden_dim)

        # Apply graph convolution layers
        for i, graph_layer in enumerate(self.graph_layers):
            residual = x if self.use_residual else None

            # Reshape for graph conv: (batch_size * seq_len * num_sensors, hidden_dim)
            x_flat = x.view(-1, x.size(-1))

            # Create batch-aware edge indices
            batch_edge_index = []
            batch_edge_weights = []

            for b in range(batch_size * seq_len):
                offset = b * num_sensors
                batch_edge_index.append(edge_index + offset)
                if edge_weights is not None:
                    batch_edge_weights.append(edge_weights)

            batch_edge_index = torch.cat(batch_edge_index, dim=1)
            if edge_weights is not None:
                batch_edge_weights = torch.cat(batch_edge_weights, dim=0)
            else:
                batch_edge_weights = None

            # Apply graph convolution
            x_flat = graph_layer(x_flat, batch_edge_index, batch_edge_weights)

            # Reshape back
            x = x_flat.view(batch_size * seq_len, num_sensors, -1)

            # Residual connection
            if residual is not None:
                x = x + residual

            # Layer normalization
            if self.use_layer_norm:
                x = self.layer_norms[i](x)

        # Reshape back to temporal format: (batch_size, seq_len, num_sensors, hidden_dim)
        x = x.view(batch_size, seq_len, num_sensors, self.hidden_dim)

        # Apply temporal encoding to each sensor independently
        sensor_features = []
        for sensor_idx in range(num_sensors):
            # Extract features for this sensor: (batch_size, seq_len, hidden_dim)
            sensor_x = x[:, :, sensor_idx, :]

            # Apply temporal encoder
            encoded = self.temporal_encoder(sensor_x)
            sensor_features.append(encoded)

        # Stack sensor features: (batch_size, seq_len, num_sensors, hidden_dim)
        x = torch.stack(sensor_features, dim=2)

        # Output normalization
        x = self.output_norm(x)

        return x


class ConformalPredictor(nn.Module):
    """Conformal prediction for uncertainty quantification."""

    def __init__(
        self,
        feature_dim: int,
        alpha: float = 0.1,
        ensemble_size: int = 5
    ):
        """Initialize conformal predictor.

        Args:
            feature_dim: Input feature dimension.
            alpha: Miscoverage level (1-alpha is target coverage).
            ensemble_size: Number of ensemble members.
        """
        super().__init__()

        self.alpha = alpha
        self.ensemble_size = ensemble_size

        # Ensemble of uncertainty predictors
        self.uncertainty_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, feature_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(feature_dim // 2, 1)
            ) for _ in range(ensemble_size)
        ])

        # Calibration parameters (learned during validation)
        self.register_buffer('quantile', torch.tensor(0.0))
        self.register_buffer('calibrated', torch.tensor(False))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Forward pass to predict uncertainty scores.

        Args:
            features: Input features.

        Returns:
            Uncertainty scores.
        """
        scores = []
        for head in self.uncertainty_heads:
            score = head(features)
            scores.append(score)

        # Ensemble average
        uncertainty = torch.stack(scores, dim=-1).mean(dim=-1)
        return uncertainty

    def calibrate(self, scores: torch.Tensor) -> None:
        """Calibrate the conformal predictor on validation data.

        Args:
            scores: Validation uncertainty scores.
        """
        scores_np = scores.detach().cpu().numpy().flatten()
        quantile_level = 1 - self.alpha
        self.quantile = torch.tensor(np.percentile(scores_np, quantile_level * 100))
        self.calibrated = torch.tensor(True)

        logger.info(f"Calibrated conformal predictor: quantile={self.quantile:.4f}")

    def predict_intervals(
        self,
        predictions: torch.Tensor,
        features: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict confidence intervals using conformal prediction.

        Args:
            predictions: Point predictions.
            features: Features for uncertainty estimation.

        Returns:
            Tuple of (lower_bounds, upper_bounds).
        """
        if not self.calibrated.item():
            logger.warning("Conformal predictor not calibrated. Using default intervals.")
            interval_width = torch.std(predictions) * 1.96  # Approximate 95% CI
            lower = predictions - interval_width / 2
            upper = predictions + interval_width / 2
            return lower, upper

        # Predict uncertainty scores: (batch, num_sensors, 1)
        uncertainty = self(features)

        # Create prediction intervals
        # uncertainty: (batch, num_sensors, 1) -> (batch, 1, num_sensors)
        interval_width = (uncertainty + self.quantile).transpose(1, 2)
        # Expand to match predictions: (batch, prediction_horizon, num_sensors)
        interval_width = interval_width.expand_as(predictions)
        lower = predictions - interval_width / 2
        upper = predictions + interval_width / 2

        return lower, upper


class MultiTaskLoss(nn.Module):
    """Multi-task loss combining forecasting, anomaly detection, and uncertainty."""

    def __init__(
        self,
        loss_weights: Dict[str, float] = None,
        use_class_weights: bool = True
    ):
        """Initialize multi-task loss.

        Args:
            loss_weights: Weights for different loss components.
            use_class_weights: Whether to use class weights for anomaly detection.
        """
        super().__init__()

        if loss_weights is None:
            loss_weights = {
                "forecasting": 1.0,
                "anomaly": 0.5,
                "uncertainty": 0.3
            }
        self.loss_weights = loss_weights

        # Forecasting loss (MAE + MSE hybrid)
        self.forecasting_loss = nn.SmoothL1Loss()

        # Anomaly detection loss
        self.anomaly_loss = nn.BCEWithLogitsLoss()
        self.use_class_weights = use_class_weights

        # Uncertainty loss (negative log-likelihood)
        self.uncertainty_loss = nn.GaussianNLLLoss()

    def forward(
        self,
        forecasting_pred: torch.Tensor,
        forecasting_target: torch.Tensor,
        anomaly_pred: torch.Tensor,
        anomaly_target: torch.Tensor,
        uncertainty_pred: torch.Tensor,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute multi-task loss.

        Args:
            forecasting_pred: Forecasting predictions.
            forecasting_target: Forecasting targets.
            anomaly_pred: Anomaly predictions.
            anomaly_target: Anomaly targets.
            uncertainty_pred: Uncertainty predictions.
            predictions: Combined predictions for uncertainty loss.
            targets: Combined targets for uncertainty loss.

        Returns:
            Tuple of (total_loss, loss_components).
        """
        # Forecasting loss
        forecast_loss = self.forecasting_loss(forecasting_pred, forecasting_target)

        # Anomaly detection loss with optional class weights
        if self.use_class_weights:
            # Calculate class weights based on target distribution
            pos_weight = (1 - anomaly_target.mean()) / (anomaly_target.mean() + 1e-8)
            anomaly_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            anomaly_criterion = self.anomaly_loss

        anomaly_loss = anomaly_criterion(anomaly_pred, anomaly_target)

        # Uncertainty loss (treat uncertainty as variance)
        variance = torch.clamp(uncertainty_pred, min=1e-6)
        uncertainty_loss = self.uncertainty_loss(predictions, targets, variance)

        # Combine losses
        total_loss = (
            self.loss_weights["forecasting"] * forecast_loss +
            self.loss_weights["anomaly"] * anomaly_loss +
            self.loss_weights["uncertainty"] * uncertainty_loss
        )

        loss_components = {
            "forecasting": forecast_loss,
            "anomaly": anomaly_loss,
            "uncertainty": uncertainty_loss,
            "total": total_loss
        }

        return total_loss, loss_components


class AdaptiveTrafficModel(nn.Module):
    """
    Adaptive traffic forecasting model with anomaly detection and uncertainty quantification.

    This model combines:
    1. Spatio-temporal graph neural networks for capturing traffic patterns
    2. Multi-task learning for joint forecasting and anomaly detection
    3. Conformal prediction for calibrated uncertainty intervals
    """

    def __init__(
        self,
        num_sensors: int,
        sequence_length: int,
        prediction_horizon: int,
        input_dim: int = 1,
        temporal_feature_dim: int = 0,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.1,
        graph_conv_type: str = "gcn",
        temporal_encoder_type: str = "transformer",
        activation: str = "relu",
        use_residual: bool = True,
        use_layer_norm: bool = True,
        forecasting_head_dim: int = 32,
        anomaly_head_dim: int = 16,
        conformal_alpha: float = 0.1,
        ensemble_size: int = 5
    ):
        """Initialize adaptive traffic model.

        Args:
            num_sensors: Number of traffic sensors.
            sequence_length: Length of input sequences.
            prediction_horizon: Length of prediction horizon.
            input_dim: Input feature dimension (traffic speed).
            temporal_feature_dim: Temporal feature dimension.
            hidden_dim: Hidden dimension.
            num_layers: Number of graph conv layers.
            num_heads: Number of attention heads.
            dropout: Dropout probability.
            graph_conv_type: Type of graph convolution.
            temporal_encoder_type: Type of temporal encoder.
            activation: Activation function.
            use_residual: Whether to use residual connections.
            use_layer_norm: Whether to use layer normalization.
            forecasting_head_dim: Forecasting head dimension.
            anomaly_head_dim: Anomaly detection head dimension.
            conformal_alpha: Conformal prediction alpha level.
            ensemble_size: Ensemble size for uncertainty.
        """
        super().__init__()

        self.num_sensors = num_sensors
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.input_dim = input_dim
        self.temporal_feature_dim = temporal_feature_dim
        self.hidden_dim = hidden_dim

        # Total input dimension
        total_input_dim = input_dim + temporal_feature_dim

        # Spatio-temporal backbone
        self.backbone = SpatioTemporalGraphNetwork(
            num_sensors=num_sensors,
            input_dim=total_input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            graph_conv_type=graph_conv_type,
            temporal_encoder_type=temporal_encoder_type,
            activation=activation,
            use_residual=use_residual,
            use_layer_norm=use_layer_norm
        )

        # Forecasting head
        self.forecasting_head = nn.Sequential(
            nn.Linear(hidden_dim, forecasting_head_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(forecasting_head_dim, prediction_horizon)
        )

        # Anomaly detection head
        self.anomaly_head = nn.Sequential(
            nn.Linear(hidden_dim, anomaly_head_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(anomaly_head_dim, prediction_horizon)
        )

        # Conformal predictor for uncertainty
        self.conformal_predictor = ConformalPredictor(
            feature_dim=hidden_dim,
            alpha=conformal_alpha,
            ensemble_size=ensemble_size
        )

        # Multi-task loss
        self.criterion = MultiTaskLoss()

        logger.info(f"Initialized AdaptiveTrafficModel with {self.count_parameters()} parameters")

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weights: Optional[torch.Tensor] = None,
        temporal_features: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input sequences with shape (batch_size, seq_len, num_sensors, input_dim).
            edge_index: Graph edge indices.
            edge_weights: Optional edge weights.
            temporal_features: Optional temporal features.

        Returns:
            Dictionary containing predictions and uncertainties.
        """
        batch_size = x.size(0)

        # Handle 3D input (batch_size, seq_len, num_sensors) -> 4D
        if x.dim() == 3:
            x = x.unsqueeze(-1)  # (batch_size, seq_len, num_sensors, 1)

        # Concatenate temporal features if provided
        if temporal_features is not None:
            # temporal_features: (batch_size, seq_len, num_temporal_features)
            # Expand to match sensor dimension
            temporal_features = temporal_features.unsqueeze(2).expand(
                -1, -1, self.num_sensors, -1
            )
            x = torch.cat([x, temporal_features], dim=-1)

        # Extract spatio-temporal features
        features = self.backbone(x, edge_index, edge_weights)

        # Use the last time step features for prediction
        last_features = features[:, -1, :, :]  # (batch_size, num_sensors, hidden_dim)

        # Forecasting predictions
        forecast_pred = self.forecasting_head(last_features)
        forecast_pred = forecast_pred.transpose(1, 2)  # (batch_size, prediction_horizon, num_sensors)

        # Anomaly detection predictions
        anomaly_pred = self.anomaly_head(last_features)
        anomaly_pred = anomaly_pred.transpose(1, 2)  # (batch_size, prediction_horizon, num_sensors)

        # Uncertainty estimation
        uncertainty_scores = self.conformal_predictor(last_features)
        # uncertainty_scores: (batch_size, num_sensors, 1) -> expand to prediction horizon
        uncertainty_scores = uncertainty_scores.transpose(1, 2)  # (batch_size, 1, num_sensors)
        uncertainty_scores = uncertainty_scores.expand(-1, self.prediction_horizon, -1)  # (batch_size, prediction_horizon, num_sensors)

        # Prediction intervals
        if self.conformal_predictor.calibrated.item():
            lower_bounds, upper_bounds = self.conformal_predictor.predict_intervals(
                forecast_pred, last_features
            )
        else:
            # Fallback uncertainty estimation
            std = torch.std(forecast_pred) + uncertainty_scores
            lower_bounds = forecast_pred - 1.96 * std
            upper_bounds = forecast_pred + 1.96 * std

        return {
            "forecasting": forecast_pred,
            "anomaly": anomaly_pred,
            "uncertainty": uncertainty_scores,
            "lower_bounds": lower_bounds,
            "upper_bounds": upper_bounds,
            "features": features
        }

    def compute_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute multi-task loss.

        Args:
            predictions: Model predictions.
            targets: Target values.

        Returns:
            Tuple of (total_loss, loss_components).
        """
        return self.criterion(
            predictions["forecasting"],
            targets["forecasting"],
            predictions["anomaly"],
            targets["anomaly"],
            predictions["uncertainty"],
            predictions["forecasting"],
            targets["forecasting"]
        )

    def count_parameters(self) -> int:
        """Count the number of trainable parameters.

        Returns:
            Number of trainable parameters.
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)