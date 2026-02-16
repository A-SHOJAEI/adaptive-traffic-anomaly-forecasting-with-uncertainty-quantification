"""Tests for model components."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.models.model import (
    AdaptiveTrafficModel,
    SpatioTemporalGraphNetwork,
    ConformalPredictor,
    MultiTaskLoss,
    PositionalEncoding,
    GraphConvolutionalLayer,
    TemporalEncoder
)


class TestPositionalEncoding:
    """Test cases for PositionalEncoding."""

    def test_initialization(self):
        """Test positional encoding initialization."""
        pe = PositionalEncoding(d_model=64, max_len=100)

        assert pe.pe.shape == (100, 1, 64)

    def test_forward_pass(self):
        """Test positional encoding forward pass."""
        pe = PositionalEncoding(d_model=64, max_len=100)

        x = torch.randn(10, 2, 64)  # (seq_len, batch_size, d_model)
        output = pe(x)

        assert output.shape == x.shape
        assert not torch.allclose(output, x)  # Should add positional encoding

    def test_different_sequence_lengths(self):
        """Test with different sequence lengths."""
        pe = PositionalEncoding(d_model=32, max_len=100)

        # Test with different lengths
        for seq_len in [5, 10, 20]:
            x = torch.randn(seq_len, 3, 32)
            output = pe(x)
            assert output.shape == x.shape


class TestGraphConvolutionalLayer:
    """Test cases for GraphConvolutionalLayer."""

    def test_gcn_layer(self):
        """Test GCN layer."""
        layer = GraphConvolutionalLayer(
            in_channels=16,
            out_channels=32,
            conv_type="gcn",
            dropout=0.1
        )

        x = torch.randn(10, 16)  # (num_nodes, features)
        edge_index = torch.randint(0, 10, (2, 20))
        edge_weights = torch.rand(20)

        output = layer(x, edge_index, edge_weights)

        assert output.shape == (10, 32)

    def test_gat_layer(self):
        """Test GAT layer."""
        layer = GraphConvolutionalLayer(
            in_channels=16,
            out_channels=32,
            conv_type="gat",
            num_heads=4,
            dropout=0.1
        )

        x = torch.randn(10, 16)
        edge_index = torch.randint(0, 10, (2, 20))

        output = layer(x, edge_index)

        assert output.shape == (10, 32)

    def test_transformer_layer(self):
        """Test Transformer conv layer."""
        layer = GraphConvolutionalLayer(
            in_channels=16,
            out_channels=32,
            conv_type="transformer",
            num_heads=4,
            dropout=0.1
        )

        x = torch.randn(10, 16)
        edge_index = torch.randint(0, 10, (2, 20))

        output = layer(x, edge_index)

        assert output.shape == (10, 32)

    def test_invalid_conv_type(self):
        """Test initialization with invalid conv type."""
        with pytest.raises(ValueError, match="Unknown conv_type"):
            GraphConvolutionalLayer(
                in_channels=16,
                out_channels=32,
                conv_type="invalid"
            )

    def test_invalid_activation(self):
        """Test initialization with invalid activation."""
        with pytest.raises(ValueError, match="Unknown activation"):
            GraphConvolutionalLayer(
                in_channels=16,
                out_channels=32,
                conv_type="gcn",
                activation="invalid"
            )


class TestTemporalEncoder:
    """Test cases for TemporalEncoder."""

    def test_transformer_encoder(self):
        """Test transformer encoder."""
        encoder = TemporalEncoder(
            input_dim=32,
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            encoder_type="transformer"
        )

        x = torch.randn(8, 12, 32)  # (batch_size, seq_len, features)
        output = encoder(x)

        assert output.shape == (8, 12, 64)

    def test_lstm_encoder(self):
        """Test LSTM encoder."""
        encoder = TemporalEncoder(
            input_dim=32,
            hidden_dim=64,
            num_layers=2,
            encoder_type="lstm"
        )

        x = torch.randn(8, 12, 32)
        output = encoder(x)

        assert output.shape == (8, 12, 64)

    def test_gru_encoder(self):
        """Test GRU encoder."""
        encoder = TemporalEncoder(
            input_dim=32,
            hidden_dim=64,
            num_layers=2,
            encoder_type="gru"
        )

        x = torch.randn(8, 12, 32)
        output = encoder(x)

        assert output.shape == (8, 12, 64)

    def test_invalid_encoder_type(self):
        """Test initialization with invalid encoder type."""
        with pytest.raises(ValueError, match="Unknown encoder_type"):
            TemporalEncoder(
                input_dim=32,
                hidden_dim=64,
                encoder_type="invalid"
            )

    def test_input_projection(self):
        """Test input projection for transformers."""
        encoder = TemporalEncoder(
            input_dim=16,  # Different from hidden_dim
            hidden_dim=32,
            encoder_type="transformer"
        )

        x = torch.randn(4, 10, 16)
        output = encoder(x)

        assert output.shape == (4, 10, 32)


class TestSpatioTemporalGraphNetwork:
    """Test cases for SpatioTemporalGraphNetwork."""

    def test_initialization(self):
        """Test network initialization."""
        network = SpatioTemporalGraphNetwork(
            num_sensors=10,
            input_dim=5,
            hidden_dim=32,
            num_layers=2,
            num_heads=4
        )

        assert network.num_sensors == 10
        assert network.hidden_dim == 32
        assert len(network.graph_layers) == 2

    def test_forward_pass(self):
        """Test network forward pass."""
        network = SpatioTemporalGraphNetwork(
            num_sensors=10,
            input_dim=5,
            hidden_dim=32,
            num_layers=2
        )

        batch_size = 4
        seq_len = 12
        x = torch.randn(batch_size, seq_len, 10, 5)
        edge_index = torch.randint(0, 10, (2, 20))
        edge_weights = torch.rand(20)

        output = network(x, edge_index, edge_weights)

        assert output.shape == (batch_size, seq_len, 10, 32)

    def test_residual_connections(self):
        """Test network with residual connections."""
        network = SpatioTemporalGraphNetwork(
            num_sensors=5,
            input_dim=32,  # Same as hidden_dim for residuals
            hidden_dim=32,
            num_layers=3,
            use_residual=True
        )

        x = torch.randn(2, 8, 5, 32)
        edge_index = torch.randint(0, 5, (2, 10))

        output = network(x, edge_index)

        assert output.shape == (2, 8, 5, 32)

    def test_layer_normalization(self):
        """Test network with layer normalization."""
        network = SpatioTemporalGraphNetwork(
            num_sensors=5,
            input_dim=16,
            hidden_dim=32,
            num_layers=2,
            use_layer_norm=True
        )

        x = torch.randn(2, 8, 5, 16)
        edge_index = torch.randint(0, 5, (2, 10))

        output = network(x, edge_index)

        assert output.shape == (2, 8, 5, 32)


class TestConformalPredictor:
    """Test cases for ConformalPredictor."""

    def test_initialization(self):
        """Test conformal predictor initialization."""
        predictor = ConformalPredictor(
            feature_dim=64,
            alpha=0.1,
            ensemble_size=5
        )

        assert predictor.alpha == 0.1
        assert predictor.ensemble_size == 5
        assert len(predictor.uncertainty_heads) == 5

    def test_forward_pass(self):
        """Test predictor forward pass."""
        predictor = ConformalPredictor(feature_dim=32, ensemble_size=3)

        features = torch.randn(8, 10, 32)
        uncertainty = predictor(features)

        assert uncertainty.shape == (8, 10, 1)

    def test_calibration(self):
        """Test predictor calibration."""
        predictor = ConformalPredictor(feature_dim=32)

        # Generate sample scores
        scores = torch.randn(1000, 5, 1)

        predictor.calibrate(scores)

        assert predictor.calibrated
        assert predictor.quantile > 0

    def test_predict_intervals_uncalibrated(self):
        """Test interval prediction without calibration."""
        predictor = ConformalPredictor(feature_dim=32)

        predictions = torch.randn(4, 6, 1)
        features = torch.randn(4, 6, 32)

        lower, upper = predictor.predict_intervals(predictions, features)

        assert lower.shape == predictions.shape
        assert upper.shape == predictions.shape
        assert torch.all(lower <= upper)

    def test_predict_intervals_calibrated(self):
        """Test interval prediction with calibration."""
        predictor = ConformalPredictor(feature_dim=32)

        # Calibrate first
        scores = torch.randn(100, 1)
        predictor.calibrate(scores)

        predictions = torch.randn(4, 6, 1)
        features = torch.randn(4, 6, 32)

        lower, upper = predictor.predict_intervals(predictions, features)

        assert lower.shape == predictions.shape
        assert upper.shape == predictions.shape
        assert torch.all(lower <= upper)


class TestMultiTaskLoss:
    """Test cases for MultiTaskLoss."""

    def test_initialization(self):
        """Test multi-task loss initialization."""
        loss_fn = MultiTaskLoss(
            loss_weights={"forecasting": 1.0, "anomaly": 0.5, "uncertainty": 0.3}
        )

        assert loss_fn.loss_weights["forecasting"] == 1.0
        assert loss_fn.loss_weights["anomaly"] == 0.5
        assert loss_fn.loss_weights["uncertainty"] == 0.3

    def test_forward_pass(self):
        """Test loss computation."""
        loss_fn = MultiTaskLoss()

        forecasting_pred = torch.randn(4, 6, 10)
        forecasting_target = torch.randn(4, 6, 10)
        anomaly_pred = torch.randn(4, 6, 10)
        anomaly_target = torch.rand(4, 6, 10)  # Binary targets
        uncertainty_pred = torch.rand(4, 6, 10) + 0.1  # Positive values

        total_loss, loss_components = loss_fn(
            forecasting_pred,
            forecasting_target,
            anomaly_pred,
            anomaly_target,
            uncertainty_pred,
            forecasting_pred,  # Use pred as input for uncertainty loss
            forecasting_target
        )

        assert isinstance(total_loss, torch.Tensor)
        assert total_loss.dim() == 0  # Scalar

        assert "forecasting" in loss_components
        assert "anomaly" in loss_components
        assert "uncertainty" in loss_components
        assert "total" in loss_components

    def test_class_weights(self):
        """Test loss with class weights."""
        loss_fn = MultiTaskLoss(use_class_weights=True)

        # Create imbalanced anomaly targets
        anomaly_target = torch.zeros(4, 6, 10)
        anomaly_target[0, 0, 0] = 1  # Very few positives

        forecasting_pred = torch.randn(4, 6, 10)
        forecasting_target = torch.randn(4, 6, 10)
        anomaly_pred = torch.randn(4, 6, 10)
        uncertainty_pred = torch.rand(4, 6, 10) + 0.1

        total_loss, loss_components = loss_fn(
            forecasting_pred,
            forecasting_target,
            anomaly_pred,
            anomaly_target,
            uncertainty_pred,
            forecasting_pred,
            forecasting_target
        )

        assert isinstance(total_loss, torch.Tensor)
        assert "anomaly" in loss_components


class TestAdaptiveTrafficModel:
    """Test cases for AdaptiveTrafficModel."""

    def test_initialization(self, sample_model):
        """Test model initialization."""
        assert sample_model.num_sensors == 10
        assert sample_model.sequence_length == 12
        assert sample_model.prediction_horizon == 6
        assert sample_model.hidden_dim == 32

    def test_parameter_count(self, sample_model):
        """Test parameter counting."""
        param_count = sample_model.count_parameters()

        assert isinstance(param_count, int)
        assert param_count > 0

    def test_forward_pass(self, sample_model, sample_sequences):
        """Test model forward pass."""
        sample_model.eval()

        with torch.no_grad():
            predictions = sample_model(
                sample_sequences['x'],
                sample_sequences['edge_index'],
                sample_sequences['edge_weights'],
                sample_sequences['temporal_features']
            )

        batch_size = sample_sequences['x'].shape[0]

        assert "forecasting" in predictions
        assert "anomaly" in predictions
        assert "uncertainty" in predictions
        assert "lower_bounds" in predictions
        assert "upper_bounds" in predictions

        # Check shapes
        assert predictions["forecasting"].shape == (batch_size, 6, 10)
        assert predictions["anomaly"].shape == (batch_size, 6, 10)
        assert predictions["uncertainty"].shape == (batch_size, 6, 10)

    def test_forward_without_temporal_features(self, sample_sequences):
        """Test forward pass without temporal features."""
        model = AdaptiveTrafficModel(
            num_sensors=10,
            sequence_length=12,
            prediction_horizon=6,
            temporal_feature_dim=0,  # No temporal features
            hidden_dim=32,
            num_layers=2
        )

        model.eval()
        with torch.no_grad():
            predictions = model(
                sample_sequences['x'],
                sample_sequences['edge_index'],
                sample_sequences['edge_weights'],
                temporal_features=None
            )

        assert "forecasting" in predictions
        assert "anomaly" in predictions

    def test_loss_computation(self, sample_model, sample_sequences):
        """Test loss computation."""
        predictions = sample_model(
            sample_sequences['x'],
            sample_sequences['edge_index'],
            sample_sequences['edge_weights'],
            sample_sequences['temporal_features']
        )

        targets = {
            "forecasting": sample_sequences['y'],
            "anomaly": sample_sequences['anomaly_labels']
        }

        loss, loss_components = sample_model.compute_loss(predictions, targets)

        assert isinstance(loss, torch.Tensor)
        assert loss.dim() == 0  # Scalar
        assert loss.item() >= 0

        assert "forecasting" in loss_components
        assert "anomaly" in loss_components
        assert "uncertainty" in loss_components

    def test_model_modes(self, sample_model, sample_sequences):
        """Test model in different modes."""
        # Training mode
        sample_model.train()
        predictions_train = sample_model(
            sample_sequences['x'],
            sample_sequences['edge_index'],
            sample_sequences['edge_weights']
        )

        # Evaluation mode
        sample_model.eval()
        with torch.no_grad():
            predictions_eval = sample_model(
                sample_sequences['x'],
                sample_sequences['edge_index'],
                sample_sequences['edge_weights']
            )

        # Should produce different outputs due to dropout
        if sample_model.model.dropout > 0:
            assert not torch.allclose(
                predictions_train["forecasting"],
                predictions_eval["forecasting"],
                atol=1e-6
            )

    def test_gradient_flow(self, sample_model, sample_sequences):
        """Test that gradients flow properly."""
        sample_model.train()

        predictions = sample_model(
            sample_sequences['x'],
            sample_sequences['edge_index'],
            sample_sequences['edge_weights'],
            sample_sequences['temporal_features']
        )

        targets = {
            "forecasting": sample_sequences['y'],
            "anomaly": sample_sequences['anomaly_labels']
        }

        loss, _ = sample_model.compute_loss(predictions, targets)
        loss.backward()

        # Check that gradients exist
        has_gradients = False
        for param in sample_model.parameters():
            if param.grad is not None:
                has_gradients = True
                break

        assert has_gradients, "No gradients found"

    def test_different_configurations(self):
        """Test model with different configurations."""
        configs = [
            {"graph_conv_type": "gat", "temporal_encoder_type": "lstm"},
            {"graph_conv_type": "transformer", "temporal_encoder_type": "gru"},
            {"use_residual": False, "use_layer_norm": False},
            {"activation": "gelu", "dropout": 0.2}
        ]

        for config in configs:
            model = AdaptiveTrafficModel(
                num_sensors=5,
                sequence_length=8,
                prediction_horizon=4,
                hidden_dim=32,
                num_layers=2,
                **config
            )

            x = torch.randn(2, 8, 5, 1)
            edge_index = torch.randint(0, 5, (2, 10))
            edge_weights = torch.rand(10)

            with torch.no_grad():
                predictions = model(x, edge_index, edge_weights)

            assert "forecasting" in predictions
            assert predictions["forecasting"].shape == (2, 4, 5)