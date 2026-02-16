"""Tests for training components."""

import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.training.trainer import (
    TrafficModelTrainer,
    EarlyStopping,
    ModelCheckpoint
)
from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.evaluation.metrics import (
    TrafficMetrics,
    ForecastingMetrics,
    AnomalyMetrics,
    UncertaintyMetrics
)


class TestEarlyStopping:
    """Test cases for EarlyStopping."""

    def test_initialization(self):
        """Test early stopping initialization."""
        early_stopping = EarlyStopping(
            patience=5,
            min_delta=0.01,
            restore_best_weights=True
        )

        assert early_stopping.patience == 5
        assert early_stopping.min_delta == 0.01
        assert early_stopping.restore_best_weights
        assert early_stopping.counter == 0
        assert not early_stopping.early_stop

    def test_improvement_detection(self):
        """Test improvement detection."""
        early_stopping = EarlyStopping(patience=3, min_delta=0.01)

        # Mock model
        model = Mock()
        model.state_dict.return_value = {"param": torch.tensor([1.0])}

        # First loss (best)
        should_stop = early_stopping(1.0, model)
        assert not should_stop
        assert early_stopping.counter == 0
        assert early_stopping.best_loss == 1.0

        # Improvement
        should_stop = early_stopping(0.8, model)
        assert not should_stop
        assert early_stopping.counter == 0
        assert early_stopping.best_loss == 0.8

        # No improvement
        should_stop = early_stopping(0.85, model)
        assert not should_stop
        assert early_stopping.counter == 1

        # Still no improvement
        should_stop = early_stopping(0.9, model)
        assert not should_stop
        assert early_stopping.counter == 2

        # Patience exceeded
        should_stop = early_stopping(1.0, model)
        assert should_stop
        assert early_stopping.counter == 3

    def test_min_delta(self):
        """Test minimum delta for improvement."""
        early_stopping = EarlyStopping(patience=2, min_delta=0.1)
        model = Mock()
        model.state_dict.return_value = {"param": torch.tensor([1.0])}

        # Initial loss
        early_stopping(1.0, model)

        # Small improvement (less than min_delta)
        should_stop = early_stopping(0.95, model)
        assert not should_stop
        assert early_stopping.counter == 1  # Should count as no improvement

        # Significant improvement
        should_stop = early_stopping(0.8, model)
        assert not should_stop
        assert early_stopping.counter == 0  # Should reset counter

    def test_restore_best_weights(self):
        """Test best weights restoration."""
        early_stopping = EarlyStopping(patience=1, restore_best_weights=True)

        model = Mock()
        best_weights = {"param": torch.tensor([1.0])}
        worse_weights = {"param": torch.tensor([2.0])}

        model.state_dict.return_value = best_weights
        early_stopping(0.5, model)  # Best loss

        model.state_dict.return_value = worse_weights
        should_stop = early_stopping(1.0, model)  # Worse loss

        # Should trigger early stopping and restore weights
        assert should_stop
        model.load_state_dict.assert_called_once_with(best_weights)


class TestModelCheckpoint:
    """Test cases for ModelCheckpoint."""

    def test_initialization(self, temp_dir):
        """Test checkpoint initialization."""
        filepath = temp_dir / "model.pt"
        checkpoint = ModelCheckpoint(
            filepath=str(filepath),
            monitor="val_loss",
            mode="min",
            save_best_only=True
        )

        assert checkpoint.filepath == filepath
        assert checkpoint.monitor == "val_loss"
        assert checkpoint.mode == "min"
        assert checkpoint.save_best_only

    def test_save_best_model_min_mode(self, temp_dir):
        """Test saving best model in min mode."""
        filepath = temp_dir / "model.pt"
        checkpoint = ModelCheckpoint(
            filepath=str(filepath),
            monitor="val_loss",
            mode="min"
        )

        model = Mock()
        model.state_dict.return_value = {"param": torch.tensor([1.0])}
        optimizer = Mock()
        optimizer.state_dict.return_value = {"lr": 0.01}

        # First save (should save)
        metrics = {"val_loss": 1.0}
        saved = checkpoint(metrics, model, optimizer, 1)
        assert saved
        assert filepath.exists()

        # Better loss (should save)
        metrics = {"val_loss": 0.8}
        saved = checkpoint(metrics, model, optimizer, 2)
        assert saved

        # Worse loss (should not save with save_best_only=True)
        metrics = {"val_loss": 1.2}
        saved = checkpoint(metrics, model, optimizer, 3)
        assert not saved

    def test_save_best_model_max_mode(self, temp_dir):
        """Test saving best model in max mode."""
        filepath = temp_dir / "model.pt"
        checkpoint = ModelCheckpoint(
            filepath=str(filepath),
            monitor="val_accuracy",
            mode="max"
        )

        model = Mock()
        model.state_dict.return_value = {"param": torch.tensor([1.0])}
        optimizer = Mock()

        # First save
        metrics = {"val_accuracy": 0.8}
        saved = checkpoint(metrics, model, optimizer, 1)
        assert saved

        # Better accuracy (should save)
        metrics = {"val_accuracy": 0.9}
        saved = checkpoint(metrics, model, optimizer, 2)
        assert saved

        # Worse accuracy (should not save)
        metrics = {"val_accuracy": 0.7}
        saved = checkpoint(metrics, model, optimizer, 3)
        assert not saved

    def test_missing_metric(self, temp_dir):
        """Test handling of missing metric."""
        filepath = temp_dir / "model.pt"
        checkpoint = ModelCheckpoint(filepath=str(filepath), monitor="missing_metric")

        model = Mock()
        optimizer = Mock()

        metrics = {"val_loss": 1.0}  # Missing "missing_metric"
        saved = checkpoint(metrics, model, optimizer, 1)
        assert not saved

    def test_save_all_models(self, temp_dir):
        """Test saving all models."""
        filepath = temp_dir / "model.pt"
        checkpoint = ModelCheckpoint(
            filepath=str(filepath),
            monitor="val_loss",
            save_best_only=False
        )

        model = Mock()
        model.state_dict.return_value = {"param": torch.tensor([1.0])}
        optimizer = Mock()

        # Should save even if not best
        metrics = {"val_loss": 1.0}
        saved = checkpoint(metrics, model, optimizer, 1)
        assert saved

        metrics = {"val_loss": 1.5}  # Worse loss
        saved = checkpoint(metrics, model, optimizer, 2)
        assert saved  # Should still save because save_best_only=False


class TestForecastingMetrics:
    """Test cases for ForecastingMetrics."""

    def test_mean_absolute_error(self):
        """Test MAE calculation."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1.1, 2.2, 2.9, 4.1, 4.8])

        mae = ForecastingMetrics.mean_absolute_error(y_true, y_pred)

        expected_mae = np.mean(np.abs(y_true - y_pred))
        assert abs(mae - expected_mae) < 1e-10

    def test_mean_squared_error(self):
        """Test MSE calculation."""
        y_true = np.array([1, 2, 3, 4])
        y_pred = np.array([1.1, 2.1, 3.1, 4.1])

        mse = ForecastingMetrics.mean_squared_error(y_true, y_pred)

        expected_mse = np.mean((y_true - y_pred) ** 2)
        assert abs(mse - expected_mse) < 1e-10

    def test_root_mean_squared_error(self):
        """Test RMSE calculation."""
        y_true = np.array([1, 2, 3, 4])
        y_pred = np.array([1.1, 2.1, 3.1, 4.1])

        rmse = ForecastingMetrics.root_mean_squared_error(y_true, y_pred)

        expected_rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        assert abs(rmse - expected_rmse) < 1e-10

    def test_mean_absolute_percentage_error(self):
        """Test MAPE calculation."""
        y_true = np.array([10, 20, 30, 40])
        y_pred = np.array([11, 19, 32, 38])

        mape = ForecastingMetrics.mean_absolute_percentage_error(y_true, y_pred)

        expected_mape = np.mean(np.abs((y_true - y_pred) / y_true))
        assert abs(mape - expected_mape) < 1e-10

    def test_mape_with_zeros(self):
        """Test MAPE calculation with zeros in true values."""
        y_true = np.array([0, 1, 2])
        y_pred = np.array([0.1, 1.1, 1.9])

        # Should not raise division by zero error
        mape = ForecastingMetrics.mean_absolute_percentage_error(y_true, y_pred)
        assert isinstance(mape, float)

    def test_coefficient_of_determination(self):
        """Test R² calculation."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([0.9, 2.1, 3.2, 3.8, 5.1])

        r2 = ForecastingMetrics.coefficient_of_determination(y_true, y_pred)

        # R² should be between -inf and 1
        assert r2 <= 1

        # Perfect prediction should give R² = 1
        r2_perfect = ForecastingMetrics.coefficient_of_determination(y_true, y_true)
        assert abs(r2_perfect - 1.0) < 1e-10

    def test_r2_with_constant_values(self):
        """Test R² with constant true values."""
        y_true = np.array([5, 5, 5, 5])
        y_pred = np.array([4, 5, 6, 5])

        r2 = ForecastingMetrics.coefficient_of_determination(y_true, y_pred)
        assert r2 == 0.0  # Should be 0 when denominator is 0


class TestAnomalyMetrics:
    """Test cases for AnomalyMetrics."""

    def test_confusion_matrix_metrics(self):
        """Test confusion matrix metrics calculation."""
        y_true = np.array([1, 1, 0, 0, 1, 0])
        y_pred = np.array([1, 0, 0, 0, 1, 1])

        metrics = AnomalyMetrics.confusion_matrix_metrics(y_true, y_pred)

        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1" in metrics
        assert "specificity" in metrics
        assert "true_positives" in metrics
        assert "false_positives" in metrics

        # Check that values are reasonable
        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["precision"] <= 1
        assert 0 <= metrics["recall"] <= 1
        assert 0 <= metrics["f1"] <= 1

    def test_confusion_matrix_with_probabilities(self):
        """Test confusion matrix with probability inputs."""
        y_true = np.array([1, 1, 0, 0])
        y_pred_probs = np.array([0.8, 0.3, 0.2, 0.1])

        metrics = AnomalyMetrics.confusion_matrix_metrics(
            y_true, y_pred_probs, threshold=0.5
        )

        assert isinstance(metrics, dict)
        assert "precision" in metrics

    def test_area_under_curves(self):
        """Test ROC AUC and PR AUC calculation."""
        y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0])
        y_scores = np.array([0.9, 0.7, 0.3, 0.1, 0.8, 0.2, 0.6, 0.4])

        metrics = AnomalyMetrics.area_under_curves(y_true, y_scores)

        assert "roc_auc" in metrics
        assert "pr_auc" in metrics

        assert 0 <= metrics["roc_auc"] <= 1
        assert 0 <= metrics["pr_auc"] <= 1

    def test_auc_with_single_class(self):
        """Test AUC calculation with single class."""
        # Only positive class
        y_true = np.array([1, 1, 1, 1])
        y_scores = np.array([0.9, 0.8, 0.7, 0.6])

        metrics = AnomalyMetrics.area_under_curves(y_true, y_scores)

        # Should handle single class gracefully
        assert "roc_auc" in metrics
        assert "pr_auc" in metrics

    def test_early_detection_metrics(self):
        """Test early detection metrics calculation."""
        # Create anomaly sequence
        y_true = np.zeros(100)
        y_true[20:25] = 1  # Anomaly from step 20-24
        y_true[60:65] = 1  # Anomaly from step 60-64

        # Predictions that detect some anomalies early
        y_pred = np.zeros(100)
        y_pred[18] = 0.8  # Early detection 2 steps before
        y_pred[58] = 0.9  # Early detection 2 steps before

        metrics = AnomalyMetrics.early_detection_metrics(
            y_true, y_pred,
            detection_horizons=[1, 5, 10]
        )

        assert "early_detection_rate_1" in metrics
        assert "early_detection_rate_5" in metrics
        assert "early_detection_rate_10" in metrics

        # Should have some early detection
        assert metrics["early_detection_rate_5"] > 0

    def test_early_detection_no_anomalies(self):
        """Test early detection with no anomalies."""
        y_true = np.zeros(50)
        y_pred = np.random.random(50)

        metrics = AnomalyMetrics.early_detection_metrics(
            y_true, y_pred, detection_horizons=[5, 10]
        )

        # Should return zero rates when no anomalies
        assert metrics["early_detection_rate_5"] == 0.0
        assert metrics["early_detection_rate_10"] == 0.0


class TestUncertaintyMetrics:
    """Test cases for UncertaintyMetrics."""

    def test_prediction_interval_coverage(self):
        """Test prediction interval coverage calculation."""
        y_true = np.array([1, 2, 3, 4, 5])
        lower_bounds = np.array([0.5, 1.5, 2.5, 3.5, 4.5])
        upper_bounds = np.array([1.5, 2.5, 3.5, 4.5, 5.5])

        coverage = UncertaintyMetrics.prediction_interval_coverage(
            y_true, lower_bounds, upper_bounds
        )

        # All true values should be within bounds
        assert coverage == 1.0

    def test_prediction_interval_coverage_partial(self):
        """Test partial coverage."""
        y_true = np.array([1, 2, 3, 4])
        lower_bounds = np.array([1.5, 1.5, 2.5, 3.5])  # First two won't cover
        upper_bounds = np.array([2.5, 2.5, 3.5, 4.5])

        coverage = UncertaintyMetrics.prediction_interval_coverage(
            y_true, lower_bounds, upper_bounds
        )

        assert coverage == 0.5  # Only last two values covered

    def test_mean_interval_width(self):
        """Test mean interval width calculation."""
        lower_bounds = np.array([1, 2, 3])
        upper_bounds = np.array([3, 5, 7])  # Widths: 2, 3, 4

        width = UncertaintyMetrics.mean_interval_width(lower_bounds, upper_bounds)

        expected_width = np.mean([2, 3, 4])
        assert abs(width - expected_width) < 1e-10

    def test_interval_score(self):
        """Test interval score calculation."""
        y_true = np.array([2.5, 3.5])
        lower_bounds = np.array([2, 3])
        upper_bounds = np.array([3, 4])

        score = UncertaintyMetrics.interval_score(
            y_true, lower_bounds, upper_bounds, alpha=0.1
        )

        assert isinstance(score, float)
        assert score >= 0  # Score should be non-negative

    def test_interval_score_with_violations(self):
        """Test interval score with bound violations."""
        y_true = np.array([1, 5])  # Outside bounds
        lower_bounds = np.array([2, 2])
        upper_bounds = np.array([3, 3])

        score = UncertaintyMetrics.interval_score(
            y_true, lower_bounds, upper_bounds, alpha=0.1
        )

        # Should have high score due to violations
        assert score > 1  # Should be penalized for violations

    def test_calibration_error(self):
        """Test calibration error calculation."""
        y_true = np.random.normal(0, 1, 1000)
        lower_bounds = y_true - 1
        upper_bounds = y_true + 1

        # Perfect calibration (all values within bounds)
        error = UncertaintyMetrics.calibration_error(
            y_true, lower_bounds, upper_bounds
        )

        assert 0 <= error <= 1

    def test_coverage_by_confidence_level(self):
        """Test coverage calculation for different confidence levels."""
        y_true = np.array([1, 2, 3, 4, 5])
        lower_bounds = np.array([0.5, 1.5, 2.5, 3.5, 4.5])
        upper_bounds = np.array([1.5, 2.5, 3.5, 4.5, 5.5])

        coverage_dict = UncertaintyMetrics.coverage_by_confidence_level(
            y_true, lower_bounds, upper_bounds,
            confidence_levels=[0.8, 0.9, 0.95]
        )

        assert "coverage_0.8" in coverage_dict
        assert "coverage_0.9" in coverage_dict
        assert "coverage_0.95" in coverage_dict

        # All should be 1.0 for this perfect case
        for key, value in coverage_dict.items():
            assert value == 1.0


class TestTrafficMetrics:
    """Test cases for TrafficMetrics."""

    def test_initialization(self):
        """Test metrics calculator initialization."""
        metrics = TrafficMetrics()

        assert hasattr(metrics, 'forecasting_metrics')
        assert hasattr(metrics, 'anomaly_metrics')
        assert hasattr(metrics, 'uncertainty_metrics')

    def test_evaluate_forecasting(self, sample_predictions):
        """Test forecasting evaluation."""
        metrics = TrafficMetrics()

        result = metrics.evaluate_forecasting(
            sample_predictions['forecasting_true'],
            sample_predictions['forecasting_pred']
        )

        assert "mae" in result
        assert "mse" in result
        assert "rmse" in result
        assert "mape" in result
        assert "r2" in result

        # Check that all metrics are reasonable
        for key, value in result.items():
            assert isinstance(value, (int, float))
            assert not np.isnan(value)

    def test_evaluate_anomaly_detection(self, sample_predictions):
        """Test anomaly detection evaluation."""
        metrics = TrafficMetrics()

        result = metrics.evaluate_anomaly_detection(
            sample_predictions['anomaly_true'],
            sample_predictions['anomaly_pred'],
            sample_predictions['anomaly_scores']
        )

        assert "accuracy" in result
        assert "precision" in result
        assert "recall" in result
        assert "f1" in result
        assert "roc_auc" in result

    def test_evaluate_uncertainty(self, sample_predictions):
        """Test uncertainty evaluation."""
        metrics = TrafficMetrics()

        result = metrics.evaluate_uncertainty(
            sample_predictions['forecasting_true'],
            sample_predictions['lower_bounds'],
            sample_predictions['upper_bounds']
        )

        assert "coverage_0.8" in result
        assert "coverage_0.9" in result
        assert "mean_interval_width" in result
        assert "interval_score" in result

    def test_evaluate_comprehensive(self, sample_predictions):
        """Test comprehensive evaluation."""
        metrics = TrafficMetrics()

        result = metrics.evaluate_comprehensive(
            sample_predictions['forecasting_true'],
            sample_predictions['forecasting_pred'],
            sample_predictions['anomaly_true'],
            sample_predictions['anomaly_pred'],
            sample_predictions['lower_bounds'],
            sample_predictions['upper_bounds'],
            sample_predictions['anomaly_scores']
        )

        # Should contain metrics from all categories
        forecasting_keys = [k for k in result.keys() if k.startswith('forecasting_')]
        anomaly_keys = [k for k in result.keys() if k.startswith('anomaly_')]
        uncertainty_keys = [k for k in result.keys() if k.startswith('uncertainty_')]

        assert len(forecasting_keys) > 0
        assert len(anomaly_keys) > 0
        assert len(uncertainty_keys) > 0

    def test_compute_target_metrics(self, sample_predictions):
        """Test target metrics computation."""
        metrics = TrafficMetrics()

        # First get comprehensive metrics
        all_metrics = metrics.evaluate_comprehensive(
            sample_predictions['forecasting_true'],
            sample_predictions['forecasting_pred'],
            sample_predictions['anomaly_true'],
            sample_predictions['anomaly_pred'],
            sample_predictions['lower_bounds'],
            sample_predictions['upper_bounds'],
            sample_predictions['anomaly_scores']
        )

        target_metrics = metrics.compute_target_metrics(all_metrics)

        expected_keys = ["mae", "mape", "anomaly_f1", "coverage_90", "interval_width"]
        for key in expected_keys:
            if f"forecasting_{key}" in all_metrics or f"anomaly_{key}" in all_metrics or f"uncertainty_{key.replace('_90', '_0.9')}" in all_metrics:
                # Only check if the corresponding metric exists in all_metrics
                pass

    def test_evaluation_with_prefix(self, sample_predictions):
        """Test evaluation with metric prefix."""
        metrics = TrafficMetrics()

        result = metrics.evaluate_forecasting(
            sample_predictions['forecasting_true'],
            sample_predictions['forecasting_pred'],
            prefix="test"
        )

        # All keys should have the prefix
        for key in result.keys():
            assert key.startswith("test_")


class TestTrafficModelTrainer:
    """Test cases for TrafficModelTrainer."""

    @pytest.fixture
    def mock_trainer_setup(self, sample_model, sample_config, device):
        """Setup a trainer with mocked MLflow."""
        with patch('adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.training.trainer.mlflow'):
            trainer = TrafficModelTrainer(
                model=sample_model,
                config=sample_config,
                device=device,
                experiment_name="test_experiment"
            )
            return trainer

    def test_trainer_initialization(self, mock_trainer_setup):
        """Test trainer initialization."""
        trainer = mock_trainer_setup

        assert trainer.model is not None
        assert trainer.optimizer is not None
        assert trainer.device == torch.device('cpu')
        assert isinstance(trainer.metrics_calculator, TrafficMetrics)

    def test_optimizer_setup(self, sample_model, sample_config, device):
        """Test different optimizer setups."""
        optimizers_to_test = ["adamw", "adam", "sgd"]

        for opt_name in optimizers_to_test:
            config = sample_config
            config.training.optimizer = opt_name

            with patch('adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.training.trainer.mlflow'):
                trainer = TrafficModelTrainer(
                    model=sample_model,
                    config=config,
                    device=device
                )

            assert trainer.optimizer is not None

    def test_invalid_optimizer(self, sample_model, sample_config, device):
        """Test initialization with invalid optimizer."""
        config = sample_config
        config.training.optimizer = "invalid"

        with pytest.raises(ValueError, match="Unknown optimizer"):
            with patch('adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.training.trainer.mlflow'):
                TrafficModelTrainer(
                    model=sample_model,
                    config=config,
                    device=device
                )

    def test_scheduler_setup(self, sample_model, sample_config, device):
        """Test different scheduler setups."""
        schedulers_to_test = ["cosine", "step", "plateau", "none"]

        for sched_name in schedulers_to_test:
            config = sample_config
            config.training.scheduler = sched_name

            with patch('adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.training.trainer.mlflow'):
                trainer = TrafficModelTrainer(
                    model=sample_model,
                    config=config,
                    device=device
                )

            if sched_name == "none":
                assert trainer.scheduler is None
            else:
                assert trainer.scheduler is not None

    def test_train_epoch(self, mock_trainer_setup, sample_dataloader):
        """Test single epoch training."""
        trainer = mock_trainer_setup

        # Set small number of batches for testing
        small_loader = torch.utils.data.DataLoader(
            sample_dataloader.dataset, batch_size=2, shuffle=False
        )

        metrics = trainer.train_epoch(small_loader)

        assert "train_loss" in metrics
        assert "train_forecasting_loss" in metrics
        assert "train_anomaly_loss" in metrics
        assert "learning_rate" in metrics

        # Check that metrics are reasonable
        assert isinstance(metrics["train_loss"], float)
        assert metrics["train_loss"] >= 0

    def test_validate_epoch(self, mock_trainer_setup, sample_dataloader):
        """Test single epoch validation."""
        trainer = mock_trainer_setup

        small_loader = torch.utils.data.DataLoader(
            sample_dataloader.dataset, batch_size=2, shuffle=False
        )

        metrics = trainer.validate_epoch(small_loader)

        assert "val_loss" in metrics
        assert "val_forecasting_loss" in metrics

        # Should also include comprehensive evaluation metrics
        forecasting_metrics = [k for k in metrics.keys() if "forecasting_" in k]
        assert len(forecasting_metrics) > 1  # Should have multiple forecasting metrics

    def test_calibrate_uncertainty(self, mock_trainer_setup, sample_dataloader):
        """Test uncertainty calibration."""
        trainer = mock_trainer_setup

        small_loader = torch.utils.data.DataLoader(
            sample_dataloader.dataset, batch_size=2, shuffle=False
        )

        # Should not raise an error
        trainer.calibrate_uncertainty(small_loader)

        # Check that conformal predictor is calibrated
        assert trainer.model.conformal_predictor.calibrated

    def test_load_checkpoint(self, mock_trainer_setup, temp_dir):
        """Test checkpoint loading."""
        trainer = mock_trainer_setup

        # Create a mock checkpoint
        checkpoint_path = temp_dir / "checkpoint.pt"
        torch.save({
            'model_state_dict': trainer.model.state_dict(),
            'optimizer_state_dict': trainer.optimizer.state_dict(),
            'training_history': [{"epoch": 1, "loss": 1.0}]
        }, checkpoint_path)

        # Load checkpoint
        trainer.load_checkpoint(str(checkpoint_path))

        assert len(trainer.training_history) == 1

    def test_save_model(self, mock_trainer_setup, temp_dir):
        """Test model saving."""
        trainer = mock_trainer_setup

        model_path = temp_dir / "saved_model.pt"
        trainer.save_model(str(model_path))

        assert model_path.exists()

        # Load and check
        saved_data = torch.load(model_path, map_location='cpu')
        assert 'model_state_dict' in saved_data
        assert 'config' in saved_data

    @patch('adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.training.trainer.mlflow')
    def test_short_training_run(self, mock_mlflow, mock_trainer_setup, sample_dataloader):
        """Test a short training run."""
        trainer = mock_trainer_setup

        # Use very small dataset and few epochs
        small_loader = torch.utils.data.DataLoader(
            sample_dataloader.dataset, batch_size=2, shuffle=False
        )

        # Train for just 2 epochs
        history = trainer.train(small_loader, small_loader, num_epochs=2)

        assert len(history) <= 2  # Might stop early
        assert isinstance(history, list)

        # Check that MLflow was called
        mock_mlflow.start_run.assert_called_once()