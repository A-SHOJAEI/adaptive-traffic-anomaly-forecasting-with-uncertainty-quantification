"""
Comprehensive evaluation metrics for traffic forecasting, anomaly detection,
and uncertainty quantification.
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    mean_absolute_error, mean_squared_error
)
from sklearn.calibration import calibration_curve

logger = logging.getLogger(__name__)


class ForecastingMetrics:
    """Metrics for time series forecasting evaluation."""

    @staticmethod
    def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Error (MAE).

        Args:
            y_true: True values.
            y_pred: Predicted values.

        Returns:
            MAE value.
        """
        return float(np.mean(np.abs(y_true - y_pred)))

    @staticmethod
    def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Squared Error (MSE).

        Args:
            y_true: True values.
            y_pred: Predicted values.

        Returns:
            MSE value.
        """
        return float(np.mean((y_true - y_pred) ** 2))

    @staticmethod
    def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Root Mean Squared Error (RMSE).

        Args:
            y_true: True values.
            y_pred: Predicted values.

        Returns:
            RMSE value.
        """
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    @staticmethod
    def mean_absolute_percentage_error(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        epsilon: float = 1e-8
    ) -> float:
        """Calculate Mean Absolute Percentage Error (MAPE).

        Args:
            y_true: True values.
            y_pred: Predicted values.
            epsilon: Small constant to avoid division by zero.

        Returns:
            MAPE value.
        """
        denominator = np.maximum(np.abs(y_true), epsilon)
        return float(np.mean(np.abs((y_true - y_pred) / denominator)))

    @staticmethod
    def symmetric_mean_absolute_percentage_error(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        epsilon: float = 1e-8
    ) -> float:
        """Calculate Symmetric Mean Absolute Percentage Error (SMAPE).

        Args:
            y_true: True values.
            y_pred: Predicted values.
            epsilon: Small constant to avoid division by zero.

        Returns:
            SMAPE value.
        """
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2 + epsilon
        return float(np.mean(np.abs(y_true - y_pred) / denominator))

    @staticmethod
    def normalized_root_mean_squared_error(
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> float:
        """Calculate Normalized RMSE (NRMSE).

        Args:
            y_true: True values.
            y_pred: Predicted values.

        Returns:
            NRMSE value.
        """
        rmse = ForecastingMetrics.root_mean_squared_error(y_true, y_pred)
        y_range = np.max(y_true) - np.min(y_true)
        if y_range == 0:
            return 0.0
        return float(rmse / y_range)

    @staticmethod
    def coefficient_of_determination(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate coefficient of determination (R²).

        Args:
            y_true: True values.
            y_pred: Predicted values.

        Returns:
            R² value.
        """
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        if ss_tot == 0:
            return 0.0
        return float(1 - (ss_res / ss_tot))


class AnomalyMetrics:
    """Metrics for anomaly detection evaluation."""

    @staticmethod
    def confusion_matrix_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """Calculate confusion matrix based metrics.

        Args:
            y_true: True binary labels.
            y_pred: Predicted probabilities or binary labels.
            threshold: Threshold for converting probabilities to binary.

        Returns:
            Dictionary with confusion matrix metrics.
        """
        # Convert probabilities to binary if needed
        if y_pred.dtype == float and np.all((y_pred >= 0) & (y_pred <= 1)):
            y_pred_binary = (y_pred >= threshold).astype(int)
        else:
            y_pred_binary = y_pred.astype(int)

        y_true_binary = y_true.astype(int)

        # Calculate metrics
        accuracy = accuracy_score(y_true_binary, y_pred_binary)
        precision = precision_score(y_true_binary, y_pred_binary, zero_division=0)
        recall = recall_score(y_true_binary, y_pred_binary, zero_division=0)
        f1 = f1_score(y_true_binary, y_pred_binary, zero_division=0)

        # Confusion matrix - handle single-class case
        cm = confusion_matrix(y_true_binary, y_pred_binary)
        if cm.size == 1:
            # Only one class present in both y_true and y_pred
            unique_label = np.unique(y_true_binary)[0]
            if unique_label == 0:
                tn, fp, fn, tp = int(cm[0, 0]), 0, 0, 0
            else:
                tn, fp, fn, tp = 0, 0, 0, int(cm[0, 0])
        elif cm.shape == (1, 2):
            # True has 1 class, pred has 2
            tn, fp = int(cm[0, 0]), int(cm[0, 1])
            fn, tp = 0, 0
        elif cm.shape == (2, 1):
            tn, fn = int(cm[0, 0]), int(cm[1, 0])
            fp, tp = 0, 0
        else:
            tn, fp, fn, tp = cm.ravel()

        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sensitivity = recall  # Same as recall

        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "specificity": float(specificity),
            "sensitivity": float(sensitivity),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "true_negatives": int(tn),
            "false_negatives": int(fn)
        }

    @staticmethod
    def area_under_curves(
        y_true: np.ndarray,
        y_scores: np.ndarray
    ) -> Dict[str, float]:
        """Calculate ROC AUC and PR AUC.

        Args:
            y_true: True binary labels.
            y_scores: Predicted scores/probabilities.

        Returns:
            Dictionary with AUC metrics.
        """
        try:
            roc_auc = roc_auc_score(y_true, y_scores)
        except ValueError:
            # Handle case where only one class is present
            roc_auc = 0.5

        try:
            pr_auc = average_precision_score(y_true, y_scores)
        except ValueError:
            # Handle case where only one class is present
            pr_auc = np.mean(y_true)

        return {
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc)
        }

    @staticmethod
    def early_detection_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
        detection_horizons: List[int] = None
    ) -> Dict[str, float]:
        """Calculate early detection metrics.

        Args:
            y_true: True anomaly labels with shape (time_steps,).
            y_pred: Predicted anomaly scores with shape (time_steps,).
            timestamps: Optional timestamp array.
            detection_horizons: List of detection horizons in time steps.

        Returns:
            Dictionary with early detection metrics.
        """
        if detection_horizons is None:
            detection_horizons = [1, 5, 10, 15]

        metrics = {}

        # Find actual anomaly start times
        anomaly_starts = []
        in_anomaly = False
        for i, label in enumerate(y_true):
            if label == 1 and not in_anomaly:
                anomaly_starts.append(i)
                in_anomaly = True
            elif label == 0:
                in_anomaly = False

        if not anomaly_starts:
            # No anomalies to detect
            for horizon in detection_horizons:
                metrics[f"early_detection_rate_{horizon}"] = 0.0
                metrics[f"false_positive_rate_{horizon}"] = 0.0
            return metrics

        for horizon in detection_horizons:
            early_detections = 0
            total_anomalies = len(anomaly_starts)

            for start_idx in anomaly_starts:
                # Check if anomaly was detected within horizon before start
                check_start = max(0, start_idx - horizon)
                if np.any(y_pred[check_start:start_idx] > 0.5):
                    early_detections += 1

            early_detection_rate = early_detections / total_anomalies

            # Calculate false positive rate for this horizon
            # (predictions that don't lead to actual anomalies)
            total_predictions = np.sum(y_pred > 0.5)
            if total_predictions > 0:
                # Count predictions that are not followed by anomalies within horizon
                false_positives = 0
                for i in range(len(y_pred) - horizon):
                    if y_pred[i] > 0.5:
                        if not np.any(y_true[i:i + horizon] == 1):
                            false_positives += 1
                false_positive_rate = false_positives / total_predictions
            else:
                false_positive_rate = 0.0

            metrics[f"early_detection_rate_{horizon}"] = float(early_detection_rate)
            metrics[f"false_positive_rate_{horizon}"] = float(false_positive_rate)

        return metrics


class UncertaintyMetrics:
    """Metrics for uncertainty quantification evaluation."""

    @staticmethod
    def prediction_interval_coverage(
        y_true: np.ndarray,
        lower_bounds: np.ndarray,
        upper_bounds: np.ndarray,
        confidence_level: float = 0.9
    ) -> float:
        """Calculate prediction interval coverage.

        Args:
            y_true: True values.
            lower_bounds: Lower bounds of prediction intervals.
            upper_bounds: Upper bounds of prediction intervals.
            confidence_level: Expected confidence level.

        Returns:
            Coverage probability.
        """
        within_intervals = (y_true >= lower_bounds) & (y_true <= upper_bounds)
        coverage = np.mean(within_intervals)
        return float(coverage)

    @staticmethod
    def mean_interval_width(
        lower_bounds: np.ndarray,
        upper_bounds: np.ndarray
    ) -> float:
        """Calculate mean prediction interval width.

        Args:
            lower_bounds: Lower bounds of prediction intervals.
            upper_bounds: Upper bounds of prediction intervals.

        Returns:
            Mean interval width.
        """
        widths = upper_bounds - lower_bounds
        return float(np.mean(widths))

    @staticmethod
    def interval_score(
        y_true: np.ndarray,
        lower_bounds: np.ndarray,
        upper_bounds: np.ndarray,
        alpha: float = 0.1
    ) -> float:
        """Calculate interval score for uncertainty evaluation.

        Args:
            y_true: True values.
            lower_bounds: Lower bounds of prediction intervals.
            upper_bounds: Upper bounds of prediction intervals.
            alpha: Miscoverage level (1-alpha is target coverage).

        Returns:
            Interval score (lower is better).
        """
        width = upper_bounds - lower_bounds
        lower_penalty = (2 / alpha) * (lower_bounds - y_true) * (y_true < lower_bounds)
        upper_penalty = (2 / alpha) * (y_true - upper_bounds) * (y_true > upper_bounds)
        score = width + lower_penalty + upper_penalty
        return float(np.mean(score))

    @staticmethod
    def calibration_error(
        y_true: np.ndarray,
        lower_bounds: np.ndarray,
        upper_bounds: np.ndarray,
        n_bins: int = 10
    ) -> float:
        """Calculate calibration error for prediction intervals.

        Args:
            y_true: True values.
            lower_bounds: Lower bounds of prediction intervals.
            upper_bounds: Upper bounds of prediction intervals.
            n_bins: Number of bins for calibration curve.

        Returns:
            Calibration error.
        """
        # Calculate coverage for each prediction
        within_intervals = (y_true >= lower_bounds) & (y_true <= upper_bounds)

        # Calculate interval widths as a proxy for confidence
        widths = upper_bounds - lower_bounds
        min_width, max_width = np.min(widths), np.max(widths)

        if min_width == max_width:
            return 0.0

        # Normalize widths to [0, 1] and use as confidence scores
        confidence_scores = (widths - min_width) / (max_width - min_width)

        # Calculate calibration curve
        try:
            fraction_of_positives, mean_predicted_value = calibration_curve(
                within_intervals.astype(int),
                confidence_scores,
                n_bins=n_bins,
                strategy='uniform'
            )
            calibration_err = np.mean(np.abs(fraction_of_positives - mean_predicted_value))
            return float(calibration_err)
        except ValueError:
            return 0.0

    @staticmethod
    def coverage_by_confidence_level(
        y_true: np.ndarray,
        lower_bounds: np.ndarray,
        upper_bounds: np.ndarray,
        confidence_levels: List[float] = None
    ) -> Dict[str, float]:
        """Calculate coverage for different confidence levels.

        Args:
            y_true: True values.
            lower_bounds: Lower bounds of prediction intervals.
            upper_bounds: Upper bounds of prediction intervals.
            confidence_levels: List of confidence levels to evaluate.

        Returns:
            Dictionary mapping confidence levels to coverage probabilities.
        """
        if confidence_levels is None:
            confidence_levels = [0.8, 0.9, 0.95, 0.99]

        coverage_dict = {}
        for level in confidence_levels:
            # Calculate coverage for this confidence level
            # Note: This assumes the intervals are already computed for different levels
            # In practice, you would need intervals for each confidence level
            coverage = UncertaintyMetrics.prediction_interval_coverage(
                y_true, lower_bounds, upper_bounds, level
            )
            coverage_dict[f"coverage_{level}"] = coverage

        return coverage_dict


class TrafficMetrics:
    """Comprehensive metrics for traffic forecasting with anomaly detection."""

    def __init__(self):
        """Initialize traffic metrics calculator."""
        self.forecasting_metrics = ForecastingMetrics()
        self.anomaly_metrics = AnomalyMetrics()
        self.uncertainty_metrics = UncertaintyMetrics()

    def evaluate_forecasting(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        prefix: str = ""
    ) -> Dict[str, float]:
        """Evaluate forecasting performance.

        Args:
            y_true: True values.
            y_pred: Predicted values.
            prefix: Optional prefix for metric names.

        Returns:
            Dictionary with forecasting metrics.
        """
        metrics = {}

        # Add prefix if provided
        def add_prefix(name: str) -> str:
            return f"{prefix}_{name}" if prefix else name

        # Calculate all forecasting metrics
        metrics[add_prefix("mae")] = self.forecasting_metrics.mean_absolute_error(
            y_true, y_pred
        )
        metrics[add_prefix("mse")] = self.forecasting_metrics.mean_squared_error(
            y_true, y_pred
        )
        metrics[add_prefix("rmse")] = self.forecasting_metrics.root_mean_squared_error(
            y_true, y_pred
        )
        metrics[add_prefix("mape")] = self.forecasting_metrics.mean_absolute_percentage_error(
            y_true, y_pred
        )
        metrics[add_prefix("smape")] = self.forecasting_metrics.symmetric_mean_absolute_percentage_error(
            y_true, y_pred
        )
        metrics[add_prefix("nrmse")] = self.forecasting_metrics.normalized_root_mean_squared_error(
            y_true, y_pred
        )
        metrics[add_prefix("r2")] = self.forecasting_metrics.coefficient_of_determination(
            y_true, y_pred
        )

        return metrics

    def evaluate_anomaly_detection(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_scores: Optional[np.ndarray] = None,
        threshold: float = 0.5,
        detection_horizons: List[int] = None,
        prefix: str = ""
    ) -> Dict[str, float]:
        """Evaluate anomaly detection performance.

        Args:
            y_true: True binary labels.
            y_pred: Predicted probabilities or binary labels.
            y_scores: Optional prediction scores for AUC calculation.
            threshold: Threshold for binary classification.
            detection_horizons: List of early detection horizons.
            prefix: Optional prefix for metric names.

        Returns:
            Dictionary with anomaly detection metrics.
        """
        metrics = {}

        # Add prefix if provided
        def add_prefix(name: str) -> str:
            return f"{prefix}_{name}" if prefix else name

        # Confusion matrix metrics
        cm_metrics = self.anomaly_metrics.confusion_matrix_metrics(
            y_true, y_pred, threshold
        )
        for key, value in cm_metrics.items():
            metrics[add_prefix(key)] = value

        # AUC metrics
        if y_scores is not None:
            auc_metrics = self.anomaly_metrics.area_under_curves(y_true, y_scores)
            for key, value in auc_metrics.items():
                metrics[add_prefix(key)] = value

        # Early detection metrics
        if detection_horizons:
            early_metrics = self.anomaly_metrics.early_detection_metrics(
                y_true, y_pred if y_scores is None else y_scores,
                detection_horizons=detection_horizons
            )
            for key, value in early_metrics.items():
                metrics[add_prefix(key)] = value

        return metrics

    def evaluate_uncertainty(
        self,
        y_true: np.ndarray,
        lower_bounds: np.ndarray,
        upper_bounds: np.ndarray,
        confidence_levels: List[float] = None,
        prefix: str = ""
    ) -> Dict[str, float]:
        """Evaluate uncertainty quantification performance.

        Args:
            y_true: True values.
            lower_bounds: Lower bounds of prediction intervals.
            upper_bounds: Upper bounds of prediction intervals.
            confidence_levels: List of confidence levels to evaluate.
            prefix: Optional prefix for metric names.

        Returns:
            Dictionary with uncertainty metrics.
        """
        metrics = {}

        # Add prefix if provided
        def add_prefix(name: str) -> str:
            return f"{prefix}_{name}" if prefix else name

        if confidence_levels is None:
            confidence_levels = [0.8, 0.9, 0.95]

        # Coverage metrics for different confidence levels
        coverage_metrics = self.uncertainty_metrics.coverage_by_confidence_level(
            y_true, lower_bounds, upper_bounds, confidence_levels
        )
        for key, value in coverage_metrics.items():
            metrics[add_prefix(key)] = value

        # Interval metrics
        metrics[add_prefix("mean_interval_width")] = \
            self.uncertainty_metrics.mean_interval_width(lower_bounds, upper_bounds)

        metrics[add_prefix("interval_score")] = \
            self.uncertainty_metrics.interval_score(y_true, lower_bounds, upper_bounds)

        metrics[add_prefix("calibration_error")] = \
            self.uncertainty_metrics.calibration_error(y_true, lower_bounds, upper_bounds)

        return metrics

    def evaluate_comprehensive(
        self,
        forecasting_true: np.ndarray,
        forecasting_pred: np.ndarray,
        anomaly_true: np.ndarray,
        anomaly_pred: np.ndarray,
        lower_bounds: np.ndarray,
        upper_bounds: np.ndarray,
        anomaly_scores: Optional[np.ndarray] = None,
        confidence_levels: List[float] = None,
        detection_horizons: List[int] = None
    ) -> Dict[str, float]:
        """Comprehensive evaluation of all model components.

        Args:
            forecasting_true: True forecasting values.
            forecasting_pred: Predicted forecasting values.
            anomaly_true: True anomaly labels.
            anomaly_pred: Predicted anomaly labels.
            lower_bounds: Lower bounds for uncertainty.
            upper_bounds: Upper bounds for uncertainty.
            anomaly_scores: Optional anomaly scores for AUC.
            confidence_levels: Confidence levels for uncertainty evaluation.
            detection_horizons: Early detection horizons.

        Returns:
            Dictionary with comprehensive metrics.
        """
        all_metrics = {}

        # Forecasting metrics
        forecasting_metrics = self.evaluate_forecasting(
            forecasting_true, forecasting_pred, prefix="forecasting"
        )
        all_metrics.update(forecasting_metrics)

        # Anomaly detection metrics
        anomaly_metrics = self.evaluate_anomaly_detection(
            anomaly_true, anomaly_pred, anomaly_scores,
            detection_horizons=detection_horizons,
            prefix="anomaly"
        )
        all_metrics.update(anomaly_metrics)

        # Uncertainty quantification metrics
        uncertainty_metrics = self.evaluate_uncertainty(
            forecasting_true, lower_bounds, upper_bounds,
            confidence_levels=confidence_levels,
            prefix="uncertainty"
        )
        all_metrics.update(uncertainty_metrics)

        return all_metrics

    def compute_target_metrics(self, metrics: Dict[str, float]) -> Dict[str, float]:
        """Extract target metrics for comparison with objectives.

        Args:
            metrics: Full metrics dictionary.

        Returns:
            Dictionary with target metrics only.
        """
        target_metrics = {}

        # Map to target metric names
        metric_mapping = {
            "mae": "forecasting_mae",
            "mape": "forecasting_mape",
            "anomaly_f1": "anomaly_f1",
            "coverage_90": "uncertainty_coverage_0.9",
            "interval_width": "uncertainty_mean_interval_width"
        }

        for target_name, metric_name in metric_mapping.items():
            if metric_name in metrics:
                target_metrics[target_name] = metrics[metric_name]

        # Calculate early detection minutes (assuming 5-minute intervals)
        early_detection_keys = [k for k in metrics.keys() if "early_detection_rate" in k]
        if early_detection_keys:
            # Find the horizon with best early detection rate
            best_rate = 0
            best_horizon = 0
            for key in early_detection_keys:
                horizon = int(key.split("_")[-1])
                rate = metrics[key]
                if rate > best_rate:
                    best_rate = rate
                    best_horizon = horizon

            # Convert to minutes (assuming 5-minute intervals)
            target_metrics["early_detection_minutes"] = best_horizon * 5

        return target_metrics

    def log_metrics(self, metrics: Dict[str, float], logger_instance=None) -> None:
        """Log metrics in a formatted way.

        Args:
            metrics: Metrics dictionary.
            logger_instance: Optional logger instance.
        """
        if logger_instance is None:
            logger_instance = logger

        # Group metrics by category
        forecasting_metrics = {k: v for k, v in metrics.items() if k.startswith("forecasting")}
        anomaly_metrics = {k: v for k, v in metrics.items() if k.startswith("anomaly")}
        uncertainty_metrics = {k: v for k, v in metrics.items() if k.startswith("uncertainty")}

        logger_instance.info("=== Forecasting Metrics ===")
        for key, value in forecasting_metrics.items():
            logger_instance.info(f"{key}: {value:.4f}")

        logger_instance.info("=== Anomaly Detection Metrics ===")
        for key, value in anomaly_metrics.items():
            if isinstance(value, (int, float)):
                logger_instance.info(f"{key}: {value:.4f}")

        logger_instance.info("=== Uncertainty Metrics ===")
        for key, value in uncertainty_metrics.items():
            logger_instance.info(f"{key}: {value:.4f}")

        # Log target metrics
        target_metrics = self.compute_target_metrics(metrics)
        if target_metrics:
            logger_instance.info("=== Target Metrics ===")
            for key, value in target_metrics.items():
                logger_instance.info(f"{key}: {value:.4f}")