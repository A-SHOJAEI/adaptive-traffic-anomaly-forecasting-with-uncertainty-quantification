"""Data preprocessing utilities for traffic data."""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.preprocessing import StandardScaler, RobustScaler
from torch_geometric.utils import dense_to_sparse

logger = logging.getLogger(__name__)


class TrafficDataPreprocessor:
    """Preprocesses traffic data for spatio-temporal analysis."""

    def __init__(
        self,
        normalization_method: str = "standard",
        missing_value_threshold: float = 0.3,
        distance_threshold: float = 0.1,
        top_k_neighbors: int = 10
    ):
        """Initialize the preprocessor.

        Args:
            normalization_method: Method for data normalization ('standard' or 'robust').
            missing_value_threshold: Maximum allowed missing value ratio.
            distance_threshold: Threshold for spatial adjacency.
            top_k_neighbors: Number of top neighbors to consider.
        """
        self.normalization_method = normalization_method
        self.missing_value_threshold = missing_value_threshold
        self.distance_threshold = distance_threshold
        self.top_k_neighbors = top_k_neighbors

        if normalization_method == "standard":
            self.scaler = StandardScaler()
        elif normalization_method == "robust":
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown normalization method: {normalization_method}")

        self._fitted = False

    def handle_missing_values(
        self,
        data: np.ndarray,
        method: str = "interpolation"
    ) -> np.ndarray:
        """Handle missing values in traffic data.

        Args:
            data: Traffic data with shape (time_steps, num_sensors).
            method: Method for handling missing values ('interpolation', 'forward_fill').

        Returns:
            Data with missing values handled.

        Raises:
            ValueError: If too many values are missing.
        """
        # Check missing value ratio
        missing_ratio = np.isnan(data).sum() / data.size
        if missing_ratio > self.missing_value_threshold:
            raise ValueError(
                f"Too many missing values: {missing_ratio:.3f} > "
                f"{self.missing_value_threshold}"
            )

        df = pd.DataFrame(data)

        if method == "interpolation":
            # Use linear interpolation
            df = df.interpolate(method='linear', axis=0)
            # Fill remaining NaN values with forward/backward fill
            df = df.ffill().bfill()
        elif method == "forward_fill":
            df = df.ffill().bfill()
        else:
            raise ValueError(f"Unknown missing value method: {method}")

        logger.info(f"Handled missing values using {method}")
        return df.values

    def create_spatial_graph(
        self,
        coordinates: np.ndarray,
        method: str = "distance"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create spatial adjacency graph from sensor coordinates.

        Args:
            coordinates: Sensor coordinates with shape (num_sensors, 2).
            method: Method for graph construction ('distance', 'knn').

        Returns:
            Tuple of (edge_index, edge_weights).
        """
        num_sensors = coordinates.shape[0]

        if method == "distance":
            # Calculate pairwise distances
            distances = np.sqrt(
                np.sum((coordinates[:, None] - coordinates[None, :]) ** 2, axis=2)
            )

            # Create adjacency matrix based on distance threshold
            adjacency = (distances <= self.distance_threshold).astype(float)

            # Remove self-loops
            np.fill_diagonal(adjacency, 0)

            # Use inverse distance as weights
            with np.errstate(divide='ignore', invalid='ignore'):
                weights = np.where(distances > 0, 1.0 / distances, 0)
                weights = weights * adjacency

        elif method == "knn":
            # Use k-nearest neighbors
            distances = np.sqrt(
                np.sum((coordinates[:, None] - coordinates[None, :]) ** 2, axis=2)
            )

            adjacency = np.zeros((num_sensors, num_sensors))
            weights = np.zeros((num_sensors, num_sensors))

            for i in range(num_sensors):
                # Get k nearest neighbors (excluding self)
                neighbor_indices = np.argsort(distances[i])[1:self.top_k_neighbors + 1]
                adjacency[i, neighbor_indices] = 1

                # Use inverse distance as weights
                neighbor_distances = distances[i, neighbor_indices]
                weights[i, neighbor_indices] = 1.0 / (neighbor_distances + 1e-8)

        else:
            raise ValueError(f"Unknown graph construction method: {method}")

        # Convert to sparse format and then to edge_index
        adj_sparse = sparse.csr_matrix(adjacency)
        edge_index, edge_weights = dense_to_sparse(torch.from_numpy(weights).float())

        logger.info(
            f"Created spatial graph with {len(edge_index[0])} edges using {method}"
        )

        return edge_index, edge_weights

    def add_temporal_features(
        self,
        timestamps: pd.DatetimeIndex,
        features: List[str] = None
    ) -> np.ndarray:
        """Add temporal features to the data.

        Args:
            timestamps: Datetime index for the data.
            features: List of temporal features to extract.

        Returns:
            Temporal features array with shape (time_steps, num_features).
        """
        if features is None:
            features = ["hour", "day_of_week", "month"]

        temporal_data = []

        if "hour" in features:
            # Cyclical encoding for hour
            hour = timestamps.hour
            temporal_data.extend([
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24)
            ])

        if "day_of_week" in features:
            # Cyclical encoding for day of week
            day_of_week = timestamps.dayofweek
            temporal_data.extend([
                np.sin(2 * np.pi * day_of_week / 7),
                np.cos(2 * np.pi * day_of_week / 7)
            ])

        if "month" in features:
            # Cyclical encoding for month
            month = timestamps.month
            temporal_data.extend([
                np.sin(2 * np.pi * month / 12),
                np.cos(2 * np.pi * month / 12)
            ])

        if "is_weekend" in features:
            is_weekend = (timestamps.dayofweek >= 5).astype(float)
            temporal_data.append(is_weekend)

        if "is_holiday" in features:
            # Simplified holiday detection (you might want to use a proper calendar)
            is_holiday = np.zeros(len(timestamps))
            temporal_data.append(is_holiday)

        temporal_features = np.column_stack(temporal_data)
        logger.info(f"Created temporal features: {features}")

        return temporal_features

    def create_sequences(
        self,
        data: np.ndarray,
        temporal_features: Optional[np.ndarray] = None,
        sequence_length: int = 12,
        prediction_horizon: int = 12
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Create sequences for time series forecasting.

        Args:
            data: Traffic data with shape (time_steps, num_sensors).
            temporal_features: Optional temporal features.
            sequence_length: Length of input sequences.
            prediction_horizon: Length of prediction horizon.

        Returns:
            Tuple of (X, y, temporal_X) where:
            - X: Input sequences (num_samples, sequence_length, num_sensors)
            - y: Target sequences (num_samples, prediction_horizon, num_sensors)
            - temporal_X: Temporal features for input sequences (if provided)
        """
        num_samples = len(data) - sequence_length - prediction_horizon + 1
        num_sensors = data.shape[1]

        if num_samples <= 0:
            raise ValueError(
                f"Not enough data for sequences. Need at least "
                f"{sequence_length + prediction_horizon} time steps, "
                f"got {len(data)}"
            )

        X = np.zeros((num_samples, sequence_length, num_sensors))
        y = np.zeros((num_samples, prediction_horizon, num_sensors))

        for i in range(num_samples):
            X[i] = data[i:i + sequence_length]
            y[i] = data[i + sequence_length:i + sequence_length + prediction_horizon]

        temporal_X = None
        if temporal_features is not None:
            num_temporal_features = temporal_features.shape[1]
            temporal_X = np.zeros((num_samples, sequence_length, num_temporal_features))
            for i in range(num_samples):
                temporal_X[i] = temporal_features[i:i + sequence_length]

        logger.info(
            f"Created {num_samples} sequences with length {sequence_length} "
            f"and prediction horizon {prediction_horizon}"
        )

        return X, y, temporal_X

    def normalize_data(
        self,
        data: np.ndarray,
        fit: bool = True
    ) -> np.ndarray:
        """Normalize traffic data.

        Args:
            data: Traffic data to normalize.
            fit: Whether to fit the scaler.

        Returns:
            Normalized data.
        """
        original_shape = data.shape
        data_flat = data.reshape(-1, original_shape[-1])

        if fit:
            normalized_flat = self.scaler.fit_transform(data_flat)
            self._fitted = True
            logger.info(f"Fitted {self.normalization_method} scaler")
        else:
            if not self._fitted:
                raise ValueError("Scaler not fitted. Call with fit=True first.")
            normalized_flat = self.scaler.transform(data_flat)

        normalized = normalized_flat.reshape(original_shape)
        return normalized

    def inverse_normalize_data(self, data: np.ndarray) -> np.ndarray:
        """Inverse normalize data.

        Args:
            data: Normalized data to inverse transform.

        Returns:
            Original scale data.
        """
        if not self._fitted:
            raise ValueError("Scaler not fitted.")

        original_shape = data.shape
        data_flat = data.reshape(-1, original_shape[-1])
        denormalized_flat = self.scaler.inverse_transform(data_flat)
        denormalized = denormalized_flat.reshape(original_shape)

        return denormalized

    def create_anomaly_labels(
        self,
        data: np.ndarray,
        method: str = "statistical",
        threshold_std: float = 3.0
    ) -> np.ndarray:
        """Create anomaly labels for traffic data.

        Args:
            data: Traffic data with shape (time_steps, num_sensors).
            method: Method for anomaly detection ('statistical', 'iqr').
            threshold_std: Threshold in standard deviations for statistical method.

        Returns:
            Binary anomaly labels with shape (time_steps, num_sensors).
        """
        if method == "statistical":
            # Use z-score for anomaly detection
            mean = np.nanmean(data, axis=0)
            std = np.nanstd(data, axis=0)
            z_scores = np.abs((data - mean) / (std + 1e-8))
            anomalies = z_scores > threshold_std

        elif method == "iqr":
            # Use Interquartile Range for anomaly detection
            q1 = np.nanpercentile(data, 25, axis=0)
            q3 = np.nanpercentile(data, 75, axis=0)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            anomalies = (data < lower_bound) | (data > upper_bound)

        else:
            raise ValueError(f"Unknown anomaly detection method: {method}")

        logger.info(
            f"Created anomaly labels using {method}: "
            f"{np.sum(anomalies)} anomalies out of {anomalies.size} points "
            f"({np.sum(anomalies) / anomalies.size * 100:.2f}%)"
        )

        return anomalies.astype(float)

    def split_data(
        self,
        *arrays,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ) -> List[Tuple]:
        """Split data into train/validation/test sets.

        Args:
            *arrays: Arrays to split.
            train_ratio: Ratio for training set.
            val_ratio: Ratio for validation set.
            test_ratio: Ratio for test set.

        Returns:
            List of tuples with splits for each array.
        """
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Ratios must sum to 1.0")

        num_samples = len(arrays[0])
        train_end = int(num_samples * train_ratio)
        val_end = int(num_samples * (train_ratio + val_ratio))

        splits = []
        for array in arrays:
            if array is None:
                splits.append((None, None, None))
            else:
                train_split = array[:train_end]
                val_split = array[train_end:val_end]
                test_split = array[val_end:]
                splits.append((train_split, val_split, test_split))

        logger.info(
            f"Split data: train={train_end}, val={val_end - train_end}, "
            f"test={num_samples - val_end}"
        )

        return splits