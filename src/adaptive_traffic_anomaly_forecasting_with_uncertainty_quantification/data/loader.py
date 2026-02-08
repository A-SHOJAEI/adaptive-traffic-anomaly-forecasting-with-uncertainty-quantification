"""Data loader for PEMS-BAY traffic dataset."""

import logging
import os
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Data, Batch

from .preprocessing import TrafficDataPreprocessor

logger = logging.getLogger(__name__)


class TrafficDataset(Dataset):
    """Dataset class for traffic forecasting with anomaly detection."""

    def __init__(
        self,
        sequences: np.ndarray,
        targets: np.ndarray,
        anomaly_labels: np.ndarray,
        temporal_features: Optional[np.ndarray] = None,
        edge_index: Optional[torch.Tensor] = None,
        edge_weights: Optional[torch.Tensor] = None
    ):
        """Initialize the traffic dataset.

        Args:
            sequences: Input sequences with shape (num_samples, seq_len, num_sensors).
            targets: Target sequences with shape (num_samples, pred_horizon, num_sensors).
            anomaly_labels: Anomaly labels with shape (num_samples, pred_horizon, num_sensors).
            temporal_features: Temporal features with shape (num_samples, seq_len, num_temp_features).
            edge_index: Graph edge indices.
            edge_weights: Graph edge weights.
        """
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)
        self.anomaly_labels = torch.FloatTensor(anomaly_labels)
        self.temporal_features = None
        if temporal_features is not None:
            self.temporal_features = torch.FloatTensor(temporal_features)

        self.edge_index = edge_index
        self.edge_weights = edge_weights

        self.num_samples = len(sequences)
        self.num_sensors = sequences.shape[-1]

    def __len__(self) -> int:
        """Return the number of samples."""
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample.

        Args:
            idx: Sample index.

        Returns:
            Dictionary containing sample data.
        """
        sample = {
            'x': self.sequences[idx],
            'y': self.targets[idx],
            'anomaly_labels': self.anomaly_labels[idx]
        }

        if self.temporal_features is not None:
            sample['temporal_features'] = self.temporal_features[idx]

        if self.edge_index is not None:
            sample['edge_index'] = self.edge_index
            sample['edge_weights'] = self.edge_weights

        return sample


class PEMSBayDataLoader:
    """Data loader for PEMS-BAY traffic dataset."""

    def __init__(
        self,
        data_dir: str,
        sequence_length: int = 12,
        prediction_horizon: int = 12,
        batch_size: int = 32,
        num_workers: int = 4,
        preprocessor_config: Optional[Dict] = None
    ):
        """Initialize the PEMS-BAY data loader.

        Args:
            data_dir: Directory containing PEMS-BAY data files.
            sequence_length: Length of input sequences.
            prediction_horizon: Length of prediction horizon.
            batch_size: Batch size for data loading.
            num_workers: Number of worker processes.
            preprocessor_config: Configuration for data preprocessor.
        """
        self.data_dir = Path(data_dir)
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        self.batch_size = batch_size
        self.num_workers = num_workers

        # Initialize preprocessor
        if preprocessor_config is None:
            preprocessor_config = {}
        self.preprocessor = TrafficDataPreprocessor(**preprocessor_config)

        # Storage for processed data
        self._train_dataset = None
        self._val_dataset = None
        self._test_dataset = None
        self._metadata = {}

    def download_data(self) -> None:
        """Download PEMS-BAY dataset if not already present.

        Note: In a production system, you would implement actual data download
        logic here. For this example, we'll simulate the data structure.
        """
        if not self.data_dir.exists():
            self.data_dir.mkdir(parents=True, exist_ok=True)

        # Check if data files exist
        required_files = [
            'pems_bay_speed.csv',
            'pems_bay_coordinates.csv',
            'pems_bay_distance.csv'
        ]

        missing_files = [
            f for f in required_files
            if not (self.data_dir / f).exists()
        ]

        if missing_files:
            logger.info(f"Missing files: {missing_files}")
            logger.info("Generating synthetic PEMS-BAY data for demonstration...")
            self._generate_synthetic_data()
        else:
            logger.info("PEMS-BAY data files found")

    def _generate_synthetic_data(self) -> None:
        """Generate synthetic PEMS-BAY data for demonstration purposes."""
        np.random.seed(42)

        # Generate synthetic traffic data
        num_sensors = 50
        num_timesteps = 5000  # Approximately 17 days of 5-minute intervals

        # Create timestamps
        timestamps = pd.date_range(
            start='2017-01-01 00:00:00',
            periods=num_timesteps,
            freq='5min'
        )

        # Generate synthetic speed data with temporal patterns
        time_of_day = timestamps.hour + timestamps.minute / 60.0
        day_of_week = timestamps.dayofweek

        # Base speed pattern
        base_speed = 50 + 20 * np.sin(2 * np.pi * time_of_day / 24)
        weekend_effect = np.where(day_of_week >= 5, 10, 0)

        # Add sensor-specific variations
        sensor_variations = np.random.normal(0, 5, num_sensors)

        speed_data = np.zeros((num_timesteps, num_sensors))
        for i in range(num_sensors):
            speed_data[:, i] = (
                base_speed +
                weekend_effect +
                sensor_variations[i] +
                np.random.normal(0, 3, num_timesteps)
            )

        # Ensure non-negative speeds
        speed_data = np.maximum(speed_data, 5)

        # Add some anomalies (accidents, events)
        anomaly_indices = np.random.choice(
            num_timesteps, size=int(0.02 * num_timesteps), replace=False
        )
        for idx in anomaly_indices:
            affected_sensors = np.random.choice(
                num_sensors, size=np.random.randint(1, 10), replace=False
            )
            speed_data[idx, affected_sensors] *= np.random.uniform(0.3, 0.7)

        # Add missing values
        missing_mask = np.random.random((num_timesteps, num_sensors)) < 0.05
        speed_data[missing_mask] = np.nan

        # Save speed data
        speed_df = pd.DataFrame(
            speed_data,
            index=timestamps,
            columns=[f'sensor_{i}' for i in range(num_sensors)]
        )
        speed_df.to_csv(self.data_dir / 'pems_bay_speed.csv')

        # Generate synthetic coordinates
        # Simulate San Francisco Bay Area grid
        coords = np.random.uniform(
            low=[37.3, -122.5], high=[37.8, -122.0], size=(num_sensors, 2)
        )
        coord_df = pd.DataFrame(
            coords,
            columns=['latitude', 'longitude'],
            index=[f'sensor_{i}' for i in range(num_sensors)]
        )
        coord_df.to_csv(self.data_dir / 'pems_bay_coordinates.csv')

        # Generate distance matrix
        from scipy.spatial.distance import cdist
        distances = cdist(coords, coords, metric='euclidean')
        distance_df = pd.DataFrame(
            distances,
            index=[f'sensor_{i}' for i in range(num_sensors)],
            columns=[f'sensor_{i}' for i in range(num_sensors)]
        )
        distance_df.to_csv(self.data_dir / 'pems_bay_distance.csv')

        logger.info(f"Generated synthetic PEMS-BAY data: {speed_data.shape}")

    def load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
        """Load raw PEMS-BAY data files.

        Returns:
            Tuple of (speed_data, coordinates, distance_matrix).
        """
        self.download_data()

        # Load speed data
        speed_file = self.data_dir / 'pems_bay_speed.csv'
        speed_data = pd.read_csv(speed_file, index_col=0, parse_dates=True)

        # Load coordinates
        coord_file = self.data_dir / 'pems_bay_coordinates.csv'
        coordinates = pd.read_csv(coord_file, index_col=0)

        # Load distance matrix
        distance_file = self.data_dir / 'pems_bay_distance.csv'
        distance_matrix = pd.read_csv(distance_file, index_col=0).values

        logger.info(f"Loaded PEMS-BAY data: {speed_data.shape}")
        return speed_data, coordinates, distance_matrix

    def prepare_data(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        include_temporal_features: bool = True,
        temporal_features: Optional[list] = None
    ) -> None:
        """Prepare and preprocess data for training.

        Args:
            train_ratio: Ratio for training set.
            val_ratio: Ratio for validation set.
            test_ratio: Ratio for test set.
            include_temporal_features: Whether to include temporal features.
            temporal_features: List of temporal features to include.
        """
        logger.info("Preparing PEMS-BAY data...")

        # Load raw data
        speed_data, coordinates, distance_matrix = self.load_raw_data()

        # Handle missing values
        speed_values = self.preprocessor.handle_missing_values(speed_data.values)

        # Create spatial graph
        coord_values = coordinates[['latitude', 'longitude']].values
        edge_index, edge_weights = self.preprocessor.create_spatial_graph(coord_values)

        # Add temporal features
        temp_features = None
        if include_temporal_features:
            if temporal_features is None:
                temporal_features = ["hour", "day_of_week", "month"]
            temp_features = self.preprocessor.add_temporal_features(
                speed_data.index, temporal_features
            )

        # Create anomaly labels
        anomaly_labels = self.preprocessor.create_anomaly_labels(
            speed_values, method="statistical", threshold_std=3.0
        )

        # Create sequences
        X, y, temporal_X = self.preprocessor.create_sequences(
            speed_values,
            temp_features,
            self.sequence_length,
            self.prediction_horizon
        )

        # Create anomaly sequences
        _, anomaly_y, _ = self.preprocessor.create_sequences(
            anomaly_labels,
            None,
            self.sequence_length,
            self.prediction_horizon
        )

        # Normalize data (fit on training data only)
        train_end = int(len(X) * train_ratio)
        X_normalized = self.preprocessor.normalize_data(X, fit=True)
        y_normalized = self.preprocessor.normalize_data(y, fit=False)

        # Split data
        splits = self.preprocessor.split_data(
            X_normalized, y_normalized, anomaly_y, temporal_X,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio
        )

        (X_train, X_val, X_test), (y_train, y_val, y_test), \
        (anomaly_train, anomaly_val, anomaly_test), \
        (temp_train, temp_val, temp_test) = splits

        # Create datasets
        self._train_dataset = TrafficDataset(
            X_train, y_train, anomaly_train, temp_train,
            edge_index, edge_weights
        )
        self._val_dataset = TrafficDataset(
            X_val, y_val, anomaly_val, temp_val,
            edge_index, edge_weights
        )
        self._test_dataset = TrafficDataset(
            X_test, y_test, anomaly_test, temp_test,
            edge_index, edge_weights
        )

        # Store metadata
        self._metadata = {
            'num_sensors': speed_values.shape[1],
            'num_temporal_features': temp_features.shape[1] if temp_features is not None else 0,
            'sequence_length': self.sequence_length,
            'prediction_horizon': self.prediction_horizon,
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'anomaly_ratio': np.mean(anomaly_labels),
            'coordinates': coordinates,
            'edge_index': edge_index,
            'edge_weights': edge_weights,
            'scaler': self.preprocessor.scaler
        }

        logger.info(f"Data preparation complete. Train: {len(X_train)}, "
                   f"Val: {len(X_val)}, Test: {len(X_test)}")

    def get_dataloaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Get data loaders for training, validation, and test sets.

        Returns:
            Tuple of (train_loader, val_loader, test_loader).

        Raises:
            ValueError: If data not prepared yet.
        """
        if self._train_dataset is None:
            raise ValueError("Data not prepared. Call prepare_data() first.")

        train_loader = DataLoader(
            self._train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available()
        )

        val_loader = DataLoader(
            self._val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available()
        )

        test_loader = DataLoader(
            self._test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available()
        )

        return train_loader, val_loader, test_loader

    @property
    def metadata(self) -> Dict:
        """Get dataset metadata.

        Returns:
            Dictionary containing dataset metadata.
        """
        return self._metadata

    @property
    def scaler(self):
        """Get the fitted data scaler."""
        return self.preprocessor.scaler

    def inverse_transform(self, data: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """Inverse transform normalized data.

        Args:
            data: Normalized data to transform.

        Returns:
            Data in original scale.
        """
        if isinstance(data, torch.Tensor):
            data = data.detach().cpu().numpy()

        return self.preprocessor.inverse_normalize_data(data)