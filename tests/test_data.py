"""Tests for data loading and preprocessing modules."""

import numpy as np
import pandas as pd
import pytest
import torch

from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.data.loader import (
    PEMSBayDataLoader, TrafficDataset
)
from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.data.preprocessing import (
    TrafficDataPreprocessor
)


class TestTrafficDataPreprocessor:
    """Test cases for TrafficDataPreprocessor."""

    def test_initialization(self):
        """Test preprocessor initialization."""
        preprocessor = TrafficDataPreprocessor(
            normalization_method="standard",
            missing_value_threshold=0.3,
            distance_threshold=0.1,
            top_k_neighbors=10
        )

        assert preprocessor.normalization_method == "standard"
        assert preprocessor.missing_value_threshold == 0.3
        assert preprocessor.distance_threshold == 0.1
        assert preprocessor.top_k_neighbors == 10
        assert not preprocessor._fitted

    def test_invalid_normalization_method(self):
        """Test initialization with invalid normalization method."""
        with pytest.raises(ValueError, match="Unknown normalization method"):
            TrafficDataPreprocessor(normalization_method="invalid")

    def test_handle_missing_values_interpolation(self, preprocessor):
        """Test missing value handling with interpolation."""
        # Create data with missing values
        data = np.array([
            [1.0, 2.0, 3.0],
            [np.nan, 4.0, 5.0],
            [2.0, np.nan, 6.0],
            [3.0, 5.0, 7.0]
        ])

        result = preprocessor.handle_missing_values(data, method="interpolation")

        # Check that no NaN values remain
        assert not np.any(np.isnan(result))

        # Check that non-missing values are preserved
        assert result[0, 0] == 1.0
        assert result[1, 1] == 4.0
        assert result[3, 2] == 7.0

    def test_handle_missing_values_forward_fill(self, preprocessor):
        """Test missing value handling with forward fill."""
        data = np.array([
            [1.0, 2.0],
            [np.nan, 3.0],
            [2.0, np.nan]
        ])

        result = preprocessor.handle_missing_values(data, method="forward_fill")

        assert not np.any(np.isnan(result))
        assert result[1, 0] == 1.0  # Forward filled
        assert result[2, 1] == 3.0  # Forward filled

    def test_handle_missing_values_threshold_exceeded(self, preprocessor):
        """Test missing value handling when threshold is exceeded."""
        # Create data with too many missing values
        data = np.full((10, 5), np.nan)
        data[0, 0] = 1.0  # Only one non-NaN value

        with pytest.raises(ValueError, match="Too many missing values"):
            preprocessor.handle_missing_values(data)

    def test_create_spatial_graph_distance(self, preprocessor):
        """Test spatial graph creation using distance method."""
        coordinates = np.array([
            [0.0, 0.0],
            [0.05, 0.0],  # Close to first point
            [1.0, 1.0],   # Far from others
            [0.0, 0.05]   # Close to first point
        ])

        edge_index, edge_weights = preprocessor.create_spatial_graph(
            coordinates, method="distance"
        )

        # Check that edge_index is tensor
        assert isinstance(edge_index, torch.Tensor)
        assert isinstance(edge_weights, torch.Tensor)

        # Check tensor shapes
        assert edge_index.shape[0] == 2
        assert edge_weights.shape[0] == edge_index.shape[1]

    def test_create_spatial_graph_knn(self, preprocessor):
        """Test spatial graph creation using k-NN method."""
        coordinates = np.array([
            [0.0, 0.0],
            [0.1, 0.0],
            [0.2, 0.0],
            [0.3, 0.0]
        ])

        edge_index, edge_weights = preprocessor.create_spatial_graph(
            coordinates, method="knn"
        )

        assert isinstance(edge_index, torch.Tensor)
        assert isinstance(edge_weights, torch.Tensor)

    def test_add_temporal_features(self, preprocessor):
        """Test temporal feature extraction."""
        # Create datetime index
        timestamps = pd.date_range(
            start='2023-01-01', periods=100, freq='H'
        )

        features = preprocessor.add_temporal_features(
            timestamps, features=["hour", "day_of_week", "month"]
        )

        # Should have 6 features (2 for each cyclical encoding)
        assert features.shape == (100, 6)

        # Check cyclical encoding properties
        hour_sin, hour_cos = features[:, 0], features[:, 1]
        assert np.allclose(hour_sin**2 + hour_cos**2, 1.0)  # Unit circle

    def test_create_sequences(self, preprocessor):
        """Test sequence creation for time series."""
        # Create sample data
        data = np.random.randn(100, 5)
        temporal_features = np.random.randn(100, 3)

        X, y, temporal_X = preprocessor.create_sequences(
            data, temporal_features, sequence_length=12, prediction_horizon=6
        )

        expected_samples = 100 - 12 - 6 + 1
        assert X.shape == (expected_samples, 12, 5)
        assert y.shape == (expected_samples, 6, 5)
        assert temporal_X.shape == (expected_samples, 12, 3)

        # Test without temporal features
        X, y, temporal_X = preprocessor.create_sequences(
            data, None, sequence_length=12, prediction_horizon=6
        )

        assert temporal_X is None

    def test_create_sequences_insufficient_data(self, preprocessor):
        """Test sequence creation with insufficient data."""
        data = np.random.randn(10, 5)  # Too short

        with pytest.raises(ValueError, match="Not enough data for sequences"):
            preprocessor.create_sequences(
                data, None, sequence_length=12, prediction_horizon=6
            )

    def test_normalize_data(self, preprocessor):
        """Test data normalization."""
        data = np.random.randn(50, 3, 5) + 10  # Add offset

        # Fit and transform
        normalized = preprocessor.normalize_data(data, fit=True)

        assert preprocessor._fitted
        assert normalized.shape == data.shape

        # Check that normalization worked (approximately zero mean, unit variance)
        flat_normalized = normalized.reshape(-1, 5)
        assert np.allclose(np.mean(flat_normalized, axis=0), 0, atol=1e-10)
        assert np.allclose(np.std(flat_normalized, axis=0), 1, atol=1e-10)

    def test_normalize_data_without_fitting(self, preprocessor):
        """Test normalization without fitting first."""
        data = np.random.randn(10, 5)

        with pytest.raises(ValueError, match="Scaler not fitted"):
            preprocessor.normalize_data(data, fit=False)

    def test_inverse_normalize_data(self, preprocessor):
        """Test inverse normalization."""
        original_data = np.random.randn(20, 3, 5) + 5

        # Normalize
        normalized = preprocessor.normalize_data(original_data, fit=True)

        # Inverse normalize
        recovered = preprocessor.inverse_normalize_data(normalized)

        # Should recover original data
        assert np.allclose(original_data, recovered, atol=1e-10)

    def test_create_anomaly_labels_statistical(self, preprocessor):
        """Test anomaly label creation using statistical method."""
        # Create data with some outliers
        data = np.random.normal(0, 1, (1000, 3))
        data[::100] = 10  # Add outliers

        anomaly_labels = preprocessor.create_anomaly_labels(
            data, method="statistical", threshold_std=3.0
        )

        assert anomaly_labels.shape == data.shape
        assert np.all((anomaly_labels == 0) | (anomaly_labels == 1))

        # Should detect outliers
        anomaly_ratio = np.mean(anomaly_labels)
        assert 0 < anomaly_ratio < 0.2  # Should be some but not too many

    def test_create_anomaly_labels_iqr(self, preprocessor):
        """Test anomaly label creation using IQR method."""
        data = np.random.normal(0, 1, (1000, 3))
        data[::100] = 10  # Add outliers

        anomaly_labels = preprocessor.create_anomaly_labels(
            data, method="iqr"
        )

        assert anomaly_labels.shape == data.shape
        assert np.all((anomaly_labels == 0) | (anomaly_labels == 1))

    def test_split_data(self, preprocessor):
        """Test data splitting."""
        # Create test arrays
        array1 = np.random.randn(100, 5)
        array2 = np.random.randn(100, 3)

        splits = preprocessor.split_data(
            array1, array2,
            train_ratio=0.7, val_ratio=0.15, test_ratio=0.15
        )

        (train1, val1, test1), (train2, val2, test2) = splits

        # Check sizes
        assert train1.shape[0] == 70
        assert val1.shape[0] == 15
        assert test1.shape[0] == 15

        assert train2.shape[0] == 70
        assert val2.shape[0] == 15
        assert test2.shape[0] == 15

    def test_split_data_invalid_ratios(self, preprocessor):
        """Test data splitting with invalid ratios."""
        array = np.random.randn(100, 5)

        with pytest.raises(ValueError, match="Ratios must sum to 1.0"):
            preprocessor.split_data(
                array, train_ratio=0.8, val_ratio=0.2, test_ratio=0.1
            )


class TestTrafficDataset:
    """Test cases for TrafficDataset."""

    def test_initialization(self, sample_sequences):
        """Test dataset initialization."""
        dataset = TrafficDataset(
            sequences=sample_sequences['x'].numpy(),
            targets=sample_sequences['y'].numpy(),
            anomaly_labels=sample_sequences['anomaly_labels'].numpy(),
            temporal_features=sample_sequences['temporal_features'].numpy(),
            edge_index=sample_sequences['edge_index'],
            edge_weights=sample_sequences['edge_weights']
        )

        assert len(dataset) == 8
        assert dataset.num_sensors == 10

    def test_getitem(self, sample_dataset):
        """Test dataset item retrieval."""
        sample = sample_dataset[0]

        assert 'x' in sample
        assert 'y' in sample
        assert 'anomaly_labels' in sample
        assert 'temporal_features' in sample
        assert 'edge_index' in sample
        assert 'edge_weights' in sample

        # Check tensor types
        assert isinstance(sample['x'], torch.Tensor)
        assert isinstance(sample['y'], torch.Tensor)
        assert isinstance(sample['anomaly_labels'], torch.Tensor)

    def test_len(self, sample_dataset):
        """Test dataset length."""
        assert len(sample_dataset) == 8


class TestPEMSBayDataLoader:
    """Test cases for PEMSBayDataLoader."""

    def test_initialization(self, temp_dir):
        """Test data loader initialization."""
        data_loader = PEMSBayDataLoader(
            data_dir=str(temp_dir),
            sequence_length=12,
            prediction_horizon=6,
            batch_size=32,
            num_workers=0
        )

        assert data_loader.sequence_length == 12
        assert data_loader.prediction_horizon == 6
        assert data_loader.batch_size == 32

    def test_generate_synthetic_data(self, temp_dir):
        """Test synthetic data generation."""
        data_loader = PEMSBayDataLoader(
            data_dir=str(temp_dir),
            sequence_length=12,
            prediction_horizon=6,
            batch_size=4,
            num_workers=0
        )

        # This should trigger synthetic data generation
        data_loader._generate_synthetic_data()

        # Check that files were created
        assert (temp_dir / 'pems_bay_speed.csv').exists()
        assert (temp_dir / 'pems_bay_coordinates.csv').exists()
        assert (temp_dir / 'pems_bay_distance.csv').exists()

    def test_load_raw_data(self, sample_data_loader):
        """Test raw data loading."""
        speed_data, coordinates, distance_matrix = sample_data_loader.load_raw_data()

        assert isinstance(speed_data, pd.DataFrame)
        assert isinstance(coordinates, pd.DataFrame)
        assert isinstance(distance_matrix, np.ndarray)

        assert speed_data.shape[1] == 10  # 10 sensors
        assert coordinates.shape == (10, 2)  # lat, lon
        assert distance_matrix.shape == (10, 10)

    def test_prepare_data(self, sample_data_loader):
        """Test data preparation."""
        sample_data_loader.prepare_data(
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            include_temporal_features=True
        )

        # Check that datasets were created
        assert sample_data_loader._train_dataset is not None
        assert sample_data_loader._val_dataset is not None
        assert sample_data_loader._test_dataset is not None

        # Check metadata
        metadata = sample_data_loader.metadata
        assert 'num_sensors' in metadata
        assert 'train_samples' in metadata
        assert 'val_samples' in metadata
        assert 'test_samples' in metadata

    def test_get_dataloaders(self, sample_data_loader):
        """Test data loader creation."""
        sample_data_loader.prepare_data()

        train_loader, val_loader, test_loader = sample_data_loader.get_dataloaders()

        assert isinstance(train_loader, torch.utils.data.DataLoader)
        assert isinstance(val_loader, torch.utils.data.DataLoader)
        assert isinstance(test_loader, torch.utils.data.DataLoader)

        # Test that we can iterate through data loaders
        for batch in train_loader:
            assert 'x' in batch
            assert 'y' in batch
            assert 'anomaly_labels' in batch
            break  # Just check first batch

    def test_get_dataloaders_before_prepare(self, sample_data_loader):
        """Test getting data loaders before data preparation."""
        with pytest.raises(ValueError, match="Data not prepared"):
            sample_data_loader.get_dataloaders()

    def test_inverse_transform(self, sample_data_loader):
        """Test inverse transformation."""
        sample_data_loader.prepare_data()

        # Create sample normalized data
        normalized_data = np.random.randn(10, 5)
        original_data = sample_data_loader.inverse_transform(normalized_data)

        assert original_data.shape == normalized_data.shape
        assert isinstance(original_data, np.ndarray)

    def test_metadata_property(self, sample_data_loader):
        """Test metadata property."""
        sample_data_loader.prepare_data()

        metadata = sample_data_loader.metadata
        assert isinstance(metadata, dict)
        assert 'num_sensors' in metadata
        assert 'sequence_length' in metadata
        assert 'prediction_horizon' in metadata

    def test_scaler_property(self, sample_data_loader):
        """Test scaler property."""
        sample_data_loader.prepare_data()

        scaler = sample_data_loader.scaler
        assert hasattr(scaler, 'transform')
        assert hasattr(scaler, 'inverse_transform')

    def test_edge_case_small_dataset(self, temp_dir):
        """Test with very small dataset."""
        # Create minimal synthetic data
        small_data = pd.DataFrame(
            np.random.randn(50, 3),  # Very small dataset
            columns=['sensor_0', 'sensor_1', 'sensor_2']
        )
        small_data.to_csv(temp_dir / 'pems_bay_speed.csv')

        # Create corresponding coordinates and distances
        coords = pd.DataFrame(
            np.random.randn(3, 2),
            columns=['latitude', 'longitude']
        )
        coords.to_csv(temp_dir / 'pems_bay_coordinates.csv')

        distances = pd.DataFrame(np.eye(3))
        distances.to_csv(temp_dir / 'pems_bay_distance.csv')

        data_loader = PEMSBayDataLoader(
            data_dir=str(temp_dir),
            sequence_length=5,
            prediction_horizon=3,
            batch_size=2,
            num_workers=0
        )

        try:
            data_loader.prepare_data()
            train_loader, val_loader, test_loader = data_loader.get_dataloaders()

            # Should work with small dataset
            assert len(train_loader) >= 1
        except ValueError:
            # It's acceptable if the dataset is too small
            pass