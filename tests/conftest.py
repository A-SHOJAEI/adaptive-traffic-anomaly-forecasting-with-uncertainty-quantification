"""Test fixtures for the adaptive traffic anomaly forecasting system."""

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.data.loader import (
    PEMSBayDataLoader, TrafficDataset
)
from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.data.preprocessing import (
    TrafficDataPreprocessor
)
from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.models.model import (
    AdaptiveTrafficModel
)
from adaptive_traffic_anomaly_forecasting_with_uncertainty_quantification.utils.config import (
    Config
)


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_config():
    """Create a sample configuration for testing."""
    return Config()


@pytest.fixture
def sample_traffic_data():
    """Generate synthetic traffic data for testing."""
    np.random.seed(42)

    num_timesteps = 1000
    num_sensors = 10

    # Generate synthetic time series with daily patterns
    time_index = pd.date_range(
        start='2023-01-01', periods=num_timesteps, freq='5T'
    )

    # Create synthetic traffic data with patterns
    hour_pattern = np.sin(2 * np.pi * time_index.hour / 24)
    day_pattern = np.sin(2 * np.pi * time_index.dayofyear / 365)

    data = np.zeros((num_timesteps, num_sensors))
    for sensor in range(num_sensors):
        sensor_base = 50 + np.random.normal(0, 5)
        sensor_data = (
            sensor_base +
            15 * hour_pattern +
            5 * day_pattern +
            np.random.normal(0, 3, num_timesteps)
        )
        data[:, sensor] = np.maximum(sensor_data, 5)  # Minimum speed of 5

    # Add some missing values
    missing_mask = np.random.random((num_timesteps, num_sensors)) < 0.02
    data[missing_mask] = np.nan

    return pd.DataFrame(
        data,
        index=time_index,
        columns=[f'sensor_{i}' for i in range(num_sensors)]
    )


@pytest.fixture
def sample_coordinates():
    """Generate synthetic sensor coordinates."""
    np.random.seed(42)
    num_sensors = 10

    # Generate coordinates in a grid-like pattern
    coords = np.random.uniform(low=[37.3, -122.3], high=[37.5, -122.1], size=(num_sensors, 2))

    return pd.DataFrame(
        coords,
        columns=['latitude', 'longitude'],
        index=[f'sensor_{i}' for i in range(num_sensors)]
    )


@pytest.fixture
def sample_distance_matrix():
    """Generate synthetic distance matrix."""
    np.random.seed(42)
    num_sensors = 10

    # Generate symmetric distance matrix
    distances = np.random.uniform(0, 1, size=(num_sensors, num_sensors))
    distances = (distances + distances.T) / 2
    np.fill_diagonal(distances, 0)

    return pd.DataFrame(
        distances,
        index=[f'sensor_{i}' for i in range(num_sensors)],
        columns=[f'sensor_{i}' for i in range(num_sensors)]
    )


@pytest.fixture
def preprocessor():
    """Create a traffic data preprocessor."""
    return TrafficDataPreprocessor(
        normalization_method="standard",
        missing_value_threshold=0.3,
        distance_threshold=0.1,
        top_k_neighbors=5
    )


@pytest.fixture
def sample_sequences():
    """Generate sample sequences for model testing."""
    np.random.seed(42)

    batch_size = 8
    sequence_length = 12
    prediction_horizon = 6
    num_sensors = 10

    # Input sequences
    X = np.random.normal(0, 1, (batch_size, sequence_length, num_sensors, 1))

    # Target sequences
    y = np.random.normal(0, 1, (batch_size, prediction_horizon, num_sensors))

    # Anomaly labels
    anomaly_labels = np.random.binomial(1, 0.1, (batch_size, prediction_horizon, num_sensors))

    # Temporal features
    temporal_features = np.random.normal(0, 1, (batch_size, sequence_length, 4))

    # Edge information
    edge_index = torch.randint(0, num_sensors, (2, 30))
    edge_weights = torch.rand(30)

    return {
        'x': torch.FloatTensor(X),
        'y': torch.FloatTensor(y),
        'anomaly_labels': torch.FloatTensor(anomaly_labels),
        'temporal_features': torch.FloatTensor(temporal_features),
        'edge_index': edge_index,
        'edge_weights': edge_weights
    }


@pytest.fixture
def sample_model():
    """Create a sample model for testing."""
    return AdaptiveTrafficModel(
        num_sensors=10,
        sequence_length=12,
        prediction_horizon=6,
        input_dim=1,
        temporal_feature_dim=4,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        dropout=0.1,
        forecasting_head_dim=16,
        anomaly_head_dim=8,
        conformal_alpha=0.1,
        ensemble_size=3
    )


@pytest.fixture
def sample_dataset(sample_sequences):
    """Create a sample dataset."""
    return TrafficDataset(
        sequences=sample_sequences['x'].numpy(),
        targets=sample_sequences['y'].numpy(),
        anomaly_labels=sample_sequences['anomaly_labels'].numpy(),
        temporal_features=sample_sequences['temporal_features'].numpy(),
        edge_index=sample_sequences['edge_index'],
        edge_weights=sample_sequences['edge_weights']
    )


@pytest.fixture
def sample_dataloader(sample_dataset):
    """Create a sample data loader."""
    return DataLoader(sample_dataset, batch_size=4, shuffle=False)


@pytest.fixture
def mock_data_dir(temp_dir, sample_traffic_data, sample_coordinates, sample_distance_matrix):
    """Create a mock data directory with synthetic PEMS-BAY data."""
    # Save synthetic data files
    sample_traffic_data.to_csv(temp_dir / 'pems_bay_speed.csv')
    sample_coordinates.to_csv(temp_dir / 'pems_bay_coordinates.csv')
    sample_distance_matrix.to_csv(temp_dir / 'pems_bay_distance.csv')

    return temp_dir


@pytest.fixture
def sample_data_loader(mock_data_dir):
    """Create a sample PEMSBayDataLoader with synthetic data."""
    return PEMSBayDataLoader(
        data_dir=str(mock_data_dir),
        sequence_length=12,
        prediction_horizon=6,
        batch_size=4,
        num_workers=0,  # Use 0 for testing to avoid multiprocessing issues
        preprocessor_config={
            "normalization_method": "standard",
            "missing_value_threshold": 0.3,
            "distance_threshold": 0.5,
            "top_k_neighbors": 5
        }
    )


@pytest.fixture(autouse=True)
def set_random_seeds():
    """Set random seeds for reproducible tests."""
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)


@pytest.fixture
def device():
    """Get appropriate device for testing."""
    return torch.device('cpu')  # Use CPU for tests to avoid GPU dependency


@pytest.fixture
def sample_predictions():
    """Generate sample predictions for metrics testing."""
    np.random.seed(42)

    n_samples = 1000

    # Generate correlated true and predicted values
    true_values = np.random.normal(50, 15, n_samples)
    pred_values = true_values + np.random.normal(0, 5, n_samples)

    # Generate anomaly data
    anomaly_true = np.random.binomial(1, 0.1, n_samples)
    anomaly_scores = np.where(
        anomaly_true == 1,
        np.random.beta(2, 1, np.sum(anomaly_true == 1)),
        np.random.beta(1, 2, np.sum(anomaly_true == 0))
    )
    anomaly_pred = (anomaly_scores > 0.5).astype(int)

    # Generate uncertainty bounds
    uncertainty = np.abs(np.random.normal(0, 5, n_samples))
    lower_bounds = pred_values - uncertainty
    upper_bounds = pred_values + uncertainty

    return {
        'forecasting_true': true_values,
        'forecasting_pred': pred_values,
        'anomaly_true': anomaly_true,
        'anomaly_pred': anomaly_pred,
        'anomaly_scores': anomaly_scores,
        'lower_bounds': lower_bounds,
        'upper_bounds': upper_bounds
    }