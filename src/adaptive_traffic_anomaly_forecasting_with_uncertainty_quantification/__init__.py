"""
Adaptive Traffic Anomaly Forecasting with Uncertainty Quantification

A production-grade system that combines spatio-temporal graph neural networks
with conformal prediction for traffic flow forecasting and anomaly detection.
"""

__version__ = "0.1.0"
__author__ = "ML Research Team"

from .models.model import AdaptiveTrafficModel
from .data.loader import PEMSBayDataLoader
from .training.trainer import TrafficModelTrainer
from .evaluation.metrics import TrafficMetrics

__all__ = [
    "AdaptiveTrafficModel",
    "PEMSBayDataLoader",
    "TrafficModelTrainer",
    "TrafficMetrics"
]