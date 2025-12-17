#!/usr/bin/env python3
"""
Test the comprehensive logging for conformal interval width reduction.
"""

import numpy as np
import tensorflow as tf
from src.forecastcf import ForecastCF
from src.conformal_prediction import ConformalPredictor
from src.forecasting_models import SimpleLSTM

def test_logging():
    """Test that the comprehensive logging works correctly."""
    
    print("="*60)
    print("TESTING COMPREHENSIVE LOGGING")
    print("="*60)
    
    # Create simple test data
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Generate synthetic time series data
    n_samples = 1  # Just one sample for detailed logging
    n_timesteps = 5
    n_features = 1
    
    # Create simple time series: linear trend + noise
    X = np.zeros((n_samples, n_timesteps, n_features))
    trend = np.linspace(0, 2, n_timesteps).reshape(-1, 1)
    noise = np.random.normal(0, 0.1, (n_timesteps, n_features))
    X[0] = trend + noise
    
    print(f"Original input shape: {X.shape}")
    print(f"Original input range: [{np.min(X):.4f}, {np.max(X):.4f}]")
    
    # Create a simple model
    model = SimpleLSTM(units=5, forecast_horizon=3)
    model.fit(X, X[:, -3:, :])  # Simple autoencoder-like training
    
    # Create original conformal predictor
    original_conformal_predictor = ConformalPredictor(confidence_level=0.9)
    
    # Get original predictions
    original_predictions = model.predict(X)
    print(f"Original predictions shape: {original_predictions.shape}")
    print(f"Original predictions range: [{np.min(original_predictions):.4f}, {np.max(original_predictions):.4f}]")
    
    # Fit original conformal predictor
    original_conformal_predictor.fit(original_predictions, original_predictions)
    
    # Get original conformal intervals
    conf_lower, conf_upper = original_conformal_predictor.predict_interval(original_predictions)
    original_interval_width = conf_upper - conf_lower
    print(f"Original conformal interval width: {np.mean(original_interval_width):.4f}")
    
    # Set target width (20% reduction)
    width_reduction_target = 0.8
    target_interval_width = original_interval_width * width_reduction_target
    print(f"Target interval width ({width_reduction_target*100:.0f}% reduction): {np.mean(target_interval_width):.4f}")
    
    # Create custom conformal predictor with reduced width
    original_quantile = original_conformal_predictor.quantile_
    target_quantile = original_quantile * width_reduction_target
    
    custom_conformal_predictor = ConformalPredictor(confidence_level=0.9)
    custom_conformal_predictor.quantile_ = target_quantile
    
    print(f"Original quantile: {original_quantile:.4f}")
    print(f"Target quantile: {target_quantile:.4f}")
    
    # Create ForecastCF model with reduced iterations for testing
    cf_model = ForecastCF(
        max_iter=20,  # Reduced for testing
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.01),
        pred_margin_weight=1.0,
        step_weights=np.ones((1, 1, n_timesteps, n_features)),
        random_state=42,
        conformal_predictor=original_conformal_predictor,
        conformal_weight=5.0,  # Moderate weight
    )
    cf_model.fit(model)
    
    print(f"\n{'='*60}")
    print("GENERATING COUNTERFACTUALS WITH COMPREHENSIVE LOGGING")
    print(f"{'='*60}")
    
    # Generate counterfactuals - this should show detailed logging
    cf_samples, losses, metadata = cf_model.transform(
        X, custom_conformal_predictor
    )
    
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    
    print(f"CF input range: [{np.min(cf_samples):.4f}, {np.max(cf_samples):.4f}]")
    print(f"Input change magnitude: {np.mean(np.abs(X - cf_samples)):.6f}")
    
    # Get CF predictions
    cf_predictions = model.predict(cf_samples)
    print(f"CF predictions range: [{np.min(cf_predictions):.4f}, {np.max(cf_predictions):.4f}]")
    
    # Calculate actual conformal intervals for CF predictions using the custom predictor
    cf_conf_lower, cf_conf_upper = custom_conformal_predictor.predict_interval(cf_predictions)
    cf_interval_width = cf_conf_upper - cf_conf_lower
    
    print(f"\nConformal Interval Analysis:")
    print(f"Original interval width: {np.mean(original_interval_width):.4f}")
    print(f"CF interval width: {np.mean(cf_interval_width):.4f}")
    print(f"Width reduction achieved: {(1 - np.mean(cf_interval_width) / np.mean(original_interval_width)) * 100:.1f}%")
    
    return cf_samples, cf_predictions, custom_conformal_predictor

if __name__ == "__main__":
    test_logging()
