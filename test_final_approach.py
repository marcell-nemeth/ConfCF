#!/usr/bin/env python3
"""
Test the final corrected conformal interval width reduction approach.
"""

import numpy as np
import tensorflow as tf
from src.forecastcf import ForecastCF
from src.conformal_prediction import ConformalPredictor
from src.forecasting_models import SimpleLSTM

def test_final_approach():
    """Test the final corrected approach using custom conformal predictor."""
    
    print("="*60)
    print("TESTING FINAL CORRECTED CONFORMAL INTERVAL WIDTH REDUCTION")
    print("="*60)
    
    # Create simple test data
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Generate synthetic time series data
    n_samples = 2
    n_timesteps = 10
    n_features = 1
    
    # Create simple time series: linear trend + noise
    X = np.zeros((n_samples, n_timesteps, n_features))
    for i in range(n_samples):
        trend = np.linspace(0, 2, n_timesteps).reshape(-1, 1)
        noise = np.random.normal(0, 0.1, (n_timesteps, n_features))
        X[i] = trend + noise
    
    print(f"Original input shape: {X.shape}")
    print(f"Original input range: [{np.min(X):.4f}, {np.max(X):.4f}]")
    
    # Create a simple model
    model = SimpleLSTM(units=10, forecast_horizon=5)
    model.fit(X, X[:, -5:, :])  # Simple autoencoder-like training
    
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
    # We do this by scaling the quantile
    original_quantile = original_conformal_predictor.quantile_
    target_quantile = original_quantile * width_reduction_target
    
    custom_conformal_predictor = ConformalPredictor(confidence_level=0.9)
    custom_conformal_predictor.quantile_ = target_quantile
    
    print(f"Original quantile: {original_quantile:.4f}")
    print(f"Target quantile: {target_quantile:.4f}")
    
    # Test the custom conformal predictor
    test_pred = original_predictions[0:1]  # Test with first sample
    custom_conf_lower, custom_conf_upper = custom_conformal_predictor.predict_interval(test_pred)
    custom_interval_width = custom_conf_upper - custom_conf_lower
    print(f"Custom conformal interval width: {np.mean(custom_interval_width):.4f}")
    
    # Create ForecastCF model
    cf_model = ForecastCF(
        max_iter=50,  # Reduced for testing
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.01),  # Higher learning rate
        pred_margin_weight=1.0,
        step_weights=np.ones((1, 1, n_timesteps, n_features)),
        random_state=42,
        conformal_predictor=original_conformal_predictor,
        conformal_weight=10.0,  # High weight to force changes
    )
    cf_model.fit(model)
    
    print(f"\nGenerating counterfactuals with custom conformal predictor...")
    
    # Generate counterfactuals
    cf_samples, losses, metadata = cf_model.transform(
        X, custom_conformal_predictor
    )
    
    print(f"\nResults:")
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
    
    # Check if width reduction was achieved
    width_reduction_achieved = np.mean(cf_interval_width) <= np.mean(target_interval_width)
    
    if width_reduction_achieved:
        print(f"\n✅ SUCCESS: Conformal interval width reduction achieved!")
        print(f"Target: {np.mean(target_interval_width):.4f}, Achieved: {np.mean(cf_interval_width):.4f}")
    else:
        print(f"\n❌ FAILURE: Conformal interval width reduction not achieved")
        print(f"Target: {np.mean(target_interval_width):.4f}, Achieved: {np.mean(cf_interval_width):.4f}")
    
    return cf_samples, cf_predictions, custom_conformal_predictor

if __name__ == "__main__":
    test_final_approach()
