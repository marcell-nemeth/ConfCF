#!/usr/bin/env python3
"""
Test the new iterative conformal interval width reduction approach.
"""

import numpy as np
import tensorflow as tf
from src.forecastcf import ForecastCF
from src.conformal_prediction import ConformalPredictor
from src.forecasting_models import SimpleLSTM

def test_new_approach():
    """Test the new iterative approach with proper gradient flow."""
    
    print("="*60)
    print("TESTING NEW ITERATIVE CONFORMAL INTERVAL WIDTH REDUCTION")
    print("="*60)
    
    # Create simple test data
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Generate synthetic time series data
    n_samples = 1  # Just one sample for detailed testing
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
    
    # Create conformal predictor
    conformal_predictor = ConformalPredictor(confidence_level=0.9)
    
    # Get original predictions
    original_predictions = model.predict(X)
    print(f"Original predictions shape: {original_predictions.shape}")
    print(f"Original predictions range: [{np.min(original_predictions):.4f}, {np.max(original_predictions):.4f}]")
    
    # Fit conformal predictor
    conformal_predictor.fit(original_predictions, original_predictions)
    
    # Get original conformal intervals
    conf_lower, conf_upper = conformal_predictor.predict_interval(original_predictions)
    original_interval_width = conf_upper - conf_lower
    print(f"Original conformal interval width: {np.mean(original_interval_width):.4f}")
    
    # Set target width (10% reduction)
    width_reduction_target = 0.9
    target_interval_width = original_interval_width * width_reduction_target
    print(f"Target interval width ({width_reduction_target*100:.0f}% of original): {np.mean(target_interval_width):.4f}")
    
    # Create ForecastCF model with higher learning rate and more iterations for testing
    cf_model = ForecastCF(
        max_iter=50,  # More iterations for testing
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.01),  # Higher learning rate
        pred_margin_weight=1.0,
        step_weights=np.ones((1, 1, n_timesteps, n_features)),
        random_state=42,
        conformal_predictor=conformal_predictor,
        conformal_weight=10.0,  # High weight to force changes
    )
    cf_model.fit(model)
    
    print(f"\n{'='*60}")
    print("GENERATING COUNTERFACTUALS WITH NEW ITERATIVE APPROACH")
    print(f"{'='*60}")
    
    # Generate counterfactuals - this should show detailed logging and gradient flow
    cf_samples, losses, metadata = cf_model.transform(
        X, width_reduction_target
    )
    
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    
    print(f"CF input range: [{np.min(cf_samples):.4f}, {np.max(cf_samples):.4f}]")
    print(f"Input change magnitude: {np.mean(np.abs(X - cf_samples)):.6f}")
    
    # Get CF predictions
    cf_predictions = model.predict(cf_samples)
    print(f"CF predictions range: [{np.min(cf_predictions):.4f}, {np.max(cf_predictions):.4f}]")
    
    # Calculate actual conformal intervals for CF predictions
    cf_conf_lower, cf_conf_upper = conformal_predictor.predict_interval(cf_predictions)
    cf_interval_width = cf_conf_upper - cf_conf_lower
    
    print(f"\nConformal Interval Analysis:")
    print(f"Original interval width: {np.mean(original_interval_width):.4f}")
    print(f"Target interval width: {np.mean(target_interval_width):.4f}")
    print(f"CF interval width: {np.mean(cf_interval_width):.4f}")
    print(f"Width reduction achieved: {(1 - np.mean(cf_interval_width) / np.mean(original_interval_width)) * 100:.1f}%")
    
    # Check if width reduction was achieved
    width_reduction_achieved = np.mean(cf_interval_width) <= np.mean(target_interval_width) * 1.1  # 10% tolerance
    
    if width_reduction_achieved:
        print(f"\n✅ SUCCESS: Conformal interval width reduction achieved!")
        print(f"Target: {np.mean(target_interval_width):.4f}, Achieved: {np.mean(cf_interval_width):.4f}")
    else:
        print(f"\n❌ FAILURE: Conformal interval width reduction not achieved")
        print(f"Target: {np.mean(target_interval_width):.4f}, Achieved: {np.mean(cf_interval_width):.4f}")
    
    # Check if input actually changed
    input_changed = np.mean(np.abs(X - cf_samples)) > 1e-6
    
    if input_changed:
        print(f"✅ SUCCESS: Input time series was modified!")
    else:
        print(f"❌ FAILURE: Input time series was not modified!")
    
    return cf_samples, cf_predictions, conformal_predictor

if __name__ == "__main__":
    test_new_approach()
