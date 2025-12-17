#!/usr/bin/env python3
"""
Test the corrected single loss term for conformal interval width reduction.
"""

import numpy as np
import tensorflow as tf
from src.forecastcf import ForecastCF
from src.conformal_prediction import ConformalPredictor
from src.forecasting_models import SimpleLSTM

def test_corrected_width_loss():
    """Test the corrected single loss term approach."""
    
    print("="*60)
    print("TESTING CORRECTED SINGLE LOSS TERM FOR CONFORMAL INTERVAL WIDTH REDUCTION")
    print("="*60)
    
    # Create simple test data
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Generate synthetic time series data
    n_samples = 1
    n_timesteps = 5
    n_features = 1
    
    # Create simple time series
    X = np.random.randn(n_samples, n_timesteps, n_features)
    
    print(f"Original input shape: {X.shape}")
    print(f"Original input range: [{np.min(X):.4f}, {np.max(X):.4f}]")
    
    # Create a simple model
    model = SimpleLSTM(units=5, forecast_horizon=3)
    model.fit(X, X[:, -3:, :])
    
    # Create conformal predictor
    conformal_predictor = ConformalPredictor(confidence_level=0.9)
    
    # Get original predictions
    original_predictions = model.predict(X)
    conformal_predictor.fit(original_predictions, original_predictions)
    
    # Get original conformal intervals
    conf_lower, conf_upper = conformal_predictor.predict_interval(original_predictions)
    original_interval_width = conf_upper - conf_lower
    print(f"Original conformal interval width: {np.mean(original_interval_width):.4f}")
    
    # Set target width (20% reduction)
    width_reduction_target = 0.8
    target_interval_width = original_interval_width * width_reduction_target
    print(f"Target interval width: {np.mean(target_interval_width):.4f}")
    
    # Show the expected behavior
    print(f"\nExpected behavior:")
    print(f"- Initial predictions should be OUTSIDE the target bounds (violation > 0)")
    print(f"- Loss should decrease as predictions move within target bounds")
    print(f"- Final predictions should be WITHIN the target bounds (violation = 0)")
    
    # Create ForecastCF model with corrected single loss term
    cf_model = ForecastCF(
        max_iter=50,  # More iterations for testing
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.01),
        pred_margin_weight=1.0,
        step_weights=np.ones((1, 1, n_timesteps, n_features)),
        random_state=42,
        conformal_predictor=conformal_predictor,
        conformal_weight=1.0,  # Single loss term, so weight doesn't matter
    )
    cf_model.fit(model)
    
    print(f"\n{'='*60}")
    print("GENERATING COUNTERFACTUALS WITH CORRECTED SINGLE LOSS TERM")
    print(f"{'='*60}")
    
    # Generate counterfactuals - this should show detailed logging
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
    
    # Check if input actually changed
    input_changed = np.mean(np.abs(X - cf_samples)) > 1e-6
    
    if input_changed:
        print(f"✅ SUCCESS: Input time series was modified!")
    else:
        print(f"❌ FAILURE: Input time series was not modified!")
    
    # Check if the loss actually decreased
    if len(losses) > 1:
        initial_loss = losses[0]
        final_loss = losses[-1]
        loss_decreased = final_loss < initial_loss
        print(f"Initial loss: {initial_loss:.6f}")
        print(f"Final loss: {final_loss:.6f}")
        print(f"Loss decreased: {loss_decreased}")
        
        if loss_decreased:
            print(f"✅ SUCCESS: Loss decreased during optimization!")
        else:
            print(f"❌ FAILURE: Loss did not decrease!")
    
    # Check if predictions are within target bounds
    original_center = (conf_upper + conf_lower) / 2.0
    target_quantile = np.mean(target_interval_width) / 2.0
    target_upper = original_center + target_quantile
    target_lower = original_center - target_quantile
    
    within_target_bounds = np.all((cf_predictions >= target_lower) & (cf_predictions <= target_upper))
    print(f"CF predictions within target bounds: {within_target_bounds}")
    
    if within_target_bounds:
        print(f"✅ SUCCESS: CF predictions are within target bounds!")
    else:
        print(f"⚠️  PARTIAL: CF predictions are not fully within target bounds")
    
    return cf_samples, cf_predictions, conformal_predictor

if __name__ == "__main__":
    test_corrected_width_loss()
