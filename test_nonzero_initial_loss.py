#!/usr/bin/env python3
"""
Test that the initial loss is no longer zero.
"""

import numpy as np
import tensorflow as tf
from src.forecastcf import ForecastCF
from src.conformal_prediction import ConformalPredictor
from src.forecasting_models import SimpleLSTM

def test_nonzero_initial_loss():
    """Test that the initial loss is no longer zero."""
    
    print("="*60)
    print("TESTING NON-ZERO INITIAL LOSS")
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
    print(f"- Initial loss should be NON-ZERO")
    print(f"- Loss should decrease as predictions move within target bounds")
    
    # Create ForecastCF model
    cf_model = ForecastCF(
        max_iter=20,  # Fewer iterations for testing
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.01),
        pred_margin_weight=1.0,
        step_weights=np.ones((1, 1, n_timesteps, n_features)),
        random_state=42,
        conformal_predictor=conformal_predictor,
        conformal_weight=1.0,
    )
    cf_model.fit(model)
    
    print(f"\n{'='*60}")
    print("GENERATING COUNTERFACTUALS - CHECKING INITIAL LOSS")
    print(f"{'='*60}")
    
    # Generate counterfactuals - this should show detailed logging
    cf_samples, losses, metadata = cf_model.transform(
        X, width_reduction_target
    )
    
    print(f"\n{'='*60}")
    print("LOSS ANALYSIS")
    print(f"{'='*60}")
    
    # Check if initial loss is non-zero
    if len(losses) > 0:
        initial_loss = losses[0]
        print(f"Initial loss: {initial_loss:.6f}")
        
        if initial_loss > 1e-6:
            print(f"✅ SUCCESS: Initial loss is non-zero!")
        else:
            print(f"❌ FAILURE: Initial loss is still zero or very small!")
    
    # Check if loss decreases
    if len(losses) > 1:
        final_loss = losses[-1]
        loss_decreased = final_loss < initial_loss
        print(f"Final loss: {final_loss:.6f}")
        print(f"Loss decreased: {loss_decreased}")
        
        if loss_decreased:
            print(f"✅ SUCCESS: Loss decreased during optimization!")
        else:
            print(f"❌ FAILURE: Loss did not decrease!")
    
    # Check input changes
    input_changed = np.mean(np.abs(X - cf_samples)) > 1e-6
    print(f"Input change magnitude: {np.mean(np.abs(X - cf_samples)):.6f}")
    
    if input_changed:
        print(f"✅ SUCCESS: Input time series was modified!")
    else:
        print(f"❌ FAILURE: Input time series was not modified!")
    
    return cf_samples, losses

if __name__ == "__main__":
    test_nonzero_initial_loss()
