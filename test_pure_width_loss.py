#!/usr/bin/env python3
"""
Test the pure width difference loss function.
"""

import numpy as np
import tensorflow as tf
from src.forecastcf import ForecastCF
from src.conformal_prediction import ConformalPredictor
from src.forecasting_models import SimpleLSTM

def test_pure_width_loss():
    """Test the pure width difference loss function."""
    
    print("="*60)
    print("TESTING PURE WIDTH DIFFERENCE LOSS")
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
    print(f"- Loss = (current_conformal_width - target_width)²")
    print(f"- Initial loss should be (original_width - target_width)²")
    print(f"- Loss should decrease as conformal width approaches target width")
    print(f"- Final loss should be close to 0 when width difference is minimized")
    
    # Calculate expected initial loss
    expected_initial_loss = (np.mean(original_interval_width) - np.mean(target_interval_width)) ** 2
    print(f"Expected initial loss: {expected_initial_loss:.6f}")
    
    # Create ForecastCF model
    cf_model = ForecastCF(
        max_iter=30,  # Fewer iterations for testing
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.01),
        pred_margin_weight=1.0,
        step_weights=np.ones((1, 1, n_timesteps, n_features)),
        random_state=42,
        conformal_predictor=conformal_predictor,
        conformal_weight=1.0,
    )
    cf_model.fit(model)
    
    print(f"\n{'='*60}")
    print("GENERATING COUNTERFACTUALS - PURE WIDTH DIFFERENCE LOSS")
    print(f"{'='*60}")
    
    # Generate counterfactuals - this should show detailed logging
    cf_samples, losses, metadata = cf_model.transform(
        X, width_reduction_target
    )
    
    print(f"\n{'='*60}")
    print("LOSS ANALYSIS")
    print(f"{'='*60}")
    
    # Check if initial loss matches expected
    if len(losses) > 0:
        initial_loss = losses[0]
        print(f"Initial loss: {initial_loss:.6f}")
        print(f"Expected initial loss: {expected_initial_loss:.6f}")
        
        # Check if they're close (within 1e-6)
        loss_matches = abs(initial_loss - expected_initial_loss) < 1e-6
        if loss_matches:
            print(f"✅ SUCCESS: Initial loss matches expected value!")
        else:
            print(f"❌ FAILURE: Initial loss does not match expected value!")
            print(f"Difference: {abs(initial_loss - expected_initial_loss):.8f}")
    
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
    
    # Check final conformal width
    cf_predictions = model.predict(cf_samples)
    cf_conf_lower, cf_conf_upper = conformal_predictor.predict_interval(cf_predictions)
    cf_interval_width = cf_conf_upper - cf_conf_lower
    final_width = np.mean(cf_interval_width)
    
    print(f"\nFinal conformal width: {final_width:.6f}")
    print(f"Target width: {np.mean(target_interval_width):.6f}")
    print(f"Width difference: {abs(final_width - np.mean(target_interval_width)):.6f}")
    
    # Check if final width is closer to target
    original_width = np.mean(original_interval_width)
    original_diff = abs(original_width - np.mean(target_interval_width))
    final_diff = abs(final_width - np.mean(target_interval_width))
    
    width_improved = final_diff < original_diff
    print(f"Width improvement: {width_improved}")
    print(f"Original width difference: {original_diff:.6f}")
    print(f"Final width difference: {final_diff:.6f}")
    
    if width_improved:
        print(f"✅ SUCCESS: Conformal width moved closer to target!")
    else:
        print(f"❌ FAILURE: Conformal width did not improve!")
    
    return cf_samples, losses

if __name__ == "__main__":
    test_pure_width_loss()
