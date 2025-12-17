#!/usr/bin/env python3
"""
Test that gradients are no longer zero with the new approach.
"""

import numpy as np
import tensorflow as tf
from src.forecastcf import ForecastCF
from src.conformal_prediction import ConformalPredictor
from src.forecasting_models import SimpleLSTM

def test_gradient_flow():
    """Test that gradients are no longer zero."""
    
    print("="*60)
    print("TESTING GRADIENT FLOW")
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
    
    # Set target width (10% reduction)
    width_reduction_target = 0.9
    target_interval_width = original_interval_width * width_reduction_target
    print(f"Target interval width: {np.mean(target_interval_width):.4f}")
    
    # Create ForecastCF model
    cf_model = ForecastCF(
        max_iter=10,  # Just a few iterations for testing
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.01),
        pred_margin_weight=1.0,
        step_weights=np.ones((1, 1, n_timesteps, n_features)),
        random_state=42,
        conformal_predictor=conformal_predictor,
        conformal_weight=5.0,  # High weight
    )
    cf_model.fit(model)
    
    print(f"\n{'='*60}")
    print("TESTING GRADIENT FLOW")
    print(f"{'='*60}")
    
    # Test gradient flow manually
    x_sample = X[0:1]
    step_weights = np.ones((1, 1, n_timesteps, n_features))
    
    # Get original prediction and conformal intervals
    original_pred = model.predict(x_sample)
    orig_conf_lower, orig_conf_upper = conformal_predictor.predict_interval(original_pred)
    target_width = np.mean(orig_conf_upper - orig_conf_lower) * width_reduction_target
    
    # Create a variable for the input
    z = tf.Variable(x_sample, dtype=tf.float32)
    
    # Test gradient computation
    with tf.GradientTape() as tape:
        loss, weighted_steps_loss, conformal_width_loss = cf_model.compute_loss(
            x_sample, z, step_weights, target_width, original_pred, orig_conf_lower, orig_conf_upper
        )
    
    grads = tape.gradient(loss, z)
    
    print(f"Loss: {float(loss):.6f}")
    print(f"Proximity loss: {float(weighted_steps_loss):.6f}")
    print(f"Conformal width loss: {float(conformal_width_loss):.6f}")
    
    if grads is not None:
        grad_magnitude = tf.norm(grads)
        print(f"Gradient magnitude: {float(grad_magnitude):.6f}")
        
        if float(grad_magnitude) > 1e-6:
            print("✅ SUCCESS: Gradients are non-zero!")
        else:
            print("❌ FAILURE: Gradients are still zero!")
    else:
        print("❌ FAILURE: No gradients computed!")
    
    # Test a few optimization steps
    print(f"\nTesting optimization steps:")
    optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=0.01)
    
    for i in range(5):
        with tf.GradientTape() as tape:
            loss, weighted_steps_loss, conformal_width_loss = cf_model.compute_loss(
                x_sample, z, step_weights, target_width, original_pred, orig_conf_lower, orig_conf_upper
            )
        
        grads = tape.gradient(loss, z)
        if grads is not None:
            optimizer.apply_gradients([(grads, z)])
            grad_magnitude = tf.norm(grads)
            print(f"  Step {i+1}: Loss = {float(loss):.6f}, Grad = {float(grad_magnitude):.6f}")
        else:
            print(f"  Step {i+1}: No gradients!")
            break
    
    # Check if input changed
    final_input = z.numpy()
    input_change = np.mean(np.abs(x_sample - final_input))
    print(f"\nInput change after optimization: {input_change:.6f}")
    
    if input_change > 1e-6:
        print("✅ SUCCESS: Input was modified during optimization!")
    else:
        print("❌ FAILURE: Input was not modified during optimization!")

if __name__ == "__main__":
    test_gradient_flow()
