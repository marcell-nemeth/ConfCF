#!/usr/bin/env python3
"""
Test the bound constraint term and enhanced width reduction.
"""

import numpy as np
import tensorflow as tf
from src.forecastcf import ForecastCF
from src.conformal_prediction import ConformalPredictor
from src.forecasting_models import SimpleLSTM

def test_bound_constraint():
    """Test the bound constraint term and enhanced width reduction."""
    
    print("="*60)
    print("TESTING BOUND CONSTRAINT TERM AND ENHANCED WIDTH REDUCTION")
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
    print(f"- Width reduction loss should be the most important term (weight 10.0)")
    print(f"- Bound constraint loss should steer predictions into target range (weight 5.0)")
    print(f"- Change enforcement should ensure input modifications (weight 0.1)")
    print(f"- Directional loss should guide changes in right direction (weight 0.5)")
    
    # Create ForecastCF model
    cf_model = ForecastCF(
        max_iter=30,  # More iterations to see the effect
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.01),
        pred_margin_weight=1.0,
        step_weights=np.ones((1, 1, n_timesteps, n_features)),
        random_state=42,
        conformal_predictor=conformal_predictor,
        conformal_weight=1.0,
    )
    cf_model.fit(model)
    
    print(f"\n{'='*60}")
    print("GENERATING COUNTERFACTUALS - BOUND CONSTRAINT AND WIDTH REDUCTION")
    print(f"{'='*60}")
    
    try:
        # Generate counterfactuals - this should show the bound constraint and width reduction working
        cf_samples, losses, metadata = cf_model.transform(
            X, width_reduction_target
        )
        
        print(f"✅ SUCCESS: No error occurred!")
        print(f"CF input range: [{np.min(cf_samples):.4f}, {np.max(cf_samples):.4f}]")
        print(f"Input change magnitude: {np.mean(np.abs(X - cf_samples)):.6f}")
        
        # Check if input actually changed significantly
        input_changed = np.mean(np.abs(X - cf_samples)) > 0.05  # Should be significant change
        if input_changed:
            print(f"✅ SUCCESS: Input time series was significantly modified!")
        else:
            print(f"❌ FAILURE: Input time series was not significantly modified!")
        
        # Check if loss decreased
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
        
        # Check if predictions are within target bounds
        original_center = (conf_upper + conf_lower) / 2.0
        target_half_width = np.mean(target_interval_width) / 2.0
        target_upper = original_center + target_half_width
        target_lower = original_center - target_half_width
        
        within_target_bounds = np.all((cf_predictions >= target_lower) & (cf_predictions <= target_upper))
        print(f"\nCF predictions within target bounds: {within_target_bounds}")
        print(f"Target bounds: [{np.min(target_lower):.4f}, {np.max(target_upper):.4f}]")
        print(f"CF predictions range: [{np.min(cf_predictions):.4f}, {np.max(cf_predictions):.4f}]")
        
        if within_target_bounds:
            print(f"✅ SUCCESS: CF predictions are within target bounds!")
        else:
            print(f"⚠️  PARTIAL: CF predictions are not fully within target bounds")
        
        # Check if the input changed at every timestamp
        timestamp_changes = np.mean(np.abs(X - cf_samples), axis=0)
        print(f"\nChanges per timestamp: {timestamp_changes.flatten()}")
        
        all_timestamps_changed = np.all(timestamp_changes > 1e-6)
        if all_timestamps_changed:
            print(f"✅ SUCCESS: All timestamps were modified!")
        else:
            print(f"⚠️  PARTIAL: Some timestamps were not modified")
        
        return cf_samples, losses
        
    except Exception as e:
        print(f"❌ FAILURE: Error occurred!")
        print(f"Error: {e}")
        return None, None

if __name__ == "__main__":
    test_bound_constraint()
