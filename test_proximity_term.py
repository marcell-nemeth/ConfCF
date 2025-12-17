#!/usr/bin/env python3
"""
Test that the proximity term is working in the loss function.
"""

import numpy as np
import tensorflow as tf
from src.forecastcf import ForecastCF
from src.conformal_prediction import ConformalPredictor
from src.forecasting_models import SimpleLSTM

def test_proximity_term():
    """Test that the proximity term is working."""
    
    print("="*60)
    print("TESTING PROXIMITY TERM IN LOSS FUNCTION")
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
    
    # Test with different conformal weights to see the effect
    conformal_weights = [0.1, 1.0, 5.0]
    
    for conformal_weight in conformal_weights:
        print(f"\n{'='*40}")
        print(f"TESTING WITH CONFORMAL WEIGHT: {conformal_weight}")
        print(f"{'='*40}")
        
        # Create ForecastCF model
        cf_model = ForecastCF(
            max_iter=20,  # Few iterations for testing
            optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.01),
            pred_margin_weight=1.0,
            step_weights=np.ones((1, 1, n_timesteps, n_features)),
            random_state=42,
            conformal_predictor=conformal_predictor,
            conformal_weight=conformal_weight,
        )
        cf_model.fit(model)
        
        print(f"Generating counterfactuals with conformal_weight={conformal_weight}...")
        
        try:
            # Generate counterfactuals
            cf_samples, losses, metadata = cf_model.transform(
                X, width_reduction_target
            )
            
            print(f"✅ SUCCESS: No error occurred!")
            print(f"CF input range: [{np.min(cf_samples):.4f}, {np.max(cf_samples):.4f}]")
            print(f"Input change magnitude: {np.mean(np.abs(X - cf_samples)):.6f}")
            
            # Check if input actually changed
            input_changed = np.mean(np.abs(X - cf_samples)) > 1e-6
            if input_changed:
                print(f"✅ SUCCESS: Input time series was modified!")
            else:
                print(f"❌ FAILURE: Input time series was not modified!")
            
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
            
            print(f"Final conformal width: {final_width:.6f}")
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
            
            # Store results for comparison
            if conformal_weight == 0.1:
                low_weight_change = np.mean(np.abs(X - cf_samples))
                low_weight_width = final_width
            elif conformal_weight == 1.0:
                medium_weight_change = np.mean(np.abs(X - cf_samples))
                medium_weight_width = final_width
            elif conformal_weight == 5.0:
                high_weight_change = np.mean(np.abs(X - cf_samples))
                high_weight_width = final_width
            
        except Exception as e:
            print(f"❌ FAILURE: Error occurred with conformal_weight={conformal_weight}!")
            print(f"Error: {e}")
    
    # Compare results across different weights
    print(f"\n{'='*60}")
    print("COMPARISON ACROSS DIFFERENT CONFORMAL WEIGHTS")
    print(f"{'='*60}")
    
    try:
        print(f"Low weight (0.1):")
        print(f"  - Input change: {low_weight_change:.6f}")
        print(f"  - Final width: {low_weight_width:.6f}")
        
        print(f"Medium weight (1.0):")
        print(f"  - Input change: {medium_weight_change:.6f}")
        print(f"  - Final width: {medium_weight_width:.6f}")
        
        print(f"High weight (5.0):")
        print(f"  - Input change: {high_weight_change:.6f}")
        print(f"  - Final width: {high_weight_width:.6f}")
        
        # Check if higher conformal weight leads to more input change
        weight_effect = high_weight_change > medium_weight_change > low_weight_change
        print(f"Higher conformal weight leads to more input change: {weight_effect}")
        
        if weight_effect:
            print(f"✅ SUCCESS: Proximity term is working - higher conformal weight allows more input change!")
        else:
            print(f"⚠️  PARTIAL: Proximity term effect is not clear")
            
    except NameError:
        print("Could not compare results due to errors in some runs")
    
    return cf_samples, losses

if __name__ == "__main__":
    test_proximity_term()
