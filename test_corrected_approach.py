#!/usr/bin/env python3
"""
Test the corrected conformal interval width reduction approach.
"""

import numpy as np
import tensorflow as tf
from src.forecastcf import ForecastCF
from src.conformal_prediction import ConformalPredictor
from src.forecasting_models import SimpleLSTM

def test_corrected_approach():
    """Test the corrected approach with target bounds around original predictions."""
    
    print("="*60)
    print("TESTING CORRECTED CONFORMAL INTERVAL WIDTH REDUCTION")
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
    
    # Set target width (20% reduction)
    width_reduction_target = 0.8
    target_interval_width = original_interval_width * width_reduction_target
    print(f"Target interval width ({width_reduction_target*100:.0f}% reduction): {np.mean(target_interval_width):.4f}")
    
    # Create target bounds around ORIGINAL predictions with reduced width
    target_max_bound_lst = []
    target_min_bound_lst = []
    for i in range(len(X)):
        target_half_width = target_interval_width[i] / 2.0
        target_max_bound = original_predictions[i] + target_half_width
        target_min_bound = original_predictions[i] - target_half_width
        target_max_bound_lst.append(target_max_bound)
        target_min_bound_lst.append(target_min_bound)
    
    print(f"\nTarget bounds created around original predictions:")
    print(f"Target max bound range: [{np.min(target_max_bound_lst):.4f}, {np.max(target_max_bound_lst):.4f}]")
    print(f"Target min bound range: [{np.min(target_min_bound_lst):.4f}, {np.max(target_min_bound_lst):.4f}]")
    
    # Create ForecastCF model
    cf_model = ForecastCF(
        max_iter=50,  # Reduced for testing
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.01),  # Higher learning rate
        pred_margin_weight=1.0,
        step_weights=np.ones((1, 1, n_timesteps, n_features)),
        random_state=42,
        conformal_predictor=conformal_predictor,
        conformal_weight=10.0,  # High weight to force changes
    )
    cf_model.fit(model)
    
    print(f"\nGenerating counterfactuals with target bounds...")
    
    # Generate counterfactuals
    cf_samples, losses, metadata = cf_model.transform(
        X, target_max_bound_lst, target_min_bound_lst
    )
    
    print(f"\nResults:")
    print(f"CF input range: [{np.min(cf_samples):.4f}, {np.max(cf_samples):.4f}]")
    print(f"Input change magnitude: {np.mean(np.abs(X - cf_samples)):.6f}")
    
    # Get CF predictions
    cf_predictions = model.predict(cf_samples)
    print(f"CF predictions range: [{np.min(cf_predictions):.4f}, {np.max(cf_predictions):.4f}]")
    
    # Check if CF predictions are within target bounds
    within_bounds = True
    for i in range(len(X)):
        cf_pred = cf_predictions[i]
        max_bound = target_max_bound_lst[i]
        min_bound = target_min_bound_lst[i]
        
        if np.any(cf_pred > max_bound) or np.any(cf_pred < min_bound):
            within_bounds = False
            print(f"Sample {i}: CF predictions outside target bounds!")
            print(f"  CF pred range: [{np.min(cf_pred):.4f}, {np.max(cf_pred):.4f}]")
            print(f"  Target bounds: [{np.min(min_bound):.4f}, {np.max(max_bound):.4f}]")
        else:
            print(f"Sample {i}: CF predictions within target bounds ✓")
    
    if within_bounds:
        print(f"\n✅ SUCCESS: All CF predictions are within target bounds!")
    else:
        print(f"\n❌ FAILURE: Some CF predictions are outside target bounds")
    
    return cf_samples, cf_predictions, target_max_bound_lst, target_min_bound_lst

if __name__ == "__main__":
    test_corrected_approach()
