#!/usr/bin/env python3
"""
Simple test to verify that original and target conformal widths are different.
"""

import numpy as np
import tensorflow as tf
from src.conformal_prediction import ConformalPredictor

def test_width_difference():
    """Test that original and target conformal widths are different."""
    
    print("="*60)
    print("TESTING CONFORMAL WIDTH DIFFERENCE")
    print("="*60)
    
    # Create simple test data
    np.random.seed(42)
    
    # Create some predictions
    predictions = np.random.randn(5, 3)  # 5 samples, 3 time steps
    print(f"Predictions shape: {predictions.shape}")
    print(f"Predictions range: [{np.min(predictions):.4f}, {np.max(predictions):.4f}]")
    
    # Create original conformal predictor
    original_conformal_predictor = ConformalPredictor(confidence_level=0.9)
    original_conformal_predictor.fit(predictions, predictions)
    
    # Get original conformal intervals
    orig_conf_lower, orig_conf_upper = original_conformal_predictor.predict_interval(predictions)
    original_interval_width = orig_conf_upper - orig_conf_lower
    original_quantile = original_conformal_predictor.quantile_
    
    print(f"\nOriginal conformal predictor:")
    print(f"  Quantile (half-width): {original_quantile:.4f}")
    print(f"  Mean interval width: {np.mean(original_interval_width):.4f}")
    
    # Create custom conformal predictor with reduced width
    width_reduction_target = 0.8
    target_quantile = original_quantile * width_reduction_target
    
    custom_conformal_predictor = ConformalPredictor(confidence_level=0.9)
    custom_conformal_predictor.quantile_ = target_quantile
    
    # Get target conformal intervals using the same predictions
    target_conf_lower, target_conf_upper = custom_conformal_predictor.predict_interval(predictions)
    target_interval_width = target_conf_upper - target_conf_lower
    
    print(f"\nCustom conformal predictor:")
    print(f"  Quantile (half-width): {target_quantile:.4f}")
    print(f"  Mean interval width: {np.mean(target_interval_width):.4f}")
    
    # Compare the widths
    print(f"\nComparison:")
    print(f"  Original width: {np.mean(original_interval_width):.4f}")
    print(f"  Target width: {np.mean(target_interval_width):.4f}")
    print(f"  Width reduction: {(1 - np.mean(target_interval_width) / np.mean(original_interval_width)) * 100:.1f}%")
    
    # Test with a single sample
    test_pred = predictions[0:1]
    orig_lower, orig_upper = original_conformal_predictor.predict_interval(test_pred)
    target_lower, target_upper = custom_conformal_predictor.predict_interval(test_pred)
    
    print(f"\nSingle sample test:")
    print(f"  Original range: [{np.min(orig_lower):.4f}, {np.max(orig_upper):.4f}]")
    print(f"  Target range: [{np.min(target_lower):.4f}, {np.max(target_upper):.4f}]")
    print(f"  Original width: {np.mean(orig_upper - orig_lower):.4f}")
    print(f"  Target width: {np.mean(target_upper - target_lower):.4f}")
    
    # Verify they are different
    widths_different = not np.allclose(original_interval_width, target_interval_width, rtol=1e-6)
    print(f"\nAre widths different? {widths_different}")
    
    if widths_different:
        print("✅ SUCCESS: Original and target conformal widths are different!")
    else:
        print("❌ FAILURE: Original and target conformal widths are the same!")
    
    return original_conformal_predictor, custom_conformal_predictor

if __name__ == "__main__":
    test_width_difference()
