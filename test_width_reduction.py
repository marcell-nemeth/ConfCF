#!/usr/bin/env python3
"""
Test script for the new conformal interval width reduction approach.
"""

import sys
import os
sys.path.append('src')

import numpy as np
import pandas as pd
from pipeline import CounterfactualPipeline

def test_width_reduction_approach():
    """Test the new conformal interval width reduction approach."""
    
    print("=" * 60)
    print("TESTING CONFORMAL INTERVAL WIDTH REDUCTION APPROACH")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = CounterfactualPipeline(random_state=42)
    
    # Generate small dataset for testing
    print("\n1. Generating synthetic data...")
    df, labels = pipeline.generate_synthetic_data(n_series=50, length=60)
    
    # Prepare data
    print("\n2. Preparing data...")
    dataset = pipeline.prepare_data(df, back_horizon=15, horizon=4)
    
    # Train a single model for testing
    print("\n3. Training model...")
    models = pipeline.train_models(dataset, model_names=["gru"], epochs=5, batch_size=16)
    
    # Test different width reduction targets
    width_targets = [0.9, 0.8, 0.7, 0.6]
    
    for target in width_targets:
        print(f"\n{'='*40}")
        print(f"TESTING WIDTH REDUCTION TARGET: {target*100:.0f}%")
        print(f"{'='*40}")
        
        # Generate counterfactuals with width reduction
        cf_results = pipeline.generate_counterfactuals(
            models, 
            dataset, 
            n_samples=5,
            width_reduction_target=target,
            conformal_weight=1.0,
            confidence_level=0.9
        )
        
        # Extract results
        model_name = "gru"
        cf_data = cf_results[model_name]["ForecastCF"]
        metadata = cf_data["metadata"]
        
        # Print results
        original_width = np.mean(metadata["original_interval_width"])
        target_width = np.mean(metadata["target_interval_width"])
        cf_width = np.mean(metadata["cf_interval_width"])
        reduction_achieved = np.mean(metadata["width_reduction_achieved"]) * 100
        
        print(f"\nResults for {target*100:.0f}% width reduction target:")
        print(f"  Original interval width: {original_width:.4f}")
        print(f"  Target interval width: {target_width:.4f}")
        print(f"  CF interval width: {cf_width:.4f}")
        print(f"  Width reduction achieved: {reduction_achieved:.1f}%")
        print(f"  Validity: {cf_data['validity']:.3f}")
        print(f"  Proximity: {cf_data['proximity']:.3f}")
        
        # Check if width reduction was achieved
        if cf_width <= target_width * 1.1:  # Allow 10% tolerance
            print(f"  ✓ Width reduction target achieved!")
        else:
            print(f"  ✗ Width reduction target not achieved")
    
    print(f"\n{'='*60}")
    print("TEST COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    try:
        test_width_reduction_approach()
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
