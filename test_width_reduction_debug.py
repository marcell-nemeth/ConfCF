#!/usr/bin/env python3
"""
Debug script to test the width reduction approach and verify input changes.
"""

import sys
import os
sys.path.append('src')

import numpy as np
import pandas as pd
from pipeline import CounterfactualPipeline

def test_width_reduction_debug():
    """Test the width reduction approach with debugging."""
    
    print("=" * 60)
    print("DEBUGGING WIDTH REDUCTION APPROACH")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = CounterfactualPipeline(random_state=42)
    
    # Generate small dataset for testing
    print("\n1. Generating synthetic data...")
    df, labels = pipeline.generate_synthetic_data(n_series=20, length=40)
    
    # Prepare data
    print("\n2. Preparing data...")
    dataset = pipeline.prepare_data(df, back_horizon=10, horizon=3)
    
    # Train a single model for testing
    print("\n3. Training model...")
    models = pipeline.train_models(dataset, model_names=["gru"], epochs=3, batch_size=16)
    
    # Test with different confidence levels
    confidence_levels = [0.8, 0.9, 0.95]
    
    for conf_level in confidence_levels:
        print(f"\n{'='*40}")
        print(f"TESTING CONFIDENCE LEVEL: {conf_level*100:.0f}%")
        print(f"{'='*40}")
        
        # Generate counterfactuals with width reduction
        cf_results = pipeline.generate_counterfactuals(
            models, 
            dataset, 
            n_samples=1,
            width_reduction_target=0.8,  # 20% reduction
            conformal_weight=1.0,
            confidence_level=conf_level
        )
        
        # Extract results
        model_name = "gru"
        cf_data = cf_results[model_name]["ForecastCF"]
        metadata = cf_data["metadata"]
        
        # Get original and counterfactual data
        original_input = dataset.X_test[0]
        cf_input = cf_data["cf_samples"][0]
        
        # Check if input actually changed
        input_change = np.mean(np.abs(original_input - cf_input))
        print(f"Input change magnitude: {input_change:.6f}")
        
        if input_change < 1e-6:
            print("⚠️  WARNING: Input did not change!")
        else:
            print("✓ Input changed successfully")
        
        # Print width information
        original_width = np.mean(metadata["original_interval_width"])
        target_width = np.mean(metadata["target_interval_width"])
        cf_width = np.mean(metadata["cf_interval_width"])
        
        print(f"Original interval width: {original_width:.6f}")
        print(f"Target interval width: {target_width:.6f}")
        print(f"CF interval width: {cf_width:.6f}")
        
        # Check if widths are different for different confidence levels
        print(f"Confidence level: {conf_level*100:.0f}%")
        print(f"Expected: Different widths for different confidence levels")
        
        # Show some input values
        print(f"\nOriginal input (first 5 values): {original_input.flatten()[:5]}")
        print(f"CF input (first 5 values): {cf_input.flatten()[:5]}")
        print(f"Difference (first 5 values): {(cf_input - original_input).flatten()[:5]}")
    
    print(f"\n{'='*60}")
    print("DEBUG COMPLETED")
    print("=" * 60)

if __name__ == "__main__":
    try:
        test_width_reduction_debug()
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
