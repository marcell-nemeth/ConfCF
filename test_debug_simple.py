#!/usr/bin/env python3
"""
Simple debug test to check input changes and conformal intervals.
"""

import sys
import os
sys.path.append('src')

import numpy as np
import pandas as pd
from pipeline import CounterfactualPipeline

def test_debug_simple():
    """Simple test with debugging."""
    
    print("=" * 60)
    print("SIMPLE DEBUG TEST")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = CounterfactualPipeline(random_state=42)
    
    # Generate very small dataset
    print("\n1. Generating synthetic data...")
    df, labels = pipeline.generate_synthetic_data(n_series=5, length=20)
    
    # Prepare data
    print("\n2. Preparing data...")
    dataset = pipeline.prepare_data(df, back_horizon=5, horizon=2)
    
    # Train a single model
    print("\n3. Training model...")
    models = pipeline.train_models(dataset, model_names=["gru"], epochs=2, batch_size=4)
    
    # Test with one sample
    print("\n4. Testing counterfactual generation...")
    cf_results = pipeline.generate_counterfactuals(
        models, 
        dataset, 
        n_samples=1,
        width_reduction_target=0.8,  # 20% reduction
        conformal_weight=1.0,
        confidence_level=0.9
    )
    
    print("\n5. Results:")
    model_name = "gru"
    cf_data = cf_results[model_name]["ForecastCF"]
    metadata = cf_data["metadata"]
    
    # Check input changes
    original_input = dataset.X_test[0]
    cf_input = cf_data["cf_samples"][0]
    input_change = np.mean(np.abs(original_input - cf_input))
    
    print(f"Input change magnitude: {input_change:.6f}")
    if input_change < 1e-6:
        print("⚠️  WARNING: Input did not change!")
    else:
        print("✓ Input changed successfully")
    
    # Check conformal intervals
    original_width = np.mean(metadata["original_interval_width"])
    cf_width = np.mean(metadata["cf_interval_width"])
    
    print(f"Original interval width: {original_width:.6f}")
    print(f"CF interval width: {cf_width:.6f}")
    
    print(f"\n{'='*60}")
    print("DEBUG TEST COMPLETED")
    print("=" * 60)

if __name__ == "__main__":
    try:
        test_debug_simple()
    except Exception as e:
        print(f"Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
