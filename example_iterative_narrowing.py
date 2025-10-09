#!/usr/bin/env python3
"""
Example: Using Iterative Conformal Interval Narrowing

This example demonstrates how to use the new iterative narrowing mechanism
for counterfactual generation.
"""

import sys
import os
import warnings

os.environ['TF_USE_LEGACY_KERAS'] = 'True'
warnings.filterwarnings('ignore')

sys.path.append('./src')

from pipeline import CounterfactualPipeline

# Example 1: Basic usage with default parameters (5 iterations, 1% narrowing)
print("="*80)
print("EXAMPLE 1: Default Iterative Narrowing")
print("="*80)

pipeline = CounterfactualPipeline(random_state=42)

results = pipeline.run_complete_pipeline(
    n_series=100,
    length=80,
    back_horizon=20,
    horizon=5,
    model_names=['gru'],
    desired_change=0.3,
    n_cf_samples=3  # Only 3 samples to see detailed output
)

print("\n" + "="*80)
print("EXAMPLE 1 COMPLETED")
print("="*80)
print()

# Example 2: Custom narrowing parameters
print("="*80)
print("EXAMPLE 2: Custom Narrowing Parameters")
print("="*80)
print("Using 3 iterations with 2% narrowing per step")
print()

pipeline2 = CounterfactualPipeline(random_state=43)

# Generate data
df, labels = pipeline2.generate_synthetic_data(n_series=100, length=80)

# Prepare data
dataset = pipeline2.prepare_data(df, back_horizon=20, horizon=5)

# Train models
models = pipeline2.train_models(dataset, model_names=['gru'], epochs=10)

# Generate counterfactuals with custom narrowing
cf_results = pipeline2.generate_counterfactuals(
    models, 
    dataset, 
    desired_change=0.3, 
    n_samples=3,
    use_iterative_narrowing=True,
    narrowing_iterations=3,      # Only 3 iterations
    narrowing_percent=0.02,      # 2% narrowing per iteration
)

print("\n" + "="*80)
print("EXAMPLE 2 COMPLETED")
print("="*80)
print()

# Example 3: Disable iterative narrowing (standard optimization)
print("="*80)
print("EXAMPLE 3: Standard Optimization (No Narrowing)")
print("="*80)
print("Comparison: Running without iterative narrowing")
print()

pipeline3 = CounterfactualPipeline(random_state=44)

# Generate data
df, labels = pipeline3.generate_synthetic_data(n_series=100, length=80)

# Prepare data
dataset = pipeline3.prepare_data(df, back_horizon=20, horizon=5)

# Train models
models = pipeline3.train_models(dataset, model_names=['gru'], epochs=10)

# Generate counterfactuals WITHOUT narrowing
cf_results = pipeline3.generate_counterfactuals(
    models, 
    dataset, 
    desired_change=0.3, 
    n_samples=3,
    use_iterative_narrowing=False,  # Disable iterative narrowing
)

print("\n" + "="*80)
print("EXAMPLE 3 COMPLETED")
print("="*80)
print()

print("="*80)
print("ALL EXAMPLES COMPLETED!")
print("="*80)
print()
print("Summary:")
print("  - Example 1: Default narrowing (5 iterations, 1% per step)")
print("  - Example 2: Custom narrowing (3 iterations, 2% per step)")
print("  - Example 3: Standard optimization (no narrowing)")
print()
print("The plots show how the counterfactuals evolve through")
print("the narrowing iterations, with progressively tighter")
print("conformal interval constraints.")

