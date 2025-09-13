#!/usr/bin/env python3
"""
Simple test script to verify the basic functionality works without TensorFlow.
"""

import sys
import os
sys.path.append('./src')

# Test data generation
print("Testing data generation...")
from data_generation import SyntheticDataGenerator, create_synthetic_dataset

generator = SyntheticDataGenerator(random_state=42)

# Generate different patterns
trend_data = generator.generate_trend_series(n_series=20, length=50)
print(f"✓ Trend data shape: {trend_data.shape}")

seasonal_data = generator.generate_seasonal_series(n_series=20, length=50)
print(f"✓ Seasonal data shape: {seasonal_data.shape}")

ar_data = generator.generate_ar_series(n_series=20, length=50)
print(f"✓ AR data shape: {ar_data.shape}")

# Test complete dataset creation
df, labels = create_synthetic_dataset(n_series=80, length=50, random_state=42)
print(f"✓ Complete dataset shape: {df.shape}")
print(f"✓ Pattern distribution: {df['pattern'].value_counts().to_dict()}")

print("\n" + "="*50)
print("BASIC FUNCTIONALITY TEST PASSED!")
print("="*50)
print("\nData generation module is working correctly.")
print("To use the full pipeline, install TensorFlow and other dependencies:")
print("pip install tensorflow==2.11.1 nbeats-keras tfts")

if __name__ == "__main__":
    pass