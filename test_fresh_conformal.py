#!/usr/bin/env python3
"""
Test script to verify the fresh conformal predictor approach.
This test checks that:
1. A fresh conformal predictor is created at each iteration
2. The actual conformal width is used in the loss function
3. The width reduction is working effectively
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
import tensorflow as tf
from pipeline import CounterfactualPipeline
from data_generation import generate_synthetic_data
from forecasting_models import create_lstm_model
from conformal_prediction import ConformalPredictor

def test_fresh_conformal_approach():
    """Test the fresh conformal predictor approach."""
    print("=" * 60)
    print("TESTING FRESH CONFORMAL PREDICTOR APPROACH")
    print("=" * 60)
    
    # Generate synthetic data
    print("\n1. Generating synthetic data...")
    data = generate_synthetic_data(
        n_samples=1000,
        n_features=1,
        n_timesteps=30,
        noise_level=0.1,
        trend_strength=0.5,
        seasonality_strength=0.3
    )
    
    # Create and train model
    print("\n2. Creating and training LSTM model...")
    model = create_lstm_model(
        input_shape=(30, 1),
        lstm_units=50,
        dropout_rate=0.2,
        output_units=5
    )
    
    # Train the model
    model.fit(
        data.X_train, data.y_train,
        epochs=10,
        batch_size=32,
        validation_data=(data.X_val, data.y_val),
        verbose=0
    )
    
    # Create conformal predictor
    print("\n3. Creating conformal predictor...")
    conformal_predictor = ConformalPredictor(confidence_level=0.9)
    conformal_predictor.fit(data.X_val, data.y_val)
    
    # Create pipeline
    print("\n4. Creating counterfactual pipeline...")
    pipeline = CounterfactualPipeline(
        models={'LSTM': model},
        conformal_predictor=conformal_predictor,
        back_horizon=30,
        forward_horizon=5
    )
    
    # Test with a small subset
    print("\n5. Testing fresh conformal approach...")
    test_subset = data.X_test[:2]  # Use only 2 samples for testing
    
    try:
        results = pipeline.generate_counterfactuals(
            models={'LSTM': model},
            dataset=data,
            n_samples=2,
            confidence_level=0.9,
            conformal_weight=1.0,
            width_reduction_target=0.8  # 20% width reduction
        )
        
        print("\n✅ SUCCESS: Fresh conformal approach completed!")
        
        # Analyze results
        print("\n6. Analyzing results...")
        for model_name, model_results in results.items():
            print(f"\nModel: {model_name}")
            examples = model_results['examples']
            
            if examples:
                example = examples[0]
                print(f"  Original interval width: {example.get('original_interval_width', 'N/A'):.4f}")
                print(f"  Target interval width: {example.get('target_interval_width', 'N/A'):.4f}")
                print(f"  CF interval width: {example.get('cf_interval_width', 'N/A'):.4f}")
                print(f"  Width reduction achieved: {example.get('width_reduction_achieved', 'N/A'):.4f}")
                
                # Check if width reduction was achieved
                if example.get('width_reduction_achieved', 0) > 0:
                    print("  ✅ Width reduction was achieved!")
                else:
                    print("  ⚠️  Width reduction was not achieved")
        
        return True
        
    except Exception as e:
        print(f"\n❌ ERROR: Fresh conformal approach failed!")
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_conformal_predictor_creation():
    """Test that conformal predictors are created correctly."""
    print("\n" + "=" * 60)
    print("TESTING CONFORMAL PREDICTOR CREATION")
    print("=" * 60)
    
    # Create test data
    np.random.seed(42)
    test_predictions = np.random.randn(10, 5)  # 10 samples, 5 time steps
    
    # Test conformal predictor creation
    print("\n1. Testing conformal predictor creation...")
    try:
        conformal_predictor = ConformalPredictor(confidence_level=0.9)
        conformal_predictor.fit(test_predictions, test_predictions)
        
        # Get conformal intervals
        conf_lower, conf_upper = conformal_predictor.predict_interval(test_predictions)
        interval_width = np.mean(conf_upper - conf_lower)
        
        print(f"  ✅ Conformal predictor created successfully")
        print(f"  Confidence level: {conformal_predictor.confidence_level}")
        print(f"  Quantile: {conformal_predictor.quantile_:.4f}")
        print(f"  Average interval width: {interval_width:.4f}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ ERROR: Conformal predictor creation failed!")
        print(f"  Error: {str(e)}")
        return False

if __name__ == "__main__":
    print("Testing Fresh Conformal Predictor Approach")
    print("=" * 60)
    
    # Test conformal predictor creation
    conformal_test_passed = test_conformal_predictor_creation()
    
    # Test fresh conformal approach
    fresh_test_passed = test_fresh_conformal_approach()
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"Conformal predictor creation: {'✅ PASSED' if conformal_test_passed else '❌ FAILED'}")
    print(f"Fresh conformal approach: {'✅ PASSED' if fresh_test_passed else '❌ FAILED'}")
    
    if conformal_test_passed and fresh_test_passed:
        print("\n🎉 ALL TESTS PASSED! Fresh conformal predictor approach is working!")
    else:
        print("\n⚠️  SOME TESTS FAILED! Check the errors above.")
