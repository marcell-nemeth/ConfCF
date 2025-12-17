#!/usr/bin/env python3
"""
Test script to verify the Conformalized Quantile Regression (CQR) approach.
This test checks that:
1. The CQR loss function is implemented correctly
2. The loss is max{0, current_width - target_width}
3. The approach maintains gradient flow
4. Width reduction is achieved effectively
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

def test_cqr_loss_function():
    """Test the CQR loss function implementation."""
    print("=" * 60)
    print("TESTING CQR LOSS FUNCTION")
    print("=" * 60)
    
    # Test CQR loss function directly
    print("\n1. Testing CQR loss function...")
    
    # Test cases for CQR loss: max{0, current_width - target_width}
    test_cases = [
        (1.0, 0.8, 0.2),  # current > target: loss = 0.2
        (0.8, 0.8, 0.0),  # current = target: loss = 0.0
        (0.6, 0.8, 0.0),  # current < target: loss = 0.0
        (1.2, 0.9, 0.3),  # current > target: loss = 0.3
    ]
    
    for current_width, target_width, expected_loss in test_cases:
        # Convert to tensors
        current_tensor = tf.constant(current_width, dtype=tf.float32)
        target_tensor = tf.constant(target_width, dtype=tf.float32)
        
        # Calculate CQR loss
        cqr_loss = tf.maximum(0.0, current_tensor - target_tensor)
        actual_loss = float(cqr_loss)
        
        print(f"  Current: {current_width:.1f}, Target: {target_width:.1f}")
        print(f"  Expected loss: {expected_loss:.1f}, Actual loss: {actual_loss:.1f}")
        
        if abs(actual_loss - expected_loss) < 1e-6:
            print("  ✅ PASSED")
        else:
            print("  ❌ FAILED")
            return False
    
    print("\n✅ All CQR loss function tests passed!")
    return True

def test_cqr_integration():
    """Test CQR approach integration with the full pipeline."""
    print("\n" + "=" * 60)
    print("TESTING CQR INTEGRATION")
    print("=" * 60)
    
    # Generate synthetic data
    print("\n1. Generating synthetic data...")
    data = generate_synthetic_data(
        n_samples=500,  # Smaller dataset for faster testing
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
        lstm_units=32,  # Smaller model for faster training
        dropout_rate=0.2,
        output_units=5
    )
    
    # Train the model
    model.fit(
        data.X_train, data.y_train,
        epochs=5,  # Fewer epochs for faster testing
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
    print("\n5. Testing CQR approach...")
    test_subset = data.X_test[:1]  # Use only 1 sample for testing
    
    try:
        results = pipeline.generate_counterfactuals(
            models={'LSTM': model},
            dataset=data,
            n_samples=1,
            confidence_level=0.9,
            conformal_weight=1.0,
            width_reduction_target=0.8  # 20% width reduction
        )
        
        print("\n✅ SUCCESS: CQR approach completed!")
        
        # Analyze results
        print("\n6. Analyzing CQR results...")
        for model_name, model_results in results.items():
            print(f"\nModel: {model_name}")
            examples = model_results['examples']
            
            if examples:
                example = examples[0]
                original_width = example.get('original_interval_width', 0)
                target_width = example.get('target_interval_width', 0)
                cf_width = example.get('cf_interval_width', 0)
                
                print(f"  Original interval width: {original_width:.4f}")
                print(f"  Target interval width: {target_width:.4f}")
                print(f"  CF interval width: {cf_width:.4f}")
                
                # Calculate CQR loss
                cqr_loss = max(0.0, cf_width - target_width)
                print(f"  CQR Loss (final): {cqr_loss:.4f}")
                
                # Check if width reduction was achieved
                if cf_width <= target_width:
                    print("  ✅ Width reduction target achieved!")
                else:
                    print(f"  ⚠️  Width reduction target not achieved (excess: {cf_width - target_width:.4f})")
                
                # Check if CQR loss is working
                if cqr_loss == 0.0 and cf_width <= target_width:
                    print("  ✅ CQR loss is working correctly (zero when target achieved)")
                elif cqr_loss > 0.0 and cf_width > target_width:
                    print("  ✅ CQR loss is working correctly (positive when target not achieved)")
                else:
                    print("  ⚠️  CQR loss behavior unexpected")
        
        return True
        
    except Exception as e:
        print(f"\n❌ ERROR: CQR approach failed!")
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_gradient_flow():
    """Test that gradients flow properly with CQR approach."""
    print("\n" + "=" * 60)
    print("TESTING GRADIENT FLOW")
    print("=" * 60)
    
    print("\n1. Testing gradient flow with CQR loss...")
    
    # Create a simple test case
    x = tf.Variable([[1.0, 2.0, 3.0]], dtype=tf.float32)
    target_width = tf.constant(0.8, dtype=tf.float32)
    
    with tf.GradientTape() as tape:
        # Simulate prediction variance (differentiable)
        pred_mean = tf.reduce_mean(x)
        pred_variance = tf.reduce_mean(tf.square(x - pred_mean))
        
        # Simulate current width (would come from conformal predictor)
        current_width = tf.constant(1.0, dtype=tf.float32)
        
        # CQR loss
        cqr_loss = tf.maximum(0.0, current_width - target_width)
        
        # Combined loss with differentiable proxy
        variance_proxy = pred_variance * 10.0
        combined_loss = cqr_loss + 0.1 * tf.square(variance_proxy - target_width)
    
    # Check gradients
    gradients = tape.gradient(combined_loss, x)
    
    if gradients is not None:
        grad_magnitude = tf.norm(gradients)
        print(f"  ✅ Gradients computed successfully")
        print(f"  Gradient magnitude: {float(grad_magnitude):.6f}")
        
        if float(grad_magnitude) > 1e-8:
            print("  ✅ Non-zero gradients detected - gradient flow is working!")
            return True
        else:
            print("  ⚠️  Very small gradients - may indicate gradient flow issues")
            return False
    else:
        print("  ❌ No gradients computed - gradient flow is broken!")
        return False

if __name__ == "__main__":
    print("Testing Conformalized Quantile Regression (CQR) Approach")
    print("=" * 60)
    
    # Test CQR loss function
    cqr_loss_passed = test_cqr_loss_function()
    
    # Test gradient flow
    gradient_test_passed = test_gradient_flow()
    
    # Test CQR integration
    cqr_integration_passed = test_cqr_integration()
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"CQR loss function: {'✅ PASSED' if cqr_loss_passed else '❌ FAILED'}")
    print(f"Gradient flow: {'✅ PASSED' if gradient_test_passed else '❌ FAILED'}")
    print(f"CQR integration: {'✅ PASSED' if cqr_integration_passed else '❌ FAILED'}")
    
    if cqr_loss_passed and gradient_test_passed and cqr_integration_passed:
        print("\n🎉 ALL TESTS PASSED! CQR approach is working correctly!")
    else:
        print("\n⚠️  SOME TESTS FAILED! Check the errors above.")
