#!/usr/bin/env python3
"""
Simple test to verify the NameError fix.
"""

import numpy as np
import tensorflow as tf
from src.forecastcf import ForecastCF
from src.conformal_prediction import ConformalPredictor
from src.forecasting_models import SimpleLSTM

def test_simple_fix():
    """Test that the NameError is fixed."""
    
    print("Testing NameError fix...")
    
    # Create simple test data
    np.random.seed(42)
    tf.random.set_seed(42)
    
    # Generate synthetic time series data
    n_samples = 1
    n_timesteps = 5
    n_features = 1
    
    X = np.random.randn(n_samples, n_timesteps, n_features)
    
    # Create a simple model
    model = SimpleLSTM(units=5, forecast_horizon=3)
    model.fit(X, X[:, -3:, :])
    
    # Create conformal predictor
    conformal_predictor = ConformalPredictor(confidence_level=0.9)
    
    # Get original predictions
    original_predictions = model.predict(X)
    conformal_predictor.fit(original_predictions, original_predictions)
    
    # Create target bounds
    target_max_bound = original_predictions[0] + 0.1
    target_min_bound = original_predictions[0] - 0.1
    
    # Create ForecastCF model
    cf_model = ForecastCF(
        max_iter=5,  # Very few iterations for quick test
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.01),
        pred_margin_weight=1.0,
        step_weights=np.ones((1, 1, n_timesteps, n_features)),
        random_state=42,
        conformal_predictor=conformal_predictor,
        conformal_weight=1.0,
    )
    cf_model.fit(model)
    
    print("Generating counterfactuals...")
    
    # This should not raise NameError anymore
    try:
        cf_samples, losses, metadata = cf_model.transform(
            X, [target_max_bound], [target_min_bound]
        )
        print("✅ SUCCESS: No NameError!")
        print(f"CF samples shape: {cf_samples.shape}")
        print(f"Input changed: {np.mean(np.abs(X - cf_samples)):.6f}")
    except NameError as e:
        print(f"❌ FAILURE: NameError still exists: {e}")
    except Exception as e:
        print(f"⚠️  Other error (not NameError): {e}")

if __name__ == "__main__":
    test_simple_fix()
