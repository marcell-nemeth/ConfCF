"""
Conformal Prediction for Time Series Forecasting.
Provides statistically valid prediction intervals with coverage guarantees.
"""

import numpy as np
import tensorflow as tf
from typing import Tuple, Optional


class ConformalPredictor:
    """
    Conformal prediction to generate prediction intervals for time series forecasting.
    
    Uses the split conformal prediction method to provide distribution-free prediction
    intervals with finite-sample coverage guarantees.
    """
    
    def __init__(self, confidence_level: float = 0.9):
        """
        Initialize conformal predictor.
        
        Parameters
        ----------
        confidence_level : float, optional
            Desired coverage level (e.g., 0.9 for 90% confidence), default 0.9
        """
        if not 0 < confidence_level < 1:
            raise ValueError("confidence_level must be between 0 and 1")
        
        self.confidence_level = confidence_level
        self.alpha = 1 - confidence_level
        self.quantile_ = None
        
    def calibrate(
        self, 
        model: tf.keras.Model, 
        X_cal: np.ndarray, 
        Y_cal: np.ndarray
    ) -> 'ConformalPredictor':
        """
        Calibrate the conformal predictor on a calibration set.
        
        Parameters
        ----------
        model : tf.keras.Model
            Trained forecasting model
        X_cal : np.ndarray
            Calibration input data of shape (n_samples, n_timesteps, n_features)
        Y_cal : np.ndarray
            Calibration target data of shape (n_samples, horizon, n_features)
            
        Returns
        -------
        self
            Returns self for method chaining
        """
        # Get predictions on calibration set
        predictions = model.predict(X_cal, verbose=0)
        
        # Compute absolute residuals for each sample and timestep
        residuals = np.abs(Y_cal - predictions)
        
        # For each sample, take the maximum residual across the forecast horizon
        # This ensures coverage across all forecast steps
        max_residuals = np.max(residuals, axis=1).flatten()
        
        # Compute the quantile for the desired confidence level
        # Using ceiling to ensure valid coverage (conservative)
        n = len(max_residuals)
        q = np.ceil((n + 1) * (1 - self.alpha)) / n
        q = min(q, 1.0)  # Ensure q doesn't exceed 1
        
        self.quantile_ = np.quantile(max_residuals, q)
        
        return self
    
    def predict_interval(
        self, 
        predictions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate prediction intervals for given point predictions.
        
        Parameters
        ----------
        predictions : np.ndarray
            Point predictions from the model
            
        Returns
        -------
        lower_bounds : np.ndarray
            Lower bounds of prediction intervals
        upper_bounds : np.ndarray
            Upper bounds of prediction intervals
        """
        if self.quantile_ is None:
            raise RuntimeError("Must call calibrate() before predict_interval()")
        
        lower_bounds = predictions - self.quantile_
        upper_bounds = predictions + self.quantile_
        
        return lower_bounds, upper_bounds
    
    def get_interval_width(self) -> float:
        """
        Get the width of the prediction interval.
        
        Returns
        -------
        float
            Half-width of the prediction interval (± value around predictions)
        """
        if self.quantile_ is None:
            raise RuntimeError("Must call calibrate() before get_interval_width()")
        
        return self.quantile_


def compute_conformal_intervals(
    model: tf.keras.Model,
    X_cal: np.ndarray,
    Y_cal: np.ndarray,
    X_test: np.ndarray,
    confidence_level: float = 0.9
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience function to compute conformal prediction intervals.
    
    Parameters
    ----------
    model : tf.keras.Model
        Trained forecasting model
    X_cal : np.ndarray
        Calibration input data
    Y_cal : np.ndarray
        Calibration target data
    X_test : np.ndarray
        Test input data for which to generate intervals
    confidence_level : float, optional
        Desired coverage level, default 0.9
        
    Returns
    -------
    predictions : np.ndarray
        Point predictions
    lower_bounds : np.ndarray
        Lower bounds of prediction intervals
    upper_bounds : np.ndarray
        Upper bounds of prediction intervals
    """
    # Create and calibrate predictor
    cp = ConformalPredictor(confidence_level=confidence_level)
    cp.calibrate(model, X_cal, Y_cal)
    
    # Get predictions and intervals
    predictions = model.predict(X_test, verbose=0)
    lower_bounds, upper_bounds = cp.predict_interval(predictions)
    
    return predictions, lower_bounds, upper_bounds


def evaluate_coverage(
    Y_true: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray
) -> float:
    """
    Evaluate empirical coverage of prediction intervals.
    
    Parameters
    ----------
    Y_true : np.ndarray
        True target values
    lower_bounds : np.ndarray
        Lower bounds of prediction intervals
    upper_bounds : np.ndarray
        Upper bounds of prediction intervals
        
    Returns
    -------
    float
        Empirical coverage rate (proportion of true values within intervals)
    """
    in_interval = (Y_true >= lower_bounds) & (Y_true <= upper_bounds)
    coverage = np.mean(in_interval)
    
    return coverage

