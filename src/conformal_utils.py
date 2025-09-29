"""
Conformal Prediction utilities for time series forecasting.
Implements conformal prediction to provide prediction intervals with statistical guarantees.
"""

import numpy as np
import tensorflow as tf
from typing import Tuple, Optional


def compute_conformal_intervals(
    model: tf.keras.Model,
    calibration_data: np.ndarray,
    alpha: float = 0.1,
    method: str = "residual"
) -> Tuple[float, float]:
    """
    Compute conformal prediction intervals using calibration data.
    
    Parameters
    ----------
    model : tf.keras.Model
        The trained forecasting model
    calibration_data : np.ndarray
        Calibration data of shape (n_samples, n_timesteps, n_features)
    alpha : float, optional
        Significance level (1 - confidence level), default 0.1 (90% confidence)
    method : str, optional
        Method for computing intervals ("residual" or "quantile"), default "residual"
        
    Returns
    -------
    Tuple[float, float]
        Lower and upper quantiles for prediction intervals
    """
    # Get predictions on calibration data
    predictions = model.predict(calibration_data, verbose=0)
    
    if method == "residual":
        # Compute residuals (absolute errors)
        # For time series, we need to get the actual values to compute residuals
        # This is a simplified version - in practice, you'd need the actual targets
        residuals = np.abs(predictions)  # Simplified: using predictions as proxy
    else:
        # Quantile method - use prediction values directly
        residuals = predictions.flatten()
    
    # Compute quantiles for conformal intervals
    lower_quantile = np.quantile(residuals, alpha / 2)
    upper_quantile = np.quantile(residuals, 1 - alpha / 2)
    
    return lower_quantile, upper_quantile


def get_prediction_intervals(
    predictions: np.ndarray,
    lower_quantile: float,
    upper_quantile: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get prediction intervals for given predictions.
    
    Parameters
    ----------
    predictions : np.ndarray
        Model predictions
    lower_quantile : float
        Lower quantile from conformal calibration
    upper_quantile : float
        Upper quantile from conformal calibration
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Lower and upper bounds for prediction intervals
    """
    lower_bounds = predictions - lower_quantile
    upper_bounds = predictions + upper_quantile
    
    return lower_bounds, upper_bounds


def compute_interval_width(
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray
) -> np.ndarray:
    """
    Compute the width of prediction intervals.
    
    Parameters
    ----------
    lower_bounds : np.ndarray
        Lower bounds of prediction intervals
    upper_bounds : np.ndarray
        Upper bounds of prediction intervals
        
    Returns
    -------
    np.ndarray
        Width of prediction intervals
    """
    return upper_bounds - lower_bounds


def conformal_prediction_loss(
    model: tf.keras.Model,
    input_data: tf.Tensor,
    alpha: float = 0.1,
    split_ratio: float = 0.6,
    return_intervals: bool = False,
    target_length: Optional[int] = None,
) -> tf.Tensor:
    """
    Compute conformal prediction loss for counterfactual optimization.
    
    This function:
    1. Uses the FULL input as context (model expects back_horizon length)
    2. Predicts the last 40% of the input using recursive prediction
    3. Uses the actual last 40% of the input as ground truth
    4. Computes residuals between predictions and ground truth
    5. Applies conformal prediction to get intervals
    6. Returns the width of the intervals as loss
    
    Parameters
    ----------
    model : tf.keras.Model
        The forecasting model
    input_data : tf.Tensor
        Input time series data
    alpha : float, optional
        Significance level for conformal prediction, default 0.1
    split_ratio : float, optional
        Ratio for splitting input (context vs prediction), default 0.6
    return_intervals : bool, optional
        Whether to also return the conformal interval bounds
    target_length : int, optional
        Overrides ``split_ratio`` and sets the length of the predicted segment used
        for interval computation. When provided the last ``target_length`` timesteps
        of ``input_data`` are treated as ground truth.
        
    Returns
    -------
    tf.Tensor or Tuple[tf.Tensor, tf.Tensor, tf.Tensor]
        Mean interval width as loss. When ``return_intervals`` is True, also returns
        tensors for lower and upper bounds of the conformal prediction intervals.
    """
    # Get input shape
    batch_size, n_timesteps, n_features = input_data.shape

    if target_length is not None:
        target_length = max(1, min(int(target_length), n_timesteps))
        split_point = n_timesteps - target_length
    else:
        split_point = int(n_timesteps * split_ratio)
        if split_point >= n_timesteps:
            split_point = max(n_timesteps - 1, 0)

    # Get the ground truth (last 40% of input)
    ground_truth_full = input_data[:, split_point:, :]
    ground_truth_length = ground_truth_full.shape[1]

    if ground_truth_length == 0:
        raise ValueError("Ground truth segment for conformal prediction is empty.")

    # Use the FULL input as context for recursive prediction
    # The model was trained with back_horizon length, so we must use the full input
    predictions = recursive_predict(
        model, input_data, target_length=ground_truth_length
    )
    
    # Now both predictions and ground truth should have the same length
    ground_truth = ground_truth_full
    
    # Compute residuals (absolute errors) between predictions and ground truth
    residuals = tf.abs(predictions - ground_truth)
    
    # Compute quantiles for conformal intervals using residuals
    residuals_flat = tf.reshape(residuals, [-1])
    
    if TFP_AVAILABLE:
        lower_quantile = tfp.stats.quantiles(residuals_flat, q=alpha / 2)
        upper_quantile = tfp.stats.quantiles(residuals_flat, q=1 - alpha / 2)
    else:
        # Fallback to numpy quantiles
        residuals_numpy = residuals_flat.numpy()
        lower_quantile_np = np.quantile(residuals_numpy, alpha / 2)
        upper_quantile_np = np.quantile(residuals_numpy, 1 - alpha / 2)
        lower_quantile = tf.constant(lower_quantile_np, dtype=tf.float32)
        upper_quantile = tf.constant(upper_quantile_np, dtype=tf.float32)
    
    # Get prediction intervals
    lower_bounds = predictions - upper_quantile
    upper_bounds = predictions + upper_quantile
    
    # Compute interval width as loss
    interval_width = upper_bounds - lower_bounds
    mean_width = tf.reduce_mean(interval_width)

    if return_intervals:
        return mean_width, lower_bounds, upper_bounds

    return mean_width


def recursive_predict(
    model: tf.keras.Model,
    context: tf.Tensor,
    target_length: int,
    max_iterations: int = 10
) -> tf.Tensor:
    """
    Generate predictions recursively until reaching target length.
    
    Parameters
    ----------
    model : tf.keras.Model
        The forecasting model
    context : tf.Tensor
        Initial context of shape (batch_size, n_timesteps, n_features)
    target_length : int
        Desired length of predictions
    max_iterations : int, optional
        Maximum number of recursive iterations, default 10
        
    Returns
    -------
    tf.Tensor
        Predictions of shape (batch_size, target_length, n_features)
    """
    batch_size, n_timesteps, n_features = context.shape
    all_predictions = []
    current_context = context
    
    iterations = 0
    while len(all_predictions) * model.output_shape[1] < target_length and iterations < max_iterations:
        # Get predictions from current context
        pred = model(current_context)
        
        # Reshape predictions to match input format
        if len(pred.shape) == 2:
            # If model outputs 2D, reshape to 3D
            pred = tf.reshape(pred, [batch_size, -1, n_features])
        elif len(pred.shape) == 3 and pred.shape[2] == 1:
            # If model outputs 3D with single feature, keep as is
            pass
        else:
            # If model outputs 3D with multiple features, keep as is
            pass
        
        all_predictions.append(pred)
        
        # Update context by appending predictions
        # Take the last part of current context and append new predictions
        context_length = current_context.shape[1]
        pred_length = pred.shape[1]
        
        # Create new context by sliding window
        if context_length >= pred_length:
            # Slide the window: remove first pred_length steps, add new predictions
            new_context = tf.concat([
                current_context[:, pred_length:, :],  # Remove first pred_length steps
                pred  # Add new predictions
            ], axis=1)
        else:
            # If context is shorter than prediction, use all context + predictions
            new_context = tf.concat([current_context, pred], axis=1)
        
        current_context = new_context
        iterations += 1
    
    # Concatenate all predictions
    if all_predictions:
        full_predictions = tf.concat(all_predictions, axis=1)
        # Truncate to target length if we generated more than needed
        if full_predictions.shape[1] > target_length:
            full_predictions = full_predictions[:, :target_length, :]
        return full_predictions
    else:
        # Fallback: return zeros if no predictions generated
        return tf.zeros([batch_size, target_length, n_features], dtype=tf.float32)


def split_time_series(
    data: np.ndarray,
    split_ratio: float = 0.6
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split time series data into context and prediction parts.
    
    Parameters
    ----------
    data : np.ndarray
        Time series data of shape (n_samples, n_timesteps, n_features)
    split_ratio : float, optional
        Ratio for splitting, default 0.6
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Context and prediction parts
    """
    split_point = int(data.shape[1] * split_ratio)
    context = data[:, :split_point, :]
    prediction = data[:, split_point:, :]
    
    return context, prediction


# Import tensorflow probability for quantile computation
try:
    import tensorflow_probability as tfp
    TFP_AVAILABLE = True
except ImportError:
    print("Warning: tensorflow-probability not installed. Using numpy for quantile computation.")
    tfp = None
    TFP_AVAILABLE = False
