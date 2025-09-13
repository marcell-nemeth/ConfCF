"""
Synthetic data generation module for counterfactual forecasting experiments.
This module provides various synthetic time series patterns for testing.
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Union
import matplotlib.pyplot as plt


class SyntheticDataGenerator:
    """
    Generates synthetic time series data with various patterns for counterfactual forecasting experiments.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the synthetic data generator.
        
        Parameters:
        -----------
        random_state : int
            Random seed for reproducibility
        """
        self.random_state = random_state
        np.random.seed(random_state)
    
    def generate_trend_series(self, 
                            n_series: int = 100, 
                            length: int = 100, 
                            trend_strength: float = 0.02,
                            noise_level: float = 0.1) -> np.ndarray:
        """
        Generate time series with linear trends.
        
        Parameters:
        -----------
        n_series : int
            Number of time series to generate
        length : int  
            Length of each time series
        trend_strength : float
            Strength of the trend (slope)
        noise_level : float
            Standard deviation of noise
            
        Returns:
        --------
        np.ndarray
            Generated time series data of shape (n_series, length)
        """
        data = []
        for i in range(n_series):
            # Random trend slope
            slope = np.random.normal(trend_strength, trend_strength/3)
            # Random intercept
            intercept = np.random.normal(50, 10)
            
            # Generate base trend
            t = np.arange(length)
            trend = intercept + slope * t
            
            # Add noise
            noise = np.random.normal(0, noise_level, length)
            series = trend + noise
            
            data.append(series)
        
        return np.array(data)
    
    def generate_seasonal_series(self, 
                               n_series: int = 100,
                               length: int = 100,
                               season_length: int = 12,
                               amplitude: float = 5.0,
                               noise_level: float = 0.1) -> np.ndarray:
        """
        Generate time series with seasonal patterns.
        
        Parameters:
        -----------
        n_series : int
            Number of time series to generate
        length : int
            Length of each time series
        season_length : int
            Length of seasonal cycle
        amplitude : float
            Amplitude of seasonal pattern
        noise_level : float
            Standard deviation of noise
            
        Returns:
        --------
        np.ndarray
            Generated time series data of shape (n_series, length)
        """
        data = []
        for i in range(n_series):
            # Random parameters
            amp = np.random.normal(amplitude, amplitude/3)
            phase = np.random.uniform(0, 2*np.pi)
            baseline = np.random.normal(50, 10)
            
            # Generate seasonal pattern
            t = np.arange(length)
            seasonal = amp * np.sin(2 * np.pi * t / season_length + phase)
            
            # Add baseline and noise
            noise = np.random.normal(0, noise_level, length)
            series = baseline + seasonal + noise
            
            data.append(series)
        
        return np.array(data)
    
    def generate_trend_seasonal_series(self, 
                                     n_series: int = 100,
                                     length: int = 100,
                                     trend_strength: float = 0.02,
                                     season_length: int = 12,
                                     amplitude: float = 5.0,
                                     noise_level: float = 0.1) -> np.ndarray:
        """
        Generate time series with both trend and seasonal components.
        
        Parameters:
        -----------
        n_series : int
            Number of time series to generate
        length : int
            Length of each time series
        trend_strength : float
            Strength of the trend
        season_length : int
            Length of seasonal cycle
        amplitude : float
            Amplitude of seasonal pattern
        noise_level : float
            Standard deviation of noise
            
        Returns:
        --------
        np.ndarray
            Generated time series data of shape (n_series, length)
        """
        data = []
        for i in range(n_series):
            # Random parameters
            slope = np.random.normal(trend_strength, trend_strength/3)
            intercept = np.random.normal(50, 10)
            amp = np.random.normal(amplitude, amplitude/3)
            phase = np.random.uniform(0, 2*np.pi)
            
            # Generate components
            t = np.arange(length)
            trend = intercept + slope * t
            seasonal = amp * np.sin(2 * np.pi * t / season_length + phase)
            
            # Add noise
            noise = np.random.normal(0, noise_level, length)
            series = trend + seasonal + noise
            
            data.append(series)
        
        return np.array(data)
    
    def generate_ar_series(self, 
                          n_series: int = 100,
                          length: int = 100,
                          ar_params: List[float] = [0.7, -0.2],
                          noise_level: float = 1.0) -> np.ndarray:
        """
        Generate autoregressive time series.
        
        Parameters:
        -----------
        n_series : int
            Number of time series to generate
        length : int
            Length of each time series
        ar_params : List[float]
            Autoregressive parameters
        noise_level : float
            Standard deviation of noise
            
        Returns:
        --------
        np.ndarray
            Generated time series data of shape (n_series, length)
        """
        data = []
        p = len(ar_params)
        
        for i in range(n_series):
            # Generate noise
            noise = np.random.normal(0, noise_level, length)
            series = np.zeros(length)
            
            # Initialize with noise
            series[:p] = noise[:p]
            
            # Generate AR series
            for t in range(p, length):
                ar_term = sum(ar_params[j] * series[t-j-1] for j in range(p))
                series[t] = ar_term + noise[t]
            
            data.append(series)
        
        return np.array(data)
    
    def generate_mixed_patterns(self, 
                              n_series: int = 400,
                              length: int = 100) -> Tuple[np.ndarray, List[str]]:
        """
        Generate a mix of different time series patterns.
        
        Parameters:
        -----------
        n_series : int
            Total number of time series to generate
        length : int
            Length of each time series
            
        Returns:
        --------
        Tuple[np.ndarray, List[str]]
            Generated time series data and pattern labels
        """
        n_per_pattern = n_series // 4
        
        # Generate different patterns
        trend_data = self.generate_trend_series(n_per_pattern, length)
        seasonal_data = self.generate_seasonal_series(n_per_pattern, length)
        trend_seasonal_data = self.generate_trend_seasonal_series(n_per_pattern, length)
        ar_data = self.generate_ar_series(n_per_pattern, length)
        
        # Combine data
        all_data = np.vstack([trend_data, seasonal_data, trend_seasonal_data, ar_data])
        
        # Create labels
        labels = (["trend"] * n_per_pattern + 
                 ["seasonal"] * n_per_pattern +
                 ["trend_seasonal"] * n_per_pattern + 
                 ["autoregressive"] * n_per_pattern)
        
        return all_data, labels
    
    def visualize_samples(self, 
                         data: np.ndarray, 
                         labels: List[str] = None,
                         n_samples: int = 4,
                         figsize: Tuple[int, int] = (15, 10)) -> None:
        """
        Visualize sample time series from each pattern type.
        
        Parameters:
        -----------
        data : np.ndarray
            Time series data
        labels : List[str]
            Pattern labels
        n_samples : int
            Number of samples per pattern to show
        figsize : Tuple[int, int]
            Figure size
        """
        if labels is None:
            labels = ["unknown"] * len(data)
        
        unique_labels = list(set(labels))
        n_patterns = len(unique_labels)
        
        fig, axes = plt.subplots(n_patterns, n_samples, figsize=figsize)
        if n_patterns == 1:
            axes = axes.reshape(1, -1)
        
        for i, pattern in enumerate(unique_labels):
            # Get indices for this pattern
            pattern_indices = [j for j, label in enumerate(labels) if label == pattern]
            sample_indices = np.random.choice(pattern_indices, n_samples, replace=False)
            
            for j, idx in enumerate(sample_indices):
                axes[i, j].plot(data[idx])
                axes[i, j].set_title(f"{pattern.title()} - Sample {j+1}")
                axes[i, j].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


def create_synthetic_dataset(n_series: int = 400, 
                           length: int = 100,
                           random_state: int = 42) -> Tuple[pd.DataFrame, List[str]]:
    """
    Create a complete synthetic dataset for counterfactual forecasting experiments.
    
    Parameters:
    -----------
    n_series : int
        Total number of time series to generate
    length : int
        Length of each time series
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    Tuple[pd.DataFrame, List[str]]
        DataFrame with time series data and pattern labels
    """
    generator = SyntheticDataGenerator(random_state=random_state)
    data, labels = generator.generate_mixed_patterns(n_series, length)
    
    # Convert to DataFrame
    columns = [f"t_{i}" for i in range(length)]
    df = pd.DataFrame(data, columns=columns)
    df['pattern'] = labels
    
    return df, labels