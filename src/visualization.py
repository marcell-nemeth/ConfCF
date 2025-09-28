"""
Visualization utilities for counterfactual forecasting experiments.
Provides functions for plotting time series, counterfactuals, and evaluation metrics.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional, Dict
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class CFVisualization:
    """
    Visualization class for counterfactual forecasting results.
    """

    def __init__(self, style: str = "seaborn-v0_8", figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize the visualization class.

        Parameters:
        -----------
        style : str
            Matplotlib style to use
        figsize : tuple
            Default figure size
        """
        plt.style.use(style)
        self.figsize = figsize
        sns.set_palette("husl")

    def plot_time_series_samples(
        self,
        data: np.ndarray,
        labels: List[str] = None,
        n_samples: int = 4,
        title: str = "Time Series Samples",
    ):
        """
        Plot sample time series from different patterns.

        Parameters:
        -----------
        data : np.ndarray
            Time series data
        labels : List[str], optional
            Pattern labels
        n_samples : int
            Number of samples per pattern to show
        title : str
            Plot title
        """
        if labels is None:
            labels = ["unknown"] * len(data)

        unique_labels = list(set(labels))
        n_patterns = len(unique_labels)

        fig, axes = plt.subplots(n_patterns, n_samples, figsize=(15, 3 * n_patterns))
        if n_patterns == 1:
            axes = axes.reshape(1, -1)

        for i, pattern in enumerate(unique_labels):
            pattern_indices = [j for j, label in enumerate(labels) if label == pattern]
            sample_indices = np.random.choice(pattern_indices, n_samples, replace=False)

            for j, idx in enumerate(sample_indices):
                axes[i, j].plot(data[idx], linewidth=2)
                axes[i, j].set_title(f"{pattern.title()} - Sample {j+1}")
                axes[i, j].grid(True, alpha=0.3)
                axes[i, j].set_xlabel("Time Step")
                axes[i, j].set_ylabel("Value")

        plt.suptitle(title, fontsize=16, y=0.98)
        plt.tight_layout()
        plt.show()

    def plot_counterfactual_example(
        self,
        original: np.ndarray,
        counterfactual: np.ndarray,
        original_pred: np.ndarray,
        cf_pred: np.ndarray,
        upper_bound: np.ndarray,
        lower_bound: np.ndarray,
        back_horizon: int,
        title: str = "Counterfactual Example",
        cp_lower: Optional[np.ndarray] = None,
        cp_upper: Optional[np.ndarray] = None,
        cp_label: str = "Conformal Interval",
    ):
        """
        Plot a single counterfactual example with bounds, predictions, and optional conformal intervals.

        Parameters:
        -----------
        original : np.ndarray
            Original time series
        counterfactual : np.ndarray
            Counterfactual time series
        original_pred : np.ndarray
            Original predictions
        cf_pred : np.ndarray
            Counterfactual predictions
        upper_bound : np.ndarray
            Upper bound constraints
        lower_bound : np.ndarray
            Lower bound constraints
        back_horizon : int
            Number of input time steps
        title : str
            Plot title
        cp_lower / cp_upper : Optional[np.ndarray]
            Conformal interval lower/upper for the original prediction
        cp_label : str
            Legend label for conformal interval
        """
        fig, ax = plt.subplots(1, 1, figsize=self.figsize)

        # Time indices
        input_indices = np.arange(back_horizon)
        forecast_indices = np.arange(back_horizon, back_horizon + len(original_pred))

        # Plot input time series
        ax.plot(
            input_indices,
            original.flatten()[:back_horizon],
            "b-",
            linewidth=2,
            label="Original Input",
            alpha=0.8,
        )
        ax.plot(
            input_indices,
            counterfactual.flatten()[:back_horizon],
            "orange",
            linewidth=2,
            label="Counterfactual Input",
            alpha=0.8,
        )

        # Plot predictions
        ax.scatter(
            forecast_indices,
            original_pred.flatten(),
            color="blue",
            s=60,
            label="Original Prediction",
            marker="o",
            alpha=0.8,
        )
        ax.scatter(
            forecast_indices,
            cf_pred.flatten(),
            color="orange",
            s=60,
            label="CF Prediction",
            marker="s",
            alpha=0.8,
        )

        # Desired bounds
        ax.fill_between(
            forecast_indices,
            upper_bound.flatten(),
            lower_bound.flatten(),
            alpha=0.2,
            color="red",
            label="Desired Range",
        )
        ax.plot(forecast_indices, upper_bound.flatten(), "r--", alpha=0.7)
        ax.plot(forecast_indices, lower_bound.flatten(), "r--", alpha=0.7)

        # Conformal prediction interval (optional)
        if (cp_lower is not None) and (cp_upper is not None):
            ax.fill_between(
                forecast_indices,
                cp_upper.flatten(),
                cp_lower.flatten(),
                alpha=0.2,
                color="green",
                label=cp_label,
            )
            ax.plot(forecast_indices, cp_upper.flatten(), color="green", alpha=0.7, linestyle="--")
            ax.plot(forecast_indices, cp_lower.flatten(), color="green", alpha=0.7, linestyle="--")

        # Vertical line separating input and forecast
        ax.axvline(x=back_horizon - 0.5, color="gray", linestyle=":", alpha=0.7)

        ax.set_xlabel("Time Step")
        ax.set_ylabel("Value")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_multiple_counterfactuals(
        self, examples: List[Dict], back_horizon: int, n_examples: int = 3
    ):
        """
        Plot multiple counterfactual examples in a grid.

        Parameters:
        -----------
        examples : List[Dict]
            List of example dictionaries containing data and predictions
        back_horizon : int
            Number of input time steps
        n_examples : int
            Number of examples to plot
        """
        fig, axes = plt.subplots(n_examples, 1, figsize=(12, 4 * n_examples))
        if n_examples == 1:
            axes = [axes]

        for i, example in enumerate(examples[:n_examples]):
            ax = axes[i]

            original = example["original"]
            counterfactual = example["counterfactual"]
            original_pred = example["original_pred"]
            cf_pred = example["cf_pred"]
            upper_bound = example["upper_bound"]
            lower_bound = example["lower_bound"]
            cp_lower = example.get("cp_lower")
            cp_upper = example.get("cp_upper")
            cp_label = example.get("cp_label", "Conformal Interval")

            # Time indices
            input_indices = np.arange(back_horizon)
            forecast_indices = np.arange(
                back_horizon, back_horizon + len(original_pred)
            )

            # Plot input time series
            ax.plot(
                input_indices,
                original.flatten()[:back_horizon],
                "b-",
                linewidth=2,
                label="Original Input",
                alpha=0.8,
            )
            ax.plot(
                input_indices,
                counterfactual.flatten()[:back_horizon],
                "orange",
                linewidth=2,
                label="Counterfactual Input",
                alpha=0.8,
            )

            # Plot predictions
            ax.scatter(
                forecast_indices,
                original_pred.flatten(),
                color="blue",
                s=60,
                label="Original Prediction",
                marker="o",
                alpha=0.8,
            )
            ax.scatter(
                forecast_indices,
                cf_pred.flatten(),
                color="orange",
                s=60,
                label="CF Prediction",
                marker="s",
                alpha=0.8,
            )

            # Desired bounds
            ax.fill_between(
                forecast_indices,
                upper_bound.flatten(),
                lower_bound.flatten(),
                alpha=0.2,
                color="red",
                label="Desired Range",
            )
            ax.plot(forecast_indices, upper_bound.flatten(), "r--", alpha=0.7)
            ax.plot(forecast_indices, lower_bound.flatten(), "r--", alpha=0.7)

            # Conformal interval (optional)
            if (cp_lower is not None) and (cp_upper is not None):
                ax.fill_between(
                    forecast_indices,
                    cp_upper.flatten(),
                    cp_lower.flatten(),
                    alpha=0.2,
                    color="green",
                    label=cp_label,
                )
                ax.plot(forecast_indices, cp_upper.flatten(), color="green", alpha=0.7, linestyle="--")
                ax.plot(forecast_indices, cp_lower.flatten(), color="green", alpha=0.7, linestyle="--")

            # Vertical line
            ax.axvline(x=back_horizon - 0.5, color="gray", linestyle=":", alpha=0.7)

            ax.set_xlabel("Time Step")
            ax.set_ylabel("Value")
            ax.set_title(f"Counterfactual Example {i+1}")
            if i == 0:
                ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def plot_evaluation_metrics(
        self,
        results: Dict[str, Dict],
        metrics: List[str] = ["validity_ratio", "proximity", "compactness"],
    ):
        """
        Plot evaluation metrics comparison across different methods.

        Parameters:
        -----------
        results : Dict[str, Dict]
            Results dictionary with method names as keys
        metrics : List[str]
            List of metrics to plot
        """
        n_metrics = len(metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5))
        if n_metrics == 1:
            axes = [axes]

        methods = list(results.keys())

        for i, metric in enumerate(metrics):
            values = [results[method][metric] for method in methods]

            bars = axes[i].bar(methods, values, alpha=0.7)
            axes[i].set_title(f"{metric.replace('_', ' ').title()}")
            axes[i].set_ylabel("Score")
            axes[i].tick_params(axis="x", rotation=45)

            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                axes[i].text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 0.01,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                )

        plt.tight_layout()
        plt.show()

    def plot_interactive_counterfactual(
        self,
        original: np.ndarray,
        counterfactual: np.ndarray,
        original_pred: np.ndarray,
        cf_pred: np.ndarray,
        upper_bound: np.ndarray,
        lower_bound: np.ndarray,
        back_horizon: int,
        title: str = "Interactive Counterfactual",
        cp_lower: Optional[np.ndarray] = None,
        cp_upper: Optional[np.ndarray] = None,
        cp_label: str = "Conformal Interval",
    ):
        """
        Create an interactive plotly visualization of counterfactual example.

        Parameters:
        -----------
        original : np.ndarray
            Original time series
        counterfactual : np.ndarray
            Counterfactual time series
        original_pred : np.ndarray
            Original predictions
        cf_pred : np.ndarray
            Counterfactual predictions
        upper_bound : np.ndarray
            Upper bound constraints
        lower_bound : np.ndarray
            Lower bound constraints
        back_horizon : int
            Number of input time steps
        title : str
            Plot title
        cp_lower / cp_upper : Optional[np.ndarray]
            Conformal interval lower/upper for the original prediction
        cp_label : str
            Legend label for conformal interval
        """
        # Time indices
        input_indices = np.arange(back_horizon)
        forecast_indices = np.arange(back_horizon, back_horizon + len(original_pred))

        fig = go.Figure()

        # Original input series
        fig.add_trace(
            go.Scatter(
                x=input_indices,
                y=original.flatten()[:back_horizon],
                mode="lines",
                name="Original Input",
                line=dict(color="blue", width=3),
            )
        )

        # Counterfactual input series
        fig.add_trace(
            go.Scatter(
                x=input_indices,
                y=counterfactual.flatten()[:back_horizon],
                mode="lines",
                name="Counterfactual Input",
                line=dict(color="orange", width=3),
            )
        )

        # Original predictions
        fig.add_trace(
            go.Scatter(
                x=forecast_indices,
                y=original_pred.flatten(),
                mode="markers",
                name="Original Prediction",
                marker=dict(color="blue", size=10, symbol="circle"),
            )
        )

        # Counterfactual predictions
        fig.add_trace(
            go.Scatter(
                x=forecast_indices,
                y=cf_pred.flatten(),
                mode="markers",
                name="CF Prediction",
                marker=dict(color="orange", size=10, symbol="square"),
            )
        )

        # Bounds area
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([forecast_indices, forecast_indices[::-1]]),
                y=np.concatenate([upper_bound.flatten(), lower_bound.flatten()[::-1]]),
                fill="toself",
                fillcolor="rgba(255,0,0,0.2)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Desired Range",
            )
        )

        # Upper bound line
        fig.add_trace(
            go.Scatter(
                x=forecast_indices,
                y=upper_bound.flatten(),
                mode="lines",
                name="Upper Bound",
                line=dict(color="red", width=2, dash="dash"),
                showlegend=False,
            )
        )

        # Lower bound line
        fig.add_trace(
            go.Scatter(
                x=forecast_indices,
                y=lower_bound.flatten(),
                mode="lines",
                name="Lower Bound",
                line=dict(color="red", width=2, dash="dash"),
                showlegend=False,
            )
        )

        # Conformal interval (optional)
        if (cp_lower is not None) and (cp_upper is not None):
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([forecast_indices, forecast_indices[::-1]]),
                    y=np.concatenate([cp_upper.flatten(), cp_lower.flatten()[::-1]]),
                    fill="toself",
                    fillcolor="rgba(0,128,0,0.2)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name=cp_label,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=forecast_indices,
                    y=cp_upper.flatten(),
                    mode="lines",
                    name=f"{cp_label} Upper",
                    line=dict(color="green", width=2, dash="dash"),
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=forecast_indices,
                    y=cp_lower.flatten(),
                    mode="lines",
                    name=f"{cp_label} Lower",
                    line=dict(color="green", width=2, dash="dash"),
                    showlegend=False,
                )
            )

        # Vertical line
        fig.add_vline(x=back_horizon - 0.5, line_dash="dot", line_color="gray")

        fig.update_layout(
            title=title,
            xaxis_title="Time Step",
            yaxis_title="Value",
            hovermode="x unified",
            width=800,
            height=500,
        )

        fig.show()

    def plot_pattern_distribution(self, data: np.ndarray, labels: List[str]):
        """
        Plot distribution of different time series patterns.

        Parameters:
        -----------
        data : np.ndarray
            Time series data
        labels : List[str]
            Pattern labels
        """
        unique_labels, counts = np.unique(labels, return_counts=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Bar plot of counts
        bars = ax1.bar(unique_labels, counts, alpha=0.7)
        ax1.set_title("Pattern Distribution")
        ax1.set_ylabel("Count")
        ax1.tick_params(axis="x", rotation=45)

        # Add count labels
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.01,
                f"{count}",
                ha="center",
                va="bottom",
            )

        # Pie chart
        ax2.pie(counts, labels=unique_labels, autopct="%1.1f%%", startangle=90)
        ax2.set_title("Pattern Percentage")

        plt.tight_layout()
        plt.show()


def create_example_plots():
    """
    Create example plots to demonstrate visualization capabilities.
    """
    # This function can be used to test the visualization functionality
    pass
