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
        conformal_lower: Optional[np.ndarray] = None,
        conformal_upper: Optional[np.ndarray] = None,
        conformal_confidence: Optional[float] = None,
        stage1_input: Optional[np.ndarray] = None,
        stage1_pred: Optional[np.ndarray] = None,
        stage1_upper: Optional[np.ndarray] = None,
        stage1_lower: Optional[np.ndarray] = None,
        cf_conformal_lower: Optional[np.ndarray] = None,
        cf_conformal_upper: Optional[np.ndarray] = None,
        original_interval_width: Optional[np.ndarray] = None,
        cf_interval_width: Optional[np.ndarray] = None,
        width_reduction_achieved: Optional[np.ndarray] = None,
    ):
        """
        Plot a single counterfactual example with bounds and predictions.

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
        conformal_lower : np.ndarray, optional
            Lower bounds of conformal prediction intervals
        conformal_upper : np.ndarray, optional
            Upper bounds of conformal prediction intervals
        conformal_confidence : float, optional
            Confidence level for conformal intervals (e.g., 0.9 for 90%)
        stage1_input : np.ndarray, optional
            Stage 1 counterfactual input (for iterative approach)
        stage1_pred : np.ndarray, optional
            Stage 1 counterfactual prediction (for iterative approach)
        stage1_upper : np.ndarray, optional
            Stage 1 upper bound
        stage1_lower : np.ndarray, optional
            Stage 1 lower bound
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

        # Plot desired bounds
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
        
        # Plot original conformal prediction intervals if available
        if conformal_lower is not None and conformal_upper is not None:
            conf_label = f"Original Conformal Interval ({int(conformal_confidence*100)}%)" if conformal_confidence else "Original Conformal Interval"
            ax.fill_between(
                forecast_indices,
                conformal_upper.flatten(),
                conformal_lower.flatten(),
                alpha=0.15,
                color="green",
                label=conf_label,
            )
            ax.plot(forecast_indices, conformal_upper.flatten(), "g-.", alpha=0.7, linewidth=1.5)
            ax.plot(forecast_indices, conformal_lower.flatten(), "g-.", alpha=0.7, linewidth=1.5)
        
        # Plot counterfactual conformal prediction intervals if available
        if cf_conformal_lower is not None and cf_conformal_upper is not None:
            cf_conf_label = f"CF Conformal Interval ({int(conformal_confidence*100)}%)" if conformal_confidence else "CF Conformal Interval"
            ax.fill_between(
                forecast_indices,
                cf_conformal_upper.flatten(),
                cf_conformal_lower.flatten(),
                alpha=0.2,
                color="orange",
                label=cf_conf_label,
            )
            ax.plot(forecast_indices, cf_conformal_upper.flatten(), "orange", linestyle="-.", alpha=0.7, linewidth=1.5)
            ax.plot(forecast_indices, cf_conformal_lower.flatten(), "orange", linestyle="-.", alpha=0.7, linewidth=1.5)
        
        # Plot Stage 1 results if iterative approach
        if stage1_input is not None and stage1_pred is not None:
            # Plot Stage 1 input
            ax.plot(
                input_indices,
                stage1_input.flatten()[:back_horizon],
                color="purple",
                linewidth=2,
                linestyle="--",
                label="Stage 1 CF Input",
                alpha=0.6,
            )
            
            # Plot Stage 1 prediction
            ax.scatter(
                forecast_indices,
                stage1_pred.flatten(),
                color="purple",
                s=60,
                label="Stage 1 CF Prediction",
                marker="^",
                alpha=0.7,
            )
            
            # Plot Stage 1 target bounds if available
            if stage1_upper is not None and stage1_lower is not None:
                ax.fill_between(
                    forecast_indices,
                    stage1_upper.flatten(),
                    stage1_lower.flatten(),
                    alpha=0.15,
                    color="purple",
                    label="Stage 1 Target Range",
                )
                ax.plot(forecast_indices, stage1_upper.flatten(), "purple", linestyle=":", alpha=0.5)
                ax.plot(forecast_indices, stage1_lower.flatten(), "purple", linestyle=":", alpha=0.5)

        # Vertical line separating input and forecast
        ax.axvline(x=back_horizon - 0.5, color="gray", linestyle=":", alpha=0.7)

        # Add width reduction information if available
        if (original_interval_width is not None and cf_interval_width is not None and 
            width_reduction_achieved is not None):
            orig_width = np.mean(original_interval_width)
            cf_width = np.mean(cf_interval_width)
            reduction = np.mean(width_reduction_achieved) * 100
            
            ax.text(0.02, 0.98, f'Width Reduction:\nOriginal: {orig_width:.4f}\nCF: {cf_width:.4f}\nAchieved: {reduction:.1f}%', 
                   transform=ax.transAxes, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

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
            filtered = example["filtered"]
            counterfactual = example["counterfactual"]
            original_pred = example["original_pred"]
            filtered_pred = example["filtered_pred"]
            cf_pred = example["cf_pred"]
            upper_bound = example["upper_bound"]
            lower_bound = example["lower_bound"]
            conformal_lower = example.get("conformal_lower")
            conformal_upper = example.get("conformal_upper")
            conformal_confidence = example.get("conformal_confidence")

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
            # Filtered input - REMOVED (not needed in width reduction approach)
            # ax.plot(
            #     input_indices,
            #     filtered.flatten()[:back_horizon],
            #     "black",
            #     linewidth=2,
            #     label="Filtered Input",
            #     alpha=0.8,
            # )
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
            # Filtered prediction - REMOVED (not needed in width reduction approach)
            # ax.scatter(
            #     forecast_indices,
            #     filtered_pred.flatten(),
            #     color="black",
            #     s=60,
            #     label="Filtered Prediction",
            #     marker="o",
            #     alpha=0.8,
            # )
            ax.scatter(
                forecast_indices,
                cf_pred.flatten(),
                color="orange",
                s=60,
                label="CF Prediction",
                marker="s",
                alpha=0.8,
            )

            # Plot desired bounds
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
            
            # Plot original conformal prediction intervals if available
            if conformal_lower is not None and conformal_upper is not None:
                conf_label = f"Original Conformal Interval ({int(conformal_confidence*100)}%)" if conformal_confidence else "Original Conformal Interval"
                ax.fill_between(
                    forecast_indices,
                    conformal_upper.flatten(),
                    conformal_lower.flatten(),
                    alpha=0.15,
                    color="green",
                    label=conf_label,
                )
                ax.plot(forecast_indices, conformal_upper.flatten(), "g-.", alpha=0.7, linewidth=1.5)
                ax.plot(forecast_indices, conformal_lower.flatten(), "g-.", alpha=0.7, linewidth=1.5)
            
            # Plot counterfactual conformal prediction intervals if available
            cf_conformal_lower = example.get("cf_conformal_lower")
            cf_conformal_upper = example.get("cf_conformal_upper")
            if cf_conformal_lower is not None and cf_conformal_upper is not None:
                cf_conf_label = f"CF Conformal Interval ({int(conformal_confidence*100)}%)" if conformal_confidence else "CF Conformal Interval"
                ax.fill_between(
                    forecast_indices,
                    cf_conformal_upper.flatten(),
                    cf_conformal_lower.flatten(),
                    alpha=0.2,
                    color="orange",
                    label=cf_conf_label,
                )
                ax.plot(forecast_indices, cf_conformal_upper.flatten(), "orange", linestyle="-.", alpha=0.7, linewidth=1.5)
                ax.plot(forecast_indices, cf_conformal_lower.flatten(), "orange", linestyle="-.", alpha=0.7, linewidth=1.5)
            
            # Plot Stage 1 results if available
            stage1_input = example.get("stage1_input")
            stage1_pred = example.get("stage1_pred")
            stage1_upper = example.get("stage1_upper")
            stage1_lower = example.get("stage1_lower")
            
            if stage1_input is not None and stage1_pred is not None:
                ax.plot(
                    input_indices,
                    stage1_input.flatten()[:back_horizon],
                    color="purple",
                    linewidth=2,
                    linestyle="--",
                    label="Stage 1 CF Input",
                    alpha=0.6,
                )
                ax.scatter(
                    forecast_indices,
                    stage1_pred.flatten(),
                    color="purple",
                    s=60,
                    label="Stage 1 CF Prediction",
                    marker="^",
                    alpha=0.7,
                )
                if stage1_upper is not None and stage1_lower is not None:
                    ax.fill_between(
                        forecast_indices,
                        stage1_upper.flatten(),
                        stage1_lower.flatten(),
                        alpha=0.15,
                        color="purple",
                        label="Stage 1 Target Range",
                    )
                    ax.plot(forecast_indices, stage1_upper.flatten(), "purple", linestyle=":", alpha=0.5)
                    ax.plot(forecast_indices, stage1_lower.flatten(), "purple", linestyle=":", alpha=0.5)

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
        filtered: np.ndarray,  # Keep for compatibility but won't plot
        counterfactual: np.ndarray,
        original_pred: np.ndarray,
        filtered_pred: np.ndarray,  # Keep for compatibility but won't plot
        cf_pred: np.ndarray,
        upper_bound: np.ndarray,
        lower_bound: np.ndarray,
        back_horizon: int,
        title: str = "Interactive Counterfactual",
        conformal_lower: Optional[np.ndarray] = None,
        conformal_upper: Optional[np.ndarray] = None,
        conformal_confidence: Optional[float] = None,
        stage1_input: Optional[np.ndarray] = None,
        stage1_pred: Optional[np.ndarray] = None,
        stage1_upper: Optional[np.ndarray] = None,
        stage1_lower: Optional[np.ndarray] = None,
        cf_conformal_lower: Optional[np.ndarray] = None,
        cf_conformal_upper: Optional[np.ndarray] = None,
        original_interval_width: Optional[np.ndarray] = None,
        cf_interval_width: Optional[np.ndarray] = None,
        width_reduction_achieved: Optional[np.ndarray] = None,
    ):
        """
        Create an interactive plotly visualization of counterfactual example.

        Parameters:
        -----------
        original : np.ndarray
            Original time series
        filtered : np.ndarray
            Filtered time series
        counterfactual : np.ndarray
            Counterfactual time series
        original_pred : np.ndarray
            Original predictions
        filtered_pred : np.ndarray
            Filtered predictions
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
        conformal_lower : np.ndarray, optional
            Lower bounds of original conformal prediction intervals
        conformal_upper : np.ndarray, optional
            Upper bounds of original conformal prediction intervals
        conformal_confidence : float, optional
            Confidence level for conformal intervals (e.g., 0.9 for 90%)
        stage1_input : np.ndarray, optional
            Stage 1 counterfactual input (for iterative approach)
        stage1_pred : np.ndarray, optional
            Stage 1 counterfactual prediction (for iterative approach)
        stage1_upper : np.ndarray, optional
            Stage 1 upper bound
        stage1_lower : np.ndarray, optional
            Stage 1 lower bound
        cf_conformal_lower : np.ndarray, optional
            Lower bounds of counterfactual conformal prediction intervals
        cf_conformal_upper : np.ndarray, optional
            Upper bounds of counterfactual conformal prediction intervals
        original_interval_width : np.ndarray, optional
            Width of original conformal intervals
        cf_interval_width : np.ndarray, optional
            Width of counterfactual conformal intervals
        width_reduction_achieved : np.ndarray, optional
            Percentage width reduction achieved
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

        # Filtered input series - REMOVED (not needed in width reduction approach)
        # fig.add_trace(
        #     go.Scatter(
        #         x=input_indices,
        #         y=filtered.flatten()[:back_horizon],
        #         mode="lines",
        #         name="Filtered Input",
        #         line=dict(color="black", width=3),
        #     )
        # )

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

        # Filtered predictions - REMOVED (not needed in width reduction approach)
        # fig.add_trace(
        #     go.Scatter(
        #         x=forecast_indices,
        #         y=filtered_pred.flatten(),
        #         mode="markers",
        #         name="Filtered Prediction",
        #         marker=dict(color="black", size=10, symbol="circle"),
        #     )
        # )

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
        
        # Original conformal prediction intervals if available
        if conformal_lower is not None and conformal_upper is not None:
            conf_label = f"Original Conformal Interval ({int(conformal_confidence*100)}%)" if conformal_confidence else "Original Conformal Interval"
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([forecast_indices, forecast_indices[::-1]]),
                    y=np.concatenate([conformal_upper.flatten(), conformal_lower.flatten()[::-1]]),
                    fill="toself",
                    fillcolor="rgba(0,128,0,0.15)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name=conf_label,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=forecast_indices,
                    y=conformal_upper.flatten(),
                    mode="lines",
                    name="Original Conformal Upper",
                    line=dict(color="green", width=2, dash="dashdot"),
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=forecast_indices,
                    y=conformal_lower.flatten(),
                    mode="lines",
                    name="Original Conformal Lower",
                    line=dict(color="green", width=2, dash="dashdot"),
                    showlegend=False,
                )
            )
        
        # Counterfactual conformal prediction intervals if available
        if cf_conformal_lower is not None and cf_conformal_upper is not None:
            cf_conf_label = f"CF Conformal Interval ({int(conformal_confidence*100)}%)" if conformal_confidence else "CF Conformal Interval"
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([forecast_indices, forecast_indices[::-1]]),
                    y=np.concatenate([cf_conformal_upper.flatten(), cf_conformal_lower.flatten()[::-1]]),
                    fill="toself",
                    fillcolor="rgba(255,165,0,0.2)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name=cf_conf_label,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=forecast_indices,
                    y=cf_conformal_upper.flatten(),
                    mode="lines",
                    name="CF Conformal Upper",
                    line=dict(color="orange", width=2, dash="dashdot"),
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=forecast_indices,
                    y=cf_conformal_lower.flatten(),
                    mode="lines",
                    name="CF Conformal Lower",
                    line=dict(color="orange", width=2, dash="dashdot"),
                    showlegend=False,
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

        # Stage 1 results if available
        if stage1_input is not None and stage1_pred is not None:
            # Stage 1 input
            fig.add_trace(
                go.Scatter(
                    x=input_indices,
                    y=stage1_input.flatten()[:back_horizon],
                    mode="lines",
                    name="Stage 1 CF Input",
                    line=dict(color="purple", width=2, dash="dash"),
                )
            )
            
            # Stage 1 prediction
            fig.add_trace(
                go.Scatter(
                    x=forecast_indices,
                    y=stage1_pred.flatten(),
                    mode="markers",
                    name="Stage 1 CF Prediction",
                    marker=dict(color="purple", size=10, symbol="triangle-up"),
                )
            )
            
            # Stage 1 target bounds
            if stage1_upper is not None and stage1_lower is not None:
                # Filled area
                fig.add_trace(
                    go.Scatter(
                        x=forecast_indices.tolist() + forecast_indices.tolist()[::-1],
                        y=stage1_upper.flatten().tolist() + stage1_lower.flatten().tolist()[::-1],
                        fill="toself",
                        fillcolor="rgba(128, 0, 128, 0.15)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name="Stage 1 Target Range",
                    )
                )
                # Upper line
                fig.add_trace(
                    go.Scatter(
                        x=forecast_indices,
                        y=stage1_upper.flatten(),
                        mode="lines",
                        name="Stage 1 Upper",
                        line=dict(color="purple", width=1, dash="dot"),
                        showlegend=False,
                    )
                )
                # Lower line
                fig.add_trace(
                    go.Scatter(
                        x=forecast_indices,
                        y=stage1_lower.flatten(),
                        mode="lines",
                        name="Stage 1 Lower",
                        line=dict(color="purple", width=1, dash="dot"),
                        showlegend=False,
                    )
                )

        # Vertical line
        fig.add_vline(x=back_horizon - 0.5, line_dash="dot", line_color="gray")

        # Add width reduction information as annotation if available
        if (original_interval_width is not None and cf_interval_width is not None and 
            width_reduction_achieved is not None):
            orig_width = np.mean(original_interval_width)
            cf_width = np.mean(cf_interval_width)
            reduction = np.mean(width_reduction_achieved) * 100
            
            fig.add_annotation(
                x=0.02,
                y=0.98,
                xref="paper",
                yref="paper",
                text=f"Width Reduction:<br>Original: {orig_width:.4f}<br>CF: {cf_width:.4f}<br>Achieved: {reduction:.1f}%",
                showarrow=False,
                font=dict(size=10),
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="black",
                borderwidth=1,
            )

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
