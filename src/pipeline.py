"""
Main pipeline for counterfactual forecasting experiments.
Integrates data generation, model training, counterfactual generation, and visualization.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings("ignore")

from conformal_utils import conformal_prediction_loss
from data_generation import create_synthetic_dataset
from helper_utils import forecast_metrics, cf_metrics, reset_seeds, smooth_series
from data_preparation import PreparedDataset, prepare_time_series_dataset
from forecasting_models import (
    ForecastingModels,
    train_forecasting_model,
    generate_bounds,
)
from forecastcf import ForecastCF, BaselineShiftCF, BaselineNNCF
from visualization import CFVisualization


class CounterfactualPipeline:
    """
    Complete pipeline for counterfactual forecasting experiments.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize the counterfactual pipeline.

        Parameters:
        -----------
        random_state : int
            Random seed for reproducibility
        """
        self.random_state = random_state
        self.visualizer = CFVisualization()
        reset_seeds(random_state)

    def generate_synthetic_data(
        self, n_series: int = 400, length: int = 100
    ) -> Tuple[pd.DataFrame, List[str]]:
        """
        Generate synthetic time series data.

        Parameters:
        -----------
        n_series : int
            Number of time series to generate
        length : int
            Length of each time series

        Returns:
        --------
        Tuple[pd.DataFrame, List[str]]
            Generated data and pattern labels
        """
        print("Generating synthetic time series data...")
        df, labels = create_synthetic_dataset(n_series, length, self.random_state)
        print(f"Generated {n_series} time series of length {length}")

        # Visualize sample data
        data_values = df.drop("pattern", axis=1).values
        self.visualizer.plot_time_series_samples(data_values, labels, n_samples=3)
        self.visualizer.plot_pattern_distribution(data_values, labels)

        return df, labels

    def prepare_data(
        self,
        df: pd.DataFrame,
        back_horizon: int = 24,
        horizon: int = 6,
        train_size: float = 0.6,
        val_size: float = 0.2,
    ) -> PreparedDataset:
        """
        Prepare data for training and evaluation.

        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe with time series
        back_horizon : int
            Number of input time steps
        horizon : int
            Number of forecasting steps
        train_size : float
            Fraction of data for training
        val_size : float
            Fraction of data for validation

        Returns:
        --------
        PreparedDataset
            Prepared dataset containing sliding windows and scalers
        """
        print("Preparing data for training...")

        dataset = prepare_time_series_dataset(
            df,
            back_horizon=back_horizon,
            horizon=horizon,
            train_size=train_size,
            val_size=val_size,
            normalize=True,
            sequence_stride=1,
        )

        print(f"Training data shape: {dataset.X_train.shape}")
        print(f"Validation data shape: {dataset.X_val.shape}")
        print(f"Test data shape: {dataset.X_test.shape}")

        return dataset

    def train_models(
        self,
        dataset: PreparedDataset,
        model_names: List[str] = ["gru", "nbeats"],
        epochs: int = 50,
        batch_size: int = 32,
    ) -> Dict:
        """
        Train multiple forecasting models.

        Parameters:
        -----------
        dataset : PreparedDataset
            Prepared dataset
        model_names : List[str]
            List of model names to train
        epochs : int
            Number of training epochs
        batch_size : int
            Training batch size

        Returns:
        --------
        Dict
            Dictionary of trained models and their performance
        """
        print("Training forecasting models...")

        models = {}
        back_horizon = dataset.X_train.shape[1]
        horizon = dataset.Y_train.shape[1]

        for model_name in model_names:
            print(f"\nTraining {model_name.upper()} model...")
            reset_seeds(self.random_state)

            # Get model
            model = ForecastingModels.get_model(
                model_name,
                back_horizon,
                horizon,
                learning_rate=0.001,
                random_state=self.random_state,
            )

            # Train model
            trained_model = train_forecasting_model(
                model,
                dataset.X_train,
                dataset.Y_train,
                dataset.X_val,
                dataset.Y_val,
                epochs=epochs,
                batch_size=batch_size,
                random_state=self.random_state,
            )

            # Evaluate model
            if model_name == "nbeats":
                Y_pred = trained_model.models["forecast"].predict(dataset.X_test)
            else:
                Y_pred = trained_model.predict(dataset.X_test)

            smape, mase = forecast_metrics(dataset, Y_pred)

            models[model_name] = {
                "model": trained_model,
                "smape": smape,
                "mase": mase,
                "predictions": Y_pred,
            }

            print(f"{model_name.upper()} - sMAPE: {smape:.4f}, MASE: {mase:.4f}")

        return models

    def generate_counterfactuals(
        self,
        models: Dict,
        dataset: PreparedDataset,
        center: str = "median",
        desired_shift: float = 0.0,
        desired_change: float = 0.2,
        poly_order: int = 1,
        fraction_std: float = 0.5,
        n_samples: int = 50,
        conformal_alpha: float = 0.1,
        pred_margin_weight: float = 1.0,
        step_weights: np.ndarray | str = "local",
        conformal_weight: float = 1.0,
        use_iterative_narrowing: bool = True,
        narrowing_iterations: int = 5,
        narrowing_percent: float = 0.01,
    ) -> Dict:
        """
        Generate counterfactuals using different methods.

        Parameters:
        -----------
        models : Dict
            Dictionary of trained models
        dataset : PreparedDataset
            Prepared dataset
        center : str
            Center function for bounds generation
        desired_shift : float
            Desired shift parameter
        desired_change : float
            Desired change percentage
        poly_order : int
            Polynomial order for trajectory
        fraction_std : float
            Fraction of standard deviation for bounds
        n_samples : int
            Number of test samples to use
        conformal_alpha : float
            Significance level for conformal prediction
        pred_margin_weight : float
            Weight for prediction margin loss
        step_weights : np.ndarray or str
            Weights for time steps
        conformal_weight : float
            Weight for conformal loss
        use_iterative_narrowing : bool
            Whether to use iterative conformal interval narrowing
        narrowing_iterations : int
            Number of narrowing iterations (default 5)
        narrowing_percent : float
            Percentage to narrow each side per iteration (default 0.01 for 1%)

        Returns:
        --------
        Dict
            Counterfactual results for each model and method
        """
        print("Generating counterfactuals...")

        results = {}
        horizon = dataset.Y_test.shape[1]

        # Use subset of test data
        X_test_subset = dataset.X_test[:n_samples]
        Y_test_subset = dataset.Y_test[:n_samples]

        # Generate bounds for desired predictions
        # desired_max_lst, desired_min_lst = [], []
        # for i in range(len(X_test_subset)):
        #     upper, lower = generate_bounds(
        #         center=center,
        #         shift=desired_shift,
        #         change_percent=desired_change,
        #         poly_order=poly_order,
        #         horizon=horizon,
        #         fraction_std=fraction_std,
        #         input_series=X_test_subset[i],
        #     )
        #     desired_max_lst.append(upper)
        #     desired_min_lst.append(lower)

        for model_name, model_info in models.items():
            print(f"\nGenerating counterfactuals for {model_name.upper()}...")

            model = model_info["model"]
            results[model_name] = {}
            desired_max_lst, desired_min_lst = [], []
            for i in range(len(X_test_subset)):
                _, lower_threshold, upper_threshold = conformal_prediction_loss(
                    model=model,
                    input_data=X_test_subset[np.newaxis, i],
                    alpha=conformal_alpha,
                    split_ratio=0.6,
                    return_intervals=True,
                )
                predicts = model(X_test_subset[np.newaxis, i])[0]
                min_bound_lst = np.array(predicts - lower_threshold)
                max_bound_lst = np.array(predicts + upper_threshold)
                desired_min_lst.append(min_bound_lst)
                desired_max_lst.append(max_bound_lst)

            # Get the actual model for CF generation
            if model_name == "nbeats":
                cf_model_target = model.models["forecast"]
            else:
                cf_model_target = model

            # ForecastCF
            # Use higher conformal weight when iterative narrowing is enabled
            effective_conformal_weight = conformal_weight * 5.0 if use_iterative_narrowing else conformal_weight
            
            cf_model = ForecastCF(
                max_iter=100,
                optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.001),
                pred_margin_weight=pred_margin_weight,
                step_weights=step_weights,
                conformal_weight=effective_conformal_weight,
                random_state=self.random_state,
                conformal_alpha=conformal_alpha,
                use_iterative_narrowing=use_iterative_narrowing,
                narrowing_iterations=narrowing_iterations,
                narrowing_percent=narrowing_percent,
            )
            cf_model.fit(cf_model_target)

            cf_samples, losses, metadata = cf_model.transform(
                X_test_subset, desired_max_lst, desired_min_lst,
                visualizer=self.visualizer  # Pass visualizer for plotting
            )

            # Get predictions for counterfactuals
            cf_predictions = cf_model_target.predict(cf_samples)
            cf_lowers, cf_uppers = [], []
            for i in range(len(cf_samples)):
                _, lower_threshold, upper_threshold = conformal_prediction_loss(
                    model=model,
                    input_data=X_test_subset[np.newaxis, i],
                    alpha=conformal_alpha,
                    split_ratio=0.6,
                    return_intervals=True,
                )
                # Convert scalar thresholds to arrays matching prediction shape
                if np.isscalar(lower_threshold):
                    lower_threshold = np.full_like(cf_predictions[i], lower_threshold)
                if np.isscalar(upper_threshold):
                    upper_threshold = np.full_like(cf_predictions[i], upper_threshold)
                    
                cf_lowers.append(lower_threshold)
                cf_uppers.append(upper_threshold)
            
            cf_lowers = np.array(cf_lowers)
            cf_uppers = np.array(cf_uppers)
            metadata["conformal_lower"] = cf_predictions - cf_lowers
            metadata["conformal_upper"] = cf_predictions + cf_uppers
            metadata["conformal_alpha"] = conformal_alpha

            # Evaluate counterfactuals
            input_indices = range(0, dataset.X_train.shape[1])
            label_indices = range(
                dataset.X_train.shape[1], dataset.X_train.shape[1] + horizon
            )

            (
                validity,
                proximity,
                compactness,
                cumsum_valid_steps,
                cumsum_counts,
                cumsum_auc,
            ) = cf_metrics(
                desired_max_lst,
                desired_min_lst,
                X_test_subset,
                cf_samples,
                cf_predictions,
                input_indices,
                label_indices,
            )

            results[model_name]["ForecastCF"] = {
                "cf_samples": cf_samples,
                "cf_predictions": cf_predictions,
                "validity": validity,
                "proximity": proximity,
                "compactness": compactness,
                "step_validity_auc": cumsum_auc,
                "losses": losses,
                "metadata": metadata,
            }

            # Baseline Shift
            baseline_shift = BaselineShiftCF(desired_percent_change=desired_change)
            cf_samples_shift = baseline_shift.transform(X_test_subset)
            cf_predictions_shift = cf_model_target.predict(cf_samples_shift)

            (
                validity_shift,
                proximity_shift,
                compactness_shift,
                _,
                _,
                cumsum_auc_shift,
            ) = cf_metrics(
                desired_max_lst,
                desired_min_lst,
                X_test_subset,
                cf_samples_shift,
                cf_predictions_shift,
                input_indices,
                label_indices,
            )

            results[model_name]["BaselineShift"] = {
                "cf_samples": cf_samples_shift,
                "cf_predictions": cf_predictions_shift,
                "validity": validity_shift,
                "proximity": proximity_shift,
                "compactness": compactness_shift,
                "step_validity_auc": cumsum_auc_shift,
            }

            print(f"ForecastCF - Validity: {validity:.3f}, Proximity: {proximity:.3f}")
            print(
                f"BaselineShift - Validity: {validity_shift:.3f}, Proximity: {proximity_shift:.3f}"
            )

        # Store additional info for visualization
        # Apply a smoothing filter (e.g., moving average) to X_test_subset
        self.X_test_subset = X_test_subset
        self.Y_test_subset = Y_test_subset
        window_size = 8
        self.filtered_test_subset = np.array(
            [smooth_series(x, window_size) for x in X_test_subset]
        )
        self.desired_max_lst = desired_max_lst
        self.desired_min_lst = desired_min_lst
        self.back_horizon = dataset.X_train.shape[1]

        return results

    def visualize_results(self, results: Dict, models: Dict, n_examples: int = 3):
        """
        Visualize counterfactual results.

        Parameters:
        -----------
        results : Dict
            Counterfactual results
        models : Dict
            Trained models
        n_examples : int
            Number of examples to visualize
        """
        print("Creating visualizations...")

        # Plot evaluation metrics comparison
        for model_name in results.keys():
            model_results = {}
            for cf_method in results[model_name].keys():
                model_results[cf_method] = {
                    "validity_ratio": results[model_name][cf_method]["validity"],
                    "proximity": results[model_name][cf_method]["proximity"],
                    "compactness": results[model_name][cf_method]["compactness"],
                }

            print(f"\nEvaluation metrics for {model_name.upper()}:")
            self.visualizer.plot_evaluation_metrics(model_results)

        # Plot counterfactual examples
        for model_name in list(results.keys())[:1]:  # Just first model for examples
            print(f"\nCounterfactual examples for {model_name.upper()}:")

            # Get model
            model = models[model_name]["model"]
            if model_name == "nbeats":
                cf_model_target = model.models["forecast"]
            else:
                cf_model_target = model

            # Limit n_examples to the number of available samples
            n_available = len(self.X_test_subset)
            n_examples_actual = min(n_examples, n_available)
            
            if n_examples_actual < n_examples:
                print(f"Note: Only {n_available} samples available, showing {n_examples_actual} examples instead of {n_examples}")

            # Get original predictions
            original_predictions = cf_model_target.predict(
                self.X_test_subset[:n_examples_actual]
            )
            filtered_predictions = cf_model_target.predict(
                self.filtered_test_subset[:n_examples_actual]
            )

            forecast_cf_metadata = results[model_name]["ForecastCF"].get("metadata", {})
            conformal_lowers = forecast_cf_metadata.get("conformal_lower")
            conformal_uppers = forecast_cf_metadata.get("conformal_upper")
            conformal_alpha = forecast_cf_metadata.get("conformal_alpha", 0.1)

            examples = []
            for i in range(n_examples_actual):
                _, filtered_lower_threshold, filtered_upper_threshold = (
                    conformal_prediction_loss(
                        model=model,
                        input_data=self.filtered_test_subset[np.newaxis, i],
                        alpha=conformal_alpha,
                        split_ratio=0.6,
                        return_intervals=True,
                    )
                )
                
                # Convert scalar thresholds to arrays matching prediction shape
                if np.isscalar(filtered_lower_threshold):
                    filtered_lower_threshold = np.full_like(filtered_predictions[i], filtered_lower_threshold)
                if np.isscalar(filtered_upper_threshold):
                    filtered_upper_threshold = np.full_like(filtered_predictions[i], filtered_upper_threshold)

                example = {
                    "original": self.X_test_subset[i],
                    "filtered": self.filtered_test_subset[i],
                    "counterfactual": results[model_name]["ForecastCF"]["cf_samples"][
                        i
                    ],
                    "original_pred": original_predictions[i],
                    "filtered_pred": filtered_predictions[i],
                    "cf_pred": results[model_name]["ForecastCF"]["cf_predictions"][i],
                    "upper_bound": self.desired_max_lst[i],
                    "lower_bound": self.desired_min_lst[i],
                    "filtered_upper": filtered_predictions[i]
                    + filtered_upper_threshold,
                    "filtered_lower": filtered_predictions[i]
                    - filtered_lower_threshold,
                }

                if (
                    conformal_lowers is not None
                    and conformal_uppers is not None
                    and len(conformal_lowers) > i
                    and len(conformal_uppers) > i
                ):
                    example["conformal_lower"] = conformal_lowers[i]
                    example["conformal_upper"] = conformal_uppers[i]

                examples.append(example)

            self.visualizer.plot_multiple_counterfactuals(
                examples, self.back_horizon, n_examples_actual
            )

            # Interactive plot for first example
            if n_examples_actual > 0:
                example = examples[0]
                self.visualizer.plot_interactive_counterfactual(
                    example["original"],
                    example["filtered"],
                    example["counterfactual"],
                    example["original_pred"],
                    example["filtered_pred"],
                    example["cf_pred"],
                    example["upper_bound"],
                    example["lower_bound"],
                    example["filtered_upper"],
                    example["filtered_lower"],
                    self.back_horizon,
                    f"Interactive CF Example - {model_name.upper()}",
                    example.get("conformal_upper"),
                    example.get("conformal_lower"),
                )

    def run_complete_pipeline(
        self,
        n_series: int = 200,
        length: int = 80,
        back_horizon: int = 20,
        horizon: int = 5,
        model_names: List[str] = ["gru", "nbeats"],
        desired_change: float = 0.2,
        n_cf_samples: int = 10,
    ) -> Dict:
        """
        Run the complete counterfactual forecasting pipeline.

        Parameters:
        -----------
        n_series : int
            Number of synthetic time series to generate
        length : int
            Length of each time series
        back_horizon : int
            Number of input time steps
        horizon : int
            Number of forecasting steps
        model_names : List[str]
            List of models to train and evaluate
        desired_change : float
            Desired change percentage for counterfactuals
        n_cf_samples : int
            Number of samples to use for counterfactual generation

        Returns:
        --------
        Dict
            Complete results dictionary
        """
        print("=" * 60)
        print("COUNTERFACTUAL FORECASTING PIPELINE")
        print("=" * 60)

        # 1. Generate synthetic data
        df, labels = self.generate_synthetic_data(n_series, length)

        # 2. Prepare data
        dataset = self.prepare_data(df, back_horizon, horizon)

        # 3. Train models
        models = self.train_models(dataset, model_names, epochs=10, batch_size=32)

        # 4. Generate counterfactuals
        cf_results = self.generate_counterfactuals(
            models, dataset, desired_change=desired_change, n_samples=n_cf_samples
        )

        # 5. Visualize results
        self.visualize_results(cf_results, models, n_examples=3)

        # Compile final results
        final_results = {
            "data": {"dataframe": df, "labels": labels, "dataset": dataset},
            "models": models,
            "counterfactuals": cf_results,
            "parameters": {
                "n_series": n_series,
                "length": length,
                "back_horizon": back_horizon,
                "horizon": horizon,
                "desired_change": desired_change,
                "n_cf_samples": n_cf_samples,
            },
        }

        print("\n" + "=" * 60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)

        return final_results


# Import tensorflow here to avoid issues with imports
import tensorflow as tf
