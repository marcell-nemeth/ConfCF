"""
Main pipeline for counterfactual forecasting experiments.
Integrates data generation, model training, counterfactual generation, and visualization.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings("ignore")

from data_generation import create_synthetic_dataset
from helper_utils import forecast_metrics, cf_metrics, reset_seeds, smooth_series
from data_preparation import PreparedDataset, prepare_time_series_dataset
from conformal_prediction import ConformalPredictor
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
        pred_margin_weight: float = 1.0,
        step_weights: np.ndarray | str = "local",
        confidence_level: float = 0.9,
        cf_target_scale: float = 1.0,
        conformal_weight: float = 1.0,
        width_reduction_target: float = 0.8,
        max_iter: int = 100,
        learning_rate: float = 0.01,
    ) -> Dict:
        """
        Generate counterfactuals using conformal interval width reduction approach.
        
        This method implements a new approach that focuses on reducing the width of 
        conformal prediction intervals rather than targeting specific prediction ranges.
        
        Logic:
        1. Calculate conformal prediction intervals for original time series predictions
        2. Measure the width of these original conformal intervals
        3. Generate counterfactual time series that produce predictions with 
           conformal intervals of reduced width compared to the original
        4. The loss function includes both prediction accuracy and interval width reduction

        Parameters:
        -----------
        models : Dict
            Dictionary of trained models
        dataset : PreparedDataset
            Prepared dataset
        center : str
            [DEPRECATED - No longer used] Center function for bounds generation
        desired_shift : float
            [DEPRECATED - No longer used] Desired shift parameter
        desired_change : float
            [DEPRECATED - No longer used] Desired change percentage
        poly_order : int
            [DEPRECATED - No longer used] Polynomial order for trajectory
        fraction_std : float
            [DEPRECATED - No longer used] Fraction of standard deviation for bounds
        n_samples : int
            Number of test samples to use
        pred_margin_weight : float
            Weight for prediction margin loss component
        step_weights : np.ndarray | str
            Weights for time steps
        confidence_level : float
            Confidence level for conformal prediction intervals (e.g., 0.9 for 90%)
        cf_target_scale : float, optional
            [DEPRECATED - No longer used] Scaling factor for the counterfactual target range
        conformal_weight : float, optional
            Weight for the conformal interval width reduction in the loss function (default: 1.0)
        width_reduction_target : float, optional
            Target width reduction factor (default: 0.8)
            - 0.8 = Target 80% of original interval width (20% reduction)
            - 0.5 = Target 50% of original interval width (50% reduction)
            - 1.0 = No width reduction target

        Returns:
        --------
        Dict
            Counterfactual results for each model and method
            
        Note:
        -----
        Conformal Interval Width Reduction Approach:
        
        1. Original Analysis:
           - Calculate conformal prediction intervals for original predictions
           - Measure interval width: W_original = conf_upper - conf_lower
        
        2. Target Setting:
           - Set target width: W_target = W_original × width_reduction_target
           - Create target bounds around original predictions with reduced width
        
        3. Counterfactual Generation:
           - Optimize time series to produce predictions with conformal intervals
             that have width ≤ W_target
           - Loss function includes:
             * Prediction accuracy (proximity to original)
             * Interval width reduction constraint
             * Other counterfactual optimization terms
        
        4. Validation:
           - Verify that CF predictions have conformal intervals with reduced width
           - Measure actual width reduction achieved
        
        Example with 90% confidence interval [0.8, 1.2]:
        - Original interval width: 0.4
        - Target width (80% reduction): 0.32
        - Generate CF that produces predictions with conformal intervals ≤ 0.32 width
        """
        print("Generating counterfactuals with conformal interval width reduction...")

        results = {}
        horizon = dataset.Y_test.shape[1]

        # Use subset of test data
        X_test_subset = dataset.X_test[:n_samples]
        Y_test_subset = dataset.Y_test[:n_samples]

        for model_name, model_info in models.items():
            print(f"\nGenerating counterfactuals for {model_name.upper()}...")

            model = model_info["model"]
            results[model_name] = {}

            # Get the actual model for CF generation
            if model_name == "nbeats":
                cf_model_target = model.models["forecast"]
            else:
                cf_model_target = model
            
            # Calibrate conformal predictor on validation set
            conformal_predictor = ConformalPredictor(confidence_level=confidence_level)
            conformal_predictor.calibrate(cf_model_target, dataset.X_val, dataset.Y_val)
            print(f"Conformal predictor calibrated with {confidence_level*100:.0f}% confidence level")
            print(f"Prediction interval half-width: ±{conformal_predictor.get_interval_width():.4f}")
            
            # Get original predictions with conformal intervals
            original_predictions = cf_model_target.predict(X_test_subset)
            conf_lower, conf_upper = conformal_predictor.predict_interval(original_predictions)
            
            # Calculate original conformal interval width
            original_interval_width = conf_upper - conf_lower
            print(f"Original conformal interval width: {np.mean(original_interval_width):.4f}")
            
            # Set target width for counterfactual predictions
            target_interval_width = original_interval_width * width_reduction_target
            print(f"Target interval width ({width_reduction_target*100:.0f}% reduction): {np.mean(target_interval_width):.4f}")
            
            print(f"\n{'='*60}")
            print(f"CONFORMAL INTERVAL WIDTH REDUCTION APPROACH")
            print(f"{'='*60}")
            print(f"Target: Reduce conformal interval width by {(1-width_reduction_target)*100:.0f}%")
            print(f"Original width: {np.mean(original_interval_width):.4f}")
            print(f"Target width: {np.mean(target_interval_width):.4f}")
            print(f"→ Generating CF that produces predictions with narrower conformal intervals...")

            # ForecastCF with width reduction constraint
            cf_model = ForecastCF(
                max_iter=max_iter,
                optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=learning_rate),
                pred_margin_weight=pred_margin_weight,
                step_weights=step_weights,
                random_state=self.random_state,
                conformal_predictor=conformal_predictor,  # Use original conformal predictor
                conformal_weight=conformal_weight,
            )
            cf_model.fit(cf_model_target)
            
            print(f"  Conformal constraint weight: {conformal_weight}")
            if conformal_weight > 0:
                print(f"  → CF predictions will have conformal intervals with target width")

            # Use the width reduction target directly
            cf_samples, losses, metadata = cf_model.transform(
                X_test_subset, width_reduction_target
            )

            # Get predictions for counterfactuals
            cf_predictions = cf_model_target.predict(cf_samples)
            
            # Use the optimized W_cf from metadata instead of constant conformal width
            final_w_cf = metadata.get("final_w_cf", None)
            if final_w_cf is not None:
                cf_interval_width = final_w_cf
            else:
                # Fallback to original conformal predictor (constant width)
                cf_conf_lower, cf_conf_upper = conformal_predictor.predict_interval(cf_predictions)
                cf_interval_width = cf_conf_upper - cf_conf_lower
            
            # Calculate conformal intervals for visualization
            cf_conf_lower, cf_conf_upper = conformal_predictor.predict_interval(cf_predictions)
            
            print(f"\nResults:")
            print(f"  Mean CF prediction: {np.mean(cf_predictions):.4f}")
            print(f"  Mean original prediction: {np.mean(original_predictions):.4f}")
            print(f"  Prediction change: {np.mean(cf_predictions - original_predictions):.4f}")
            print(f"  Original interval width: {np.mean(original_interval_width):.4f}")
            print(f"  CF interval width (W_cf optimized): {np.mean(cf_interval_width):.4f}")
            print(f"  Target interval width: {np.mean(target_interval_width):.4f}")
            print(f"  Width reduction achieved: {np.mean(1 - cf_interval_width/original_interval_width)*100:.1f}%")
            
            # Store target widths for final evaluation
            desired_min_lst = [original_predictions[i] - target_interval_width[i]/2 for i in range(len(X_test_subset))]
            desired_max_lst = [original_predictions[i] + target_interval_width[i]/2 for i in range(len(X_test_subset))]

            # Evaluate counterfactuals
            input_indices = range(0, dataset.X_train.shape[1])
            label_indices = range(
                dataset.X_train.shape[1], dataset.X_train.shape[1] + horizon
            )

            (
                validity,
                proximity,
                compactness,
                sparsity,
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

            # Add conformal intervals and width reduction info to metadata
            metadata["conformal_lower"] = conf_lower
            metadata["conformal_upper"] = conf_upper
            metadata["conformal_confidence"] = confidence_level
            metadata["original_predictions"] = original_predictions
            metadata["original_interval_width"] = original_interval_width
            metadata["target_interval_width"] = target_interval_width
            metadata["cf_interval_width"] = cf_interval_width
            metadata["width_reduction_target"] = width_reduction_target
            metadata["width_reduction_achieved"] = 1 - cf_interval_width/original_interval_width
            metadata["cf_conformal_lower"] = cf_conf_lower
            metadata["cf_conformal_upper"] = cf_conf_upper
            
            results[model_name]["ForecastCF"] = {
                "cf_samples": cf_samples,
                "cf_predictions": cf_predictions,
                "validity": validity,
                "proximity": proximity,
                "compactness": compactness,
                "sparsity": sparsity,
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
                sparsity_shift,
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
                "sparsity": sparsity_shift,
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
                    "sparsity": results[model_name][cf_method]["sparsity"],
                }

            print(f"\nEvaluation metrics for {model_name.upper()}:")
            # self.visualizer.plot_evaluation_metrics(model_results)

        # Plot counterfactual examples
        for model_name in list(results.keys())[:1]:  # Just first model for examples
            print(f"\nCounterfactual examples for {model_name.upper()}:")

            # Get model
            model = models[model_name]["model"]
            if model_name == "nbeats":
                cf_model_target = model.models["forecast"]
            else:
                cf_model_target = model

            # Get predictions and conformal intervals
            metadata = results[model_name]["ForecastCF"]["metadata"]
            original_predictions = metadata.get("original_predictions", 
                cf_model_target.predict(self.X_test_subset[:n_examples]))
            conf_lower = metadata.get("conformal_lower")
            conf_upper = metadata.get("conformal_upper")
            conf_confidence = metadata.get("conformal_confidence", 0.9)
            
            filtered_predictions = cf_model_target.predict(
                self.filtered_test_subset[:n_examples]
            )

            # Get width reduction data
            original_interval_width = metadata.get("original_interval_width")
            target_interval_width = metadata.get("target_interval_width")
            cf_interval_width = metadata.get("cf_interval_width")
            width_reduction_achieved = metadata.get("width_reduction_achieved")
            cf_conf_lower = metadata.get("cf_conformal_lower")
            cf_conf_upper = metadata.get("cf_conformal_upper")
            
            examples = []
            for i in range(n_examples):
                example = {
                    "original": self.X_test_subset[i],
                    "filtered": self.filtered_test_subset[i],
                    "counterfactual": results[model_name]["ForecastCF"]["cf_samples"][i],
                    "original_pred": original_predictions[i],
                    "filtered_pred": filtered_predictions[i],
                    "cf_pred": results[model_name]["ForecastCF"]["cf_predictions"][i],
                    "upper_bound": self.desired_max_lst[i],
                    "lower_bound": self.desired_min_lst[i],
                }
                
                # Add conformal intervals if available
                if conf_lower is not None and conf_upper is not None and i < len(conf_lower):
                    example["conformal_lower"] = conf_lower[i]
                    example["conformal_upper"] = conf_upper[i]
                    example["conformal_confidence"] = conf_confidence
                
                # Add width reduction data if available
                if original_interval_width is not None and i < len(original_interval_width):
                    example["original_interval_width"] = original_interval_width[i]
                if target_interval_width is not None and i < len(target_interval_width):
                    example["target_interval_width"] = target_interval_width[i]
                if cf_interval_width is not None and i < len(cf_interval_width):
                    example["cf_interval_width"] = cf_interval_width[i]
                if width_reduction_achieved is not None and i < len(width_reduction_achieved):
                    example["width_reduction_achieved"] = width_reduction_achieved[i]
                if cf_conf_lower is not None and cf_conf_upper is not None and i < len(cf_conf_lower):
                    example["cf_conformal_lower"] = cf_conf_lower[i]
                    example["cf_conformal_upper"] = cf_conf_upper[i]

                examples.append(example)

            self.visualizer.plot_multiple_counterfactuals(
                examples, self.back_horizon, n_examples
            )

            # Interactive plot for first example
            if n_examples > 0:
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
                    self.back_horizon,
                    f"Interactive CF Example - {model_name.upper()}",
                    conformal_lower=example.get("conformal_lower"),
                    conformal_upper=example.get("conformal_upper"),
                    conformal_confidence=example.get("conformal_confidence"),
                    cf_conformal_lower=example.get("cf_conformal_lower"),
                    cf_conformal_upper=example.get("cf_conformal_upper"),
                    original_interval_width=example.get("original_interval_width"),
                    cf_interval_width=example.get("cf_interval_width"),
                    width_reduction_achieved=example.get("width_reduction_achieved"),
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
            models, dataset, desired_change=desired_change, n_samples=n_cf_samples,
            width_reduction_target=0.8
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
