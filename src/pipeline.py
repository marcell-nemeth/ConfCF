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
        iterative: bool = True,
    ) -> Dict:
        """
        Generate counterfactuals using different methods.
        
        The desired range for counterfactual generation is automatically set to the 
        UPPER THIRD of the conformal prediction intervals around the original predictions.
        This targets counterfactuals that produce higher predictions within the uncertainty bounds.
        The width can be adjusted using the cf_target_scale parameter.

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
            Controls the base width of the prediction intervals
        cf_target_scale : float, optional
            Scaling factor for the counterfactual target range (default: 1.0)
            - 1.0 = Same width as conformal intervals (default)
            - < 1.0 = Narrower than conformal intervals (e.g., 0.8 = 80% width)
            - > 1.0 = Wider than conformal intervals (e.g., 1.2 = 120% width)
            
            Examples:
            - 0.5: Target is 50% narrower (more challenging counterfactuals)
            - 1.0: Target equals conformal interval (balanced)
            - 1.5: Target is 50% wider (easier counterfactuals)
        conformal_weight : float, optional
            Weight for the conformal interval constraint in the loss function (default: 1.0)
            This ensures that CF predictions themselves have conformal intervals that 
            stay within the desired bounds, making counterfactuals more robust.
            - 0.0 = No conformal constraint (only point predictions matter)
            - 1.0 = Balanced constraint (recommended)
            - > 1.0 = Strong constraint (CF intervals must stay within bounds)
        iterative : bool, optional
            Whether to use two-stage iterative refinement (default: True)
            - True: Stage 1 targets upper third, Stage 2 refines to lower third of new interval
            - False: Single stage targeting upper third only

        Returns:
        --------
        Dict
            Counterfactual results for each model and method
            
        Note:
        -----
        Two-Stage Iterative Refinement (when iterative=True):
        
        Stage 1 - Initial Push:
        1. Calculate conformal prediction intervals at confidence_level
        2. Take the UPPER THIRD of the interval (top 33% of the range)
           - Lower bound: conf_lower + (2/3) × interval_width
           - Upper bound: conf_upper
           - Width: W_upper = conf_upper - upper_third_start
        3. Generate counterfactual targeting this upper third
        
        Stage 2 - Refinement:
        1. Get prediction from Stage 1 counterfactual: cf_pred_1
        2. Create new interval of width W_upper centered on cf_pred_1:
           - New interval: [cf_pred_1 - W_upper/2, cf_pred_1 + W_upper/2]
        3. Take the LOWER THIRD of this new interval:
           - Lower bound: new_lower
           - Upper bound: new_lower + (1/3) × W_upper
        4. Generate final counterfactual targeting this lower third
           - Uses Stage 1 counterfactual inputs as reference (not original inputs)
        
        Rationale:
        - Stage 1: Push predictions higher (optimization)
        - Stage 2: Refine from Stage 1 inputs to be more conservative (lower third of new range)
        - Result: Controlled optimization with built-in refinement
        - Stage 2 uses Stage 1 CF inputs as reference, making refinement more focused
        
        Example with 90% confidence interval [0.8, 1.2]:
        - Full interval width: 0.4
        - Stage 1 target: [1.067, 1.2] (upper third)
        - Suppose Stage 1 CF predicts 1.15
        - W_upper = 1.2 - 1.067 = 0.133
        - Stage 2 new interval: [1.15 - 0.067, 1.15 + 0.067] = [1.083, 1.217]
        - Stage 2 target: [1.083, 1.128] (lower third of new interval)
        """
        print("Generating counterfactuals...")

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
            
            # Set desired range to upper third of conformal prediction interval
            # Upper third: from (lower + 2/3 * width) to upper
            interval_width = conf_upper - conf_lower
            upper_third_start = conf_lower + (2.0 / 3.0) * interval_width
            W_upper = conf_upper - upper_third_start  # Width of upper third
            
            # STAGE 1: Target upper third of original interval
            print(f"\n{'='*60}")
            print(f"STAGE 1: Targeting UPPER THIRD of conformal interval")
            print(f"{'='*60}")
            
            # Apply scaling if specified
            if cf_target_scale != 1.0:
                # Calculate the upper third range
                upper_third_width = conf_upper - upper_third_start
                
                # Scale around the center of upper third
                upper_third_center = (upper_third_start + conf_upper) / 2.0
                scaled_half_width = (upper_third_width / 2.0) * cf_target_scale
                
                # Compute scaled bounds
                stage1_min_lst = [upper_third_center[i] - scaled_half_width[i] for i in range(len(X_test_subset))]
                stage1_max_lst = [upper_third_center[i] + scaled_half_width[i] for i in range(len(X_test_subset))]
                
                print(f"Using UPPER THIRD of conformal prediction intervals (scaled)")
                print(f"  Base: {confidence_level*100:.0f}% confidence intervals")
                print(f"  Target: Upper third of interval (top 33%)")
                print(f"  Scaling: {cf_target_scale*100:.0f}% of upper third width")
            else:
                # Use upper third directly as desired bounds
                stage1_min_lst = [upper_third_start[i] for i in range(len(X_test_subset))]
                stage1_max_lst = [conf_upper[i] for i in range(len(X_test_subset))]
                
                print(f"Using UPPER THIRD of conformal prediction intervals")
                print(f"  Base: {confidence_level*100:.0f}% confidence intervals")
                print(f"  Target: Upper third of interval (top 33%)")
                print(f"  Width: W_upper = {np.mean(W_upper):.4f}")
                print(f"  → Pushing predictions higher...")

            # ForecastCF Stage 1
            cf_model_stage1 = ForecastCF(
                max_iter=100,
                optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.001),
                pred_margin_weight=pred_margin_weight,
                step_weights=step_weights,
                random_state=self.random_state,
                conformal_predictor=conformal_predictor,
                conformal_weight=conformal_weight,
            )
            cf_model_stage1.fit(cf_model_target)
            
            print(f"  Conformal constraint weight: {conformal_weight}")
            if conformal_weight > 0:
                print(f"  → CF predictions will respect {confidence_level*100:.0f}% confidence intervals")

            cf_samples_stage1, losses_stage1, metadata_stage1 = cf_model_stage1.transform(
                X_test_subset, stage1_max_lst, stage1_min_lst
            )

            # Get predictions for Stage 1 counterfactuals
            cf_predictions_stage1 = cf_model_target.predict(cf_samples_stage1)
            
            print(f"\nStage 1 Results:")
            print(f"  Mean CF prediction: {np.mean(cf_predictions_stage1):.4f}")
            print(f"  Mean original prediction: {np.mean(original_predictions):.4f}")
            print(f"  Improvement: {np.mean(cf_predictions_stage1 - original_predictions):.4f}")
            
            # Decide on final results based on iterative flag
            if iterative:
                # STAGE 2: Target lower third of new interval around Stage 1 CF prediction
                print(f"\n{'='*60}")
                print(f"STAGE 2: Refining to LOWER THIRD of new interval")
                print(f"{'='*60}")
                
                # Create new interval of width W_upper centered on Stage 1 CF prediction
                stage2_interval_lower = cf_predictions_stage1 - W_upper / 2.0
                stage2_interval_upper = cf_predictions_stage1 + W_upper / 2.0
                
                # Take lower third of this new interval
                stage2_lower_third_upper = stage2_interval_lower + (1.0 / 3.0) * W_upper
                
                stage2_min_lst = [stage2_interval_lower[i] for i in range(len(X_test_subset))]
                stage2_max_lst = [stage2_lower_third_upper[i] for i in range(len(X_test_subset))]
                
                print(f"Creating interval of width W_upper around Stage 1 CF predictions")
                print(f"  Stage 1 CF mean prediction: {np.mean(cf_predictions_stage1):.4f}")
                print(f"  New interval width: {np.mean(W_upper):.4f}")
                print(f"  New interval: [{np.mean(stage2_interval_lower):.4f}, {np.mean(stage2_interval_upper):.4f}]")
                print(f"  Target: LOWER THIRD [{ np.mean(stage2_min_lst):.4f}, {np.mean(stage2_max_lst):.4f}]")
                print(f"  → Refining from Stage 1 CF inputs (not original inputs)...")
                
                # ForecastCF Stage 2 - Use Stage 1 counterfactuals as reference
                cf_model_stage2 = ForecastCF(
                    max_iter=100,
                    optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.001),
                    pred_margin_weight=pred_margin_weight,
                    step_weights=step_weights,
                    random_state=self.random_state + 1,  # Different seed for diversity
                    conformal_predictor=conformal_predictor,
                    conformal_weight=conformal_weight,
                )
                cf_model_stage2.fit(cf_model_target)
                
                # Use Stage 1 counterfactuals as the reference for Stage 2 optimization
                cf_samples_stage2, losses_stage2, metadata_stage2 = cf_model_stage2.transform(
                    cf_samples_stage1, stage2_max_lst, stage2_min_lst
                )
                
                # Get predictions for Stage 2 counterfactuals
                cf_predictions_stage2 = cf_model_target.predict(cf_samples_stage2)
                
                print(f"\nStage 2 Results:")
                print(f"  Mean CF prediction: {np.mean(cf_predictions_stage2):.4f}")
                print(f"  Mean Stage 1 CF prediction: {np.mean(cf_predictions_stage1):.4f}")
                print(f"  Adjustment: {np.mean(cf_predictions_stage2 - cf_predictions_stage1):.4f}")
                
                # Final results are from Stage 2
                cf_samples = cf_samples_stage2
                cf_predictions = cf_predictions_stage2
                losses = losses_stage2
                metadata = metadata_stage2
                
                # Store Stage 1 results for comparison/visualization
                metadata["stage1_samples"] = cf_samples_stage1
                metadata["stage1_predictions"] = cf_predictions_stage1
                metadata["stage1_losses"] = losses_stage1
                metadata["stage1_target_min"] = stage1_min_lst
                metadata["stage1_target_max"] = stage1_max_lst
                metadata["stage2_target_min"] = stage2_min_lst
                metadata["stage2_target_max"] = stage2_max_lst
                metadata["W_upper"] = W_upper
                metadata["iterative"] = True
                
                print(f"\n{'='*60}")
                print(f"TWO-STAGE REFINEMENT COMPLETE")
                print(f"{'='*60}")
            else:
                # Single stage only
                cf_samples = cf_samples_stage1
                cf_predictions = cf_predictions_stage1
                losses = losses_stage1
                metadata = metadata_stage1
                metadata["iterative"] = False
                
                print(f"\nSingle stage complete (iterative=False)")
            
            # Store desired bounds for final evaluation
            if iterative:
                desired_min_lst = stage2_min_lst
                desired_max_lst = stage2_max_lst
            else:
                desired_min_lst = stage1_min_lst
                desired_max_lst = stage1_max_lst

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

            # Add conformal intervals to metadata
            metadata["conformal_lower"] = conf_lower
            metadata["conformal_upper"] = conf_upper
            metadata["conformal_confidence"] = confidence_level
            metadata["cf_target_scale"] = cf_target_scale
            metadata["original_predictions"] = original_predictions
            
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

            # Get stage1 data if iterative approach was used
            stage1_samples = metadata.get("stage1_samples")
            stage1_predictions = metadata.get("stage1_predictions")
            stage1_target_min = metadata.get("stage1_target_min")
            stage1_target_max = metadata.get("stage1_target_max")
            is_iterative = metadata.get("iterative", False)
            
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
                
                # Add stage1 data if iterative approach was used
                if is_iterative and stage1_samples is not None:
                    if i < len(stage1_samples):
                        example["stage1_input"] = stage1_samples[i]
                    if stage1_predictions is not None and i < len(stage1_predictions):
                        example["stage1_pred"] = stage1_predictions[i]
                    if stage1_target_min is not None and i < len(stage1_target_min):
                        example["stage1_lower"] = stage1_target_min[i]
                    if stage1_target_max is not None and i < len(stage1_target_max):
                        example["stage1_upper"] = stage1_target_max[i]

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
                    stage1_input=example.get("stage1_input"),
                    stage1_pred=example.get("stage1_pred"),
                    stage1_upper=example.get("stage1_upper"),
                    stage1_lower=example.get("stage1_lower"),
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
