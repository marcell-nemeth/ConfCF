"""
Main pipeline for counterfactual forecasting experiments.
Integrates data generation, model training, counterfactual generation, and visualization.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from data_generation import create_synthetic_dataset
from helper_utils import DataLoader, forecast_metrics, cf_metrics, reset_seeds
from forecasting_models import ForecastingModels, train_forecasting_model, generate_bounds
from forecastcf import ForecastCF, BaselineShiftCF, BaselineNNCF
from visualization import CFVisualization
from mapie.regression import TimeSeriesRegressor


class StepPredictor():
    """
    Lightweight wrapper that exposes a single-step predict interface
    required by conformal regressors. It delegates to the trained
    multi-step forecasting model and selects one horizon step.
    """
    def __init__(self, model_name_inner, trained_model_inner, step_index):
        self.model_name_inner = model_name_inner
        self.trained_model_inner = trained_model_inner
        self.step_index = step_index
        # Some conformal wrappers check this attribute
        self.is_fitted_ = True

    def fit(self, X, y):
        # No-op to satisfy scikit-learn style API
        return self

    def predict(self, X):
        if self.model_name_inner == 'nbeats':
            y_pred = self.trained_model_inner.models["forecast"].predict(X)
        else:
            y_pred = self.trained_model_inner.predict(X)
        # y_pred shape: (N, H, 1) -> select step and squeeze to (N,)
        return y_pred[:, self.step_index, 0]

    def get_params(self, deep: bool = True):
        """Return estimator parameters, following scikit-learn API."""
        params = {
            'model_name_inner': self.model_name_inner,
            'trained_model_inner': self.trained_model_inner,
            'step_index': self.step_index,
        }
        # Optionally expand nested estimator params
        if deep and hasattr(self.trained_model_inner, 'get_params'):
            nested = self.trained_model_inner.get_params(deep=True)
            # Keep nested params under namespaced keys
            for key, value in nested.items():
                params[f'trained_model_inner__{key}'] = value
        return params

    def set_params(self, **params):
        """Set estimator parameters, following scikit-learn API."""
        for key, value in params.items():
            if '__' in key:
                prefix, sub_key = key.split('__', 1)
                if prefix == 'trained_model_inner' and hasattr(self.trained_model_inner, 'set_params'):
                    self.trained_model_inner.set_params(**{sub_key: value})
            elif hasattr(self, key):
                setattr(self, key, value)
        return self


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
    
    def generate_synthetic_data(self, n_series: int = 400, length: int = 100) -> Tuple[pd.DataFrame, List[str]]:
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
        data_values = df.drop('pattern', axis=1).values
        self.visualizer.plot_time_series_samples(data_values, labels, n_samples=3)
        self.visualizer.plot_pattern_distribution(data_values, labels)
        
        return df, labels
    
    def prepare_data(self, df: pd.DataFrame, back_horizon: int = 24, horizon: int = 6,
                    train_size: float = 0.6, val_size: float = 0.2) -> DataLoader:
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
        DataLoader
            Prepared data loader
        """
        print("Preparing data for training...")
        
        # Extract time series data (excluding pattern column)
        time_series_data = df.drop('pattern', axis=1).values
        
        # Create data loader
        dataset = DataLoader(horizon, back_horizon)
        dataset.preprocessing(
            time_series_data,
            train_size=train_size,
            val_size=val_size,
            normalize=True,
            sequence_stride=1
        )
        
        print(f"Training data shape: {dataset.X_train.shape}")
        print(f"Validation data shape: {dataset.X_val.shape}")
        print(f"Test data shape: {dataset.X_test.shape}")
        
        return dataset
    
    def train_models(self, dataset: DataLoader, 
                    model_names: List[str] = ['gru', 'nbeats'],
                    epochs: int = 50, batch_size: int = 32,
                    conformal_alpha: Optional[float] = 0.1) -> Dict:
        """
        Train multiple forecasting models and (optionally) calibrate split-conformal intervals.
        
        Parameters:
        -----------
        dataset : DataLoader
            Prepared dataset
        model_names : List[str]
            List of model names to train
        epochs : int
            Number of training epochs
        batch_size : int
            Training batch size
        conformal_alpha : Optional[float]
            If not None, compute split-conformal intervals at level 1-alpha
            using the validation split as calibration.
            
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
                model_name, back_horizon, horizon, 
                learning_rate=0.001, random_state=self.random_state
            )

            # Train model
            trained_model = train_forecasting_model(
                model, dataset.X_train, dataset.Y_train,
                dataset.X_val, dataset.Y_val,
                epochs=epochs, batch_size=batch_size,
                random_state=self.random_state
            )

            # Evaluate model
            if model_name == 'nbeats':
                Y_pred_test = trained_model.models["forecast"].predict(dataset.X_test)
                Y_pred_val = trained_model.models["forecast"].predict(dataset.X_val)
            else:
                Y_pred_test = trained_model.predict(dataset.X_test)
                Y_pred_val = trained_model.predict(dataset.X_val)

            smape, mase = forecast_metrics(dataset, Y_pred_test)

            model_entry = {
                'model': trained_model,
                'smape': smape,
                'mase': mase,
                'predictions': Y_pred_test
            }

            # MAPIE calibration (per-horizon) using TimeSeriesRegressor
            if conformal_alpha is not None:
                confidence_level = 1.0 - conformal_alpha
                step_regressors = []
                y_hat = np.zeros_like(Y_pred_test)
                lower = np.zeros_like(Y_pred_test)
                upper = np.zeros_like(Y_pred_test)

                for h_idx in range(horizon):
                    wrapper_h = StepPredictor(model_name, trained_model, h_idx)
                    tsr = TimeSeriesRegressor(
                        estimator=wrapper_h,
                        method="enbpi",   # EnbPI recommended for time series
                        agg_function="mean",
                        n_jobs=-1
                    )
                    tsr.fit(dataset.X_val, dataset.Y_val[:, h_idx, 0])
                    y_pred_h, pis_h = tsr.predict(
                        dataset.X_test, confidence_level=confidence_level, ensemble=True
                    )

                    y_hat[:, h_idx, 0] = y_pred_h
                    lower[:, h_idx, 0] = pis_h[:, 0, 0]
                    upper[:, h_idx, 0] = pis_h[:, 1, 0]
                    step_regressors.append(tsr)

                model_entry.update({
                    'mapie': {
                        'alpha': conformal_alpha,
                        'confidence_level': confidence_level,
                        'estimators': step_regressors,
                        'y_hat': y_hat,
                        'lower': lower,
                        'upper': upper,
                    }
                })

            models[model_name] = model_entry
            print(f"{model_name.upper()} - sMAPE: {smape:.4f}, MASE: {mase:.4f}")

        return models
    
    def generate_counterfactuals(self, models: Dict, dataset: DataLoader,
                               center: str = "median", desired_shift: float = 0.0,
                               desired_change: float = 0.2, poly_order: int = 1,
                               fraction_std: float = 0.5, n_samples: int = 50) -> Dict:
        """
        Generate counterfactuals using different methods.
        
        Parameters:
        -----------
        models : Dict
            Dictionary of trained models
        dataset : DataLoader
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
        desired_max_lst, desired_min_lst = [], []
        for i in range(len(X_test_subset)):
            upper, lower = generate_bounds(
                center=center,
                shift=desired_shift,
                change_percent=desired_change,
                poly_order=poly_order,
                horizon=horizon,
                fraction_std=fraction_std,
                input_series=X_test_subset[i]
            )
            desired_max_lst.append(upper)
            desired_min_lst.append(lower)
        
        for model_name, model_info in models.items():
            print(f"\nGenerating counterfactuals for {model_name.upper()}...")
            
            model = model_info['model']
            results[model_name] = {}
            
            # Get the actual model for CF generation
            if model_name == 'nbeats':
                cf_model_target = model.models["forecast"]
            else:
                cf_model_target = model
            
            # ForecastCF
            cf_model = ForecastCF(
                max_iter=100,
                optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=0.001),
                pred_margin_weight=0.25,
                step_weights=np.ones((1, dataset.X_train.shape[1], 1)),
                random_state=self.random_state,
            )
            cf_model.fit(cf_model_target)
            
            cf_samples, losses, _ = cf_model.transform(
                X_test_subset, desired_max_lst, desired_min_lst
            )
            
            # Get predictions for counterfactuals
            cf_predictions = cf_model_target.predict(cf_samples)
            # If MAPIE is available, compute CF prediction intervals
            cf_cp_lower, cf_cp_upper, cf_cp_label = None, None, None
            if 'mapie' in model_info:
                estimators = model_info['mapie']['estimators']
                confidence_level = model_info['mapie']['confidence_level']
                N = cf_predictions.shape[0]
                H = cf_predictions.shape[1]
                cf_cp_lower = np.zeros_like(cf_predictions)
                cf_cp_upper = np.zeros_like(cf_predictions)
                for h_idx in range(H):
                    scr = estimators[h_idx]
                    y_hat_h, pis_h = scr.predict(cf_samples, confidence_level=confidence_level, ensemble=True)
                    cf_cp_lower[:, h_idx, 0] = pis_h[:, 0, 0]
                    cf_cp_upper[:, h_idx, 0] = pis_h[:, 1, 0]
                cf_cp_label = f"MAPIE Interval ({int(confidence_level * 100)}%)"
            
            # Evaluate counterfactuals
            input_indices = range(0, dataset.X_train.shape[1])
            label_indices = range(dataset.X_train.shape[1], dataset.X_train.shape[1] + horizon)
            
            validity, proximity, compactness, cumsum_valid_steps, cumsum_counts, cumsum_auc = cf_metrics(
                desired_max_lst, desired_min_lst, X_test_subset, cf_samples,
                cf_predictions, input_indices, label_indices
            )
            
            results[model_name]['ForecastCF'] = {
                'cf_samples': cf_samples,
                'cf_predictions': cf_predictions,
                'validity': validity,
                'proximity': proximity,
                'compactness': compactness,
                'step_validity_auc': cumsum_auc,
                'losses': losses,
                'cp_lower': cf_cp_lower,
                'cp_upper': cf_cp_upper,
                'cp_label': cf_cp_label,
            }
            
            # Baseline Shift
            baseline_shift = BaselineShiftCF(desired_percent_change=desired_change)
            cf_samples_shift = baseline_shift.transform(X_test_subset)
            cf_predictions_shift = cf_model_target.predict(cf_samples_shift)
            # BaselineShift CF MAPIE intervals if available
            bs_cp_lower, bs_cp_upper, bs_cp_label = None, None, None
            if 'mapie' in model_info:
                estimators = model_info['mapie']['estimators']
                confidence_level = model_info['mapie']['confidence_level']
                H = cf_predictions_shift.shape[1]
                bs_cp_lower = np.zeros_like(cf_predictions_shift)
                bs_cp_upper = np.zeros_like(cf_predictions_shift)
                for h_idx in range(H):
                    scr = estimators[h_idx]
                    y_hat_h, pis_h = scr.predict(cf_samples, confidence_level=confidence_level, ensemble=True)
                    bs_cp_lower[:, h_idx, 0] = pis_h[:, 0, 0]
                    bs_cp_upper[:, h_idx, 0] = pis_h[:, 1, 0]
                bs_cp_label = f"MAPIE Interval ({int(confidence_level * 100)}%)"
            
            validity_shift, proximity_shift, compactness_shift, _, _, cumsum_auc_shift = cf_metrics(
                desired_max_lst, desired_min_lst, X_test_subset, cf_samples_shift,
                cf_predictions_shift, input_indices, label_indices
            )
            
            results[model_name]['BaselineShift'] = {
                'cf_samples': cf_samples_shift,
                'cf_predictions': cf_predictions_shift,
                'validity': validity_shift,
                'proximity': proximity_shift,
                'compactness': compactness_shift,
                'step_validity_auc': cumsum_auc_shift,
                'cp_lower': bs_cp_lower,
                'cp_upper': bs_cp_upper,
                'cp_label': bs_cp_label,
            }
            
            print(f"ForecastCF - Validity: {validity:.3f}, Proximity: {proximity:.3f}")
            print(f"BaselineShift - Validity: {validity_shift:.3f}, Proximity: {proximity_shift:.3f}")
        
        # Store additional info for visualization
        self.X_test_subset = X_test_subset
        self.Y_test_subset = Y_test_subset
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
                    'validity_ratio': results[model_name][cf_method]['validity'],
                    'proximity': results[model_name][cf_method]['proximity'],
                    'compactness': results[model_name][cf_method]['compactness']
                }
            
            print(f"\nEvaluation metrics for {model_name.upper()}:")
            self.visualizer.plot_evaluation_metrics(model_results)
        
        # Plot counterfactual examples
        for model_name in list(results.keys())[:1]:  # Just first model for examples
            print(f"\nCounterfactual examples for {model_name.upper()}:")
            
            # Get model
            model = models[model_name]['model']
            if model_name == 'nbeats':
                cf_model_target = model.models["forecast"]
            else:
                cf_model_target = model
            
            # Get original predictions
            original_predictions = cf_model_target.predict(self.X_test_subset[:n_examples])
            
            # Prefer CF MAPIE intervals (from ForecastCF results)
            cf_method_key = 'ForecastCF'
            cf_cp = results[model_name].get(cf_method_key, {})
            cp_lower_all = cf_cp.get('cp_lower')
            cp_upper_all = cf_cp.get('cp_upper')
            cp_label = cf_cp.get('cp_label')
            
            examples = []
            for i in range(n_examples):
                example = {
                    'original': self.X_test_subset[i],
                    'counterfactual': results[model_name]['ForecastCF']['cf_samples'][i],
                    'original_pred': original_predictions[i],
                    'cf_pred': results[model_name]['ForecastCF']['cf_predictions'][i],
                    'upper_bound': self.desired_max_lst[i],
                    'lower_bound': self.desired_min_lst[i]
                }
                if (cp_lower_all is not None) and (cp_upper_all is not None):
                    example['cp_lower'] = cp_lower_all[i]
                    example['cp_upper'] = cp_upper_all[i]
                    if cp_label is not None:
                        example['cp_label'] = cp_label
                examples.append(example)
            
            self.visualizer.plot_multiple_counterfactuals(examples, self.back_horizon, n_examples)
            
            # Interactive plot for first example
            if n_examples > 0:
                example = examples[0]
                self.visualizer.plot_interactive_counterfactual(
                    example['original'],
                    example['counterfactual'],
                    example['original_pred'],
                    example['cf_pred'],
                    example['upper_bound'],
                    example['lower_bound'],
                    self.back_horizon,
                    f"Interactive CF Example - {model_name.upper()}",
                    cp_lower=example.get('cp_lower'),
                    cp_upper=example.get('cp_upper'),
                    cp_label=example.get('cp_label', 'Conformal Interval'),
                )
    
    def run_complete_pipeline(self, n_series: int = 200, length: int = 80,
                            back_horizon: int = 20, horizon: int = 5,
                            model_names: List[str] = ['gru', 'nbeats'],
                            desired_change: float = 0.2, n_cf_samples: int = 10,
                            conformal_alpha: Optional[float] = 0.1) -> Dict:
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
        conformal_alpha : Optional[float]
            If not None, compute and attach split-conformal intervals (1-alpha) using validation as calibration.
            
        Returns:
        --------
        Dict
            Complete results dictionary
        """
        print("="*60)
        print("COUNTERFACTUAL FORECASTING PIPELINE")
        print("="*60)
        
        # 1. Generate synthetic data
        df, labels = self.generate_synthetic_data(n_series, length)
        
        # 2. Prepare data
        dataset = self.prepare_data(df, back_horizon, horizon)
        
        # 3. Train models (+ optional conformal intervals)
        models = self.train_models(dataset, model_names, epochs=10, batch_size=32, conformal_alpha=conformal_alpha)
        
        # 4. Generate counterfactuals
        cf_results = self.generate_counterfactuals(
            models, dataset, desired_change=desired_change, n_samples=n_cf_samples
        )
        
        # 5. Visualize results
        self.visualize_results(cf_results, models, n_examples=3)
        
        # Compile final results
        final_results = {
            'data': {'dataframe': df, 'labels': labels, 'dataset': dataset},
            'models': models,
            'counterfactuals': cf_results,
            'parameters': {
                'n_series': n_series,
                'length': length,
                'back_horizon': back_horizon,
                'horizon': horizon,
                'desired_change': desired_change,
                'n_cf_samples': n_cf_samples,
                'conformal_alpha': conformal_alpha,
            }
        }
        
        print("\n" + "="*60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        
        return final_results


# Import tensorflow here to avoid issues with imports
import tensorflow as tf