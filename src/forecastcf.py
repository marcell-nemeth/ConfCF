"""
ForecastCF: Counterfactual Explanations for Time Series Forecasting.
Adapted from the original implementation by Wang et al. (2023).
"""

import tensorflow as tf
import numpy as np
from sklearn.neighbors import NearestNeighbors
from helper_utils import remove_extra_dim, add_extra_dim
from conformal_utils import conformal_prediction_loss


class ForecastCF:
    """
    Explanations by generating a counterfactual sample for a desired forecasting outcome.

    References
    ----------
    Counterfactual Explanations for Time Series Forecasting,
    Wang, Z., Miliou, I., Samsten, I., Papapetrou, P., 2023.
    in: International Conference on Data Mining (ICDM 2023)
    """

    def __init__(
        self,
        *,
        tolerance=1e-6,
        max_iter=100,
        optimizer=None,
        pred_margin_weight=1.0,
        conformal_weight=1.0,
        step_weights="local",
        random_state=None,
        conformal_alpha=0.1,
        use_iterative_narrowing=False,
        narrowing_iterations=5,
        narrowing_percent=0.01,
    ):
        """
        Parameters
        ----------
        tolerance : float, optional
            The maximum difference between the desired and assigned probability
        max_iter : int, optional
            The maximum number of iterations
        optimizer : tf.keras.optimizers.Optimizer, optional
            Optimizer with a defined learning rate
        pred_margin_weight : float, optional
            Weight for prediction margin loss component
        conformal_weight : float, optional
            Weight for conformal loss component
        step_weights : str or np.ndarray, optional
            Weights for time steps
        random_state : int, optional
            Random seed for reproducibility
        conformal_alpha : float, optional
            Significance level for conformal prediction (default 0.1 for 90% confidence)
        use_iterative_narrowing : bool, optional
            Whether to use iterative conformal interval narrowing
        narrowing_iterations : int, optional
            Number of narrowing iterations (default 5)
        narrowing_percent : float, optional
            Percentage to narrow each side per iteration (default 0.01 for 1%)
        """
        self.optimizer_ = (
            tf.keras.optimizers.legacy.Adam(learning_rate=0.0001)
            if optimizer is None
            else optimizer
        )
        self.tolerance_ = tf.constant(tolerance)
        self.max_iter = max_iter

        # Weights of the different loss components
        self.pred_margin_weight = pred_margin_weight
        self.conformal_weight = conformal_weight

        self.step_weights = step_weights
        self.random_state = random_state

        # Conformal prediction parameters
        self.conformal_alpha = conformal_alpha
        
        # Iterative narrowing parameters
        self.use_iterative_narrowing = use_iterative_narrowing
        self.narrowing_iterations = narrowing_iterations
        self.narrowing_percent = narrowing_percent

        self.MISSING_MAX_BOUND = np.inf
        self.MISSING_MIN_BOUND = -np.inf

    def fit(self, model):
        """
        Fit a new counterfactual explainer to the model parameters

        Parameters
        ----------
        model : keras.Model
            The forecasting model
        """
        self.model_ = model
        return self

    def predict(self, x):
        """
        Compute the forecasting predictions

        Parameters
        ----------
        x : tf.Variable
            Variable of the sample
        """
        return self.model_(x)

    def margin_mse(self, prediction, max_bound, min_bound):
        """
        Compute margin MSE loss for predictions outside bounds
        """
        masking_vector = tf.logical_not(
            tf.logical_and(prediction <= max_bound, prediction >= min_bound)
        )
        unmasked_preds = tf.boolean_mask(prediction, masking_vector)

        if unmasked_preds.shape == 0:
            return 0

        mse_loss_ = tf.keras.losses.MeanSquaredError(
            reduction=tf.keras.losses.Reduction.SUM
        )

        if tf.reduce_any(max_bound != self.MISSING_MAX_BOUND):
            dist_max = mse_loss_(max_bound, unmasked_preds)
        else:
            dist_max = 0

        if tf.reduce_any(min_bound != self.MISSING_MIN_BOUND):
            dist_min = mse_loss_(min_bound, unmasked_preds)
        else:
            dist_min = 0

        return dist_max + dist_min

    def weighted_mae(self, original_sample, cf_sample, step_weights):
        """
        Compute weighted MAE loss for proximity
        """
        return tf.math.reduce_mean(
            tf.math.multiply(tf.math.abs(original_sample - cf_sample), step_weights)
        )

    def compute_loss(
        self, original_sample, z_search, step_weights, max_bound, min_bound,
        conformal_interval_constraint=None
    ):
        """
        Compute the total loss for counterfactual generation
        
        Parameters
        ----------
        conformal_interval_constraint : tuple, optional
            (lower_threshold, upper_threshold) for narrowed conformal interval constraint
        """
        loss = tf.zeros(shape=())
        decoded = z_search
        pred = self.model_(decoded)

        forecast_margin_loss = self.margin_mse(pred, max_bound, min_bound)
        loss += self.pred_margin_weight * forecast_margin_loss

        weighted_steps_loss = self.weighted_mae(
            original_sample=tf.cast(original_sample, dtype=tf.float32),
            cf_sample=tf.cast(decoded, dtype=tf.float32),
            step_weights=tf.cast(step_weights, tf.float32),
        )

        # Conformal loss component
        conformal_loss = tf.zeros(shape=())
        conformal_interval_loss = tf.zeros(shape=())
        
        try:
            conformal_loss = conformal_prediction_loss(
                model=self.model_,
                input_data=decoded,
                alpha=self.conformal_alpha,
                split_ratio=0.6,
                return_intervals=False,
            )
        except Exception as e:
            print(f"Warning: Conformal prediction failed: {e}")
            conformal_loss = tf.zeros(shape=())

        # Add constraint for narrowed conformal interval
        if conformal_interval_constraint is not None:
            lower_threshold, upper_threshold = conformal_interval_constraint
            try:
                _, current_lower, current_upper = conformal_prediction_loss(
                    model=self.model_,
                    input_data=decoded,
                    alpha=self.conformal_alpha,
                    split_ratio=0.6,
                    return_intervals=True,
                )
                
                # Convert to float if needed
                if hasattr(current_lower, 'numpy'):
                    current_lower = float(current_lower.numpy())
                if hasattr(current_upper, 'numpy'):
                    current_upper = float(current_upper.numpy())
                
                # Penalize if current interval exceeds the narrowed constraint
                # Use squared penalty for stronger enforcement
                lower_violation = tf.maximum(0.0, current_lower - lower_threshold)
                upper_violation = tf.maximum(0.0, current_upper - upper_threshold)
                conformal_interval_loss = tf.square(lower_violation) + tf.square(upper_violation)
                
                # Scale the penalty to make it more significant
                conformal_interval_loss = conformal_interval_loss * 10.0
                
            except Exception as e:
                print(f"Warning: Conformal interval constraint failed: {e}")
                conformal_interval_loss = tf.zeros(shape=())

        # Apply conformal weight to both components
        weighted_conformal_loss = self.conformal_weight * conformal_loss
        weighted_interval_constraint = self.conformal_weight * conformal_interval_loss

        loss += weighted_steps_loss + weighted_conformal_loss + weighted_interval_constraint

        return (
            loss,
            forecast_margin_loss,
            weighted_steps_loss,
            weighted_conformal_loss + weighted_interval_constraint,
        )

    def transform(self, x, max_bound_lst=None, min_bound_lst=None, visualizer=None):
        """
        Generate counterfactual explanations

        Parameters
        ----------
        x : array-like of shape [n_samples, n_timestep, n_dims]
            The samples
        max_bound_lst : list, optional
            List of upper bounds for desired predictions
        min_bound_lst : list, optional
            List of lower bounds for desired predictions
        visualizer : CFVisualization, optional
            Visualization object for plotting intermediate results

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]
            Counterfactual samples, optimization losses, and metadata containing step
            weights plus conformal prediction intervals.
        """
        try:
            print(
                f"Validating threshold input: {len(max_bound_lst)==x.shape[0] or len(min_bound_lst)==x.shape[0]}"
            )
        except:
            print("Wrong parameter inputs, at least one threshold should be provided.")

        result_samples = np.empty(x.shape)
        losses = np.empty(x.shape[0])
        weights_all = np.empty((x.shape[0], 1, x.shape[1], x.shape[2]))
        
        # Store narrowing history for all samples
        all_narrowing_history = []

        for i in range(x.shape[0]):
            if i % 25 == 0:
                print(f"{i+1} samples been transformed.")

            step_weights = self.step_weights
            
            # Convert step_weights to proper array if it's a string (same logic as in _transform_sample)
            if isinstance(step_weights, str):
                if step_weights == "local":
                    step_weights_array = np.ones((1, x.shape[1], x.shape[2]))
                else:
                    step_weights_array = np.ones((1, x.shape[1], x.shape[2]))
            elif not isinstance(step_weights, np.ndarray):
                step_weights_array = np.array(step_weights).reshape(1, x.shape[1], x.shape[2])
            else:
                step_weights_array = step_weights

            # Check the condition of desired CF: larger/smaller/bound
            max_bound = (
                max_bound_lst[i] if max_bound_lst != None else self.MISSING_MAX_BOUND
            )
            min_bound = (
                min_bound_lst[i] if min_bound_lst != None else self.MISSING_MIN_BOUND
            )

            x_sample, loss, narrowing_history = self._transform_sample(
                x[np.newaxis, i], self.step_weights, max_bound, min_bound, 
                sample_idx=i, visualizer=visualizer
            )

            result_samples[i] = x_sample
            losses[i] = loss
            weights_all[i] = step_weights_array
            all_narrowing_history.append(narrowing_history)

        print(f"{i+1} samples been transformed, in total.")

        metadata = {
            "step_weights": weights_all,
            "narrowing_history": all_narrowing_history
        }

        return result_samples, losses, metadata

    def _transform_sample(self, x, step_weights, max_bound, min_bound, 
                          sample_idx=0, visualizer=None):
        """
        Generate counterfactual explanation for a single sample with iterative narrowing
        
        Parameters
        ----------
        x : original input sample
        step_weights : weights for different time steps
        max_bound : upper bound for desired predictions
        min_bound : lower bound for desired predictions
        sample_idx : index of the sample being processed
        visualizer : CFVisualization object for plotting
        
        Returns
        -------
        res : counterfactual sample
        loss : final loss value
        narrowing_history : dict containing history of narrowing iterations
        """
        # Convert step_weights to proper array if it's a string
        if isinstance(step_weights, str):
            if step_weights == "local":
                # Use uniform weights for all time steps
                step_weights = np.ones_like(x)
            else:
                # Default to uniform weights
                step_weights = np.ones_like(x)
        
        # Ensure step_weights is a numpy array with correct shape
        if not isinstance(step_weights, np.ndarray):
            step_weights = np.array(step_weights)
        
        # Make sure it matches the input shape
        if step_weights.shape != x.shape:
            step_weights = np.ones_like(x)
        
        narrowing_history = {
            'iterations': [],
            'counterfactuals': [],
            'predictions': [],
            'conformal_intervals': [],
            'losses': []
        }
        
        if not self.use_iterative_narrowing:
            # Standard optimization without narrowing
            z = tf.Variable(x, dtype=tf.float32)
            it = 0

            with tf.GradientTape() as tape:
                loss, forecast_margin_loss, weighted_steps_loss, conformal_loss = (
                    self.compute_loss(x, z, step_weights, max_bound, min_bound)
                )

            pred = self.model_(z)

            while (tf.reduce_any(pred > max_bound) or tf.reduce_any(pred < min_bound)) and (
                it < self.max_iter if self.max_iter else True
            ):
                grads = tape.gradient(loss, z)
                self.optimizer_.apply_gradients([(grads, z)])

                with tf.GradientTape() as tape:
                    loss, forecast_margin_loss, weighted_steps_loss, conformal_loss = (
                        self.compute_loss(x, z, step_weights, max_bound, min_bound)
                    )
                it += 1
                pred = self.model_(z)

            res = z.numpy()
            return res, float(loss), narrowing_history
        
        # ITERATIVE NARROWING MECHANISM
        print(f"\n{'='*60}")
        print(f"Sample {sample_idx}: Starting iterative conformal narrowing")
        print(f"{'='*60}")
        
        # Step 0: Get initial prediction and conformal interval W0
        initial_pred = self.model_(x)
        try:
            _, W0_lower, W0_upper = conformal_prediction_loss(
                model=self.model_,
                input_data=x,
                alpha=self.conformal_alpha,
                split_ratio=0.6,
                return_intervals=True,
            )
            W0_lower = float(W0_lower.numpy())
            W0_upper = float(W0_upper.numpy())
        except Exception as e:
            print(f"Warning: Could not compute initial conformal interval: {e}")
            W0_lower = 0.5
            W0_upper = 0.5
        
        print(f"\nStep 0 - Initial State:")
        print(f"  Initial prediction: {initial_pred.numpy().flatten()}")
        print(f"  Initial conformal interval W0: [{W0_lower:.4f}, {W0_upper:.4f}]")
        print(f"  Interval width: {W0_lower + W0_upper:.4f}")
        
        # Initialize counterfactual
        z = tf.Variable(x, dtype=tf.float32)
        current_lower = W0_lower
        current_upper = W0_upper
        
        # Iterative narrowing loop
        for narrow_iter in range(self.narrowing_iterations):
            print(f"\n{'-'*60}")
            print(f"Narrowing Iteration {narrow_iter + 1}/{self.narrowing_iterations}")
            print(f"{'-'*60}")
            
            # Narrow the interval by narrowing_percent on each side
            narrowing_factor = 1.0 - self.narrowing_percent
            target_lower = current_lower * narrowing_factor
            target_upper = current_upper * narrowing_factor
            
            print(f"  Target conformal interval: [{target_lower:.4f}, {target_upper:.4f}]")
            print(f"  Narrowing: {self.narrowing_percent*100:.1f}% per side")
            print(f"  New interval width: {target_lower + target_upper:.4f}")
            
            conformal_constraint = (target_lower, target_upper)
            
            # Optimization for this narrowing iteration
            it = 0
            max_iter_per_narrowing = self.max_iter // self.narrowing_iterations
            
            with tf.GradientTape() as tape:
                loss, forecast_margin_loss, weighted_steps_loss, conformal_loss = (
                    self.compute_loss(x, z, step_weights, max_bound, min_bound, 
                                    conformal_constraint)
                )
            
            pred = self.model_(z)
            
            print(f"  Starting optimization (max {max_iter_per_narrowing} iterations)...")
            
            while (tf.reduce_any(pred > max_bound) or tf.reduce_any(pred < min_bound)) and (
                it < max_iter_per_narrowing
            ):
                grads = tape.gradient(loss, z)
                self.optimizer_.apply_gradients([(grads, z)])

                with tf.GradientTape() as tape:
                    loss, forecast_margin_loss, weighted_steps_loss, conformal_loss = (
                        self.compute_loss(x, z, step_weights, max_bound, min_bound,
                                        conformal_constraint)
                    )
                it += 1
                pred = self.model_(z)
            
            # Get current conformal interval
            try:
                _, achieved_lower, achieved_upper = conformal_prediction_loss(
                    model=self.model_,
                    input_data=z,
                    alpha=self.conformal_alpha,
                    split_ratio=0.6,
                    return_intervals=True,
                )
                achieved_lower = float(achieved_lower.numpy())
                achieved_upper = float(achieved_upper.numpy())
            except:
                achieved_lower = current_lower
                achieved_upper = current_upper
            
            print(f"  Completed {it} optimization iterations")
            print(f"  Final loss: {float(loss):.4f}")
            print(f"  Achieved conformal interval: [{achieved_lower:.4f}, {achieved_upper:.4f}]")
            print(f"  Prediction: {pred.numpy().flatten()}")
            
            # Store history
            narrowing_history['iterations'].append(narrow_iter + 1)
            narrowing_history['counterfactuals'].append(z.numpy().copy())
            narrowing_history['predictions'].append(pred.numpy().copy())
            narrowing_history['conformal_intervals'].append({
                'target_lower': target_lower,
                'target_upper': target_upper,
                'achieved_lower': achieved_lower,
                'achieved_upper': achieved_upper
            })
            narrowing_history['losses'].append(float(loss))
            
            # Plot if visualizer is provided
            if visualizer is not None and sample_idx < 3:  # Only plot first 3 samples
                self._plot_narrowing_step(
                    visualizer, x, z, pred, max_bound, min_bound,
                    narrow_iter + 1, sample_idx, 
                    target_lower, target_upper, achieved_lower, achieved_upper
                )
            
            # Update current interval for next iteration
            current_lower = target_lower
            current_upper = target_upper
        
        print(f"\n{'='*60}")
        print(f"Sample {sample_idx}: Iterative narrowing completed")
        print(f"{'='*60}\n")
        
        res = z.numpy()
        return res, float(loss), narrowing_history
    
    def _plot_narrowing_step(self, visualizer, original, counterfactual, cf_pred,
                            max_bound, min_bound, iteration, sample_idx,
                            target_lower, target_upper, achieved_lower, achieved_upper):
        """Plot the counterfactual at each narrowing step"""
        import matplotlib.pyplot as plt
        import numpy as np
        
        # Convert to numpy if needed
        if hasattr(original, 'numpy'):
            original_np = original.numpy()
        else:
            original_np = np.array(original)
            
        if hasattr(counterfactual, 'numpy'):
            counterfactual_np = counterfactual.numpy()
        else:
            counterfactual_np = np.array(counterfactual)
            
        if hasattr(cf_pred, 'numpy'):
            cf_pred_np = cf_pred.numpy()
        else:
            cf_pred_np = np.array(cf_pred)
        
        back_horizon = original_np.shape[1]
        
        # Get original prediction
        original_pred = self.model_(original)
        if hasattr(original_pred, 'numpy'):
            original_pred_np = original_pred.numpy()
        else:
            original_pred_np = np.array(original_pred)
        
        # Time indices
        input_indices = np.arange(back_horizon)
        forecast_indices = np.arange(back_horizon, back_horizon + len(cf_pred_np[0]))
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        
        # Plot input time series
        ax.plot(
            input_indices,
            original_np.flatten()[:back_horizon],
            'b-',
            linewidth=2,
            label='Original Input',
            alpha=0.8,
        )
        ax.plot(
            input_indices,
            counterfactual_np.flatten()[:back_horizon],
            'orange',
            linewidth=2,
            label='Counterfactual Input',
            alpha=0.8,
        )
        
        # Plot predictions
        ax.scatter(
            forecast_indices,
            original_pred_np.flatten(),
            color='blue',
            s=80,
            label='Original Prediction',
            marker='o',
            alpha=0.8,
        )
        ax.scatter(
            forecast_indices,
            cf_pred_np.flatten(),
            color='orange',
            s=80,
            label='CF Prediction',
            marker='s',
            alpha=0.8,
        )
        
        # Convert bounds to numpy if needed
        if hasattr(max_bound, 'numpy'):
            max_bound_np = max_bound.numpy()
        else:
            max_bound_np = np.array(max_bound)
            
        if hasattr(min_bound, 'numpy'):
            min_bound_np = min_bound.numpy()
        else:
            min_bound_np = np.array(min_bound)
        
        # Plot desired bounds
        ax.fill_between(
            forecast_indices,
            max_bound_np.flatten(),
            min_bound_np.flatten(),
            alpha=0.2,
            color='red',
            label='Desired Range',
        )
        ax.plot(forecast_indices, max_bound_np.flatten(), 'r--', alpha=0.7, linewidth=2)
        ax.plot(forecast_indices, min_bound_np.flatten(), 'r--', alpha=0.7, linewidth=2)
        
        # Add conformal interval info as text
        textstr = f'Narrowing Iteration {iteration}\n'
        textstr += f'Target Interval: [{target_lower:.4f}, {target_upper:.4f}]\n'
        textstr += f'Achieved Interval: [{achieved_lower:.4f}, {achieved_upper:.4f}]\n'
        textstr += f'Width Reduction: {((target_lower + target_upper) / (achieved_lower + achieved_upper) - 1) * 100:.1f}%'
        
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=props)
        
        # Vertical line separating input and forecast
        ax.axvline(x=back_horizon - 0.5, color='gray', linestyle=':', alpha=0.7)
        
        ax.set_xlabel('Time Step', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.set_title(f'Sample {sample_idx} - Narrowing Iteration {iteration}', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


class BaselineShiftCF:
    """
    Baseline counterfactual generator using simple shift transformation.
    """

    def __init__(self, *, desired_percent_change):
        """
        Parameters
        ----------
        desired_percent_change : float
            The desired percent change of the counterfactual
        """
        self.desired_change = desired_percent_change

    def transform(self, x):
        """
        Generate counterfactual explanations using shift transformation

        Parameters
        ----------
        x : array-like of shape [n_samples, n_timestep, n_dims]
            The samples
        """
        result_samples = x * (1 + self.desired_change)
        return result_samples


class BaselineNNCF:
    """
    Baseline counterfactual generator using nearest neighbor approach.
    """

    def __init__(self):
        pass

    def fit(self, X_train, Y_train):
        """
        Fit the nearest neighbor model

        Parameters
        ----------
        X_train : array-like
            Training input samples
        Y_train : array-like
            Training target values
        """
        self.nn_model_ = NearestNeighbors(n_neighbors=1, metric="euclidean")
        self.nn_model_.fit(Y_train)
        self.train_samples = X_train
        return self

    def transform(self, desired_max_lst, desired_min_lst):
        """
        Generate counterfactual explanations using nearest neighbor

        Parameters
        ----------
        desired_max_lst : list
            List of desired maximum values
        desired_min_lst : list
            List of desired minimum values
        """
        desired_preds = np.asarray(
            [
                (desired_max + desired_min) / 2
                for desired_max, desired_min in zip(desired_max_lst, desired_min_lst)
            ]
        )
        closest_idx = self.nn_model_.kneighbors(
            remove_extra_dim(desired_preds), return_distance=False
        )
        result_samples = self.train_samples[remove_extra_dim(closest_idx)]
        return add_extra_dim(result_samples)
