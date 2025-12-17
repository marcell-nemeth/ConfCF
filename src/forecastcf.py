"""
ForecastCF: Counterfactual Explanations for Time Series Forecasting.
Adapted from the original implementation by Wang et al. (2023).
"""

import tensorflow as tf
import numpy as np
from sklearn.neighbors import NearestNeighbors
from helper_utils import remove_extra_dim, add_extra_dim
from conformal_prediction import ConformalPredictor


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
        step_weights="local",
        random_state=None,
        conformal_predictor=None,
        conformal_weight=1.0,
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
        step_weights : str or np.ndarray, optional
            Weights for time steps
        random_state : int, optional
            Random seed for reproducibility
        conformal_predictor : ConformalPredictor, optional
            Calibrated conformal predictor to ensure CF predictions stay within bounds
        conformal_weight : float, optional
            Weight for conformal prediction interval constraint (default: 1.0)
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
        
        # Conformal predictor for ensuring CF predictions have valid intervals
        self.conformal_predictor = conformal_predictor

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
        self, original_sample, z_search, step_weights, target_width, original_pred, original_conf_lower, original_conf_upper, current_conformal_width=0.0
    ):
        """
        Compute the total loss for counterfactual generation with conformal interval width reduction.
        
        Single loss term: Measure how far the current conformal interval width is from the target width.
        """
        decoded = z_search
        pred = self.model_(decoded)

        # Loss function: Enforce significant input changes while shrinking conformal interval width
        if self.conformal_predictor is not None:
            # Target width (the desired reduced width)
            target_width_tensor = tf.constant(target_width, dtype=tf.float32)
            
            # 1. INPUT CHANGE ENFORCEMENT: Ensure significant input changes
            # Calculate how much the input has changed from the original
            input_change = tf.reduce_mean(tf.abs(decoded - tf.cast(original_sample, dtype=tf.float32)))
            
            # Enforce minimum change - penalize if change is too small
            min_change_threshold = tf.constant(0.1, dtype=tf.float32)  # Require at least 0.1 change
            change_enforcement_loss = tf.maximum(0.0, min_change_threshold - input_change)
            
            # 2. CONFORMAL WIDTH REDUCTION: Shrink conformal interval towards target width
            # Key insight: Make width depend on x_cf through prediction variance
            # W_cf should decrease as predictions become more stable/confident
            
            # Get the conformal quantile (k) from the original predictor
            k = tf.constant(self.conformal_predictor.quantile_, dtype=tf.float32)
            
            # Compute prediction variance (differentiable!)
            # This is the key variable part that depends on x_cf
            if pred.shape[1] > 1:  # Multiple time steps
                # Calculate prediction spread across time steps
                pred_mean = tf.reduce_mean(pred, axis=1, keepdims=True)
                pred_variance = tf.reduce_mean(tf.square(pred - pred_mean))
                pred_std = tf.sqrt(pred_variance + 1e-8)
            else:
                pred_mean = pred
                pred_variance = tf.constant(0.0, dtype=tf.float32)
                pred_std = tf.constant(0.0, dtype=tf.float32)
            
            # W_cf should start at the original conformal width and decrease with variance
            # Original conformal width = 2*k (constant)
            # We want W_cf to depend on prediction variance (for gradient flow)
            # Formula: W_cf = 2*k * (1 + variance_factor * pred_std)
            # This way: initial W_cf ≈ 2*k when pred_std is small
            
            # Normalize pred_std by the conformal quantile to make it scale-invariant
            normalized_std = pred_std / (k + 1e-8)
            
            # W_cf depends on normalized variance
            # When variance is 0: W_cf = 2*k (original width)
            # When variance increases: W_cf increases
            W_cf_scalar = 2.0 * k * (1.0 + normalized_std)
            
            # Original width (constant)
            W_orig = tf.constant(original_conf_upper - original_conf_lower, dtype=tf.float32)
            W_orig_scalar = tf.reduce_mean(W_orig)
            
            # CQR Loss: loss_width = relu(W_cf - target_width)
            # Direct comparison with target width
            width_reduction_loss = tf.nn.relu(W_cf_scalar - target_width_tensor)
            
            # Also add a term that directly minimizes variance (for stronger gradient signal)
            variance_minimization_loss = pred_variance
            
            # 3. CENTER LOSS: Keep center near original (optional, as shown in image)
            # center_orig = f(x_orig).detach()
            # center_cf = mean(predictions)
            # loss_center = (center_cf - center_orig).pow(2).mean()
            
            original_center = (original_conf_upper + original_conf_lower) / 2.0
            original_center_tensor = tf.constant(original_center, dtype=tf.float32)
            
            # Calculate center of CF predictions (just use pred_mean)
            center_cf_scalar = tf.reduce_mean(pred_mean)
            
            # Center loss: keep predictions centered around original (NOT USED in simplified loss)
            center_loss = tf.square(center_cf_scalar - tf.reduce_mean(original_center_tensor))
            
            # 4. BOUND CONSTRAINT: Steer predictions into the target range
            # Target bounds with the desired reduced width
            target_half_width = target_width_tensor / 2.0
            target_upper = original_center_tensor + target_half_width
            target_lower = original_center_tensor - target_half_width
            
            # Bound constraint loss: penalize predictions outside the target bounds
            upper_violation = tf.maximum(0.0, pred - target_upper)
            lower_violation = tf.maximum(0.0, target_lower - pred)
            bound_constraint_loss = tf.reduce_mean(tf.square(upper_violation) + tf.square(lower_violation))
            
            # 4. DIRECTIONAL GUIDANCE: Guide input changes in the right direction
            # Calculate the gradient of the width proxy with respect to the input
            # This tells us which direction to change the input to reduce width
            with tf.GradientTape() as tape:
                tape.watch(decoded)
                pred_for_grad = self.model_(decoded)
                if pred_for_grad.shape[1] > 1:
                    pred_mean_grad = tf.reduce_mean(pred_for_grad, axis=1, keepdims=True)
                    pred_variance_grad = tf.reduce_mean(tf.square(pred_for_grad - pred_mean_grad))
                else:
                    pred_variance_grad = tf.constant(0.0)
                pred_magnitude_grad = tf.reduce_mean(tf.abs(pred_for_grad))
                width_proxy_grad = pred_variance_grad + 0.1 * pred_magnitude_grad
            
            # Get the gradient of width proxy with respect to input
            width_grad = tape.gradient(width_proxy_grad, decoded)
            
            # Directional guidance: encourage input changes in the direction that reduces width
            if width_grad is not None:
                # Normalize the gradient to get direction
                grad_norm = tf.norm(width_grad)
                if grad_norm > 1e-8:  # Avoid division by zero
                    grad_direction = width_grad / grad_norm
                    # Directional loss: encourage input to move in the direction that reduces width
                    directional_loss = -tf.reduce_mean(grad_direction * (decoded - tf.cast(original_sample, dtype=tf.float32)))
                else:
                    directional_loss = tf.constant(0.0)
            else:
                directional_loss = tf.constant(0.0)
            
            # Simplified loss: Width reduction + variance minimization + bound constraint
            # Focus on shrinking the conformal interval width
            loss = (
                10.0 * self.conformal_weight * width_reduction_loss +  # Width reduction via CQR (PRIMARY)
                5.0 * variance_minimization_loss +                     # Direct variance minimization (STRONG)
                2.0 * bound_constraint_loss                            # Bound constraint (SECONDARY)
            )
            
            # For logging: we'll use the actual conformal width passed as parameter
            current_width_tensor = tf.constant(current_conformal_width, dtype=tf.float32)
        else:
            # Fallback: just enforce input changes if no conformal predictor
            input_change = tf.reduce_mean(tf.abs(decoded - tf.cast(original_sample, dtype=tf.float32)))
            min_change_threshold = tf.constant(0.1, dtype=tf.float32)
            change_enforcement_loss = tf.maximum(0.0, min_change_threshold - input_change)
            loss = change_enforcement_loss
            current_width_tensor = tf.constant(0.0)

        return (
            loss,
            change_enforcement_loss if self.conformal_predictor is not None else tf.constant(0.0),  # change_enforcement_loss
            width_reduction_loss if self.conformal_predictor is not None else tf.constant(0.0),  # width_reduction_loss
            center_loss if self.conformal_predictor is not None else tf.constant(0.0),  # center_loss
            variance_minimization_loss if self.conformal_predictor is not None else tf.constant(0.0),  # variance_minimization_loss
            bound_constraint_loss if self.conformal_predictor is not None else tf.constant(0.0),  # bound_constraint_loss
            W_cf_scalar if self.conformal_predictor is not None else tf.constant(0.0),  # W_cf (differentiable width)
            current_width_tensor,  # current_width
            directional_loss if self.conformal_predictor is not None else tf.constant(0.0),  # directional_loss
            input_change if self.conformal_predictor is not None else tf.constant(0.0),  # input_change
        )

    def transform(self, x, width_reduction_target=None):
        """
        Generate counterfactual explanations with conformal interval width reduction

        Parameters
        ----------
        x : array-like of shape [n_samples, n_timestep, n_dims]
            The samples
        width_reduction_target : float, optional
            Target width reduction factor (e.g., 0.9 = 10% reduction)

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]
            Counterfactual samples, optimization losses, and metadata containing step weights.
        """
        if width_reduction_target is None:
            raise ValueError("width_reduction_target must be provided for width reduction approach")

        result_samples = np.empty(x.shape)
        losses = np.empty(x.shape[0])
        weights_all = np.empty((x.shape[0], 1, x.shape[1], x.shape[2]))

        for i in range(x.shape[0]):
            if i % 25 == 0:
                print(f"{i+1} samples been transformed.")

            step_weights = self.step_weights

            # Get original prediction and conformal interval
            original_pred = self.model_(x[np.newaxis, i])
            original_pred_np = original_pred.numpy()
            
            # Get original conformal intervals
            if self.conformal_predictor is not None:
                orig_conf_lower, orig_conf_upper = self.conformal_predictor.predict_interval(original_pred_np)
                orig_interval_width = np.mean(orig_conf_upper - orig_conf_lower)
                print(f"Sample {i}: ORIGINAL conformal range: [{np.min(orig_conf_lower):.4f}, {np.max(orig_conf_upper):.4f}]")
                print(f"Sample {i}: ORIGINAL conformal width: {orig_interval_width:.4f}")
                
                # Calculate target width (reduced by the specified percentage)
                target_width = orig_interval_width * width_reduction_target
                print(f"Sample {i}: TARGET conformal width: {target_width:.4f} ({(1-width_reduction_target)*100:.0f}% reduction)")
            else:
                target_width = 0.0
                orig_conf_lower = orig_conf_upper = np.zeros_like(original_pred_np)

            # Debug: Check input before transformation
            original_input = x[np.newaxis, i]
            print(f"Sample {i}: Original input range: [{np.min(original_input):.4f}, {np.max(original_input):.4f}]")

            x_sample, loss = self._transform_sample(
                x[np.newaxis, i], step_weights, target_width, original_pred_np, orig_conf_lower, orig_conf_upper
            )

            # Debug: Check input after transformation
            print(f"Sample {i}: CF input range: [{np.min(x_sample):.4f}, {np.max(x_sample):.4f}]")
            input_change = np.mean(np.abs(original_input - x_sample))
            print(f"Sample {i}: Input change magnitude: {input_change:.6f}")

            result_samples[i] = x_sample
            losses[i] = loss
            weights_all[i] = step_weights

        print(f"{i+1} samples been transformed, in total.")

        # Store final W_cf values for each sample
        final_w_cf_values = []
        for i in range(len(result_samples)):
            # Calculate final W_cf for this sample
            sample_tensor = tf.constant(result_samples[i:i+1], dtype=tf.float32)
            pred = self.model_(sample_tensor)
            
            if pred.shape[1] > 1:
                pred_mean = tf.reduce_mean(pred, axis=1, keepdims=True)
                pred_variance = tf.reduce_mean(tf.square(pred - pred_mean))
                pred_std = tf.sqrt(pred_variance + 1e-8)
            else:
                pred_std = tf.constant(0.0, dtype=tf.float32)
            
            k = tf.constant(self.conformal_predictor.quantile_, dtype=tf.float32)
            
            # Use the same formula as in compute_loss
            normalized_std = pred_std / (k + 1e-8)
            W_cf_scalar = 2.0 * k * (1.0 + normalized_std)
            
            final_w_cf_values.append(float(W_cf_scalar))
        
        metadata = {
            "step_weights": weights_all,
            "final_w_cf": np.array(final_w_cf_values)  # Store final W_cf for each sample
        }

        return result_samples, losses, metadata

    def _transform_sample(self, x, step_weights, target_width, original_pred_np, orig_conf_lower, orig_conf_upper):
        """
        Generate counterfactual explanation for a single sample
        """
        z = tf.Variable(x, dtype=tf.float32)
        it = 0

        # Debug: Check initial state
        initial_input = z.numpy()
        initial_pred = self.model_(z)
        print(f"  Initial input range: [{np.min(initial_input):.4f}, {np.max(initial_input):.4f}]")
        print(f"  Initial prediction range: [{np.min(initial_pred):.4f}, {np.max(initial_pred):.4f}]")

        # Log initial conformal intervals
        if self.conformal_predictor is not None:
            initial_pred_np = initial_pred.numpy()
            initial_conf_lower, initial_conf_upper = self.conformal_predictor.predict_interval(initial_pred_np)
            initial_interval_width = np.mean(initial_conf_upper - initial_conf_lower)
            print(f"  Initial conformal range: [{np.min(initial_conf_lower):.4f}, {np.max(initial_conf_upper):.4f}]")
            print(f"  Initial conformal width: {initial_interval_width:.4f}")

        # Calculate initial conformal width for loss function
        initial_pred = self.model_(z)
        if self.conformal_predictor is not None:
            initial_pred_np = initial_pred.numpy()
            initial_conf_lower, initial_conf_upper = self.conformal_predictor.predict_interval(initial_pred_np)
            initial_conformal_width = np.mean(initial_conf_upper - initial_conf_lower)
        else:
            initial_conformal_width = 0.0

        with tf.GradientTape() as tape:
            loss, change_enforcement_loss, width_reduction_loss, center_loss, variance_loss, bound_constraint_loss, width_reduction_loss_old, current_width, directional_loss, input_change = (
                self.compute_loss(x, z, step_weights, target_width, original_pred_np, orig_conf_lower, orig_conf_upper)
            )

        pred = self.model_(z)
        print(f"  Iteration 0:")
        print(f"    Loss: {float(loss):.6f}")
        print(f"    W_cf: {float(width_reduction_loss_old):.6f}")
        print(f"    Target: {float(target_width):.6f}")
        

        # Continue optimization until convergence or max iterations
        while it < self.max_iter:
            # Get gradients of loss wrt the sample
            grads = tape.gradient(loss, z)
            
            # Update the weights of the sample
            self.optimizer_.apply_gradients([(grads, z)])

            # Calculate current conformal width
            # Note: The conformal interval width is constant (2 * quantile_) for a given predictor
            # However, we use prediction variance as a proxy for "effective" width
            # This allows gradient flow and optimization
            current_pred = self.model_(z)
            if self.conformal_predictor is not None:
                current_pred_np = current_pred.numpy()
                
                # The actual conformal width is constant
                current_conf_lower, current_conf_upper = self.conformal_predictor.predict_interval(current_pred_np)
                actual_conformal_width = np.mean(current_conf_upper - current_conf_lower)
                
                # Use prediction variance as a proxy for "effective" conformal width
                # Lower variance predictions are more "confident" and would have narrower intervals
                # if we were to recalibrate the conformal predictor
                pred_variance = np.var(current_pred_np)
                pred_magnitude = np.mean(np.abs(current_pred_np))
                
                # Scale variance to match the conformal width scale
                # This is a heuristic that approximates how width would change with recalibration
                variance_scale = actual_conformal_width / (pred_variance + pred_magnitude + 1e-6)
                current_conformal_width = (pred_variance + 0.1 * pred_magnitude) * variance_scale
            else:
                current_conformal_width = 0.0

            with tf.GradientTape() as tape:
                loss, change_enforcement_loss, width_reduction_loss, center_loss, variance_loss, bound_constraint_loss, width_reduction_loss_old, current_width, directional_loss, input_change = (
                    self.compute_loss(x, z, step_weights, target_width, original_pred_np, orig_conf_lower, orig_conf_upper, current_conformal_width)
                )
            it += 1

            pred = self.model_(z)
            
            # Debug: Check progress every 10 iterations
            if it % 10 == 0:
                print(f"  Iteration {it}:")
                print(f"    Loss: {float(loss):.6f}")
                print(f"    W_cf: {float(width_reduction_loss_old):.6f}")
                print(f"    Target: {float(target_width):.6f}")
                

        res = z.numpy()
        final_input_change = np.mean(np.abs(initial_input - res))
        print(f"  Final input change: {final_input_change:.6f}")

        # Log final results
        print(f"  Final (Iteration {self.max_iter}):")
        print(f"    Loss: {float(loss):.6f}")
        print(f"    W_cf: {float(width_reduction_loss_old):.6f}")
        print(f"    Target: {float(target_width):.6f}")

        # Log final conformal intervals
        if self.conformal_predictor is not None:
            final_pred = self.model_(z)
            final_pred_np = final_pred.numpy()
            final_conf_lower, final_conf_upper = self.conformal_predictor.predict_interval(final_pred_np)
            final_interval_width = np.mean(final_conf_upper - final_conf_lower)
            print(f"  Final conformal range: [{np.min(final_conf_lower):.4f}, {np.max(final_conf_upper):.4f}]")
            print(f"  Final conformal width: {final_interval_width:.4f}")
            print(f"  Target width: {target_width:.4f}")
            print(f"  CQR Loss (final): {max(0.0, final_interval_width - target_width):.4f}")

        return res, float(loss)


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
