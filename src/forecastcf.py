"""
ForecastCF: Counterfactual Explanations for Time Series Forecasting.
Adapted from the original implementation by Wang et al. (2023).
"""

import tensorflow as tf
import numpy as np
from sklearn.neighbors import NearestNeighbors
from helper_utils import remove_extra_dim, add_extra_dim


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

    def conformal_interval_loss(self, pred, max_bound, min_bound):
        """
        Compute loss for conformal prediction interval constraint.
        
        Ensures that the conformal intervals around predictions stay within bounds.
        This makes counterfactuals more robust by respecting uncertainty.
        
        Parameters
        ----------
        pred : tf.Tensor
            Predictions for which to compute conformal intervals
        max_bound : tf.Tensor
            Upper bounds that conformal intervals should not exceed
        min_bound : tf.Tensor
            Lower bounds that conformal intervals should not go below
            
        Returns
        -------
        tf.Tensor
            Loss penalizing conformal intervals that exceed bounds
        """
        if self.conformal_predictor is None:
            return tf.constant(0.0)
        
        # Get the conformal interval half-width
        interval_half_width = self.conformal_predictor.get_interval_width()
        
        # Compute conformal bounds around the prediction
        pred_conf_lower = pred - interval_half_width
        pred_conf_upper = pred + interval_half_width
        
        # Compute violations: how much the conformal intervals exceed the desired bounds
        # Upper bound violations: conformal upper bound exceeds max_bound
        upper_violations = tf.maximum(pred_conf_upper - max_bound, 0.0)
        
        # Lower bound violations: conformal lower bound goes below min_bound
        lower_violations = tf.maximum(min_bound - pred_conf_lower, 0.0)
        
        # Total violation (MSE of violations)
        total_violation = tf.reduce_mean(tf.square(upper_violations)) + \
                          tf.reduce_mean(tf.square(lower_violations))
        
        return total_violation

    def compute_loss(
        self, original_sample, z_search, step_weights, max_bound, min_bound
    ):
        """
        Compute the total loss for counterfactual generation
        """
        loss = tf.zeros(shape=())
        decoded = z_search
        pred = self.model_(decoded)

        # 1. Forecast margin loss: predictions should be within desired bounds
        forecast_margin_loss = self.margin_mse(pred, max_bound, min_bound)
        loss += self.pred_margin_weight * forecast_margin_loss

        # 2. Proximity loss: minimize distance from original sample
        weighted_steps_loss = self.weighted_mae(
            original_sample=tf.cast(original_sample, dtype=tf.float32),
            cf_sample=tf.cast(decoded, dtype=tf.float32),
            step_weights=tf.cast(step_weights, tf.float32),
        )
        loss += weighted_steps_loss
        
        # 3. Conformal interval constraint: CF conformal intervals should stay within bounds
        conformal_loss = self.conformal_interval_loss(pred, max_bound, min_bound)
        loss += self.conformal_weight * conformal_loss

        return (
            loss,
            forecast_margin_loss,
            weighted_steps_loss,
            conformal_loss,
        )

    def transform(self, x, max_bound_lst=None, min_bound_lst=None):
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

        Returns
        -------
        Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]
            Counterfactual samples, optimization losses, and metadata containing step weights.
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

        for i in range(x.shape[0]):
            if i % 25 == 0:
                print(f"{i+1} samples been transformed.")

            step_weights = self.step_weights

            # Check the condition of desired CF: larger/smaller/bound
            max_bound = (
                max_bound_lst[i] if max_bound_lst != None else self.MISSING_MAX_BOUND
            )
            min_bound = (
                min_bound_lst[i] if min_bound_lst != None else self.MISSING_MIN_BOUND
            )

            x_sample, loss = self._transform_sample(
                x[np.newaxis, i], step_weights, max_bound, min_bound
            )

            result_samples[i] = x_sample
            losses[i] = loss
            weights_all[i] = step_weights

        print(f"{i+1} samples been transformed, in total.")

        metadata = {"step_weights": weights_all}

        return result_samples, losses, metadata

    def _transform_sample(self, x, step_weights, max_bound, min_bound):
        """
        Generate counterfactual explanation for a single sample
        """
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
            # Get gradients of loss wrt the sample
            grads = tape.gradient(loss, z)
            # Update the weights of the sample
            self.optimizer_.apply_gradients([(grads, z)])

            with tf.GradientTape() as tape:
                loss, forecast_margin_loss, weighted_steps_loss, conformal_loss = (
                    self.compute_loss(x, z, step_weights, max_bound, min_bound)
                )
            it += 1

            pred = self.model_(z)

        res = z.numpy()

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
