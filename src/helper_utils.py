"""
Helper utilities for data preprocessing and evaluation metrics.
Adapted from the original counterfactual-explanations-for-forecasting repository.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple, List


class DataLoader:
    """
    Load data into desired formats for training/validation/testing, including preprocessing.
    """

    def __init__(self, horizon, back_horizon):
        self.horizon = horizon
        self.back_horizon = back_horizon
        self.scaler = list()

    def preprocessing(
        self,
        y,
        train_size=0.6,
        val_size=0.2,
        normalize=False,
        sequence_stride=1,
        ablation_horizon=None,
    ):
        self.sequence_stride = sequence_stride
        y = y.copy().astype("float")

        # count valid timesteps for each individual series
        self.valid_steps = np.isfinite(y).sum(axis=1)
        train_lst, val_lst, test_lst = list(), list(), list()

        for idx in range(y.shape[0]):
            y_sample = y[idx, : self.valid_steps[idx]]
            valid_steps_sample = self.valid_steps[idx]

            train = y_sample[: int(train_size * valid_steps_sample)]
            val = y_sample[
                (int(train_size * valid_steps_sample) - self.horizon) : int(
                    (train_size + val_size) * valid_steps_sample
                )
            ]
            test = y_sample[
                (int((train_size + val_size) * valid_steps_sample) - self.horizon) :
            ]

            if normalize:
                scaler = MinMaxScaler(feature_range=(0, 1), clip=False)
                train = remove_extra_dim(scaler.fit_transform(add_extra_dim(train)))
                val = remove_extra_dim(scaler.transform(add_extra_dim(val)))
                test = remove_extra_dim(scaler.transform(add_extra_dim(test)))
                self.scaler.append(scaler)

            train_lst.append(train)
            val_lst.append(val)
            test_lst.append(test)

        (
            self.X_train,
            self.Y_train,
            self.train_idxs,
        ) = self.create_sequences(
            train_lst,
            self.horizon,
            self.back_horizon,
            self.sequence_stride,
        )
        (self.X_val, self.Y_val, self.val_idxs) = self.create_sequences(
            val_lst,
            self.horizon,
            self.back_horizon,
            self.sequence_stride,
        )
        (
            self.X_test,
            self.Y_test,
            self.test_idxs,
        ) = self.create_sequences(
            test_lst,
            self.horizon,
            self.back_horizon,
            self.sequence_stride,
        )

        self.X_train, self.Y_train = add_extra_dim(self.X_train), add_extra_dim(
            self.Y_train
        )
        self.X_val, self.Y_val = add_extra_dim(self.X_val), add_extra_dim(self.Y_val)
        self.X_test, self.Y_test = add_extra_dim(self.X_test), add_extra_dim(
            self.Y_test
        )

        # for ablation study of the forecasting horizon
        if ablation_horizon is not None:
            self.Y_train = self.Y_train[:, :ablation_horizon, :]
            self.Y_val = self.Y_val[:, :ablation_horizon, :]
            self.Y_test = self.Y_test[:, :ablation_horizon, :]

    @staticmethod
    def create_sequences(series_lst, horizon, back_horizon, sequence_stride):
        Xs, Ys, sample_idxs = list(), list(), list()

        for idx, series in enumerate(series_lst):
            len_series = series.shape[0]
            if len_series < (horizon + back_horizon):
                print(
                    f"Warning: not enough timesteps to split for sample {idx}, len: {len_series}, horizon: {horizon}, back: {back_horizon}."
                )

            for i in range(0, len_series - back_horizon - horizon, sequence_stride):
                Xs.append(series[i : (i + back_horizon)])
                Ys.append(series[(i + back_horizon) : (i + back_horizon + horizon)])
                # record the sample index when splitting
                sample_idxs.append(idx)

        return np.array(Xs), np.array(Ys), np.array(sample_idxs)


# remove an extra dimension
def remove_extra_dim(input_array):
    # 2d to 1d
    if len(input_array.shape) == 2:
        return np.reshape(input_array, (-1))
    # 3d to 2d (remove the last empty dim)
    elif len(input_array.shape) == 3:
        return np.squeeze(np.asarray(input_array), axis=-1)
    else:
        print("Not implemented.")


# add an extra dimension
def add_extra_dim(input_array):
    # 1d to 2d
    if len(input_array.shape) == 1:
        return np.reshape(input_array, (-1, 1))
    # 2d to 3d
    elif len(input_array.shape) == 2:
        return np.asarray(input_array)[:, :, np.newaxis]
    else:
        print("Not implemented.")


###################### Evaluation metrics ########################
def forecast_metrics(dataset, Y_pred):
    X_test_original, Y_test_original, Y_pred_original = list(), list(), list()
    for i in range(dataset.Y_test.shape[0]):
        idx = dataset.test_idxs[i]
        X_test_original.append(dataset.scaler[idx].inverse_transform(dataset.X_test[i]))
        Y_test_original.append(dataset.scaler[idx].inverse_transform(dataset.Y_test[i]))
        Y_pred_original.append(
            dataset.scaler[idx].inverse_transform(Y_pred[i].reshape(-1, 1))
        )
    X_test_original, Y_test_original, Y_pred_original = (
        np.array(X_test_original),
        np.array(Y_test_original),
        np.array(Y_pred_original),
    )

    def smape(Y_test, Y_pred):
        def smape_sample(actual, forecast):
            return 200 * np.mean(
                np.abs(forecast - actual) / (np.abs(actual) + np.abs(forecast))
            )

        return np.mean([smape_sample(Y_test[i], Y_pred[i]) for i in range(len(Y_pred))])

    def mase(Y_test, Y_pred, X_test):
        def mase_sample(actual, forecast, insample, m=1):
            denum = np.mean(np.abs(insample[:-m] - insample[m:]))

            if denum == 0.0:
                denum = 1.0
            return np.mean(np.abs(actual - forecast)) / denum

        return np.mean(
            [mase_sample(Y_test[i], Y_pred[i], X_test[i]) for i in range(len(Y_pred))]
        )

    mean_smape = smape(Y_test_original, Y_pred_original)
    mean_mase = mase(Y_test_original, Y_pred_original, X_test_original)
    return mean_smape, mean_mase


def cf_metrics(
    desired_max_lst,
    desired_min_lst,
    X_test,
    cf_samples,
    z_preds,
    input_indices,
    label_indices,
):
    validity = validity_ratio(
        pred_values=z_preds,
        desired_max_lst=desired_max_lst,
        desired_min_lst=desired_min_lst,
    )
    proximity = euclidean_distance(X=X_test, cf_samples=cf_samples)
    compactness = compactness_score(X=X_test, cf_samples=cf_samples)
    sparsity = sparsity_score(X=X_test, cf_samples=cf_samples)
    cumsum_auc, cumsum_valid_steps, cumsum_counts = cumulative_valid_steps(
        pred_values=z_preds, max_bounds=desired_max_lst, min_bounds=desired_min_lst
    )

    return (
        validity,
        proximity,
        compactness,
        sparsity,
        cumsum_valid_steps,
        cumsum_counts,
        cumsum_auc,
    )


def euclidean_distance(X, cf_samples, average=True):
    paired_distances = np.linalg.norm(X - cf_samples, axis=1)
    return np.mean(paired_distances) if average else paired_distances


def compactness_score(X, cf_samples):
    c = np.isclose(X, cf_samples, atol=0.01)
    compact_lst = np.mean(c, axis=1)
    return compact_lst.mean()


def sparsity_score(X, cf_samples, threshold=0.01):
    """
    Calculate sparsity as the fraction of timestamps that were modified.
    
    Parameters:
    -----------
    X : np.ndarray
        Original samples (n_samples, n_timesteps, n_features)
    cf_samples : np.ndarray
        Counterfactual samples (n_samples, n_timesteps, n_features)
    threshold : float
        Threshold for considering a timestamp as modified
        
    Returns:
    --------
    float
        Average fraction of modified timestamps (0 = all same, 1 = all different)
    """
    # Check which timestamps are different (not close)
    different = ~np.isclose(X, cf_samples, atol=threshold)
    
    # Calculate fraction of modified timestamps per sample
    # Flatten across features if multivariate
    if len(X.shape) == 3:  # (n_samples, n_timesteps, n_features)
        # A timestamp is modified if ANY feature is modified
        modified_per_sample = np.any(different, axis=2).mean(axis=1)
    else:  # (n_samples, n_timesteps)
        modified_per_sample = different.mean(axis=1)
    
    # Return average across all samples
    return modified_per_sample.mean()


def validity_ratio(pred_values, desired_max_lst, desired_min_lst):
    validity_lst = np.logical_and(
        pred_values <= desired_max_lst, pred_values >= desired_min_lst
    ).mean(axis=1)
    return validity_lst.mean()


def cumulative_valid_steps(pred_values, max_bounds, min_bounds):
    input_array = np.logical_and(pred_values <= max_bounds, pred_values >= min_bounds)
    until_steps_valid = np.empty(input_array.shape[0])
    n_samples, n_steps_total, _ = pred_values.shape
    for i in range(input_array.shape[0]):
        step_counts = 0
        for step in range(input_array.shape[1]):
            if input_array[i, step] == True:
                step_counts += 1
                until_steps_valid[i] = step_counts
            elif input_array[i, step] == False:
                until_steps_valid[i] = step_counts
                break
            else:
                print("Wrong input: cumulative_valid_steps.")

    valid_steps, counts = np.unique(until_steps_valid, return_counts=True)
    cumsum_counts = np.flip(np.cumsum(np.flip(counts)))

    valid_steps, cumsum_counts = fillna_cumsum_counts(
        n_steps_total, valid_steps, cumsum_counts
    )

    cumsum_auc = np.trapz(
        cumsum_counts[1:] / n_samples, valid_steps[1:] / n_steps_total
    )

    return cumsum_auc, valid_steps, cumsum_counts


def fillna_cumsum_counts(n_steps_total, valid_steps, cumsum_counts):
    df = pd.DataFrame(
        [{key: val for key, val in zip(valid_steps, cumsum_counts)}],
        columns=list(range(0, n_steps_total + 1)),
    )
    df = df.sort_index(ascending=True, axis=1)
    df = df.fillna(method="backfill", axis=1)
    df = df.fillna(method=None, value=0)
    valid_steps, cumsum_counts = df.columns.to_numpy(), df.values[0]
    return valid_steps, cumsum_counts


# Method: Fix the random seeds to get consistent models
def reset_seeds(seed_value=39):
    import os
    import random as python_random

    os.environ["PYTHONHASHSEED"] = str(seed_value)
    np.random.seed(seed_value)
    python_random.seed(seed_value)
    tf.random.set_seed(seed_value)


def smooth_series(series, window=3):
    # series shape: (back_horizon, 1) or (back_horizon,)
    if series.ndim == 2 and series.shape[1] == 1:
        series = series.flatten()
    return np.convolve(series, np.ones(window) / window, mode="same").reshape(-1, 1)
