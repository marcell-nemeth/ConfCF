"""Utilities for preparing time series data for counterfactual forecasting experiments.

This module provides a standalone implementation for turning raw time series
into supervised learning windows that can be fed into forecasting models.
It mirrors the expectations of the training and evaluation utilities used in
this repository but does not depend on :class:`CounterfactualPipeline`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class _IdentityScaler:
    """Fallback scaler that leaves values unchanged but matches the sklearn API."""

    def fit(self, X: np.ndarray) -> "_IdentityScaler":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X)


@dataclass
class PreparedDataset:
    """Container holding train/validation/test windows and metadata."""

    X_train: np.ndarray
    Y_train: np.ndarray
    train_idxs: np.ndarray
    X_val: np.ndarray
    Y_val: np.ndarray
    val_idxs: np.ndarray
    X_test: np.ndarray
    Y_test: np.ndarray
    test_idxs: np.ndarray
    scalers: List[Sequence]
    back_horizon: int
    horizon: int
    sequence_stride: int
    valid_steps: np.ndarray

    def __post_init__(self) -> None:
        # Backwards compatibility with helper utilities that expect `dataset.scaler`
        self.scaler = self.scalers


def prepare_time_series_dataset(
    df: pd.DataFrame,
    *,
    back_horizon: int,
    horizon: int,
    train_size: float = 0.6,
    val_size: float = 0.2,
    normalize: bool = True,
    sequence_stride: int = 1,
    value_columns: Optional[Sequence[str]] = None,
    label_column: Optional[str] = "pattern",
) -> PreparedDataset:
    """Prepare a panel of time series for forecasting experiments.

    Parameters
    ----------
    df
        DataFrame where each row is a time series instance and columns are
        ordered time steps. Any non-numeric column should be excluded via
        ``value_columns`` or ``label_column``.
    back_horizon
        Number of historical steps provided to the model.
    horizon
        Forecasting horizon (number of steps to predict).
    train_size
        Fraction of each series allocated to the training segment **before**
        sliding windows are generated.
    val_size
        Fraction of each series used for validation (after the training slice).
    normalize
        Whether to scale each series individually using ``MinMaxScaler`` fitted
        on the training portion. If ``False``, data is kept on the original
        scale but the return object still exposes a scaler-like interface.
    sequence_stride
        Step size between consecutive sliding windows.
    value_columns
        Explicit list of columns to treat as time indexed values. When ``None``
        all numeric columns except ``label_column`` (if present) are used.
    label_column
        Optional column name to drop from the feature set (e.g. pattern labels).

    Returns
    -------
    PreparedDataset
        Structured object containing normalized sliding windows and metadata.
    """
    if not 0 < train_size < 1:
        raise ValueError("train_size must be between 0 and 1")
    if not 0 < val_size < 1:
        raise ValueError("val_size must be between 0 and 1")
    if train_size + val_size >= 1:
        raise ValueError("train_size + val_size must be < 1 to leave room for testing")
    if back_horizon <= 0 or horizon <= 0:
        raise ValueError("back_horizon and horizon must be positive integers")

    df_numeric = df.copy()
    if label_column is not None and label_column in df_numeric.columns:
        df_numeric = df_numeric.drop(columns=[label_column])

    if value_columns is not None:
        missing = set(value_columns) - set(df_numeric.columns)
        if missing:
            raise KeyError(f"Requested value columns not present in dataframe: {sorted(missing)}")
        df_numeric = df_numeric.loc[:, value_columns]
    else:
        df_numeric = df_numeric.select_dtypes(include=[np.number])

    if df_numeric.empty:
        raise ValueError("No numeric time series columns found for preparation")

    values = df_numeric.to_numpy(dtype=float)
    n_series, total_steps = values.shape

    valid_steps = np.isfinite(values).sum(axis=1)

    train_segments: List[np.ndarray] = []
    val_segments: List[np.ndarray] = []
    test_segments: List[np.ndarray] = []
    scalers: List[Sequence] = []

    for idx in range(n_series):
        series = values[idx, : valid_steps[idx]].astype(np.float32, copy=False)
        series_length = series.shape[0]

        if series_length < back_horizon + horizon:
            warnings.warn(
                "Time series %s length %s is shorter than back_horizon + horizon (%s). "
                "Skipping window creation for this series." % (idx, series_length, back_horizon + horizon)
            )

        train_end = max(back_horizon, int(np.floor(train_size * series_length)))
        val_end_target = int(np.floor((train_size + val_size) * series_length))
        val_end = min(series_length, max(train_end + horizon, val_end_target))

        train_slice = series[:train_end]
        val_start = max(0, train_end - back_horizon)
        val_slice = series[val_start:val_end]
        test_start = max(0, val_end - back_horizon)
        test_slice = series[test_start:]

        if normalize:
            scaler = MinMaxScaler(feature_range=(0, 1), clip=False)
            scaler.fit(train_slice.reshape(-1, 1))
        else:
            scaler = _IdentityScaler()

        train_scaled = scaler.transform(train_slice.reshape(-1, 1)).reshape(-1)
        val_scaled = scaler.transform(val_slice.reshape(-1, 1)).reshape(-1)
        test_scaled = scaler.transform(test_slice.reshape(-1, 1)).reshape(-1)

        train_segments.append(train_scaled.astype(np.float32, copy=False))
        val_segments.append(val_scaled.astype(np.float32, copy=False))
        test_segments.append(test_scaled.astype(np.float32, copy=False))
        scalers.append(scaler)

    X_train, Y_train, train_idxs = _create_sequences(
        train_segments, horizon, back_horizon, sequence_stride
    )
    X_val, Y_val, val_idxs = _create_sequences(
        val_segments, horizon, back_horizon, sequence_stride
    )
    X_test, Y_test, test_idxs = _create_sequences(
        test_segments, horizon, back_horizon, sequence_stride
    )

    dataset = PreparedDataset(
        X_train=_expand_last_dim(X_train),
        Y_train=_expand_last_dim(Y_train),
        train_idxs=train_idxs,
        X_val=_expand_last_dim(X_val),
        Y_val=_expand_last_dim(Y_val),
        val_idxs=val_idxs,
        X_test=_expand_last_dim(X_test),
        Y_test=_expand_last_dim(Y_test),
        test_idxs=test_idxs,
        scalers=scalers,
        back_horizon=back_horizon,
        horizon=horizon,
        sequence_stride=sequence_stride,
        valid_steps=valid_steps,
    )

    if dataset.X_train.size == 0:
        raise ValueError(
            "No training windows were generated. Check horizon/back_horizon or provide longer series."
        )

    return dataset


def _create_sequences(
    segments: Sequence[np.ndarray],
    horizon: int,
    back_horizon: int,
    sequence_stride: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create sliding windows for a list of 1D series segments."""
    X_list: List[np.ndarray] = []
    Y_list: List[np.ndarray] = []
    idxs: List[int] = []

    for series_idx, series in enumerate(segments):
        if series.size < back_horizon + horizon:
            continue

        max_start = series.size - back_horizon - horizon
        for start in range(0, max_start + 1, sequence_stride):
            end_input = start + back_horizon
            X_list.append(series[start:end_input])
            Y_list.append(series[end_input : end_input + horizon])
            idxs.append(series_idx)

    if X_list:
        X = np.stack(X_list).astype(np.float32)
        Y = np.stack(Y_list).astype(np.float32)
        indices = np.asarray(idxs, dtype=int)
    else:
        X = np.empty((0, back_horizon), dtype=np.float32)
        Y = np.empty((0, horizon), dtype=np.float32)
        indices = np.empty((0,), dtype=int)

    return X, Y, indices


def _expand_last_dim(arr: np.ndarray) -> np.ndarray:
    """Ensure arrays have a trailing channel dimension for Keras models."""
    if arr.ndim == 3:
        return arr
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    if arr.ndim == 1:
        return arr[:, np.newaxis, np.newaxis]
    return arr
