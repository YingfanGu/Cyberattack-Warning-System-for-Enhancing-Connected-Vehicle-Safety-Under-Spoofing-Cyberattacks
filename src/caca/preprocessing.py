"""Cleaned preprocessing utilities extracted from legacy scripts.

This module contains data-loading and preprocessing helpers that are safe
for reuse (no top-level heavy computation or hard-coded absolute paths).
"""

from typing import Tuple
import pandas as pd
import numpy as np


def get_speed_data(
    df: pd.DataFrame, coord2_min: float = 1074, coord2_max: float = 1274
) -> pd.DataFrame:
    """Filter and normalize trajectory dataframe.

    Parameters:
    - df: input dataframe containing at least columns for coordinates and speed.
    - coord2_min / coord2_max: bounds on `coord_2` to crop trajectories.

    Returns:
        Filtered and lightly processed dataframe (no in-place modification).
    """
    data = df.copy()
    mask = (data["coord_2"].astype(float) >= coord2_min) & (
        data["coord_2"].astype(float) <= coord2_max
    )
    data = data.loc[mask].copy()
    # normalize coordinates to local frame
    data["coord_1"] = (
        data["coord_1"].astype(float) - data["coord_1"].astype(float).min()
    )
    data["coord_2"] = data["coord_2"].astype(float) - coord2_min
    # drop columns that are not needed for downstream models if present
    for col in ["coord_3", "Accel_2", "Accel_3", "Counter"]:
        if col in data.columns:
            data = data.drop(columns=col)
    # derived feature example
    if "speed" in data.columns and "coord_2" in data.columns:
        # avoid division by zero
        data["ttc"] = data["coord_2"] / data["speed"].replace(0, np.nan)
    # reindex Counter per tester_ID if present
    if "tester_ID" in data.columns:
        data["Counter"] = data.groupby("tester_ID").cumcount()
    return data


def get_X_y(
    X_data: np.ndarray, y_data: np.ndarray, n_steps_in: int, n_steps_out: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build supervised sequences from scaled arrays.

    X_data: 2D array (time, features) or 2D sequence array
    y_data: 2D array aligned with X_data for targets
    Returns arrays (X, y, yc) where yc is context input over in-steps.
    """
    X = []
    y = []
    yc = []
    length = len(X_data)
    for i in range(0, length - n_steps_in - n_steps_out + 1):
        X_value = X_data[i:i + n_steps_in]
        y_value = y_data[i + n_steps_in:i + n_steps_in + n_steps_out][:, 0]
        yc_value = y_data[i:i + n_steps_in]
        if len(X_value) == n_steps_in and len(y_value) == n_steps_out:
            X.append(X_value)
            y.append(y_value)
            yc.append(yc_value)
    return np.array(X), np.array(y), np.array(yc)


def predict_index(
    dataset: pd.DataFrame, X_train: np.ndarray, n_steps_in: int, n_steps_out: int
):
    """Return indices (coord_2) for train and test prediction ranges.
    This mirrors the original helper but avoids assumptions about dataset contents.
    """
    end_index = X_train.shape[0] + n_steps_in + n_steps_out - 1
    train_predict_index_1 = dataset.iloc[n_steps_in:end_index, :]
    train_predict_index = train_predict_index_1.get("coord_2")
    test_predict_index_1 = dataset.iloc[X_train.shape[0] + n_steps_in:, :]
    test_predict_index = test_predict_index_1.get("coord_2")
    return train_predict_index, test_predict_index


def split_train_test(
    data: np.ndarray, train_frac: float = 0.8
) -> Tuple[np.ndarray, np.ndarray]:
    """Split array into train/test by fraction.
    Uses first portion as train and remainder as test.
    """
    if data is None:
        return None, None
    train_size = int(len(data) * train_frac)
    return data[:train_size], data[train_size:]


__all__ = [
    "get_speed_data",
    "get_X_y",
    "predict_index",
    "split_train_test",
]
