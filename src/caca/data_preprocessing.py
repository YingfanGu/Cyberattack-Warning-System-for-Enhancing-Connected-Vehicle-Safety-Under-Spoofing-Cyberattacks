"""Refactored data preprocessing helpers extracted from legacy scripts.

This module provides lightweight, import-safe functions and a small CLI
(`main`) that demonstrates how to preprocess the datasets without
executing expensive training or plotting logic.
"""

from __future__ import annotations

from typing import Tuple, Optional
import os
import argparse

import pandas as pd
import numpy as np

from src.caca.config import data_file, out_file


def setup_gpu() -> bool:
    """Attempt to enable GPU memory growth. Returns True if a GPU was configured."""
    try:
        import tensorflow as tf

        physical_devices = tf.config.experimental.list_physical_devices("GPU")
        if len(physical_devices) > 0:
            tf.config.experimental.set_memory_growth(physical_devices[0], True)
            return True
    except Exception:
        return False
    return False


def load_datasets(
    root: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the three canonical CSVs from `CACA_DATA_DIR`.

    Returns: (Nonattacked_through, Attacked, Nonattacked_stop1)
    """
    _ = root or os.environ.get("CACA_DATA_DIR", ".")
    Nonattacked_through = pd.read_csv(
        data_file("HMM_CAV/Original_HMM_TimeSpaceDiagram01.csv")
    )
    Attacked = pd.read_csv(data_file("HMM_CAV/HMM_TimeSpaceDiagram02.csv"))
    Nonattacked_stop1 = pd.read_csv(
        data_file("HMM_CAV/Original_HMM_TimeSpaceDiagram03_NormalStop_addstop.csv")
    )
    return Nonattacked_through, Attacked, Nonattacked_stop1


def get_speed_data(
    df: pd.DataFrame,
    coord2_min: float = 1074.0,
    coord2_max: float = 1274.0,
    coord1_offset: float = 35958.0,
) -> pd.DataFrame:
    """Filter and lightly normalize trajectory dataframe.

    This mirrors the legacy `getSpeedData` behaviour but is safe for reuse.
    """
    data = df.copy()
    mask = (data["coord_2"].astype(float) >= coord2_min) & (
        data["coord_2"].astype(float) <= coord2_max
    )
    data = data.loc[mask].copy()
    # normalize coordinates to local frame
    if "coord_1" in data.columns:
        data["coord_1"] = data["coord_1"].astype(float) - coord1_offset
    data["coord_2"] = data["coord_2"].astype(float) - coord2_min
    # drop optional columns
    for col in ["coord_3", "Accel_2", "Accel_3", "Counter"]:
        if col in data.columns:
            data = data.drop(columns=col)
    # derived feature
    if "speed" in data.columns and "coord_2" in data.columns:
        data["ttc"] = data["coord_2"] / data["speed"].replace(0, np.nan)
    if "tester_ID" in data.columns:
        data["Counter"] = data.groupby("tester_ID").cumcount()
    return data


def get_X_y(
    X_data: np.ndarray, y_data: np.ndarray, n_steps_in: int, n_steps_out: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = []
    y = []
    yc = []
    length = len(X_data)
    for i in range(0, length - n_steps_in - n_steps_out + 1):
        X_value = X_data[i : i + n_steps_in]
        y_value = y_data[i + n_steps_in : i + n_steps_in + n_steps_out][:, 0]
        yc_value = y_data[i : i + n_steps_in]
        if len(X_value) == n_steps_in and len(y_value) == n_steps_out:
            X.append(X_value)
            y.append(y_value)
            yc.append(yc_value)
    return np.array(X), np.array(y), np.array(yc)


def predict_index(
    dataset: pd.DataFrame, X_train: np.ndarray, n_steps_in: int, n_steps_out: int
):
    train_predict_index_1 = dataset.iloc[
        n_steps_in : X_train.shape[0] + n_steps_in + n_steps_out - 1, :
    ]
    train_predict_index = train_predict_index_1.get("coord_2")
    test_predict_index_1 = dataset.iloc[X_train.shape[0] + n_steps_in :, :]
    test_predict_index = test_predict_index_1.get("coord_2")
    return train_predict_index, test_predict_index


def split_train_test(
    data: np.ndarray, train_frac: float = 0.8
) -> Tuple[np.ndarray, np.ndarray]:
    if data is None:
        return None, None
    train_size = int(len(data) * train_frac)
    return data[:train_size], data[train_size:]


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preprocess CACA HMM_CAV CSVs and save a sample output"
    )
    parser.add_argument(
        "--dataset", choices=["attacked", "through", "stop1", "all"], default="attacked"
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Relative path under CACA_OUTPUT_DIR to write CSV",
    )
    parser.add_argument(
        "--no-gpu", action="store_true", help="Do not attempt GPU setup"
    )
    args = parser.parse_args(argv)

    if not args.no_gpu:
        setup_gpu()

    nonatt_through, attacked, nonatt_stop1 = load_datasets()

    if args.dataset == "attacked":
        proc = get_speed_data(attacked)
    elif args.dataset == "through":
        proc = get_speed_data(nonatt_through)
    elif args.dataset == "stop1":
        proc = get_speed_data(nonatt_stop1)
    else:
        proc = pd.concat(
            [get_speed_data(df) for df in (nonatt_through, attacked, nonatt_stop1)],
            ignore_index=True,
        )

    out_path = args.output or "preprocessed_attacked.csv"
    proc.to_csv(out_file(out_path), index=False)
    print("Saved preprocessed CSV to", out_file(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "setup_gpu",
    "load_datasets",
    "get_speed_data",
    "get_X_y",
    "predict_index",
    "split_train_test",
    "main",
]
