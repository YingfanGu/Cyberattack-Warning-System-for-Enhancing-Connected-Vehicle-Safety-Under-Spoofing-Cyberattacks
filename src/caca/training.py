"""Training and experiment runner utilities for CACA experiments.

This module extracts the per-experiment training and plotting loops from
the legacy scripts and exposes a small CLI to run experiments in a
controlled way (reduce epochs, choose dataset, control output path).
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.caca.config import out_file
from src.caca.data_preprocessing import get_X_y, split_train_test, predict_index
from src.caca.gan import make_generator_model, make_discriminator_model, GAN
from sklearn.preprocessing import MinMaxScaler
from pickle import dump


def run_gan_suite(
    dataset: pd.DataFrame,
    output_dir: Optional[str] = None,
    n_steps_in: int = 3,
    n_steps_out: int = 1,
    n_epochs: int = 1,
    n_rows: int = 8,
    n_cols: int = 4,
):
    """Run GAN experiments per tester in `dataset` and save plots/CSV to `output_dir`.

    This mirrors the legacy per-tester loop but is configurable and safe to call
    from other scripts/tests. By default `n_epochs=1` to keep runs short.
    """
    output_dir = output_dir or out_file("GAN")
    os.makedirs(output_dir, exist_ok=True)

    fig, axs = plt.subplots(n_rows, n_cols, figsize=(9, 12))
    fig.tight_layout(pad=5.0)
    RMSE_GAN_test = []

    for j in range(33):
        tester_id = f"TestSubj{j:02}"
        df = dataset[dataset["tester_ID"] == tester_id]
        if df.empty:
            RMSE_GAN_test.append(np.nan)
            continue

        df = df.drop(columns="tester_ID") if "tester_ID" in df.columns else df
        df = df.drop(columns="Counter") if "Counter" in df.columns else df

        X_value = pd.DataFrame(df.iloc[:, :])
        y_value = (
            pd.DataFrame(df.iloc[:, 2])
            if df.shape[1] > 2
            else pd.DataFrame(df.iloc[:, 1])
        )

        X_scaler = MinMaxScaler(feature_range=(-1, 1))
        y_scaler = MinMaxScaler(feature_range=(-1, 1))
        X_scaler.fit(X_value)
        y_scaler.fit(y_value)
        X_scale_dataset = X_scaler.transform(X_value)
        y_scale_dataset = y_scaler.transform(y_value)
        dump(X_scaler, open(os.path.join(output_dir, "X_scaler.pkl"), "wb"))
        dump(y_scaler, open(os.path.join(output_dir, "y_scaler.pkl"), "wb"))

        X, y, yc = get_X_y(X_scale_dataset, y_scale_dataset, n_steps_in, n_steps_out)
        X_train, X_test = split_train_test(X)
        y_train, y_test = split_train_test(y)
        yc_train, yc_test = split_train_test(yc)

        if X_train is None or len(X_train) == 0:
            RMSE_GAN_test.append(np.nan)
            continue

        index_train, index_test = predict_index(df, X_train, n_steps_in, n_steps_out)

        generator = make_generator_model(
            X_train.shape[1], y_test.shape[1], X_train.shape[2]
        )
        discriminator = make_discriminator_model()
        opt = {"lr": 0.0002, "epoch": n_epochs, "bs": 128}
        gan = GAN(generator, discriminator, opt)

        Predicted_price, Real_price, RMSPE = gan.train(X_train, y_train, yc_train, opt)
        RMSE_GAN_test.append(float(RMSPE))

        # Plotting (reduced): show mean curves
        try:
            rescaled_real_y = y_scaler.inverse_transform(y_test)
            rescaled_predicted_y = y_scaler.inverse_transform(Predicted_price)
            predict_result = pd.DataFrame(
                rescaled_predicted_y.mean(axis=1), columns=["predicted_mean"]
            )
            real_price = pd.DataFrame(
                rescaled_real_y.mean(axis=1), columns=["real_mean"]
            )
            row = j // n_cols
            col = j % n_cols
            axs[row, col].plot(
                real_price["real_mean"],
                "o-",
                markerfacecolor="none",
                markersize=1,
                label="real_speed",
            )
            axs[row, col].plot(
                predict_result["predicted_mean"],
                "^-",
                markerfacecolor="none",
                markersize=1,
                label="predicted_speed",
                color="r",
            )
            axs[row, col].set_xlabel("Distance")
            axs[row, col].set_ylabel("Speed")
            axs[row, col].set_ylim([0, 40])
            axs[row, col].set_title(f"T{j+1:02}:RMSE={round(RMSPE,2)}")
        except Exception:
            pass

    # save RMSE CSV
    csv_path = os.path.join(output_dir, "gan_rmse.csv")
    pd.DataFrame({"rmse": RMSE_GAN_test}).to_csv(csv_path, index=False)
    fig_path = os.path.join(output_dir, "gan_overview.png")
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(),
        loc="lower left",
        fancybox=True,
        framealpha=1,
        borderpad=0.3,
        fontsize="small",
    )
    plt.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)
    return csv_path, fig_path


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run GAN experiments from dataset")
    parser.add_argument("--dataset-file", "-i", required=True, help="CSV dataset path")
    parser.add_argument(
        "--output-dir",
        "-o",
        default=None,
        help="Output directory under CACA_OUTPUT_DIR",
    )
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()

    df = pd.read_csv(args.dataset_file)
    out_dir = args.output_dir
    if out_dir is None:
        out_dir = None
    run_gan_suite(df, output_dir=out_dir, n_epochs=args.epochs)


if __name__ == "__main__":
    main()
