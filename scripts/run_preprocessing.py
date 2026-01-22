"""Simple CLI to run preprocessing on a CSV and save the result.

This is a lightweight example showing how to use `src.caca.preprocessing`.
"""

import argparse
import pandas as pd
from src.caca.preprocessing import get_speed_data


def main():
    parser = argparse.ArgumentParser(description="Run preprocessing on CSV data")
    parser.add_argument("--input", "-i", required=True, help="Path to input CSV")
    parser.add_argument("--output", "-o", required=True, help="Path to output CSV")
    parser.add_argument("--coord2-min", type=float, default=1074)
    parser.add_argument("--coord2-max", type=float, default=1274)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    processed = get_speed_data(
        df, coord2_min=args.coord2_min, coord2_max=args.coord2_max
    )
    processed.to_csv(args.output, index=False)
    print(f"Wrote preprocessed data to {args.output}")


if __name__ == "__main__":
    main()
