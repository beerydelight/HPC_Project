"""
data/prepare_data.py
────────────────────
Downloads the NYC Taxi Trip Duration dataset from Kaggle and writes a
cleaned CSV (train_clean.csv) that the C executables read directly.

Requirements:
    pip install kaggle pandas

Kaggle API key must be in ~/.kaggle/kaggle.json
(or set KAGGLE_USERNAME / KAGGLE_KEY environment variables).

Usage:
    python3 data/prepare_data.py [--max_rows 200000]
"""

import argparse
import os
import pandas as pd


def download_kaggle():
    try:
        import kaggle  # noqa: F401
        os.system("kaggle competitions download -c nyc-taxi-trip-duration -p data/")
        import zipfile
        with zipfile.ZipFile("data/nyc-taxi-trip-duration.zip", "r") as z:
            z.extractall("data/")
        print("Downloaded and extracted dataset.")
    except Exception as e:
        print(f"Kaggle download failed: {e}")
        print("Please download train.csv manually from:")
        print("  https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data")
        print("and place it at data/train.csv")


def clean_and_save(input_path: str, output_path: str, max_rows=None):
    """
    Produce a simple CSV that the C parser can read with sscanf.
    Columns (no header quoting, plain comma-separated):
        pickup_datetime, passenger_count,
        pickup_longitude, pickup_latitude,
        dropoff_longitude, dropoff_latitude,
        trip_duration
    """
    print(f"Reading {input_path} …")
    df = pd.read_csv(input_path, nrows=max_rows)

    # Drop nulls
    df.dropna(inplace=True)

    # Select only the columns we need
    cols = [
        "pickup_datetime",
        "passenger_count",
        "pickup_longitude", "pickup_latitude",
        "dropoff_longitude", "dropoff_latitude",
        "trip_duration",
    ]
    df = df[cols]

    # Coarse outlier removal (fine-grained filtering happens in C)
    df = df[df["trip_duration"] > 0]
    df = df[df["passenger_count"] > 0]

    # Make sure datetime has no commas (it shouldn't, but just in case)
    df["pickup_datetime"] = df["pickup_datetime"].str.replace(",", " ")

    df.to_csv(output_path, index=False)
    print(f"Saved {len(df):,} rows → {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--input",    default="utils/data/train_clean.csv")
    parser.add_argument("--output",   default="utils/data/train_clean.csv")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)

    if args.download:
        download_kaggle()

    if os.path.exists(args.input):
        clean_and_save(args.input, args.output, args.max_rows)
    else:
        print(f"Input file not found: {args.input}")
        print("Run with --download or place train.csv manually.")
