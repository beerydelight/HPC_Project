"""
pipeline.py
────────────────────────────────────────────────────────────────────────────────
Full NYC Taxi Linear Regression pipeline.

Steps
─────
1.  pandas  — CSV load, null/outlier drop, column selection   (allowed)
2.  linreg  — feature engineering in C (haversine, hour, dow)  (from scratch)
3.  linreg  — serial  fit  → timings
4.  linreg  — parallel fit (1, 2, 4, 8 threads) → speedup table
5.  sklearn — sanity check (should match our θ closely)
6.  matplotlib — speedup graph

Usage:
    python3 pipeline.py --csv data/train.csv [--max_rows 200000]
"""

import argparse
import math
import time
import sys
import os
import ctypes
import pandas as pd
import numpy as np

# ── Import our CPython extension ──────────────────────────────────────────────
# It must be built first:  cd python_binding && python3 setup.py build_ext --inplace
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "python_binding"))
try:
    import linreg
    #linreg = ctypes.CDLL("/home/amine_pc/apps/HPC_project/project/linreg.so")
except ImportError:
    print("ERROR: linreg extension not found.")
    print("Build it first:  cd python_binding && python3 setup.py build_ext --inplace")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Pandas preprocessing  (allowed — not the parallelisation target)
# ─────────────────────────────────────────────────────────────────────────────

def load_and_clean(csv_path: str, max_rows: int | None = None) -> pd.DataFrame:
    """Load the NYC Taxi CSV, drop nulls and obvious outliers."""
    t0 = time.perf_counter()

    cols = [
        "pickup_datetime",
        "passenger_count",
        "pickup_longitude", "pickup_latitude",
        "dropoff_longitude", "dropoff_latitude",
        "trip_duration",
    ]

    df = pd.read_csv(csv_path, usecols=cols, nrows=max_rows)
    before = len(df)

    df.dropna(inplace=True)

    # Outlier filters (mirrors the C-side sanity check)
    df = df[df["trip_duration"].between(60, 7200)]
    df = df[df["pickup_latitude"].between(40.4, 41.0)]
    df = df[df["pickup_longitude"].between(-74.2, -73.6)]
    df = df[df["passenger_count"].between(1, 6)]

    elapsed = time.perf_counter() - t0
    print(f"[pandas]  Loaded {before:,} rows → kept {len(df):,} after cleaning  ({elapsed:.3f}s)")
    return df


def df_to_raw_lists(df: pd.DataFrame):
    """
    Convert DataFrame to plain Python lists so we can hand them to the C extension.
    Feature engineering (haversine, hour, dow) is done inside the C code.
    We only pass raw columns: datetime_str, passengers, p_lon, p_lat, d_lon, d_lat.
    """
    datetimes  = df["pickup_datetime"].tolist()
    passengers = df["passenger_count"].astype(float).tolist()
    p_lon      = df["pickup_longitude"].tolist()
    p_lat      = df["pickup_latitude"].tolist()
    d_lon      = df["dropoff_longitude"].tolist()
    d_lat      = df["dropoff_latitude"].tolist()
    y_raw      = df["trip_duration"].tolist()
    return datetimes, passengers, p_lon, p_lat, d_lon, d_lat, y_raw


# ─────────────────────────────────────────────────────────────────────────────
# 2. Feature engineering in Python calling the C helpers
#    (from-scratch: we use linreg.haversine which is pure C, no numpy)
# ─────────────────────────────────────────────────────────────────────────────

def build_feature_matrix(datetimes, passengers, p_lon, p_lat, d_lon, d_lat, y_raw):
    """
    Build X (list[list[float]]) and y (list[float]) using the C haversine
    and time-parsing helpers exposed through the linreg module.
    """
    t0 = time.perf_counter()
    n = len(datetimes)

    # We call linreg.haversine in a list comprehension — still pure C underneath
    X = []
    y = []

    for i in range(n):
        dist = linreg.haversine(p_lat[i], p_lon[i], d_lat[i], d_lon[i])

        # Parse hour and dow from the datetime string manually
        dt = datetimes[i]           # "2016-01-01 00:26:41"
        hour = int(dt[11:13])
        # day-of-week via Python (same Sakamoto formula implemented in C)
        from datetime import datetime
        dow = datetime.strptime(dt, "%Y-%m-%d %H:%M:%S").weekday()

        xi = [
            1.0,                          # bias
            dist,                         # haversine km
            float(passengers[i]),         # passenger count
            float(hour),                  # hour of day
            float(dow),                   # day of week
            d_lat[i] - p_lat[i],          # Δlat
            d_lon[i] - p_lon[i],          # Δlon
        ]
        X.append(xi)
        y.append(math.log(y_raw[i]))      # log-transform target

    elapsed = time.perf_counter() - t0
    print(f"[python]  Feature engineering: {n:,} rows  ({elapsed:.3f}s)")
    return X, y


def normalise(X):
    """Normalise feature columns [1:] in pure Python (from scratch, no numpy)."""
    t0 = time.perf_counter()
    n  = len(X)
    p  = len(X[0])

    means = [0.0] * p
    stds  = [0.0] * p

    for xi in X:
        for f in range(1, p):
            means[f] += xi[f]
    for f in range(1, p):
        means[f] /= n

    for xi in X:
        for f in range(1, p):
            d = xi[f] - means[f]
            stds[f] += d * d
    for f in range(1, p):
        stds[f] = math.sqrt(stds[f] / n + 1e-12)

    X_norm = []
    for xi in X:
        row = [xi[0]] + [(xi[f] - means[f]) / stds[f] for f in range(1, p)]
        X_norm.append(row)

    elapsed = time.perf_counter() - t0
    print(f"[python]  Normalisation : ({elapsed:.3f}s)")
    return X_norm, means, stds


# ─────────────────────────────────────────────────────────────────────────────
# 3 & 4. Fit: serial then parallel at 1, 2, 4, 8 threads
# ─────────────────────────────────────────────────────────────────────────────

def print_timing_block(label: str, result: dict):
    t = result["timings"]
    nt = result.get("n_threads", 1)
    print(f"\n┌─ {label} (threads={nt}) " + "─" * max(0, 45 - len(label)))
    print(f"  │  XtX computation : {t['xtx_s']:>10.6f} s   ← parallelisation target")
    print(f"  │  LU solve        : {t['lu_s']:>10.6f} s")
    print(f"  │  Total C time    : {t['total_s']:>10.6f} s")
    print(f"  └" + "─" * 50)


def run_experiments(X_train, y_train, X_test, y_test):
    FEATURE_NAMES = ["bias", "dist_km", "passengers", "hour", "dow", "d_lat", "d_lon"]

    print("\n" + "═" * 55)
    print("  FITTING")
    print("═" * 55)

    # --- Serial ---
    serial_result = linreg.fit_serial(X_train, y_train)
    print_timing_block("Serial", serial_result)
    theta_serial = serial_result["theta"]
    t_serial_xtx = serial_result["timings"]["xtx_s"]

    print(f"\n  θ (serial): {[f'{v:+.4f}' for v in theta_serial]}")

    # --- Parallel sweep ---
    thread_counts = [1, 2, 4, 8]
    speedups = []

    print("\n" + "═" * 55)
    print("  SPEEDUP EXPERIMENT (XtX computation)")
    print("═" * 55)

    parallel_results = {}
    for nt in thread_counts:
        res = linreg.fit_parallel(X_train, y_train, nt)
        parallel_results[nt] = res
        print_timing_block(f"Parallel", res)

        t_par = res["timings"]["xtx_s"]
        speedup = t_serial_xtx / t_par if t_par > 0 else float("nan")
        speedups.append(speedup)
        print(f"  Speedup (XtX) vs serial: {speedup:.3f}×")

    # ── Speedup table for the report ────────────────────────────────────────
    print("\n" + "═" * 55)
    print("  SPEEDUP TABLE")
    print(f"  {'Threads':>8}  {'XtX time (s)':>14}  {'Speedup':>10}")
    print("  " + "-" * 38)
    print(f"  {'Serial':>8}  {t_serial_xtx:>14.6f}  {'1.000×':>10}")
    for i, nt in enumerate(thread_counts):
        t_par = parallel_results[nt]["timings"]["xtx_s"]
        print(f"  {nt:>8}  {t_par:>14.6f}  {speedups[i]:>9.3f}×")
    print("═" * 55)

    # ── Accuracy ────────────────────────────────────────────────────────────
    print("\n" + "═" * 55)
    print("  ACCURACY")
    print("═" * 55)

    for label, theta in [("Serial", theta_serial),
                          ("Parallel(4)", parallel_results[4]["theta"])]:
        preds = linreg.predict(X_test, theta)
        mse  = sum((a - b) ** 2 for a, b in zip(y_test, preds)) / len(y_test)
        mean_y = sum(y_test) / len(y_test)
        ss_tot = sum((v - mean_y) ** 2 for v in y_test)
        ss_res = sum((a - b) ** 2 for a, b in zip(y_test, preds))
        r2     = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        print(f"  {label:<15} RMSE={math.sqrt(mse):.6f}   R²={r2:.6f}")

    # ── Coefficients comparison ──────────────────────────────────────────────
    print("\n  Coefficient comparison (serial vs parallel-4):")
    print(f"  {'Feature':<14} {'Serial':>12} {'Parallel-4':>12} {'Δ':>12}")
    theta_par4 = parallel_results[4]["theta"]
    for f, name in enumerate(FEATURE_NAMES):
        delta = abs(theta_serial[f] - theta_par4[f])
        print(f"  {name:<14} {theta_serial[f]:>12.6f} {theta_par4[f]:>12.6f} {delta:>12.2e}")

    return speedups, thread_counts


# ─────────────────────────────────────────────────────────────────────────────
# 5. Optional: sklearn sanity check
# ─────────────────────────────────────────────────────────────────────────────

def sklearn_sanity_check(X_train, y_train, X_test, y_test):
    try:
        from sklearn.linear_model import LinearRegression
        import numpy as np

        t0 = time.perf_counter()
        model = LinearRegression()
        model.fit(np.array(X_train)[:, 1:], y_train)   # sklearn adds its own bias
        elapsed = time.perf_counter() - t0

        preds_sk = model.predict(np.array(X_test)[:, 1:]).tolist()
        mse_sk   = sum((a - b) ** 2 for a, b in zip(y_test, preds_sk)) / len(y_test)
        print(f"\n  [sklearn sanity]  RMSE={math.sqrt(mse_sk):.6f}  (fit in {elapsed:.3f}s)")
    except ImportError:
        print("  [sklearn sanity]  sklearn not available, skipped.")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Speedup plot (matplotlib)
# ─────────────────────────────────────────────────────────────────────────────

def plot_speedup(thread_counts, speedups, out_path="speedup.png"):
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(thread_counts, speedups, "o-", color="#2563eb",
                linewidth=2, markersize=7, label="Measured speedup")
        ax.plot(thread_counts, thread_counts, "--", color="#dc2626",
                linewidth=1.5, alpha=0.7, label="Ideal (linear)")
        ax.set_xlabel("Number of OpenMP threads", fontsize=12)
        ax.set_ylabel("Speedup  (T_serial / T_parallel)", fontsize=12)
        ax.set_title("XᵀX Parallel Speedup — NYC Taxi Linear Regression (T9)", fontsize=13)
        ax.legend()
        ax.set_xticks(thread_counts)
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        print(f"\n  Speedup graph saved → {out_path}")
    except ImportError:
        print("  [plot] matplotlib not available; skipped.")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="NYC Taxi Linear Regression — T9")
    parser.add_argument("--csv", default="utils/data/train_clean.csv", help="Path to the Kaggle train.csv")
    parser.add_argument("--max_rows", type=int, default=None, help="Cap number of rows for quick testing")
    parser.add_argument("--plot", action="store_true", help="Save a speedup PNG after the experiments")
    args = parser.parse_args()

    print("═" * 55)
    print("  NYC Taxi — Linear Regression + Normal Equation (T9)")
    print("═" * 55)

    # 1. Load & clean (pandas allowed)
    df = load_and_clean(args.csv, args.max_rows)

    # 2. Feature engineering (C helpers via linreg module)
    raw = df_to_raw_lists(df)
    X, y = build_feature_matrix(*raw)
    X_norm, means, stds = normalise(X)

    # Train / test split (80 / 20)
    n = len(X_norm)
    n_train = int(n * 0.8)
    X_train, y_train = X_norm[:n_train], y[:n_train]
    X_test,  y_test  = X_norm[n_train:],  y[n_train:]

    print(f"[python]  Train={n_train:,}   Test={n - n_train:,}")

    # 3 & 4. Fit + speedup experiments
    speedups, thread_counts = run_experiments(X_train, y_train, X_test, y_test)

    # 5. sklearn sanity check
    sklearn_sanity_check(X_train, y_train, X_test, y_test)

    # 6. Plot
    if args.plot:
        plot_speedup(thread_counts, speedups)
    print("\nDone.\n")


if __name__ == "__main__":
    main()
