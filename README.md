# Linear Regression + Parallel Normal Equation — NYC Taxi (T9)

**Team Z | Group 1 | Team Leader: Thamer Niati**

---

## Project Structure

```
linreg_project/
├── common.h                  # Timing, matrix alloc, haversine, stat helpers
├── linalg.h                  # LU decomposition + back-substitution (shared)
├── serial/
│   └── serial.c              # Standalone serial implementation
├── parallel/
│   └── parallel.c            # OpenMP parallel implementation
├── python_binding/
│   ├── linreg_module.c       # CPython C-extension (exposes C to Python)
│   └── setup.py              # Build script for the extension
├── data/
│   └── prepare_data.py       # Dataset download + cleaning script
├── pipeline.py               # Full Python pipeline (uses linreg extension)
└── README.md
```

---

## Dataset

NYC Taxi Trip Duration — Kaggle competition:  
https://www.kaggle.com/competitions/nyc-taxi-trip-duration/data

### Download & Prepare

```bash
# Option 1: Kaggle CLI (requires ~/.kaggle/kaggle.json)
python3 data/prepare_data.py --download

# Option 2: Manual
# 1. Download train.csv from the Kaggle page above
# 2. Place it at data/train.csv
# 3. Run:
python3 data/prepare_data.py
```

This creates `data/train_clean.csv` which is what the C executables consume.

---

## Compilation

### Serial

```bash
cd serial
gcc -O2 -std=c11 -Wall -o serial serial.c -lm
```

### Parallel (OpenMP)

```bash
cd parallel
gcc -O2 -std=c11 -fopenmp -Wall -o parallel parallel.c -lm
```

### Python CPython Extension

```bash
cd python_binding
python3 setup.py build_ext --inplace
```

---

## Running

### Serial

```bash
./serial/serial data/train_clean.csv
```

### Parallel (specify thread count as 2nd argument)

```bash
./parallel/parallel data/train_clean.csv 1
./parallel/parallel data/train_clean.csv 2
./parallel/parallel data/train_clean.csv 4
./parallel/parallel data/train_clean.csv 8
```

Or use the environment variable:

```bash
OMP_NUM_THREADS=4 ./parallel/parallel data/train_clean.csv
```

### Full Python Pipeline (serial + parallel sweep + speedup table + plot)

```bash
# Build the extension first (one-time)
cd python_binding && python3 setup.py build_ext --inplace && cd ..

# Run the full experiment
python3 pipeline.py --csv data/train_clean.csv --plot

# Quick test with fewer rows
python3 pipeline.py --csv data/train_clean.csv --max_rows 50000 --plot
```

---

## What is Parallelised

| Step | Serial | Parallel |
|---|---|---|
| CSV loading | ✅ (I/O bound) | serial (unchanged) |
| Feature engineering | loop | `#pragma omp parallel for` |
| Normalisation (mean/std) | loop | thread-local + reduction |
| **XᵀX + Xᵀy** | **loop** | **thread-local accumulators + reduction** |
| LU decomposition | sequential | sequential (data dependency) |
| Prediction | loop | `#pragma omp parallel for` |

The **XᵀX computation** is the O(N · p²) bottleneck and the primary parallelisation target as required by the assignment specification.

---

## Features Engineered (from scratch)

| Feature | Description |
|---|---|
| bias | constant 1 |
| dist_km | Haversine distance (pickup → dropoff) |
| passengers | raw passenger count |
| hour | hour of day extracted from datetime string |
| dow | day of week (Tomohiko Sakamoto's algorithm) |
| Δlat | dropoff_lat − pickup_lat |
| Δlon | dropoff_lon − pickup_lon |

Target: **log(trip_duration)** (log-transform reduces skew)

---

## Expected Output (parallel, 4 threads)

```
Segment                                    Time (s)
----------------------------------------  ------------
1. CSV load (serial)                         1.823451
2. Feature engineering (parallel)            0.412300
3. Normalisation (parallel)                  0.089100
4. XtX + Xty (parallel)                      0.231500   ← speedup here
5. LU solve (serial)                         0.000012
6. Prediction + metrics (parallel)           0.045200
TOTAL                                        2.601563
```

---

## Bonus (optional +15%)

A CUDA implementation can be placed in `bonus/` following the same structure.
The GPU target is the XᵀX matrix multiply using `cublasDgemm`.
