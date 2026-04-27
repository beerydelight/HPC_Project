/**
 * serial/serial.c  (v2 — chunked streaming)
 * ─────────────────────────────────────────────────────────────────────────────
 * Serial Linear Regression via the Normal Equation — NYC Taxi (T9).
 *
 * Two-pass streaming algorithm — never allocates a buffer for all rows:
 *   Pass 0  Count valid rows (needed for train/test split)
 *   Pass 1  Welford online algorithm → mean and std per feature
 *   Pass 2  Normalise on-the-fly, accumulate XᵀX/Xᵀy in CHUNK_SIZE batches,
 *           store test rows in a single small buffer
 *
 * CSV format (pandas-cleaned):
 *   pickup_datetime, vendor_id, passenger_count,
 *   pickup_longitude, pickup_latitude,
 *   dropoff_longitude, dropoff_latitude,
 *   trip_duration
 *
 * Features (p = 6):
 *   [0] bias=1   [1] haversine_km   [2] passenger_count
 *   [3] hour     [4] day_of_week    [5] vendor_id
 *
 * Target: log(trip_duration)
 *
 * Compile:
 *   gcc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -o serial serial.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "../../common.h"
#include "../../linalg.h"

#define NUM_FEATURES  6
#define MAX_LINE      256
#define CHUNK_SIZE    8192
#define TRAIN_RATIO   0.8

static double g_mean[NUM_FEATURES];
static double g_std [NUM_FEATURES];

/* ── Parse one CSV line ───────────────────────────────────────────────────── */
static int parse_line(const char *line, char dt[32], int *vendor, int *pax, double *plon, double *plat,
                      double *dlon, double *dlat, double *dur) {
    
    
    if (sscanf(line, "%31[^,],%d,%d,%lf,%lf,%lf,%lf,%lf", dt, vendor, pax, plon, plat, dlon, dlat, dur) != 8)
        return 0;
    if (*dur  <  60   || *dur  > 7200)  return 0;
    if (*plat < 40.4  || *plat > 41.0)  return 0;
    if (*plon < -74.2 || *plon > -73.6) return 0;
    if (*pax  <  1    || *pax  >  6)    return 0;
    return 1;
}

/* ── Build feature vector (from scratch) ─────────────────────────────────── */
static void build_xi(double *xi, const char *dt, int vendor, int pax,
                     double plon, double plat, double dlon, double dlat) {
    xi[0] = 1.0;
    xi[1] = haversine(plat, plon, dlat, dlon);
    xi[2] = (double)pax;
    xi[3] = (double)parse_hour(dt);
    xi[4] = (double)parse_day_of_week(dt);
    xi[5] = (double)vendor;
}

/* ── Pass 0: count valid rows ─────────────────────────────────────────────── */
static long count_valid_rows(const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    char line[MAX_LINE];
    fgets(line, sizeof(line), fp);
    long n = 0;
    char dt[32]; int vendor, pax;
    double plon, plat, dlon, dlat, dur;
    while (fgets(line, sizeof(line), fp))
        if (parse_line(line, dt, &vendor, &pax, &plon, &plat, &dlon, &dlat, &dur))
            n++;
    fclose(fp);
    return n;
}

/* ── Pass 1: Welford online mean/std — O(1) memory ───────────────────────── */
static void pass1_stats(const char *path, TimingLog *tlog) {
    double t0 = now_seconds();
    FILE *fp = fopen(path, "r");
    char line[MAX_LINE];
    fgets(line, sizeof(line), fp);

    double M[NUM_FEATURES] = {0};
    double S[NUM_FEATURES] = {0};
    long count = 0;
    char dt[32]; int vendor, pax;
    double plon, plat, dlon, dlat, dur, xi[NUM_FEATURES];

    while (fgets(line, sizeof(line), fp)) {
        if (!parse_line(line, dt, &vendor, &pax, &plon, &plat, &dlon, &dlat, &dur))
            continue;
        build_xi(xi, dt, vendor, pax, plon, plat, dlon, dlat);
        count++;
        for (int f = 1; f < NUM_FEATURES; f++) {
            double delta = xi[f] - M[f];
            M[f] += delta / count;
            S[f] += delta * (xi[f] - M[f]);
        }
    }
    fclose(fp);

    g_mean[0] = 0.0; g_std[0] = 1.0;
    for (int f = 1; f < NUM_FEATURES; f++) {
        g_mean[f] = M[f];
        g_std[f]  = (count > 1) ? sqrt(S[f] / count + 1e-12) : 1.0;
    }
    timing_add(tlog, "1. Pass-1 Welford stats", now_seconds() - t0);
}

/* ── Pass 2: stream → normalise → accumulate XᵀX/Xᵀy ────────────────────── */
static void pass2_accumulate(const char *path, long n_total, long n_train,
                              double *XtX, double *Xty,
                              double **X_test_out, double **y_test_out,
                              long *n_test_out, TimingLog *tlog) {
    double t0 = now_seconds();
    int p = NUM_FEATURES;
    long n_test = n_total - n_train;

    /* Only the test set needs persistent storage (~20% of data) */
    double *X_test = (double *)malloc((size_t)n_test * p * sizeof(double));
    double *y_test = (double *)malloc((size_t)n_test     * sizeof(double));
    if (!X_test || !y_test) { fprintf(stderr, "OOM for test buffer\n"); exit(1); }

    memset(XtX, 0, (size_t)p * p * sizeof(double));
    memset(Xty, 0, (size_t)p     * sizeof(double));

    /* Reusable chunk buffers — CHUNK_SIZE rows max at any time */
    double *cx = (double *)malloc((size_t)CHUNK_SIZE * p * sizeof(double));
    double *cy = (double *)malloc((size_t)CHUNK_SIZE     * sizeof(double));

    FILE *fp = fopen(path, "r");
    char line[MAX_LINE];
    fgets(line, sizeof(line), fp);

    long row_idx = 0, test_idx = 0;
    int  chunk_n = 0;
    char dt[32]; int vendor, pax;
    double plon, plat, dlon, dlat, dur;

    /* Helper: flush a completed chunk into XᵀX or test buffer */
    #define FLUSH_CHUNK() do {                                              \
        for (int _i = 0; _i < chunk_n; _i++) {                             \
            long _g = row_idx - chunk_n + _i;                               \
            if (_g < n_train) {                                             \
                const double *_x = &cx[(size_t)_i * p];                    \
                for (int _r = 0; _r < p; _r++) {                           \
                    for (int _c = _r; _c < p; _c++)                        \
                        XtX[_r*p+_c] += _x[_r] * _x[_c];                  \
                    Xty[_r] += _x[_r] * cy[_i];                            \
                }                                                           \
            } else {                                                        \
                memcpy(&X_test[(size_t)test_idx*p], &cx[(size_t)_i*p],     \
                       p * sizeof(double));                                 \
                y_test[test_idx++] = cy[_i];                               \
            }                                                               \
        }                                                                   \
        chunk_n = 0;                                                        \
    } while(0)

    while (fgets(line, sizeof(line), fp)) {
        if (!parse_line(line, dt, &vendor, &pax, &plon, &plat, &dlon, &dlat, &dur))
            continue;

        double *xi = &cx[(size_t)chunk_n * p];
        build_xi(xi, dt, vendor, pax, plon, plat, dlon, dlat);
        for (int f = 1; f < p; f++)
            xi[f] = (xi[f] - g_mean[f]) / g_std[f];
        cy[chunk_n] = log(dur);
        chunk_n++;
        row_idx++;

        if (chunk_n == CHUNK_SIZE) FLUSH_CHUNK();
    }
    FLUSH_CHUNK();   /* remaining rows */
    #undef FLUSH_CHUNK

    /* Mirror lower triangle */
    for (int r = 0; r < p; r++)
        for (int c = r + 1; c < p; c++)
            XtX[c*p+r] = XtX[r*p+c];

    fclose(fp);
    free(cx); free(cy);
    *X_test_out = X_test; *y_test_out = y_test; *n_test_out = test_idx;
    timing_add(tlog, "2. Pass-2 XtX+Xty (serial)", now_seconds() - t0);
    printf("  Train rows: %ld   Test rows: %ld\n", n_train, test_idx);
}

/* ── Solve + evaluate ─────────────────────────────────────────────────────── */
static void solve_and_evaluate(const double *XtX, const double *Xty,
                                const double *X_test, const double *y_test,
                                long n_test, int p, TimingLog *tlog) {
    double t0 = now_seconds();
    double *theta = (double *)malloc(p * sizeof(double));
    if (solve_normal_equation(XtX, Xty, theta, p) != 0) {
        fprintf(stderr, "Singular matrix!\n"); free(theta); return;
    }
    timing_add(tlog, "3. LU solve", now_seconds() - t0);

    t0 = now_seconds();
    double *y_pred = (double *)malloc((size_t)n_test * sizeof(double));
    for (long i = 0; i < n_test; i++) {
        double v = 0.0;
        for (int f = 0; f < p; f++)
            v += X_test[(size_t)i * p + f] * theta[f];
        y_pred[i] = v;
    }
    double mse = compute_mse(y_test, y_pred, (int)n_test);
    double r2  = compute_r2 (y_test, y_pred, (int)n_test);
    timing_add(tlog, "4. Prediction + metrics", now_seconds() - t0);

    printf("\n  RMSE (log-s): %.6f   R²: %.6f\n\n", sqrt(mse), r2);

    const char *names[] = {"bias","dist_km","passengers","hour","dow","vendor"};
    for (int f = 0; f < p; f++)
        printf("    %-12s = %+.6f\n", names[f], theta[f]);

    free(y_pred); free(theta);
}

/* ── main ─────────────────────────────────────────────────────────────────── */
int main(int argc, char *argv[]) {
    const char *csv = (argc > 1) ? argv[1] : "../data/train_clean.csv";

    printf("═══════════════════════════════════════════════════════\n");
    printf("  Serial Linear Regression — NYC Taxi (T9)\n");
    printf("  Chunk size : %d rows (%.1f KB)\n", CHUNK_SIZE, CHUNK_SIZE * NUM_FEATURES * 8.0 / 1024.0);
    printf("═══════════════════════════════════════════════════════\n\n");

    TimingLog tlog = {0};
    double t_total = now_seconds();

    /* Pass 0 */
    double t0 = now_seconds();
    printf("Pass 0: counting valid rows ...\n");

    long n_total = count_valid_rows(csv);
    if (n_total <= 0) { 
        fprintf(stderr, "No rows found in %s\n", csv); 
        return 1; 
    }
    
    long n_train = (long)(n_total * TRAIN_RATIO);
    timing_add(&tlog, "0. Row count pass", now_seconds() - t0);
    
    printf("  Total: %ld   Train: %ld   Test: %ld\n\n", n_total, n_train, n_total - n_train);

    /* Pass 1 */
    printf("Pass 1: computing feature statistics ...\n");
    pass1_stats(csv, &tlog);
    printf("  mean: ");
    for (int f = 0; f < NUM_FEATURES; f++) printf("%.3f ", g_mean[f]);
    
    printf("\n  std : ");
    
    for (int f = 0; f < NUM_FEATURES; f++) printf("%.3f ", g_std[f]);
    printf("\n\n");

    /* Pass 2 */
    int p = NUM_FEATURES;
    double *XtX = (double *)calloc((size_t)p * p, sizeof(double));
    double *Xty = (double *)calloc((size_t)p,     sizeof(double));
    double *X_test = NULL, *y_test = NULL;
    long    n_test  = 0;

    printf("Pass 2: accumulating XᵀX / Xᵀy ...\n");
    pass2_accumulate(csv, n_total, n_train, XtX, Xty, &X_test, &y_test, &n_test, &tlog);

    /* Solve */
    solve_and_evaluate(XtX, Xty, X_test, y_test, n_test, p, &tlog);

    timing_add(&tlog, "TOTAL", now_seconds() - t_total);
    timing_print(&tlog);

    free(XtX); free(Xty); free(X_test); free(y_test);
    return 0;
}