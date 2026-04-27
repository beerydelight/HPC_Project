/**
 * parallel/parallel.c
 * ─────────────────────────────────────────────────────────────────────────────
 * Parallel Linear Regression via the Normal Equation — OpenMP version.
 * Topic T9: NYC Taxi Trip Duration
 *
 * What is parallelised (as required by the assignment):
 *   ① Feature engineering   — haversine + time encoding across all rows
 *   ② Normalisation         — mean/std reduction + application
 *   ③ XᵀX and Xᵀy          — the O(N·p²) bottleneck, thread-local accumulators
 *                              then a final reduction (avoids false sharing)
 *   ④ Prediction loop
 *
 * What stays serial (sequential by nature):
 *   — CSV loading (I/O bound, single file descriptor)
 *   — LU decomposition (data dependency chain)
 *
 * Compile:
 *   gcc -O2 -std=c11 -fopenmp -Wall -o parallel parallel.c -lm
 * Run with N threads:
 *   OMP_NUM_THREADS=4 ./parallel data/train_clean.csv
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#include "../common.h"
#include "../linalg.h"

/* ─── Dataset config (mirrors serial) ────────────────────────────────────── */

#define MAX_ROWS      1500000
#define NUM_FEATURES  7
#define MAX_LINE      512
#define TRAIN_RATIO   0.8

typedef struct {
    char   datetime[32];
    int    passengers;
    double pickup_lon, pickup_lat;
    double dropoff_lon, dropoff_lat;
    double duration;
} Row;

static Row    *g_rows = NULL;
static int     g_n    = 0;
static double *g_X    = NULL;
static double *g_y    = NULL;
static double  g_feat_mean[NUM_FEATURES];
static double  g_feat_std [NUM_FEATURES];

/* ─── 1. CSV loading (serial — I/O bound) ────────────────────────────────── */

static int load_csv(const char *path, TimingLog *tlog) {
    double t0 = now_seconds();

    FILE *fp = fopen(path, "r");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", path); return -1; }

    g_rows = (Row *)malloc(MAX_ROWS * sizeof(Row));
    if (!g_rows) { fclose(fp); return -1; }

    char line[MAX_LINE];
    fgets(line, sizeof(line), fp);

    g_n = 0;
    while (fgets(line, sizeof(line), fp) && g_n < MAX_ROWS) {
        Row *r = &g_rows[g_n];
        int  pass;
        double plon, plat, dlon, dlat, dur;

        if (sscanf(line, "%31[^,],%d,%lf,%lf,%lf,%lf,%lf", r->datetime, &pass, &plon, &plat, &dlon, &dlat, &dur) != 7)
            continue;
        if (dur < 60 || dur > 7200) continue;
        if (plat < 40.4 || plat > 41.0) continue;
        if (plon < -74.2 || plon > -73.6) continue;
        r->passengers  = pass;
        r->pickup_lon  = plon;  r->pickup_lat  = plat;
        r->dropoff_lon = dlon;  r->dropoff_lat = dlat;
        r->duration    = log(dur);
        g_n++;
    }
    fclose(fp);

    timing_add(tlog, "1. CSV load (serial)", now_seconds() - t0);
    
    printf("Loaded %d valid rows.\n", g_n);
    return 0;
}

/* ─── 2. Parallel feature engineering ────────────────────────────────────── */
/*
 * Each thread processes its own contiguous chunk of rows independently.
 * No synchronisation needed — writes go to non-overlapping memory regions.
 */

static void build_features_parallel(TimingLog *tlog) {
    double t0 = now_seconds();

    g_X = (double *)malloc((size_t)g_n * NUM_FEATURES * sizeof(double));
    g_y = (double *)malloc((size_t)g_n               * sizeof(double));

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < g_n; i++) {
        const Row *r = &g_rows[i];
        double *xi   = &g_X[(size_t)i * NUM_FEATURES];

        xi[0] = 1.0;
        xi[1] = haversine(r->pickup_lat,  r->pickup_lon,
                          r->dropoff_lat, r->dropoff_lon);
        xi[2] = (double)r->passengers;
        xi[3] = (double)parse_hour(r->datetime);
        xi[4] = (double)parse_day_of_week(r->datetime);
        xi[5] = r->dropoff_lat - r->pickup_lat;
        xi[6] = r->dropoff_lon - r->pickup_lon;

        g_y[i] = r->duration;
    }

    timing_add(tlog, "2. Feature engineering (parallel)", now_seconds() - t0);
}

/* ─── 3. Parallel normalisation ──────────────────────────────────────────── */
/*
 * Two-pass approach:
 *   Pass 1 — parallel reduction to compute per-feature sum (→ mean)
 *   Pass 1b— parallel reduction to compute variance  (→ std)
 *   Pass 2 — parallel application of (x - mean) / std
 */

static void normalise_parallel(TimingLog *tlog) {
    double t0 = now_seconds();
    int p = NUM_FEATURES;

    /* --- mean ------------------------------------------------------------ */
    double global_sum[NUM_FEATURES] = {0};

    #pragma omp parallel
    {
        double local_sum[NUM_FEATURES] = {0};

        #pragma omp for schedule(static) nowait
        for (int i = 0; i < g_n; i++)
            for (int f = 1; f < p; f++)
                local_sum[f] += g_X[(size_t)i * p + f];

        #pragma omp critical
        for (int f = 1; f < p; f++)
            global_sum[f] += local_sum[f];
    }

    for (int f = 1; f < p; f++) g_feat_mean[f] = global_sum[f] / g_n;
    g_feat_mean[0] = 0.0; g_feat_std[0] = 1.0;

    /* --- std ------------------------------------------------------------- */
    double global_var[NUM_FEATURES] = {0};

    #pragma omp parallel
    {
        double local_var[NUM_FEATURES] = {0};

        #pragma omp for schedule(static) nowait
        for (int i = 0; i < g_n; i++)
            for (int f = 1; f < p; f++) {
                double d = g_X[(size_t)i * p + f] - g_feat_mean[f];
                local_var[f] += d * d;
            }

        #pragma omp critical
        for (int f = 1; f < p; f++)
            global_var[f] += local_var[f];
    }

    for (int f = 1; f < p; f++)
        g_feat_std[f] = sqrt(global_var[f] / g_n + 1e-12);

    /* --- apply ----------------------------------------------------------- */
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < g_n; i++)
        for (int f = 1; f < p; f++)
            g_X[(size_t)i * p + f] =
                (g_X[(size_t)i * p + f] - g_feat_mean[f]) / g_feat_std[f];

    timing_add(tlog, "3. Normalisation (parallel)", now_seconds() - t0);
}

/* ─── 4. Parallel XᵀX and Xᵀy ──────────────────────────────────────────── */
/*
 * Strategy: thread-local accumulator arrays avoid false sharing and race
 * conditions on the shared XtX matrix. Each thread accumulates into its own
 * local_XtX[p×p] and local_Xty[p], then a single serial reduction merges them.
 *
 * This is the core parallelisation target of the assignment.
 */

static void compute_XtX_Xty_parallel(const double *X, const double *y,
                                       int n, int p,
                                       double *XtX, double *Xty,
                                       TimingLog *tlog) {
    double t0 = now_seconds();

    memset(XtX, 0, (size_t)p * p * sizeof(double));
    memset(Xty, 0, (size_t)p     * sizeof(double));

    int n_threads;
    #pragma omp parallel
    { n_threads = omp_get_num_threads(); }

    /* allocate per-thread accumulators */
    double **local_XtX = (double **)malloc(n_threads * sizeof(double *));
    double **local_Xty = (double **)malloc(n_threads * sizeof(double *));
    for (int t = 0; t < n_threads; t++) {
        local_XtX[t] = (double *)calloc((size_t)p * p, sizeof(double));
        local_Xty[t] = (double *)calloc((size_t)p,     sizeof(double));
    }

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        double *lXtX = local_XtX[tid];
        double *lXty = local_Xty[tid];

        #pragma omp for schedule(static)
        for (int i = 0; i < n; i++) {
            const double *xi = &X[(size_t)i * p];
            for (int r = 0; r < p; r++) {
                for (int c = r; c < p; c++)   /* upper triangle only */
                    lXtX[r * p + c] += xi[r] * xi[c];
                lXty[r] += xi[r] * y[i];
            }
        }
    } /* implicit barrier — all threads done before reduction */

    /* --- serial reduction (p is small, ~7 features) ─────────────────────── */
    for (int t = 0; t < n_threads; t++) {
        for (int r = 0; r < p; r++) {
            for (int c = r; c < p; c++)
                XtX[r * p + c] += local_XtX[t][r * p + c];
            Xty[r] += local_Xty[t][r];
        }
        free(local_XtX[t]);
        free(local_Xty[t]);
    }
    free(local_XtX);
    free(local_Xty);

    /* mirror lower triangle */
    for (int r = 0; r < p; r++)
        for (int c = r + 1; c < p; c++)
            XtX[c * p + r] = XtX[r * p + c];

    timing_add(tlog, "4. XtX + Xty (parallel)", now_seconds() - t0);
}

/* ─── 5 & 6. Solve + parallel prediction ────────────────────────────────── */

static void solve_and_evaluate(const double *XtX, const double *Xty,
                                int n_train, int n_test, int p,
                                TimingLog *tlog) {
    double t0 = now_seconds();

    double *theta = (double *)malloc(p * sizeof(double));
    int rc = solve_normal_equation(XtX, Xty, theta, p);
    if (rc != 0) { fprintf(stderr, "Singular matrix!\n"); free(theta); return; }

    timing_add(tlog, "5. LU solve (serial)", now_seconds() - t0);

    t0 = now_seconds();
    double *y_pred = (double *)malloc(n_test * sizeof(double));
    const double *X_test = &g_X[(size_t)n_train * p];
    const double *y_test = &g_y[n_train];

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_test; i++) {
        double v = 0.0;
        for (int f = 0; f < p; f++)
            v += X_test[(size_t)i * p + f] * theta[f];
        y_pred[i] = v;
    }

    double mse = compute_mse(y_test, y_pred, n_test);
    double r2  = compute_r2 (y_test, y_pred, n_test);
    timing_add(tlog, "6. Prediction + metrics (parallel)", now_seconds() - t0);

    printf("  RMSE (log-seconds): %.6f\n", sqrt(mse));
    printf("  R²                : %.6f\n", r2);

    printf("\n  Learned coefficients:\n");
    const char *names[] = {"bias","dist_km","passengers","hour","dow","d_lat","d_lon"};
    for (int f = 0; f < p; f++)
        printf("    %-12s = %+.6f\n", names[f], theta[f]);

    free(y_pred);
    free(theta);
}

/* ─── main ───────────────────────────────────────────────────────────────── */

int main(int argc, char *argv[]) {
    const char *csv_path = (argc > 1) ? argv[1] : "data/train_clean.csv";
    int n_threads_requested = (argc > 2) ? atoi(argv[2]) : 0;
    if (n_threads_requested > 0) omp_set_num_threads(n_threads_requested);

    int actual_threads;
    #pragma omp parallel
    { actual_threads = omp_get_num_threads(); }

    printf("═══════════════════════════════════════════════════\n");
    printf("  Parallel Linear Regression — NYC Taxi (T9)\n");
    printf("  Threads: %d\n", actual_threads);
    printf("═══════════════════════════════════════════════════\n\n");

    TimingLog tlog = {0};
    double t_total = now_seconds();

    if (load_csv(csv_path, &tlog) != 0) return 1;
    build_features_parallel(&tlog);
    normalise_parallel(&tlog);

    int n_train = (int)(g_n * TRAIN_RATIO);
    int n_test  = g_n - n_train;
    int p       = NUM_FEATURES;

    printf("Train: %d   Test: %d   Features: %d\n\n", n_train, n_test, p);

    double *XtX = (double *)calloc((size_t)p * p, sizeof(double));
    double *Xty = (double *)calloc((size_t)p,     sizeof(double));

    compute_XtX_Xty_parallel(g_X, g_y, n_train, p, XtX, Xty, &tlog);
    solve_and_evaluate(XtX, Xty, n_train, n_test, p, &tlog);

    timing_add(&tlog, "TOTAL", now_seconds() - t_total);

    /* Print thread count before timing table for the report */
    printf("\nThread count: %d\n", actual_threads);
    timing_print(&tlog);

    free(XtX); free(Xty);
    free(g_X); free(g_y);
    free(g_rows);
    return 0;
}
