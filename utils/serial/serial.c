/**
 * serial/serial.c
 * ─────────────────────────────────────────────────────────────────────────────
 * Serial Linear Regression via the Normal Equation on the NYC Taxi dataset.
 *
 * Pipeline (all timed individually):
 *   1. CSV loading (pandas-cleaned CSV → raw row parse)
 *   2. Feature engineering from scratch (haversine, hour, day-of-week)
 *   3. Normalisation (mean / std computed by hand)
 *   4. XᵀX and Xᵀy formation  ← the O(N·p²) bottleneck
 *   5. LU solve  → θ
 *   6. Prediction + MSE / R²
 *
 * Compile:
 *   gcc -O2 -std=c11 -Wall -o serial serial.c -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* project headers live one level up */
#include "../../common.h"
#include "../../linalg.h"

/* ─── Dataset config ──────────────────────────────────────────────────────── */

#define MAX_ROWS      1500000
#define NUM_FEATURES  7        /* bias + dist + passengers + hour + dow + lat_diff + lon_diff */
#define MAX_LINE      512
#define TRAIN_RATIO   0.8

/* ─── Row structure (after pandas pre-clean) ─────────────────────────────── */
/*
 * Expected CSV columns (after pandas drops nulls / obvious outliers):
 *   pickup_datetime, passenger_count,
 *   pickup_longitude, pickup_latitude,
 *   dropoff_longitude, dropoff_latitude,
 *   trip_duration          (seconds – the target)
 */

typedef struct {
    char   datetime[32];
    int    passengers;
    double pickup_lon, pickup_lat;
    double dropoff_lon, dropoff_lat;
    double duration;           /* target in log-seconds (transformed below) */
} Row;

/* ─── Globals ─────────────────────────────────────────────────────────────── */

static Row     *g_rows   = NULL;
static int      g_n      = 0;
static double  *g_X      = NULL;   /* [n × NUM_FEATURES] row-major */
static double  *g_y      = NULL;   /* [n] */
static double   g_feat_mean[NUM_FEATURES];
static double   g_feat_std [NUM_FEATURES];

/* ─── 1. CSV loading ──────────────────────────────────────────────────────── */

static int load_csv(const char *path, TimingLog *tlog) {
    double t0 = now_seconds();

    FILE *fp = fopen(path, "r");
    if (!fp) { 
        fprintf(stderr, "Cannot open %s\n", path); 
        return -1; 
    }

    g_rows = (Row *)malloc(MAX_ROWS * sizeof(Row));
    if (!g_rows) { 
        fclose(fp);
        return -1; 
    }

    char line[MAX_LINE];
    fgets(line, sizeof(line), fp);   /* skip header */

    g_n = 0;
    while (fgets(line, sizeof(line), fp) && g_n < MAX_ROWS) {
        Row *r = &g_rows[g_n];
        int  pass;
        double plon, plat, dlon, dlat, dur;

        /* Format: datetime,passengers,plon,plat,dlon,dlat,duration */
        if (sscanf(line, "%31[^,],%d,%lf,%lf,%lf,%lf,%lf", r->datetime, &pass, &plon, &plat, &dlon, &dlat, &dur) != 7) {
            continue;
        }

        /* Basic sanity filter (replaces pandas outlier removal) */
        if (dur < 60 || dur > 7200) continue;
        if (plat < 40.4 || plat > 41.0) continue;
        if (plon < -74.2 || plon > -73.6) continue;

        r->passengers  = pass;
        r->pickup_lon  = plon;  r->pickup_lat  = plat;
        r->dropoff_lon = dlon;  r->dropoff_lat = dlat;
        r->duration    = log(dur);   /* log-transform target */
        g_n++;
    }
    fclose(fp);

    timing_add(tlog, "1. CSV load", now_seconds() - t0);
    printf("Loaded %d valid rows.\n", g_n);
    return 0;
}

/* ─── 2. Feature engineering (from scratch) ──────────────────────────────── */

static void build_features(TimingLog *tlog) {
    double t0 = now_seconds();

    g_X = (double *)malloc((size_t)g_n * NUM_FEATURES * sizeof(double));
    g_y = (double *)malloc((size_t)g_n               * sizeof(double));

    for (int i = 0; i < g_n; i++) {
        const Row *r = &g_rows[i];
        double *xi   = &g_X[(size_t)i * NUM_FEATURES];

        xi[0] = 1.0;
        xi[1] = haversine(r->pickup_lat, r->pickup_lon,
                          r->dropoff_lat, r->dropoff_lon);
        xi[2] = (double)r->passengers;
        xi[3] = (double)parse_hour(r->datetime);
        xi[4] = (double)parse_day_of_week(r->datetime);
        xi[5] = r->dropoff_lat - r->pickup_lat;
        xi[6] = r->dropoff_lon - r->pickup_lon;

        g_y[i] = r->duration;
    }

    timing_add(tlog, "2. Feature engineering", now_seconds() - t0);
}

static void normalise(TimingLog *tlog) {
    double t0 = now_seconds();

    for (int f = 1; f < NUM_FEATURES; f++) {
        double s = 0.0;
        for (int i = 0; i < g_n; i++) s += g_X[(size_t)i * NUM_FEATURES + f];
        g_feat_mean[f] = s / g_n;

        double v = 0.0;
        for (int i = 0; i < g_n; i++) {
            double d = g_X[(size_t)i * NUM_FEATURES + f] - g_feat_mean[f];
            v += d * d;
        }
        g_feat_std[f] = sqrt(v / g_n + 1e-12);
    }
    g_feat_mean[0] = 0.0; g_feat_std[0] = 1.0;

    for (int i = 0; i < g_n; i++)
        for (int f = 1; f < NUM_FEATURES; f++)
            g_X[(size_t)i * NUM_FEATURES + f] =
                (g_X[(size_t)i * NUM_FEATURES + f] - g_feat_mean[f])
                / g_feat_std[f];

    timing_add(tlog, "3. Normalisation", now_seconds() - t0);
}

/* ─── 4. Serial XᵀX and Xᵀy ─────────────────────────────────────────────── */

static void compute_XtX_Xty(const double *X, const double *y,
                              int n, int p,
                              double *XtX, double *Xty,
                              TimingLog *tlog) {
    double t0 = now_seconds();

    memset(XtX, 0, (size_t)p * p * sizeof(double));
    memset(Xty, 0, (size_t)p     * sizeof(double));

    for (int i = 0; i < n; i++) {
        const double *xi = &X[(size_t)i * p];
        for (int r = 0; r < p; r++) {
            for (int c = r; c < p; c++)
                XtX[r * p + c] += xi[r] * xi[c];
            Xty[r] += xi[r] * y[i];
        }
    }

    for (int r = 0; r < p; r++)
        for (int c = r + 1; c < p; c++)
            XtX[c * p + r] = XtX[r * p + c];

    timing_add(tlog, "4. XtX + Xty (serial)", now_seconds() - t0);
}

static void solve_and_evaluate(const double *XtX, const double *Xty,
                                int n_train, int n_test, int p,
                                TimingLog *tlog) {
    double t0 = now_seconds();

    double *theta = (double *)malloc(p * sizeof(double));
    int rc = solve_normal_equation(XtX, Xty, theta, p);
    if (rc != 0) { fprintf(stderr, "Singular matrix!\n"); free(theta); return; }

    timing_add(tlog, "5. LU solve", now_seconds() - t0);

    t0 = now_seconds();
    double *y_pred = (double *)malloc(n_test * sizeof(double));
    const double *X_test = &g_X[(size_t)n_train * p];
    const double *y_test = &g_y[n_train];

    for (int i = 0; i < n_test; i++) {
        double v = 0.0;
        for (int f = 0; f < p; f++)
            v += X_test[(size_t)i * p + f] * theta[f];
        y_pred[i] = v;
    }

    double mse = compute_mse(y_test, y_pred, n_test);
    double r2  = compute_r2 (y_test, y_pred, n_test);
    timing_add(tlog, "6. Prediction + metrics", now_seconds() - t0);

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
    const char *csv_path = (argc > 1) ? argv[1] : "../data/train_clean.csv";

    printf("═══════════════════════════════════════════════════\n");
    printf("  Serial Linear Regression — NYC Taxi (T9)\n");
    printf("═══════════════════════════════════════════════════\n\n");

    TimingLog tlog = {0};
    double t_total = now_seconds();

    if (load_csv(csv_path, &tlog) != 0) return 1;
    build_features(&tlog);
    normalise(&tlog);

    int n_train = (int)(g_n * TRAIN_RATIO);
    int n_test  = g_n - n_train;
    int p       = NUM_FEATURES;

    printf("Train: %d   Test: %d   Features: %d\n\n", n_train, n_test, p);

    double *XtX = (double *)calloc((size_t)p * p, sizeof(double));
    double *Xty = (double *)calloc((size_t)p,     sizeof(double));

    compute_XtX_Xty(g_X, g_y, n_train, p, XtX, Xty, &tlog);
    solve_and_evaluate(XtX, Xty, n_train, n_test, p, &tlog);

    timing_add(&tlog, "TOTAL", now_seconds() - t_total);
    timing_print(&tlog);

    free(XtX); free(Xty);
    free(g_X); free(g_y);
    free(g_rows);
    return 0;
}
