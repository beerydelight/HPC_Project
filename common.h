/**
 * common.h
 * Shared types, timing utilities, and math helpers for the
 * Linear Regression + Parallel Normal Equation project (T9 – NYC Taxi).
 */

#pragma once

#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ─── Timing ──────────────────────────────────────────────────────────────── */

typedef struct {
    const char *label;
    double      seconds;
} TimingEntry;

#define MAX_TIMING_ENTRIES 32

typedef struct {
    TimingEntry entries[MAX_TIMING_ENTRIES];
    int         count;
}TimingLog;

static inline double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline void timing_add(TimingLog *log, const char *label, double secs) {
    if (log->count < MAX_TIMING_ENTRIES) {
        log->entries[log->count].label   = label;
        log->entries[log->count].seconds = secs;
        log->count++;
    }
}

static inline void timing_print(const TimingLog *log) {
    printf("\n%-40s  %12s\n", "Segment", "Time (s)");
    printf("%-40s  %12s\n",
           "----------------------------------------",
           "------------");
    for (int i = 0; i < log->count; i++)
        printf("%-40s  %12.6f\n",
               log->entries[i].label,
               log->entries[i].seconds);
    printf("\n");
}

/* ─── Matrix (row-major, heap-allocated) ──────────────────────────────────── */

typedef struct {
    double *data;
    int     rows;
    int     cols;
} Matrix;

static inline Matrix matrix_alloc(int rows, int cols) {
    Matrix m;
    m.rows = rows;
    m.cols = cols;
    m.data = (double *)calloc((size_t)rows * cols, sizeof(double));
    if (!m.data) { fprintf(stderr, "matrix_alloc: out of memory\n"); exit(1); }
    return m;
}

static inline void matrix_free(Matrix *m) {
    free(m->data);
    m->data = NULL;
    m->rows = m->cols = 0;
}

/* Element access */
#define M(m, r, c)  ((m).data[(size_t)(r) * (m).cols + (c)])

/* ─── Feature engineering helpers (from-scratch, no numpy) ────────────────── */

#define DEG2RAD(x) ((x) * 3.14159265358979323846 / 180.0)
#define EARTH_RADIUS_KM 6371.0

/**
 * Haversine distance in km between two GPS points.
 * Implemented from scratch as required by the assignment.
 */
static inline double haversine(double lat1, double lon1, double lat2, double lon2) {
    double dlat = DEG2RAD(lat2 - lat1);
    double dlon = DEG2RAD(lon2 - lon1);

    double a = sin(dlat / 2) * sin(dlat / 2) + cos(DEG2RAD(lat1)) * cos(DEG2RAD(lat2)) * sin(dlon / 2) * sin(dlon / 2);
    double c = 2.0 * atan2(sqrt(a), sqrt(1.0 - a));
    
    return EARTH_RADIUS_KM * c;
}

/**
 * Parse "YYYY-MM-DD HH:MM:SS" and return hour-of-day [0,23].
 * Written from scratch (no strptime dependency beyond sscanf).
 */
static inline int parse_hour(const char *datetime_str) {
    int y, mo, d, h, mi, s;
    if (sscanf(datetime_str, "%d-%d-%d %d:%d:%d",&y, &mo, &d, &h, &mi, &s) < 6) return 0;
    return h;
}

/**
 * Parse "YYYY-MM-DD HH:MM:SS" and return day-of-week [0=Mon … 6=Sun]
 * using Tomohiko Sakamoto's algorithm.
 */
static inline int parse_day_of_week(const char *datetime_str) {
    int y, mo, d, h, mi, s;
    if (sscanf(datetime_str, "%d-%d-%d %d:%d:%d",&y, &mo, &d, &h, &mi, &s) < 6) return 0;
    static const int t[] = {0,3,2,5,0,3,5,1,4,6,2,4};
    if (mo < 3) y--;
    
    return (y + y/4 - y/100 + y/400 + t[mo-1] + d) % 7;
}

/* ─── Statistics helpers ──────────────────────────────────────────────────── */

static inline double compute_mean(const double *v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += v[i];
    return s / n;
}

static inline double compute_std(const double *v, int n, double mean) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (v[i] - mean) * (v[i] - mean);
    return sqrt(s / n + 1e-12);
}

static inline double compute_mse(const double *y_true, const double *y_pred, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        double d = y_true[i] - y_pred[i];
        s += d * d;
    }
    return s / n;
}

static inline double compute_r2(const double *y_true, const double *y_pred, int n) {
    
    double mean = compute_mean(y_true, n);
    double ss_tot = 0.0, ss_res = 0.0;
    
    for (int i = 0; i < n; i++) {
        double dt = y_true[i] - mean;
        double dr = y_true[i] - y_pred[i];
        ss_tot += dt * dt;
        ss_res += dr * dr;
    }

    return (ss_tot < 1e-12) ? 0.0 : 1.0 - ss_res / ss_tot;
}
