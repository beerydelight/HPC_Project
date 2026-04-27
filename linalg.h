/* 

 * LU decomposition (with partial pivoting) and back-substitution.
 * Used by both serial and parallel versions to solve (XᵀX)θ = Xᵀy.
 *
 * Solving via LU is numerically superior to computing an explicit inverse
 * and is inherently sequential — the parallelism lives in building XᵀX.
*/

#pragma once

#include "common.h"

/**
 * In-place LU factorisation with partial pivoting.
 * A (n×n) is overwritten with L (lower, unit diagonal) and U (upper).
 * piv[i] stores the pivot row index.
 * Returns 0 on success, -1 if matrix is singular.
 */
static inline int lu_factor(double *A, int n, int *piv) {
    for (int i = 0; i < n; i++) piv[i] = i;

    for (int k = 0; k < n; k++) {
        /* Find pivot */
        int    p    = k;
        double amax = fabs(A[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            double v = fabs(A[i * n + k]);
            if (v > amax) { amax = v; p = i; }
        }
        if (amax < 1e-14) return -1;   /* singular */

        /* Swap rows k and p */
        if (p != k) {
            int tmp = piv[k]; piv[k] = piv[p]; piv[p] = tmp;
            for (int j = 0; j < n; j++) {
                double t = A[k * n + j];
                A[k * n + j] = A[p * n + j];
                A[p * n + j] = t;
            }
        }

        double inv = 1.0 / A[k * n + k];
        for (int i = k + 1; i < n; i++) {
            A[i * n + k] *= inv;
            for (int j = k + 1; j < n; j++)
                A[i * n + j] -= A[i * n + k] * A[k * n + j];
        }
    }
    return 0;
}

/**
 * Solve Ax = b given the LU factorisation produced by lu_factor.
 * b is overwritten with the solution x.
*/


static inline void lu_solve(const double *LU, const int *piv, double *b, int n) {
    /* Apply row permutation */
    double *tmp = (double *)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) tmp[i] = b[piv[i]];
    for (int i = 0; i < n; i++) b[i]   = tmp[i];
    free(tmp);

    /* Forward substitution  Ly = b */
    for (int i = 0; i < n; i++)
        for (int j = 0; j < i; j++)
            b[i] -= LU[i * n + j] * b[j];

    /* Back substitution  Ux = y */
    for (int i = n - 1; i >= 0; i--) {
        for (int j = i + 1; j < n; j++)
            b[i] -= LU[i * n + j] * b[j];
        b[i] /= LU[i * n + i];
    }
}

/**
 * Convenience wrapper: solve (XtX) * theta = Xty.
 * XtX_in is copied internally (factorisation is destructive).
 * theta must be pre-allocated of size p.
 * Returns 0 on success, -1 if singular.
*/

static inline int solve_normal_equation(const double *XtX, const double *Xty, double *theta, int p) {
    double* A   = (double*)malloc((size_t)p * p * sizeof(double));
    int* piv = (int*)malloc((size_t)p     * sizeof(int));
    if (!A || !piv) { 
        free(A); 
        free(piv); 
        return -1; 
    }

    memcpy(A, XtX, (size_t)p* p* sizeof(double));
    memcpy(theta, Xty, (size_t)p* sizeof(double));

    int rc = lu_factor(A, p, piv);
    if (rc == 0) lu_solve(A, piv, theta, p);

    free(A); free(piv);
    return rc;
}
