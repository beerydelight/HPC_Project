/**
 * python_binding/linreg_module.c
 * ─────────────────────────────────────────────────────────────────────────────
 * CPython C-extension that exposes the serial and parallel normal-equation
 * solver directly to Python as a native module.
 *
 * Exposed Python functions
 * ────────────────────────
 *   linreg.fit_serial(X, y)         → dict {theta, timings}
 *   linreg.fit_parallel(X, y, n_threads) → dict {theta, timings}
 *   linreg.predict(X, theta)        → list[float]
 *   linreg.haversine(lat1,lon1,lat2,lon2) → float (km)
 *
 * X must be a list-of-lists (Python) or any 2-D sequence.
 * y must be a flat list of floats.
 *
 * Build (from the python_binding/ directory):
 *   python3 setup.py build_ext --inplace
 *
 * Usage in Python:
 *   import linreg
 *   result = linreg.fit_parallel(X_train, y_train, n_threads=4)
 *   preds  = linreg.predict(X_test, result['theta'])
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>

/* project headers */
#include "../common.h"
#include "../linalg.h"

/* OpenMP is optional — if not compiled with -fopenmp the parallel version
   falls back to serial automatically. */
#ifdef _OPENMP
#include <omp.h>
#endif

/* ─── Helpers ─────────────────────────────────────────────────────────────── */

/**
 * Read a 2-D Python sequence into a freshly malloc'd row-major C array.
 * Sets *n_rows and *n_cols. Returns NULL and sets a Python exception on error.
 */
static double *py_to_matrix(PyObject *obj, int *n_rows, int *n_cols) {
    PyObject *seq = PySequence_Fast(obj, "X must be a sequence");
    if (!seq) return NULL;

    *n_rows = (int)PySequence_Fast_GET_SIZE(seq);
    if (*n_rows == 0) {
        PyErr_SetString(PyExc_ValueError, "X is empty");
        Py_DECREF(seq);
        return NULL;
    }

    PyObject *row0 = PySequence_Fast(PySequence_Fast_GET_ITEM(seq, 0), "Each row must be a sequence");
    if (!row0) { 
        Py_DECREF(seq); return NULL; 
    }
    *n_cols = (int)PySequence_Fast_GET_SIZE(row0);
    Py_DECREF(row0);

    double *data = (double *)malloc((size_t)(*n_rows) * (*n_cols) * sizeof(double));
    if (!data) {
        PyErr_NoMemory();
        Py_DECREF(seq);
        return NULL;
    }

    for (int i = 0; i < *n_rows; i++) {
        PyObject *ri = PySequence_Fast(PySequence_Fast_GET_ITEM(seq, i),"Each row must be a sequence");
        if (!ri) { 
            free(data); Py_DECREF(seq); return NULL; 
        }
        
        if ((int)PySequence_Fast_GET_SIZE(ri) != *n_cols) {
            PyErr_SetString(PyExc_ValueError, "Ragged X: all rows must have equal length");
            Py_DECREF(ri); free(data); Py_DECREF(seq);
            return NULL;
        }
        
        for (int j = 0; j < *n_cols; j++){ 
            data[(size_t)i * (*n_cols) + j] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(ri, j));
        }
        Py_DECREF(ri);    
    }

    Py_DECREF(seq);
    return data;
}

/** Read a flat 1-D Python sequence into a malloc'd C array. */
static double *py_to_vector(PyObject *obj, int *n) {
    PyObject *seq = PySequence_Fast(obj, "y must be a sequence");
    if (!seq) return NULL;
    *n = (int)PySequence_Fast_GET_SIZE(seq);
    double *v = (double *)malloc((size_t)(*n) * sizeof(double));
    if (!v) { PyErr_NoMemory(); Py_DECREF(seq); return NULL; }
    for (int i = 0; i < *n; i++)
        v[i] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq, i));
    Py_DECREF(seq);
    return v;
}

/** Convert a C double array to a Python list of floats. */
static PyObject *vector_to_py(const double *v, int n) {
    PyObject *lst = PyList_New(n);
    for (int i = 0; i < n; i++)
        PyList_SET_ITEM(lst, i, PyFloat_FromDouble(v[i]));
    return lst;
}

/* ─── Core computation ────────────────────────────────────────────────────── */

/** Serial XᵀX + Xᵀy accumulation (same logic as serial.c). */
static void xtx_serial(const double *X, const double *y, int n, int p, double *XtX, double *Xty, double *elapsed) {
    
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

    
    *elapsed = now_seconds() - t0;
}

/** Parallel XᵀX + Xᵀy using thread-local accumulators. */
static void xtx_parallel(const double *X, const double *y, int n, int p, int n_req_threads, double *XtX, double *Xty,
                           double *elapsed, int *actual_threads) {
#ifdef _OPENMP
    if (n_req_threads > 0) omp_set_num_threads(n_req_threads);
#endif
    double t0 = now_seconds();
    int n_threads = 1;
#ifdef _OPENMP
    #pragma omp parallel
    { n_threads = omp_get_num_threads(); }
#endif
    *actual_threads = n_threads;

    double **lXtX = (double **)malloc(n_threads * sizeof(double *));
    double **lXty = (double **)malloc(n_threads * sizeof(double *));
    for (int t = 0; t < n_threads; t++) {
        lXtX[t] = (double *)calloc((size_t)p * p, sizeof(double));
        lXty[t] = (double *)calloc((size_t)p,     sizeof(double));
    }

    memset(XtX, 0, (size_t)p * p * sizeof(double));
    memset(Xty, 0, (size_t)p     * sizeof(double));

#ifdef _OPENMP
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        double *myXtX = lXtX[tid];
        double *myXty = lXty[tid];

        #pragma omp for schedule(static)
        for (int i = 0; i < n; i++) {
            const double *xi = &X[(size_t)i * p];
            for (int r = 0; r < p; r++) {
                for (int c = r; c < p; c++)
                    myXtX[r * p + c] += xi[r] * xi[c];
                myXty[r] += xi[r] * y[i];
            }
        }
    }
#else
    /* fallback serial */
    for (int i = 0; i < n; i++) {
        const double *xi = &X[(size_t)i * p];
        for (int r = 0; r < p; r++) {
            for (int c = r; c < p; c++)
                lXtX[0][r * p + c] += xi[r] * xi[c];
            lXty[0][r] += xi[r] * y[i];
        }
    }
#endif

    /* reduction */
    for (int t = 0; t < n_threads; t++) {
        for (int r = 0; r < p; r++) {
            for (int c = r; c < p; c++)
                XtX[r * p + c] += lXtX[t][r * p + c];
            Xty[r] += lXty[t][r];
        }
        free(lXtX[t]); free(lXty[t]);
    }
    free(lXtX); free(lXty);

    for (int r = 0; r < p; r++)
        for (int c = r + 1; c < p; c++)
            XtX[c * p + r] = XtX[r * p + c];

    *elapsed = now_seconds() - t0;
}

/* ─── Python-exposed functions ────────────────────────────────────────────── */

/*
 * linreg.fit_serial(X, y) → dict
 * --------------------------------
 * X : list[list[float]]  — already-engineered feature matrix (with bias col)
 * y : list[float]        — targets
 *
 * Returns {"theta": [...], "timings": {"xtx_s": ..., "lu_s": ..., "total_s": ...}}
 */

static PyObject *py_fit_serial(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *X_obj, *y_obj;
    if (!PyArg_ParseTuple(args, "OO", &X_obj, &y_obj)) return NULL;

    int n, p, ny;

    double *X = py_to_matrix(X_obj, &n, &p); if (!X) return NULL;
    double *y = py_to_vector(y_obj, &ny);     if (!y) { free(X); return NULL; }
    
    if (n != ny) {
        PyErr_SetString(PyExc_ValueError, "X rows != y length");
        free(X); free(y); return NULL;
    }

    double t_total = now_seconds();

    double *XtX = (double *)malloc((size_t)p * p * sizeof(double));
    double *Xty = (double *)malloc((size_t)p     * sizeof(double));
    double xtx_time;
    xtx_serial(X, y, n, p, XtX, Xty, &xtx_time);

    double t_lu = now_seconds();
    double *theta = (double *)malloc(p * sizeof(double));
    int rc = solve_normal_equation(XtX, Xty, theta, p);
    double lu_time = now_seconds() - t_lu;

    if (rc != 0) {
        PyErr_SetString(PyExc_RuntimeError, "Singular matrix — cannot solve");
        free(XtX); free(Xty); free(theta); free(X); free(y);
        return NULL;
    }

    double total_time = now_seconds() - t_total;

    PyObject *theta_list = vector_to_py(theta, p);
    PyObject *timings    = PyDict_New();
    
    PyDict_SetItemString(timings, "xtx_s",   PyFloat_FromDouble(xtx_time));
    PyDict_SetItemString(timings, "lu_s",    PyFloat_FromDouble(lu_time));
    PyDict_SetItemString(timings, "total_s", PyFloat_FromDouble(total_time));

    PyObject *result = PyDict_New();
    
    PyDict_SetItemString(result, "theta",   theta_list);
    PyDict_SetItemString(result, "timings", timings);

    Py_DECREF(theta_list); Py_DECREF(timings);
    
    free(XtX); free(Xty); free(theta); free(X); free(y);
    return result;
}

/*
 * linreg.fit_parallel(X, y, n_threads=0) → dict
 * ------------------------------------------------
 * n_threads=0 means "use OMP_NUM_THREADS / hardware default".
 * Returns same dict as fit_serial plus "n_threads" key.
 */
static PyObject *py_fit_parallel(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *X_obj, *y_obj;
    int n_req = 0;
    if (!PyArg_ParseTuple(args, "OO|i", &X_obj, &y_obj, &n_req)) return NULL;

    int n, p, ny;
    double *X = py_to_matrix(X_obj, &n, &p); if (!X) return NULL;
    double *y = py_to_vector(y_obj, &ny);     if (!y) { free(X); return NULL; }
    if (n != ny) {
        PyErr_SetString(PyExc_ValueError, "X rows != y length");
        free(X); free(y); return NULL;
    }

    double t_total = now_seconds();

    double *XtX = (double *)malloc((size_t)p * p * sizeof(double));
    double *Xty = (double *)malloc((size_t)p     * sizeof(double));
    double xtx_time;
    int actual_threads;
    xtx_parallel(X, y, n, p, n_req, XtX, Xty, &xtx_time, &actual_threads);

    double t_lu = now_seconds();
    double *theta = (double *)malloc(p * sizeof(double));
    int rc = solve_normal_equation(XtX, Xty, theta, p);
    double lu_time = now_seconds() - t_lu;

    if (rc != 0) {
        PyErr_SetString(PyExc_RuntimeError, "Singular matrix — cannot solve");
        free(XtX); free(Xty); free(theta); free(X); free(y);
        return NULL;
    }

    double total_time = now_seconds() - t_total;

    PyObject *theta_list = vector_to_py(theta, p);
    PyObject *timings    = PyDict_New();
    PyDict_SetItemString(timings, "xtx_s",   PyFloat_FromDouble(xtx_time));
    PyDict_SetItemString(timings, "lu_s",    PyFloat_FromDouble(lu_time));
    PyDict_SetItemString(timings, "total_s", PyFloat_FromDouble(total_time));

    PyObject *result = PyDict_New();
    PyDict_SetItemString(result, "theta",     theta_list);
    PyDict_SetItemString(result, "timings",   timings);
    PyDict_SetItemString(result, "n_threads", PyLong_FromLong(actual_threads));

    Py_DECREF(theta_list); Py_DECREF(timings);
    free(XtX); free(Xty); free(theta); free(X); free(y);
    return result;
}

/*
 * linreg.predict(X, theta) → list[float]
 */
static PyObject *py_predict(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *X_obj, *theta_obj;
    if (!PyArg_ParseTuple(args, "OO", &X_obj, &theta_obj)) return NULL;

    int n, p, pt;
    double *X     = py_to_matrix(X_obj,     &n, &p); if (!X)     return NULL;
    double *theta = py_to_vector(theta_obj, &pt);     if (!theta) { free(X); return NULL; }
    if (p != pt) {
        PyErr_SetString(PyExc_ValueError, "X cols != theta length");
        free(X); free(theta); return NULL;
    }

    PyObject *lst = PyList_New(n);
    for (int i = 0; i < n; i++) {
        double v = 0.0;
        for (int f = 0; f < p; f++)
            v += X[(size_t)i * p + f] * theta[f];
        PyList_SET_ITEM(lst, i, PyFloat_FromDouble(v));
    }
    free(X); free(theta);
    return lst;
}

/*
 * linreg.haversine(lat1, lon1, lat2, lon2) → float (km)
 */
static PyObject *py_haversine(PyObject *self, PyObject *args) {
    (void)self;
    double lat1, lon1, lat2, lon2;
    if (!PyArg_ParseTuple(args, "dddd", &lat1, &lon1, &lat2, &lon2)) return NULL;
    return PyFloat_FromDouble(haversine(lat1, lon1, lat2, lon2));
}

/* ─── Module definition ───────────────────────────────────────────────────── */

static PyMethodDef LinRegMethods[] = {
    {"fit_serial",   py_fit_serial,   METH_VARARGS,
     "fit_serial(X, y) -> dict\n"
     "Fit linear regression using the serial normal equation.\n"
     "Returns {'theta': [...], 'timings': {'xtx_s':..., 'lu_s':..., 'total_s':...}}"},

    {"fit_parallel", py_fit_parallel, METH_VARARGS,
     "fit_parallel(X, y, n_threads=0) -> dict\n"
     "Fit linear regression using the OpenMP-parallel normal equation.\n"
     "Returns {'theta': [...], 'timings': {...}, 'n_threads': int}"},

    {"predict",      py_predict,      METH_VARARGS,
     "predict(X, theta) -> list[float]\n"
     "Compute dot(X, theta) for each row of X."},

    {"haversine",    py_haversine,    METH_VARARGS,
     "haversine(lat1, lon1, lat2, lon2) -> float\n"
     "Great-circle distance in km (from-scratch implementation)."},

    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef linregmodule = {
    PyModuleDef_HEAD_INIT,
    "linreg",
    "Linear Regression Normal Equation — serial & OpenMP parallel (NYC Taxi T9)",
    -1,
    LinRegMethods
};

PyMODINIT_FUNC PyInit_linreg(void) {
    return PyModule_Create(&linregmodule);
}
