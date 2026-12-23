/* Times <prefix>_predict() for every row of a file:  timing.exe <rows.bin> <number of rows> <passes>
 * measure.py builds it with the header of the model included first and PREDICT, N_FEATURES, ANSWER and, for a forecast, HORIZON
 * defined. Prints how often a row was repeated for one timing, then the fastest time of every row in ns. */
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
static double now(void) {
    static double ns_per_tick = 0;
    LARGE_INTEGER t;
    if (ns_per_tick == 0) { LARGE_INTEGER f; QueryPerformanceFrequency(&f); ns_per_tick = 1e9 / (double)f.QuadPart; }
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * ns_per_tick;
}
#else
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec * 1e9 + (double)t.tv_nsec; }
#endif

#ifdef HORIZON                              /* a forecast fills an array, the other models return their answer */
static float call(const float *x) { float y[HORIZON]; PREDICT(x, y); return y[0]; }
#else
#define call PREDICT
#endif

int main(int argc, char **argv) {
    long rows, passes, reps = 1, r, p, k;
    size_t n = N_FEATURES;
    volatile ANSWER sink = 0;
    float *x;
    double *best, start;
    FILE *f;
    if (argc < 4 || !(f = fopen(argv[1], "rb"))) return 2;
    rows = atol(argv[2]); passes = atol(argv[3]);
    x = (float *)malloc(sizeof(float) * n * (size_t)rows);
    best = (double *)malloc(sizeof(double) * (size_t)rows);
    if (!x || !best || fread(x, sizeof(float), n * (size_t)rows, f) != n * (size_t)rows) return 3;
    for (start = now(); now() - start < 1e8;) for (k = 0; k < 100; k++) sink = call(x);        /* warm up for 100 ms */
    for (; reps < 1000000; reps *= 2) {                                                        /* one timing lasts about 100 us */
        start = now();
        for (k = 0; k < reps; k++) sink = call(x);
        if (now() - start >= 1e5) break;
    }
    for (r = 0; r < rows; r++) best[r] = 1e30;
    for (p = 0; p < passes; p++) {              /* a whole pass over all rows at a time: an interruption spoils one pass of a row */
        for (r = 0; r < rows; r++) {
            double ns;
            start = now();
            for (k = 0; k < reps; k++) sink = call(x + (size_t)r * n);
            ns = (now() - start) / (double)reps;
            if (ns < best[r]) best[r] = ns;
        }
    }
    printf("%ld\n", reps);
    for (r = 0; r < rows; r++) printf("%.2f\n", best[r]);
    (void)sink;
    return 0;
}
