/* MIT License
 *
 * Copyright (c) 2026 Maximilian Behr
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <cuComplex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <type_traits>

#include "culme.h"

#define CHECK_CUDART(err)                                                                           \
    do {                                                                                            \
        cudaError_t e = (err);                                                                      \
        if (e != cudaSuccess) {                                                                     \
            fprintf(stderr, "CUDA Error %s in %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
            exit(1);                                                                                \
        }                                                                                           \
    } while (false)

#define CHECK_RET(err)                                                                 \
    do {                                                                               \
        int e = (err);                                                                 \
        if (e != 0) {                                                                  \
            fprintf(stderr, "culme returned %d in %s:%d\n", e, __FILE__, __LINE__); \
            exit(1);                                                                   \
        }                                                                              \
    } while (false)

/*-----------------------------------------------------------------------------
 * host helpers
 *-----------------------------------------------------------------------------*/
template <typename T>
static T bm_make(const double re, const double im) {
    if constexpr (std::is_same<T, cuComplex>::value) {
        return make_cuComplex((float)re, (float)im);
    } else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
        return make_cuDoubleComplex(re, im);
    } else {
        (void)im;
        return (T)re;
    }
}

static double bm_uniform(void) {
    return 2.0 * ((double)rand() / RAND_MAX) - 1.0;
}

template <typename T>
static T bm_rand(const double scale) {
    return bm_make<T>(scale * bm_uniform(), scale * bm_uniform());
}

/* stable upper triangular Schur-form matrix */
template <typename T>
static void genTriuStable(const int m, T *A) {
    const double offScale = 0.5 / sqrt((double)m);
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < m; ++i) {
            A[i + (size_t)j * m] = (i < j) ? bm_rand<T>(offScale) : bm_make<T>(0.0, 0.0);
        }
        A[j + (size_t)j * m] = bm_make<T>(-(0.5 + (j + 0.5) / m), 0.0);
    }
}

/* dense stable matrix, diagonally shifted random matrix */
template <typename T>
static void genStable(const int m, T *A) {
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < m; ++i) {
            A[i + (size_t)j * m] = bm_rand<T>(0.5);
        }
    }
    double s = 0.0;
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < m; ++i) {
            if constexpr (std::is_same<T, cuComplex>::value) {
                s += (double)A[i + (size_t)j * m].x * A[i + (size_t)j * m].x + (double)A[i + (size_t)j * m].y * A[i + (size_t)j * m].y;
            } else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
                s += A[i + (size_t)j * m].x * A[i + (size_t)j * m].x + A[i + (size_t)j * m].y * A[i + (size_t)j * m].y;
            } else {
                s += (double)A[i + (size_t)j * m] * A[i + (size_t)j * m];
            }
        }
    }
    const double shift = 1.1 * sqrt(s);
    for (int i = 0; i < m; ++i) {
        if constexpr (std::is_same<T, cuComplex>::value) {
            A[i + (size_t)i * m].x -= (float)shift;
        } else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
            A[i + (size_t)i * m].x -= shift;
        } else {
            A[i + (size_t)i * m] -= (T)shift;
        }
    }
}

template <typename T>
static void genDense(const int m, const int n, T *A) {
    for (size_t k = 0; k < (size_t)m * n; ++k) {
        A[k] = bm_rand<T>(1.0);
    }
}

/*-----------------------------------------------------------------------------
 * per type dispatch
 *-----------------------------------------------------------------------------*/
template <typename T>
struct api;

#define BM_DEFINE_API(T, P, SR)                                                                                                                                                                                    \
    template <>                                                                                                                                                                                                    \
    struct api<T> {                                                                                                                                                                                                \
        static const char *name() { return #P; }                                                                                                                                                                   \
        static int trSylvBS(int m, int n, size_t *d, size_t *h) { return culme_##P##TrSylvBufferSize(m, n, d, h); }                                                                                             \
        static int trSylv(int m, int n, const T *A, const T *B, T *X, void *db, void *hb) { return culme_##P##TrSylv('N', 'N', (SR)1.0, m, n, A, m, B, n, X, m, db, hb); }                                      \
        static int trLyapBS(int m, size_t *d, size_t *h) { return culme_##P##TrLyapBufferSize(m, d, h); }                                                                                                       \
        static int trLyap(int m, const T *A, T *X, void *db, void *hb) { return culme_##P##TrLyap('N', m, A, m, X, m, db, hb); }                                                                                \
        static int geLyapBS(int m, size_t *d, size_t *h) { return culme_##P##GeLyapBufferSize(m, d, h); }                                                                                                       \
        static int geLyap(int m, const T *A, T *X, void *db, void *hb) { return culme_##P##GeLyap('N', m, A, m, X, m, db, hb); }                                                                                \
        static int geLyapBatchedBS(int m, int bc, size_t *d, size_t *h) { return culme_##P##GeLyapBatchedBufferSize(m, bc, d, h); }                                                                             \
        static int geLyapBatched(int m, const T *A, T *X, int bc, void *db, void *hb) { return culme_##P##GeLyapBatched('N', m, A, m, (long long)m * m, X, m, (long long)m * m, bc, db, hb); }                  \
        static int geSteinBatchedBS(int m, int bc, size_t *d, size_t *h) { return culme_##P##GeSteinBatchedBufferSize(m, bc, d, h); }                                                                           \
        static int geSteinBatched(int m, const T *A, T *X, int bc, void *db, void *hb) { return culme_##P##GeSteinBatched('N', m, A, m, (long long)m * m, X, m, (long long)m * m, bc, db, hb); }                \
    };

BM_DEFINE_API(float, s, float)
BM_DEFINE_API(double, d, double)
BM_DEFINE_API(cuComplex, c, float)
BM_DEFINE_API(cuDoubleComplex, z, double)

/*-----------------------------------------------------------------------------
 * timing helper, returns the best wall time of nreps runs in milliseconds
 *-----------------------------------------------------------------------------*/
template <typename PrepFn, typename RunFn>
static float bench(const int nreps, PrepFn prep, RunFn run) {
    cudaEvent_t start, stop;
    CHECK_CUDART(cudaEventCreate(&start));
    CHECK_CUDART(cudaEventCreate(&stop));
    float best = 1e30f;
    for (int r = 0; r < nreps; ++r) {
        prep();
        CHECK_CUDART(cudaEventRecord(start));
        run();
        CHECK_CUDART(cudaEventRecord(stop));
        CHECK_CUDART(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CHECK_CUDART(cudaEventElapsedTime(&ms, start, stop));
        if (ms < best) {
            best = ms;
        }
    }
    CHECK_CUDART(cudaEventDestroy(start));
    CHECK_CUDART(cudaEventDestroy(stop));
    return best;
}

template <typename T>
static void benchType(const int m) {
    const int nreps = 3;

    T *hA = (T *)malloc((size_t)m * m * sizeof(T));
    T *hY = (T *)malloc((size_t)m * m * sizeof(T));
    T *d_A = NULL;
    T *d_X = NULL;
    CHECK_CUDART(cudaMalloc((void **)&d_A, (size_t)m * m * sizeof(T)));
    CHECK_CUDART(cudaMalloc((void **)&d_X, (size_t)m * m * sizeof(T)));
    genDense<T>(m, m, hY);

    /* TRSYLV with n = m */
    {
        genTriuStable<T>(m, hA);
        CHECK_CUDART(cudaMemcpy(d_A, hA, (size_t)m * m * sizeof(T), cudaMemcpyHostToDevice));
        size_t dB = 0, hB = 0;
        void *db = NULL, *hb = NULL;
        CHECK_RET(api<T>::trSylvBS(m, m, &dB, &hB));
        CHECK_CUDART(cudaMalloc(&db, dB > 0 ? dB : 1));
        hb = malloc(hB > 0 ? hB : 1);
        const float ms = bench(
            nreps, [&]() { CHECK_CUDART(cudaMemcpy(d_X, hY, (size_t)m * m * sizeof(T), cudaMemcpyHostToDevice)); },
            [&]() { CHECK_RET(api<T>::trSylv(m, m, d_A, d_A, d_X, db, hb)); });
        printf("%s %-8s m = %5d  time = %10.2f ms\n", api<T>::name(), "TrSylv", m, ms);
        fflush(stdout);
        CHECK_CUDART(cudaFree(db));
        free(hb);
    }

    /* TRLYAP */
    {
        size_t dB = 0, hB = 0;
        void *db = NULL, *hb = NULL;
        CHECK_RET(api<T>::trLyapBS(m, &dB, &hB));
        CHECK_CUDART(cudaMalloc(&db, dB > 0 ? dB : 1));
        hb = malloc(hB > 0 ? hB : 1);
        const float ms = bench(
            nreps, [&]() { CHECK_CUDART(cudaMemcpy(d_X, hY, (size_t)m * m * sizeof(T), cudaMemcpyHostToDevice)); },
            [&]() { CHECK_RET(api<T>::trLyap(m, d_A, d_X, db, hb)); });
        printf("%s %-8s m = %5d  time = %10.2f ms\n", api<T>::name(), "TrLyap", m, ms);
        fflush(stdout);
        CHECK_CUDART(cudaFree(db));
        free(hb);
    }

    /* GELYAP */
    {
        genStable<T>(m, hA);
        CHECK_CUDART(cudaMemcpy(d_A, hA, (size_t)m * m * sizeof(T), cudaMemcpyHostToDevice));
        size_t dB = 0, hB = 0;
        void *db = NULL, *hb = NULL;
        CHECK_RET(api<T>::geLyapBS(m, &dB, &hB));
        CHECK_CUDART(cudaMalloc(&db, dB > 0 ? dB : 1));
        hb = malloc(hB > 0 ? hB : 1);
        const float ms = bench(
            nreps, [&]() { CHECK_CUDART(cudaMemcpy(d_X, hY, (size_t)m * m * sizeof(T), cudaMemcpyHostToDevice)); },
            [&]() { CHECK_RET(api<T>::geLyap(m, d_A, d_X, db, hb)); });
        printf("%s %-8s m = %5d  time = %10.2f ms\n", api<T>::name(), "GeLyap", m, ms);
        fflush(stdout);
        CHECK_CUDART(cudaFree(db));
        free(hb);
    }

    CHECK_CUDART(cudaFree(d_A));
    CHECK_CUDART(cudaFree(d_X));
    free(hA);
    free(hY);
}

/*-----------------------------------------------------------------------------
 * batched solver: many small stable Lyapunov problems in one call versus a
 * loop over the single-problem solver
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline T bmScale(const T a, const double f) {
    if constexpr (std::is_same_v<T, cuComplex> || std::is_same_v<T, cuDoubleComplex>) {
        return T{static_cast<decltype(a.x)>(a.x * f), static_cast<decltype(a.y)>(a.y * f)};
    } else {
        return static_cast<T>(a * f);
    }
}

template <typename T>
static void benchBatched(const int mb, const int batch) {
    const int nreps = 3;
    const size_t mm = (size_t)mb * mb;

    T *hA = (T *)malloc(mm * batch * sizeof(T));
    T *hY = (T *)malloc(mm * batch * sizeof(T));
    T *d_A = NULL;
    T *d_X = NULL;
    CHECK_CUDART(cudaMalloc((void **)&d_A, mm * batch * sizeof(T)));
    CHECK_CUDART(cudaMalloc((void **)&d_X, mm * batch * sizeof(T)));
    for (int b = 0; b < batch; ++b) {
        genStable<T>(mb, hA + (size_t)b * mm);
        genDense<T>(mb, mb, hY + (size_t)b * mm);
    }
    CHECK_CUDART(cudaMemcpy(d_A, hA, mm * batch * sizeof(T), cudaMemcpyHostToDevice));

    {
        size_t dB = 0, hB = 0;
        void *db = NULL, *hb = NULL;
        CHECK_RET(api<T>::geLyapBatchedBS(mb, batch, &dB, &hB));
        CHECK_CUDART(cudaMalloc(&db, dB > 0 ? dB : 1));
        hb = malloc(hB > 0 ? hB : 1);
        const float ms = bench(
            nreps, [&]() { CHECK_CUDART(cudaMemcpy(d_X, hY, mm * batch * sizeof(T), cudaMemcpyHostToDevice)); },
            [&]() { CHECK_RET(api<T>::geLyapBatched(mb, d_A, d_X, batch, db, hb)); });
        printf("%s GeLyapBatched m = %3d batch = %4d  time = %10.2f ms\n", api<T>::name(), mb, batch, ms);
        fflush(stdout);
        CHECK_CUDART(cudaFree(db));
        free(hb);
    }

    {
        size_t dB = 0, hB = 0;
        void *db = NULL, *hb = NULL;
        CHECK_RET(api<T>::geLyapBS(mb, &dB, &hB));
        CHECK_CUDART(cudaMalloc(&db, dB > 0 ? dB : 1));
        hb = malloc(hB > 0 ? hB : 1);
        const float ms = bench(
            nreps, [&]() { CHECK_CUDART(cudaMemcpy(d_X, hY, mm * batch * sizeof(T), cudaMemcpyHostToDevice)); },
            [&]() {
                for (int b = 0; b < batch; ++b) {
                    CHECK_RET(api<T>::geLyap(mb, d_A + (size_t)b * mm, d_X + (size_t)b * mm, db, hb));
                }
            });
        printf("%s GeLyap loop   m = %3d batch = %4d  time = %10.2f ms\n", api<T>::name(), mb, batch, ms);
        fflush(stdout);
        CHECK_CUDART(cudaFree(db));
        free(hb);
    }

    /* GESTEINBATCHED: squared Smith doubling from strided batched GEMMs
     * only, the contractive coefficients are the stable ones rescaled */
    {
        for (size_t i = 0; i < mm * batch; ++i) {
            hA[i] = bmScale<T>(hA[i], 0.05);
        }
        CHECK_CUDART(cudaMemcpy(d_A, hA, mm * batch * sizeof(T), cudaMemcpyHostToDevice));
        size_t dB = 0, hB = 0;
        void *db = NULL, *hb = NULL;
        CHECK_RET(api<T>::geSteinBatchedBS(mb, batch, &dB, &hB));
        CHECK_CUDART(cudaMalloc(&db, dB > 0 ? dB : 1));
        hb = malloc(hB > 0 ? hB : 1);
        const float ms = bench(
            nreps, [&]() { CHECK_CUDART(cudaMemcpy(d_X, hY, mm * batch * sizeof(T), cudaMemcpyHostToDevice)); },
            [&]() { CHECK_RET(api<T>::geSteinBatched(mb, d_A, d_X, batch, db, hb)); });
        printf("%s GeSteinBatched m = %3d batch = %4d  time = %10.2f ms\n", api<T>::name(), mb, batch, ms);
        fflush(stdout);
        CHECK_CUDART(cudaFree(db));
        free(hb);
    }

    CHECK_CUDART(cudaFree(d_A));
    CHECK_CUDART(cudaFree(d_X));
    free(hA);
    free(hY);
}

/*-----------------------------------------------------------------------------
 * usage: benchmark_culme [m] [precisions] [g]
 * the default sweep covers m = 512, 1024, 2048 in single precision (real and
 * complex), pass a precision string like "sdcz" to select the data types,
 * double precision is opt-in since many GPUs only provide severely
 * throttled FP64 throughput, a third argument "g" enables the opt-in
 * CUDA graph mode on a dedicated stream
 *-----------------------------------------------------------------------------*/
int main(int argc, char **argv) {
    srand(42);
    int sizes[] = {512, 1024, 2048};
    int nsizes = 3;
    const char *prec = "sc";
    if (argc > 1) {
        sizes[0] = atoi(argv[1]);
        nsizes = 1;
    }
    if (argc > 2) {
        prec = argv[2];
    }
    cudaStream_t stream = nullptr;
    if (argc > 3 && argv[3][0] == 'g') {
        CHECK_CUDART(cudaStreamCreate(&stream));
        culme_setStream(stream);
        culme_setGraphMode(1);
        printf("CUDA graph mode enabled\n");
    }
    for (int k = 0; k < nsizes; ++k) {
        for (const char *p = prec; *p; ++p) {
            switch (*p) {
                case 's':
                    benchType<float>(sizes[k]);
                    break;
                case 'd':
                    benchType<double>(sizes[k]);
                    break;
                case 'c':
                    benchType<cuComplex>(sizes[k]);
                    break;
                case 'z':
                    benchType<cuDoubleComplex>(sizes[k]);
                    break;
                default:
                    fprintf(stderr, "unknown precision '%c', use a subset of \"sdcz\"\n", *p);
                    return 1;
            }
        }
    }
    for (const char *p = prec; *p; ++p) {
        switch (*p) {
            case 's':
                benchBatched<float>(32, 512);
                break;
            case 'd':
                benchBatched<double>(32, 512);
                break;
            case 'c':
                benchBatched<cuComplex>(32, 512);
                break;
            case 'z':
                benchBatched<cuDoubleComplex>(32, 512);
                break;
            default:
                break;
        }
    }
    if (stream != nullptr) {
        culme_setGraphMode(0);
        culme_setStream(nullptr);
        CHECK_CUDART(cudaStreamDestroy(stream));
    }
    return 0;
}
