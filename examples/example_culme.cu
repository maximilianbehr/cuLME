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
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <type_traits>

#include "culme.h"

/*-----------------------------------------------------------------------------
 * problem sizes and tolerances, a known solution X is generated, the
 * right-hand side is computed on the host and the relative forward error
 * || Xcomputed - X ||_F / || X ||_F is checked
 * m and n are varied by the size sweep in main(), the default pair runs
 * with full output, the sweep prints failures only
 *-----------------------------------------------------------------------------*/
static int m = 70;
static int n = 53;
const double tolsingle = 1e-2;
const double toldouble = 1e-7;

static int g_failed = 0;
static long g_tests = 0;
static int g_quiet = 0;

#define CHECK_CUDART(err)                                                                       \
    do {                                                                                        \
        cudaError_t e = (err);                                                                  \
        if (e != cudaSuccess) {                                                                 \
            fprintf(stderr, "CUDA Error %s in %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
            exit(1);                                                                            \
        }                                                                                       \
    } while (false)

#define CHECK_RET(err)                                                              \
    do {                                                                            \
        int e = (err);                                                              \
        if (e != 0) {                                                               \
            fprintf(stderr, "culme returned %d in %s:%d\n", e, __FILE__, __LINE__); \
            exit(1);                                                                \
        }                                                                           \
    } while (false)

/*-----------------------------------------------------------------------------
 * host helpers for real and complex arithmetic
 *-----------------------------------------------------------------------------*/
template <typename T>
static T ex_make(const double re, const double im) {
    if constexpr (std::is_same<T, cuComplex>::value) {
        (void)im;
        return make_cuComplex((float)re, (float)im);
    } else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
        return make_cuDoubleComplex(re, im);
    } else {
        (void)im;
        return (T)re;
    }
}

template <typename T>
static constexpr bool ex_isComplex(void) {
    return std::is_same<T, cuComplex>::value || std::is_same<T, cuDoubleComplex>::value;
}

static double ex_uniform(void) {
    return 2.0 * ((double)rand() / RAND_MAX) - 1.0;
}

template <typename T>
static T ex_rand(void) {
    if constexpr (ex_isComplex<T>()) {
        return ex_make<T>(ex_uniform(), ex_uniform());
    } else {
        return ex_make<T>(ex_uniform(), 0.0);
    }
}

template <typename T>
static T ex_add(const T a, const T b) {
    if constexpr (std::is_same<T, cuComplex>::value) {
        return cuCaddf(a, b);
    } else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
        return cuCadd(a, b);
    } else {
        return a + b;
    }
}

template <typename T>
static T ex_sub(const T a, const T b) {
    if constexpr (std::is_same<T, cuComplex>::value) {
        return cuCsubf(a, b);
    } else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
        return cuCsub(a, b);
    } else {
        return a - b;
    }
}

template <typename T>
static T ex_mul(const T a, const T b) {
    if constexpr (std::is_same<T, cuComplex>::value) {
        return cuCmulf(a, b);
    } else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
        return cuCmul(a, b);
    } else {
        return a * b;
    }
}

template <typename T>
static T ex_conj(const T a) {
    if constexpr (std::is_same<T, cuComplex>::value) {
        return cuConjf(a);
    } else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
        return cuConj(a);
    } else {
        return a;
    }
}

template <typename T>
static double ex_abs(const T a) {
    if constexpr (std::is_same<T, cuComplex>::value) {
        return cuCabsf(a);
    } else if constexpr (std::is_same<T, cuDoubleComplex>::value) {
        return cuCabs(a);
    } else {
        return fabs((double)a);
    }
}

/*-----------------------------------------------------------------------------
 * host matrix helpers (all matrices column-major with leading dimension)
 * ops are 'N' (none), 'T' (transpose) and 'C' (conjugate transpose)
 *-----------------------------------------------------------------------------*/
template <typename T>
static T ex_at(const T *M, const int ld, const int i, const int j, const char op) {
    if (op == 'N') {
        return M[i + (size_t)j * ld];
    }
    if (op == 'T') {
        return M[j + (size_t)i * ld];
    }
    return ex_conj(M[j + (size_t)i * ld]);
}

/* lazily created handles for the device backed reference computations */
static cublasHandle_t ex_cublas(void) {
    static cublasHandle_t h = NULL;
    if (h == NULL) {
        CHECK_RET((int)cublasCreate(&h));
    }
    return h;
}

static cusolverDnHandle_t ex_cusolver(cusolverDnParams_t *params) {
    static cusolverDnHandle_t h = NULL;
    static cusolverDnParams_t p = NULL;
    if (h == NULL) {
        CHECK_RET((int)cusolverDnCreate(&h));
        CHECK_RET((int)cusolverDnCreateParams(&p));
    }
    *params = p;
    return h;
}

static cublasOperation_t ex_cublasOp(const char op) {
    return (op == 'N') ? CUBLAS_OP_N : ((op == 'T') ? CUBLAS_OP_T : CUBLAS_OP_C);
}

template <typename T>
static cudaDataType_t ex_dataType(void) {
    if constexpr (std::is_same<T, float>::value) {
        return CUDA_R_32F;
    } else if constexpr (std::is_same<T, double>::value) {
        return CUDA_R_64F;
    } else if constexpr (std::is_same<T, cuComplex>::value) {
        return CUDA_C_32F;
    } else {
        return CUDA_C_64F;
    }
}

/* upload a host matrix with leading dimension into a fresh compact device copy */
template <typename T>
static T *ex_devUploadLd(const T *A, const int ldA, const int rows, const int cols) {
    T *d = NULL;
    CHECK_CUDART(cudaMalloc((void **)&d, (size_t)rows * cols * sizeof(T)));
    CHECK_CUDART(cudaMemcpy2D(d, (size_t)rows * sizeof(T), A, (size_t)ldA * sizeof(T),
                              (size_t)rows * sizeof(T), cols, cudaMemcpyHostToDevice));
    return d;
}

/* C += alpha * op(A) * op(B), C is mm-by-nn, the inner dimension is kk
 * runs on the device via cuBLAS, the former naive host loops dominated the
 * runtime of the whole suite while the GPU sat idle */
template <typename T>
static void ex_gemm(const char opA, const char opB, const int mm, const int nn, const int kk, const double alpha,
                    const T *A, const int ldA, const T *B, const int ldB, T *C, const int ldC) {
    if (mm <= 0 || nn <= 0 || kk <= 0) {
        return;
    }
    const int rA = (opA == 'N') ? mm : kk;
    const int cA = (opA == 'N') ? kk : mm;
    const int rB = (opB == 'N') ? kk : nn;
    const int cB = (opB == 'N') ? nn : kk;
    T *dA = ex_devUploadLd<T>(A, ldA, rA, cA);
    T *dB = ex_devUploadLd<T>(B, ldB, rB, cB);
    T *dC = ex_devUploadLd<T>(C, ldC, mm, nn);
    const T a = ex_make<T>(alpha, 0.0);
    const T one = ex_make<T>(1.0, 0.0);
    cublasHandle_t h = ex_cublas();
    const cublasOperation_t oA = ex_cublasOp(opA);
    const cublasOperation_t oB = ex_cublasOp(opB);
    if constexpr (std::is_same<T, float>::value) {
        CHECK_RET((int)cublasSgemm(h, oA, oB, mm, nn, kk, &a, dA, rA, dB, rB, &one, dC, mm));
    } else if constexpr (std::is_same<T, double>::value) {
        CHECK_RET((int)cublasDgemm(h, oA, oB, mm, nn, kk, &a, dA, rA, dB, rB, &one, dC, mm));
    } else if constexpr (std::is_same<T, cuComplex>::value) {
        CHECK_RET((int)cublasCgemm(h, oA, oB, mm, nn, kk, &a, dA, rA, dB, rB, &one, dC, mm));
    } else {
        CHECK_RET((int)cublasZgemm(h, oA, oB, mm, nn, kk, &a, dA, rA, dB, rB, &one, dC, mm));
    }
    CHECK_CUDART(cudaMemcpy2D(C, (size_t)ldC * sizeof(T), dC, (size_t)mm * sizeof(T),
                              (size_t)mm * sizeof(T), nn, cudaMemcpyDeviceToHost));
    CHECK_CUDART(cudaFree(dA));
    CHECK_CUDART(cudaFree(dB));
    CHECK_CUDART(cudaFree(dC));
}

/* acc += alpha * op(L) * X * op(R), L or R may be NULL (identity), X is mm-by-nn */
template <typename T>
static void ex_twoSided(const double alpha, const T *L, const int ldL, const char opL, const T *X, const int ldX,
                        const T *R, const int ldR, const char opR, const int mm, const int nn, T *acc, const int ldAcc) {
    if (mm <= 0 || nn <= 0) {
        return;
    }
    T *tmp = (T *)calloc((size_t)mm * nn, sizeof(T));
    if (L) {
        ex_gemm<T>(opL, 'N', mm, nn, mm, 1.0, L, ldL, X, ldX, tmp, mm);
    } else {
        for (int j = 0; j < nn; ++j) {
            for (int i = 0; i < mm; ++i) {
                tmp[i + (size_t)j * mm] = X[i + (size_t)j * ldX];
            }
        }
    }
    if (R) {
        ex_gemm<T>('N', opR, mm, nn, nn, alpha, tmp, mm, R, ldR, acc, ldAcc);
    } else {
        for (int j = 0; j < nn; ++j) {
            for (int i = 0; i < mm; ++i) {
                acc[i + (size_t)j * ldAcc] = ex_add(acc[i + (size_t)j * ldAcc], ex_mul(ex_make<T>(alpha, 0.0), tmp[i + (size_t)j * mm]));
            }
        }
    }
    free(tmp);
}

template <typename T>
static double ex_fnorm(const int mm, const int nn, const T *A, const int ldA) {
    double s = 0.0;
    for (int j = 0; j < nn; ++j) {
        for (int i = 0; i < mm; ++i) {
            const double a = ex_abs(A[i + (size_t)j * ldA]);
            s += a * a;
        }
    }
    return sqrt(s);
}

template <typename T>
static double ex_relerr(const int mm, const int nn, const T *X, const int ldX, const T *Xref, const int ldXref) {
    double s = 0.0;
    double r = 0.0;
    for (int j = 0; j < nn; ++j) {
        for (int i = 0; i < mm; ++i) {
            const double d = ex_abs(ex_sub(X[i + (size_t)j * ldX], Xref[i + (size_t)j * ldXref]));
            const double x = ex_abs(Xref[i + (size_t)j * ldXref]);
            s += d * d;
            r += x * x;
        }
    }
    return sqrt(s) / sqrt(r);
}

/*-----------------------------------------------------------------------------
 * test matrix generators
 *-----------------------------------------------------------------------------*/

/* random dense matrix scaled by scale */
template <typename T>
static void genDense(const int mm, const int nn, T *A, const int ldA, const double scale) {
    for (int j = 0; j < nn; ++j) {
        for (int i = 0; i < mm; ++i) {
            A[i + (size_t)j * ldA] = ex_mul(ex_make<T>(scale, 0.0), ex_rand<T>());
        }
    }
}

/* upper (quasi-)triangular matrix in Schur form with diagonal entries
 * diagSign * (base + spread * (i + 0.5) / mm), real types get 2x2 bumps if
 * quasi is set, complex types get a perturbed imaginary part on the diagonal */
template <typename T>
static void genTriu(const int mm, T *A, const int ldA, const double diagSign, const double base, const double spread, const bool quasi) {
    const double offScale = 0.5 / sqrt((double)mm);
    for (int j = 0; j < mm; ++j) {
        for (int i = 0; i < mm; ++i) {
            A[i + (size_t)j * ldA] = (i < j) ? ex_mul(ex_make<T>(offScale, 0.0), ex_rand<T>()) : ex_make<T>(0.0, 0.0);
        }
    }
    for (int i = 0; i < mm; ++i) {
        const double d = diagSign * (base + spread * (i + 0.5) / mm);
        if constexpr (ex_isComplex<T>()) {
            A[i + (size_t)i * ldA] = ex_make<T>(d, 0.3 * base * ex_uniform());
        } else {
            A[i + (size_t)i * ldA] = ex_make<T>(d, 0.0);
        }
    }
    if (!ex_isComplex<T>() && quasi) {
        for (int i = 3; i + 1 < mm; i += 5) {
            const double d = diagSign * (base + spread * (i + 0.5) / mm);
            const double e = 0.5 * base;
            A[i + (size_t)i * ldA] = ex_make<T>(d, 0.0);
            A[i + 1 + (size_t)(i + 1) * ldA] = ex_make<T>(d, 0.0);
            A[i + (size_t)(i + 1) * ldA] = ex_make<T>(e, 0.0);
            A[i + 1 + (size_t)i * ldA] = ex_make<T>(-e, 0.0);
        }
    }
}

/* dense stable matrix, all eigenvalues in the open left half plane */
template <typename T>
static void genStable(const int mm, T *A, const int ldA) {
    genDense<T>(mm, mm, A, ldA, 0.5);
    const double s = 1.1 * ex_fnorm(mm, mm, A, ldA);
    for (int i = 0; i < mm; ++i) {
        A[i + (size_t)i * ldA] = ex_sub(A[i + (size_t)i * ldA], ex_make<T>(s, 0.0));
    }
}

/* dense contractive matrix, || A ||_F = 0.5, hence rho(A) <= 0.5 */
template <typename T>
static void genContractive(const int mm, T *A, const int ldA) {
    genDense<T>(mm, mm, A, ldA, 1.0);
    const double s = 0.5 / ex_fnorm(mm, mm, A, ldA);
    for (int j = 0; j < mm; ++j) {
        for (int i = 0; i < mm; ++i) {
            A[i + (size_t)j * ldA] = ex_mul(ex_make<T>(s, 0.0), A[i + (size_t)j * ldA]);
        }
    }
}

/* well-conditioned matrix I + R with || R ||_F = 0.5 */
template <typename T>
static void genWellCond(const int mm, T *A, const int ldA) {
    genContractive<T>(mm, A, ldA);
    for (int i = 0; i < mm; ++i) {
        A[i + (size_t)i * ldA] = ex_add(A[i + (size_t)i * ldA], ex_make<T>(1.0, 0.0));
    }
}

/* C = op(A) * op(B) */
template <typename T>
static void genProduct(const int mm, const char opA, const T *A, const int ldA, const char opB, const T *B, const int ldB, T *C, const int ldC) {
    for (int j = 0; j < mm; ++j) {
        for (int i = 0; i < mm; ++i) {
            C[i + (size_t)j * ldC] = ex_make<T>(0.0, 0.0);
        }
    }
    ex_gemm<T>(opA, opB, mm, mm, mm, 1.0, A, ldA, B, ldB, C, ldC);
}

/*-----------------------------------------------------------------------------
 * device helpers
 *-----------------------------------------------------------------------------*/
template <typename T>
static T *devUpload(const T *h, const size_t elems) {
    T *d = NULL;
    CHECK_CUDART(cudaMalloc((void **)&d, elems * sizeof(T)));
    CHECK_CUDART(cudaMemcpy(d, h, elems * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

static void allocBuffers(const size_t dB, const size_t hB, void **d_buffer, void **h_buffer) {
    CHECK_CUDART(cudaMalloc(d_buffer, dB > 0 ? dB : 1));
    *h_buffer = malloc(hB > 0 ? hB : 1);
}

static void report(const char *type, const char *name, const char transA, const char transB, const double relerr, const double tol) {
    const int ok = (relerr <= tol) && isfinite(relerr);
    g_tests++;
    if (!ok || !g_quiet) {
        printf("%s %-12s m=%4d n=%4d trans=%c%c  relerr = %8.2e  tol = %8.2e  %s\n", type, name, m, n, transA, transB, relerr, tol, ok ? "PASSED" : "FAILED");
    }
    if (!ok) {
        g_failed++;
    }
}

/*-----------------------------------------------------------------------------
 * dispatch of the C API per data type
 *-----------------------------------------------------------------------------*/
template <typename T>
struct api;

#define EX_DEFINE_API(T, P, SR)                                                                                                                                                                                                                                                                            \
    template <>                                                                                                                                                                                                                                                                                            \
    struct api<T> {                                                                                                                                                                                                                                                                                        \
        static const char *name() { return #P; }                                                                                                                                                                                                                                                          \
        static double tol() { return (sizeof(SR) == 4) ? tolsingle : toldouble; }                                                                                                                                                                                                                          \
        static int trSylvBS(int m_, int n_, size_t *d, size_t *h) { return culme_##P##TrSylvBufferSize(m_, n_, d, h); }                                                                                                                                                                                 \
        static int trSylv(char ta, char tb, double s, int m_, int n_, const T *A, int la, const T *B, int lb, T *X, int lx, void *db, void *hb) { return culme_##P##TrSylv(ta, tb, (SR)s, m_, n_, A, la, B, lb, X, lx, db, hb); }                                                                       \
        static int trSylv2BS(int m_, int n_, size_t *d, size_t *h) { return culme_##P##TrSylv2BufferSize(m_, n_, d, h); }                                                                                                                                                                               \
        static int trSylv2(char ta, char tb, double s, int m_, int n_, const T *A, int la, const T *B, int lb, T *X, int lx, void *db, void *hb) { return culme_##P##TrSylv2(ta, tb, (SR)s, m_, n_, A, la, B, lb, X, lx, db, hb); }                                                                     \
        static int trLyapBS(int m_, size_t *d, size_t *h) { return culme_##P##TrLyapBufferSize(m_, d, h); }                                                                                                                                                                                             \
        static int trLyap(char ta, int m_, const T *A, int la, T *X, int lx, void *db, void *hb) { return culme_##P##TrLyap(ta, m_, A, la, X, lx, db, hb); }                                                                                                                                            \
        static int trSteinBS(int m_, size_t *d, size_t *h) { return culme_##P##TrSteinBufferSize(m_, d, h); }                                                                                                                                                                                           \
        static int trStein(char ta, int m_, const T *A, int la, T *X, int lx, void *db, void *hb) { return culme_##P##TrStein(ta, m_, A, la, X, lx, db, hb); }                                                                                                                                          \
        static int tgSylvBS(int m_, int n_, size_t *d, size_t *h) { return culme_##P##TgSylvBufferSize(m_, n_, d, h); }                                                                                                                                                                                 \
        static int tgSylv(char ta, char tb, double s, int m_, int n_, const T *A, int la, const T *B, int lb, const T *C, int lc, const T *D, int ld, T *X, int lx, void *db, void *hb) { return culme_##P##TgSylv(ta, tb, (SR)s, m_, n_, A, la, B, lb, C, lc, D, ld, X, lx, db, hb); }                 \
        static int tgLyapBS(int m_, size_t *d, size_t *h) { return culme_##P##TgLyapBufferSize(m_, d, h); }                                                                                                                                                                                             \
        static int tgLyap(char ta, int m_, const T *A, int la, const T *B, int lb, T *X, int lx, void *db, void *hb) { return culme_##P##TgLyap(ta, m_, A, la, B, lb, X, lx, db, hb); }                                                                                                                 \
        static int tgSteinBS(int m_, size_t *d, size_t *h) { return culme_##P##TgSteinBufferSize(m_, d, h); }                                                                                                                                                                                           \
        static int tgStein(char ta, int m_, const T *A, int la, const T *B, int lb, T *X, int lx, void *db, void *hb) { return culme_##P##TgStein(ta, m_, A, la, B, lb, X, lx, db, hb); }                                                                                                               \
        static int tgCSylvBS(int m_, int n_, size_t *d, size_t *h) { return culme_##P##TgCSylvBufferSize(m_, n_, d, h); }                                                                                                                                                                               \
        static int tgCSylv(char ta, char tb, double s1, double s2, int m_, int n_, const T *A, int la, const T *B, int lb, const T *C, int lc, const T *D, int ld, T *E, int le, T *F, int lf, void *db, void *hb) { return culme_##P##TgCSylv(ta, tb, (SR)s1, (SR)s2, m_, n_, A, la, B, lb, C, lc, D, ld, E, le, F, lf, db, hb); }             \
        static int tgCSylvDualBS(int m_, int n_, size_t *d, size_t *h) { return culme_##P##TgCSylvDualBufferSize(m_, n_, d, h); }                                                                                                                                                                       \
        static int tgCSylvDual(char ta, char tb, double s1, double s2, int m_, int n_, const T *A, int la, const T *B, int lb, const T *C, int lc, const T *D, int ld, T *E, int le, T *F, int lf, void *db, void *hb) { return culme_##P##TgCSylvDual(ta, tb, (SR)s1, (SR)s2, m_, n_, A, la, B, lb, C, lc, D, ld, E, le, F, lf, db, hb); }     \
        static int geLyapBS(int m_, size_t *d, size_t *h) { return culme_##P##GeLyapBufferSize(m_, d, h); }                                                                                                                                                                                             \
        static int geLyap(char ta, int m_, const T *A, int la, T *X, int lx, void *db, void *hb) { return culme_##P##GeLyap(ta, m_, A, la, X, lx, db, hb); }                                                                                                                                            \
        static int geLyapBatchedBS(int m_, int bc, size_t *d, size_t *h) { return culme_##P##GeLyapBatchedBufferSize(m_, bc, d, h); }                                                                                                                                                                   \
        static int geLyapBatched(char ta, int m_, const T *A, int la, long long sa, T *X, int lx, long long sx, int bc, void *db, void *hb) { return culme_##P##GeLyapBatched(ta, m_, A, la, sa, X, lx, sx, bc, db, hb); }                                                                              \
        static int geSylvBatchedBS(int m_, int n_, int bc, size_t *d, size_t *h) { return culme_##P##GeSylvBatchedBufferSize(m_, n_, bc, d, h); }                                                                                                                                                       \
        static int geSylvBatched(char ta, char tb, double s, int m_, int n_, const T *A, int la, long long sa, const T *B, int lb, long long sb, T *X, int lx, long long sx, int bc, void *db, void *hb) { return culme_##P##GeSylvBatched(ta, tb, (SR)s, m_, n_, A, la, sa, B, lb, sb, X, lx, sx, bc, db, hb); }  \
        static int geSteinBatchedBS(int m_, int bc, size_t *d, size_t *h) { return culme_##P##GeSteinBatchedBufferSize(m_, bc, d, h); }                                                                                                                                                                 \
        static int geSteinBatched(char ta, int m_, const T *A, int la, long long sa, T *X, int lx, long long sx, int bc, void *db, void *hb) { return culme_##P##GeSteinBatched(ta, m_, A, la, sa, X, lx, sx, bc, db, hb); }                                                                            \
        static int geSylv2BatchedBS(int m_, int n_, int bc, size_t *d, size_t *h) { return culme_##P##GeSylv2BatchedBufferSize(m_, n_, bc, d, h); }                                                                                                                                                     \
        static int geSylv2Batched(char ta, char tb, double s, int m_, int n_, const T *A, int la, long long sa, const T *B, int lb, long long sb, T *X, int lx, long long sx, int bc, void *db, void *hb) { return culme_##P##GeSylv2Batched(ta, tb, (SR)s, m_, n_, A, la, sa, B, lb, sb, X, lx, sx, bc, db, hb); } \
        static int geSteinBS(int m_, size_t *d, size_t *h) { return culme_##P##GeSteinBufferSize(m_, d, h); }                                                                                                                                                                                           \
        static int geStein(char ta, int m_, const T *A, int la, T *X, int lx, void *db, void *hb) { return culme_##P##GeStein(ta, m_, A, la, X, lx, db, hb); }                                                                                                                                          \
        static int geCAREBS(int m_, size_t *d, size_t *h) { return culme_##P##GeCAREBufferSize(m_, d, h); }                                                                                                                                                                                            \
        static int geCARE(char ta, int m_, const T *A, int la, const T *G, int lg, T *X, int lx, void *db, void *hb) { return culme_##P##GeCARE(ta, m_, A, la, G, lg, X, lx, db, hb); }                                                                                                                \
        static int geDAREBS(int m_, size_t *d, size_t *h) { return culme_##P##GeDAREBufferSize(m_, d, h); }                                                                                                                                                                                            \
        static int geDARE(char ta, int m_, const T *A, int la, const T *G, int lg, T *X, int lx, void *db, void *hb) { return culme_##P##GeDARE(ta, m_, A, la, G, lg, X, lx, db, hb); }                                                                                                                \
        static int geSylvBS(int m_, int n_, size_t *d, size_t *h) { return culme_##P##GeSylvBufferSize(m_, n_, d, h); }                                                                                                                                                                                 \
        static int geSylv(char ta, char tb, double s, int m_, int n_, const T *A, int la, const T *B, int lb, T *X, int lx, void *db, void *hb) { return culme_##P##GeSylv(ta, tb, (SR)s, m_, n_, A, la, B, lb, X, lx, db, hb); }                                                                       \
        static int geSylv2BS(int m_, int n_, size_t *d, size_t *h) { return culme_##P##GeSylv2BufferSize(m_, n_, d, h); }                                                                                                                                                                               \
        static int geSylv2(char ta, char tb, double s, int m_, int n_, const T *A, int la, const T *B, int lb, T *X, int lx, void *db, void *hb) { return culme_##P##GeSylv2(ta, tb, (SR)s, m_, n_, A, la, B, lb, X, lx, db, hb); }                                                                     \
        static int geLyapSchurBS(int m_, size_t *d, size_t *h) { return culme_##P##GeLyapSchurBufferSize(m_, d, h); }                                                                                                                                                                                   \
        static int geLyapSchur(char fa, char ta, int m_, T *A, int la, T *Q, int lq, T *X, int lx, void *db, void *hb) { return culme_##P##GeLyapSchur(fa, ta, m_, A, la, Q, lq, X, lx, db, hb); }                                                                                                      \
        static int geSteinSchurBS(int m_, size_t *d, size_t *h) { return culme_##P##GeSteinSchurBufferSize(m_, d, h); }                                                                                                                                                                                 \
        static int geSteinSchur(char fa, char ta, int m_, T *A, int la, T *Q, int lq, T *X, int lx, void *db, void *hb) { return culme_##P##GeSteinSchur(fa, ta, m_, A, la, Q, lq, X, lx, db, hb); }                                                                                                    \
        static int geSylvSchurBS(int m_, int n_, size_t *d, size_t *h) { return culme_##P##GeSylvSchurBufferSize(m_, n_, d, h); }                                                                                                                                                                       \
        static int geSylvSchur(char fa, char fb, char ta, char tb, double s, int m_, int n_, T *A, int la, T *QA, int lqa, T *B, int lb, T *QB, int lqb, T *X, int lx, void *db, void *hb) { return culme_##P##GeSylvSchur(fa, fb, ta, tb, (SR)s, m_, n_, A, la, QA, lqa, B, lb, QB, lqb, X, lx, db, hb); }   \
        static int geSylv2SchurBS(int m_, int n_, size_t *d, size_t *h) { return culme_##P##GeSylv2SchurBufferSize(m_, n_, d, h); }                                                                                                                                                                     \
        static int geSylv2Schur(char fa, char fb, char ta, char tb, double s, int m_, int n_, T *A, int la, T *QA, int lqa, T *B, int lb, T *QB, int lqb, T *X, int lx, void *db, void *hb) { return culme_##P##GeSylv2Schur(fa, fb, ta, tb, (SR)s, m_, n_, A, la, QA, lqa, B, lb, QB, lqb, X, lx, db, hb); } \
        static int ggLyapBS(int m_, size_t *d, size_t *h) { return culme_##P##GgLyapBufferSize(m_, d, h); }                                                                                                                                                                                             \
        static int ggLyap(char ta, int m_, const T *A, int la, const T *B, int lb, T *X, int lx, void *db, void *hb) { return culme_##P##GgLyap(ta, m_, A, la, B, lb, X, lx, db, hb); }                                                                                                                 \
        static int ggSteinBS(int m_, size_t *d, size_t *h) { return culme_##P##GgSteinBufferSize(m_, d, h); }                                                                                                                                                                                           \
        static int ggStein(char ta, int m_, const T *A, int la, const T *B, int lb, T *X, int lx, void *db, void *hb) { return culme_##P##GgStein(ta, m_, A, la, B, lb, X, lx, db, hb); }                                                                                                               \
        static int ggSylvBS(int m_, int n_, size_t *d, size_t *h) { return culme_##P##GgSylvBufferSize(m_, n_, d, h); }                                                                                                                                                                                 \
        static int ggSylv(char ta, char tb, double s, int m_, int n_, const T *A, int la, const T *B, int lb, const T *C, int lc, const T *D, int ld, T *X, int lx, void *db, void *hb) { return culme_##P##GgSylv(ta, tb, (SR)s, m_, n_, A, la, B, lb, C, lc, D, ld, X, lx, db, hb); }                 \
        static int ggCSylvBS(int m_, int n_, size_t *d, size_t *h) { return culme_##P##GgCSylvBufferSize(m_, n_, d, h); }                                                                                                                                                                               \
        static int ggCSylv(char ta, char tb, double s1, double s2, int m_, int n_, const T *A, int la, const T *B, int lb, const T *C, int lc, const T *D, int ld, T *E, int le, T *F, int lf, void *db, void *hb) { return culme_##P##GgCSylv(ta, tb, (SR)s1, (SR)s2, m_, n_, A, la, B, lb, C, lc, D, ld, E, le, F, lf, db, hb); }             \
        static int ggCSylvDualBS(int m_, int n_, size_t *d, size_t *h) { return culme_##P##GgCSylvDualBufferSize(m_, n_, d, h); }                                                                                                                                                                       \
        static int ggCSylvDual(char ta, char tb, double s1, double s2, int m_, int n_, const T *A, int la, const T *B, int lb, const T *C, int lc, const T *D, int ld, T *E, int le, T *F, int lf, void *db, void *hb) { return culme_##P##GgCSylvDual(ta, tb, (SR)s1, (SR)s2, m_, n_, A, la, B, lb, C, lc, D, ld, E, le, F, lf, db, hb); }     \
        /* GPU residual routines, the device workspace is allocated internally */                                                                                                                                                                                                                          \
        static int sylvResidual(char ta, char tb, double s, int m_, int n_, const T *A, int la, const T *B, int lb, const T *X, int lx, const T *Y, int ly, double *res) {                                                                                                                                 \
            size_t db = 0;                                                                                                                                                                                                                                                                                 \
            culme_##P##SylvResidualBufferSize(m_, n_, &db);                                                                                                                                                                                                                                             \
            void *buf = NULL;                                                                                                                                                                                                                                                                              \
            CHECK_CUDART(cudaMalloc(&buf, db > 0 ? db : 1));                                                                                                                                                                                                                                               \
            SR r = 0;                                                                                                                                                                                                                                                                                      \
            const int ret = culme_##P##SylvResidual(ta, tb, (SR)s, m_, n_, A, la, B, lb, X, lx, Y, ly, &r, buf);                                                                                                                                                                                        \
            CHECK_CUDART(cudaFree(buf));                                                                                                                                                                                                                                                                   \
            *res = (double)r;                                                                                                                                                                                                                                                                              \
            return ret;                                                                                                                                                                                                                                                                                    \
        }                                                                                                                                                                                                                                                                                                  \
        static int sylv2Residual(char ta, char tb, double s, int m_, int n_, const T *A, int la, const T *B, int lb, const T *X, int lx, const T *Y, int ly, double *res) {                                                                                                                                \
            size_t db = 0;                                                                                                                                                                                                                                                                                 \
            culme_##P##Sylv2ResidualBufferSize(m_, n_, &db);                                                                                                                                                                                                                                            \
            void *buf = NULL;                                                                                                                                                                                                                                                                              \
            CHECK_CUDART(cudaMalloc(&buf, db > 0 ? db : 1));                                                                                                                                                                                                                                               \
            SR r = 0;                                                                                                                                                                                                                                                                                      \
            const int ret = culme_##P##Sylv2Residual(ta, tb, (SR)s, m_, n_, A, la, B, lb, X, lx, Y, ly, &r, buf);                                                                                                                                                                                       \
            CHECK_CUDART(cudaFree(buf));                                                                                                                                                                                                                                                                   \
            *res = (double)r;                                                                                                                                                                                                                                                                              \
            return ret;                                                                                                                                                                                                                                                                                    \
        }                                                                                                                                                                                                                                                                                                  \
        static int lyapResidual(char ta, int m_, const T *A, int la, const T *X, int lx, const T *Y, int ly, double *res) {                                                                                                                                                                                \
            size_t db = 0;                                                                                                                                                                                                                                                                                 \
            culme_##P##LyapResidualBufferSize(m_, &db);                                                                                                                                                                                                                                                 \
            void *buf = NULL;                                                                                                                                                                                                                                                                              \
            CHECK_CUDART(cudaMalloc(&buf, db > 0 ? db : 1));                                                                                                                                                                                                                                               \
            SR r = 0;                                                                                                                                                                                                                                                                                      \
            const int ret = culme_##P##LyapResidual(ta, m_, A, la, X, lx, Y, ly, &r, buf);                                                                                                                                                                                                              \
            CHECK_CUDART(cudaFree(buf));                                                                                                                                                                                                                                                                   \
            *res = (double)r;                                                                                                                                                                                                                                                                              \
            return ret;                                                                                                                                                                                                                                                                                    \
        }                                                                                                                                                                                                                                                                                                  \
        static int steinResidual(char ta, int m_, const T *A, int la, const T *X, int lx, const T *Y, int ly, double *res) {                                                                                                                                                                               \
            size_t db = 0;                                                                                                                                                                                                                                                                                 \
            culme_##P##SteinResidualBufferSize(m_, &db);                                                                                                                                                                                                                                                \
            void *buf = NULL;                                                                                                                                                                                                                                                                              \
            CHECK_CUDART(cudaMalloc(&buf, db > 0 ? db : 1));                                                                                                                                                                                                                                               \
            SR r = 0;                                                                                                                                                                                                                                                                                      \
            const int ret = culme_##P##SteinResidual(ta, m_, A, la, X, lx, Y, ly, &r, buf);                                                                                                                                                                                                             \
            CHECK_CUDART(cudaFree(buf));                                                                                                                                                                                                                                                                   \
            *res = (double)r;                                                                                                                                                                                                                                                                              \
            return ret;                                                                                                                                                                                                                                                                                    \
        }                                                                                                                                                                                                                                                                                                  \
        static int gsylvResidual(char ta, char tb, double s, int m_, int n_, const T *A, int la, const T *B, int lb, const T *C, int lc, const T *D, int ld, const T *X, int lx, const T *Y, int ly, double *res) {                                                                                        \
            size_t db = 0;                                                                                                                                                                                                                                                                                 \
            culme_##P##GSylvResidualBufferSize(m_, n_, &db);                                                                                                                                                                                                                                            \
            void *buf = NULL;                                                                                                                                                                                                                                                                              \
            CHECK_CUDART(cudaMalloc(&buf, db > 0 ? db : 1));                                                                                                                                                                                                                                               \
            SR r = 0;                                                                                                                                                                                                                                                                                      \
            const int ret = culme_##P##GSylvResidual(ta, tb, (SR)s, m_, n_, A, la, B, lb, C, lc, D, ld, X, lx, Y, ly, &r, buf);                                                                                                                                                                         \
            CHECK_CUDART(cudaFree(buf));                                                                                                                                                                                                                                                                   \
            *res = (double)r;                                                                                                                                                                                                                                                                              \
            return ret;                                                                                                                                                                                                                                                                                    \
        }                                                                                                                                                                                                                                                                                                  \
        static int glyapResidual(char ta, int m_, const T *A, int la, const T *B, int lb, const T *X, int lx, const T *Y, int ly, double *res) {                                                                                                                                                           \
            size_t db = 0;                                                                                                                                                                                                                                                                                 \
            culme_##P##GLyapResidualBufferSize(m_, &db);                                                                                                                                                                                                                                                \
            void *buf = NULL;                                                                                                                                                                                                                                                                              \
            CHECK_CUDART(cudaMalloc(&buf, db > 0 ? db : 1));                                                                                                                                                                                                                                               \
            SR r = 0;                                                                                                                                                                                                                                                                                      \
            const int ret = culme_##P##GLyapResidual(ta, m_, A, la, B, lb, X, lx, Y, ly, &r, buf);                                                                                                                                                                                                      \
            CHECK_CUDART(cudaFree(buf));                                                                                                                                                                                                                                                                   \
            *res = (double)r;                                                                                                                                                                                                                                                                              \
            return ret;                                                                                                                                                                                                                                                                                    \
        }                                                                                                                                                                                                                                                                                                  \
        static int gsteinResidual(char ta, int m_, const T *A, int la, const T *B, int lb, const T *X, int lx, const T *Y, int ly, double *res) {                                                                                                                                                          \
            size_t db = 0;                                                                                                                                                                                                                                                                                 \
            culme_##P##GSteinResidualBufferSize(m_, &db);                                                                                                                                                                                                                                               \
            void *buf = NULL;                                                                                                                                                                                                                                                                              \
            CHECK_CUDART(cudaMalloc(&buf, db > 0 ? db : 1));                                                                                                                                                                                                                                               \
            SR r = 0;                                                                                                                                                                                                                                                                                      \
            const int ret = culme_##P##GSteinResidual(ta, m_, A, la, B, lb, X, lx, Y, ly, &r, buf);                                                                                                                                                                                                     \
            CHECK_CUDART(cudaFree(buf));                                                                                                                                                                                                                                                                   \
            *res = (double)r;                                                                                                                                                                                                                                                                              \
            return ret;                                                                                                                                                                                                                                                                                    \
        }                                                                                                                                                                                                                                                                                                  \
        static int csylvResidual(char ta, char tb, double s1, double s2, int m_, int n_, const T *A, int la, const T *B, int lb, const T *C, int lc, const T *D, int ld, const T *R, int lr, const T *L, int ll, const T *E, int le, const T *F, int lf, double *res) {                                    \
            size_t db = 0;                                                                                                                                                                                                                                                                                 \
            culme_##P##CSylvResidualBufferSize(m_, n_, &db);                                                                                                                                                                                                                                            \
            void *buf = NULL;                                                                                                                                                                                                                                                                              \
            CHECK_CUDART(cudaMalloc(&buf, db > 0 ? db : 1));                                                                                                                                                                                                                                               \
            SR r = 0;                                                                                                                                                                                                                                                                                      \
            const int ret = culme_##P##CSylvResidual(ta, tb, (SR)s1, (SR)s2, m_, n_, A, la, B, lb, C, lc, D, ld, R, lr, L, ll, E, le, F, lf, &r, buf);                                                                                                                                                  \
            CHECK_CUDART(cudaFree(buf));                                                                                                                                                                                                                                                                   \
            *res = (double)r;                                                                                                                                                                                                                                                                              \
            return ret;                                                                                                                                                                                                                                                                                    \
        }                                                                                                                                                                                                                                                                                                  \
        static int csylvDualResidual(char ta, char tb, double s1, double s2, int m_, int n_, const T *A, int la, const T *B, int lb, const T *C, int lc, const T *D, int ld, const T *R, int lr, const T *L, int ll, const T *E, int le, const T *F, int lf, double *res) {                                \
            size_t db = 0;                                                                                                                                                                                                                                                                                 \
            culme_##P##CSylvDualResidualBufferSize(m_, n_, &db);                                                                                                                                                                                                                                        \
            void *buf = NULL;                                                                                                                                                                                                                                                                              \
            CHECK_CUDART(cudaMalloc(&buf, db > 0 ? db : 1));                                                                                                                                                                                                                                               \
            SR r = 0;                                                                                                                                                                                                                                                                                      \
            const int ret = culme_##P##CSylvDualResidual(ta, tb, (SR)s1, (SR)s2, m_, n_, A, la, B, lb, C, lc, D, ld, R, lr, L, ll, E, le, F, lf, &r, buf);                                                                                                                                              \
            CHECK_CUDART(cudaFree(buf));                                                                                                                                                                                                                                                                   \
            *res = (double)r;                                                                                                                                                                                                                                                                              \
            return ret;                                                                                                                                                                                                                                                                                    \
        }                                                                                                                                                                                                                                                                                                  \
    };

EX_DEFINE_API(float, s, float)
EX_DEFINE_API(double, d, double)
EX_DEFINE_API(cuComplex, c, float)
EX_DEFINE_API(cuDoubleComplex, z, double)

/* op character corresponding to op1(M) and to op1(M)^H */
template <typename T>
static char ex_op(const char trans) {
    return (trans == 'N') ? 'N' : (ex_isComplex<T>() ? 'C' : 'T');
}

template <typename T>
static char ex_opH(const char trans) {
    return (trans == 'N') ? 'C' : 'N';
}

/*-----------------------------------------------------------------------------
 * generic test runner for the non-coupled equations
 *   alphaL1 * op(L1) X op(R1) + alphaL2 * op(L2) X op(R2) = Y
 * the slots are host matrices (or NULL for the identity)
 *-----------------------------------------------------------------------------*/
template <typename T, typename SolveFn, typename ResidFn>
static void runNonCoupled(const char *name, const char transA, const char transB, const int mm, const int nn,
                          const double a1, const T *L1, const char opL1, const T *R1, const char opR1,
                          const double a2, const T *L2, const char opL2, const T *R2, const char opR2,
                          const int ld, SolveFn solve, ResidFn resid) {
    T *X = (T *)malloc((size_t)ld * nn * sizeof(T));
    T *Y = (T *)calloc((size_t)ld * nn, sizeof(T));
    genDense<T>(mm, nn, X, ld, 1.0);
    ex_twoSided<T>(a1, L1, ld, opL1, X, ld, R1, ld, opR1, mm, nn, Y, ld);
    ex_twoSided<T>(a2, L2, ld, opL2, X, ld, R2, ld, opR2, mm, nn, Y, ld);

    T *d_X = devUpload<T>(Y, (size_t)ld * nn);
    CHECK_RET(solve(d_X, ld));
    T *Xc = (T *)malloc((size_t)ld * nn * sizeof(T));
    CHECK_CUDART(cudaMemcpy(Xc, d_X, (size_t)ld * nn * sizeof(T), cudaMemcpyDeviceToHost));
    report(api<T>::name(), name, transA, transB, ex_relerr<T>(mm, nn, Xc, ld, X, ld), api<T>::tol());

    /* GPU residual of the computed solution against the original right-hand side */
    T *d_Y = devUpload<T>(Y, (size_t)ld * nn);
    double res = -1.0;
    CHECK_RET(resid(d_X, ld, d_Y, ld, &res));
    char resName[64];
    snprintf(resName, sizeof(resName), "%sRes", name);
    report(api<T>::name(), resName, transA, transB, res, api<T>::tol());
    CHECK_CUDART(cudaFree(d_Y));

    CHECK_CUDART(cudaFree(d_X));
    free(X);
    free(Y);
    free(Xc);
}

/*-----------------------------------------------------------------------------
 * tests for all equations of one data type
 *-----------------------------------------------------------------------------*/
template <typename T>
static void testType(void) {
    const int mx = (m > n) ? m : n;
    const int ld = mx + 3; /* padded leading dimension for all matrices */
    const char tN = 'N';
    const char tT = ex_isComplex<T>() ? 'C' : 'T';

    T *A = (T *)malloc((size_t)ld * mx * sizeof(T));
    T *B = (T *)malloc((size_t)ld * mx * sizeof(T));
    T *C = (T *)malloc((size_t)ld * mx * sizeof(T));
    T *D = (T *)malloc((size_t)ld * mx * sizeof(T));
    T *S = (T *)malloc((size_t)ld * mx * sizeof(T));
    T *S2 = (T *)malloc((size_t)ld * mx * sizeof(T));

    for (int it = 0; it < 2; ++it) {
        const char t = (it == 0) ? tN : tT;
        const char op = ex_op<T>(t);
        const char opH = ex_opH<T>(t);

        /* ----- TRSYLV: op(A) X + X op(B) = Y, A and B stable triangular ----- */
        {
            genTriu<T>(m, A, ld, -1.0, 0.5, 1.0, true);
            genTriu<T>(n, B, ld, -1.0, 0.5, 1.0, true);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_B = devUpload<T>(B, (size_t)ld * n);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::trSylvBS(m, n, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("TrSylv", t, t, m, n, 1.0, A, op, NULL, 'N', 1.0, NULL, 'N', B, op, ld,
                             [&](T *d_X, int lx) { return api<T>::trSylv(t, t, 1.0, m, n, d_A, ld, d_B, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::sylvResidual(t, t, 1.0, m, n, d_A, ld, d_B, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- TRSYLV2: op(A) X op(B) + X = Y, A and B contractive triangular ----- */
        {
            genTriu<T>(m, A, ld, -1.0, 0.3, 0.6, true);
            genTriu<T>(n, B, ld, -1.0, 0.3, 0.6, true);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_B = devUpload<T>(B, (size_t)ld * n);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::trSylv2BS(m, n, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("TrSylv2", t, t, m, n, 1.0, A, op, B, op, 1.0, NULL, 'N', NULL, 'N', ld,
                             [&](T *d_X, int lx) { return api<T>::trSylv2(t, t, 1.0, m, n, d_A, ld, d_B, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::sylv2Residual(t, t, 1.0, m, n, d_A, ld, d_B, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- TRLYAP: op(A) X + X op(A)^H = Y, A stable triangular ----- */
        {
            genTriu<T>(m, A, ld, -1.0, 0.5, 1.0, true);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::trLyapBS(m, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("TrLyap", t, ' ', m, m, 1.0, A, op, NULL, 'N', 1.0, NULL, 'N', A, opH, ld,
                             [&](T *d_X, int lx) { return api<T>::trLyap(t, m, d_A, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::lyapResidual(t, m, d_A, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- TRSTEIN: op(A) X op(A)^H - X = Y, A contractive triangular ----- */
        {
            genTriu<T>(m, A, ld, -1.0, 0.3, 0.6, true);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::trSteinBS(m, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("TrStein", t, ' ', m, m, 1.0, A, op, A, opH, -1.0, NULL, 'N', NULL, 'N', ld,
                             [&](T *d_X, int lx) { return api<T>::trStein(t, m, d_A, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::steinResidual(t, m, d_A, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- TGSYLV: op(A) X op(B) + op(C) X op(D) = Y ----- */
        {
            genTriu<T>(m, A, ld, -1.0, 0.5, 1.0, true);
            genTriu<T>(n, B, ld, -1.0, 0.5, 1.0, true);
            genTriu<T>(m, C, ld, 1.0, 0.5, 1.0, false);
            genTriu<T>(n, D, ld, 1.0, 0.5, 1.0, false);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_B = devUpload<T>(B, (size_t)ld * n);
            T *d_C = devUpload<T>(C, (size_t)ld * m);
            T *d_D = devUpload<T>(D, (size_t)ld * n);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::tgSylvBS(m, n, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("TgSylv", t, t, m, n, 1.0, A, op, B, op, 1.0, C, op, D, op, ld,
                             [&](T *d_X, int lx) { return api<T>::tgSylv(t, t, 1.0, m, n, d_A, ld, d_B, ld, d_C, ld, d_D, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::gsylvResidual(t, t, 1.0, m, n, d_A, ld, d_B, ld, d_C, ld, d_D, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(d_C));
            CHECK_CUDART(cudaFree(d_D));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- TGLYAP: op(A) X op(B)^H + op(B) X op(A)^H = Y ----- */
        {
            genTriu<T>(m, A, ld, -1.0, 0.5, 1.0, true);
            genTriu<T>(m, B, ld, 1.0, 0.5, 1.0, false);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_B = devUpload<T>(B, (size_t)ld * m);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::tgLyapBS(m, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("TgLyap", t, ' ', m, m, 1.0, A, op, B, opH, 1.0, B, op, A, opH, ld,
                             [&](T *d_X, int lx) { return api<T>::tgLyap(t, m, d_A, ld, d_B, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::glyapResidual(t, m, d_A, ld, d_B, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- TGSTEIN: op(A) X op(A)^H - op(B) X op(B)^H = Y ----- */
        {
            genTriu<T>(m, A, ld, -1.0, 0.3, 0.6, true);
            genTriu<T>(m, B, ld, 1.0, 1.2, 0.8, false);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_B = devUpload<T>(B, (size_t)ld * m);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::tgSteinBS(m, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("TgStein", t, ' ', m, m, 1.0, A, op, A, opH, -1.0, B, op, B, opH, ld,
                             [&](T *d_X, int lx) { return api<T>::tgStein(t, m, d_A, ld, d_B, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::gsteinResidual(t, m, d_A, ld, d_B, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- TGCSYLV / TGCSYLV_DUAL ----- */
        for (int dual = 0; dual < 2; ++dual) {
            genTriu<T>(m, A, ld, -1.0, 0.5, 1.0, true);
            genTriu<T>(n, B, ld, 1.0, 0.5, 1.0, true);
            genTriu<T>(m, C, ld, 1.0, 0.5, 1.0, false);
            genTriu<T>(n, D, ld, 1.0, 0.5, 1.0, false);
            T *R = (T *)malloc((size_t)ld * n * sizeof(T));
            T *L = (T *)malloc((size_t)ld * n * sizeof(T));
            T *E = (T *)calloc((size_t)ld * n, sizeof(T));
            T *F = (T *)calloc((size_t)ld * n, sizeof(T));
            genDense<T>(m, n, R, ld, 1.0);
            genDense<T>(m, n, L, ld, 1.0);
            if (!dual) {
                /* E = op(A) R + L op(B), F = op(C) R + L op(D) */
                ex_twoSided<T>(1.0, A, ld, op, R, ld, NULL, ld, 'N', m, n, E, ld);
                ex_twoSided<T>(1.0, NULL, ld, 'N', L, ld, B, ld, op, m, n, E, ld);
                ex_twoSided<T>(1.0, C, ld, op, R, ld, NULL, ld, 'N', m, n, F, ld);
                ex_twoSided<T>(1.0, NULL, ld, 'N', L, ld, D, ld, op, m, n, F, ld);
            } else {
                /* E = op(A)^H R + op(C)^H L, F = R op(B)^H + L op(D)^H */
                ex_twoSided<T>(1.0, A, ld, opH, R, ld, NULL, ld, 'N', m, n, E, ld);
                ex_twoSided<T>(1.0, C, ld, opH, L, ld, NULL, ld, 'N', m, n, E, ld);
                ex_twoSided<T>(1.0, NULL, ld, 'N', R, ld, B, ld, opH, m, n, F, ld);
                ex_twoSided<T>(1.0, NULL, ld, 'N', L, ld, D, ld, opH, m, n, F, ld);
            }
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_B = devUpload<T>(B, (size_t)ld * n);
            T *d_C = devUpload<T>(C, (size_t)ld * m);
            T *d_D = devUpload<T>(D, (size_t)ld * n);
            T *d_E = devUpload<T>(E, (size_t)ld * n);
            T *d_F = devUpload<T>(F, (size_t)ld * n);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            if (!dual) {
                CHECK_RET(api<T>::tgCSylvBS(m, n, &dB, &hB));
                allocBuffers(dB, hB, &db, &hb);
                CHECK_RET(api<T>::tgCSylv(t, t, 1.0, 1.0, m, n, d_A, ld, d_B, ld, d_C, ld, d_D, ld, d_E, ld, d_F, ld, db, hb));
            } else {
                CHECK_RET(api<T>::tgCSylvDualBS(m, n, &dB, &hB));
                allocBuffers(dB, hB, &db, &hb);
                CHECK_RET(api<T>::tgCSylvDual(t, t, 1.0, 1.0, m, n, d_A, ld, d_B, ld, d_C, ld, d_D, ld, d_E, ld, d_F, ld, db, hb));
            }
            T *Rc = (T *)malloc((size_t)ld * n * sizeof(T));
            T *Lc = (T *)malloc((size_t)ld * n * sizeof(T));
            CHECK_CUDART(cudaMemcpy(Rc, d_E, (size_t)ld * n * sizeof(T), cudaMemcpyDeviceToHost));
            CHECK_CUDART(cudaMemcpy(Lc, d_F, (size_t)ld * n * sizeof(T), cudaMemcpyDeviceToHost));
            const double errR = ex_relerr<T>(m, n, Rc, ld, R, ld);
            const double errL = ex_relerr<T>(m, n, Lc, ld, L, ld);
            report(api<T>::name(), dual ? "TgCSylvDual" : "TgCSylv", t, t, (errR > errL) ? errR : errL, api<T>::tol());
            {
                /* GPU residual: d_E/d_F hold the solutions R/L, re-upload the right-hand sides */
                T *d_E0 = devUpload<T>(E, (size_t)ld * n);
                T *d_F0 = devUpload<T>(F, (size_t)ld * n);
                double res = -1.0;
                if (!dual) {
                    CHECK_RET(api<T>::csylvResidual(t, t, 1.0, 1.0, m, n, d_A, ld, d_B, ld, d_C, ld, d_D, ld, d_E, ld, d_F, ld, d_E0, ld, d_F0, ld, &res));
                } else {
                    CHECK_RET(api<T>::csylvDualResidual(t, t, 1.0, 1.0, m, n, d_A, ld, d_B, ld, d_C, ld, d_D, ld, d_E, ld, d_F, ld, d_E0, ld, d_F0, ld, &res));
                }
                report(api<T>::name(), dual ? "TgCSylvDualRes" : "TgCSylvRes", t, t, res, api<T>::tol());
                CHECK_CUDART(cudaFree(d_E0));
                CHECK_CUDART(cudaFree(d_F0));
            }
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(d_C));
            CHECK_CUDART(cudaFree(d_D));
            CHECK_CUDART(cudaFree(d_E));
            CHECK_CUDART(cudaFree(d_F));
            CHECK_CUDART(cudaFree(db));
            free(hb);
            free(R);
            free(L);
            free(E);
            free(F);
            free(Rc);
            free(Lc);
        }

        /* ----- GELYAP: op(A) X + X op(A)^H = Y, A dense stable ----- */
        {
            genStable<T>(m, A, ld);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::geLyapBS(m, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("GeLyap", t, ' ', m, m, 1.0, A, op, NULL, 'N', 1.0, NULL, 'N', A, opH, ld,
                             [&](T *d_X, int lx) { return api<T>::geLyap(t, m, d_A, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::lyapResidual(t, m, d_A, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- GESTEIN: op(A) X op(A)^H - X = Y, A dense contractive ----- */
        {
            genContractive<T>(m, A, ld);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::geSteinBS(m, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("GeStein", t, ' ', m, m, 1.0, A, op, A, opH, -1.0, NULL, 'N', NULL, 'N', ld,
                             [&](T *d_X, int lx) { return api<T>::geStein(t, m, d_A, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::steinResidual(t, m, d_A, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- GESYLV: op(A) X + X op(B) = Y, A and B dense stable ----- */
        {
            genStable<T>(m, A, ld);
            genStable<T>(n, B, ld);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_B = devUpload<T>(B, (size_t)ld * n);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::geSylvBS(m, n, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("GeSylv", t, t, m, n, 1.0, A, op, NULL, 'N', 1.0, NULL, 'N', B, op, ld,
                             [&](T *d_X, int lx) { return api<T>::geSylv(t, t, 1.0, m, n, d_A, ld, d_B, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::sylvResidual(t, t, 1.0, m, n, d_A, ld, d_B, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- GESYLV2: op(A) X op(B) - X = Y, A and B dense contractive ----- */
        {
            genContractive<T>(m, A, ld);
            genContractive<T>(n, B, ld);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_B = devUpload<T>(B, (size_t)ld * n);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::geSylv2BS(m, n, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("GeSylv2", t, t, m, n, 1.0, A, op, B, op, -1.0, NULL, 'N', NULL, 'N', ld,
                             [&](T *d_X, int lx) { return api<T>::geSylv2(t, t, -1.0, m, n, d_A, ld, d_B, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::sylv2Residual(t, t, -1.0, m, n, d_A, ld, d_B, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- GGLYAP: op(A) X op(B)^H + op(B) X op(A)^H = Y, A = B S with S stable ----- */
        {
            genWellCond<T>(m, B, ld);
            genStable<T>(m, S, ld);
            genProduct<T>(m, 'N', B, ld, 'N', S, ld, A, ld);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_B = devUpload<T>(B, (size_t)ld * m);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::ggLyapBS(m, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("GgLyap", t, ' ', m, m, 1.0, A, op, B, opH, 1.0, B, op, A, opH, ld,
                             [&](T *d_X, int lx) { return api<T>::ggLyap(t, m, d_A, ld, d_B, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::glyapResidual(t, m, d_A, ld, d_B, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- GGSTEIN: op(A) X op(A)^H - op(B) X op(B)^H = Y, A = B S with S contractive ----- */
        {
            genWellCond<T>(m, B, ld);
            genContractive<T>(m, S, ld);
            genProduct<T>(m, 'N', B, ld, 'N', S, ld, A, ld);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_B = devUpload<T>(B, (size_t)ld * m);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::ggSteinBS(m, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("GgStein", t, ' ', m, m, 1.0, A, op, A, opH, -1.0, B, op, B, opH, ld,
                             [&](T *d_X, int lx) { return api<T>::ggStein(t, m, d_A, ld, d_B, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::gsteinResidual(t, m, d_A, ld, d_B, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- GGSYLV: op(A) X op(B) + op(C) X op(D) = Y
         * A = C SA (SA stable), D = SD B (SD stable) so that the pencil
         * eigenvalues lie in the same open half plane ----- */
        {
            genWellCond<T>(m, C, ld);
            genStable<T>(m, S, ld);
            genProduct<T>(m, 'N', C, ld, 'N', S, ld, A, ld);
            genWellCond<T>(n, B, ld);
            genStable<T>(n, S2, ld);
            genProduct<T>(n, 'N', S2, ld, 'N', B, ld, D, ld);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_B = devUpload<T>(B, (size_t)ld * n);
            T *d_C = devUpload<T>(C, (size_t)ld * m);
            T *d_D = devUpload<T>(D, (size_t)ld * n);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::ggSylvBS(m, n, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("GgSylv", t, t, m, n, 1.0, A, op, B, op, 1.0, C, op, D, op, ld,
                             [&](T *d_X, int lx) { return api<T>::ggSylv(t, t, 1.0, m, n, d_A, ld, d_B, ld, d_C, ld, d_D, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::gsylvResidual(t, t, 1.0, m, n, d_A, ld, d_B, ld, d_C, ld, d_D, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(d_C));
            CHECK_CUDART(cudaFree(d_D));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- GGCSYLV / GGCSYLV_DUAL ----- */
        for (int dual = 0; dual < 2; ++dual) {
            if (!dual) {
                /* A = C SA, D = B SD with SA, SD contractive so that
                 * rho(C^-1 A) rho(B^-1 D) < 1 */
                genWellCond<T>(m, C, ld);
                genContractive<T>(m, S, ld);
                genProduct<T>(m, 'N', C, ld, 'N', S, ld, A, ld);
                genWellCond<T>(n, B, ld);
                genContractive<T>(n, S2, ld);
                genProduct<T>(n, 'N', B, ld, 'N', S2, ld, D, ld);
            } else {
                /* C = SC^H A, B = D SB^H with SC, SB contractive so that
                 * rho(A^-H C^H) rho(B^H D^-H) < 1 */
                genWellCond<T>(m, A, ld);
                genContractive<T>(m, S, ld);
                genProduct<T>(m, 'C', S, ld, 'N', A, ld, C, ld);
                genWellCond<T>(n, D, ld);
                genContractive<T>(n, S2, ld);
                genProduct<T>(n, 'N', D, ld, 'C', S2, ld, B, ld);
            }
            T *R = (T *)malloc((size_t)ld * n * sizeof(T));
            T *L = (T *)malloc((size_t)ld * n * sizeof(T));
            T *E = (T *)calloc((size_t)ld * n, sizeof(T));
            T *F = (T *)calloc((size_t)ld * n, sizeof(T));
            genDense<T>(m, n, R, ld, 1.0);
            genDense<T>(m, n, L, ld, 1.0);
            if (!dual) {
                ex_twoSided<T>(1.0, A, ld, op, R, ld, NULL, ld, 'N', m, n, E, ld);
                ex_twoSided<T>(1.0, NULL, ld, 'N', L, ld, B, ld, op, m, n, E, ld);
                ex_twoSided<T>(1.0, C, ld, op, R, ld, NULL, ld, 'N', m, n, F, ld);
                ex_twoSided<T>(1.0, NULL, ld, 'N', L, ld, D, ld, op, m, n, F, ld);
            } else {
                ex_twoSided<T>(1.0, A, ld, opH, R, ld, NULL, ld, 'N', m, n, E, ld);
                ex_twoSided<T>(1.0, C, ld, opH, L, ld, NULL, ld, 'N', m, n, E, ld);
                ex_twoSided<T>(1.0, NULL, ld, 'N', R, ld, B, ld, opH, m, n, F, ld);
                ex_twoSided<T>(1.0, NULL, ld, 'N', L, ld, D, ld, opH, m, n, F, ld);
            }
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_B = devUpload<T>(B, (size_t)ld * n);
            T *d_C = devUpload<T>(C, (size_t)ld * m);
            T *d_D = devUpload<T>(D, (size_t)ld * n);
            T *d_E = devUpload<T>(E, (size_t)ld * n);
            T *d_F = devUpload<T>(F, (size_t)ld * n);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            if (!dual) {
                CHECK_RET(api<T>::ggCSylvBS(m, n, &dB, &hB));
                allocBuffers(dB, hB, &db, &hb);
                CHECK_RET(api<T>::ggCSylv(t, t, 1.0, 1.0, m, n, d_A, ld, d_B, ld, d_C, ld, d_D, ld, d_E, ld, d_F, ld, db, hb));
            } else {
                CHECK_RET(api<T>::ggCSylvDualBS(m, n, &dB, &hB));
                allocBuffers(dB, hB, &db, &hb);
                CHECK_RET(api<T>::ggCSylvDual(t, t, 1.0, 1.0, m, n, d_A, ld, d_B, ld, d_C, ld, d_D, ld, d_E, ld, d_F, ld, db, hb));
            }
            T *Rc = (T *)malloc((size_t)ld * n * sizeof(T));
            T *Lc = (T *)malloc((size_t)ld * n * sizeof(T));
            CHECK_CUDART(cudaMemcpy(Rc, d_E, (size_t)ld * n * sizeof(T), cudaMemcpyDeviceToHost));
            CHECK_CUDART(cudaMemcpy(Lc, d_F, (size_t)ld * n * sizeof(T), cudaMemcpyDeviceToHost));
            const double errR = ex_relerr<T>(m, n, Rc, ld, R, ld);
            const double errL = ex_relerr<T>(m, n, Lc, ld, L, ld);
            report(api<T>::name(), dual ? "GgCSylvDual" : "GgCSylv", t, t, (errR > errL) ? errR : errL, api<T>::tol());
            {
                /* GPU residual: d_E/d_F hold the solutions R/L, re-upload the right-hand sides */
                T *d_E0 = devUpload<T>(E, (size_t)ld * n);
                T *d_F0 = devUpload<T>(F, (size_t)ld * n);
                double res = -1.0;
                if (!dual) {
                    CHECK_RET(api<T>::csylvResidual(t, t, 1.0, 1.0, m, n, d_A, ld, d_B, ld, d_C, ld, d_D, ld, d_E, ld, d_F, ld, d_E0, ld, d_F0, ld, &res));
                } else {
                    CHECK_RET(api<T>::csylvDualResidual(t, t, 1.0, 1.0, m, n, d_A, ld, d_B, ld, d_C, ld, d_D, ld, d_E, ld, d_F, ld, d_E0, ld, d_F0, ld, &res));
                }
                report(api<T>::name(), dual ? "GgCSylvDualRes" : "GgCSylvRes", t, t, res, api<T>::tol());
                CHECK_CUDART(cudaFree(d_E0));
                CHECK_CUDART(cudaFree(d_F0));
            }
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(d_C));
            CHECK_CUDART(cudaFree(d_D));
            CHECK_CUDART(cudaFree(d_E));
            CHECK_CUDART(cudaFree(d_F));
            CHECK_CUDART(cudaFree(db));
            free(hb);
            free(R);
            free(L);
            free(E);
            free(F);
            free(Rc);
            free(Lc);
        }
    }

    free(A);
    free(B);
    free(C);
    free(D);
    free(S);
    free(S2);
}

/*-----------------------------------------------------------------------------
 * Schur frontend tests (all four types): the coefficient spectra are split
 * into two real clusters around fLo * s and fHi * s with s = 1.1 ||R||_F,
 * such matrices violate the spectral requirements of the sign/Smith based
 * Ge* solvers (no common half plane, not contractive) but stay solvable
 *-----------------------------------------------------------------------------*/
template <typename T>
static void genMixed(const int mm, T *A, const int ldA, const double fLo, const double fHi) {
    genDense<T>(mm, mm, A, ldA, 0.5);
    const double s = 1.1 * ex_fnorm<T>(mm, mm, A, ldA);
    for (int i = 0; i < mm; ++i) {
        A[i + (size_t)i * ldA] = ex_add(A[i + (size_t)i * ldA], ex_make<T>(((i % 2 == 0) ? fLo : fHi) * s, 0.0));
    }
}

template <typename T>
static void testSchurFrontendsType(void) {
    const int mx = (m > n) ? m : n;
    const int ld = mx + 3;
    T *A = (T *)malloc((size_t)ld * m * sizeof(T));
    T *B = (T *)malloc((size_t)ld * n * sizeof(T));
    T *d_Q = NULL;
    T *d_QB = NULL;
    CHECK_CUDART(cudaMalloc((void **)&d_Q, (size_t)ld * m * sizeof(T)));
    CHECK_CUDART(cudaMalloc((void **)&d_QB, (size_t)ld * n * sizeof(T)));

    for (int it = 0; it < 2; ++it) {
        const char t = (it == 0) ? 'N' : (ex_isComplex<T>() ? 'C' : 'T');
        const char op = t;
        const char opH = ex_opH<T>(t);

        /* ----- GELYAPSCHUR: mixed spectrum, eigenvalue sums stay off zero ----- */
        {
            genMixed<T>(m, A, ld, 3.0, -6.0);
            T *d_A = devUpload<T>(A, (size_t)ld * m);  /* factorized in place */
            T *d_A0 = devUpload<T>(A, (size_t)ld * m); /* pristine copy for the residual */
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::geLyapSchurBS(m, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("GeLyapSchur", t, ' ', m, m, 1.0, A, op, NULL, 'N', 1.0, NULL, 'N', A, opH, ld,
                             [&](T *d_X, int lx) { return api<T>::geLyapSchur('N', t, m, d_A, ld, d_Q, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::lyapResidual(t, m, d_A0, ld, d_Xc, lx, d_Y, ly, res); });

            /* repeated solve with the cached factorization (fact = 'F') */
            runNonCoupled<T>("GeLyapSchurF", t, ' ', m, m, 1.0, A, op, NULL, 'N', 1.0, NULL, 'N', A, opH, ld,
                             [&](T *d_X, int lx) { return api<T>::geLyapSchur('F', t, m, d_A, ld, d_Q, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::lyapResidual(t, m, d_A0, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_A0));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- GESTEINSCHUR: |lambda| >> 1, eigenvalue products stay off one ----- */
        {
            genMixed<T>(m, A, ld, 3.0, -6.0);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_A0 = devUpload<T>(A, (size_t)ld * m);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::geSteinSchurBS(m, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("GeSteinSchur", t, ' ', m, m, 1.0, A, op, A, opH, -1.0, NULL, 'N', NULL, 'N', ld,
                             [&](T *d_X, int lx) { return api<T>::geSteinSchur('N', t, m, d_A, ld, d_Q, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::steinResidual(t, m, d_A0, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_A0));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- GESYLVSCHUR: mixed spectra, lambda(A) + lambda(B) off zero ----- */
        {
            genMixed<T>(m, A, ld, 3.0, -6.0);
            genMixed<T>(n, B, ld, 2.0, -9.0);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_A0 = devUpload<T>(A, (size_t)ld * m);
            T *d_B = devUpload<T>(B, (size_t)ld * n);
            T *d_B0 = devUpload<T>(B, (size_t)ld * n);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::geSylvSchurBS(m, n, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("GeSylvSchur", t, t, m, n, 1.0, A, op, NULL, 'N', 1.0, NULL, 'N', B, op, ld,
                             [&](T *d_X, int lx) { return api<T>::geSylvSchur('N', 'N', t, t, 1.0, m, n, d_A, ld, d_Q, ld, d_B, ld, d_QB, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::sylvResidual(t, t, 1.0, m, n, d_A0, ld, d_B0, ld, d_Xc, lx, d_Y, ly, res); });

            /* repeated solve with both cached factorizations */
            runNonCoupled<T>("GeSylvSchurF", t, t, m, n, 1.0, A, op, NULL, 'N', 1.0, NULL, 'N', B, op, ld,
                             [&](T *d_X, int lx) { return api<T>::geSylvSchur('F', 'F', t, t, 1.0, m, n, d_A, ld, d_Q, ld, d_B, ld, d_QB, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::sylvResidual(t, t, 1.0, m, n, d_A0, ld, d_B0, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_A0));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(d_B0));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- GESYLV2SCHUR: lambda(A) lambda(B) far from one ----- */
        {
            genMixed<T>(m, A, ld, 3.0, -6.0);
            genMixed<T>(n, B, ld, 2.0, -9.0);
            T *d_A = devUpload<T>(A, (size_t)ld * m);
            T *d_A0 = devUpload<T>(A, (size_t)ld * m);
            T *d_B = devUpload<T>(B, (size_t)ld * n);
            T *d_B0 = devUpload<T>(B, (size_t)ld * n);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::geSylv2SchurBS(m, n, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runNonCoupled<T>("GeSylv2Schur", t, t, m, n, 1.0, A, op, B, op, -1.0, NULL, 'N', NULL, 'N', ld,
                             [&](T *d_X, int lx) { return api<T>::geSylv2Schur('N', 'N', t, t, -1.0, m, n, d_A, ld, d_Q, ld, d_B, ld, d_QB, ld, d_X, lx, db, hb); },
                             [&](const T *d_Xc, int lx, const T *d_Y, int ly, double *res) { return api<T>::sylv2Residual(t, t, -1.0, m, n, d_A0, ld, d_B0, ld, d_Xc, lx, d_Y, ly, res); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_A0));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(d_B0));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }
    }

    CHECK_CUDART(cudaFree(d_Q));
    CHECK_CUDART(cudaFree(d_QB));
    free(A);
    free(B);
}

static void testSchurFrontends(void) {
    testSchurFrontendsType<float>();
    testSchurFrontendsType<double>();
    testSchurFrontendsType<cuComplex>();
    testSchurFrontendsType<cuDoubleComplex>();
}

/*-----------------------------------------------------------------------------
 * edge cases: empty problems, argument validation and defect inputs,
 * representative routines from every solver family are exercised
 *-----------------------------------------------------------------------------*/
static void checkEdge(const char *name, const int ret, const int expectZero) {
    const int ok = expectZero ? (ret == 0) : (ret != 0);
    g_tests++;
    if (!ok || !g_quiet) {
        printf("edge %-28s ret = %2d  %s\n", name, ret, ok ? "PASSED" : "FAILED");
    }
    if (!ok) {
        g_failed++;
    }
}

static void testEdgeCases(void) {
    double *d_A = NULL;
    double *d_B = NULL;
    double *d_X = NULL;
    double *d_Q = NULL;
    const int em = 8;
    CHECK_CUDART(cudaMalloc((void **)&d_A, (size_t)em * em * sizeof(double)));
    CHECK_CUDART(cudaMalloc((void **)&d_B, (size_t)em * em * sizeof(double)));
    CHECK_CUDART(cudaMalloc((void **)&d_X, (size_t)em * em * sizeof(double)));
    CHECK_CUDART(cudaMalloc((void **)&d_Q, (size_t)em * em * sizeof(double)));

    /* m = 0 must succeed without touching any buffer */
    checkEdge("TrLyap m=0", culme_dTrLyap('N', 0, d_A, 1, d_X, 1, NULL, NULL), 1);
    checkEdge("TrSylv n=0", culme_dTrSylv('N', 'N', 1.0, em, 0, d_A, em, d_B, em, d_X, em, NULL, NULL), 1);
    checkEdge("GeLyap m=0", culme_dGeLyap('N', 0, d_A, 1, d_X, 1, NULL, NULL), 1);
    checkEdge("GgLyap m=0", culme_dGgLyap('N', 0, d_A, 1, d_B, 1, d_X, 1, NULL, NULL), 1);
    checkEdge("GeLyapSchur m=0", culme_dGeLyapSchur('N', 'N', 0, d_A, 1, d_Q, 1, d_X, 1, NULL, NULL), 1);
    checkEdge("GeLyapBatched m=0", culme_dGeLyapBatched('N', 0, d_A, 1, 1, d_X, 1, 1, 4, NULL, NULL), 1);
    checkEdge("GeLyapBatched batch=0", culme_dGeLyapBatched('N', em, d_A, em, (long long)em * em, d_X, em, (long long)em * em, 0, NULL, NULL), 1);
    checkEdge("GeSylvBatched n=0", culme_dGeSylvBatched('N', 'N', 1.0, em, 0, d_A, em, (long long)em * em, d_B, 1, 1, d_X, em, (long long)em * em, 4, NULL, NULL), 1);
    checkEdge("GeSteinBatched batch=0", culme_dGeSteinBatched('N', em, d_A, em, (long long)em * em, d_X, em, (long long)em * em, 0, NULL, NULL), 1);
    checkEdge("GeSylv2Batched m=0", culme_dGeSylv2Batched('N', 'N', -1.0, 0, em, d_A, 1, 1, d_B, em, (long long)em * em, d_X, 1, 1, 4, NULL, NULL), 1);

    /* argument validation must report -1 */
    checkEdge("TrLyap trans=X", culme_dTrLyap('X', em, d_A, em, d_X, em, NULL, NULL), 0);
    checkEdge("TrLyap m=-1", culme_dTrLyap('N', -1, d_A, em, d_X, em, NULL, NULL), 0);
    checkEdge("TrLyap ldA<m", culme_dTrLyap('N', em, d_A, em - 1, d_X, em, NULL, NULL), 0);
    checkEdge("GeSylv trans=X", culme_dGeSylv('X', 'N', 1.0, em, em, d_A, em, d_B, em, d_X, em, NULL, NULL), 0);
    checkEdge("GeLyapSchur fact=Q", culme_dGeLyapSchur('Q', 'N', em, d_A, em, d_Q, em, d_X, em, NULL, NULL), 0);
    checkEdge("GeLyapBatched stride<", culme_dGeLyapBatched('N', em, d_A, em, (long long)em * em - 1, d_X, em, (long long)em * em, 2, NULL, NULL), 0);
    checkEdge("GeSylvBatched ldB<n", culme_dGeSylvBatched('N', 'N', 1.0, em, em, d_A, em, (long long)em * em, d_B, em - 1, (long long)em * em, d_X, em, (long long)em * em, 2, NULL, NULL), 0);
    checkEdge("GeSylv2Batched trans=X", culme_dGeSylv2Batched('X', 'N', -1.0, em, em, d_A, em, (long long)em * em, d_B, em, (long long)em * em, d_X, em, (long long)em * em, 2, NULL, NULL), 0);

    /* defect inputs must be flagged with a positive error code:
     * A = 0 is singular for the sign iteration, B = 0 is a singular mass
     * matrix for the generalized reduction */
    {
        size_t dB = 0, hB = 0;
        void *db = NULL, *hb = NULL;
        CHECK_RET(culme_dGeLyapBufferSize(em, &dB, &hB));
        allocBuffers(dB, hB, &db, &hb);
        CHECK_CUDART(cudaMemset(d_A, 0, (size_t)em * em * sizeof(double)));
        CHECK_CUDART(cudaMemset(d_X, 0, (size_t)em * em * sizeof(double)));
        checkEdge("GeLyap singular A", culme_dGeLyap('N', em, d_A, em, d_X, em, db, hb), 0);
        CHECK_CUDART(cudaFree(db));
        free(hb);
    }
    {
        size_t dB = 0, hB = 0;
        void *db = NULL, *hb = NULL;
        CHECK_RET(culme_dGgLyapBufferSize(em, &dB, &hB));
        allocBuffers(dB, hB, &db, &hb);
        double Ah[em * em];
        for (int j = 0; j < em; ++j) {
            for (int i = 0; i < em; ++i) {
                Ah[i + j * em] = (i == j) ? -2.0 : 0.1;
            }
        }
        CHECK_CUDART(cudaMemcpy(d_A, Ah, sizeof(Ah), cudaMemcpyHostToDevice));
        CHECK_CUDART(cudaMemset(d_B, 0, (size_t)em * em * sizeof(double)));
        CHECK_CUDART(cudaMemset(d_X, 0, (size_t)em * em * sizeof(double)));
        checkEdge("GgLyap singular B", culme_dGgLyap('N', em, d_A, em, d_B, em, d_X, em, db, hb), 0);
        CHECK_CUDART(cudaFree(db));
        free(hb);
    }

    /* error strings must be available for all documented return codes */
    {
        int ok = 1;
        for (int code = -4; code <= 3; ++code) {
            const char *s = culme_errorString(code);
            if (s == NULL || s[0] == '\0') {
                ok = 0;
            }
        }
        ok = ok && (strcmp(culme_errorString(0), "success") == 0) && (strstr(culme_errorString(-1), "invalid") != NULL);
        checkEdge("errorString coverage", ok ? 0 : 1, 1);
    }

    CHECK_CUDART(cudaFree(d_A));
    CHECK_CUDART(cudaFree(d_B));
    CHECK_CUDART(cudaFree(d_X));
    CHECK_CUDART(cudaFree(d_Q));
}

/*-----------------------------------------------------------------------------
 * Riccati equations: the relative residual of the computed stabilizing
 * solution is checked on the host
 *   CARE: || Q + op(A)^H X + X op(A) - X G X ||_F / || Q ||_F
 *   DARE: || Q + op(A)^H X (I + G X)^-1 op(A) - X ||_F / || Q ||_F
 *-----------------------------------------------------------------------------*/
/* B (rm x nrhs) receives the solution of A Z = B, LU factorization with
 * partial pivoting via cuSolver on the device, returns 1 if A is singular */
template <typename T>
static int ex_solve(const int rm, T *A, const int ldA, T *B, const int ldB, const int nrhs) {
    cusolverDnParams_t params = NULL;
    cusolverDnHandle_t h = ex_cusolver(&params);
    const cudaDataType_t dt = ex_dataType<T>();
    T *dA = ex_devUploadLd<T>(A, ldA, rm, rm);
    T *dB = ex_devUploadLd<T>(B, ldB, rm, nrhs);
    int64_t *dIpiv = NULL;
    int *dInfo = NULL;
    CHECK_CUDART(cudaMalloc((void **)&dIpiv, (size_t)rm * sizeof(int64_t)));
    CHECK_CUDART(cudaMalloc((void **)&dInfo, sizeof(int)));
    size_t dBytes = 0;
    size_t hBytes = 0;
    CHECK_RET((int)cusolverDnXgetrf_bufferSize(h, params, rm, rm, dt, dA, rm, dt, &dBytes, &hBytes));
    void *dWork = NULL;
    void *hWork = malloc(hBytes > 0 ? hBytes : 1);
    CHECK_CUDART(cudaMalloc(&dWork, dBytes > 0 ? dBytes : 1));
    CHECK_RET((int)cusolverDnXgetrf(h, params, rm, rm, dt, dA, rm, dIpiv, dt, dWork, dBytes, hWork, hBytes, dInfo));
    int info = 0;
    CHECK_CUDART(cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost));
    int ret = 1;
    if (info == 0) {
        CHECK_RET((int)cusolverDnXgetrs(h, params, CUBLAS_OP_N, rm, nrhs, dt, dA, rm, dIpiv, dt, dB, rm, dInfo));
        CHECK_CUDART(cudaMemcpy2D(B, (size_t)ldB * sizeof(T), dB, (size_t)rm * sizeof(T),
                                  (size_t)rm * sizeof(T), nrhs, cudaMemcpyDeviceToHost));
        ret = 0;
    }
    CHECK_CUDART(cudaFree(dA));
    CHECK_CUDART(cudaFree(dB));
    CHECK_CUDART(cudaFree(dIpiv));
    CHECK_CUDART(cudaFree(dInfo));
    CHECK_CUDART(cudaFree(dWork));
    free(hWork);
    return ret;
}

/* Hermitian positive definite Q = scale * R R^H / rm + I */
template <typename T>
static void genHpd(const int rm, T *Q, const int ldQ, const double scale) {
    T *R = (T *)malloc((size_t)rm * rm * sizeof(T));
    genDense<T>(rm, rm, R, rm, 1.0);
    for (int j = 0; j < rm; ++j) {
        for (int i = 0; i < rm; ++i) {
            Q[i + (size_t)j * ldQ] = ex_make<T>(0.0, 0.0);
        }
    }
    ex_gemm<T>('N', 'C', rm, rm, rm, scale / rm, R, rm, R, rm, Q, ldQ);
    for (int i = 0; i < rm; ++i) {
        Q[i + (size_t)i * ldQ] = ex_add(Q[i + (size_t)i * ldQ], ex_make<T>(1.0, 0.0));
    }
    free(R);
}

template <typename T>
static void testRiccatiType(const int rm) {
    const int mSave = m;
    const int nSave = n;
    m = rm;
    n = rm;
    const char opH = ex_isComplex<T>() ? 'C' : 'T';
    const size_t sz = (size_t)rm * rm;
    T *A = (T *)malloc(sz * sizeof(T));
    T *G = (T *)malloc(sz * sizeof(T));
    T *Q = (T *)malloc(sz * sizeof(T));
    T *X = (T *)malloc(sz * sizeof(T));
    T *R = (T *)malloc(sz * sizeof(T));
    T *W1 = (T *)malloc(sz * sizeof(T));
    T *W2 = (T *)malloc(sz * sizeof(T));
    genHpd<T>(rm, G, rm, 0.5);
    genHpd<T>(rm, Q, rm, 1.0);
    const double nrmQ = ex_fnorm<T>(rm, rm, Q, rm);

    const char transs[2] = {'N', opH};
    for (int tt = 0; tt < 2; ++tt) {
        const char trans = transs[tt];
        const char opA = (trans == 'N') ? 'N' : opH;   /* op(A) applied plainly */
        const char opAH = (trans == 'N') ? opH : 'N';  /* op(A)^H */

        /* ----- CARE ----- */
        genStable<T>(rm, A, rm);
        T *d_A = devUpload<T>(A, sz);
        T *d_G = devUpload<T>(G, sz);
        T *d_X = devUpload<T>(Q, sz);
        size_t dB = 0, hB = 0;
        void *db = NULL, *hb = NULL;
        CHECK_RET(api<T>::geCAREBS(rm, &dB, &hB));
        allocBuffers(dB, hB, &db, &hb);
        CHECK_RET(api<T>::geCARE(trans, rm, d_A, rm, d_G, rm, d_X, rm, db, hb));
        CHECK_CUDART(cudaMemcpy(X, d_X, sz * sizeof(T), cudaMemcpyDeviceToHost));
        /* R = Q + op(A)^H X + X op(A) - X G X */
        memcpy(R, Q, sz * sizeof(T));
        ex_gemm<T>(opAH, 'N', rm, rm, rm, 1.0, A, rm, X, rm, R, rm);
        ex_gemm<T>('N', opA, rm, rm, rm, 1.0, X, rm, A, rm, R, rm);
        memset(W1, 0, sz * sizeof(T));
        ex_gemm<T>('N', 'N', rm, rm, rm, 1.0, G, rm, X, rm, W1, rm);
        ex_gemm<T>('N', 'N', rm, rm, rm, -1.0, X, rm, W1, rm, R, rm);
        report(api<T>::name(), "GeCARE", trans, ' ', ex_fnorm<T>(rm, rm, R, rm) / nrmQ, api<T>::tol());
        CHECK_CUDART(cudaFree(db));
        free(hb);

        /* ----- DARE ----- */
        genContractive<T>(rm, A, rm);
        CHECK_CUDART(cudaMemcpy(d_A, A, sz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_CUDART(cudaMemcpy(d_X, Q, sz * sizeof(T), cudaMemcpyHostToDevice));
        CHECK_RET(api<T>::geDAREBS(rm, &dB, &hB));
        allocBuffers(dB, hB, &db, &hb);
        CHECK_RET(api<T>::geDARE(trans, rm, d_A, rm, d_G, rm, d_X, rm, db, hb));
        CHECK_CUDART(cudaMemcpy(X, d_X, sz * sizeof(T), cudaMemcpyDeviceToHost));
        /* W1 = I + G X, W2 = op(A) (plain matrix), solve W1 Z = W2 */
        memset(W1, 0, sz * sizeof(T));
        ex_gemm<T>('N', 'N', rm, rm, rm, 1.0, G, rm, X, rm, W1, rm);
        for (int i = 0; i < rm; ++i) {
            W1[i + (size_t)i * rm] = ex_add(W1[i + (size_t)i * rm], ex_make<T>(1.0, 0.0));
        }
        for (int j = 0; j < rm; ++j) {
            for (int i = 0; i < rm; ++i) {
                W2[i + (size_t)j * rm] = ex_at<T>(A, rm, i, j, opA);
            }
        }
        if (ex_solve<T>(rm, W1, rm, W2, rm, rm) != 0) {
            printf("DARE host residual: singular I + G X\n");
            g_failed++;
        } else {
            /* R = Q - X + op(A)^H (X Z) */
            memcpy(R, Q, sz * sizeof(T));
            for (int j = 0; j < rm; ++j) {
                for (int i = 0; i < rm; ++i) {
                    R[i + (size_t)j * rm] = ex_sub(R[i + (size_t)j * rm], X[i + (size_t)j * rm]);
                }
            }
            memset(W1, 0, sz * sizeof(T));
            ex_gemm<T>('N', 'N', rm, rm, rm, 1.0, X, rm, W2, rm, W1, rm);
            ex_gemm<T>(opAH, 'N', rm, rm, rm, 1.0, A, rm, W1, rm, R, rm);
            report(api<T>::name(), "GeDARE", trans, ' ', ex_fnorm<T>(rm, rm, R, rm) / nrmQ, api<T>::tol());
        }
        CHECK_CUDART(cudaFree(db));
        free(hb);
        CHECK_CUDART(cudaFree(d_A));
        CHECK_CUDART(cudaFree(d_G));
        CHECK_CUDART(cudaFree(d_X));
    }
    free(A);
    free(G);
    free(Q);
    free(X);
    free(R);
    free(W1);
    free(W2);
    m = mSave;
    n = nSave;
}

static void testRiccati(void) {
    /* 257 puts the 514 x 514 Hamiltonian sign iteration into the RBT window */
    const int sizes[] = {1, 2, 3, 17, 53, 257};
    const int nsizes = (int)(sizeof(sizes) / sizeof(sizes[0]));
    for (int k = 0; k < nsizes; ++k) {
        testRiccatiType<double>(sizes[k]);
        testRiccatiType<cuDoubleComplex>(sizes[k]);
    }
    testRiccatiType<float>(29);
    testRiccatiType<cuComplex>(29);
}

/*-----------------------------------------------------------------------------
 * separation estimation: for diagonal coefficients the Sylvester operator
 * is diagonal, so sep = min_ij |a_ii + sgn b_jj| is known exactly, the
 * power iteration estimate approaches it from above
 *-----------------------------------------------------------------------------*/
static void testSep(void) {
    const int sm = 37, sn = 29;
    double *A = (double *)calloc((size_t)sm * sm, sizeof(double));
    double *B = (double *)calloc((size_t)sn * sn, sizeof(double));
    double exact = 1e300;
    for (int i = 0; i < sm; ++i) {
        A[i + (size_t)i * sm] = 1.0 + 0.13 * i;
    }
    for (int j = 0; j < sn; ++j) {
        B[j + (size_t)j * sn] = 0.4 + 0.21 * j;
    }
    for (int i = 0; i < sm; ++i) {
        for (int j = 0; j < sn; ++j) {
            const double v = fabs(A[i + (size_t)i * sm] + B[j + (size_t)j * sn]);
            exact = (v < exact) ? v : exact;
        }
    }
    double *d_A = devUpload<double>(A, (size_t)sm * sm);
    double *d_B = devUpload<double>(B, (size_t)sn * sn);
    size_t dB = 0, hB = 0;
    void *db = NULL, *hb = NULL;
    CHECK_RET(culme_dTrSylvSepBufferSize(sm, sn, &dB, &hB));
    allocBuffers(dB, hB, &db, &hb);
    double sep = -1.0;
    CHECK_RET(culme_dTrSylvSep('N', 'N', 1.0, sm, sn, d_A, sm, d_B, sn, &sep, db, hb));
    /* the estimate is an upper bound and must be close after a few steps */
    const int ok = (sep >= 0.999 * exact) && (sep <= 1.5 * exact);
    g_tests++;
    if (!ok || !g_quiet) {
        printf("d TrSylvSep    exact = %8.2e  estimate = %8.2e  %s\n", exact, sep, ok ? "PASSED" : "FAILED");
    }
    if (!ok) {
        g_failed++;
    }
    CHECK_CUDART(cudaFree(db));
    free(hb);

    /* Lyapunov variant with a stable triangular matrix: sep > 0 and the
     * singular case (eigenvalue pair summing to zero) must report 0 */
    CHECK_RET(culme_dTrLyapSepBufferSize(sm, &dB, &hB));
    allocBuffers(dB, hB, &db, &hb);
    double sepL = -1.0;
    CHECK_RET(culme_dTrLyapSep('N', sm, d_A, sm, &sepL, db, hb));
    double exactL = 1e300;
    for (int i = 0; i < sm; ++i) {
        for (int j = 0; j < sm; ++j) {
            const double v = fabs(A[i + (size_t)i * sm] + A[j + (size_t)j * sm]);
            exactL = (v < exactL) ? v : exactL;
        }
    }
    const int okL = (sepL >= 0.999 * exactL) && (sepL <= 1.5 * exactL);
    g_tests++;
    if (!okL || !g_quiet) {
        printf("d TrLyapSep    exact = %8.2e  estimate = %8.2e  %s\n", exactL, sepL, okL ? "PASSED" : "FAILED");
    }
    if (!okL) {
        g_failed++;
    }

    /* singular operator: a_11 = -a_22 makes lambda_1 + lambda_2 = 0 */
    A[0] = 1.0;
    A[1 + (size_t)1 * sm] = -1.0;
    CHECK_CUDART(cudaMemcpy(d_A, A, (size_t)sm * sm * sizeof(double), cudaMemcpyHostToDevice));
    double sepS = -1.0;
    CHECK_RET(culme_dTrLyapSep('N', sm, d_A, sm, &sepS, db, hb));
    checkEdge("TrLyapSep singular", (sepS == 0.0) ? 0 : 1, 1);

    CHECK_CUDART(cudaFree(d_A));
    CHECK_CUDART(cudaFree(d_B));
    CHECK_CUDART(cudaFree(db));
    free(hb);
    free(A);
    free(B);
}

/*-----------------------------------------------------------------------------
 * reproducibility: two solves with the same seed must agree bitwise,
 * m is chosen inside the RBT window (m >= 384) so that the randomized
 * butterfly path is actually taken
 *-----------------------------------------------------------------------------*/
static void testReproducibility(void) {
    const int rm = 420;
    double *A = (double *)malloc((size_t)rm * rm * sizeof(double));
    double *Y = (double *)malloc((size_t)rm * rm * sizeof(double));
    genStable<double>(rm, A, rm);
    genDense<double>(rm, rm, Y, rm, 1.0);

    double *d_A = devUpload<double>(A, (size_t)rm * rm);
    double *d_X = NULL;
    CHECK_CUDART(cudaMalloc((void **)&d_X, (size_t)rm * rm * sizeof(double)));
    size_t dB = 0, hB = 0;
    void *db = NULL, *hb = NULL;
    CHECK_RET(culme_dGeLyapBufferSize(rm, &dB, &hB));
    allocBuffers(dB, hB, &db, &hb);

    double *X1 = (double *)malloc((size_t)rm * rm * sizeof(double));
    double *X2 = (double *)malloc((size_t)rm * rm * sizeof(double));
    for (int run = 0; run < 2; ++run) {
        CHECK_RET(culme_setSeed(20260612ULL));
        CHECK_CUDART(cudaMemcpy(d_X, Y, (size_t)rm * rm * sizeof(double), cudaMemcpyHostToDevice));
        CHECK_RET(culme_dGeLyap('N', rm, d_A, rm, d_X, rm, db, hb));
        CHECK_CUDART(cudaMemcpy(run == 0 ? X1 : X2, d_X, (size_t)rm * rm * sizeof(double), cudaMemcpyDeviceToHost));
    }
    const int identical = (memcmp(X1, X2, (size_t)rm * rm * sizeof(double)) == 0);
    checkEdge("setSeed bitwise reproducible", identical ? 0 : 1, 1);

    CHECK_CUDART(cudaFree(d_A));
    CHECK_CUDART(cudaFree(d_X));
    CHECK_CUDART(cudaFree(db));
    free(hb);
    free(A);
    free(Y);
    free(X1);
    free(X2);
}

/*-----------------------------------------------------------------------------
 * batched solvers: many small problems in strided storage, padded leading
 * dimensions and over-allocated strides validate the layout handling, the
 * reported error is the worst relative error over the batch
 *-----------------------------------------------------------------------------*/
template <typename T, typename SolveFn>
static void runBatched(const char *name, const char t, const char t2, const int batch,
                       const int mm, const int nn, const T *X, const int ldX, const long long sX,
                       T *Y, SolveFn solve) {
    T *d_X = devUpload<T>(Y, (size_t)sX * batch);
    CHECK_RET(solve(d_X));
    T *Xc = (T *)malloc((size_t)sX * batch * sizeof(T));
    CHECK_CUDART(cudaMemcpy(Xc, d_X, (size_t)sX * batch * sizeof(T), cudaMemcpyDeviceToHost));
    double worst = 0.0;
    for (int b = 0; b < batch; ++b) {
        const double e = ex_relerr<T>(mm, nn, Xc + (size_t)b * sX, ldX, X + (size_t)b * sX, ldX);
        worst = (e > worst) ? e : worst;
    }
    char rep[64];
    snprintf(rep, sizeof(rep), "%s(%d)", name, batch);
    report(api<T>::name(), rep, t, t2, worst, api<T>::tol());
    CHECK_CUDART(cudaFree(d_X));
    free(Xc);
}

template <typename T>
static void testBatchedType(void) {
    const int mb = (m < 49) ? m : 49; /* keep the unblocked batched LU cheap */
    const int nb = (n < 41) ? n : 41;
    const int batch = 24;
    const int ldA = mb + 2;
    const int ldB = nb + 3;
    const int ldX = mb + 5;
    const int cmax = (mb > nb) ? mb : nb;
    const long long sA = (long long)ldA * mb + 11;
    const long long sB = (long long)ldB * nb + 5;
    const long long sX = (long long)ldX * cmax + 7;

    T *A = (T *)calloc((size_t)sA * batch, sizeof(T));
    T *B = (T *)calloc((size_t)sB * batch, sizeof(T));
    T *X = (T *)calloc((size_t)sX * batch, sizeof(T));
    T *Y = (T *)calloc((size_t)sX * batch, sizeof(T));

    for (int it = 0; it < 2; ++it) {
        const char t = (it == 0) ? 'N' : (ex_isComplex<T>() ? 'C' : 'T');
        const char op = t;
        const char opH = ex_opH<T>(t);

        /* ----- GELYAPBATCHED: stable spectra in two left clusters ----- */
        {
            for (int b = 0; b < batch; ++b) {
                T *Ab = A + (size_t)b * sA;
                T *Xb = X + (size_t)b * sX;
                T *Yb = Y + (size_t)b * sX;
                /* spread the spectra over the batch so that the entries
                 * converge after different iteration counts and the
                 * per-problem freezing path is exercised */
                genMixed<T>(mb, Ab, ldA, -2.0 - (b % 3), -5.0 - 3.0 * (b % 4));
                genDense<T>(mb, mb, Xb, ldX, 1.0);
                memset(Yb, 0, (size_t)sX * sizeof(T));
                ex_twoSided<T>(1.0, Ab, ldA, op, Xb, ldX, NULL, ldA, 'N', mb, mb, Yb, ldX);
                ex_twoSided<T>(1.0, NULL, ldA, 'N', Xb, ldX, Ab, ldA, opH, mb, mb, Yb, ldX);
            }
            T *d_A = devUpload<T>(A, (size_t)sA * batch);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::geLyapBatchedBS(mb, batch, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runBatched<T>("GeLyapBatched", t, ' ', batch, mb, mb, X, ldX, sX, Y,
                          [&](T *d_X) { return api<T>::geLyapBatched(t, mb, d_A, ldA, sA, d_X, ldX, sX, batch, db, hb); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- GESYLVBATCHED: stable spectra on both sides, sgn = +1 ----- */
        {
            for (int b = 0; b < batch; ++b) {
                T *Ab = A + (size_t)b * sA;
                T *Bb = B + (size_t)b * sB;
                T *Xb = X + (size_t)b * sX;
                T *Yb = Y + (size_t)b * sX;
                genStable<T>(mb, Ab, ldA);
                genStable<T>(nb, Bb, ldB);
                genDense<T>(mb, nb, Xb, ldX, 1.0);
                memset(Yb, 0, (size_t)sX * sizeof(T));
                ex_twoSided<T>(1.0, Ab, ldA, op, Xb, ldX, NULL, ldB, 'N', mb, nb, Yb, ldX);
                ex_twoSided<T>(1.0, NULL, ldA, 'N', Xb, ldX, Bb, ldB, op, mb, nb, Yb, ldX);
            }
            T *d_A = devUpload<T>(A, (size_t)sA * batch);
            T *d_B = devUpload<T>(B, (size_t)sB * batch);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::geSylvBatchedBS(mb, nb, batch, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runBatched<T>("GeSylvBatched", t, t, batch, mb, nb, X, ldX, sX, Y,
                          [&](T *d_X) { return api<T>::geSylvBatched(t, t, 1.0, mb, nb, d_A, ldA, sA, d_B, ldB, sB, d_X, ldX, sX, batch, db, hb); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- GESTEINBATCHED: contractive coefficients ----- */
        {
            for (int b = 0; b < batch; ++b) {
                T *Ab = A + (size_t)b * sA;
                T *Xb = X + (size_t)b * sX;
                T *Yb = Y + (size_t)b * sX;
                genContractive<T>(mb, Ab, ldA);
                genDense<T>(mb, mb, Xb, ldX, 1.0);
                memset(Yb, 0, (size_t)sX * sizeof(T));
                ex_twoSided<T>(1.0, Ab, ldA, op, Xb, ldX, Ab, ldA, opH, mb, mb, Yb, ldX);
                ex_twoSided<T>(-1.0, NULL, ldA, 'N', Xb, ldX, NULL, ldA, 'N', mb, mb, Yb, ldX);
            }
            T *d_A = devUpload<T>(A, (size_t)sA * batch);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::geSteinBatchedBS(mb, batch, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runBatched<T>("GeSteinBatched", t, ' ', batch, mb, mb, X, ldX, sX, Y,
                          [&](T *d_X) { return api<T>::geSteinBatched(t, mb, d_A, ldA, sA, d_X, ldX, sX, batch, db, hb); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }

        /* ----- GESYLV2BATCHED: contractive coefficients, sgn = -1 ----- */
        {
            for (int b = 0; b < batch; ++b) {
                T *Ab = A + (size_t)b * sA;
                T *Bb = B + (size_t)b * sB;
                T *Xb = X + (size_t)b * sX;
                T *Yb = Y + (size_t)b * sX;
                genContractive<T>(mb, Ab, ldA);
                genContractive<T>(nb, Bb, ldB);
                genDense<T>(mb, nb, Xb, ldX, 1.0);
                memset(Yb, 0, (size_t)sX * sizeof(T));
                ex_twoSided<T>(1.0, Ab, ldA, op, Xb, ldX, Bb, ldB, op, mb, nb, Yb, ldX);
                ex_twoSided<T>(-1.0, NULL, ldA, 'N', Xb, ldX, NULL, ldB, 'N', mb, nb, Yb, ldX);
            }
            T *d_A = devUpload<T>(A, (size_t)sA * batch);
            T *d_B = devUpload<T>(B, (size_t)sB * batch);
            size_t dB = 0, hB = 0;
            void *db = NULL, *hb = NULL;
            CHECK_RET(api<T>::geSylv2BatchedBS(mb, nb, batch, &dB, &hB));
            allocBuffers(dB, hB, &db, &hb);
            runBatched<T>("GeSylv2Batched", t, t, batch, mb, nb, X, ldX, sX, Y,
                          [&](T *d_X) { return api<T>::geSylv2Batched(t, t, -1.0, mb, nb, d_A, ldA, sA, d_B, ldB, sB, d_X, ldX, sX, batch, db, hb); });
            CHECK_CUDART(cudaFree(d_A));
            CHECK_CUDART(cudaFree(d_B));
            CHECK_CUDART(cudaFree(db));
            free(hb);
        }
    }

    free(A);
    free(B);
    free(X);
    free(Y);
}

static void testBatched(void) {
    testBatchedType<float>();
    testBatchedType<double>();
    testBatchedType<cuComplex>();
    testBatchedType<cuDoubleComplex>();
}

/*-----------------------------------------------------------------------------
 * run the full suite for the current global sizes m and n
 *-----------------------------------------------------------------------------*/
static void runAllSizesTests(void) {
    testType<float>();
    testType<double>();
    testType<cuComplex>();
    testType<cuDoubleComplex>();
    testSchurFrontends();
    testBatched();
}

int main(int argc, char **argv) {
    /* --quick limits the run to the default sizes (used while developing) */
    const int quick = (argc > 1) && (strcmp(argv[1], "--quick") == 0);

    srand(42);
    printf("culme example: m = %d, n = %d\n", m, n);
    runAllSizesTests();

    /* second pass with the opt-in CUDA graph mode on a non-default stream,
     * exercises the capture, replay and executable-update paths */
    printf("culme example: graph mode\n");
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) == cudaSuccess) {
        culme_setStream(stream);
        culme_setGraphMode(1);
        srand(42);
        runAllSizesTests();
        culme_setGraphMode(0);
        culme_setStream(nullptr);
        cudaStreamDestroy(stream);
    } else {
        g_failed++;
    }

    /* size sweep: tiny sizes (1..4), odd and non-power-of-two sizes, sizes
     * around the internal block boundaries (triangular kernels NB = 16,
     * Schur base case NB = 80) and one pair inside the RBT window
     * (m >= 384), failures are printed, passes are counted silently */
    if (!quick) {
        const int sweep[][2] = {
            {1, 1}, {1, 2}, {2, 1}, {2, 2}, {2, 3}, {3, 2}, {3, 3}, {4, 4}, {4, 5}, {5, 3},
            {7, 7}, {9, 6}, {13, 11}, {15, 17}, {17, 15}, {23, 16}, {31, 33}, {33, 31},
            {47, 40}, {63, 65}, {65, 63}, {79, 81}, {81, 79}, {95, 97}, {113, 100},
            {129, 127}, {161, 150}, {193, 191}, {255, 257}, {385, 383},
        };
        const int nSweep = (int)(sizeof(sweep) / sizeof(sweep[0]));
        printf("culme example: size sweep over %d (m, n) pairs\n", nSweep);
        g_quiet = 1;
        for (int s = 0; s < nSweep; ++s) {
            m = sweep[s][0];
            n = sweep[s][1];
            srand(1000 + s);
            runAllSizesTests();
        }

        /* graph mode again for a few odd sizes */
        printf("culme example: size sweep in graph mode\n");
        if (cudaStreamCreate(&stream) == cudaSuccess) {
            culme_setStream(stream);
            culme_setGraphMode(1);
            const int gsweep[][2] = {{3, 2}, {31, 33}, {65, 63}};
            for (int s = 0; s < 3; ++s) {
                m = gsweep[s][0];
                n = gsweep[s][1];
                srand(2000 + s);
                runAllSizesTests();
            }
            culme_setGraphMode(0);
            culme_setStream(nullptr);
            cudaStreamDestroy(stream);
        } else {
            g_failed++;
        }
        g_quiet = 0;

    }

    printf("culme example: edge cases\n");
    testEdgeCases();

    printf("culme example: reproducibility\n");
    testReproducibility();

    printf("culme example: separation estimation\n");
    testSep();

    printf("culme example: Riccati equations\n");
    testRiccati();

    printf("%s (%ld tests, %d failed)\n", g_failed == 0 ? "ALL TESTS PASSED" : "SOME TESTS FAILED", g_tests, g_failed);
    return g_failed == 0 ? 0 : 1;
}
