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
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/*-----------------------------------------------------------------------------
 * separation estimation for the triangular Sylvester and Lyapunov operators
 *
 *   sep(T) = sigma_min(T)   with   T : X -> op1(A) X + sgn X op2(B)
 *
 * the reciprocal 1/sep bounds the sensitivity of the solution: a backward
 * error of size eta in the coefficients perturbs the solution by up to
 * eta (||A|| + ||B||) / sep, see Higham, Perturbation theory and backward
 * error for AX - XB = C (1993)
 *
 * the estimate runs a power iteration on the inverse operator
 *
 *   X <- T^-1 X,  X <- T^-H X,  g = || X ||_F
 *
 * starting from a normalized random X: g converges monotonically from
 * below to || T^-1 ||_2^2, so the returned sep = 1/sqrt(g) is an upper
 * bound of the true separation that is accurate after a few steps, the
 * adjoint solve is the same triangular solver with flipped trans flags
 * each solve costs one triangular substitution, the estimate therefore
 * costs ~ 2 * CULME_SEPIT solver calls
 *-----------------------------------------------------------------------------*/

#include <stdint.h>

#include "culme.h"
#include "culme_handles.h"
#include "culme_math.h"
#include "culme_traits.h"
#include "culme_trcore.h"

constexpr int CULME_SEPIT = 6;

/*-----------------------------------------------------------------------------
 * device helpers: random fill (splitmix64 per element) and scaling
 *-----------------------------------------------------------------------------*/
template <typename T>
__device__ static T culme_sepEntry(const double re, const double im) {
    if constexpr (culme_traits<T>::isComplex) {
        T v;
        v.x = static_cast<decltype(v.x)>(re);
        v.y = static_cast<decltype(v.y)>(im);
        return v;
    } else {
        (void)im;
        return static_cast<T>(re);
    }
}

__device__ static double culme_sepU(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

template <typename T>
__global__ static void culme_sepRandKernel(const size_t n, T *x, const uint64_t seed) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const double re = culme_sepU(seed + (2 * i + 1) * 0x9E3779B97F4A7C15ULL);
        const double im = culme_sepU(seed + (2 * i + 2) * 0x9E3779B97F4A7C15ULL);
        x[i] = culme_sepEntry<T>(re, im);
    }
}

template <typename T>
__global__ static void culme_sepScaleKernel(const size_t n, T *x, const double s) {
    const T f = cm_fromReal<T>(s);
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        x[i] = cm_mul(x[i], f);
    }
}

/*-----------------------------------------------------------------------------
 * solver dispatch per data type
 *-----------------------------------------------------------------------------*/
template <typename T>
struct culme_sepApi;

#define CULME_SEP_API(T, P)                                                                                                                                                                          \
    template <>                                                                                                                                                                                      \
    struct culme_sepApi<T> {                                                                                                                                                                         \
        static int trSylvBS(int m, int n, size_t *d, size_t *h) { return culme_##P##TrSylvBufferSize(m, n, d, h); }                                                                                  \
        static int trSylv(char ta, char tb, double s, int m, int n, const T *A, int la, const T *B, int lb, T *X, int lx, void *db, void *hb) {                                                      \
            return culme_##P##TrSylv(ta, tb, static_cast<culme_traits<T>::S>(s), m, n, A, la, B, lb, X, lx, db, hb);                                                                                 \
        }                                                                                                                                                                                            \
        static int trLyapBS(int m, size_t *d, size_t *h) { return culme_##P##TrLyapBufferSize(m, d, h); }                                                                                            \
        static int trLyap(char ta, int m, const T *A, int la, T *X, int lx, void *db, void *hb) { return culme_##P##TrLyap(ta, m, A, la, X, lx, db, hb); }                                           \
    };

CULME_SEP_API(float, s)
CULME_SEP_API(double, d)
CULME_SEP_API(cuComplex, c)
CULME_SEP_API(cuDoubleComplex, z)

/* trans flag of the adjoint operator */
template <typename T>
static char culme_sepFlip(const bool t) {
    return t ? 'N' : (culme_traits<T>::isComplex ? 'C' : 'T');
}

/*-----------------------------------------------------------------------------
 * power iteration core, solve(X, trans?) applies T^-1 or T^-H in place
 *-----------------------------------------------------------------------------*/
template <typename T, typename SolveFn>
static int culme_sepCore(const size_t nElem, T *X, double *sep, SolveFn solve, cudaStream_t stream) {
    using TR = culme_traits<T>;
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));

    const int nThreads = 256;
    const int nBlocks = static_cast<int>((nElem + nThreads - 1) / nThreads) > 256 ? 256 : static_cast<int>((nElem + nThreads - 1) / nThreads);
    culme_sepRandKernel<T><<<nBlocks, nThreads, 0, stream>>>(nElem, X, culme_drawSeed());
    CHECK_CUDA(cudaGetLastError());

    typename TR::S nrm = 0;
    CHECK_CUBLAS(TR::cublasXnrm2(cublasH, static_cast<int>(nElem), X, &nrm));
    if (!(nrm > 0)) {
        return -2;
    }
    culme_sepScaleKernel<T><<<nBlocks, nThreads, 0, stream>>>(nElem, X, 1.0 / static_cast<double>(nrm));
    CHECK_CUDA(cudaGetLastError());

    double growth = 0.0;
    for (int it = 0; it < CULME_SEPIT; ++it) {
        int ret = solve(X, false); /* X <- T^-1 X */
        if (ret == 0) {
            ret = solve(X, true); /* X <- T^-H X */
        }
        if (ret > 0) {
            /* singular operator, the separation is exactly zero */
            *sep = 0.0;
            return 0;
        }
        if (ret < 0) {
            return ret;
        }
        CHECK_CUBLAS(TR::cublasXnrm2(cublasH, static_cast<int>(nElem), X, &nrm));
        if (!(nrm > 0) || !isfinite(static_cast<double>(nrm))) {
            *sep = 0.0;
            return 0;
        }
        growth = static_cast<double>(nrm);
        culme_sepScaleKernel<T><<<nBlocks, nThreads, 0, stream>>>(nElem, X, 1.0 / growth);
        CHECK_CUDA(cudaGetLastError());
    }
    *sep = 1.0 / sqrt(growth);
    return 0;
}

/*-----------------------------------------------------------------------------
 * TRSYLV separation
 *-----------------------------------------------------------------------------*/
template <typename T>
static int culme_trSylvSepBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {
    if (m < 0 || n < 0 || !d_bufferSize || !h_bufferSize) {
        return -1;
    }
    size_t dS = 0;
    size_t hS = 0;
    CHECK_CULME(culme_sepApi<T>::trSylvBS(m, n, &dS, &hS));
    *d_bufferSize = culme_alignup(static_cast<size_t>(m) * n * sizeof(T)) + dS;
    *h_bufferSize = hS;
    return 0;
}

template <typename T>
static int culme_trSylvSep(const char transA, const char transB, const double sgn, const int m, const int n,
                           const T *d_A, const int ldA, const T *d_B, const int ldB, double *sep,
                           void *d_buffer, void *h_buffer) {
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (m < 0 || n < 0 || ldA < (m > 1 ? m : 1) || ldB < (n > 1 ? n : 1) || !sep) {
        return -1;
    }
    if (m == 0 || n == 0) {
        *sep = 0.0;
        return 0;
    }
    cudaStream_t stream = culme_getStream();
    const size_t nElem = static_cast<size_t>(m) * n;
    unsigned char *db = reinterpret_cast<unsigned char *>(d_buffer);
    T *X = reinterpret_cast<T *>(db);
    void *dS = db + culme_alignup(nElem * sizeof(T));

    const char fA = culme_sepFlip<T>(tA);
    const char fB = culme_sepFlip<T>(tB);
    return culme_sepCore<T>(
        nElem, X, sep,
        [&](T *Xi, const bool adj) {
            return culme_sepApi<T>::trSylv(adj ? fA : transA, adj ? fB : transB, sgn, m, n, d_A, ldA, d_B, ldB, Xi, m, dS, h_buffer);
        },
        stream);
}

/*-----------------------------------------------------------------------------
 * TRLYAP separation
 *-----------------------------------------------------------------------------*/
template <typename T>
static int culme_trLyapSepBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {
    if (m < 0 || !d_bufferSize || !h_bufferSize) {
        return -1;
    }
    size_t dS = 0;
    size_t hS = 0;
    CHECK_CULME(culme_sepApi<T>::trLyapBS(m, &dS, &hS));
    *d_bufferSize = culme_alignup(static_cast<size_t>(m) * m * sizeof(T)) + dS;
    *h_bufferSize = hS;
    return 0;
}

template <typename T>
static int culme_trLyapSep(const char transA, const int m, const T *d_A, const int ldA, double *sep,
                           void *d_buffer, void *h_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || !sep) {
        return -1;
    }
    if (m == 0) {
        *sep = 0.0;
        return 0;
    }
    cudaStream_t stream = culme_getStream();
    const size_t nElem = static_cast<size_t>(m) * m;
    unsigned char *db = reinterpret_cast<unsigned char *>(d_buffer);
    T *X = reinterpret_cast<T *>(db);
    void *dS = db + culme_alignup(nElem * sizeof(T));

    const char fA = culme_sepFlip<T>(tA);
    return culme_sepCore<T>(
        nElem, X, sep,
        [&](T *Xi, const bool adj) {
            return culme_sepApi<T>::trLyap(adj ? fA : transA, m, d_A, ldA, Xi, m, dS, h_buffer);
        },
        stream);
}

/*-----------------------------------------------------------------------------
 * C API, one wrapper block stamped over the four precision prefixes
 *-----------------------------------------------------------------------------*/
#define CULME_C_API(P, T)                                                                                              \
    int culme_##P##TrSylvSepBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {         \
        return culme_trSylvSepBufferSize<T>(m, n, d_bufferSize, h_bufferSize);                                         \
    }                                                                                                                  \
    int culme_##P##TrSylvSep(const char transA, const char transB, const culme_traits<T>::S sgn, const int m, const int n, const T *d_A, const int ldA, const T *d_B, const int ldB, double *sep, void *d_buffer, void *h_buffer) { \
        return culme_trSylvSep<T>(transA, transB, sgn, m, n, d_A, ldA, d_B, ldB, sep, d_buffer, h_buffer);             \
    }                                                                                                                  \
    int culme_##P##TrLyapSepBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {                      \
        return culme_trLyapSepBufferSize<T>(m, d_bufferSize, h_bufferSize);                                            \
    }                                                                                                                  \
    int culme_##P##TrLyapSep(const char transA, const int m, const T *d_A, const int ldA, double *sep, void *d_buffer, void *h_buffer) { \
        return culme_trLyapSep<T>(transA, m, d_A, ldA, sep, d_buffer, h_buffer);                                       \
    }

CULME_INSTANTIATE_API(CULME_C_API)
