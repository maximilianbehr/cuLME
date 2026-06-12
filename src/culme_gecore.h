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

#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "checkcuda.h"
#include "culme_handles.h"
#include "culme_math.h"
#include "culme_traits.h"

/*-----------------------------------------------------------------------------
 * iterative cores for the general (non-triangular) solvers
 *
 * culme_signLyapCore: matrix sign function Newton iteration with
 * determinantal scaling for the standard Lyapunov equation A X + X A^H = Y
 * with all eigenvalues of A in one open half plane, see
 *   Roberts (1980), Linear model reduction and solution of the algebraic
 *   Riccati equation by use of the sign function
 *   Benner, Quintana-Orti (1999), Solving stable generalized Lyapunov
 *   equations with the matrix sign function
 *
 * culme_signSylvCore: blocked sign function Newton iteration (Roberts) for
 * the standard Sylvester equation A X + X B = Y with the eigenvalues of A and
 * B in the same open half plane
 *
 * how the sign iteration recovers the solution: the coefficient iteration
 *   A_0 = A,  A_{k+1} = (A_k / c_k + c_k A_k^-1) / 2
 * converges quadratically to sign(A) = sigma I when all eigenvalues lie in
 * one open half plane (sigma = -1 left, +1 right), the right-hand side is
 * dragged along with the congruent update
 *   Y_{k+1} = (Y_k / c_k + c_k A_k^-1 Y_k A_k^-H) / 2
 * whose limit satisfies Y* = (Y* + A*^-1 Y* A*^-H)/2 with A* = sigma I,
 * i.e. Y* = 2 sigma X for the Lyapunov solution X, hence the final scaling
 * X = (sigma / 2) Y* (analogous with A_k^-1 Y_k B_k^-1 for Sylvester),
 * sigma is read off the trace of the converged iterate
 *
 * the determinantal scaling c_k = |det A_k|^(1/m) (geometric mean of the
 * eigenvalue moduli) balances the spectrum around the unit circle and cuts
 * the iteration count roughly in half for badly scaled inputs, c_k -> 1 at
 * convergence so the fixed points stay at +-1
 *
 * convergence control: relative change ||A_{k+1} - A_k||_F / ||A_{k+1}||_F
 * below 10 sqrt(eps) triggers exactly one additional pass (lastPass) which
 * the inversion runs in its accurate (partial pivoted) mode, the quadratic
 * convergence then yields the full attainable accuracy, iterating further
 * would only accumulate rounding noise in Y
 *
 * culme_smithCore: squared Smith iteration for the discrete-time Sylvester
 * equation A X B + sgn X = Y with rho(A) * rho(B) < 1, see
 *   Smith (1968), Matrix equation XA + BX = C
 * the solution series X = sgn sum_j (-sgn)^j A^j Y B^j is evaluated with
 * the doubling trick (A_k = A^(2^k)), the tail after step k is bounded by
 * ||A_k||_F ||S||_F ||B_k||_F which drives the stopping test
 *
 * all cores only use gemm, geam, nrm2 and the LU factorization (getrf/getrs),
 * which makes them communication-avoiding and GPU-friendly, host
 * synchronizations happen once per iteration for the determinantal scaling
 * and the convergence control
 *-----------------------------------------------------------------------------*/

/*-----------------------------------------------------------------------------
 * workspace arena, hands out 256 byte aligned sections of the user provided
 * buffers, with base == nullptr it only measures the required size
 *
 * INVARIANT: every *BufferSize function must replay exactly the take<>()
 * sequence of its solver (same order, same or larger element counts), the
 * measuring pass and the carving pass walk the same offsets, a diverging
 * pair silently corrupts neighboring workspace sections, sub-cores
 * therefore export a matching <core>BufferSize next to the core and the
 * frontends compose both in the same order
 *-----------------------------------------------------------------------------*/
struct culme_arena {
    unsigned char *base = nullptr;
    size_t off = 0;

    template <typename U>
    U *take(const size_t elems) {
        off = (off + 255) & ~static_cast<size_t>(255);
        U *p = base ? reinterpret_cast<U *>(base + off) : nullptr;
        off += elems * sizeof(U);
        return p;
    }
};

/*-----------------------------------------------------------------------------
 * identity matrix kernel
 *-----------------------------------------------------------------------------*/
template <typename T>
__global__ void culme_setEyeKernel(const int m, T *A, const int ldA) {
    for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < static_cast<size_t>(m) * m; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int r = static_cast<int>(idx % m);
        const int c = static_cast<int>(idx / m);
        A[r + static_cast<size_t>(c) * ldA] = (r == c) ? cm_fromReal<T>(1.0) : cm_fromReal<T>(0.0);
    }
}

template <typename T>
static inline int culme_setEye(const int m, T *A, const int ldA, cudaStream_t stream) {
    const int nb = 256;
    int ng = static_cast<int>((static_cast<size_t>(m) * m + nb - 1) / nb);
    if (ng > 65535) {
        ng = 65535;
    }
    if (ng < 1) {
        ng = 1;
    }
    culme_setEyeKernel<T><<<ng, nb, 0, stream>>>(m, A, ldA);
    CHECK_CUDA(cudaGetLastError());
    return 0;
}

/*-----------------------------------------------------------------------------
 * W = alpha * op(M) with W (rows x cols)
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_materializeOp(cublasHandle_t cublasH, const int rows, const int cols, const T alpha,
                                         const T *M, const int ldM, const bool trans, T *W, const int ldW) {
    using TR = culme_traits<T>;
    const T zero = cm_fromReal<T>(0.0);
    const cublasOperation_t op = trans ? (TR::isComplex ? CUBLAS_OP_C : CUBLAS_OP_T) : CUBLAS_OP_N;
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, op, CUBLAS_OP_N, rows, cols, &alpha, M, ldM, &zero, W, ldW, W, ldW));
    return 0;
}

/*-----------------------------------------------------------------------------
 * LU factorization sizes of the 64-bit cuSolver API
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_getrfBufferSizes(const int m, size_t *dBytes, size_t *hBytes) {
    cusolverDnHandle_t cusolverH = nullptr;
    cusolverDnParams_t params = nullptr;
    CHECK_CULME(culme_getHandles(nullptr, &cusolverH, &params));
    CHECK_CUSOLVER(cusolverDnXgetrf_bufferSize(cusolverH, params, m, m, culme_traits<T>::dataType, nullptr, m, culme_traits<T>::dataType, dBytes, hBytes));
    return 0;
}

/*-----------------------------------------------------------------------------
 * in-place LU factorization with pivoting, also returns log|det| computed
 * from the diagonal of U on the host (used for the determinantal scaling of
 * the sign iterations), returns 1 if the matrix is singular
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_luFactor(const int m, T *A, const int ldA, int64_t *ipiv, void *dWork, const size_t dWorkBytes,
                                    void *hWork, const size_t hWorkBytes, int *dInfo, int *hInfo, T *hDiag,
                                    double *logdet, cudaStream_t stream) {
    cusolverDnHandle_t cusolverH = nullptr;
    cusolverDnParams_t params = nullptr;
    CHECK_CULME(culme_getHandles(nullptr, &cusolverH, &params));
    CHECK_CUSOLVER(cusolverDnXgetrf(cusolverH, params, m, m, culme_traits<T>::dataType, A, ldA, ipiv, culme_traits<T>::dataType, dWork, dWorkBytes, hWork, hWorkBytes, dInfo));
    CHECK_CUDA(cudaMemcpyAsync(hInfo, dInfo, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpy2DAsync(hDiag, sizeof(T), A, (static_cast<size_t>(ldA) + 1) * sizeof(T), sizeof(T), m, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (*hInfo != 0) {
        return 1;
    }
    if (logdet) {
        /* |U_ii| must be the true modulus: the 1-norm |Re| + |Im| would
         * overestimate |det|^(1/m) by up to 8 % for complex types and a
         * biased scaling c shifts the fixed point of the scaled sign
         * iteration X <- (X/c + c X^-1)/2 from +-1 to +-c/sqrt(2c - 1) */
        double s = 0.0;
        for (int i = 0; i < m; ++i) {
            if constexpr (culme_traits<T>::isComplex) {
                s += std::log(std::hypot(static_cast<double>(hDiag[i].x), static_cast<double>(hDiag[i].y)));
            } else {
                s += std::log(std::abs(static_cast<double>(hDiag[i])));
            }
        }
        *logdet = s;
    }
    return 0;
}

/*-----------------------------------------------------------------------------
 * triangular solves with the LU factors, left: op(M) X = B, right: X M = B
 * (realized by transposing), the right solve needs a n x m scratch matrix W
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_luSolveLeft(const int m, const int nrhs, const cublasOperation_t op, const T *LU, const int ldLU,
                                       const int64_t *ipiv, T *B, const int ldB, int *dInfo) {
    cusolverDnHandle_t cusolverH = nullptr;
    cusolverDnParams_t params = nullptr;
    CHECK_CULME(culme_getHandles(nullptr, &cusolverH, &params));
    CHECK_CUSOLVER(cusolverDnXgetrs(cusolverH, params, op, m, nrhs, culme_traits<T>::dataType, LU, ldLU, ipiv, culme_traits<T>::dataType, B, ldB, dInfo));
    return 0;
}

template <typename T>
static inline int culme_luSolveRight(const int m, const int n, const T *LU, const int ldLU, const int64_t *ipiv,
                                        T *B, const int ldB, T *W, int *dInfo) {
    using TR = culme_traits<T>;
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));
    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);
    const cublasOperation_t opT = TR::isComplex ? CUBLAS_OP_C : CUBLAS_OP_T;
    /* X * M = B <=> M^H X^H = B^H */
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, opT, CUBLAS_OP_N, n, m, &one, B, ldB, &zero, W, n, W, n));
    CHECK_CULME(culme_luSolveLeft<T>(n, m, opT, LU, ldLU, ipiv, W, n, dInfo));
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, opT, CUBLAS_OP_N, m, n, &one, W, n, &zero, B, ldB, B, ldB));
    return 0;
}

/*-----------------------------------------------------------------------------
 * matrix inversion with the random butterfly transform (RBT)
 * partial pivoting dominates the getrf cost on current GPUs (measured
 * factors of 4-12x over the non-pivoted factorization), the sign
 * function iterations therefore invert via
 * A_r = U^T A V with depth-2 random butterflies followed by the
 * non-pivoted LU and A^-1 = V A_r^-1 U^T, see
 *   Parker (1995), Random butterfly transformations with applications in
 *   computational linear algebra
 *   Baboulin, Dongarra, Tomov et al. (2013), Accelerating linear system
 *   solutions using randomization techniques
 * cuSolver exposes no local pivoting, the lost accuracy of the non-pivoted
 * factorization is restored by one Newton refinement step of the inverse
 * X <- X + X (I - A X) (two GEMMs, far cheaper than the pivoting), plus a
 * O(m^2) residual probe with a fallback to the partial pivoted path,
 * callers additionally request the pivoted path directly for the final
 * iterations near convergence (accurate mode)
 *
 * a depth-1 butterfly is B = H D with the scaled Hadamard factor
 * H = (1/sqrt(2)) [I I; I -I] and a positive random diagonal D, the
 * depth-2 transforms are U = diag(B', B'') B and require the padded
 * dimension to be divisible by four, the input is embedded into
 * diag(A, I) of the rounded-up size
 *-----------------------------------------------------------------------------*/

/* in-place butterfly level on the rows [r0, r0 + 2h) of the mp x mp
 * matrix, mode 0: A := (D H) A = B^T A, mode 1: A := (H D) A = B A */
template <typename T>
__global__ void culme_rbtLeftKernel(const int mp, T *A, const int r0, const int h, const T *d, const int mode) {
    const T s = cm_fromReal<T>(0.7071067811865476);
    for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < static_cast<size_t>(h) * mp; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int i = static_cast<int>(idx % h);
        const size_t c = idx / h;
        T *p1 = A + r0 + i + c * mp;
        T *p2 = A + r0 + h + i + c * mp;
        const T x = *p1;
        const T y = *p2;
        if (mode == 0) {
            *p1 = cm_mul(d[i], cm_mul(s, cm_add(x, y)));
            *p2 = cm_mul(d[h + i], cm_mul(s, cm_sub(x, y)));
        } else {
            const T tx = cm_mul(d[i], x);
            const T ty = cm_mul(d[h + i], y);
            *p1 = cm_mul(s, cm_add(tx, ty));
            *p2 = cm_mul(s, cm_sub(tx, ty));
        }
    }
}

/* in-place butterfly level on the columns [c0, c0 + 2h), mode 0:
 * A := A (H D) = A B, mode 1: A := A (D H) = A B^T */
template <typename T>
__global__ void culme_rbtRightKernel(const int mp, T *A, const int c0, const int h, const T *d, const int mode) {
    const T s = cm_fromReal<T>(0.7071067811865476);
    for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < static_cast<size_t>(h) * mp; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int j = static_cast<int>(idx % h);
        const size_t r = idx / h;
        T *p1 = A + r + (static_cast<size_t>(c0) + j) * mp;
        T *p2 = A + r + (static_cast<size_t>(c0) + h + j) * mp;
        const T x = *p1;
        const T y = *p2;
        if (mode == 0) {
            *p1 = cm_mul(cm_mul(s, cm_add(x, y)), d[j]);
            *p2 = cm_mul(cm_mul(s, cm_sub(x, y)), d[h + j]);
        } else {
            const T tx = cm_mul(x, d[j]);
            const T ty = cm_mul(y, d[h + j]);
            *p1 = cm_mul(s, cm_add(tx, ty));
            *p2 = cm_mul(s, cm_sub(tx, ty));
        }
    }
}

/* identity on the padding rows [m, mp) of diag(A, I) */
template <typename T>
__global__ void culme_rbtPadEyeKernel(const int m, const int mp, T *A) {
    for (int i = m + blockIdx.x * blockDim.x + threadIdx.x; i < mp; i += gridDim.x * blockDim.x) {
        A[i + static_cast<size_t>(i) * mp] = cm_fromReal<T>(1.0);
    }
}

static inline int culme_rbtPad(const int m) {
    return (m + 3) & ~3;
}

template <typename T>
struct culme_rbtInvWs {
    T *Wp = nullptr;    /* mp x mp padded work, factorized in place */
    T *Ip = nullptr;    /* mp x mp padded inverse */
    T *Rp = nullptr;    /* mp x mp refinement scratch */
    T *uL = nullptr;    /* 2 mp left butterfly diagonals (level 1, level 2) */
    T *uR = nullptr;    /* 2 mp right butterfly diagonals */
    T *vp = nullptr;    /* 3 mp probe vectors w, b, r */
    int64_t *ipiv = nullptr;
    int *dInfo = nullptr;
    void *dLuWork = nullptr;
    size_t dLuBytes = 0;
    T *hStage = nullptr; /* 5 mp host staging of the diagonals and probe */
    int *hInfo = nullptr;
    void *hLuWork = nullptr;
    size_t hLuBytes = 0;
    int mpMax = 0;        /* padded capacity, calls may use any m <= capacity */
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
};

template <typename T>
static inline void culme_rbtInvWsBufferSize(const int mx, culme_arena *da, culme_arena *ha) {
    const size_t mp = culme_rbtPad(mx);
    da->take<T>(mp * mp);
    da->take<T>(mp * mp);
    da->take<T>(mp * mp);
    da->take<T>(2 * mp);
    da->take<T>(2 * mp);
    da->take<T>(3 * mp);
    da->take<int64_t>(mp);
    da->take<int>(2);
    size_t dLu = 0;
    size_t hLu = 0;
    culme_getrfBufferSizes<T>(static_cast<int>(mp), &dLu, &hLu);
    da->take<unsigned char>(dLu);
    ha->take<T>(5 * mp);
    ha->take<int>(2);
    ha->take<unsigned char>(hLu);
}

/* carve the workspace, the diagonals are drawn per call */
template <typename T>
static inline int culme_rbtInvWsInit(const int mx, culme_rbtInvWs<T> &ws, culme_arena &da, culme_arena &ha) {
    const int mp = culme_rbtPad(mx);
    ws.mpMax = mp;
    ws.seed = culme_drawSeed();
    ws.Wp = da.take<T>(static_cast<size_t>(mp) * mp);
    ws.Ip = da.take<T>(static_cast<size_t>(mp) * mp);
    ws.Rp = da.take<T>(static_cast<size_t>(mp) * mp);
    ws.uL = da.take<T>(2 * static_cast<size_t>(mp));
    ws.uR = da.take<T>(2 * static_cast<size_t>(mp));
    ws.vp = da.take<T>(3 * static_cast<size_t>(mp));
    ws.ipiv = da.take<int64_t>(mp);
    ws.dInfo = da.take<int>(2);
    CHECK_CULME(culme_getrfBufferSizes<T>(mp, &ws.dLuBytes, &ws.hLuBytes));
    ws.dLuWork = da.take<unsigned char>(ws.dLuBytes);
    ws.hStage = ha.take<T>(5 * static_cast<size_t>(mp));
    ws.hInfo = ha.take<int>(2);
    ws.hLuWork = ha.take<unsigned char>(ws.hLuBytes);
    return 0;
}

/*-----------------------------------------------------------------------------
 * fused convergence norms of the sign iterations: one pass computes
 * ||A - B||_F^2 and ||A||_F^2 (component wise, so complex types reduce
 * over twice the elements), replacing one GEAM, two nrm2 kernels and two
 * blocking cuBLAS synchronizations per iteration
 *-----------------------------------------------------------------------------*/
template <typename S>
__global__ static void culme_diffNrm2Kernel(const size_t n, const S *A, const S *B, double *out) {
    __shared__ double sd[256];
    __shared__ double sa[256];
    double d2 = 0.0;
    double a2 = 0.0;
    for (size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; k < n; k += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const double a = static_cast<double>(A[k]);
        const double d = a - static_cast<double>(B[k]);
        a2 += a * a;
        d2 += d * d;
    }
    sd[threadIdx.x] = d2;
    sa[threadIdx.x] = a2;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < static_cast<unsigned>(s)) {
            sd[threadIdx.x] += sd[threadIdx.x + s];
            sa[threadIdx.x] += sa[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(out, sd[0]);
        atomicAdd(out + 1, sa[0]);
    }
}

/* enqueue the fused norm pass, dOut must hold 2 doubles (zeroed here),
 * the result is NOT synchronized, read dOut after a stream sync */
template <typename T>
static inline int culme_diffNrm2(const size_t nElem, const T *A, const T *B, double *dOut, cudaStream_t stream) {
    using S = typename culme_traits<T>::S;
    const size_t n = nElem * (culme_traits<T>::isComplex ? 2 : 1);
    CHECK_CUDA(cudaMemsetAsync(dOut, 0, 2 * sizeof(double), stream));
    const int ng = static_cast<int>((n + 255) / 256) > 1024 ? 1024 : static_cast<int>((n + 255) / 256);
    culme_diffNrm2Kernel<S><<<ng, 256, 0, stream>>>(n, reinterpret_cast<const S *>(A), reinterpret_cast<const S *>(B), dOut);
    CHECK_CUDA(cudaGetLastError());
    return 0;
}

/* Inv = A^-1 with log |det A|, RBT + non-pivoted LU with a residual probe
 * and a partial pivoted fallback
 * accurate signals the final sign iterations near convergence: there the
 * iterate approximates its own inverse (A ~ sign(A) = A^-1), so a few
 * factorization-free Schulz steps X <- X (2I - A X) starting from X = A
 * square the residual (I - A^2)^(2^k); the result is accepted only if the
 * same O(m^2) probe as in the RBT path passes, otherwise the partial
 * pivoted path runs (so accurate stays correct for arbitrary matrices,
 * the Schulz attempt is then just wasted work)
 * returns 0 on success, 1 if A is singular, -1 on errors */
template <typename T>
static inline int culme_rbtInvert(const int m, const T *A, const int ldA, T *Inv, const int ldInv,
                                     const bool accurate, double *logdet, culme_rbtInvWs<T> &ws) {
    using TR = culme_traits<T>;
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));
    cudaStream_t stream = culme_getStream();
    const int mp = culme_rbtPad(m);
    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);
    const T mone = cm_fromReal<T>(-1.0);
    const int h1 = mp / 2;
    const int h2 = mp / 4;
    const int ng = (mp * h1 + 255) / 256;

    /* below the lower bound the saved pivoting time does not cover the
     * extra launches and the probe synchronization, above the upper bound
     * the O(m^3) Newton refinement of the inverse outgrows the O(m^2)
     * pivoting overhead (the complex refinement GEMMs cost four times
     * the real ones), CULME_NO_RBT=1 disables the path */
    static const bool rbtDisabled = (getenv("CULME_NO_RBT") != nullptr);
    const culme_tuning_t &tun = culme_tuning();
    const bool rbtWorthwhile = !rbtDisabled && (m >= tun.rbtMin) && (m <= (TR::isComplex ? tun.rbtMaxCplx : tun.rbtMaxReal));

    /* per call the staging is redirected to the thread-local pinned scratch,
     * otherwise every async copy from the pageable workspace synchronizes
     * the stream, the content is transient within this call so all
     * workspaces of the thread may alias the scratch, the pointer is
     * re-fetched per call because the scratch may move when a later
     * workspace requests a larger size */
    T *hStage = ws.hStage;
    int *hInfo = ws.hInfo;
    {
        const size_t stageBytes = 5 * static_cast<size_t>(mp) * sizeof(T);
        unsigned char *pin = static_cast<unsigned char *>(culme_pinnedScratch(stageBytes + 2 * sizeof(int)));
        if (pin != nullptr) {
            hStage = reinterpret_cast<T *>(pin);
            hInfo = reinterpret_cast<int *>(pin + stageBytes);
        }
    }

    if (!accurate && rbtWorthwhile) {
        /* draw the butterfly diagonals exp(u/10), u uniform in [-1, 1],
         * and the probe vector, the previous upload is stream ordered and
         * already consumed (the factorization below synchronizes) */
        double logUV = 0.0;
        uint64_t seed = ws.seed;
        for (int i = 0; i < 4 * mp; ++i) {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            const double u = static_cast<double>(seed >> 11) * (2.0 / 9007199254740992.0) - 1.0;
            const double dv = std::exp(0.1 * u);
            hStage[i] = cm_fromReal<T>(dv);
            logUV += std::log(dv);
        }
        for (int i = 4 * mp; i < 5 * mp; ++i) {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            hStage[i] = cm_fromReal<T>(static_cast<double>(seed >> 11) * (2.0 / 9007199254740992.0) - 1.0);
        }
        ws.seed = seed;
        CHECK_CUDA(cudaMemcpyAsync(ws.uL, hStage, 2 * static_cast<size_t>(mp) * sizeof(T), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(ws.uR, hStage + 2 * static_cast<size_t>(mp), 2 * static_cast<size_t>(mp) * sizeof(T), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(ws.vp, hStage + 4 * static_cast<size_t>(mp), static_cast<size_t>(mp) * sizeof(T), cudaMemcpyHostToDevice, stream));

        /* embed diag(A, I) and transform W := U^T A_pad V */
        CHECK_CUDA(cudaMemsetAsync(ws.Wp, 0, static_cast<size_t>(mp) * mp * sizeof(T), stream));
        CHECK_CUDA(cudaMemcpy2DAsync(ws.Wp, mp * sizeof(T), A, static_cast<size_t>(ldA) * sizeof(T),
                                     static_cast<size_t>(m) * sizeof(T), m, cudaMemcpyDeviceToDevice, stream));
        if (mp > m) {
            culme_rbtPadEyeKernel<T><<<1, 32, 0, stream>>>(m, mp, ws.Wp);
        }
        typename TR::S nA = 0; /* ||A||_F of the embedded copy for the probe */
        CHECK_CUBLAS(TR::cublasXnrm2(cublasH, mp * mp, ws.Wp, &nA));
        culme_rbtLeftKernel<T><<<ng, 256, 0, stream>>>(mp, ws.Wp, 0, h2, ws.uL + mp, 0);
        culme_rbtLeftKernel<T><<<ng, 256, 0, stream>>>(mp, ws.Wp, h1, h2, ws.uL + mp + h1, 0);
        culme_rbtLeftKernel<T><<<ng, 256, 0, stream>>>(mp, ws.Wp, 0, h1, ws.uL, 0);
        culme_rbtRightKernel<T><<<ng, 256, 0, stream>>>(mp, ws.Wp, 0, h2, ws.uR + mp, 0);
        culme_rbtRightKernel<T><<<ng, 256, 0, stream>>>(mp, ws.Wp, h1, h2, ws.uR + mp + h1, 0);
        culme_rbtRightKernel<T><<<ng, 256, 0, stream>>>(mp, ws.Wp, 0, h1, ws.uR, 0);
        CHECK_CUDA(cudaGetLastError());

        /* non-pivoted LU and the padded inverse of the transformed matrix */
        double logdetR = 0.0;
        const int sing = culme_luFactor<T>(mp, ws.Wp, mp, nullptr, ws.dLuWork, ws.dLuBytes, ws.hLuWork, ws.hLuBytes,
                                              ws.dInfo, hInfo, hStage, &logdetR, stream);
        if (sing < 0) {
            return -1;
        }
        if (sing == 0) {
            CHECK_CULME(culme_setEye<T>(mp, ws.Ip, mp, stream));
            CHECK_CULME(culme_luSolveLeft<T>(mp, mp, CUBLAS_OP_N, ws.Wp, mp, nullptr, ws.Ip, mp, ws.dInfo + 1));

            /* Inv_pad = V X U^T */
            culme_rbtLeftKernel<T><<<ng, 256, 0, stream>>>(mp, ws.Ip, 0, h1, ws.uR, 1);
            culme_rbtLeftKernel<T><<<ng, 256, 0, stream>>>(mp, ws.Ip, 0, h2, ws.uR + mp, 1);
            culme_rbtLeftKernel<T><<<ng, 256, 0, stream>>>(mp, ws.Ip, h1, h2, ws.uR + mp + h1, 1);
            culme_rbtRightKernel<T><<<ng, 256, 0, stream>>>(mp, ws.Ip, 0, h1, ws.uL, 1);
            culme_rbtRightKernel<T><<<ng, 256, 0, stream>>>(mp, ws.Ip, 0, h2, ws.uL + mp, 1);
            culme_rbtRightKernel<T><<<ng, 256, 0, stream>>>(mp, ws.Ip, h1, h2, ws.uL + mp + h1, 1);
            CHECK_CUDA(cudaGetLastError());

            /* one Newton refinement step X <- X + X (I - A X) on the leading
             * block restores the accuracy lost without pivoting, the LU
             * factors in Wp are consumed and Wp becomes a scratch */
            T *X = ws.Ip;
            CHECK_CULME(culme_setEye<T>(m, ws.Rp, mp, stream));
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &mone, A, ldA, X, mp, &one, ws.Rp, mp));
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, X, mp, ws.Rp, mp, &zero, ws.Wp, mp));
            CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, &one, X, mp, &one, ws.Wp, mp, X, mp));

            /* residual probe r = A (Inv w) - w on the leading m x m block */
            T *w = ws.vp;
            T *b = ws.vp + mp;
            T *r = ws.vp + 2 * static_cast<size_t>(mp);
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, 1, m, &one, ws.Ip, mp, w, mp, &zero, b, mp));
            CHECK_CUDA(cudaMemcpyAsync(r, w, static_cast<size_t>(m) * sizeof(T), cudaMemcpyDeviceToDevice, stream));
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, 1, m, &one, A, ldA, b, mp, &mone, r, mp));
            typename TR::S nr = 0;
            typename TR::S nb = 0;
            typename TR::S nw = 0;
            CHECK_CUBLAS(TR::cublasXnrm2(cublasH, m, r, &nr));
            CHECK_CUBLAS(TR::cublasXnrm2(cublasH, m, b, &nb));
            CHECK_CUBLAS(TR::cublasXnrm2(cublasH, m, w, &nw));
            /* the pivoted reference achieves ~10 eps ||A|| ||x||, accept a
             * moderate growth factor on top of that */
            const double rel = static_cast<double>(nr) /
                               (static_cast<double>(nA) * static_cast<double>(nb) + static_cast<double>(nw));
            const double probeTol = 1e4 * TR::eps;
            if (rel <= probeTol) {
                if (logdet != nullptr) {
                    *logdet = logdetR - logUV;
                }
                CHECK_CUDA(cudaMemcpy2DAsync(Inv, static_cast<size_t>(ldInv) * sizeof(T), ws.Ip, static_cast<size_t>(mp) * sizeof(T),
                                             static_cast<size_t>(m) * sizeof(T), m, cudaMemcpyDeviceToDevice, stream));
                return 0;
            }
        }
        /* zero pivot or failed probe: fall through to the pivoted path */
#ifdef CULME_RBT_DEBUG
        fprintf(stderr, "rbt fallback m=%d\n", m);
#endif
    }

    /* Schulz endgame for the final sign iterations, GEMM only,
     * CULME_NO_NS=1 disables the path */
    static const bool nsDisabled = (getenv("CULME_NO_NS") != nullptr);
    if (accurate && !nsDisabled && m >= 2) {
        /* fresh probe vector */
        uint64_t seed = ws.seed;
        for (int i = 0; i < m; ++i) {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            hStage[i] = cm_fromReal<T>(static_cast<double>(seed >> 11) * (2.0 / 9007199254740992.0) - 1.0);
        }
        ws.seed = seed;
        CHECK_CUDA(cudaMemcpyAsync(ws.vp, hStage, static_cast<size_t>(m) * sizeof(T), cudaMemcpyHostToDevice, stream));

        /* || A ||_F for the probe scaling */
        typename TR::S nA = 0;
        if (ldA == m) {
            CHECK_CUBLAS(TR::cublasXnrm2(cublasH, m * m, A, &nA));
        } else {
            CHECK_CUDA(cudaMemcpy2DAsync(ws.Wp, static_cast<size_t>(m) * sizeof(T), A, static_cast<size_t>(ldA) * sizeof(T),
                                         static_cast<size_t>(m) * sizeof(T), m, cudaMemcpyDeviceToDevice, stream));
            CHECK_CUBLAS(TR::cublasXnrm2(cublasH, m * m, ws.Wp, &nA));
        }

        /* X_0 = A, then X <- X (2I - A X) = 2 X - X (A X) */
        const T two = cm_fromReal<T>(2.0);
        T *X = ws.Ip;
        CHECK_CUDA(cudaMemcpy2DAsync(X, static_cast<size_t>(mp) * sizeof(T), A, static_cast<size_t>(ldA) * sizeof(T),
                                     static_cast<size_t>(m) * sizeof(T), m, cudaMemcpyDeviceToDevice, stream));
        for (int k = 0; k < 3; ++k) {
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, A, ldA, X, mp, &zero, ws.Wp, mp));
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, X, mp, ws.Wp, mp, &zero, ws.Rp, mp));
            CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, &two, X, mp, &mone, ws.Rp, mp, X, mp));
            /* probe after every step: the very last sign iterations are so
             * close that a single squaring already passes, saving 2 GEMMs */
            /* probe r = A (X w) - w */
            T *w = ws.vp;
            T *b = ws.vp + mp;
            T *r = ws.vp + 2 * static_cast<size_t>(mp);
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, 1, m, &one, X, mp, w, mp, &zero, b, mp));
            CHECK_CUDA(cudaMemcpyAsync(r, w, static_cast<size_t>(m) * sizeof(T), cudaMemcpyDeviceToDevice, stream));
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, 1, m, &one, A, ldA, b, mp, &mone, r, mp));
            typename TR::S nr = 0;
            typename TR::S nb = 0;
            typename TR::S nw = 0;
            CHECK_CUBLAS(TR::cublasXnrm2(cublasH, m, r, &nr));
            CHECK_CUBLAS(TR::cublasXnrm2(cublasH, m, b, &nb));
            CHECK_CUBLAS(TR::cublasXnrm2(cublasH, m, w, &nw));
            const double rel = static_cast<double>(nr) /
                               (static_cast<double>(nA) * static_cast<double>(nb) + static_cast<double>(nw));
            if (rel <= 1e4 * TR::eps) {
                if (logdet != nullptr) {
                    *logdet = 0.0; /* c = 1, the determinantal scaling is moot near convergence */
                }
                CHECK_CUDA(cudaMemcpy2DAsync(Inv, static_cast<size_t>(ldInv) * sizeof(T), X, static_cast<size_t>(mp) * sizeof(T),
                                             static_cast<size_t>(m) * sizeof(T), m, cudaMemcpyDeviceToDevice, stream));
                return 0;
            }
        }
#ifdef CULME_RBT_DEBUG
        fprintf(stderr, "schulz fallback m=%d\n", m);
#endif
    }

    /* partial pivoted reference path on the original matrix */
    CHECK_CUDA(cudaMemcpy2DAsync(ws.Wp, static_cast<size_t>(mp) * sizeof(T), A, static_cast<size_t>(ldA) * sizeof(T),
                                 static_cast<size_t>(m) * sizeof(T), m, cudaMemcpyDeviceToDevice, stream));
    const int sing = culme_luFactor<T>(m, ws.Wp, mp, ws.ipiv, ws.dLuWork, ws.dLuBytes, ws.hLuWork, ws.hLuBytes,
                                          ws.dInfo, hInfo, hStage, logdet, stream);
    if (sing < 0) {
        return -1;
    }
    if (sing > 0) {
        return 1;
    }
    CHECK_CULME(culme_setEye<T>(m, Inv, ldInv, stream));
    CHECK_CULME(culme_luSolveLeft<T>(m, m, CUBLAS_OP_N, ws.Wp, mp, ws.ipiv, Inv, ldInv, ws.dInfo + 1));
    return 0;
}

/*-----------------------------------------------------------------------------
 * matrix sign function Newton iteration for A X + X A^H = Y
 * As (m x m) holds A and is destroyed, the right-hand side Y is iterated in
 * place in d_X and overwritten by the solution X
 * returns 0 on success, 1 if an iterate is singular (eigenvalues on the
 * imaginary axis) and 2 if the iteration does not converge (eigenvalues not
 * in a common open half plane)
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline void culme_signLyapCoreBufferSize(const int m, culme_arena *da, culme_arena *ha) {
    da->take<T>(static_cast<size_t>(m) * m); /* Anext */
    da->take<double>(2);                     /* fused convergence norms */
    da->take<T>(static_cast<size_t>(m) * m); /* Inv */
    da->take<T>(static_cast<size_t>(m) * m); /* T1 */
    culme_rbtInvWsBufferSize<T>(m, da, ha);
    ha->take<T>(m); /* diagonal staging */
}

template <typename T>
static inline int culme_signLyapCore(const int m, T *As, T *d_X, const int ldX, culme_arena &da, culme_arena &ha) {
    using TR = culme_traits<T>;
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));
    cudaStream_t stream = culme_getStream();

    T *Anext = da.take<T>(static_cast<size_t>(m) * m);
    double *dNrm = da.take<double>(2);
    T *Inv = da.take<T>(static_cast<size_t>(m) * m);
    T *T1 = da.take<T>(static_cast<size_t>(m) * m);
    culme_rbtInvWs<T> rbt;
    CHECK_CULME(culme_rbtInvWsInit<T>(m, rbt, da, ha));
    T *hDiag = ha.take<T>(m);

    T *Acur = As;
    const double tol = 10.0 * std::sqrt(TR::eps);
    const int maxit = 100;
    bool lastPass = false;
    bool converged = false;
    double relPrev = 1.0;

    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);

    for (int it = 0; it < maxit; ++it) {
        /* Inv = Acur^-1 and c = |det Acur|^(1/m), RBT path while far from
         * convergence, pivoted for the final quadratic steps */
        const bool accurate = lastPass || relPrev < 1e-4;
#ifdef CULME_RBT_DEBUG
        fprintf(stderr, "signLyap it=%d accurate=%d relPrev=%.2e\n", it, accurate ? 1 : 0, relPrev);
#endif
        double logdet = 0.0;
        const int sing = culme_rbtInvert<T>(m, Acur, m, Inv, m, accurate, &logdet, rbt);
        if (sing < 0) {
            return -1;
        }
        if (sing > 0) {
            fprintf(stderr, "culme Error: singular sign function iterate, eigenvalues on the imaginary axis in %s:%d\n", __FILE__, __LINE__);
            fflush(stderr);
            return 1;
        }
        double c = std::exp(logdet / m);
        if (!std::isfinite(c) || c < 1e-100 || c > 1e100) {
            c = 1.0;
        }

        /* Anext = Acur / (2c) + (c/2) Inv */
        const T a1 = cm_fromReal<T>(0.5 / c);
        const T a2 = cm_fromReal<T>(0.5 * c);
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, &a1, Acur, m, &a2, Inv, m, Anext, m));

        /* Y = Y / (2c) + (c/2) Inv Y Inv^H */
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, Inv, m, d_X, ldX, &zero, T1, m));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, TR::isComplex ? CUBLAS_OP_C : CUBLAS_OP_T, m, m, m, &a2, T1, m, Inv, m, &a1, d_X, ldX));

        /* convergence: || Anext - Acur ||_F / || Anext ||_F, fused one pass */
        CHECK_CULME(culme_diffNrm2<T>(static_cast<size_t>(m) * m, Anext, Acur, dNrm, stream));
        double hNrm[2];
        CHECK_CUDA(cudaMemcpyAsync(hNrm, dNrm, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const double nrmDiff = std::sqrt(hNrm[0]);
        const double nrmA = std::sqrt(hNrm[1]);

        T *tmp = Acur;
        Acur = Anext;
        Anext = tmp;

        relPrev = (nrmA > 0) ? nrmDiff / nrmA : 1.0;
        if (lastPass) {
            converged = true;
            break;
        }
        if (nrmA > 0 && nrmDiff <= tol * nrmA) {
            lastPass = true;
        }
    }
    if (!converged) {
        fprintf(stderr, "culme Error: sign function iteration did not converge in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 2;
    }

    /* the sign of the common half plane from the trace of sign(A) */
    CHECK_CUDA(cudaMemcpy2DAsync(hDiag, sizeof(T), Acur, (static_cast<size_t>(m) + 1) * sizeof(T), sizeof(T), m, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    double tr = 0.0;
    for (int i = 0; i < m; ++i) {
        tr += static_cast<double>(cm_real(hDiag[i]));
    }
    if (std::fabs(tr) < 0.5 * m) {
        fprintf(stderr, "culme Error: eigenvalues are not in a common open half plane in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 2;
    }
    const double sigma = (tr > 0) ? 1.0 : -1.0;

    /* X = sigma / 2 * Y */
    const T sc = cm_fromReal<T>(0.5 * sigma);
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, &sc, d_X, ldX, &zero, d_X, ldX, d_X, ldX));
    return 0;
}

/*-----------------------------------------------------------------------------
 * blocked sign function Newton iteration (Roberts) for A X + X B = Y
 * As (m x m) and Bs (n x n) are destroyed, Y is iterated in place in d_X
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline void culme_signSylvCoreBufferSize(const int m, const int n, culme_arena *da, culme_arena *ha) {
    const int mx = (m > n) ? m : n;
    da->take<T>(static_cast<size_t>(m) * m); /* Anext */
    da->take<double>(4);                     /* fused convergence norms */
    da->take<T>(static_cast<size_t>(m) * m); /* InvA */
    da->take<T>(static_cast<size_t>(n) * n); /* Bnext */
    da->take<T>(static_cast<size_t>(n) * n); /* InvB */
    da->take<T>(static_cast<size_t>(m) * n); /* T1 */
    culme_rbtInvWsBufferSize<T>(mx, da, ha);
    ha->take<T>(mx);
}

template <typename T>
static inline int culme_signSylvCore(const int m, const int n, T *As, T *Bs, T *d_X, const int ldX,
                                        culme_arena &da, culme_arena &ha) {
    using TR = culme_traits<T>;
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));
    cudaStream_t stream = culme_getStream();

    const int mx = (m > n) ? m : n;
    T *Anext = da.take<T>(static_cast<size_t>(m) * m);
    double *dNrm = da.take<double>(4);
    T *InvA = da.take<T>(static_cast<size_t>(m) * m);
    T *Bnext = da.take<T>(static_cast<size_t>(n) * n);
    T *InvB = da.take<T>(static_cast<size_t>(n) * n);
    T *T1 = da.take<T>(static_cast<size_t>(m) * n);
    culme_rbtInvWs<T> rbt;
    CHECK_CULME(culme_rbtInvWsInit<T>(mx, rbt, da, ha));
    T *hDiag = ha.take<T>(mx);

    T *Acur = As;
    T *Bcur = Bs;
    const double tol = 10.0 * std::sqrt(TR::eps);
    const int maxit = 100;
    bool lastPass = false;
    bool converged = false;
    double relPrev = 1.0;

    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);

    for (int it = 0; it < maxit; ++it) {
        /* InvA = Acur^-1, InvB = Bcur^-1 with the determinant scaling */
        const bool accurate = lastPass || relPrev < 1e-4;
        double logdetA = 0.0;
        double logdetB = 0.0;
        int sing = culme_rbtInvert<T>(m, Acur, m, InvA, m, accurate, &logdetA, rbt);
        if (sing == 0) {
            sing = culme_rbtInvert<T>(n, Bcur, n, InvB, n, accurate, &logdetB, rbt);
        }
        if (sing < 0) {
            return -1;
        }
        if (sing > 0) {
            fprintf(stderr, "culme Error: singular sign function iterate, eigenvalues on the imaginary axis in %s:%d\n", __FILE__, __LINE__);
            fflush(stderr);
            return 1;
        }
        double c = std::exp((logdetA + logdetB) / (m + n));
        if (!std::isfinite(c) || c < 1e-100 || c > 1e100) {
            c = 1.0;
        }

        /* Anext = Acur / (2c) + (c/2) InvA, Bnext analogously */
        const T a1 = cm_fromReal<T>(0.5 / c);
        const T a2 = cm_fromReal<T>(0.5 * c);
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, &a1, Acur, m, &a2, InvA, m, Anext, m));
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, n, n, &a1, Bcur, n, &a2, InvB, n, Bnext, n));

        /* Y = Y / (2c) + (c/2) InvA Y InvB */
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, m, &one, InvA, m, d_X, ldX, &zero, T1, m));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, n, &a2, T1, m, InvB, n, &a1, d_X, ldX));

        /* convergence on both coefficient iterates, fused one pass each */
        CHECK_CULME(culme_diffNrm2<T>(static_cast<size_t>(m) * m, Anext, Acur, dNrm, stream));
        CHECK_CULME(culme_diffNrm2<T>(static_cast<size_t>(n) * n, Bnext, Bcur, dNrm + 2, stream));
        double hNrm[4];
        CHECK_CUDA(cudaMemcpyAsync(hNrm, dNrm, 4 * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const double nrmDiffA = std::sqrt(hNrm[0]);
        const double nrmA = std::sqrt(hNrm[1]);
        const double nrmDiffB = std::sqrt(hNrm[2]);
        const double nrmB = std::sqrt(hNrm[3]);

        T *tmp = Acur;
        Acur = Anext;
        Anext = tmp;
        tmp = Bcur;
        Bcur = Bnext;
        Bnext = tmp;

        const double relA = (nrmA > 0) ? nrmDiffA / nrmA : 1.0;
        const double relB = (nrmB > 0) ? nrmDiffB / nrmB : 1.0;
        relPrev = (relA > relB) ? relA : relB;
        if (lastPass) {
            converged = true;
            break;
        }
        if (nrmA > 0 && nrmB > 0 && nrmDiffA <= tol * nrmA && nrmDiffB <= tol * nrmB) {
            lastPass = true;
        }
    }
    if (!converged) {
        fprintf(stderr, "culme Error: sign function iteration did not converge in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 2;
    }

    /* both spectra have to lie in the same open half plane */
    CHECK_CUDA(cudaMemcpy2DAsync(hDiag, sizeof(T), Acur, (static_cast<size_t>(m) + 1) * sizeof(T), sizeof(T), m, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    double trA = 0.0;
    for (int i = 0; i < m; ++i) {
        trA += static_cast<double>(cm_real(hDiag[i]));
    }
    CHECK_CUDA(cudaMemcpy2DAsync(hDiag, sizeof(T), Bcur, (static_cast<size_t>(n) + 1) * sizeof(T), sizeof(T), n, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    double trB = 0.0;
    for (int i = 0; i < n; ++i) {
        trB += static_cast<double>(cm_real(hDiag[i]));
    }
    if (std::fabs(trA) < 0.5 * m || std::fabs(trB) < 0.5 * n || (trA > 0) != (trB > 0)) {
        fprintf(stderr, "culme Error: eigenvalues are not in a common open half plane in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 2;
    }
    const double sigma = (trA > 0) ? 1.0 : -1.0;

    /* X = sigma / 2 * Y */
    const T sc = cm_fromReal<T>(0.5 * sigma);
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &sc, d_X, ldX, &zero, d_X, ldX, d_X, ldX));
    return 0;
}

/*-----------------------------------------------------------------------------
 * squared Smith iteration for A X B + sgn X = Y
 * the solution is X = sgn * sum_j (-sgn)^j A^j Y B^j, the doubling iteration
 * S <- S + s A_k S B_k, A_k <- A_k^2, B_k <- B_k^2 converges quadratically
 * for rho(A) * rho(B) < 1
 * As (m x m) and Bs (n x n) are destroyed, Y is iterated in place in d_X
 * returns 0 on success and 2 if the iteration does not converge
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline void culme_smithCoreBufferSize(const int m, const int n, culme_arena *da, culme_arena *ha) {
    da->take<T>(static_cast<size_t>(m) * m); /* Atmp */
    da->take<T>(static_cast<size_t>(n) * n); /* Btmp */
    da->take<T>(static_cast<size_t>(m) * n); /* U */
    ha->take<int>(2);
}

template <typename T>
static inline int culme_smithCore(const int m, const int n, const double sgn, T *As, T *Bs, T *d_X, const int ldX,
                                     culme_arena &da, culme_arena &ha) {
    using TR = culme_traits<T>;
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));

    T *Atmp = da.take<T>(static_cast<size_t>(m) * m);
    T *Btmp = da.take<T>(static_cast<size_t>(n) * n);
    T *U = da.take<T>(static_cast<size_t>(m) * n);
    ha.take<int>(2);

    T *Acur = As;
    T *Bcur = Bs;
    double s = -sgn; /* multiplier of the next doubling, s^(2^k) collapses to +1 after the first step */
    const int maxit = 60;
    const double tol = TR::eps;
    bool converged = false;

    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);

    for (int it = 0; it < maxit; ++it) {
        /* convergence: the tail is bounded by ||A_k||_F ||S||_F ||B_k||_F */
        typename TR::S nrmA = 0;
        typename TR::S nrmB = 0;
        CHECK_CUBLAS(TR::cublasXnrm2(cublasH, m * m, Acur, &nrmA));
        CHECK_CUBLAS(TR::cublasXnrm2(cublasH, n * n, Bcur, &nrmB));
        const double contrib = static_cast<double>(nrmA) * static_cast<double>(nrmB);
        if (contrib <= tol) {
            converged = true;
            break;
        }
        if (!std::isfinite(contrib) || contrib > 1e60) {
            break; /* divergence, rho(A) * rho(B) >= 1 */
        }

        /* S = S + s (A_k S) B_k */
        const T ss = cm_fromReal<T>(s);
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, m, &one, Acur, m, d_X, ldX, &zero, U, m));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, n, &ss, U, m, Bcur, n, &one, d_X, ldX));

        /* A_k <- A_k^2, B_k <- B_k^2 */
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, Acur, m, Acur, m, &zero, Atmp, m));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, Bcur, n, Bcur, n, &zero, Btmp, n));
        T *tmp = Acur;
        Acur = Atmp;
        Atmp = tmp;
        tmp = Bcur;
        Bcur = Btmp;
        Btmp = tmp;

        s = 1.0;
    }
    if (!converged) {
        fprintf(stderr, "culme Error: Smith iteration did not converge, spectral radius condition violated in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 2;
    }

    /* X = sgn * S */
    const T sc = cm_fromReal<T>(sgn);
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &sc, d_X, ldX, &zero, d_X, ldX, d_X, ldX));
    return 0;
}
