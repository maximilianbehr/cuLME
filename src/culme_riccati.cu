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
 * algebraic Riccati solvers
 *
 * CARE:  op(A)^H X + X op(A) - X G X + Q = 0,  G and Q Hermitian PSD
 *
 *   solved via the matrix sign function of the Hamiltonian
 *     H = [ op(A)  -G; -Q  -op(A)^H ]
 *   (Roberts 1980): with S = sign(H) the stabilizing solution satisfies the
 *   consistent overdetermined system [S12; S22 + I] X = -[S11 + I; S21],
 *   solved here through its normal equations, the result is polished by
 *   Newton steps (Kleinman 1968): each step solves the Lyapunov equation
 *     (op(A) - G X)^H D + D (op(A) - G X) = -R(X)
 *   with the existing sign function Lyapunov solver, the closed loop
 *   op(A) - G X is stable so the spectral requirement holds by construction
 *
 * DARE:  X = op(A)^H X (I + G X)^-1 op(A) + Q,  G and Q Hermitian PSD
 *
 *   solved by the structure preserving doubling algorithm (SDA),
 *   see Chu, Fan, Lin (2005):
 *     A_{k+1} = A_k V A_k                  V = (I + G_k P_k)^-1
 *     G_{k+1} = G_k + A_k V G_k A_k^H
 *     P_{k+1} = P_k + A_k^H P_k V A_k
 *   P_k converges quadratically to the stabilizing solution X
 *
 * both solvers take the right-hand side Q in d_X and overwrite it with X,
 * the inversions reuse the probed RBT/non-pivoted fast path
 *-----------------------------------------------------------------------------*/

#include <cmath>

#include "culme.h"
#include "culme_gecore.h"
#include "culme_handles.h"
#include "culme_math.h"
#include "culme_traits.h"
#include "culme_trcore.h"

constexpr int CULME_CARESIGNIT = 100; /* sign iteration limit */
constexpr int CULME_CARENEWTON = 4;   /* Newton polishing limit */
constexpr int CULME_DARESDAIT = 80;   /* doubling iteration limit */

/*-----------------------------------------------------------------------------
 * solver dispatch for the Newton polishing
 *-----------------------------------------------------------------------------*/
template <typename T>
struct culme_riccApi;

#define CULME_RICC_API(T, P)                                                                                                                                   \
    template <>                                                                                                                                                \
    struct culme_riccApi<T> {                                                                                                                                  \
        static int geLyapBS(int m, size_t *d, size_t *h) { return culme_##P##GeLyapBufferSize(m, d, h); }                                                      \
        static int geLyap(char ta, int m, const T *A, int la, T *X, int lx, void *db, void *hb) { return culme_##P##GeLyap(ta, m, A, la, X, lx, db, hb); }     \
    };

CULME_RICC_API(float, s)
CULME_RICC_API(double, d)
CULME_RICC_API(cuComplex, c)
CULME_RICC_API(cuDoubleComplex, z)

/*-----------------------------------------------------------------------------
 * helpers: add alpha to the diagonal, fill with zeros handled by geam
 *-----------------------------------------------------------------------------*/
template <typename T>
__global__ static void culme_riccAddDiagKernel(const int m, T *A, const int ldA, const double alpha) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) {
        A[i + static_cast<size_t>(i) * ldA] = cm_add(A[i + static_cast<size_t>(i) * ldA], cm_fromReal<T>(alpha));
    }
}

template <typename T>
static inline int culme_riccAddDiag(const int m, T *A, const int ldA, const double alpha, cudaStream_t stream) {
    culme_riccAddDiagKernel<T><<<(m + 255) / 256, 256, 0, stream>>>(m, A, ldA, alpha);
    CHECK_CUDA(cudaGetLastError());
    return 0;
}

/* copy a block, C = alpha * op(Asub) */
template <typename T>
static inline int culme_riccCopy(cublasHandle_t cublasH, const cublasOperation_t op, const int rows, const int cols,
                                 const double alpha, const T *A, const int ldA, T *C, const int ldC) {
    using TR = culme_traits<T>;
    const T a = cm_fromReal<T>(alpha);
    const T zero = cm_fromReal<T>(0.0);
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, op, CUBLAS_OP_N, rows, cols, &a, A, ldA, &zero, C, ldC, C, ldC));
    return 0;
}

/*-----------------------------------------------------------------------------
 * plain matrix sign iteration with determinantal scaling, in place on W
 * (n x n), Anext is an n x n scratch, Diff holds the two fused norms
 * returns 0 on success, 1 on singular iterates, 2 without convergence
 *-----------------------------------------------------------------------------*/
template <typename T>
static int culme_riccSign(const int n, T *W, T *Anext, T *Inv, double *Diff, culme_rbtInvWs<T> &ws) {
    using TR = culme_traits<T>;
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));
    cudaStream_t stream = culme_getStream();

    const double tol = 10.0 * std::sqrt(TR::eps);
    T *Acur = W;
    bool lastPass = false;
    double relPrev = 1.0;

    for (int it = 0; it < CULME_CARESIGNIT; ++it) {
        const bool accurate = lastPass || relPrev < 1e-4;
        double logdet = 0.0;
        const int sing = culme_rbtInvert<T>(n, Acur, n, Inv, n, accurate, &logdet, ws);
        if (sing < 0) {
            return -1;
        }
        if (sing > 0) {
            return 1;
        }
        double c = std::exp(logdet / n);
        if (!std::isfinite(c) || c < 1e-100 || c > 1e100) {
            c = 1.0;
        }
        const T a1 = cm_fromReal<T>(0.5 / c);
        const T a2 = cm_fromReal<T>(0.5 * c);
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, n, n, &a1, Acur, n, &a2, Inv, n, Anext, n));

        CHECK_CULME(culme_diffNrm2<T>(static_cast<size_t>(n) * n, Anext, Acur, Diff, stream));
        double hNrm[2];
        CHECK_CUDA(cudaMemcpyAsync(hNrm, Diff, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const double nrmDiff = std::sqrt(hNrm[0]);
        const double nrmA = std::sqrt(hNrm[1]);

        T *tmp = Acur;
        Acur = Anext;
        Anext = tmp;

        relPrev = (nrmA > 0) ? nrmDiff / nrmA : 1.0;
        if (lastPass) {
            break;
        }
        if (nrmA > 0 && nrmDiff <= tol * nrmA) {
            lastPass = true;
        }
        if (it == CULME_CARESIGNIT - 1) {
            return 2;
        }
    }
    if (Acur != W) {
        CHECK_CUDA(cudaMemcpyAsync(W, Acur, static_cast<size_t>(n) * n * sizeof(T), cudaMemcpyDeviceToDevice, culme_getStream()));
    }
    return 0;
}

/*-----------------------------------------------------------------------------
 * CARE
 *-----------------------------------------------------------------------------*/
template <typename T>
static int culme_careBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {
    if (m < 0 || !d_bufferSize || !h_bufferSize) {
        return -1;
    }
    const int n2 = 2 * m;
    const size_t mm = static_cast<size_t>(m) * m;
    culme_arena da{nullptr, 0};
    culme_arena ha{nullptr, 0};
    da.take<T>(static_cast<size_t>(n2) * n2);     /* H / S */
    da.take<T>(static_cast<size_t>(n2) * n2);     /* Anext */
    da.take<T>(static_cast<size_t>(n2) * n2);     /* Inv */
    da.take<double>(2);                           /* Diff */
    da.take<T>(static_cast<size_t>(n2) * m);      /* M */
    da.take<T>(static_cast<size_t>(n2) * m);      /* N */
    da.take<T>(mm);                               /* C (normal equations) */
    da.take<T>(mm);                               /* Qc (saved right-hand side) */
    da.take<T>(mm);                               /* F (closed loop) */
    da.take<T>(mm);                               /* R (residual) */
    da.take<T>(mm);                               /* W1 (G X) */
    culme_rbtInvWsBufferSize<T>(n2, &da, &ha);
    size_t dLy = 0;
    size_t hLy = 0;
    CHECK_CULME(culme_riccApi<T>::geLyapBS(m, &dLy, &hLy));
    da.take<unsigned char>(dLy);
    ha.take<unsigned char>(hLy);
    *d_bufferSize = da.off;
    *h_bufferSize = ha.off;
    return 0;
}

template <typename T>
static int culme_care(const char trans, const int m, const T *d_A, const int ldA, const T *d_G, const int ldG,
                      T *d_X, const int ldX, void *d_buffer, void *h_buffer) {
    using TR = culme_traits<T>;
    bool tA = false;
    CHECK_CULME(culme_parseTrans(trans, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldG < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    if (m == 0) {
        return 0;
    }
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));
    cudaStream_t stream = culme_getStream();
    const cublasOperation_t opH = TR::isComplex ? CUBLAS_OP_C : CUBLAS_OP_T;
    const T one = cm_fromReal<T>(1.0);
    const T mone = cm_fromReal<T>(-1.0);
    const T zero = cm_fromReal<T>(0.0);
    const int n2 = 2 * m;
    const size_t mm = static_cast<size_t>(m) * m;

    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    T *H = da.take<T>(static_cast<size_t>(n2) * n2);
    T *Anext = da.take<T>(static_cast<size_t>(n2) * n2);
    T *Inv = da.take<T>(static_cast<size_t>(n2) * n2);
    double *Diff = da.take<double>(2);
    T *M = da.take<T>(static_cast<size_t>(n2) * m);
    T *N = da.take<T>(static_cast<size_t>(n2) * m);
    T *C = da.take<T>(mm);
    T *Qc = da.take<T>(mm);
    T *F = da.take<T>(mm);
    T *R = da.take<T>(mm);
    T *W1 = da.take<T>(mm);
    culme_rbtInvWs<T> rbt;
    CHECK_CULME(culme_rbtInvWsInit<T>(n2, rbt, da, ha));
    size_t dLy = 0;
    size_t hLy = 0;
    CHECK_CULME(culme_riccApi<T>::geLyapBS(m, &dLy, &hLy));
    void *dLyBuf = da.take<unsigned char>(dLy);
    void *hLyBuf = ha.take<unsigned char>(hLy);

    /* save Q, the input in d_X is consumed by the Hamiltonian */
    CHECK_CUDA(cudaMemcpy2DAsync(Qc, m * sizeof(T), d_X, static_cast<size_t>(ldX) * sizeof(T), m * sizeof(T), m, cudaMemcpyDeviceToDevice, stream));

    /* Hamiltonian H = [op(A), -G; -Q, -op(A)^H], the 'T'/'C' form runs the
     * 'N' machinery on op(A) */
    const cublasOperation_t opA = tA ? opH : CUBLAS_OP_N;
    const cublasOperation_t opAH = tA ? CUBLAS_OP_N : opH;
    CHECK_CULME(culme_riccCopy<T>(cublasH, opA, m, m, 1.0, d_A, ldA, H, n2));
    CHECK_CULME(culme_riccCopy<T>(cublasH, CUBLAS_OP_N, m, m, -1.0, d_G, ldG, H + static_cast<size_t>(m) * n2, n2));
    CHECK_CULME(culme_riccCopy<T>(cublasH, CUBLAS_OP_N, m, m, -1.0, Qc, m, H + m, n2));
    CHECK_CULME(culme_riccCopy<T>(cublasH, opAH, m, m, -1.0, d_A, ldA, H + m + static_cast<size_t>(m) * n2, n2));

    /* S = sign(H) */
    {
        const int ret = culme_riccSign<T>(n2, H, Anext, Inv, Diff, rbt);
        if (ret != 0) {
            return ret;
        }
    }

    /* M = [S12; S22 + I], N = -[S11 + I; S21] */
    CHECK_CULME(culme_riccCopy<T>(cublasH, CUBLAS_OP_N, m, m, 1.0, H + static_cast<size_t>(m) * n2, n2, M, n2));
    CHECK_CULME(culme_riccCopy<T>(cublasH, CUBLAS_OP_N, m, m, 1.0, H + m + static_cast<size_t>(m) * n2, n2, M + m, n2));
    CHECK_CULME(culme_riccAddDiag<T>(m, M + m, n2, 1.0, stream));
    CHECK_CULME(culme_riccCopy<T>(cublasH, CUBLAS_OP_N, m, m, -1.0, H, n2, N, n2));
    CHECK_CULME(culme_riccAddDiag<T>(m, N, n2, -1.0, stream));
    CHECK_CULME(culme_riccCopy<T>(cublasH, CUBLAS_OP_N, m, m, -1.0, H + m, n2, N + m, n2));

    /* normal equations C X = M^H N with C = M^H M (Hermitian positive
     * definite for the stabilizing solution), pivoted LU via the padded
     * scratch of the RBT workspace */
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, opH, CUBLAS_OP_N, m, m, n2, &one, M, n2, M, n2, &zero, C, m));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, opH, CUBLAS_OP_N, m, m, n2, &one, M, n2, N, n2, &zero, R, m));
    {
        double logdet = 0.0;
        const int sing = culme_luFactor<T>(m, C, m, rbt.ipiv, rbt.dLuWork, rbt.dLuBytes, rbt.hLuWork, rbt.hLuBytes,
                                           rbt.dInfo, rbt.hInfo, rbt.hStage, &logdet, stream);
        if (sing < 0) {
            return -1;
        }
        if (sing > 0) {
            return 1;
        }
        CHECK_CULME(culme_luSolveLeft<T>(m, m, CUBLAS_OP_N, C, m, rbt.ipiv, R, m, rbt.dInfo));
    }

    /* X = (R + R^H) / 2 into d_X */
    {
        const T half = cm_fromReal<T>(0.5);
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, opH, m, m, &half, R, m, &half, R, m, d_X, ldX));
    }

    /* Newton polishing: R(X) = Q + op(A)^H X + X op(A) - X G X,
     * (op(A) - G X)^H D + D (op(A) - G X) = -R(X), X <- X + D */
    double nrmQ = 1.0;
    {
        CHECK_CULME(culme_diffNrm2<T>(mm, Qc, Qc, Diff, stream));
        double hN[2];
        CHECK_CUDA(cudaMemcpyAsync(hN, Diff, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        nrmQ = std::sqrt(hN[1]) > 0 ? std::sqrt(hN[1]) : 1.0;
    }
    double prevR = -1.0;
    for (int it = 0; it < CULME_CARENEWTON; ++it) {
        /* W1 = G X, F = op(A) - W1 */
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, d_G, ldG, d_X, ldX, &zero, W1, m));
        CHECK_CULME(culme_riccCopy<T>(cublasH, opA, m, m, 1.0, d_A, ldA, F, m));
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, &one, F, m, &mone, W1, m, F, m));

        /* R = Q + F^H X + X op(A): with F = op(A) - G X this equals
         * Q + op(A)^H X + X op(A) - X G X up to the Hermitian symmetry
         * of X (F^H X = op(A)^H X - X G X for Hermitian X) */
        CHECK_CUDA(cudaMemcpy2DAsync(R, m * sizeof(T), Qc, m * sizeof(T), m * sizeof(T), m, cudaMemcpyDeviceToDevice, stream));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, opH, CUBLAS_OP_N, m, m, m, &one, F, m, d_X, ldX, &one, R, m));
        if (tA) {
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, opH, m, m, m, &one, d_X, ldX, d_A, ldA, &one, R, m));
        } else {
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, d_X, ldX, d_A, ldA, &one, R, m));
        }

        /* converged or stagnated? ||R||_F relative to ||Q||_F */
        CHECK_CULME(culme_diffNrm2<T>(mm, R, R, Diff, stream));
        double hN[2];
        CHECK_CUDA(cudaMemcpyAsync(hN, Diff, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const double nrmR = std::sqrt(hN[1]);
        if (nrmR <= 100.0 * TR::eps * nrmQ || (prevR >= 0 && nrmR >= 0.5 * prevR)) {
            break;
        }
        prevR = nrmR;

        /* D from the Lyapunov equation, the closed loop F is stable */
        const char transLyap = TR::isComplex ? 'C' : 'T';
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, &mone, R, m, &zero, R, m, R, m));
        const int ret = culme_riccApi<T>::geLyap(transLyap, m, F, m, R, m, dLyBuf, hLyBuf);
        if (ret != 0) {
            return (ret < 0) ? ret : 2;
        }
        const T half = cm_fromReal<T>(0.5);
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, opH, m, m, &half, R, m, &half, R, m, W1, m));
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, &one, d_X, ldX, &one, W1, m, d_X, ldX));
    }
    return 0;
}

/*-----------------------------------------------------------------------------
 * DARE via structure preserving doubling
 *-----------------------------------------------------------------------------*/
template <typename T>
static int culme_dareBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {
    if (m < 0 || !d_bufferSize || !h_bufferSize) {
        return -1;
    }
    const size_t mm = static_cast<size_t>(m) * m;
    culme_arena da{nullptr, 0};
    culme_arena ha{nullptr, 0};
    for (int k = 0; k < 7; ++k) { /* Ak, Gk, Pk, Pnext, V, T1, T2 */
        da.take<T>(mm);
    }
    da.take<double>(2); /* Diff */
    culme_rbtInvWsBufferSize<T>(m, &da, &ha);
    *d_bufferSize = da.off;
    *h_bufferSize = ha.off;
    return 0;
}

template <typename T>
static int culme_dare(const char trans, const int m, const T *d_A, const int ldA, const T *d_G, const int ldG,
                      T *d_X, const int ldX, void *d_buffer, void *h_buffer) {
    using TR = culme_traits<T>;
    bool tA = false;
    CHECK_CULME(culme_parseTrans(trans, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldG < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    if (m == 0) {
        return 0;
    }
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));
    cudaStream_t stream = culme_getStream();
    const cublasOperation_t opH = TR::isComplex ? CUBLAS_OP_C : CUBLAS_OP_T;
    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);
    const T half = cm_fromReal<T>(0.5);
    const size_t mm = static_cast<size_t>(m) * m;

    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    T *Ak = da.take<T>(mm);
    T *Gk = da.take<T>(mm);
    T *Pk = da.take<T>(mm);
    T *Pn = da.take<T>(mm);
    T *V = da.take<T>(mm);
    T *T1 = da.take<T>(mm);
    T *T2 = da.take<T>(mm);
    double *Diff = da.take<double>(2);
    culme_rbtInvWs<T> rbt;
    CHECK_CULME(culme_rbtInvWsInit<T>(m, rbt, da, ha));

    /* A_0 = op(A), G_0 = G, P_0 = Q (from d_X) */
    CHECK_CULME(culme_riccCopy<T>(cublasH, tA ? opH : CUBLAS_OP_N, m, m, 1.0, d_A, ldA, Ak, m));
    CHECK_CULME(culme_riccCopy<T>(cublasH, CUBLAS_OP_N, m, m, 1.0, d_G, ldG, Gk, m));
    CHECK_CUDA(cudaMemcpy2DAsync(Pk, m * sizeof(T), d_X, static_cast<size_t>(ldX) * sizeof(T), m * sizeof(T), m, cudaMemcpyDeviceToDevice, stream));

    const double tol = 100.0 * TR::eps;
    int it = 0;
    for (; it < CULME_DARESDAIT; ++it) {
        /* V = (I + G_k P_k)^-1 */
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, Gk, m, Pk, m, &zero, T1, m));
        CHECK_CULME(culme_riccAddDiag<T>(m, T1, m, 1.0, stream));
        {
            double logdet = 0.0;
            const int sing = culme_rbtInvert<T>(m, T1, m, V, m, /*accurate=*/false, &logdet, rbt);
            if (sing < 0) {
                return -1;
            }
            if (sing > 0) {
                return 1;
            }
        }

        /* T1 = V A_k (shared by the A and P updates) */
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, V, m, Ak, m, &zero, T1, m));

        /* P_{k+1} = P_k + A_k^H P_k T1 */
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, Pk, m, T1, m, &zero, T2, m));
        CHECK_CUDA(cudaMemcpyAsync(Pn, Pk, mm * sizeof(T), cudaMemcpyDeviceToDevice, stream));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, opH, CUBLAS_OP_N, m, m, m, &one, Ak, m, T2, m, &one, Pn, m));

        /* G_{k+1} = G_k + A_k V G_k A_k^H */
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, V, m, Gk, m, &zero, T2, m));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, Ak, m, T2, m, &zero, V, m));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, opH, m, m, m, &one, V, m, Ak, m, &one, Gk, m));

        /* A_{k+1} = A_k T1 */
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, Ak, m, T1, m, &zero, T2, m));
        CHECK_CUDA(cudaMemcpyAsync(Ak, T2, mm * sizeof(T), cudaMemcpyDeviceToDevice, stream));

        /* convergence on P (fused norms) and Hermitian refresh */
        CHECK_CULME(culme_diffNrm2<T>(mm, Pn, Pk, Diff, stream));
        double hN[2];
        CHECK_CUDA(cudaMemcpyAsync(hN, Diff, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, opH, m, m, &half, Pn, m, &half, Pn, m, Pk, m));
        const double nrmDiff = std::sqrt(hN[0]);
        const double nrmP = std::sqrt(hN[1]);
        if (nrmP > 0 && nrmDiff <= tol * nrmP) {
            break;
        }
    }
    if (it == CULME_DARESDAIT) {
        return 2;
    }
    CHECK_CUDA(cudaMemcpy2DAsync(d_X, static_cast<size_t>(ldX) * sizeof(T), Pk, m * sizeof(T), m * sizeof(T), m, cudaMemcpyDeviceToDevice, stream));
    return 0;
}

/*-----------------------------------------------------------------------------
 * C API, one wrapper block stamped over the four precision prefixes
 *-----------------------------------------------------------------------------*/
#define CULME_C_API(P, T)                                                                                              \
    int culme_##P##GeCAREBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {                         \
        return culme_careBufferSize<T>(m, d_bufferSize, h_bufferSize);                                                 \
    }                                                                                                                  \
    int culme_##P##GeCARE(const char trans, const int m, const T *d_A, const int ldA, const T *d_G, const int ldG, T *d_X, const int ldX, void *d_buffer, void *h_buffer) {  \
        return culme_care<T>(trans, m, d_A, ldA, d_G, ldG, d_X, ldX, d_buffer, h_buffer);                              \
    }                                                                                                                  \
    int culme_##P##GeDAREBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {                         \
        return culme_dareBufferSize<T>(m, d_bufferSize, h_bufferSize);                                                 \
    }                                                                                                                  \
    int culme_##P##GeDARE(const char trans, const int m, const T *d_A, const int ldA, const T *d_G, const int ldG, T *d_X, const int ldX, void *d_buffer, void *h_buffer) {  \
        return culme_dare<T>(trans, m, d_A, ldA, d_G, ldG, d_X, ldX, d_buffer, h_buffer);                              \
    }

CULME_INSTANTIATE_API(CULME_C_API)
