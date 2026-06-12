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

#include "checkcuda.h"
#include "culme_handles.h"
#include "culme_math.h"
#include "culme_traits.h"
#include "culme_trcore.h"

/*-----------------------------------------------------------------------------
 * generic relative residual cores, computed entirely on the GPU with gemm,
 * geam and nrm2 (one host synchronization for the final norms)
 *
 * the non-coupled core evaluates the relative residual of
 *
 *   op(L1) * X * op(R1) + sgn * op(L2) * X * op(R2) = Y
 *
 * as
 *
 *   res = || Y - op(L1) X op(R1) - sgn op(L2) X op(R2) ||_F
 *         / ( (||L1|| ||R1|| + ||L2|| ||R2||) ||X||_F + ||Y||_F )
 *
 * where identity slots (ptr == nullptr) contribute norm 1, all matrices are
 * treated as general dense matrices (the full arrays enter the norms), so the
 * routines apply to the triangular and the general solvers alike
 *
 * the coupled core evaluates the joint relative residual of the (dual)
 * generalized coupled Sylvester equations, see culme_trCplSolveDriver for
 * the primal and dual forms
 *-----------------------------------------------------------------------------*/

/*-----------------------------------------------------------------------------
 * Frobenius norm of a general (sub)matrix, compacted into the workspace W
 * (rows * cols elements) so that a single nrm2 covers all entries
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_resNormF(cublasHandle_t cublasH, const int rows, const int cols, const T *M, const int ldM,
                                    T *W, typename culme_traits<T>::S *nrm) {
    using TR = culme_traits<T>;
    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, rows, cols, &one, M, ldM, &zero, W, rows, W, rows));
    CHECK_CUBLAS(TR::cublasXnrm2(cublasH, rows * cols, W, nrm));
    return 0;
}

/*-----------------------------------------------------------------------------
 * device workspace sizes of the residual cores
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline void culme_resBufferSize(const int m, const int n, const bool coupled, size_t *d_bufferSize) {
    const size_t mx = (m > n) ? m : n;
    size_t d = 0;
    d += culme_alignup(static_cast<size_t>(m) * n * sizeof(T)); /* R1 (residual) */
    d += culme_alignup(static_cast<size_t>(m) * n * sizeof(T)); /* R2 or Z */
    d += culme_alignup(mx * mx * sizeof(T));                    /* W (norm staging) */
    (void)coupled;
    *d_bufferSize = d + 256;
}

/*-----------------------------------------------------------------------------
 * non-coupled residual core
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_resCore(const int m, const int n,
                                   const culme_trslot<T> L1, const culme_trslot<T> R1,
                                   const culme_trslot<T> L2, const culme_trslot<T> R2,
                                   const T sgn, const T *X, const int ldX, const T *Y, const int ldY,
                                   typename culme_traits<T>::S *residual, void *d_buffer) {
    using TR = culme_traits<T>;
    typedef typename TR::S S;

    *residual = S(0);
    if (m == 0 || n == 0) {
        return 0;
    }

    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));

    T *R = reinterpret_cast<T *>(d_buffer);
    T *Z = reinterpret_cast<T *>(culme_ptrAlign(R + static_cast<size_t>(m) * n));
    T *W = reinterpret_cast<T *>(culme_ptrAlign(Z + static_cast<size_t>(m) * n));

    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);

    /* R = Y */
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, Y, ldY, &zero, R, m, R, m));

    /* R -= coeff * op(Lt) X op(Rt) for both terms */
    const culme_trslot<T> Ls[2] = {L1, L2};
    const culme_trslot<T> Rs[2] = {R1, R2};
    const T coeffs[2] = {one, sgn};
    for (int t = 0; t < 2; ++t) {
        const culme_trslot<T> &Lt = Ls[t];
        const culme_trslot<T> &Rt = Rs[t];
        const T mcoeff = cm_neg(coeffs[t]);
        if (Lt.ptr != nullptr && Rt.ptr != nullptr) {
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, culme_opOf<T>(Lt.trans), CUBLAS_OP_N, m, n, m, &one,
                                         Lt.ptr, Lt.ld, X, ldX, &zero, Z, m));
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, culme_opOf<T>(Rt.trans), m, n, n, &mcoeff,
                                         Z, m, Rt.ptr, Rt.ld, &one, R, m));
        } else if (Lt.ptr != nullptr) {
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, culme_opOf<T>(Lt.trans), CUBLAS_OP_N, m, n, m, &mcoeff,
                                         Lt.ptr, Lt.ld, X, ldX, &one, R, m));
        } else if (Rt.ptr != nullptr) {
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, culme_opOf<T>(Rt.trans), m, n, n, &mcoeff,
                                         X, ldX, Rt.ptr, Rt.ld, &one, R, m));
        } else {
            /* identity term: R -= coeff * X (in-place geam with C = A) */
            CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, R, m, &mcoeff, X, ldX, R, m));
        }
    }

    S num = 0;
    CHECK_CUBLAS(TR::cublasXnrm2(cublasH, m * n, R, &num));

    S nX = 0;
    S nY = 0;
    CHECK_CULME(culme_resNormF<T>(cublasH, m, n, X, ldX, W, &nX));
    CHECK_CULME(culme_resNormF<T>(cublasH, m, n, Y, ldY, W, &nY));

    S nL1 = 1;
    S nR1 = 1;
    S nL2 = 1;
    S nR2 = 1;
    if (L1.ptr != nullptr) {
        CHECK_CULME(culme_resNormF<T>(cublasH, m, m, L1.ptr, L1.ld, W, &nL1));
    }
    if (R1.ptr != nullptr) {
        CHECK_CULME(culme_resNormF<T>(cublasH, n, n, R1.ptr, R1.ld, W, &nR1));
    }
    if (L2.ptr != nullptr) {
        CHECK_CULME(culme_resNormF<T>(cublasH, m, m, L2.ptr, L2.ld, W, &nL2));
    }
    if (R2.ptr != nullptr) {
        CHECK_CULME(culme_resNormF<T>(cublasH, n, n, R2.ptr, R2.ld, W, &nR2));
    }

    const S den = (nL1 * nR1 + nL2 * nR2) * nX + nY;
    *residual = (den > S(0)) ? (num / den) : num;
    return 0;
}

/*-----------------------------------------------------------------------------
 * coupled residual core, the trans flags of the slots are the effective ones
 * (the dual form already includes the conjugate transposes)
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_resCplCore(const int m, const int n,
                                      const culme_trslot<T> A, const culme_trslot<T> B,
                                      const culme_trslot<T> C, const culme_trslot<T> D,
                                      const T sgn1, const T sgn2,
                                      const T *Rs, const int ldR, const T *Ls, const int ldL,
                                      const T *E, const int ldE, const T *F, const int ldF,
                                      const bool dual, typename culme_traits<T>::S *residual, void *d_buffer) {
    using TR = culme_traits<T>;
    typedef typename TR::S S;

    *residual = S(0);
    if (m == 0 || n == 0) {
        return 0;
    }

    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));

    T *R1 = reinterpret_cast<T *>(d_buffer);
    T *R2 = reinterpret_cast<T *>(culme_ptrAlign(R1 + static_cast<size_t>(m) * n));
    T *W = reinterpret_cast<T *>(culme_ptrAlign(R2 + static_cast<size_t>(m) * n));

    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);
    const T mone = cm_fromReal<T>(-1.0);
    const T msgn1 = cm_neg(sgn1);
    const T msgn2 = cm_neg(sgn2);

    /* R1 = E, R2 = F */
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, E, ldE, &zero, R1, m, R1, m));
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, F, ldF, &zero, R2, m, R2, m));

    if (!dual) {
        /* R1 -= op(A) Rs + sgn1 Ls op(B), R2 -= op(C) Rs + sgn2 Ls op(D) */
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, culme_opOf<T>(A.trans), CUBLAS_OP_N, m, n, m, &mone,
                                     A.ptr, A.ld, Rs, ldR, &one, R1, m));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, culme_opOf<T>(B.trans), m, n, n, &msgn1,
                                     Ls, ldL, B.ptr, B.ld, &one, R1, m));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, culme_opOf<T>(C.trans), CUBLAS_OP_N, m, n, m, &mone,
                                     C.ptr, C.ld, Rs, ldR, &one, R2, m));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, culme_opOf<T>(D.trans), m, n, n, &msgn2,
                                     Ls, ldL, D.ptr, D.ld, &one, R2, m));
    } else {
        /* R1 -= op(A) Rs + op(C) Ls, R2 -= sgn1 Rs op(B) + sgn2 Ls op(D) */
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, culme_opOf<T>(A.trans), CUBLAS_OP_N, m, n, m, &mone,
                                     A.ptr, A.ld, Rs, ldR, &one, R1, m));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, culme_opOf<T>(C.trans), CUBLAS_OP_N, m, n, m, &mone,
                                     C.ptr, C.ld, Ls, ldL, &one, R1, m));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, culme_opOf<T>(B.trans), m, n, n, &msgn1,
                                     Rs, ldR, B.ptr, B.ld, &one, R2, m));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, culme_opOf<T>(D.trans), m, n, n, &msgn2,
                                     Ls, ldL, D.ptr, D.ld, &one, R2, m));
    }

    S nr1 = 0;
    S nr2 = 0;
    CHECK_CUBLAS(TR::cublasXnrm2(cublasH, m * n, R1, &nr1));
    CHECK_CUBLAS(TR::cublasXnrm2(cublasH, m * n, R2, &nr2));

    S nR = 0;
    S nL = 0;
    S nE = 0;
    S nF = 0;
    CHECK_CULME(culme_resNormF<T>(cublasH, m, n, Rs, ldR, W, &nR));
    CHECK_CULME(culme_resNormF<T>(cublasH, m, n, Ls, ldL, W, &nL));
    CHECK_CULME(culme_resNormF<T>(cublasH, m, n, E, ldE, W, &nE));
    CHECK_CULME(culme_resNormF<T>(cublasH, m, n, F, ldF, W, &nF));

    S nA = 0;
    S nB = 0;
    S nC = 0;
    S nD = 0;
    CHECK_CULME(culme_resNormF<T>(cublasH, m, m, A.ptr, A.ld, W, &nA));
    CHECK_CULME(culme_resNormF<T>(cublasH, n, n, B.ptr, B.ld, W, &nB));
    CHECK_CULME(culme_resNormF<T>(cublasH, m, m, C.ptr, C.ld, W, &nC));
    CHECK_CULME(culme_resNormF<T>(cublasH, n, n, D.ptr, D.ld, W, &nD));

    const S num = std::sqrt(nr1 * nr1 + nr2 * nr2);
    const S nSol = std::sqrt(nR * nR + nL * nL);
    const S nRhs = std::sqrt(nE * nE + nF * nF);
    const S den = (nA + nB + nC + nD) * nSol + nRhs;
    *residual = (den > S(0)) ? (num / den) : num;
    return 0;
}
