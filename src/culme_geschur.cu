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

#include "culme.h"
#include "culme_gecore.h"
#include "culme_trcore.h"

/*-----------------------------------------------------------------------------
 * Schur frontends for the non-generalized equations with general dense
 * coefficients (all four types): reduction A = Q T Q^H (culme_Schur),
 * transform of the right-hand side, triangular solve (Tr*), back
 * transform X = Q Xt Q^H
 *
 * unlike the sign/Smith based Ge* solvers these frontends carry no
 * spectral requirements beyond solvability (no common eigenvalues of
 * op1(A) and -sgn op2(B), no eigenvalue pairs lam_i + conj(lam_j) = 0 for
 * LYAP, lam_i conj(lam_j) = 1 for STEIN)
 *
 * fact = 'N': d_A is overwritten by the Schur form T and d_Q receives the
 *             Schur vectors
 * fact = 'F': d_A already holds T and d_Q the Schur vectors of a previous
 *             call, the reduction is skipped (cheap repeated solves)
 *
 * the limitations of the Schur prototype apply: eigenvalue clusters that
 * cannot be split along the real axis return 3 from the reduction
 *-----------------------------------------------------------------------------*/

/* the Schur and triangular drivers live in other translation units, the
 * frontends dispatch through their public C entry points collected in a
 * per-type function table */
template <typename T>
struct culme_geschurFns;

#define CULME_GESCHUR_FNS(P, T)                                           \
    template <>                                                           \
    struct culme_geschurFns<T> {                                          \
        static constexpr auto schurBufferSize = culme_##P##SchurBufferSize;  \
        static constexpr auto schur = culme_##P##Schur;                      \
        static constexpr auto trLyapBufferSize = culme_##P##TrLyapBufferSize;   \
        static constexpr auto trLyap = culme_##P##TrLyap;                    \
        static constexpr auto trSteinBufferSize = culme_##P##TrSteinBufferSize; \
        static constexpr auto trStein = culme_##P##TrStein;                  \
        static constexpr auto trSylvBufferSize = culme_##P##TrSylvBufferSize;   \
        static constexpr auto trSylv = culme_##P##TrSylv;                    \
        static constexpr auto trSylv2BufferSize = culme_##P##TrSylv2BufferSize; \
        static constexpr auto trSylv2 = culme_##P##TrSylv2;                  \
    };

CULME_INSTANTIATE_API(CULME_GESCHUR_FNS)
#undef CULME_GESCHUR_FNS

static inline int culme_parseFact(const char fact, bool *factorized) {
    if (fact == 'N' || fact == 'n') {
        *factorized = false;
        return 0;
    }
    if (fact == 'F' || fact == 'f') {
        *factorized = true;
        return 0;
    }
    fprintf(stderr, "culme Error: invalid fact parameter '%c' (expected N or F) in %s:%d\n", fact, __FILE__, __LINE__);
    fflush(stderr);
    return -1;
}

/* W = op(Ql)^H Y Qr in place of Y (m x n), W is a m x n scratch */
template <typename T>
static inline int culme_geSchurSandwich(const int m, const int n, const bool back, const T *Ql, const int ldQl,
                                           const T *Qr, const int ldQr, T *Y, const int ldY, T *W) {
    using TR = culme_traits<T>;
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));
    const T one = TR::fromReal(1.0);
    const T zero = TR::fromReal(0.0);
    const cublasOperation_t opH = TR::isComplex ? CUBLAS_OP_C : CUBLAS_OP_T;
    /* forward: Yt = Ql^H Y Qr, back: X = Ql Xt Qr^H */
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, back ? CUBLAS_OP_N : opH, CUBLAS_OP_N, m, n, m, &one, Ql, ldQl, Y, ldY, &zero, W, m));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, back ? opH : CUBLAS_OP_N, m, n, n, &one, W, m, Qr, ldQr, &zero, Y, ldY));
    return 0;
}

/*-----------------------------------------------------------------------------
 * GELYAPSCHUR / GESTEINSCHUR: op1(A) X + X op1(A)^H = Y resp.
 * op1(A) X op1(A)^H - X = Y
 *-----------------------------------------------------------------------------*/
template <typename T>
static int culme_geLyapSteinSchurSizes(const bool stein, const int m, size_t *dSub, size_t *hSub) {
    using F = culme_geschurFns<T>;
    size_t dSchur = 0;
    size_t hSchur = 0;
    CHECK_CULME(F::schurBufferSize(m, &dSchur, &hSchur));
    size_t dTr = 0;
    size_t hTr = 0;
    if (stein) {
        CHECK_CULME(F::trSteinBufferSize(m, &dTr, &hTr));
    } else {
        CHECK_CULME(F::trLyapBufferSize(m, &dTr, &hTr));
    }
    *dSub = (dSchur > dTr) ? dSchur : dTr;
    *hSub = (hSchur > hTr) ? hSchur : hTr;
    return 0;
}

template <typename T>
static int culme_geLyapSteinSchurBufferSize(const bool stein, const int m, size_t *d_bufferSize, size_t *h_bufferSize) {
    culme_arena da{};
    culme_arena ha{};
    da.take<T>(static_cast<size_t>(m) * m); /* W */
    size_t dSub = 0;
    size_t hSub = 0;
    CHECK_CULME(culme_geLyapSteinSchurSizes<T>(stein, m, &dSub, &hSub));
    da.take<unsigned char>(dSub);
    ha.take<unsigned char>(hSub);
    *d_bufferSize = da.off + 256;
    *h_bufferSize = ha.off + 256;
    return 0;
}

template <typename T>
static int culme_geLyapSteinSchur(const bool stein, const char fact, const char transA, const int m,
                                     T *d_A, const int ldA, T *d_Q, const int ldQ,
                                     T *d_X, const int ldX, void *d_buffer, void *h_buffer) {
    using F = culme_geschurFns<T>;
    bool tA = false;
    bool factorized = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseFact(fact, &factorized));
    (void)tA; /* validated here, applied by the triangular solver */
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldQ < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    if (m == 0) {
        return 0;
    }

    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    T *W = da.take<T>(static_cast<size_t>(m) * m);
    size_t dBytes = 0;
    size_t hBytes = 0;
    CHECK_CULME(culme_geLyapSteinSchurSizes<T>(stein, m, &dBytes, &hBytes));
    void *dSub = da.take<unsigned char>(dBytes);
    void *hSub = ha.take<unsigned char>(hBytes);

    if (!factorized) {
        CHECK_CULME(F::schur(m, d_A, ldA, d_Q, ldQ, dSub, hSub));
    }
    CHECK_CULME(culme_geSchurSandwich<T>(m, m, false, d_Q, ldQ, d_Q, ldQ, d_X, ldX, W));
    if (stein) {
        CHECK_CULME(F::trStein(transA, m, d_A, ldA, d_X, ldX, dSub, hSub));
    } else {
        CHECK_CULME(F::trLyap(transA, m, d_A, ldA, d_X, ldX, dSub, hSub));
    }
    return culme_geSchurSandwich<T>(m, m, true, d_Q, ldQ, d_Q, ldQ, d_X, ldX, W);
}

/*-----------------------------------------------------------------------------
 * GESYLVSCHUR / GESYLV2SCHUR: op1(A) X + sgn X op2(B) = Y resp.
 * op1(A) X op2(B) + sgn X = Y
 *-----------------------------------------------------------------------------*/
template <typename T>
static int culme_geSylvSchurSizes(const bool sylv2, const int m, const int n, size_t *dSub, size_t *hSub) {
    using F = culme_geschurFns<T>;
    size_t dA = 0, hA = 0, dB = 0, hB = 0, dTr = 0, hTr = 0;
    CHECK_CULME(F::schurBufferSize(m, &dA, &hA));
    CHECK_CULME(F::schurBufferSize(n, &dB, &hB));
    if (sylv2) {
        CHECK_CULME(F::trSylv2BufferSize(m, n, &dTr, &hTr));
    } else {
        CHECK_CULME(F::trSylvBufferSize(m, n, &dTr, &hTr));
    }
    size_t dMax = (dA > dB) ? dA : dB;
    *dSub = (dMax > dTr) ? dMax : dTr;
    size_t hMax = (hA > hB) ? hA : hB;
    *hSub = (hMax > hTr) ? hMax : hTr;
    return 0;
}

template <typename T>
static int culme_geSylvSchurBufferSizeT(const bool sylv2, const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {
    culme_arena da{};
    culme_arena ha{};
    da.take<T>(static_cast<size_t>(m) * n); /* W */
    size_t dSub = 0;
    size_t hSub = 0;
    CHECK_CULME(culme_geSylvSchurSizes<T>(sylv2, m, n, &dSub, &hSub));
    da.take<unsigned char>(dSub);
    ha.take<unsigned char>(hSub);
    *d_bufferSize = da.off + 256;
    *h_bufferSize = ha.off + 256;
    return 0;
}

template <typename T>
static int culme_geSylvSchurT(const bool sylv2, const char factA, const char factB, const char transA, const char transB,
                                 const typename culme_traits<T>::S sgn, const int m, const int n,
                                 T *d_A, const int ldA, T *d_QA, const int ldQA,
                                 T *d_B, const int ldB, T *d_QB, const int ldQB,
                                 T *d_X, const int ldX, void *d_buffer, void *h_buffer) {
    using F = culme_geschurFns<T>;
    bool tA = false;
    bool tB = false;
    bool facA = false;
    bool facB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    CHECK_CULME(culme_parseFact(factA, &facA));
    CHECK_CULME(culme_parseFact(factB, &facB));
    (void)tA;
    (void)tB;
    if (m < 0 || n < 0 || ldA < (m > 1 ? m : 1) || ldQA < (m > 1 ? m : 1) ||
        ldB < (n > 1 ? n : 1) || ldQB < (n > 1 ? n : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    if (m == 0 || n == 0) {
        return 0;
    }

    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    T *W = da.take<T>(static_cast<size_t>(m) * n);
    size_t dBytes = 0;
    size_t hBytes = 0;
    CHECK_CULME(culme_geSylvSchurSizes<T>(sylv2, m, n, &dBytes, &hBytes));
    void *dSub = da.take<unsigned char>(dBytes);
    void *hSub = ha.take<unsigned char>(hBytes);

    if (!facA) {
        CHECK_CULME(F::schur(m, d_A, ldA, d_QA, ldQA, dSub, hSub));
    }
    if (!facB) {
        CHECK_CULME(F::schur(n, d_B, ldB, d_QB, ldQB, dSub, hSub));
    }
    CHECK_CULME(culme_geSchurSandwich<T>(m, n, false, d_QA, ldQA, d_QB, ldQB, d_X, ldX, W));
    if (sylv2) {
        CHECK_CULME(F::trSylv2(transA, transB, sgn, m, n, d_A, ldA, d_B, ldB, d_X, ldX, dSub, hSub));
    } else {
        CHECK_CULME(F::trSylv(transA, transB, sgn, m, n, d_A, ldA, d_B, ldB, d_X, ldX, dSub, hSub));
    }
    return culme_geSchurSandwich<T>(m, n, true, d_QA, ldQA, d_QB, ldQB, d_X, ldX, W);
}

/*-----------------------------------------------------------------------------
 * C API, one wrapper block stamped over the four precision prefixes
 *-----------------------------------------------------------------------------*/
#define CULME_C_API(P, T)                                                                                              \
    int culme_##P##GeLyapSchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {                    \
        return culme_geLyapSteinSchurBufferSize<T>(false, m, d_bufferSize, h_bufferSize);                              \
    }                                                                                                                  \
    int culme_##P##GeLyapSchur(const char fact, const char transA, const int m, T *d_A, const int ldA,                 \
                               T *d_Q, const int ldQ, T *d_X, const int ldX, void *d_buffer, void *h_buffer) {         \
        return culme_geLyapSteinSchur<T>(false, fact, transA, m, d_A, ldA, d_Q, ldQ, d_X, ldX, d_buffer, h_buffer);    \
    }                                                                                                                  \
    int culme_##P##GeSteinSchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {                   \
        return culme_geLyapSteinSchurBufferSize<T>(true, m, d_bufferSize, h_bufferSize);                               \
    }                                                                                                                  \
    int culme_##P##GeSteinSchur(const char fact, const char transA, const int m, T *d_A, const int ldA,                \
                                T *d_Q, const int ldQ, T *d_X, const int ldX, void *d_buffer, void *h_buffer) {        \
        return culme_geLyapSteinSchur<T>(true, fact, transA, m, d_A, ldA, d_Q, ldQ, d_X, ldX, d_buffer, h_buffer);     \
    }                                                                                                                  \
    int culme_##P##GeSylvSchurBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {       \
        return culme_geSylvSchurBufferSizeT<T>(false, m, n, d_bufferSize, h_bufferSize);                               \
    }                                                                                                                  \
    int culme_##P##GeSylvSchur(const char factA, const char factB, const char transA, const char transB,               \
                               const culme_traits<T>::S sgn, const int m, const int n,                                 \
                               T *d_A, const int ldA, T *d_QA, const int ldQA, T *d_B, const int ldB,                  \
                               T *d_QB, const int ldQB, T *d_X, const int ldX, void *d_buffer, void *h_buffer) {       \
        return culme_geSylvSchurT<T>(false, factA, factB, transA, transB, sgn, m, n, d_A, ldA, d_QA, ldQA, d_B, ldB, d_QB, ldQB, d_X, ldX, d_buffer, h_buffer); \
    }                                                                                                                  \
    int culme_##P##GeSylv2SchurBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {      \
        return culme_geSylvSchurBufferSizeT<T>(true, m, n, d_bufferSize, h_bufferSize);                                \
    }                                                                                                                  \
    int culme_##P##GeSylv2Schur(const char factA, const char factB, const char transA, const char transB,              \
                                const culme_traits<T>::S sgn, const int m, const int n,                                \
                                T *d_A, const int ldA, T *d_QA, const int ldQA, T *d_B, const int ldB,                 \
                                T *d_QB, const int ldQB, T *d_X, const int ldX, void *d_buffer, void *h_buffer) {      \
        return culme_geSylvSchurT<T>(true, factA, factB, transA, transB, sgn, m, n, d_A, ldA, d_QA, ldQA, d_B, ldB, d_QB, ldQB, d_X, ldX, d_buffer, h_buffer); \
    }

CULME_INSTANTIATE_API(CULME_C_API)
