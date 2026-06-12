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
 * GGCSYLV: op1(A) * R + sgn1 * L * op2(B) = E
 *          op1(C) * R + sgn2 * L * op2(D) = F
 * eliminating L = sgn1 (E - op1(A) R) op2(B)^-1 yields the discrete-time
 * Sylvester equation
 *   (-s C^-1 A) R (B^-1 D) + R = C^-1 (F - s E B^-1 D),  s = sgn1 sgn2
 * which is solved by the squared Smith iteration, afterwards L is recovered
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_ggCSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {
    const int mx = (m > n) ? m : n;
    culme_arena da{};
    culme_arena ha{};
    da.take<T>(static_cast<size_t>(n) * n);   /* Bi */
    da.take<T>(static_cast<size_t>(n) * n);   /* G */
    da.take<T>(static_cast<size_t>(m) * m);   /* Ci */
    da.take<T>(static_cast<size_t>(m) * m);   /* As */
    da.take<T>(static_cast<size_t>(m) * m);   /* Asm */
    da.take<T>(static_cast<size_t>(m) * n);   /* W1 */
    da.take<T>(static_cast<size_t>(m) * n);   /* T2 */
    da.take<T>(static_cast<size_t>(m) * n);   /* Wmn */
    da.take<T>(static_cast<size_t>(mx) * mx); /* S */
    culme_rbtInvWsBufferSize<T>(mx, &da, &ha);
    culme_smithCoreBufferSize<T>(m, n, &da, &ha);
    *d_bufferSize = da.off + 256;
    *h_bufferSize = ha.off + 256;
    return 0;
}

template <typename T>
static inline int culme_ggCSylv(const char transA, const char transB, const double sgn1, const double sgn2,
                                   const int m, const int n,
                                   const T *d_A, const int ldA, const T *d_B, const int ldB,
                                   const T *d_C, const int ldC, const T *d_D, const int ldD,
                                   T *d_E, const int ldE, T *d_F, const int ldF, void *d_buffer, void *h_buffer) {
    using TR = culme_traits<T>;
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (m < 0 || n < 0 || ldA < (m > 1 ? m : 1) || ldB < (n > 1 ? n : 1) || ldC < (m > 1 ? m : 1) || ldD < (n > 1 ? n : 1) || ldE < (m > 1 ? m : 1) || ldF < (m > 1 ? m : 1)) {
        return -1;
    }
    if (m == 0 || n == 0) {
        return 0;
    }
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));

    const double s = sgn1 * sgn2;
    const int mx = (m > n) ? m : n;
    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    T *Bi = da.take<T>(static_cast<size_t>(n) * n);
    T *G = da.take<T>(static_cast<size_t>(n) * n);
    T *Ci = da.take<T>(static_cast<size_t>(m) * m);
    T *As = da.take<T>(static_cast<size_t>(m) * m);
    T *Asm = da.take<T>(static_cast<size_t>(m) * m);
    T *W1 = da.take<T>(static_cast<size_t>(m) * n);
    T *T2 = da.take<T>(static_cast<size_t>(m) * n);
    T *Wmn = da.take<T>(static_cast<size_t>(m) * n);
    T *S = da.take<T>(static_cast<size_t>(mx) * mx);
    culme_rbtInvWs<T> rbt;
    CHECK_CULME(culme_rbtInvWsInit<T>(mx, rbt, da, ha));

    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);
    const T ms = cm_fromReal<T>(-s);
    const T mones = cm_fromReal<T>(-1.0);

    /* Bi = op2(B)^-1, G = Bi op2(D) */
    CHECK_CULME(culme_materializeOp<T>(cublasH, n, n, one, d_B, ldB, tB, S, n));
    int sing = culme_rbtInvert<T>(n, S, n, Bi, n, false, nullptr, rbt);
    if (sing < 0) {
        return -1;
    }
    if (sing > 0) {
        fprintf(stderr, "culme Error: the matrix B of the generalized coupled Sylvester equation is singular in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 1;
    }
    CHECK_CULME(culme_materializeOp<T>(cublasH, n, n, one, d_D, ldD, tB, S, n));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, Bi, n, S, n, &zero, G, n));

    /* Ci = op1(C)^-1, As = op1(A), Asm = -s Ci op1(A) */
    CHECK_CULME(culme_materializeOp<T>(cublasH, m, m, one, d_C, ldC, tA, S, m));
    sing = culme_rbtInvert<T>(m, S, m, Ci, m, false, nullptr, rbt);
    if (sing < 0) {
        return -1;
    }
    if (sing > 0) {
        fprintf(stderr, "culme Error: the matrix C of the generalized coupled Sylvester equation is singular in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 1;
    }
    CHECK_CULME(culme_materializeOp<T>(cublasH, m, m, one, d_A, ldA, tA, As, m));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &ms, Ci, m, As, m, &zero, Asm, m));

    /* W1 = Ci (F - s E G) */
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, d_F, ldF, &zero, T2, m, T2, m));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, n, &ms, d_E, ldE, G, n, &one, T2, m));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, m, &one, Ci, m, T2, m, &zero, W1, m));

    /* squared Smith for Asm R G + R = W1 (destroys Asm and G) */
    const int smith = culme_smithCore<T>(m, n, 1.0, Asm, G, W1, m, da, ha);
    if (smith != 0) {
        return smith;
    }

    /* L = sgn1 (E - op1(A) R) Bi */
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, d_E, ldE, &zero, Wmn, m, Wmn, m));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, m, &mones, As, m, W1, m, &one, Wmn, m));
    const T s1 = cm_fromReal<T>(sgn1);
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, n, &s1, Wmn, m, Bi, n, &zero, T2, m));

    /* write back R and L */
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, W1, m, &zero, d_E, ldE, d_E, ldE));
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, T2, m, &zero, d_F, ldF, d_F, ldF));
    return 0;
}

/*-----------------------------------------------------------------------------
 * GGCSYLV_DUAL: op1(A)^H * R + op1(C)^H * L = E
 *               sgn1 * R * op2(B)^H + sgn2 * L * op2(D)^H = F
 * eliminating R = op1(A)^-H (E - op1(C)^H L) yields the discrete-time
 * Sylvester equation
 *   (-s A^-H C^H) L (B^H D^-H) + L = sgn2 (F - sgn1 A^-H E B^H) D^-H
 * which is solved by the squared Smith iteration, afterwards R is recovered
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_ggCSylvDualBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {
    const int mx = (m > n) ? m : n;
    culme_arena da{};
    culme_arena ha{};
    da.take<T>(static_cast<size_t>(m) * m);   /* Ai */
    da.take<T>(static_cast<size_t>(m) * m);   /* Cs */
    da.take<T>(static_cast<size_t>(m) * m);   /* Asm */
    da.take<T>(static_cast<size_t>(n) * n);   /* Bs */
    da.take<T>(static_cast<size_t>(n) * n);   /* Di */
    da.take<T>(static_cast<size_t>(n) * n);   /* Wn */
    da.take<T>(static_cast<size_t>(m) * n);   /* V */
    da.take<T>(static_cast<size_t>(m) * n);   /* W1 */
    da.take<T>(static_cast<size_t>(m) * n);   /* Wmn */
    da.take<T>(static_cast<size_t>(mx) * mx); /* S */
    culme_rbtInvWsBufferSize<T>(mx, &da, &ha);
    culme_smithCoreBufferSize<T>(m, n, &da, &ha);
    *d_bufferSize = da.off + 256;
    *h_bufferSize = ha.off + 256;
    return 0;
}

template <typename T>
static inline int culme_ggCSylvDual(const char transA, const char transB, const double sgn1, const double sgn2,
                                       const int m, const int n,
                                       const T *d_A, const int ldA, const T *d_B, const int ldB,
                                       const T *d_C, const int ldC, const T *d_D, const int ldD,
                                       T *d_E, const int ldE, T *d_F, const int ldF, void *d_buffer, void *h_buffer) {
    using TR = culme_traits<T>;
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (m < 0 || n < 0 || ldA < (m > 1 ? m : 1) || ldB < (n > 1 ? n : 1) || ldC < (m > 1 ? m : 1) || ldD < (n > 1 ? n : 1) || ldE < (m > 1 ? m : 1) || ldF < (m > 1 ? m : 1)) {
        return -1;
    }
    if (m == 0 || n == 0) {
        return 0;
    }
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));

    const double s = sgn1 * sgn2;
    const int mx = (m > n) ? m : n;
    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    T *Ai = da.take<T>(static_cast<size_t>(m) * m);
    T *Cs = da.take<T>(static_cast<size_t>(m) * m);
    T *Asm = da.take<T>(static_cast<size_t>(m) * m);
    T *Bs = da.take<T>(static_cast<size_t>(n) * n);
    T *Di = da.take<T>(static_cast<size_t>(n) * n);
    T *Wn = da.take<T>(static_cast<size_t>(n) * n);
    T *V = da.take<T>(static_cast<size_t>(m) * n);
    T *W1 = da.take<T>(static_cast<size_t>(m) * n);
    T *Wmn = da.take<T>(static_cast<size_t>(m) * n);
    T *S = da.take<T>(static_cast<size_t>(mx) * mx);
    culme_rbtInvWs<T> rbt;
    CHECK_CULME(culme_rbtInvWsInit<T>(mx, rbt, da, ha));

    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);
    const T ms = cm_fromReal<T>(-s);
    const T msgn1 = cm_fromReal<T>(-sgn1);
    const T mones = cm_fromReal<T>(-1.0);

    /* Ai = op1(A)^-H, Cs = op1(C)^H, Asm = -s Ai op1(C)^H */
    CHECK_CULME(culme_materializeOp<T>(cublasH, m, m, one, d_A, ldA, !tA, S, m));
    int sing = culme_rbtInvert<T>(m, S, m, Ai, m, false, nullptr, rbt);
    if (sing < 0) {
        return -1;
    }
    if (sing > 0) {
        fprintf(stderr, "culme Error: the matrix A of the dual generalized coupled Sylvester equation is singular in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 1;
    }
    CHECK_CULME(culme_materializeOp<T>(cublasH, m, m, one, d_C, ldC, !tA, Cs, m));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &ms, Ai, m, Cs, m, &zero, Asm, m));

    /* Bs = op2(B)^H, Di = op2(D)^-H */
    CHECK_CULME(culme_materializeOp<T>(cublasH, n, n, one, d_B, ldB, !tB, Bs, n));
    CHECK_CULME(culme_materializeOp<T>(cublasH, n, n, one, d_D, ldD, !tB, S, n));
    sing = culme_rbtInvert<T>(n, S, n, Di, n, false, nullptr, rbt);
    if (sing < 0) {
        return -1;
    }
    if (sing > 0) {
        fprintf(stderr, "culme Error: the matrix D of the dual generalized coupled Sylvester equation is singular in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 1;
    }

    /* W1 = F - sgn1 (Ai E) op2(B)^H */
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, m, &one, Ai, m, d_E, ldE, &zero, V, m));
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, d_F, ldF, &zero, W1, m, W1, m));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, n, &msgn1, V, m, Bs, n, &one, W1, m));

    /* Bs = op2(B)^H Di, W1 = sgn2 W1 Di */
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, Bs, n, Di, n, &zero, Wn, n));
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, n, n, &one, Wn, n, &zero, Bs, n, Bs, n));
    const T s2 = cm_fromReal<T>(sgn2);
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, n, &s2, W1, m, Di, n, &zero, Wmn, m));
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, Wmn, m, &zero, W1, m, W1, m));

    /* squared Smith for Asm L Bs + L = W1 (destroys Asm and Bs) */
    const int smith = culme_smithCore<T>(m, n, 1.0, Asm, Bs, W1, m, da, ha);
    if (smith != 0) {
        return smith;
    }

    /* R = Ai (E - op1(C)^H L) */
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, d_E, ldE, &zero, Wmn, m, Wmn, m));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, m, &mones, Cs, m, W1, m, &one, Wmn, m));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, m, &one, Ai, m, Wmn, m, &zero, V, m));

    /* write back R and L */
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, V, m, &zero, d_E, ldE, d_E, ldE));
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, W1, m, &zero, d_F, ldF, d_F, ldF));
    return 0;
}

/*-----------------------------------------------------------------------------
 * C API, one wrapper block stamped over the four precision prefixes
 *-----------------------------------------------------------------------------*/
#define CULME_C_API(P, T)                                                                                              \
    int culme_##P##GgCSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {           \
        return culme_ggCSylvBufferSize<T>(m, n, d_bufferSize, h_bufferSize);                                           \
    }                                                                                                                  \
    int culme_##P##GgCSylv(const char transA, const char transB, const culme_traits<T>::S sgn1, const culme_traits<T>::S sgn2, const int m, const int n, const T *d_A, const int ldA, const T *d_B, const int ldB, const T *d_C, const int ldC, const T *d_D, const int ldD, T *d_E, const int ldE, T *d_F, const int ldF, void *d_buffer, void *h_buffer) { \
        return culme_ggCSylv<T>(transA, transB, sgn1, sgn2, m, n, d_A, ldA, d_B, ldB, d_C, ldC, d_D, ldD, d_E, ldE, d_F, ldF, d_buffer, h_buffer); \
    }                                                                                                                  \
    int culme_##P##GgCSylvDualBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {       \
        return culme_ggCSylvDualBufferSize<T>(m, n, d_bufferSize, h_bufferSize);                                       \
    }                                                                                                                  \
    int culme_##P##GgCSylvDual(const char transA, const char transB, const culme_traits<T>::S sgn1, const culme_traits<T>::S sgn2, const int m, const int n, const T *d_A, const int ldA, const T *d_B, const int ldB, const T *d_C, const int ldC, const T *d_D, const int ldD, T *d_E, const int ldE, T *d_F, const int ldF, void *d_buffer, void *h_buffer) { \
        return culme_ggCSylvDual<T>(transA, transB, sgn1, sgn2, m, n, d_A, ldA, d_B, ldB, d_C, ldC, d_D, ldD, d_E, ldE, d_F, ldF, d_buffer, h_buffer); \
    }

CULME_INSTANTIATE_API(CULME_C_API)
