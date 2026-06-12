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
#include "culme_trcore.h"

/*-----------------------------------------------------------------------------
 * TGCSYLV: op1(A) * R + sgn1 * L * op2(B) = E
 *          op1(C) * R + sgn2 * L * op2(D) = F
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_tgCSylv(const char transA, const char transB, const double sgn1, const double sgn2,
                                   const int m, const int n,
                                   const T *d_A, const int ldA, const T *d_B, const int ldB,
                                   const T *d_C, const int ldC, const T *d_D, const int ldD,
                                   T *d_E, const int ldE, T *d_F, const int ldF, void *d_buffer, void *h_buffer) {
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (m < 0 || n < 0 || ldA < (m > 1 ? m : 1) || ldB < (n > 1 ? n : 1) || ldC < (m > 1 ? m : 1) || ldD < (n > 1 ? n : 1) || ldE < (m > 1 ? m : 1) || ldF < (m > 1 ? m : 1)) {
        return -1;
    }
    const culme_trslot<T> A{d_A, ldA, tA};
    const culme_trslot<T> B{d_B, ldB, tB};
    const culme_trslot<T> C{d_C, ldC, tA};
    const culme_trslot<T> D{d_D, ldD, tB};
    return culme_trCplSolveDriver<T>(m, n, A, B, C, D, cm_fromReal<T>(sgn1), cm_fromReal<T>(sgn2), d_E, ldE, d_F, ldF, false, d_buffer, h_buffer);
}

/*-----------------------------------------------------------------------------
 * TGCSYLV_DUAL: op1(A)^H * R + op1(C)^H * L = E
 *               sgn1 * R * op2(B)^H + sgn2 * L * op2(D)^H = F
 * the effective trans flags of the coefficients include the extra conjugate
 * transpose of the dual formulation
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_tgCSylvDual(const char transA, const char transB, const double sgn1, const double sgn2,
                                       const int m, const int n,
                                       const T *d_A, const int ldA, const T *d_B, const int ldB,
                                       const T *d_C, const int ldC, const T *d_D, const int ldD,
                                       T *d_E, const int ldE, T *d_F, const int ldF, void *d_buffer, void *h_buffer) {
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (m < 0 || n < 0 || ldA < (m > 1 ? m : 1) || ldB < (n > 1 ? n : 1) || ldC < (m > 1 ? m : 1) || ldD < (n > 1 ? n : 1) || ldE < (m > 1 ? m : 1) || ldF < (m > 1 ? m : 1)) {
        return -1;
    }
    const culme_trslot<T> A{d_A, ldA, !tA};
    const culme_trslot<T> B{d_B, ldB, !tB};
    const culme_trslot<T> C{d_C, ldC, !tA};
    const culme_trslot<T> D{d_D, ldD, !tB};
    return culme_trCplSolveDriver<T>(m, n, A, B, C, D, cm_fromReal<T>(sgn1), cm_fromReal<T>(sgn2), d_E, ldE, d_F, ldF, true, d_buffer, h_buffer);
}

/*-----------------------------------------------------------------------------
 * C API, one wrapper block stamped over the four precision prefixes
 *-----------------------------------------------------------------------------*/
#define CULME_C_API(P, T)                                                                                              \
    int culme_##P##TgCSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {           \
        culme_trBufferSizes<T>(m, n, true, d_bufferSize, h_bufferSize);                                                \
        return 0;                                                                                                      \
    }                                                                                                                  \
    int culme_##P##TgCSylv(const char transA, const char transB, const culme_traits<T>::S sgn1, const culme_traits<T>::S sgn2, const int m, const int n, const T *d_A, const int ldA, const T *d_B, const int ldB, const T *d_C, const int ldC, const T *d_D, const int ldD, T *d_E, const int ldE, T *d_F, const int ldF, void *d_buffer, void *h_buffer) { \
        return culme_tgCSylv<T>(transA, transB, sgn1, sgn2, m, n, d_A, ldA, d_B, ldB, d_C, ldC, d_D, ldD, d_E, ldE, d_F, ldF, d_buffer, h_buffer); \
    }                                                                                                                  \
    int culme_##P##TgCSylvDualBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {       \
        culme_trBufferSizes<T>(m, n, true, d_bufferSize, h_bufferSize);                                                \
        return 0;                                                                                                      \
    }                                                                                                                  \
    int culme_##P##TgCSylvDual(const char transA, const char transB, const culme_traits<T>::S sgn1, const culme_traits<T>::S sgn2, const int m, const int n, const T *d_A, const int ldA, const T *d_B, const int ldB, const T *d_C, const int ldC, const T *d_D, const int ldD, T *d_E, const int ldE, T *d_F, const int ldF, void *d_buffer, void *h_buffer) { \
        return culme_tgCSylvDual<T>(transA, transB, sgn1, sgn2, m, n, d_A, ldA, d_B, ldB, d_C, ldC, d_D, ldD, d_E, ldE, d_F, ldF, d_buffer, h_buffer); \
    }

CULME_INSTANTIATE_API(CULME_C_API)
