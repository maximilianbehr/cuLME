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
 * TGSYLV: op1(A) * X * op2(B) + sgn * op1(C) * X * op2(D) = Y
 * direct instance of the generic core
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_tgSylv(const char transA, const char transB, const double sgn, const int m, const int n,
                                  const T *d_A, const int ldA, const T *d_B, const int ldB,
                                  const T *d_C, const int ldC, const T *d_D, const int ldD,
                                  T *d_X, const int ldX, void *d_buffer, void *h_buffer) {
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (m < 0 || n < 0 || ldA < (m > 1 ? m : 1) || ldB < (n > 1 ? n : 1) || ldC < (m > 1 ? m : 1) || ldD < (n > 1 ? n : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    const culme_trslot<T> L1{d_A, ldA, tA};
    const culme_trslot<T> R1{d_B, ldB, tB};
    const culme_trslot<T> L2{d_C, ldC, tA};
    const culme_trslot<T> R2{d_D, ldD, tB};
    return culme_trSolveDriver<T>(m, n, L1, R1, L2, R2, cm_fromReal<T>(sgn), d_X, ldX, d_buffer, h_buffer);
}

/*-----------------------------------------------------------------------------
 * TGLYAP: op1(A) * X * op1(B)^H + op1(B) * X * op1(A)^H = Y
 * instance of the generic core with L1 = op1(A), R1 = op1(B)^H, L2 = op1(B),
 * R2 = op1(A)^H and sgn = +1
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_tgLyap(const char transA, const int m, const T *d_A, const int ldA, const T *d_B, const int ldB,
                                  T *d_X, const int ldX, void *d_buffer, void *h_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldB < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    const culme_trslot<T> L1{d_A, ldA, tA};
    const culme_trslot<T> R1{d_B, ldB, !tA};
    const culme_trslot<T> L2{d_B, ldB, tA};
    const culme_trslot<T> R2{d_A, ldA, !tA};
    return culme_trSolveDriver<T>(m, m, L1, R1, L2, R2, cm_fromReal<T>(1.0), d_X, ldX, d_buffer, h_buffer);
}

/*-----------------------------------------------------------------------------
 * TGSTEIN: op1(A) * X * op1(A)^H - op1(B) * X * op1(B)^H = Y
 * instance of the generic core with L1 = op1(A), R1 = op1(A)^H, L2 = op1(B),
 * R2 = op1(B)^H and sgn = -1
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_tgStein(const char transA, const int m, const T *d_A, const int ldA, const T *d_B, const int ldB,
                                   T *d_X, const int ldX, void *d_buffer, void *h_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldB < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    const culme_trslot<T> L1{d_A, ldA, tA};
    const culme_trslot<T> R1{d_A, ldA, !tA};
    const culme_trslot<T> L2{d_B, ldB, tA};
    const culme_trslot<T> R2{d_B, ldB, !tA};
    return culme_trSolveDriver<T>(m, m, L1, R1, L2, R2, cm_fromReal<T>(-1.0), d_X, ldX, d_buffer, h_buffer);
}

/*-----------------------------------------------------------------------------
 * C API, one wrapper block stamped over the four precision prefixes
 *-----------------------------------------------------------------------------*/
#define CULME_C_API(P, T)                                                                                              \
    int culme_##P##TgSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {            \
        culme_trBufferSizes<T>(m, n, false, d_bufferSize, h_bufferSize);                                               \
        return 0;                                                                                                      \
    }                                                                                                                  \
    int culme_##P##TgSylv(const char transA, const char transB, const culme_traits<T>::S sgn, const int m, const int n, const T *d_A, const int ldA, const T *d_B, const int ldB, const T *d_C, const int ldC, const T *d_D, const int ldD, T *d_X, const int ldX, void *d_buffer, void *h_buffer) { \
        return culme_tgSylv<T>(transA, transB, sgn, m, n, d_A, ldA, d_B, ldB, d_C, ldC, d_D, ldD, d_X, ldX, d_buffer, h_buffer); \
    }                                                                                                                  \
    int culme_##P##TgLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {                         \
        culme_trBufferSizes<T>(m, m, false, d_bufferSize, h_bufferSize);                                               \
        return 0;                                                                                                      \
    }                                                                                                                  \
    int culme_##P##TgLyap(const char transA, const int m, const T *d_A, const int ldA, const T *d_B, const int ldB, T *d_X, const int ldX, void *d_buffer, void *h_buffer) { \
        return culme_tgLyap<T>(transA, m, d_A, ldA, d_B, ldB, d_X, ldX, d_buffer, h_buffer);                           \
    }                                                                                                                  \
    int culme_##P##TgSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {                        \
        culme_trBufferSizes<T>(m, m, false, d_bufferSize, h_bufferSize);                                               \
        return 0;                                                                                                      \
    }                                                                                                                  \
    int culme_##P##TgStein(const char transA, const int m, const T *d_A, const int ldA, const T *d_B, const int ldB, T *d_X, const int ldX, void *d_buffer, void *h_buffer) { \
        return culme_tgStein<T>(transA, m, d_A, ldA, d_B, ldB, d_X, ldX, d_buffer, h_buffer);                          \
    }

CULME_INSTANTIATE_API(CULME_C_API)
