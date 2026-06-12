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
 * TRLYAP: op1(A) * X + X * op1(A)^H = Y
 * instance of the generic core with L1 = op1(A), R1 = I, L2 = I,
 * R2 = op1(A)^H and sgn = +1
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_trLyap(const char transA, const int m, const T *d_A, const int ldA, T *d_X, const int ldX,
                                  void *d_buffer, void *h_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    const culme_trslot<T> L1{d_A, ldA, tA};
    const culme_trslot<T> R1{};
    const culme_trslot<T> L2{};
    const culme_trslot<T> R2{d_A, ldA, !tA};
    return culme_trSolveDriver<T>(m, m, L1, R1, L2, R2, cm_fromReal<T>(1.0), d_X, ldX, d_buffer, h_buffer);
}

/*-----------------------------------------------------------------------------
 * TRSTEIN: op1(A) * X * op1(A)^H - X = Y
 * instance of the generic core with L1 = op1(A), R1 = op1(A)^H, L2 = R2 = I
 * and sgn = -1
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_trStein(const char transA, const int m, const T *d_A, const int ldA, T *d_X, const int ldX,
                                   void *d_buffer, void *h_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    const culme_trslot<T> L1{d_A, ldA, tA};
    const culme_trslot<T> R1{d_A, ldA, !tA};
    const culme_trslot<T> L2{};
    const culme_trslot<T> R2{};
    return culme_trSolveDriver<T>(m, m, L1, R1, L2, R2, cm_fromReal<T>(-1.0), d_X, ldX, d_buffer, h_buffer);
}

/*-----------------------------------------------------------------------------
 * C API, one wrapper block stamped over the four precision prefixes
 *-----------------------------------------------------------------------------*/
#define CULME_C_API(P, T)                                                                                              \
    int culme_##P##TrLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {                         \
        culme_trBufferSizes<T>(m, m, false, d_bufferSize, h_bufferSize);                                               \
        return 0;                                                                                                      \
    }                                                                                                                  \
    int culme_##P##TrLyap(const char transA, const int m, const T *d_A, const int ldA, T *d_X, const int ldX, void *d_buffer, void *h_buffer) {  \
        return culme_trLyap<T>(transA, m, d_A, ldA, d_X, ldX, d_buffer, h_buffer);                                     \
    }                                                                                                                  \
    int culme_##P##TrSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {                        \
        culme_trBufferSizes<T>(m, m, false, d_bufferSize, h_bufferSize);                                               \
        return 0;                                                                                                      \
    }                                                                                                                  \
    int culme_##P##TrStein(const char transA, const int m, const T *d_A, const int ldA, T *d_X, const int ldX, void *d_buffer, void *h_buffer) { \
        return culme_trStein<T>(transA, m, d_A, ldA, d_X, ldX, d_buffer, h_buffer);                                    \
    }

CULME_INSTANTIATE_API(CULME_C_API)
