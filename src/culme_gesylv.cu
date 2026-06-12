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
 * GESYLV: op1(A) * X + sgn * X * op2(B) = Y with general A and B
 * Roberts sign function iteration on A X + X (sgn B) = Y
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_geSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {
    culme_arena da{};
    culme_arena ha{};
    da.take<T>(static_cast<size_t>(m) * m); /* As */
    da.take<T>(static_cast<size_t>(n) * n); /* Bs */
    culme_signSylvCoreBufferSize<T>(m, n, &da, &ha);
    *d_bufferSize = da.off + 256;
    *h_bufferSize = ha.off + 256;
    return 0;
}

template <typename T>
static inline int culme_geSylv(const char transA, const char transB, const double sgn, const int m, const int n,
                                  const T *d_A, const int ldA, const T *d_B, const int ldB, T *d_X, const int ldX,
                                  void *d_buffer, void *h_buffer) {
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (m < 0 || n < 0 || ldA < (m > 1 ? m : 1) || ldB < (n > 1 ? n : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    if (m == 0 || n == 0) {
        return 0;
    }
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));

    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    T *As = da.take<T>(static_cast<size_t>(m) * m);
    T *Bs = da.take<T>(static_cast<size_t>(n) * n);
    CHECK_CULME(culme_materializeOp<T>(cublasH, m, m, cm_fromReal<T>(1.0), d_A, ldA, tA, As, m));
    CHECK_CULME(culme_materializeOp<T>(cublasH, n, n, cm_fromReal<T>(sgn), d_B, ldB, tB, Bs, n));
    return culme_signSylvCore<T>(m, n, As, Bs, d_X, ldX, da, ha);
}

/*-----------------------------------------------------------------------------
 * GESYLV2: op1(A) * X * op2(B) + sgn * X = Y with general A and B
 * direct instance of the squared Smith iteration
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_geSylv2BufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {
    culme_arena da{};
    culme_arena ha{};
    da.take<T>(static_cast<size_t>(m) * m); /* As */
    da.take<T>(static_cast<size_t>(n) * n); /* Bs */
    culme_smithCoreBufferSize<T>(m, n, &da, &ha);
    *d_bufferSize = da.off + 256;
    *h_bufferSize = ha.off + 256;
    return 0;
}

template <typename T>
static inline int culme_geSylv2(const char transA, const char transB, const double sgn, const int m, const int n,
                                   const T *d_A, const int ldA, const T *d_B, const int ldB, T *d_X, const int ldX,
                                   void *d_buffer, void *h_buffer) {
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (m < 0 || n < 0 || ldA < (m > 1 ? m : 1) || ldB < (n > 1 ? n : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    if (m == 0 || n == 0) {
        return 0;
    }
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));

    /* A X B + sgn X = Y <=> (sgn A) X B + X = sgn Y, solve with the
     * normalized form A' X B + X = Y' (Smith with sgn = +1) to keep the sign
     * handling in one place: here we directly use the core with sgn */
    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    T *As = da.take<T>(static_cast<size_t>(m) * m);
    T *Bs = da.take<T>(static_cast<size_t>(n) * n);
    CHECK_CULME(culme_materializeOp<T>(cublasH, m, m, cm_fromReal<T>(1.0), d_A, ldA, tA, As, m));
    CHECK_CULME(culme_materializeOp<T>(cublasH, n, n, cm_fromReal<T>(1.0), d_B, ldB, tB, Bs, n));
    return culme_smithCore<T>(m, n, sgn, As, Bs, d_X, ldX, da, ha);
}

/*-----------------------------------------------------------------------------
 * C API, one wrapper block stamped over the four precision prefixes
 *-----------------------------------------------------------------------------*/
#define CULME_C_API(P, T)                                                                                              \
    int culme_##P##GeSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {            \
        return culme_geSylvBufferSize<T>(m, n, d_bufferSize, h_bufferSize);                                            \
    }                                                                                                                  \
    int culme_##P##GeSylv(const char transA, const char transB, const culme_traits<T>::S sgn, const int m, const int n, const T *d_A, const int ldA, const T *d_B, const int ldB, T *d_X, const int ldX, void *d_buffer, void *h_buffer) {  \
        return culme_geSylv<T>(transA, transB, sgn, m, n, d_A, ldA, d_B, ldB, d_X, ldX, d_buffer, h_buffer);           \
    }                                                                                                                  \
    int culme_##P##GeSylv2BufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {           \
        return culme_geSylv2BufferSize<T>(m, n, d_bufferSize, h_bufferSize);                                           \
    }                                                                                                                  \
    int culme_##P##GeSylv2(const char transA, const char transB, const culme_traits<T>::S sgn, const int m, const int n, const T *d_A, const int ldA, const T *d_B, const int ldB, T *d_X, const int ldX, void *d_buffer, void *h_buffer) { \
        return culme_geSylv2<T>(transA, transB, sgn, m, n, d_A, ldA, d_B, ldB, d_X, ldX, d_buffer, h_buffer);          \
    }

CULME_INSTANTIATE_API(CULME_C_API)
