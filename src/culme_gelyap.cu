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
 * GELYAP: op1(A) * X + X * op1(A)^H = Y with general A
 * solved by the matrix sign function Newton iteration
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_geLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {
    culme_arena da{};
    culme_arena ha{};
    da.take<T>(static_cast<size_t>(m) * m); /* As */
    culme_signLyapCoreBufferSize<T>(m, &da, &ha);
    *d_bufferSize = da.off + 256;
    *h_bufferSize = ha.off + 256;
    return 0;
}

template <typename T>
static inline int culme_geLyap(const char transA, const int m, const T *d_A, const int ldA, T *d_X, const int ldX,
                                  void *d_buffer, void *h_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    if (m == 0) {
        return 0;
    }
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));

    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    T *As = da.take<T>(static_cast<size_t>(m) * m);
    CHECK_CULME(culme_materializeOp<T>(cublasH, m, m, cm_fromReal<T>(1.0), d_A, ldA, tA, As, m));
    return culme_signLyapCore<T>(m, As, d_X, ldX, da, ha);
}

/*-----------------------------------------------------------------------------
 * GESTEIN: op1(A) * X * op1(A)^H - X = Y with general A
 * instance of the squared Smith iteration with B = op1(A)^H and sgn = -1
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_geSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {
    culme_arena da{};
    culme_arena ha{};
    da.take<T>(static_cast<size_t>(m) * m); /* As */
    da.take<T>(static_cast<size_t>(m) * m); /* Bs */
    culme_smithCoreBufferSize<T>(m, m, &da, &ha);
    *d_bufferSize = da.off + 256;
    *h_bufferSize = ha.off + 256;
    return 0;
}

template <typename T>
static inline int culme_geStein(const char transA, const int m, const T *d_A, const int ldA, T *d_X, const int ldX,
                                   void *d_buffer, void *h_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    if (m == 0) {
        return 0;
    }
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));

    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    T *As = da.take<T>(static_cast<size_t>(m) * m);
    T *Bs = da.take<T>(static_cast<size_t>(m) * m);
    CHECK_CULME(culme_materializeOp<T>(cublasH, m, m, cm_fromReal<T>(1.0), d_A, ldA, tA, As, m));
    CHECK_CULME(culme_materializeOp<T>(cublasH, m, m, cm_fromReal<T>(1.0), d_A, ldA, !tA, Bs, m));
    return culme_smithCore<T>(m, m, -1.0, As, Bs, d_X, ldX, da, ha);
}

/*-----------------------------------------------------------------------------
 * C API, one wrapper block stamped over the four precision prefixes
 *-----------------------------------------------------------------------------*/
#define CULME_C_API(P, T)                                                                                              \
    int culme_##P##GeLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {                         \
        return culme_geLyapBufferSize<T>(m, d_bufferSize, h_bufferSize);                                               \
    }                                                                                                                  \
    int culme_##P##GeLyap(const char transA, const int m, const T *d_A, const int ldA, T *d_X, const int ldX, void *d_buffer, void *h_buffer) {  \
        return culme_geLyap<T>(transA, m, d_A, ldA, d_X, ldX, d_buffer, h_buffer);                                     \
    }                                                                                                                  \
    int culme_##P##GeSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {                        \
        return culme_geSteinBufferSize<T>(m, d_bufferSize, h_bufferSize);                                              \
    }                                                                                                                  \
    int culme_##P##GeStein(const char transA, const int m, const T *d_A, const int ldA, T *d_X, const int ldX, void *d_buffer, void *h_buffer) { \
        return culme_geStein<T>(transA, m, d_A, ldA, d_X, ldX, d_buffer, h_buffer);                                    \
    }

CULME_INSTANTIATE_API(CULME_C_API)
