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
 * reduction of the generalized Lyapunov/Stein equations with the inverse
 * of B:
 *   A X B^H + B X A^H = Y <=> (B^-1 A) X + X (B^-1 A)^H = B^-1 Y B^-H
 *   A X A^H - B X B^H = Y <=> (B^-1 A) X (B^-1 A)^H - X = B^-1 Y B^-H
 * the inverse comes from culme_rbtInvert (RBT + non-pivoted LU inside
 * the worthwhile window, partial pivoted otherwise), the one-shot solves
 * then collapse into three GEMMs instead of six pivoted TRSMs plus two
 * transposes
 * the helper materializes At = op1(B)^-1 op1(A) and transforms the
 * right-hand side in place, Bi/T2 are m x m scratch matrices
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_ggReduce(const int m, const bool tA, const T *d_A, const int ldA, const T *d_B, const int ldB,
                                    T *At, T *Bi, T *T2, culme_rbtInvWs<T> &rbt, T *d_X, const int ldX) {
    using TR = culme_traits<T>;
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));

    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);
    const cublasOperation_t opT = TR::isComplex ? CUBLAS_OP_C : CUBLAS_OP_T;

    /* Bi = op1(B)^-1 */
    CHECK_CULME(culme_materializeOp<T>(cublasH, m, m, one, d_B, ldB, tA, T2, m));
    const int sing = culme_rbtInvert<T>(m, T2, m, Bi, m, false, nullptr, rbt);
    if (sing < 0) {
        return -1;
    }
    if (sing > 0) {
        fprintf(stderr, "culme Error: the matrix B of the generalized equation is singular in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 1;
    }

    /* At = Bi op1(A) */
    CHECK_CULME(culme_materializeOp<T>(cublasH, m, m, one, d_A, ldA, tA, T2, m));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, Bi, m, T2, m, &zero, At, m));

    /* Y = Bi Y Bi^H */
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, Bi, m, d_X, ldX, &zero, T2, m));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, opT, m, m, m, &one, T2, m, Bi, m, &zero, d_X, ldX));
    return 0;
}

template <typename T>
static inline void culme_ggReduceBufferSize(const int m, culme_arena *da, culme_arena *ha) {
    da->take<T>(static_cast<size_t>(m) * m); /* At */
    da->take<T>(static_cast<size_t>(m) * m); /* Bi */
    da->take<T>(static_cast<size_t>(m) * m); /* T2 */
    culme_rbtInvWsBufferSize<T>(m, da, ha);
}

/*-----------------------------------------------------------------------------
 * GGLYAP: op1(A) * X * op1(B)^H + op1(B) * X * op1(A)^H = Y
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_ggLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {
    culme_arena da{};
    culme_arena ha{};
    culme_ggReduceBufferSize<T>(m, &da, &ha);
    culme_signLyapCoreBufferSize<T>(m, &da, &ha);
    *d_bufferSize = da.off + 256;
    *h_bufferSize = ha.off + 256;
    return 0;
}

template <typename T>
static inline int culme_ggLyap(const char transA, const int m, const T *d_A, const int ldA, const T *d_B, const int ldB,
                                  T *d_X, const int ldX, void *d_buffer, void *h_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldB < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    if (m == 0) {
        return 0;
    }

    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    T *At = da.take<T>(static_cast<size_t>(m) * m);
    T *Bi = da.take<T>(static_cast<size_t>(m) * m);
    T *T2 = da.take<T>(static_cast<size_t>(m) * m);
    culme_rbtInvWs<T> rbt;
    CHECK_CULME(culme_rbtInvWsInit<T>(m, rbt, da, ha));

    const int red = culme_ggReduce<T>(m, tA, d_A, ldA, d_B, ldB, At, Bi, T2, rbt, d_X, ldX);
    if (red != 0) {
        return red;
    }
    return culme_signLyapCore<T>(m, At, d_X, ldX, da, ha);
}

/*-----------------------------------------------------------------------------
 * GGSTEIN: op1(A) * X * op1(A)^H - op1(B) * X * op1(B)^H = Y
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_ggSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {
    culme_arena da{};
    culme_arena ha{};
    culme_ggReduceBufferSize<T>(m, &da, &ha);
    da.take<T>(static_cast<size_t>(m) * m); /* Bs = At^H */
    culme_smithCoreBufferSize<T>(m, m, &da, &ha);
    *d_bufferSize = da.off + 256;
    *h_bufferSize = ha.off + 256;
    return 0;
}

template <typename T>
static inline int culme_ggStein(const char transA, const int m, const T *d_A, const int ldA, const T *d_B, const int ldB,
                                   T *d_X, const int ldX, void *d_buffer, void *h_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldB < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    if (m == 0) {
        return 0;
    }
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));

    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    T *At = da.take<T>(static_cast<size_t>(m) * m);
    T *Bi = da.take<T>(static_cast<size_t>(m) * m);
    T *T2 = da.take<T>(static_cast<size_t>(m) * m);
    culme_rbtInvWs<T> rbt;
    CHECK_CULME(culme_rbtInvWsInit<T>(m, rbt, da, ha));

    const int red = culme_ggReduce<T>(m, tA, d_A, ldA, d_B, ldB, At, Bi, T2, rbt, d_X, ldX);
    if (red != 0) {
        return red;
    }

    /* At X At^H - X = Y: squared Smith with B = At^H and sgn = -1 */
    T *Bs = da.take<T>(static_cast<size_t>(m) * m);
    CHECK_CULME(culme_materializeOp<T>(cublasH, m, m, cm_fromReal<T>(1.0), At, m, true, Bs, m));
    return culme_smithCore<T>(m, m, -1.0, At, Bs, d_X, ldX, da, ha);
}

/*-----------------------------------------------------------------------------
 * C API, one wrapper block stamped over the four precision prefixes
 *-----------------------------------------------------------------------------*/
#define CULME_C_API(P, T)                                                                                              \
    int culme_##P##GgLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {                         \
        return culme_ggLyapBufferSize<T>(m, d_bufferSize, h_bufferSize);                                               \
    }                                                                                                                  \
    int culme_##P##GgLyap(const char transA, const int m, const T *d_A, const int ldA, const T *d_B, const int ldB, T *d_X, const int ldX, void *d_buffer, void *h_buffer) {  \
        return culme_ggLyap<T>(transA, m, d_A, ldA, d_B, ldB, d_X, ldX, d_buffer, h_buffer);                           \
    }                                                                                                                  \
    int culme_##P##GgSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {                        \
        return culme_ggSteinBufferSize<T>(m, d_bufferSize, h_bufferSize);                                              \
    }                                                                                                                  \
    int culme_##P##GgStein(const char transA, const int m, const T *d_A, const int ldA, const T *d_B, const int ldB, T *d_X, const int ldX, void *d_buffer, void *h_buffer) { \
        return culme_ggStein<T>(transA, m, d_A, ldA, d_B, ldB, d_X, ldX, d_buffer, h_buffer);                          \
    }

CULME_INSTANTIATE_API(CULME_C_API)
