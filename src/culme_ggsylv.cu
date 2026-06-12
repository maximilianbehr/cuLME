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
 * GGSYLV: op1(A) * X * op2(B) + sgn * op1(C) * X * op2(D) = Y
 * reduced with the inverses of op1(C) and op2(B) (culme_rbtInvert: RBT
 * plus non-pivoted LU inside the worthwhile window, partial pivoted
 * otherwise) to the standard Sylvester equation
 *   (C^-1 A) X + sgn X (D B^-1) = C^-1 Y B^-1
 * and solved by the Roberts sign function iteration, the one-shot solves
 * collapse into GEMMs
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_ggSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {
    const int mx = (m > n) ? m : n;
    culme_arena da{};
    culme_arena ha{};
    da.take<T>(static_cast<size_t>(m) * m); /* At */
    da.take<T>(static_cast<size_t>(n) * n); /* Bt */
    da.take<T>(static_cast<size_t>(mx) * mx); /* Inv */
    da.take<T>(static_cast<size_t>(mx) * mx); /* T2 */
    da.take<T>(static_cast<size_t>(m) * n);   /* W */
    culme_rbtInvWsBufferSize<T>(mx, &da, &ha);
    culme_signSylvCoreBufferSize<T>(m, n, &da, &ha);
    *d_bufferSize = da.off + 256;
    *h_bufferSize = ha.off + 256;
    return 0;
}

template <typename T>
static inline int culme_ggSylv(const char transA, const char transB, const double sgn, const int m, const int n,
                                  const T *d_A, const int ldA, const T *d_B, const int ldB,
                                  const T *d_C, const int ldC, const T *d_D, const int ldD,
                                  T *d_X, const int ldX, void *d_buffer, void *h_buffer) {
    using TR = culme_traits<T>;
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (m < 0 || n < 0 || ldA < (m > 1 ? m : 1) || ldB < (n > 1 ? n : 1) || ldC < (m > 1 ? m : 1) || ldD < (n > 1 ? n : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    if (m == 0 || n == 0) {
        return 0;
    }
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));

    const int mx = (m > n) ? m : n;
    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    T *At = da.take<T>(static_cast<size_t>(m) * m);
    T *Bt = da.take<T>(static_cast<size_t>(n) * n);
    T *Inv = da.take<T>(static_cast<size_t>(mx) * mx);
    T *T2 = da.take<T>(static_cast<size_t>(mx) * mx);
    T *W = da.take<T>(static_cast<size_t>(m) * n);
    culme_rbtInvWs<T> rbt;
    CHECK_CULME(culme_rbtInvWsInit<T>(mx, rbt, da, ha));

    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);

    /* Inv = op1(C)^-1, At = Inv op1(A) and Y = Inv Y */
    CHECK_CULME(culme_materializeOp<T>(cublasH, m, m, one, d_C, ldC, tA, T2, m));
    int sing = culme_rbtInvert<T>(m, T2, m, Inv, m, false, nullptr, rbt);
    if (sing < 0) {
        return -1;
    }
    if (sing > 0) {
        fprintf(stderr, "culme Error: the matrix C of the generalized Sylvester equation is singular in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 1;
    }
    CHECK_CULME(culme_materializeOp<T>(cublasH, m, m, one, d_A, ldA, tA, T2, m));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, Inv, m, T2, m, &zero, At, m));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, m, &one, Inv, m, d_X, ldX, &zero, W, m));
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, W, m, &zero, d_X, ldX, d_X, ldX));

    /* Inv = op2(B)^-1, Bt = sgn op2(D) Inv and Y = Y Inv */
    CHECK_CULME(culme_materializeOp<T>(cublasH, n, n, one, d_B, ldB, tB, T2, n));
    sing = culme_rbtInvert<T>(n, T2, n, Inv, n, false, nullptr, rbt);
    if (sing < 0) {
        return -1;
    }
    if (sing > 0) {
        fprintf(stderr, "culme Error: the matrix B of the generalized Sylvester equation is singular in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 1;
    }
    CHECK_CULME(culme_materializeOp<T>(cublasH, n, n, cm_fromReal<T>(sgn), d_D, ldD, tB, T2, n));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, T2, n, Inv, n, &zero, Bt, n));
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, n, &one, d_X, ldX, Inv, n, &zero, W, m));
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &one, W, m, &zero, d_X, ldX, d_X, ldX));

    /* At X + X Bt = Y by the Roberts iteration (the sign sgn is part of Bt) */
    return culme_signSylvCore<T>(m, n, At, Bt, d_X, ldX, da, ha);
}

/*-----------------------------------------------------------------------------
 * C API, one wrapper block stamped over the four precision prefixes
 *-----------------------------------------------------------------------------*/
#define CULME_C_API(P, T)                                                                                              \
    int culme_##P##GgSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize) {            \
        return culme_ggSylvBufferSize<T>(m, n, d_bufferSize, h_bufferSize);                                            \
    }                                                                                                                  \
    int culme_##P##GgSylv(const char transA, const char transB, const culme_traits<T>::S sgn, const int m, const int n, const T *d_A, const int ldA, const T *d_B, const int ldB, const T *d_C, const int ldC, const T *d_D, const int ldD, T *d_X, const int ldX, void *d_buffer, void *h_buffer) { \
        return culme_ggSylv<T>(transA, transB, sgn, m, n, d_A, ldA, d_B, ldB, d_C, ldC, d_D, ldD, d_X, ldX, d_buffer, h_buffer); \
    }

CULME_INSTANTIATE_API(CULME_C_API)
