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
#include "culme_rescore.h"

/*-----------------------------------------------------------------------------
 * relative residuals of all supported matrix equations, computed entirely on
 * the GPU, the coefficient matrices are treated as general dense matrices so
 * the routines apply to the triangular (Tr, Tg) and the general (Ge, Gg)
 * solvers alike, see culme_rescore.h for the residual definitions
 *-----------------------------------------------------------------------------*/

/*-----------------------------------------------------------------------------
 * equation instances of the non-coupled core
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_sylvResidual(const char transA, const char transB, const double sgn, const int m, const int n,
                                        const T *d_A, const int ldA, const T *d_B, const int ldB,
                                        const T *d_X, const int ldX, const T *d_Y, const int ldY,
                                        typename culme_traits<T>::S *residual, void *d_buffer) {
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (m < 0 || n < 0 || ldA < (m > 1 ? m : 1) || ldB < (n > 1 ? n : 1) || ldX < (m > 1 ? m : 1) || ldY < (m > 1 ? m : 1) || residual == nullptr) {
        return -1;
    }
    const culme_trslot<T> L1{d_A, ldA, tA};
    const culme_trslot<T> R2{d_B, ldB, tB};
    return culme_resCore<T>(m, n, L1, {}, {}, R2, cm_fromReal<T>(sgn), d_X, ldX, d_Y, ldY, residual, d_buffer);
}

template <typename T>
static inline int culme_sylv2Residual(const char transA, const char transB, const double sgn, const int m, const int n,
                                         const T *d_A, const int ldA, const T *d_B, const int ldB,
                                         const T *d_X, const int ldX, const T *d_Y, const int ldY,
                                         typename culme_traits<T>::S *residual, void *d_buffer) {
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (m < 0 || n < 0 || ldA < (m > 1 ? m : 1) || ldB < (n > 1 ? n : 1) || ldX < (m > 1 ? m : 1) || ldY < (m > 1 ? m : 1) || residual == nullptr) {
        return -1;
    }
    const culme_trslot<T> L1{d_A, ldA, tA};
    const culme_trslot<T> R1{d_B, ldB, tB};
    return culme_resCore<T>(m, n, L1, R1, {}, {}, cm_fromReal<T>(sgn), d_X, ldX, d_Y, ldY, residual, d_buffer);
}

template <typename T>
static inline int culme_lyapResidual(const char transA, const int m, const T *d_A, const int ldA,
                                        const T *d_X, const int ldX, const T *d_Y, const int ldY,
                                        typename culme_traits<T>::S *residual, void *d_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1) || ldY < (m > 1 ? m : 1) || residual == nullptr) {
        return -1;
    }
    const culme_trslot<T> L1{d_A, ldA, tA};
    const culme_trslot<T> R2{d_A, ldA, !tA};
    return culme_resCore<T>(m, m, L1, {}, {}, R2, cm_fromReal<T>(1.0), d_X, ldX, d_Y, ldY, residual, d_buffer);
}

template <typename T>
static inline int culme_steinResidual(const char transA, const int m, const T *d_A, const int ldA,
                                         const T *d_X, const int ldX, const T *d_Y, const int ldY,
                                         typename culme_traits<T>::S *residual, void *d_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1) || ldY < (m > 1 ? m : 1) || residual == nullptr) {
        return -1;
    }
    const culme_trslot<T> L1{d_A, ldA, tA};
    const culme_trslot<T> R1{d_A, ldA, !tA};
    return culme_resCore<T>(m, m, L1, R1, {}, {}, cm_fromReal<T>(-1.0), d_X, ldX, d_Y, ldY, residual, d_buffer);
}

template <typename T>
static inline int culme_gsylvResidual(const char transA, const char transB, const double sgn, const int m, const int n,
                                         const T *d_A, const int ldA, const T *d_B, const int ldB,
                                         const T *d_C, const int ldC, const T *d_D, const int ldD,
                                         const T *d_X, const int ldX, const T *d_Y, const int ldY,
                                         typename culme_traits<T>::S *residual, void *d_buffer) {
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (m < 0 || n < 0 || ldA < (m > 1 ? m : 1) || ldB < (n > 1 ? n : 1) || ldC < (m > 1 ? m : 1) || ldD < (n > 1 ? n : 1) || ldX < (m > 1 ? m : 1) || ldY < (m > 1 ? m : 1) || residual == nullptr) {
        return -1;
    }
    const culme_trslot<T> L1{d_A, ldA, tA};
    const culme_trslot<T> R1{d_B, ldB, tB};
    const culme_trslot<T> L2{d_C, ldC, tA};
    const culme_trslot<T> R2{d_D, ldD, tB};
    return culme_resCore<T>(m, n, L1, R1, L2, R2, cm_fromReal<T>(sgn), d_X, ldX, d_Y, ldY, residual, d_buffer);
}

template <typename T>
static inline int culme_glyapResidual(const char transA, const int m, const T *d_A, const int ldA, const T *d_B, const int ldB,
                                         const T *d_X, const int ldX, const T *d_Y, const int ldY,
                                         typename culme_traits<T>::S *residual, void *d_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldB < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1) || ldY < (m > 1 ? m : 1) || residual == nullptr) {
        return -1;
    }
    const culme_trslot<T> L1{d_A, ldA, tA};
    const culme_trslot<T> R1{d_B, ldB, !tA};
    const culme_trslot<T> L2{d_B, ldB, tA};
    const culme_trslot<T> R2{d_A, ldA, !tA};
    return culme_resCore<T>(m, m, L1, R1, L2, R2, cm_fromReal<T>(1.0), d_X, ldX, d_Y, ldY, residual, d_buffer);
}

template <typename T>
static inline int culme_gsteinResidual(const char transA, const int m, const T *d_A, const int ldA, const T *d_B, const int ldB,
                                          const T *d_X, const int ldX, const T *d_Y, const int ldY,
                                          typename culme_traits<T>::S *residual, void *d_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldB < (m > 1 ? m : 1) || ldX < (m > 1 ? m : 1) || ldY < (m > 1 ? m : 1) || residual == nullptr) {
        return -1;
    }
    const culme_trslot<T> L1{d_A, ldA, tA};
    const culme_trslot<T> R1{d_A, ldA, !tA};
    const culme_trslot<T> L2{d_B, ldB, tA};
    const culme_trslot<T> R2{d_B, ldB, !tA};
    return culme_resCore<T>(m, m, L1, R1, L2, R2, cm_fromReal<T>(-1.0), d_X, ldX, d_Y, ldY, residual, d_buffer);
}

/*-----------------------------------------------------------------------------
 * coupled equation instances
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_csylvResidual(const char transA, const char transB, const double sgn1, const double sgn2,
                                         const int m, const int n,
                                         const T *d_A, const int ldA, const T *d_B, const int ldB,
                                         const T *d_C, const int ldC, const T *d_D, const int ldD,
                                         const T *d_R, const int ldR, const T *d_L, const int ldL,
                                         const T *d_E, const int ldE, const T *d_F, const int ldF,
                                         const bool dual, typename culme_traits<T>::S *residual, void *d_buffer) {
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (m < 0 || n < 0 || ldA < (m > 1 ? m : 1) || ldB < (n > 1 ? n : 1) || ldC < (m > 1 ? m : 1) || ldD < (n > 1 ? n : 1) ||
        ldR < (m > 1 ? m : 1) || ldL < (m > 1 ? m : 1) || ldE < (m > 1 ? m : 1) || ldF < (m > 1 ? m : 1) || residual == nullptr) {
        return -1;
    }
    const bool eA = dual ? !tA : tA;
    const bool eB = dual ? !tB : tB;
    const culme_trslot<T> A{d_A, ldA, eA};
    const culme_trslot<T> B{d_B, ldB, eB};
    const culme_trslot<T> C{d_C, ldC, eA};
    const culme_trslot<T> D{d_D, ldD, eB};
    return culme_resCplCore<T>(m, n, A, B, C, D, cm_fromReal<T>(sgn1), cm_fromReal<T>(sgn2),
                                  d_R, ldR, d_L, ldL, d_E, ldE, d_F, ldF, dual, residual, d_buffer);
}

/*-----------------------------------------------------------------------------
 * C API
 *-----------------------------------------------------------------------------*/
#define CULME_RES_API(T, P, SR)                                                                                                                                                                                                                                                                              \
    int culme_##P##SylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize) {                                                                                                                                                                                                                  \
        culme_resBufferSize<T>(m, n, false, d_bufferSize);                                                                                                                                                                                                                                                   \
        return 0;                                                                                                                                                                                                                                                                                               \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##SylvResidual(const char transA, const char transB, const SR sgn, const int m, const int n, const T *d_A, const int ldA, const T *d_B, const int ldB, const T *d_X, const int ldX, const T *d_Y, const int ldY, SR *residual, void *d_buffer) {                                            \
        return culme_sylvResidual<T>(transA, transB, sgn, m, n, d_A, ldA, d_B, ldB, d_X, ldX, d_Y, ldY, residual, d_buffer);                                                                                                                                                                                 \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##Sylv2ResidualBufferSize(const int m, const int n, size_t *d_bufferSize) {                                                                                                                                                                                                                 \
        culme_resBufferSize<T>(m, n, false, d_bufferSize);                                                                                                                                                                                                                                                   \
        return 0;                                                                                                                                                                                                                                                                                               \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##Sylv2Residual(const char transA, const char transB, const SR sgn, const int m, const int n, const T *d_A, const int ldA, const T *d_B, const int ldB, const T *d_X, const int ldX, const T *d_Y, const int ldY, SR *residual, void *d_buffer) {                                           \
        return culme_sylv2Residual<T>(transA, transB, sgn, m, n, d_A, ldA, d_B, ldB, d_X, ldX, d_Y, ldY, residual, d_buffer);                                                                                                                                                                                \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##LyapResidualBufferSize(const int m, size_t *d_bufferSize) {                                                                                                                                                                                                                               \
        culme_resBufferSize<T>(m, m, false, d_bufferSize);                                                                                                                                                                                                                                                   \
        return 0;                                                                                                                                                                                                                                                                                               \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##LyapResidual(const char transA, const int m, const T *d_A, const int ldA, const T *d_X, const int ldX, const T *d_Y, const int ldY, SR *residual, void *d_buffer) {                                                                                                                       \
        return culme_lyapResidual<T>(transA, m, d_A, ldA, d_X, ldX, d_Y, ldY, residual, d_buffer);                                                                                                                                                                                                           \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##SteinResidualBufferSize(const int m, size_t *d_bufferSize) {                                                                                                                                                                                                                              \
        culme_resBufferSize<T>(m, m, false, d_bufferSize);                                                                                                                                                                                                                                                   \
        return 0;                                                                                                                                                                                                                                                                                               \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##SteinResidual(const char transA, const int m, const T *d_A, const int ldA, const T *d_X, const int ldX, const T *d_Y, const int ldY, SR *residual, void *d_buffer) {                                                                                                                      \
        return culme_steinResidual<T>(transA, m, d_A, ldA, d_X, ldX, d_Y, ldY, residual, d_buffer);                                                                                                                                                                                                          \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##GSylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize) {                                                                                                                                                                                                                 \
        culme_resBufferSize<T>(m, n, false, d_bufferSize);                                                                                                                                                                                                                                                   \
        return 0;                                                                                                                                                                                                                                                                                               \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##GSylvResidual(const char transA, const char transB, const SR sgn, const int m, const int n, const T *d_A, const int ldA, const T *d_B, const int ldB, const T *d_C, const int ldC, const T *d_D, const int ldD, const T *d_X, const int ldX, const T *d_Y, const int ldY, SR *residual, void *d_buffer) { \
        return culme_gsylvResidual<T>(transA, transB, sgn, m, n, d_A, ldA, d_B, ldB, d_C, ldC, d_D, ldD, d_X, ldX, d_Y, ldY, residual, d_buffer);                                                                                                                                                            \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##GLyapResidualBufferSize(const int m, size_t *d_bufferSize) {                                                                                                                                                                                                                              \
        culme_resBufferSize<T>(m, m, false, d_bufferSize);                                                                                                                                                                                                                                                   \
        return 0;                                                                                                                                                                                                                                                                                               \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##GLyapResidual(const char transA, const int m, const T *d_A, const int ldA, const T *d_B, const int ldB, const T *d_X, const int ldX, const T *d_Y, const int ldY, SR *residual, void *d_buffer) {                                                                                         \
        return culme_glyapResidual<T>(transA, m, d_A, ldA, d_B, ldB, d_X, ldX, d_Y, ldY, residual, d_buffer);                                                                                                                                                                                                \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##GSteinResidualBufferSize(const int m, size_t *d_bufferSize) {                                                                                                                                                                                                                             \
        culme_resBufferSize<T>(m, m, false, d_bufferSize);                                                                                                                                                                                                                                                   \
        return 0;                                                                                                                                                                                                                                                                                               \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##GSteinResidual(const char transA, const int m, const T *d_A, const int ldA, const T *d_B, const int ldB, const T *d_X, const int ldX, const T *d_Y, const int ldY, SR *residual, void *d_buffer) {                                                                                        \
        return culme_gsteinResidual<T>(transA, m, d_A, ldA, d_B, ldB, d_X, ldX, d_Y, ldY, residual, d_buffer);                                                                                                                                                                                               \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##CSylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize) {                                                                                                                                                                                                                 \
        culme_resBufferSize<T>(m, n, true, d_bufferSize);                                                                                                                                                                                                                                                    \
        return 0;                                                                                                                                                                                                                                                                                               \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##CSylvResidual(const char transA, const char transB, const SR sgn1, const SR sgn2, const int m, const int n, const T *d_A, const int ldA, const T *d_B, const int ldB, const T *d_C, const int ldC, const T *d_D, const int ldD, const T *d_R, const int ldR, const T *d_L, const int ldL, const T *d_E, const int ldE, const T *d_F, const int ldF, SR *residual, void *d_buffer) { \
        return culme_csylvResidual<T>(transA, transB, sgn1, sgn2, m, n, d_A, ldA, d_B, ldB, d_C, ldC, d_D, ldD, d_R, ldR, d_L, ldL, d_E, ldE, d_F, ldF, false, residual, d_buffer);                                                                                                                          \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##CSylvDualResidualBufferSize(const int m, const int n, size_t *d_bufferSize) {                                                                                                                                                                                                             \
        culme_resBufferSize<T>(m, n, true, d_bufferSize);                                                                                                                                                                                                                                                    \
        return 0;                                                                                                                                                                                                                                                                                               \
    }                                                                                                                                                                                                                                                                                                           \
    int culme_##P##CSylvDualResidual(const char transA, const char transB, const SR sgn1, const SR sgn2, const int m, const int n, const T *d_A, const int ldA, const T *d_B, const int ldB, const T *d_C, const int ldC, const T *d_D, const int ldD, const T *d_R, const int ldR, const T *d_L, const int ldL, const T *d_E, const int ldE, const T *d_F, const int ldF, SR *residual, void *d_buffer) { \
        return culme_csylvResidual<T>(transA, transB, sgn1, sgn2, m, n, d_A, ldA, d_B, ldB, d_C, ldC, d_D, ldD, d_R, ldR, d_L, ldL, d_E, ldE, d_F, ldF, true, residual, d_buffer);                                                                                                                           \
    }

CULME_RES_API(float, s, float)
CULME_RES_API(double, d, double)
CULME_RES_API(cuComplex, c, float)
CULME_RES_API(cuDoubleComplex, z, double)
