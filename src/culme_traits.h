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

#pragma once

#include <cuComplex.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <type_traits>

/*-----------------------------------------------------------------------------
 * align workspace section offsets to 256 bytes
 *-----------------------------------------------------------------------------*/
static inline size_t culme_alignup(const size_t size) {
    return (size + 255) & ~static_cast<size_t>(255);
}

/*-----------------------------------------------------------------------------
 * stamp a C API wrapper macro M(P, T) over the four precision prefixes,
 * the wrappers themselves are defined per translation unit
 *-----------------------------------------------------------------------------*/
#define CULME_INSTANTIATE_API(M) M(s, float) M(d, double) M(c, cuComplex) M(z, cuDoubleComplex)

/*-----------------------------------------------------------------------------
 * type traits of the four supported types, one definition with compile time
 * dispatch instead of four specializations
 * isComplex selects the quasi-triangular (real Schur form with 1x1/2x2
 * diagonal blocks) or the strictly triangular (complex Schur form) code
 * paths of the triangular solvers
 * NBtri/NBcpl are the diagonal block sizes of the triangular solvers, they
 * are chosen so that all shared memory tiles fit into the 48KB default
 * shared memory window on all supported architectures
 * dataType feeds the type-generic 64-bit cuSolver API (getrf/getrs),
 * computeType the type-generic cuBLAS Ex API (grouped batched gemm)
 *-----------------------------------------------------------------------------*/
template <typename T>
struct culme_traits {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double> ||
                      std::is_same_v<T, cuComplex> || std::is_same_v<T, cuDoubleComplex>,
                  "unsupported data type");
    static constexpr bool isComplex = std::is_same_v<T, cuComplex> || std::is_same_v<T, cuDoubleComplex>;
    static constexpr bool isSingle = std::is_same_v<T, float> || std::is_same_v<T, cuComplex>;
    using S = std::conditional_t<isSingle, float, double>; /* real scalar type */

    static constexpr T fromReal(const double a) {
        if constexpr (isComplex) {
            return T{static_cast<S>(a), 0};
        } else {
            return static_cast<T>(a);
        }
    }

    static constexpr int NBtri = 16;
    static constexpr int NBcpl = std::is_same_v<T, float> ? 32 : (std::is_same_v<T, cuDoubleComplex> ? 16 : 24);
    static constexpr T one = fromReal(1.0);
    static constexpr T zero = fromReal(0.0);
    static constexpr double eps = isSingle ? 1.1920928955078125e-07 : 2.220446049250313e-16;
    static constexpr cudaDataType dataType = isComplex ? (isSingle ? CUDA_C_32F : CUDA_C_64F)
                                                       : (isSingle ? CUDA_R_32F : CUDA_R_64F);
    static constexpr cublasComputeType_t computeType = isSingle ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_64F;

    /*-----------------------------------------------------------------------------
     * cuBLAS wrappers
     *-----------------------------------------------------------------------------*/
    inline static cublasStatus_t cublasXgemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k, const T *alpha, const T *A, int lda, const T *B, int ldb, const T *beta, T *C, int ldc) {
        if constexpr (std::is_same_v<T, float>) {
            return cublasSgemm(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        } else if constexpr (std::is_same_v<T, double>) {
            return cublasDgemm(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        } else if constexpr (std::is_same_v<T, cuComplex>) {
            return cublasCgemm(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        } else {
            return cublasZgemm(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
        }
    }

    inline static cublasStatus_t cublasXgeam(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb, int m, int n, const T *alpha, const T *A, int lda, const T *beta, const T *B, int ldb, T *C, int ldc) {
        if constexpr (std::is_same_v<T, float>) {
            return cublasSgeam(handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
        } else if constexpr (std::is_same_v<T, double>) {
            return cublasDgeam(handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
        } else if constexpr (std::is_same_v<T, cuComplex>) {
            return cublasCgeam(handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
        } else {
            return cublasZgeam(handle, transa, transb, m, n, alpha, A, lda, beta, B, ldb, C, ldc);
        }
    }

    inline static cublasStatus_t cublasXnrm2(cublasHandle_t handle, int n, const T *x, S *result) {
        if constexpr (std::is_same_v<T, float>) {
            return cublasSnrm2(handle, n, x, 1, result);
        } else if constexpr (std::is_same_v<T, double>) {
            return cublasDnrm2(handle, n, x, 1, result);
        } else if constexpr (std::is_same_v<T, cuComplex>) {
            return cublasScnrm2(handle, n, x, 1, result);
        } else {
            return cublasDznrm2(handle, n, x, 1, result);
        }
    }
};
