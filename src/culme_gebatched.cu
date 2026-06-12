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
 * batched solvers for many small equations in strided batched storage
 * (layout as in cublas<t>gemmStridedBatched: problem i reads its
 * coefficients at d_A + i * strideA / d_B + i * strideB and iterates its
 * right-hand side in place at d_X + i * strideX):
 *
 *   GELYAPBATCHED   op1(A_i) X_i + X_i op1(A_i)^H = Y_i        sign iteration
 *   GESYLVBATCHED   op1(A_i) X_i + sgn X_i op2(B_i) = Y_i      sign iteration
 *   GESTEINBATCHED  op1(A_i) X_i op1(A_i)^H - X_i = Y_i        Smith iteration
 *   GESYLV2BATCHED  op1(A_i) X_i op2(B_i) + sgn X_i = Y_i      Smith iteration
 *
 * one batched iteration drives all problems at once: the inversions of the
 * sign iteration run through cublasXgetrf/getriBatched (designed for many
 * small matrices), the per-problem determinantal scaling c_i is computed
 * from the LU diagonals on the device and the rational updates are fused
 * into elementwise kernels plus strided batched GEMMs, the Smith doubling
 * iteration is built from strided batched GEMMs only
 * convergence is tracked per problem: a sign problem that reached its
 * tolerance runs one final accurate pass and is then frozen (its iterate
 * and right-hand side stop changing) while the remaining problems keep
 * iterating, the spectral requirements of the corresponding single-problem
 * solvers apply to every batch entry
 *-----------------------------------------------------------------------------*/

/*-----------------------------------------------------------------------------
 * pointer table of the stacked matrices for the cuBLAS batched LU API
 *-----------------------------------------------------------------------------*/
template <typename T>
__global__ void culme_batchPtrsKernel(T *base, const size_t stride, T **ptrs, const int batch) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < batch; i += gridDim.x * blockDim.x) {
        ptrs[i] = base + static_cast<size_t>(i) * stride;
    }
}

/*-----------------------------------------------------------------------------
 * stage alpha * op(A_i) from the user layout into the contiguous stack
 *-----------------------------------------------------------------------------*/
template <typename T>
__global__ void culme_batchStageKernel(const int m, const T *A, const int ldA, const long long strideA,
                                          const bool trans, const double alpha, T *dst, const int batch) {
    const size_t mm = static_cast<size_t>(m) * m;
    for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < mm * batch; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int b = static_cast<int>(idx / mm);
        const int r = static_cast<int>((idx % mm) % m);
        const int c = static_cast<int>((idx % mm) / m);
        const T *Ab = A + static_cast<size_t>(b) * strideA;
        const T v = trans ? cm_conj(Ab[c + static_cast<size_t>(r) * ldA]) : Ab[r + static_cast<size_t>(c) * ldA];
        dst[idx] = cm_mul(cm_fromReal<T>(alpha), v);
    }
}

/*-----------------------------------------------------------------------------
 * per problem log|det| from the U diagonals of the batched LU, |U_jj| is
 * the true modulus (hypot)
 *-----------------------------------------------------------------------------*/
template <typename T>
__global__ void culme_batchLogDetKernel(const int m, const T *LU, double *logdet, const int batch) {
    __shared__ double sd[256];
    const int b = blockIdx.x;
    if (b >= batch) {
        return;
    }
    const T *D = LU + static_cast<size_t>(b) * m * m;
    double s = 0.0;
    for (int j = threadIdx.x; j < m; j += blockDim.x) {
        const T d = D[j + static_cast<size_t>(j) * m];
        if constexpr (culme_traits<T>::isComplex) {
            s += log(hypot(static_cast<double>(d.x), static_cast<double>(d.y)));
        } else {
            s += log(fabs(static_cast<double>(d)));
        }
    }
    sd[threadIdx.x] = s;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < static_cast<unsigned>(w)) {
            sd[threadIdx.x] += sd[threadIdx.x + w];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        logdet[b] = sd[0];
    }
}

/*-----------------------------------------------------------------------------
 * per problem determinantal scaling c_i = exp((logdetA_i + logdetB_i) / denom)
 * with the clamping of the single-problem cores, logdetB may be NULL
 *-----------------------------------------------------------------------------*/
__global__ void culme_batchCKernel(double *c, const double *la, const double *lb, const double denom, const int batch) {
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < batch; b += gridDim.x * blockDim.x) {
        double ci = exp((la[b] + (lb ? lb[b] : 0.0)) / denom);
        if (!isfinite(ci) || ci < 1e-100 || ci > 1e100) {
            ci = 1.0;
        }
        c[b] = ci;
    }
}

/*-----------------------------------------------------------------------------
 * fused Newton update Anext_i = A_i / (2 c_i) + (c_i / 2) Inv_i, the
 * inverse is rescaled in the same pass to sqrt(c_i / 2) Inv_i so that the
 * GEMM pair of the right-hand side update applies (c_i / 2) Inv_i Y Inv'
 * with batch independent scalars, frozen problems keep their iterate and
 * zero their inverse (their right-hand side GEMM contribution vanishes)
 *-----------------------------------------------------------------------------*/
template <typename T>
__global__ void culme_batchNewtonKernel(const int m, const T *Acur, T *Inv, T *Anext, const double *c,
                                           const unsigned char *frozen, const int batch) {
    const size_t mm = static_cast<size_t>(m) * m;
    for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < mm * batch; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int b = static_cast<int>(idx / mm);
        if (frozen[b]) {
            Anext[idx] = Acur[idx];
            Inv[idx] = cm_fromReal<T>(0.0);
            continue;
        }
        const double cb = c[b];
        const T e = Inv[idx];
        Anext[idx] = cm_add(cm_mul(cm_fromReal<T>(0.5 / cb), Acur[idx]), cm_mul(cm_fromReal<T>(0.5 * cb), e));
        Inv[idx] = cm_mul(cm_fromReal<T>(sqrt(0.5 * cb)), e);
    }
}

/*-----------------------------------------------------------------------------
 * strided right-hand side scale: MODE 0 multiplies by 0.5 / v_i during the
 * sign iteration (1 for frozen problems), MODE 1 applies the final
 * 0.5 * sign(v_i) with v = trace(sign(A_i)), MODE 2 multiplies by the
 * constant f (Smith sign recovery)
 *-----------------------------------------------------------------------------*/
template <typename T, int MODE>
__global__ void culme_batchXScaleKernel(const int m, const int n, T *X, const int ldX, const long long strideX,
                                           const double *v, const unsigned char *frozen, const double f, const int batch) {
    const size_t mn = static_cast<size_t>(m) * n;
    for (size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; idx < mn * batch; idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int b = static_cast<int>(idx / mn);
        const int r = static_cast<int>((idx % mn) % m);
        const int col = static_cast<int>((idx % mn) / m);
        double s;
        if constexpr (MODE == 0) {
            s = frozen[b] ? 1.0 : 0.5 / v[b];
        } else if constexpr (MODE == 1) {
            s = (v[b] > 0) ? 0.5 : -0.5;
        } else {
            s = f;
        }
        T *Xb = X + static_cast<size_t>(b) * strideX;
        Xb[r + static_cast<size_t>(col) * ldX] = cm_mul(cm_fromReal<T>(s), Xb[r + static_cast<size_t>(col) * ldX]);
    }
}

/*-----------------------------------------------------------------------------
 * per problem trace of the converged sign iterate
 *-----------------------------------------------------------------------------*/
template <typename T>
__global__ void culme_batchTraceKernel(const int m, const T *A, double *tr, const int batch) {
    __shared__ double sd[256];
    const int b = blockIdx.x;
    if (b >= batch) {
        return;
    }
    const T *D = A + static_cast<size_t>(b) * m * m;
    double s = 0.0;
    for (int j = threadIdx.x; j < m; j += blockDim.x) {
        s += static_cast<double>(cm_real(D[j + static_cast<size_t>(j) * m]));
    }
    sd[threadIdx.x] = s;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < static_cast<unsigned>(w)) {
            sd[threadIdx.x] += sd[threadIdx.x + w];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        tr[b] = sd[0];
    }
}

/*-----------------------------------------------------------------------------
 * per problem squared norms over the contiguous stacks: DIFF writes
 * ||X_i - Y_i||_F^2 to out[2i] and ||X_i||_F^2 to out[2i+1], otherwise
 * ||X_i||_F^2 goes to out[i]
 *-----------------------------------------------------------------------------*/
template <typename T>
__device__ static inline double culme_sqAbs(const T a) {
    if constexpr (culme_traits<T>::isComplex) {
        return static_cast<double>(a.x) * a.x + static_cast<double>(a.y) * a.y;
    } else {
        return static_cast<double>(a) * a;
    }
}

template <typename T, bool DIFF>
__global__ void culme_batchNrmKernel(const size_t cnt, const T *X, const T *Y, double *out, const int batch) {
    __shared__ double s0[256];
    __shared__ double s1[256];
    const int b = blockIdx.x;
    if (b >= batch) {
        return;
    }
    const T *Xb = X + static_cast<size_t>(b) * cnt;
    const T *Yb = DIFF ? (Y + static_cast<size_t>(b) * cnt) : nullptr;
    double a0 = 0.0;
    double a1 = 0.0;
    for (size_t i = threadIdx.x; i < cnt; i += blockDim.x) {
        if constexpr (DIFF) {
            a0 += culme_sqAbs<T>(cm_sub(Xb[i], Yb[i]));
            a1 += culme_sqAbs<T>(Xb[i]);
        } else {
            a0 += culme_sqAbs<T>(Xb[i]);
        }
    }
    s0[threadIdx.x] = a0;
    s1[threadIdx.x] = a1;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < static_cast<unsigned>(w)) {
            s0[threadIdx.x] += s0[threadIdx.x + w];
            s1[threadIdx.x] += s1[threadIdx.x + w];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if constexpr (DIFF) {
            out[2 * b] = s0[0];
            out[2 * b + 1] = s1[0];
        } else {
            out[b] = s0[0];
        }
    }
}

/*-----------------------------------------------------------------------------
 * cuBLAS batched dispatch
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline cublasStatus_t culme_getrfBatched(cublasHandle_t h, int n, T *const A[], int lda, int *piv, int *info, int batch) {
    if constexpr (std::is_same_v<T, float>) {
        return cublasSgetrfBatched(h, n, A, lda, piv, info, batch);
    } else if constexpr (std::is_same_v<T, double>) {
        return cublasDgetrfBatched(h, n, A, lda, piv, info, batch);
    } else if constexpr (std::is_same_v<T, cuComplex>) {
        return cublasCgetrfBatched(h, n, A, lda, piv, info, batch);
    } else {
        return cublasZgetrfBatched(h, n, A, lda, piv, info, batch);
    }
}

template <typename T>
static inline cublasStatus_t culme_getriBatched(cublasHandle_t h, int n, const T *const A[], int lda, const int *piv, T *const C[], int ldc, int *info, int batch) {
    if constexpr (std::is_same_v<T, float>) {
        return cublasSgetriBatched(h, n, A, lda, piv, C, ldc, info, batch);
    } else if constexpr (std::is_same_v<T, double>) {
        return cublasDgetriBatched(h, n, A, lda, piv, C, ldc, info, batch);
    } else if constexpr (std::is_same_v<T, cuComplex>) {
        return cublasCgetriBatched(h, n, A, lda, piv, C, ldc, info, batch);
    } else {
        return cublasZgetriBatched(h, n, A, lda, piv, C, ldc, info, batch);
    }
}

template <typename T>
static inline cublasStatus_t culme_gemmStridedBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                                         int m, int n, int k, const T *alpha,
                                                         const T *A, int lda, long long sA,
                                                         const T *B, int ldb, long long sB, const T *beta,
                                                         T *C, int ldc, long long sC, int batch) {
    if constexpr (std::is_same_v<T, float>) {
        return cublasSgemmStridedBatched(h, ta, tb, m, n, k, alpha, A, lda, sA, B, ldb, sB, beta, C, ldc, sC, batch);
    } else if constexpr (std::is_same_v<T, double>) {
        return cublasDgemmStridedBatched(h, ta, tb, m, n, k, alpha, A, lda, sA, B, ldb, sB, beta, C, ldc, sC, batch);
    } else if constexpr (std::is_same_v<T, cuComplex>) {
        return cublasCgemmStridedBatched(h, ta, tb, m, n, k, alpha, A, lda, sA, B, ldb, sB, beta, C, ldc, sC, batch);
    } else {
        return cublasZgemmStridedBatched(h, ta, tb, m, n, k, alpha, A, lda, sA, B, ldb, sB, beta, C, ldc, sC, batch);
    }
}

/*-----------------------------------------------------------------------------
 * one batched inversion pass: LU on a copy of the stack, log|det| from the
 * U diagonals, batched inverse
 *-----------------------------------------------------------------------------*/
static inline int culme_batchGrid(const size_t n) {
    const size_t ng = (n + 255) / 256;
    return static_cast<int>((ng > 65535) ? 65535 : (ng < 1 ? 1 : ng));
}

template <typename T>
static inline int culme_batchInvert(cublasHandle_t cublasH, cudaStream_t stream, const int mb, const T *stack, T *LU,
                                       T **luPtrs, T **invPtrs, int *piv, int *infoLu, int *infoInv, double *dLog, const int batch) {
    const size_t mm = static_cast<size_t>(mb) * mb;
    CHECK_CUDA(cudaMemcpyAsync(LU, stack, mm * batch * sizeof(T), cudaMemcpyDeviceToDevice, stream));
    CHECK_CUBLAS(culme_getrfBatched<T>(cublasH, mb, luPtrs, mb, piv, infoLu, batch));
    culme_batchLogDetKernel<T><<<batch, 256, 0, stream>>>(mb, LU, dLog, batch);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUBLAS(culme_getriBatched<T>(cublasH, mb, luPtrs, mb, piv, invPtrs, mb, infoInv, batch));
    return 0;
}

/*-----------------------------------------------------------------------------
 * batched sign function Newton core for LYAP (lyap = true, the right-hand
 * side update closes with Inv^H and n = m) and SYLV (lyap = false, a second
 * coefficient stack is iterated alongside)
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_signBatchedBufferSize(const bool lyap, const int m, const int n, const int batchCount,
                                                 size_t *d_bufferSize, size_t *h_bufferSize) {
    culme_arena da{};
    culme_arena ha{};
    const size_t mm = static_cast<size_t>(m) * m;
    const size_t nn = static_cast<size_t>(n) * n;
    const size_t b = static_cast<size_t>(batchCount);
    da.take<T>(mm * b);                                  /* Acur */
    da.take<T>(mm * b);                                  /* Anext */
    da.take<T>(mm * b);                                  /* InvA */
    da.take<T>((mm > nn ? mm : nn) * b);                 /* LU, shared by both stacks */
    da.take<T>(static_cast<size_t>(m) * n * b);          /* T1 */
    if (!lyap) {
        da.take<T>(nn * b);                              /* Bcur */
        da.take<T>(nn * b);                              /* Bnext */
        da.take<T>(nn * b);                              /* InvB */
    }
    da.take<T *>(4 * b);                                 /* pointer tables */
    da.take<int>(static_cast<size_t>(m > n ? m : n) * b); /* pivots */
    da.take<int>(4 * b);                                 /* info */
    da.take<double>(3 * b);                              /* logdetA, logdetB, c */
    da.take<double>(4 * b);                              /* per problem diff norms */
    da.take<unsigned char>(b);                           /* frozen mask */
    ha.take<int>(4 * b);                                 /* hInfo */
    ha.take<double>(4 * b);                              /* hDiff */
    ha.take<double>(2 * b);                              /* hTr */
    ha.take<unsigned char>(2 * b);                       /* states and frozen staging */
    *d_bufferSize = da.off + 256;
    *h_bufferSize = ha.off + 256;
    return 0;
}

template <typename T>
static inline int culme_signBatchedCore(const bool lyap, const int m, const int n,
                                           T *d_X, const int ldX, const long long strideX, const int batchCount,
                                           const T *d_A, const int ldA, const long long strideA, const bool tA,
                                           const T *d_B, const int ldB, const long long strideB, const bool tB,
                                           const double sgn, culme_arena &da, culme_arena &ha) {
    using TR = culme_traits<T>;
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));
    cudaStream_t stream = culme_getStream();

    const size_t mm = static_cast<size_t>(m) * m;
    const size_t nn = static_cast<size_t>(n) * n;
    const size_t mn = static_cast<size_t>(m) * n;
    const size_t b = static_cast<size_t>(batchCount);
    T *Acur = da.take<T>(mm * b);
    T *Anext = da.take<T>(mm * b);
    T *InvA = da.take<T>(mm * b);
    T *LU = da.take<T>((mm > nn ? mm : nn) * b);
    T *T1 = da.take<T>(mn * b);
    T *Bcur = nullptr;
    T *Bnext = nullptr;
    T *InvB = nullptr;
    if (!lyap) {
        Bcur = da.take<T>(nn * b);
        Bnext = da.take<T>(nn * b);
        InvB = da.take<T>(nn * b);
    }
    T **luAPtrs = da.take<T *>(4 * b);
    T **luBPtrs = luAPtrs + batchCount;
    T **invAPtrs = luAPtrs + 2 * batchCount;
    T **invBPtrs = luAPtrs + 3 * batchCount;
    int *dPiv = da.take<int>(static_cast<size_t>(m > n ? m : n) * b);
    int *dInfo = da.take<int>(4 * b);
    double *dLogA = da.take<double>(3 * b);
    double *dLogB = dLogA + batchCount;
    double *dC = dLogA + 2 * batchCount;
    double *dDiff = da.take<double>(4 * b);
    unsigned char *dFrozen = da.take<unsigned char>(b);
    int *hInfo = ha.take<int>(4 * b);
    double *hDiff = ha.take<double>(4 * b);
    double *hTr = ha.take<double>(2 * b);
    unsigned char *hState = ha.take<unsigned char>(2 * b);
    unsigned char *hFrozen = hState + batchCount;

    const int ngB = culme_batchGrid(b);
    const int ngA = culme_batchGrid(mm * b);
    const int ngBB = culme_batchGrid(nn * b);
    const int ngX = culme_batchGrid(mn * b);
    culme_batchPtrsKernel<T><<<ngB, 256, 0, stream>>>(LU, mm, luAPtrs, batchCount);
    culme_batchPtrsKernel<T><<<ngB, 256, 0, stream>>>(InvA, mm, invAPtrs, batchCount);
    culme_batchStageKernel<T><<<ngA, 256, 0, stream>>>(m, d_A, ldA, strideA, tA, 1.0, Acur, batchCount);
    if (!lyap) {
        culme_batchPtrsKernel<T><<<ngB, 256, 0, stream>>>(LU, nn, luBPtrs, batchCount);
        culme_batchPtrsKernel<T><<<ngB, 256, 0, stream>>>(InvB, nn, invBPtrs, batchCount);
        culme_batchStageKernel<T><<<ngBB, 256, 0, stream>>>(n, d_B, ldB, strideB, tB, sgn, Bcur, batchCount);
    }
    CHECK_CUDA(cudaMemsetAsync(dFrozen, 0, b, stream));
    CHECK_CUDA(cudaGetLastError());
    memset(hState, 0, 2 * b);

    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);
    const double tol = 10.0 * std::sqrt(TR::eps);
    const int maxit = 100;
    bool converged = false;

    for (int it = 0; it < maxit; ++it) {
        /* batched inverses of the current iterates with the joint
         * determinantal scaling of the single-problem cores */
        CHECK_CULME(culme_batchInvert<T>(cublasH, stream, m, Acur, LU, luAPtrs, invAPtrs, dPiv, dInfo, dInfo + batchCount, dLogA, batchCount));
        if (!lyap) {
            CHECK_CULME(culme_batchInvert<T>(cublasH, stream, n, Bcur, LU, luBPtrs, invBPtrs, dPiv, dInfo + 2 * batchCount, dInfo + 3 * batchCount, dLogB, batchCount));
        }
        culme_batchCKernel<<<ngB, 256, 0, stream>>>(dC, dLogA, lyap ? nullptr : dLogB, static_cast<double>(lyap ? m : m + n), batchCount);
        CHECK_CUDA(cudaGetLastError());

        /* Anext_i = Acur_i / (2 c_i) + (c_i / 2) InvA_i, InvA_i *= sqrt(c_i / 2),
         * Bnext analogously, frozen problems pass through unchanged */
        culme_batchNewtonKernel<T><<<ngA, 256, 0, stream>>>(m, Acur, InvA, Anext, dC, dFrozen, batchCount);
        if (!lyap) {
            culme_batchNewtonKernel<T><<<ngBB, 256, 0, stream>>>(n, Bcur, InvB, Bnext, dC, dFrozen, batchCount);
        }
        CHECK_CUDA(cudaGetLastError());
        /* Y_i = Y_i / (2 c_i) + (c_i / 2) InvA_i Y_i InvR_i with InvR = InvA^H
         * (LYAP) resp. InvB (SYLV), the elementwise scale runs between the
         * two GEMMs so that the quadratic term sees the unscaled side */
        CHECK_CUBLAS(culme_gemmStridedBatched<T>(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, m, &one,
                                                    InvA, m, static_cast<long long>(mm), d_X, ldX, strideX, &zero,
                                                    T1, m, static_cast<long long>(mn), batchCount));
        culme_batchXScaleKernel<T, 0><<<ngX, 256, 0, stream>>>(m, n, d_X, ldX, strideX, dC, dFrozen, 0.0, batchCount);
        CHECK_CUDA(cudaGetLastError());
        if (lyap) {
            CHECK_CUBLAS(culme_gemmStridedBatched<T>(cublasH, CUBLAS_OP_N, TR::isComplex ? CUBLAS_OP_C : CUBLAS_OP_T, m, n, m, &one,
                                                        T1, m, static_cast<long long>(mn), InvA, m, static_cast<long long>(mm), &one,
                                                        d_X, ldX, strideX, batchCount));
        } else {
            CHECK_CUBLAS(culme_gemmStridedBatched<T>(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, n, &one,
                                                        T1, m, static_cast<long long>(mn), InvB, n, static_cast<long long>(nn), &one,
                                                        d_X, ldX, strideX, batchCount));
        }

        /* per problem convergence and the singularity flags of this step,
         * one synchronization per iteration */
        culme_batchNrmKernel<T, true><<<batchCount, 256, 0, stream>>>(mm, Anext, Acur, dDiff, batchCount);
        if (!lyap) {
            culme_batchNrmKernel<T, true><<<batchCount, 256, 0, stream>>>(nn, Bnext, Bcur, dDiff + 2 * batchCount, batchCount);
        }
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpyAsync(hInfo, dInfo, 4 * b * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(hDiff, dDiff, 4 * b * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const int nInfo = (lyap ? 2 : 4) * batchCount;
        for (int i = 0; i < nInfo; ++i) {
            if (hInfo[i] != 0) {
                fprintf(stderr, "culme Error: singular sign function iterate in batch entry %d, eigenvalues on the imaginary axis in %s:%d\n", i % batchCount, __FILE__, __LINE__);
                fflush(stderr);
                return 1;
            }
        }

        T *tmp = Acur;
        Acur = Anext;
        Anext = tmp;
        if (!lyap) {
            tmp = Bcur;
            Bcur = Bnext;
            Bnext = tmp;
        }

        /* state machine per problem: iterating -> one accurate last pass
         * -> frozen, the mask upload is skipped while nothing changed */
        bool allFrozen = true;
        bool changed = false;
        for (int i = 0; i < batchCount; ++i) {
            if (hState[i] == 2) {
                continue;
            }
            if (hState[i] == 1) {
                hState[i] = 2;
                hFrozen[i] = 1;
                changed = true;
                continue;
            }
            const double dA = std::sqrt(hDiff[2 * i]);
            const double nA = std::sqrt(hDiff[2 * i + 1]);
            bool ok = (nA > 0) && (dA <= tol * nA);
            if (!lyap) {
                const double dB = std::sqrt(hDiff[2 * batchCount + 2 * i]);
                const double nB = std::sqrt(hDiff[2 * batchCount + 2 * i + 1]);
                ok = ok && (nB > 0) && (dB <= tol * nB);
            }
            if (ok) {
                hState[i] = 1;
            }
            allFrozen = false;
        }
        if (changed) {
            CHECK_CUDA(cudaMemcpyAsync(dFrozen, hFrozen, b, cudaMemcpyHostToDevice, stream));
        }
        if (allFrozen) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        fprintf(stderr, "culme Error: batched sign function iteration did not converge in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 2;
    }

    /* per problem half plane sign from the traces of the sign iterates */
    culme_batchTraceKernel<T><<<batchCount, 256, 0, stream>>>(m, Acur, dLogA, batchCount);
    if (!lyap) {
        culme_batchTraceKernel<T><<<batchCount, 256, 0, stream>>>(n, Bcur, dLogB, batchCount);
    }
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpyAsync(hTr, dLogA, (lyap ? 1 : 2) * b * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    for (int i = 0; i < batchCount; ++i) {
        bool ok = std::fabs(hTr[i]) >= 0.5 * m;
        if (!lyap) {
            const double trB = hTr[batchCount + i];
            ok = ok && std::fabs(trB) >= 0.5 * n && ((hTr[i] > 0) == (trB > 0));
        }
        if (!ok) {
            fprintf(stderr, "culme Error: eigenvalues of batch entry %d are not in a common open half plane in %s:%d\n", i, __FILE__, __LINE__);
            fflush(stderr);
            return 2;
        }
    }

    /* X_i = 0.5 * sign(tr_i) * Y_i */
    culme_batchXScaleKernel<T, 1><<<ngX, 256, 0, stream>>>(m, n, d_X, ldX, strideX, dLogA, nullptr, 0.0, batchCount);
    CHECK_CUDA(cudaGetLastError());
    return 0;
}

/*-----------------------------------------------------------------------------
 * batched squared Smith doubling iteration for A_i X_i B_i + sgn X_i = Y_i:
 * S += s A_k S B_k, A_k <- A_k^2, B_k <- B_k^2, converged problems decay
 * on their own (their contributions shrink quadratically below round-off),
 * so no freezing is required, only per problem divergence detection
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_smithBatchedBufferSize(const int m, const int n, const int batchCount,
                                                  size_t *d_bufferSize, size_t *h_bufferSize) {
    culme_arena da{};
    culme_arena ha{};
    const size_t b = static_cast<size_t>(batchCount);
    da.take<T>(static_cast<size_t>(m) * m * b); /* Acur */
    da.take<T>(static_cast<size_t>(m) * m * b); /* Atmp */
    da.take<T>(static_cast<size_t>(n) * n * b); /* Bcur */
    da.take<T>(static_cast<size_t>(n) * n * b); /* Btmp */
    da.take<T>(static_cast<size_t>(m) * n * b); /* U */
    da.take<double>(2 * b);                     /* per problem norms */
    ha.take<double>(2 * b);                     /* hNrm */
    *d_bufferSize = da.off + 256;
    *h_bufferSize = ha.off + 256;
    return 0;
}

template <typename T>
static inline int culme_smithBatchedCore(const int m, const int n, const double sgn,
                                            T *d_X, const int ldX, const long long strideX, const int batchCount,
                                            const T *d_A, const int ldA, const long long strideA, const bool tA,
                                            const T *d_B, const int ldB, const long long strideB, const bool tB,
                                            const bool stein, culme_arena &da, culme_arena &ha) {
    using TR = culme_traits<T>;
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));
    cudaStream_t stream = culme_getStream();

    const size_t mm = static_cast<size_t>(m) * m;
    const size_t nn = static_cast<size_t>(n) * n;
    const size_t mn = static_cast<size_t>(m) * n;
    const size_t b = static_cast<size_t>(batchCount);
    T *Acur = da.take<T>(mm * b);
    T *Atmp = da.take<T>(mm * b);
    T *Bcur = da.take<T>(nn * b);
    T *Btmp = da.take<T>(nn * b);
    T *U = da.take<T>(mn * b);
    double *dNrm = da.take<double>(2 * b);
    double *hNrm = ha.take<double>(2 * b);

    const int ngA = culme_batchGrid(mm * b);
    const int ngBB = culme_batchGrid(nn * b);
    culme_batchStageKernel<T><<<ngA, 256, 0, stream>>>(m, d_A, ldA, strideA, tA, 1.0, Acur, batchCount);
    /* STEIN reuses the single coefficient: B_i = op1(A_i)^H */
    culme_batchStageKernel<T><<<ngBB, 256, 0, stream>>>(n, stein ? d_A : d_B, stein ? ldA : ldB,
                                                           stein ? strideA : strideB, stein ? !tA : tB, 1.0, Bcur, batchCount);
    CHECK_CUDA(cudaGetLastError());

    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);
    double s = -sgn; /* multiplier of the next doubling, collapses to +1 after the first step */
    const int maxit = 60;
    const double tol = TR::eps;
    bool converged = false;

    for (int it = 0; it < maxit; ++it) {
        /* the tail of problem i is bounded by ||A_k,i||_F ||S_i||_F ||B_k,i||_F */
        culme_batchNrmKernel<T, false><<<batchCount, 256, 0, stream>>>(mm, Acur, nullptr, dNrm, batchCount);
        culme_batchNrmKernel<T, false><<<batchCount, 256, 0, stream>>>(nn, Bcur, nullptr, dNrm + batchCount, batchCount);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpyAsync(hNrm, dNrm, 2 * b * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        bool allDone = true;
        bool diverged = false;
        for (int i = 0; i < batchCount; ++i) {
            const double contrib = std::sqrt(hNrm[i]) * std::sqrt(hNrm[batchCount + i]);
            if (!std::isfinite(contrib) || contrib > 1e60) {
                diverged = true;
                break;
            }
            allDone = allDone && (contrib <= tol);
        }
        if (diverged) {
            break;
        }
        if (allDone) {
            converged = true;
            break;
        }

        /* S_i = S_i + s (A_k,i S_i) B_k,i */
        const T ss = cm_fromReal<T>(s);
        CHECK_CUBLAS(culme_gemmStridedBatched<T>(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, m, &one,
                                                    Acur, m, static_cast<long long>(mm), d_X, ldX, strideX, &zero,
                                                    U, m, static_cast<long long>(mn), batchCount));
        CHECK_CUBLAS(culme_gemmStridedBatched<T>(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, n, n, &ss,
                                                    U, m, static_cast<long long>(mn), Bcur, n, static_cast<long long>(nn), &one,
                                                    d_X, ldX, strideX, batchCount));

        /* A_k <- A_k^2, B_k <- B_k^2 */
        CHECK_CUBLAS(culme_gemmStridedBatched<T>(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one,
                                                    Acur, m, static_cast<long long>(mm), Acur, m, static_cast<long long>(mm), &zero,
                                                    Atmp, m, static_cast<long long>(mm), batchCount));
        CHECK_CUBLAS(culme_gemmStridedBatched<T>(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one,
                                                    Bcur, n, static_cast<long long>(nn), Bcur, n, static_cast<long long>(nn), &zero,
                                                    Btmp, n, static_cast<long long>(nn), batchCount));
        T *tmp = Acur;
        Acur = Atmp;
        Atmp = tmp;
        tmp = Bcur;
        Bcur = Btmp;
        Btmp = tmp;

        s = 1.0;
    }
    if (!converged) {
        fprintf(stderr, "culme Error: batched Smith iteration did not converge, spectral radius condition violated in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 2;
    }

    /* X_i = sgn * S_i */
    if (sgn != 1.0) {
        const int ngX = culme_batchGrid(mn * b);
        culme_batchXScaleKernel<T, 2><<<ngX, 256, 0, stream>>>(m, n, d_X, ldX, strideX, nullptr, nullptr, sgn, batchCount);
        CHECK_CUDA(cudaGetLastError());
    }
    return 0;
}

/*-----------------------------------------------------------------------------
 * frontends: parse and validate the arguments, stage the user matrices
 * into the contiguous stacks and run the matching core
 *   GeLyapBatched  -> sign core (lyap mode, single stack, closes with ^H)
 *   GeSylvBatched  -> sign core (two stacks, sgn folded into the B stage)
 *   GeSteinBatched -> Smith core (B_i = op1(A_i)^H staged from A, sgn -1)
 *   GeSylv2Batched -> Smith core (general A and B stacks)
 *-----------------------------------------------------------------------------*/

/* shared argument validation, the strides only matter for batchCount > 1
 * and empty problems skip the check (their matrices are never touched) */
static inline int culme_batchedValidate(const int m, const int n, const int batchCount,
                                           const int ldA, const long long strideA, const int ldB, const long long strideB,
                                           const int ldX, const long long strideX) {
    if (m < 0 || n < 0 || batchCount < 0 || ldA < (m > 1 ? m : 1) || ldB < (n > 1 ? n : 1) || ldX < (m > 1 ? m : 1)) {
        return -1;
    }
    if (batchCount > 1 && m > 0 && n > 0 &&
        (strideA < static_cast<long long>(ldA) * m || strideB < static_cast<long long>(ldB) * n ||
         strideX < static_cast<long long>(ldX) * n)) {
        return -1;
    }
    return 0;
}

template <typename T>
static inline int culme_geLyapBatched(const char transA, const int m, const T *d_A, const int ldA, const long long strideA,
                                         T *d_X, const int ldX, const long long strideX, const int batchCount,
                                         void *d_buffer, void *h_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (culme_batchedValidate(m, m, batchCount, ldA, strideA, ldA, strideA, ldX, strideX) != 0) {
        return -1;
    }
    if (m == 0 || batchCount == 0) {
        return 0;
    }
    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    return culme_signBatchedCore<T>(true, m, m, d_X, ldX, strideX, batchCount,
                                       d_A, ldA, strideA, tA, nullptr, 1, 0, false, 1.0, da, ha);
}

template <typename T>
static inline int culme_geSylvBatched(const char transA, const char transB, const double sgn, const int m, const int n,
                                         const T *d_A, const int ldA, const long long strideA,
                                         const T *d_B, const int ldB, const long long strideB,
                                         T *d_X, const int ldX, const long long strideX, const int batchCount,
                                         void *d_buffer, void *h_buffer) {
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (culme_batchedValidate(m, n, batchCount, ldA, strideA, ldB, strideB, ldX, strideX) != 0) {
        return -1;
    }
    if (m == 0 || n == 0 || batchCount == 0) {
        return 0;
    }
    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    return culme_signBatchedCore<T>(false, m, n, d_X, ldX, strideX, batchCount,
                                       d_A, ldA, strideA, tA, d_B, ldB, strideB, tB, sgn, da, ha);
}

template <typename T>
static inline int culme_geSteinBatched(const char transA, const int m, const T *d_A, const int ldA, const long long strideA,
                                          T *d_X, const int ldX, const long long strideX, const int batchCount,
                                          void *d_buffer, void *h_buffer) {
    bool tA = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    if (culme_batchedValidate(m, m, batchCount, ldA, strideA, ldA, strideA, ldX, strideX) != 0) {
        return -1;
    }
    if (m == 0 || batchCount == 0) {
        return 0;
    }
    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    return culme_smithBatchedCore<T>(m, m, -1.0, d_X, ldX, strideX, batchCount,
                                        d_A, ldA, strideA, tA, nullptr, 1, 0, false, true, da, ha);
}

template <typename T>
static inline int culme_geSylv2Batched(const char transA, const char transB, const double sgn, const int m, const int n,
                                          const T *d_A, const int ldA, const long long strideA,
                                          const T *d_B, const int ldB, const long long strideB,
                                          T *d_X, const int ldX, const long long strideX, const int batchCount,
                                          void *d_buffer, void *h_buffer) {
    bool tA = false;
    bool tB = false;
    CHECK_CULME(culme_parseTrans(transA, &tA));
    CHECK_CULME(culme_parseTrans(transB, &tB));
    if (culme_batchedValidate(m, n, batchCount, ldA, strideA, ldB, strideB, ldX, strideX) != 0) {
        return -1;
    }
    if (m == 0 || n == 0 || batchCount == 0) {
        return 0;
    }
    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    return culme_smithBatchedCore<T>(m, n, sgn, d_X, ldX, strideX, batchCount,
                                        d_A, ldA, strideA, tA, d_B, ldB, strideB, tB, false, da, ha);
}

/*-----------------------------------------------------------------------------
 * C API, one wrapper block stamped over the four precision prefixes
 *-----------------------------------------------------------------------------*/
#define CULME_C_API(P, T)                                                                                              \
    int culme_##P##GeLyapBatchedBufferSize(const int m, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize) {  \
        if (m < 0 || batchCount < 0 || !d_bufferSize || !h_bufferSize) {                                               \
            return -1;                                                                                                 \
        }                                                                                                              \
        return culme_signBatchedBufferSize<T>(true, m, m, batchCount, d_bufferSize, h_bufferSize);                     \
    }                                                                                                                  \
    int culme_##P##GeLyapBatched(const char transA, const int m, const T *d_A, const int ldA, const long long strideA, \
                                 T *d_X, const int ldX, const long long strideX, const int batchCount,                 \
                                 void *d_buffer, void *h_buffer) {                                                     \
        return culme_geLyapBatched<T>(transA, m, d_A, ldA, strideA, d_X, ldX, strideX, batchCount, d_buffer, h_buffer); \
    }                                                                                                                  \
    int culme_##P##GeSylvBatchedBufferSize(const int m, const int n, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize) {  \
        if (m < 0 || n < 0 || batchCount < 0 || !d_bufferSize || !h_bufferSize) {                                      \
            return -1;                                                                                                 \
        }                                                                                                              \
        return culme_signBatchedBufferSize<T>(false, m, n, batchCount, d_bufferSize, h_bufferSize);                    \
    }                                                                                                                  \
    int culme_##P##GeSylvBatched(const char transA, const char transB, const culme_traits<T>::S sgn, const int m, const int n,  \
                                 const T *d_A, const int ldA, const long long strideA,                                 \
                                 const T *d_B, const int ldB, const long long strideB,                                 \
                                 T *d_X, const int ldX, const long long strideX, const int batchCount,                 \
                                 void *d_buffer, void *h_buffer) {                                                     \
        return culme_geSylvBatched<T>(transA, transB, sgn, m, n, d_A, ldA, strideA, d_B, ldB, strideB, d_X, ldX, strideX, batchCount, d_buffer, h_buffer); \
    }                                                                                                                  \
    int culme_##P##GeSteinBatchedBufferSize(const int m, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize) {  \
        if (m < 0 || batchCount < 0 || !d_bufferSize || !h_bufferSize) {                                               \
            return -1;                                                                                                 \
        }                                                                                                              \
        return culme_smithBatchedBufferSize<T>(m, m, batchCount, d_bufferSize, h_bufferSize);                          \
    }                                                                                                                  \
    int culme_##P##GeSteinBatched(const char transA, const int m, const T *d_A, const int ldA, const long long strideA, \
                                  T *d_X, const int ldX, const long long strideX, const int batchCount,                \
                                  void *d_buffer, void *h_buffer) {                                                    \
        return culme_geSteinBatched<T>(transA, m, d_A, ldA, strideA, d_X, ldX, strideX, batchCount, d_buffer, h_buffer); \
    }                                                                                                                  \
    int culme_##P##GeSylv2BatchedBufferSize(const int m, const int n, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize) {  \
        if (m < 0 || n < 0 || batchCount < 0 || !d_bufferSize || !h_bufferSize) {                                      \
            return -1;                                                                                                 \
        }                                                                                                              \
        return culme_smithBatchedBufferSize<T>(m, n, batchCount, d_bufferSize, h_bufferSize);                          \
    }                                                                                                                  \
    int culme_##P##GeSylv2Batched(const char transA, const char transB, const culme_traits<T>::S sgn, const int m, const int n,  \
                                  const T *d_A, const int ldA, const long long strideA,                                \
                                  const T *d_B, const int ldB, const long long strideB,                                \
                                  T *d_X, const int ldX, const long long strideX, const int batchCount,                \
                                  void *d_buffer, void *h_buffer) {                                                    \
        return culme_geSylv2Batched<T>(transA, transB, sgn, m, n, d_A, ldA, strideA, d_B, ldB, strideB, d_X, ldX, strideX, batchCount, d_buffer, h_buffer); \
    }

CULME_INSTANTIATE_API(CULME_C_API)
