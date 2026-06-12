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

#include <cstdint>
#include <cstdio>

#include "checkcuda.h"
#include "culme_graphs.h"
#include "culme_handles.h"
#include "culme_math.h"
#include "culme_traits.h"

/*-----------------------------------------------------------------------------
 * generic level-3 forward/backward substitution core for (quasi-)triangular
 * matrix equations
 *
 * the non-coupled core solves
 *
 *   op(L1) * X * op(R1) + sgn * op(L2) * X * op(R2) = Y
 *
 * where each of the four coefficient slots is either an upper
 * (quasi-)triangular matrix as produced by the (generalized) Schur
 * decomposition or the identity (slot pointer == nullptr), all supported
 * equations except the coupled ones are instances of this form
 *
 * the coupled core solves the generalized coupled Sylvester equation
 *
 *   op(A) * R + sgn1 * L * op(B) = E         (primal)
 *   op(C) * R + sgn2 * L * op(D) = F
 *
 * or its dual counterpart
 *
 *   op(A) * R + op(C) * L = E                (dual, ops include the
 *   sgn1 * R * op(B) + sgn2 * L * op(D) = F   conjugate transpose already)
 *
 * the algorithm partitions the matrices into diagonal blocks not splitting
 * any 2x2 bump of the real Schur form, solves the small block equation with a
 * dedicated kernel (one CUDA block, substitution over the 1x1/2x2 micro
 * blocks in shared memory) and applies the level-3 updates to the remaining
 * right-hand side with cuBLAS gemm
 *-----------------------------------------------------------------------------*/

template <typename T>
struct culme_trslot {
    const T *ptr = nullptr; /* nullptr = identity */
    int ld = 0;
    bool trans = false; /* apply the (conjugate) transpose */
};

/*-----------------------------------------------------------------------------
 * effective matrix entry of a raw shared memory tile
 * the raw tile stores the diagonal block of the matrix as found in global
 * memory, op and the triangular masking (entries below the (sub)diagonal are
 * never referenced) are applied on access, tile == nullptr is the identity
 *-----------------------------------------------------------------------------*/
template <typename T, bool CPLX>
__device__ static inline T culme_effAt(const T *tile, const int ld, const int i, const int j, const bool trans) {
    if (tile == nullptr) {
        return (i == j) ? cm_fromReal<T>(1.0) : cm_fromReal<T>(0.0);
    }
    const int r = trans ? j : i;
    const int c = trans ? i : j;
    const int lowest = CPLX ? r : (r - 1); /* quasi-triangular: subdiagonal entries are valid */
    T v = (c >= lowest) ? tile[r + c * ld] : cm_fromReal<T>(0.0);
    return trans ? cm_conj(v) : v;
}

/*-----------------------------------------------------------------------------
 * solve a tiny dense linear system M * x = b (size <= 8) with Gaussian
 * elimination and partial pivoting, executed by a single thread
 * returns false if a pivot vanishes (the equation is singular)
 *-----------------------------------------------------------------------------*/
template <typename T, int MAXSZ>
__device__ static inline bool culme_microGauss(T *M, T *b, const int sz) {
    typedef typename culme_traits<T>::S S;
    for (int col = 0; col < sz; ++col) {
        /* pivot search */
        int piv = col;
        S pmax = cm_abs1(M[col * MAXSZ + col]);
        for (int r = col + 1; r < sz; ++r) {
            const S v = cm_abs1(M[r * MAXSZ + col]);
            if (v > pmax) {
                pmax = v;
                piv = r;
            }
        }
        if (!(pmax > S(0))) {
            return false;
        }
        if (piv != col) {
            for (int c = col; c < sz; ++c) {
                const T t = M[col * MAXSZ + c];
                M[col * MAXSZ + c] = M[piv * MAXSZ + c];
                M[piv * MAXSZ + c] = t;
            }
            const T t = b[col];
            b[col] = b[piv];
            b[piv] = t;
        }
        /* elimination */
        const T d = M[col * MAXSZ + col];
        for (int r = col + 1; r < sz; ++r) {
            const T f = cm_div(M[r * MAXSZ + col], d);
            for (int c = col + 1; c < sz; ++c) {
                M[r * MAXSZ + c] = cm_sub(M[r * MAXSZ + c], cm_mul(f, M[col * MAXSZ + c]));
            }
            b[r] = cm_sub(b[r], cm_mul(f, b[col]));
        }
    }
    /* back substitution */
    for (int r = sz - 1; r >= 0; --r) {
        T acc = b[r];
        for (int c = r + 1; c < sz; ++c) {
            acc = cm_sub(acc, cm_mul(M[r * MAXSZ + c], b[c]));
        }
        b[r] = cm_div(acc, M[r * MAXSZ + r]);
    }
    return true;
}

/*-----------------------------------------------------------------------------
 * micro block partition of a tile
 * scans the subdiagonals of the present raw tiles and builds the 1x1/2x2
 * micro block starts, executed by a single thread into shared memory
 *-----------------------------------------------------------------------------*/
template <typename T, bool CPLX>
__device__ static inline int culme_microPartition(const T *t1, const T *t2, const int dim, int *starts, int *of) {
    int cnt = 0;
    int i = 0;
    while (i < dim) {
        starts[cnt] = i;
        int sz = 1;
        if (!CPLX && i + 1 < dim) {
            bool bump = false;
            if (t1 != nullptr && cm_abs1(t1[(i + 1) + i * dim]) > 0) {
                bump = true;
            }
            if (t2 != nullptr && cm_abs1(t2[(i + 1) + i * dim]) > 0) {
                bump = true;
            }
            if (bump) {
                sz = 2;
            }
        }
        of[i] = cnt;
        if (sz == 2) {
            of[i + 1] = cnt;
        }
        i += sz;
        ++cnt;
    }
    starts[cnt] = dim;
    return cnt;
}

/*-----------------------------------------------------------------------------
 * diagonal block descriptor of one wavefront entry
 * (k0, l0) is the global offset of the diagonal block pair, mb x nb its size
 *-----------------------------------------------------------------------------*/
struct culme_trBlockDesc {
    int k0;
    int l0;
    int mb;
    int nb;
};

/*-----------------------------------------------------------------------------
 * batched diagonal block kernel of the non-coupled core
 * one CUDA block per wavefront entry (selected via blockIdx.x) solves
 *   op(L1) * X * op(R1) + sgn * op(L2) * X * op(R2) = Y
 * for one diagonal block pair by substitution over the 1x1/2x2 micro blocks,
 * the tiny micro systems (Kronecker form, size <= 4) are solved by thread
 * (0,0), the rank-1-like tile updates run in parallel over all threads
 * the block dimension and the shared memory size are the wavefront maxima,
 * the coefficient pointers are the full matrices (nullptr = identity)
 *-----------------------------------------------------------------------------*/
template <typename T>
__global__ void __launch_bounds__(1024) culme_trDiagKernel(const culme_trBlockDesc *descs,
                                      const T *fL1, const int ldL1, const bool tL1,
                                      const T *fR1, const int ldR1, const bool tR1,
                                      const T *fL2, const int ldL2, const bool tL2,
                                      const T *fR2, const int ldR2, const bool tR2,
                                      const T sgn, T *fX, const int ldX,
                                      const bool rowAsc, const bool colAsc, int *d_info) {
    constexpr bool CPLX = culme_traits<T>::isComplex;

    const culme_trBlockDesc desc = descs[blockIdx.x];
    const int mb = desc.mb;
    const int nb = desc.nb;
    const bool hasL1 = (fL1 != nullptr);
    const bool hasR1 = (fR1 != nullptr);
    const bool hasL2 = (fL2 != nullptr);
    const bool hasR2 = (fR2 != nullptr);
    const T *gL1 = hasL1 ? fL1 + desc.k0 + static_cast<size_t>(desc.k0) * ldL1 : nullptr;
    const T *gR1 = hasR1 ? fR1 + desc.l0 + static_cast<size_t>(desc.l0) * ldR1 : nullptr;
    const T *gL2 = hasL2 ? fL2 + desc.k0 + static_cast<size_t>(desc.k0) * ldL2 : nullptr;
    const T *gR2 = hasR2 ? fR2 + desc.l0 + static_cast<size_t>(desc.l0) * ldR2 : nullptr;
    T *gX = fX + desc.k0 + static_cast<size_t>(desc.l0) * ldX;

    extern __shared__ unsigned char smemRaw[];
    T *smem = reinterpret_cast<T *>(smemRaw);
    size_t pos = 0;
    T *sL1 = hasL1 ? smem + pos : nullptr;
    pos += hasL1 ? static_cast<size_t>(mb) * mb : 0;
    T *sL2 = hasL2 ? smem + pos : nullptr;
    pos += hasL2 ? static_cast<size_t>(mb) * mb : 0;
    T *sR1 = hasR1 ? smem + pos : nullptr;
    pos += hasR1 ? static_cast<size_t>(nb) * nb : 0;
    T *sR2 = hasR2 ? smem + pos : nullptr;
    pos += hasR2 ? static_cast<size_t>(nb) * nb : 0;
    T *sX = smem + pos;
    pos += static_cast<size_t>(mb) * nb;
    int *sInt = reinterpret_cast<int *>(smem + pos);
    int *sRowStart = sInt;            /* mb + 1 */
    int *sColStart = sInt + (mb + 1); /* nb + 1 */
    int *sRowOf = sInt + (mb + nb + 2);
    int *sColOf = sRowOf + mb;
    int *sCnt = sColOf + nb; /* 2 */

    const int i = threadIdx.x;
    const int j = threadIdx.y;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int nth = blockDim.x * blockDim.y;

    /* load the raw tiles */
    for (int idx = tid; idx < mb * mb; idx += nth) {
        const int r = idx % mb;
        const int c = idx / mb;
        if (hasL1) {
            sL1[idx] = gL1[r + static_cast<size_t>(c) * ldL1];
        }
        if (hasL2) {
            sL2[idx] = gL2[r + static_cast<size_t>(c) * ldL2];
        }
    }
    for (int idx = tid; idx < nb * nb; idx += nth) {
        const int r = idx % nb;
        const int c = idx / nb;
        if (hasR1) {
            sR1[idx] = gR1[r + static_cast<size_t>(c) * ldR1];
        }
        if (hasR2) {
            sR2[idx] = gR2[r + static_cast<size_t>(c) * ldR2];
        }
    }
    for (int idx = tid; idx < mb * nb; idx += nth) {
        sX[idx] = gX[(idx % mb) + static_cast<size_t>(idx / mb) * ldX];
    }
    __syncthreads();

    /* micro block partition from the quasi-triangular structure */
    if (tid == 0) {
        sCnt[0] = culme_microPartition<T, CPLX>(sL1, sL2, mb, sRowStart, sRowOf);
        sCnt[1] = culme_microPartition<T, CPLX>(sR1, sR2, nb, sColStart, sColOf);
    }
    __syncthreads();

    const int nrm = sCnt[0];
    const int ncm = sCnt[1];

    /* substitution over the micro blocks in antidiagonal wavefronts within
     * the tile: micro blocks (rr, cc) with rr + cc == s are independent
     * (cross contributions on the same antidiagonal vanish under the
     * triangular masking), their micro systems are solved in parallel by
     * the threads at the block anchors, afterwards every not yet solved
     * position accumulates the contributions of the whole antidiagonal,
     * this reduces the serial step count from nrm * ncm to nrm + ncm - 1 */
    const int myr = (i < mb) ? sRowOf[i] : 0;
    const int myc = (j < nb) ? sColOf[j] : 0;
    const int ri = rowAsc ? myr : (nrm - 1 - myr);
    const int cj = colAsc ? myc : (ncm - 1 - myc);
    const bool inTile = (i < mb && j < nb);
    const bool anchor = inTile && (i == sRowStart[myr]) && (j == sColStart[myc]);

    /* the micro system matrix in Kronecker form
     *   M = op(R1)^T (x) op(L1) + sgn * op(R2)^T (x) op(L2)
     * only depends on the coefficient tiles, so all anchors assemble their
     * system in parallel before the wavefront loop, this removes the
     * assembly from the serial critical path between the barriers (the
     * waiting threads of the tile overlap it instead) */
    T M[16];
    if (anchor) {
        const int p = sRowStart[myr + 1] - i;
        const int q = sColStart[myc + 1] - j;
        for (int jj = 0; jj < q; ++jj) {
            for (int ii = 0; ii < p; ++ii) {
                const int row = jj * p + ii;
                for (int jj2 = 0; jj2 < q; ++jj2) {
                    for (int ii2 = 0; ii2 < p; ++ii2) {
                        const int col = jj2 * p + ii2;
                        const T l1 = culme_effAt<T, CPLX>(sL1, mb, i + ii, i + ii2, tL1);
                        const T r1 = culme_effAt<T, CPLX>(sR1, nb, j + jj2, j + jj, tR1);
                        const T l2 = culme_effAt<T, CPLX>(sL2, mb, i + ii, i + ii2, tL2);
                        const T r2 = culme_effAt<T, CPLX>(sR2, nb, j + jj2, j + jj, tR2);
                        M[row * 4 + col] = cm_add(cm_mul(l1, r1), cm_mul(sgn, cm_mul(l2, r2)));
                    }
                }
            }
        }
    }

    for (int s = 0; s <= nrm + ncm - 2; ++s) {
        if (anchor && ri + cj == s) {
            const int i0 = i;
            const int j0 = j;
            const int p = sRowStart[myr + 1] - i0;
            const int q = sColStart[myc + 1] - j0;
            T b[4];
            const int sz = p * q;
            for (int jj = 0; jj < q; ++jj) {
                for (int ii = 0; ii < p; ++ii) {
                    b[jj * p + ii] = sX[(i0 + ii) + (j0 + jj) * mb];
                }
            }
            if (!culme_microGauss<T, 4>(M, b, sz)) {
                atomicExch(d_info, 1);
            }
            for (int jj = 0; jj < q; ++jj) {
                for (int ii = 0; ii < p; ++ii) {
                    sX[(i0 + ii) + (j0 + jj) * mb] = b[jj * p + ii];
                }
            }
        }
        __syncthreads();

        /* update the not yet solved positions of the tile, the triangular
         * masking zeroes every contribution of blocks with a directional
         * row index > ri or column index > cj, so the wavefront range is
         * clipped to the relevant blocks */
        if (inTile && ri + cj > s) {
            T acc = sX[i + j * mb];
            int rrLo = (s - cj > 0) ? (s - cj) : 0;
            int rrHi = (s < ri) ? s : ri;
            rrHi = (rrHi < nrm - 1) ? rrHi : (nrm - 1);
            for (int rr = rrLo; rr <= rrHi; ++rr) {
                const int cc = s - rr;
                const int r = rowAsc ? rr : (nrm - 1 - rr);
                const int c = colAsc ? cc : (ncm - 1 - cc);
                const int i0 = sRowStart[r];
                const int p = sRowStart[r + 1] - i0;
                const int j0 = sColStart[c];
                const int q = sColStart[c + 1] - j0;
                for (int jj = 0; jj < q; ++jj) {
                    for (int ii = 0; ii < p; ++ii) {
                        const T x = sX[(i0 + ii) + (j0 + jj) * mb];
                        const T l1 = culme_effAt<T, CPLX>(sL1, mb, i, i0 + ii, tL1);
                        const T r1 = culme_effAt<T, CPLX>(sR1, nb, j0 + jj, j, tR1);
                        const T l2 = culme_effAt<T, CPLX>(sL2, mb, i, i0 + ii, tL2);
                        const T r2 = culme_effAt<T, CPLX>(sR2, nb, j0 + jj, j, tR2);
                        acc = cm_sub(acc, cm_mul(cm_mul(l1, x), r1));
                        acc = cm_sub(acc, cm_mul(sgn, cm_mul(cm_mul(l2, x), r2)));
                    }
                }
            }
            sX[i + j * mb] = acc;
        }
        __syncthreads();
    }

    /* write back the solution tile */
    for (int idx = tid; idx < mb * nb; idx += nth) {
        gX[(idx % mb) + static_cast<size_t>(idx / mb) * ldX] = sX[idx];
    }
}

/*-----------------------------------------------------------------------------
 * batched diagonal block kernel of the coupled core, one CUDA block per
 * wavefront entry, see the header comment for the primal and dual forms, the
 * micro systems have size <= 8
 *-----------------------------------------------------------------------------*/
template <typename T>
__global__ void __launch_bounds__(1024) culme_trCplDiagKernel(const culme_trBlockDesc *descs,
                                         const T *fA, const int ldA, const bool tA,
                                         const T *fB, const int ldB, const bool tB,
                                         const T *fC, const int ldC, const bool tC,
                                         const T *fD, const int ldD, const bool tD,
                                         const T sgn1, const T sgn2,
                                         T *fE, const int ldE, T *fF, const int ldF,
                                         const bool dual, const bool rowAsc, const bool colAsc, int *d_info) {
    constexpr bool CPLX = culme_traits<T>::isComplex;

    const culme_trBlockDesc desc = descs[blockIdx.x];
    const int mb = desc.mb;
    const int nb = desc.nb;
    const T *gA = fA + desc.k0 + static_cast<size_t>(desc.k0) * ldA;
    const T *gB = fB + desc.l0 + static_cast<size_t>(desc.l0) * ldB;
    const T *gC = fC + desc.k0 + static_cast<size_t>(desc.k0) * ldC;
    const T *gD = fD + desc.l0 + static_cast<size_t>(desc.l0) * ldD;
    T *gE = fE + desc.k0 + static_cast<size_t>(desc.l0) * ldE;
    T *gF = fF + desc.k0 + static_cast<size_t>(desc.l0) * ldF;

    extern __shared__ unsigned char smemRaw[];
    T *smem = reinterpret_cast<T *>(smemRaw);
    size_t pos = 0;
    T *sA = smem + pos;
    pos += static_cast<size_t>(mb) * mb;
    T *sC = smem + pos;
    pos += static_cast<size_t>(mb) * mb;
    T *sB = smem + pos;
    pos += static_cast<size_t>(nb) * nb;
    T *sD = smem + pos;
    pos += static_cast<size_t>(nb) * nb;
    T *sE = smem + pos;
    pos += static_cast<size_t>(mb) * nb;
    T *sF = smem + pos;
    pos += static_cast<size_t>(mb) * nb;
    int *sInt = reinterpret_cast<int *>(smem + pos);
    int *sRowStart = sInt;
    int *sColStart = sInt + (mb + 1);
    int *sRowOf = sInt + (mb + nb + 2);
    int *sColOf = sRowOf + mb;
    int *sCnt = sColOf + nb;

    const int i = threadIdx.x;
    const int j = threadIdx.y;
    const int tid = threadIdx.x + threadIdx.y * blockDim.x;
    const int nth = blockDim.x * blockDim.y;

    /* load the raw tiles */
    for (int idx = tid; idx < mb * mb; idx += nth) {
        const int r = idx % mb;
        const int c = idx / mb;
        sA[idx] = gA[r + static_cast<size_t>(c) * ldA];
        sC[idx] = gC[r + static_cast<size_t>(c) * ldC];
    }
    for (int idx = tid; idx < nb * nb; idx += nth) {
        const int r = idx % nb;
        const int c = idx / nb;
        sB[idx] = gB[r + static_cast<size_t>(c) * ldB];
        sD[idx] = gD[r + static_cast<size_t>(c) * ldD];
    }
    for (int idx = tid; idx < mb * nb; idx += nth) {
        sE[idx] = gE[(idx % mb) + static_cast<size_t>(idx / mb) * ldE];
        sF[idx] = gF[(idx % mb) + static_cast<size_t>(idx / mb) * ldF];
    }
    __syncthreads();

    if (tid == 0) {
        sCnt[0] = culme_microPartition<T, CPLX>(sA, sC, mb, sRowStart, sRowOf);
        sCnt[1] = culme_microPartition<T, CPLX>(sB, sD, nb, sColStart, sColOf);
    }
    __syncthreads();

    const int nrm = sCnt[0];
    const int ncm = sCnt[1];

    /* substitution in antidiagonal wavefronts within the tile, see the
     * non-coupled kernel; the coupled updates only run along the cross of
     * the solved block (same micro row through B/D, same micro column
     * through A/C), so every position has at most two contributing blocks
     * per wavefront which are addressed directly */
    const int myr = (i < mb) ? sRowOf[i] : 0;
    const int myc = (j < nb) ? sColOf[j] : 0;
    const int ri = rowAsc ? myr : (nrm - 1 - myr);
    const int cj = colAsc ? myc : (ncm - 1 - myc);
    const bool inTile = (i < mb && j < nb);
    const bool anchor = inTile && (i == sRowStart[myr]) && (j == sColStart[myc]);

    for (int s = 0; s <= nrm + ncm - 2; ++s) {
        if (anchor && ri + cj == s) {
            const int i0 = i;
            const int j0 = j;
            const int p = sRowStart[myr + 1] - i0;
            const int q = sColStart[myc + 1] - j0;
            /* build and solve the coupled micro system for [vec r; vec l] */
            T M[64];
            T b[8];
            const int pq = p * q;
            const int sz = 2 * pq;
            const T zero = cm_fromReal<T>(0.0);
            for (int row = 0; row < sz; ++row) {
                for (int col = 0; col < sz; ++col) {
                    M[row * 8 + col] = zero;
                }
            }
            for (int jj = 0; jj < q; ++jj) {
                for (int ii = 0; ii < p; ++ii) {
                    const int e1 = jj * p + ii;
                    const int e2 = pq + e1;
                    b[e1] = sE[(i0 + ii) + (j0 + jj) * mb];
                    b[e2] = sF[(i0 + ii) + (j0 + jj) * mb];
                    for (int jj2 = 0; jj2 < q; ++jj2) {
                        for (int ii2 = 0; ii2 < p; ++ii2) {
                            const int ur = jj2 * p + ii2;      /* unknown r index */
                            const int ul = pq + jj2 * p + ii2; /* unknown l index */
                            const T a = culme_effAt<T, CPLX>(sA, mb, i0 + ii, i0 + ii2, tA);
                            const T bb = culme_effAt<T, CPLX>(sB, nb, j0 + jj2, j0 + jj, tB);
                            const T cM = culme_effAt<T, CPLX>(sC, mb, i0 + ii, i0 + ii2, tC);
                            const T d = culme_effAt<T, CPLX>(sD, nb, j0 + jj2, j0 + jj, tD);
                            if (!dual) {
                                /* eq1: A r + sgn1 l B = e, eq2: C r + sgn2 l D = f */
                                if (jj2 == jj) {
                                    M[e1 * 8 + ur] = cm_add(M[e1 * 8 + ur], a);
                                    M[e2 * 8 + ur] = cm_add(M[e2 * 8 + ur], cM);
                                }
                                if (ii2 == ii) {
                                    M[e1 * 8 + ul] = cm_add(M[e1 * 8 + ul], cm_mul(sgn1, bb));
                                    M[e2 * 8 + ul] = cm_add(M[e2 * 8 + ul], cm_mul(sgn2, d));
                                }
                            } else {
                                /* eq1: A r + C l = e, eq2: sgn1 r B + sgn2 l D = f */
                                if (jj2 == jj) {
                                    M[e1 * 8 + ur] = cm_add(M[e1 * 8 + ur], a);
                                    M[e1 * 8 + ul] = cm_add(M[e1 * 8 + ul], cM);
                                }
                                if (ii2 == ii) {
                                    M[e2 * 8 + ur] = cm_add(M[e2 * 8 + ur], cm_mul(sgn1, bb));
                                    M[e2 * 8 + ul] = cm_add(M[e2 * 8 + ul], cm_mul(sgn2, d));
                                }
                            }
                        }
                    }
                }
            }
            if (!culme_microGauss<T, 8>(M, b, sz)) {
                atomicExch(d_info, 1);
            }
            for (int jj = 0; jj < q; ++jj) {
                for (int ii = 0; ii < p; ++ii) {
                    sE[(i0 + ii) + (j0 + jj) * mb] = b[jj * p + ii];
                    sF[(i0 + ii) + (j0 + jj) * mb] = b[pq + jj * p + ii];
                }
            }
        }
        __syncthreads();

        /* update the not yet solved positions of the tiles */
        if (inTile && ri + cj > s) {
            T accE = sE[i + j * mb];
            T accF = sF[i + j * mb];
            /* contributing block in the own micro column (directional row
             * index s - cj), couples through A/C */
            if (s - cj >= 0 && s - cj < nrm) {
                const int r = rowAsc ? (s - cj) : (nrm - 1 - (s - cj));
                const int i0 = sRowStart[r];
                const int p = sRowStart[r + 1] - i0;
                if (!dual) {
                    for (int ii = 0; ii < p; ++ii) {
                        const T rv = sE[(i0 + ii) + j * mb];
                        accE = cm_sub(accE, cm_mul(culme_effAt<T, CPLX>(sA, mb, i, i0 + ii, tA), rv));
                        accF = cm_sub(accF, cm_mul(culme_effAt<T, CPLX>(sC, mb, i, i0 + ii, tC), rv));
                    }
                } else {
                    for (int ii = 0; ii < p; ++ii) {
                        const T rv = sE[(i0 + ii) + j * mb];
                        const T lv = sF[(i0 + ii) + j * mb];
                        accE = cm_sub(accE, cm_mul(culme_effAt<T, CPLX>(sA, mb, i, i0 + ii, tA), rv));
                        accE = cm_sub(accE, cm_mul(culme_effAt<T, CPLX>(sC, mb, i, i0 + ii, tC), lv));
                    }
                }
            }
            /* contributing block in the own micro row (directional column
             * index s - ri), couples through B/D */
            if (s - ri >= 0 && s - ri < ncm) {
                const int c = colAsc ? (s - ri) : (ncm - 1 - (s - ri));
                const int j0 = sColStart[c];
                const int q = sColStart[c + 1] - j0;
                if (!dual) {
                    for (int jj = 0; jj < q; ++jj) {
                        const T lv = sF[i + (j0 + jj) * mb];
                        accE = cm_sub(accE, cm_mul(sgn1, cm_mul(lv, culme_effAt<T, CPLX>(sB, nb, j0 + jj, j, tB))));
                        accF = cm_sub(accF, cm_mul(sgn2, cm_mul(lv, culme_effAt<T, CPLX>(sD, nb, j0 + jj, j, tD))));
                    }
                } else {
                    for (int jj = 0; jj < q; ++jj) {
                        const T rv = sE[i + (j0 + jj) * mb];
                        const T lv = sF[i + (j0 + jj) * mb];
                        accF = cm_sub(accF, cm_mul(sgn1, cm_mul(rv, culme_effAt<T, CPLX>(sB, nb, j0 + jj, j, tB))));
                        accF = cm_sub(accF, cm_mul(sgn2, cm_mul(lv, culme_effAt<T, CPLX>(sD, nb, j0 + jj, j, tD))));
                    }
                }
            }
            sE[i + j * mb] = accE;
            sF[i + j * mb] = accF;
        }
        __syncthreads();
    }

    for (int idx = tid; idx < mb * nb; idx += nth) {
        gE[(idx % mb) + static_cast<size_t>(idx / mb) * ldE] = sE[idx];
        gF[(idx % mb) + static_cast<size_t>(idx / mb) * ldF] = sF[idx];
    }
}

/*-----------------------------------------------------------------------------
 * host side block partition
 * copies the subdiagonals of the present coefficient matrices to the host and
 * builds the diagonal block starts so that no 2x2 bump of the real Schur form
 * is split, for complex types the partition is uniform
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_trPartition(const T *m1, const int ld1, const T *m2, const int ld2, const int dim, const int nb,
                                       T *hStaging, unsigned char *hBump, int *hStarts, int *nblocks, cudaStream_t stream) {
    constexpr bool CPLX = culme_traits<T>::isComplex;

    for (int i = 0; i < dim - 1; ++i) {
        hBump[i] = 0;
    }
    if (!CPLX && dim > 1) {
        const T *mats[2] = {m1, m2};
        const int lds[2] = {ld1, ld2};
        for (int s = 0; s < 2; ++s) {
            if (mats[s] == nullptr) {
                continue;
            }
            CHECK_CUDA(cudaMemcpy2DAsync(hStaging, sizeof(T), mats[s] + 1, (static_cast<size_t>(lds[s]) + 1) * sizeof(T), sizeof(T), dim - 1, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            for (int i = 0; i < dim - 1; ++i) {
                if (cm_abs1(hStaging[i]) > 0) {
                    hBump[i] = 1;
                }
            }
        }
    }

    int cnt = 0;
    int s = 0;
    while (s < dim) {
        hStarts[cnt++] = s;
        int e = s + nb;
        if (e < dim && hBump[e - 1]) {
            e -= 1; /* do not split a 2x2 bump, nb >= 2 keeps the block non-empty */
        }
        if (e > dim) {
            e = dim;
        }
        s = e;
    }
    hStarts[cnt] = dim;
    *nblocks = cnt;
    return 0;
}

/*-----------------------------------------------------------------------------
 * host buffer layout helpers
 *-----------------------------------------------------------------------------*/
static inline void *culme_ptrAlign(void *p) {
    return reinterpret_cast<void *>((reinterpret_cast<uintptr_t>(p) + 255) & ~static_cast<uintptr_t>(255));
}

/*-----------------------------------------------------------------------------
 * upper bound of the number of diagonal blocks of one dimension, the bump
 * handling can shrink a block from nb to nb - 1 rows
 *-----------------------------------------------------------------------------*/
static inline size_t culme_trMaxBlocks(const int dim, const int nb) {
    const int eff = (nb > 1) ? (nb - 1) : 1;
    return (static_cast<size_t>(dim) + eff - 1) / eff + 1;
}

/*-----------------------------------------------------------------------------
 * grouped batched gemm of one disjoint update family
 * the wavefront updates of one family target disjoint regions, so they can
 * run concurrently in a single grouped batched gemm (variable shapes, one
 * group of size 1 per problem), all staging arrays live in the host
 * workspace
 * CULME_TRZCAP bounds the number of two-sided prestage buffers (Z/W) held
 * in the device workspace at the same time and thereby the batch width of
 * one two-sided update chunk
 *-----------------------------------------------------------------------------*/
constexpr int CULME_TRZCAP = 32;

static inline int culme_trPrestageCap(const int m, const int n, const int nb) {
    const size_t mk = culme_trMaxBlocks(m, nb);
    const size_t nl = culme_trMaxBlocks(n, nb);
    const size_t mn = (mk < nl) ? mk : nl;
    return (mn < CULME_TRZCAP) ? static_cast<int>(mn) : CULME_TRZCAP;
}

/*-----------------------------------------------------------------------------
 * grouped batched gemm kernel for the complex types
 * cublasGemmGroupedBatchedEx only supports the real types, so the complex
 * update families fall back to one tiny gemm kernel per problem otherwise,
 * this kernel processes all problems of one family in a single launch
 * the problems are tall-skinny or short-wide with k <= 32 (the diagonal
 * block size), one 16x16 thread block computes one 16x16 tile of C,
 * gridDim.y selects the problem, gridDim.x the linear tile index
 *-----------------------------------------------------------------------------*/
template <typename T>
struct culme_gemmProb {
    const T *A;
    const T *B;
    T *C;
    int transa; /* cublasOperation_t values */
    int transb;
    int m, n, k;
    int lda, ldb, ldc;
    T alpha;
    T beta;
};

template <typename T>
__device__ static inline T culme_gemmOpAt(const T *M, const int ld, const int r, const int c, const int op) {
    if (op == static_cast<int>(CUBLAS_OP_N)) {
        return M[r + static_cast<size_t>(c) * ld];
    }
    const T v = M[c + static_cast<size_t>(r) * ld];
    return (op == static_cast<int>(CUBLAS_OP_C)) ? cm_conj(v) : v;
}

template <typename T>
__global__ void __launch_bounds__(256) culme_gemmBatchKernel(const culme_gemmProb<T> *probs) {
    constexpr int TM = 16;
    constexpr int TN = 16;
    constexpr int KMAX = 32;

    const culme_gemmProb<T> p = probs[blockIdx.y];
    const int tilesM = (p.m + TM - 1) / TM;
    const int tilesN = (p.n + TN - 1) / TN;
    if (blockIdx.x >= static_cast<unsigned>(tilesM * tilesN)) {
        return;
    }
    const int r0 = static_cast<int>(blockIdx.x % tilesM) * TM;
    const int c0 = static_cast<int>(blockIdx.x / tilesM) * TN;

    __shared__ T As[KMAX][TM + 1];
    __shared__ T Bs[KMAX][TN + 1];

    const int ii = threadIdx.x;
    const int jj = threadIdx.y;
    const int tid = ii + jj * TM;
    const T zero = cm_fromReal<T>(0.0);

    /* stage op(A)[r0..r0+TM, 0..k] and op(B)[0..k, c0..c0+TN] */
    for (int idx = tid; idx < p.k * TM; idx += TM * TN) {
        const int kk = idx / TM;
        const int r = r0 + (idx % TM);
        As[kk][idx % TM] = (r < p.m) ? culme_gemmOpAt(p.A, p.lda, r, kk, p.transa) : zero;
    }
    for (int idx = tid; idx < p.k * TN; idx += TM * TN) {
        const int kk = idx / TN;
        const int c = c0 + (idx % TN);
        Bs[kk][idx % TN] = (c < p.n) ? culme_gemmOpAt(p.B, p.ldb, kk, c, p.transb) : zero;
    }
    __syncthreads();

    const int r = r0 + ii;
    const int c = c0 + jj;
    if (r < p.m && c < p.n) {
        T acc = zero;
        for (int kk = 0; kk < p.k; ++kk) {
            acc = cm_add(acc, cm_mul(As[kk][ii], Bs[kk][jj]));
        }
        T *Cp = p.C + r + static_cast<size_t>(c) * p.ldc;
        const T av = cm_mul(p.alpha, acc);
        /* beta == 0 must not read C (the prestage targets hold stale data) */
        *Cp = (cm_abs1(p.beta) > 0) ? cm_add(av, cm_mul(p.beta, *Cp)) : av;
    }
}

template <typename T>
struct culme_gemmBatch {
    cublasOperation_t *transa = nullptr;
    cublasOperation_t *transb = nullptr;
    int *m = nullptr;
    int *n = nullptr;
    int *k = nullptr;
    int *lda = nullptr;
    int *ldb = nullptr;
    int *ldc = nullptr;
    int *gsize = nullptr;
    T *alpha = nullptr;
    T *beta = nullptr;
    const void **A = nullptr; /* host staging of the A/B/C pointer arrays ... */
    const void **B = nullptr;
    void **C = nullptr;
    const void **dPtrs = nullptr; /* ... uploaded here, the grouped batched
                                   * gemm dereferences them on the device */
    culme_gemmProb<T> *hProbs = nullptr; /* packed problems of the complex
                                             * batched kernel ... */
    culme_gemmProb<T> *dProbs = nullptr; /* ... and their device mirror */
    int cap = 0;
    int cnt = 0;

    /* graph capture support: COLLECT appends the flush slice (pointer
     * arrays of the grouped call or packed problems of the complex kernel)
     * to a host arena without touching the GPU, GRAPH consumes the same
     * slices from the uploaded device arena so that the captured graph
     * never reads host memory at replay time, RUN is the regular path */
    enum mode_t { RUN = 0,
                  COLLECT = 1,
                  GRAPH = 2 };
    int mode = RUN;
    unsigned char *arenaHost = nullptr;
    const unsigned char *arenaDev = nullptr;
    size_t cursor = 0; /* slice position in bytes, identical traversal in
                        * the COLLECT and GRAPH passes keeps it in sync */

    /* arena slice bytes of one flush of cnt problems, 16-byte aligned */
    static size_t sliceBytes(const size_t cnt) {
        const size_t s = culme_traits<T>::isComplex ? cnt * sizeof(culme_gemmProb<T>) : 3 * cnt * sizeof(void *);
        return (s + 15) & ~static_cast<size_t>(15);
    }

    /* host workspace bytes of the staging arrays for cap problems */
    static size_t bytes(const size_t cap) {
        size_t s = 0;
        s += culme_alignup(2 * cap * sizeof(cublasOperation_t));
        s += culme_alignup(7 * cap * sizeof(int));
        s += culme_alignup(2 * cap * sizeof(T));
        s += culme_alignup(3 * cap * sizeof(void *));
        s += culme_alignup(cap * sizeof(culme_gemmProb<T>));
        return s;
    }

    /* device workspace bytes of the pointer arrays and packed problems */
    static size_t dbytes(const size_t cap) {
        return culme_alignup(3 * cap * sizeof(void *)) + culme_alignup(cap * sizeof(culme_gemmProb<T>));
    }

    /* carve the staging arrays out of the host and device workspaces,
     * returns the first host byte past the carve-out, the device carve-out
     * occupies dbytes(capacity) */
    void *init(void *h, void *d, const int capacity) {
        cap = capacity;
        cnt = 0;
        transa = reinterpret_cast<cublasOperation_t *>(h);
        transb = transa + cap;
        m = reinterpret_cast<int *>(culme_ptrAlign(transb + cap));
        n = m + cap;
        k = n + cap;
        lda = k + cap;
        ldb = lda + cap;
        ldc = ldb + cap;
        gsize = ldc + cap;
        alpha = reinterpret_cast<T *>(culme_ptrAlign(gsize + cap));
        beta = alpha + cap;
        A = reinterpret_cast<const void **>(culme_ptrAlign(beta + cap));
        B = A + cap;
        C = const_cast<void **>(B + cap);
        hProbs = reinterpret_cast<culme_gemmProb<T> *>(culme_ptrAlign(C + cap));
        dPtrs = reinterpret_cast<const void **>(d);
        dProbs = reinterpret_cast<culme_gemmProb<T> *>(static_cast<unsigned char *>(d) + culme_alignup(3 * cap * sizeof(void *)));
        return culme_ptrAlign(hProbs + cap);
    }

    /* pack the staged problems for the complex batched kernel, returns the
     * largest tile count of one problem (the gridDim.x of the launch) */
    int pack(culme_gemmProb<T> *out) const {
        int maxTiles = 0;
        for (int i = 0; i < cnt; ++i) {
            culme_gemmProb<T> p;
            p.A = reinterpret_cast<const T *>(A[i]);
            p.B = reinterpret_cast<const T *>(B[i]);
            p.C = reinterpret_cast<T *>(C[i]);
            p.transa = static_cast<int>(transa[i]);
            p.transb = static_cast<int>(transb[i]);
            p.m = m[i];
            p.n = n[i];
            p.k = k[i];
            p.lda = lda[i];
            p.ldb = ldb[i];
            p.ldc = ldc[i];
            p.alpha = alpha[i];
            p.beta = beta[i];
            out[i] = p;
            const int tiles = ((m[i] + 15) / 16) * ((n[i] + 15) / 16);
            maxTiles = (tiles > maxTiles) ? tiles : maxTiles;
        }
        return maxTiles;
    }

    void add(const cublasOperation_t ta, const cublasOperation_t tb, const int mm, const int nn, const int kk,
             const T al, const T *Ap, const int ldA, const T *Bp, const int ldB, const T be, T *Cp, const int ldC) {
        transa[cnt] = ta;
        transb[cnt] = tb;
        m[cnt] = mm;
        n[cnt] = nn;
        k[cnt] = kk;
        alpha[cnt] = al;
        A[cnt] = Ap;
        lda[cnt] = ldA;
        B[cnt] = Bp;
        ldb[cnt] = ldB;
        beta[cnt] = be;
        C[cnt] = Cp;
        ldc[cnt] = ldC;
        gsize[cnt] = 1;
        ++cnt;
    }
};

/*-----------------------------------------------------------------------------
 * issue the collected problems
 * real types use cublasGemmGroupedBatchedEx when available (cuBLAS >= 12.5)
 * with a permanent per-type fallback to the per-problem gemm loop, the
 * complex types are not supported by the grouped call and use the
 * culme_gemmBatchKernel instead
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline cublasStatus_t culme_gemmBatchFlush(cublasHandle_t cublasH, cudaStream_t stream, culme_gemmBatch<T> &b) {
    using TR = culme_traits<T>;
    typedef culme_gemmBatch<T> BT;
    if (b.cnt == 0) {
        return CUBLAS_STATUS_SUCCESS;
    }
    const size_t slice = BT::sliceBytes(b.cnt);

    if (b.mode == BT::COLLECT) {
        /* record the flush slice for the device arena, no GPU work */
        if (TR::isComplex) {
            b.pack(reinterpret_cast<culme_gemmProb<T> *>(b.arenaHost + b.cursor));
        } else {
            const void **dst = reinterpret_cast<const void **>(b.arenaHost + b.cursor);
            for (int i = 0; i < b.cnt; ++i) {
                dst[i] = b.A[i];
                dst[b.cnt + i] = b.B[i];
                dst[2 * static_cast<size_t>(b.cnt) + i] = b.C[i];
            }
        }
        b.cursor += slice;
        b.cnt = 0;
        return CUBLAS_STATUS_SUCCESS;
    }

    if (TR::isComplex && b.cnt > 1) {
        /* all problems of the family in one launch */
        const culme_gemmProb<T> *probs = nullptr;
        int maxTiles = 0;
        if (b.mode == BT::GRAPH) {
            /* the packed problems were uploaded before the capture */
            probs = reinterpret_cast<const culme_gemmProb<T> *>(b.arenaDev + b.cursor);
            for (int i = 0; i < b.cnt; ++i) {
                const int tiles = ((b.m[i] + 15) / 16) * ((b.n[i] + 15) / 16);
                maxTiles = (tiles > maxTiles) ? tiles : maxTiles;
            }
        } else {
            maxTiles = b.pack(b.hProbs);
            if (cudaMemcpyAsync(b.dProbs, b.hProbs, static_cast<size_t>(b.cnt) * sizeof(culme_gemmProb<T>), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return CUBLAS_STATUS_INTERNAL_ERROR;
            }
            probs = b.dProbs;
        }
        const dim3 grid(maxTiles, b.cnt);
        const dim3 block(16, 16);
        culme_gemmBatchKernel<T><<<grid, block, 0, stream>>>(probs);
        if (cudaGetLastError() != cudaSuccess) {
            return CUBLAS_STATUS_EXECUTION_FAILED;
        }
        if (b.mode == BT::GRAPH) {
            b.cursor += slice;
        }
        b.cnt = 0;
        return CUBLAS_STATUS_SUCCESS;
    }

#if CUBLAS_VER_MAJOR > 12 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 5)
    static bool grouped = true;
    if (!TR::isComplex && grouped && b.cnt > 1) {
        const void **dA = nullptr;
        if (b.mode == BT::GRAPH) {
            /* the slice was uploaded before the capture, stride cnt */
            dA = reinterpret_cast<const void **>(const_cast<unsigned char *>(b.arenaDev) + b.cursor);
        } else {
            /* upload the host staging, stride cap, one copy covers A/B/C */
            if (cudaMemcpyAsync(b.dPtrs, b.A, 3 * static_cast<size_t>(b.cap) * sizeof(void *), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                return CUBLAS_STATUS_INTERNAL_ERROR;
            }
            dA = b.dPtrs;
        }
        const size_t stride = (b.mode == BT::GRAPH) ? static_cast<size_t>(b.cnt) : static_cast<size_t>(b.cap);
        const cublasStatus_t st = cublasGemmGroupedBatchedEx(cublasH, b.transa, b.transb, b.m, b.n, b.k,
                                                             b.alpha, dA, TR::dataType, b.lda,
                                                             dA + stride, TR::dataType, b.ldb,
                                                             b.beta, const_cast<void **>(dA + 2 * stride), TR::dataType, b.ldc,
                                                             b.cnt, b.gsize, TR::computeType);
        if (st == CUBLAS_STATUS_SUCCESS) {
            if (b.mode == BT::GRAPH) {
                b.cursor += slice;
            }
            b.cnt = 0;
            return st;
        }
        if (st != CUBLAS_STATUS_NOT_SUPPORTED) {
            return st;
        }
        grouped = false; /* fall through to the per-problem loop */
    }
#endif
    if (b.mode == BT::GRAPH) {
        /* keep the slice cursor in sync with the COLLECT pass */
        b.cursor += slice;
    }
    for (int i = 0; i < b.cnt; ++i) {
        const cublasStatus_t st = TR::cublasXgemm(cublasH, b.transa[i], b.transb[i], b.m[i], b.n[i], b.k[i],
                                                  &b.alpha[i], reinterpret_cast<const T *>(b.A[i]), b.lda[i],
                                                  reinterpret_cast<const T *>(b.B[i]), b.ldb[i], &b.beta[i],
                                                  reinterpret_cast<T *>(b.C[i]), b.ldc[i]);
        if (st != CUBLAS_STATUS_SUCCESS) {
            return st;
        }
    }
    b.cnt = 0;
    return CUBLAS_STATUS_SUCCESS;
}

/*-----------------------------------------------------------------------------
 * opt-in CUDA graph path of the substitution phase (M4)
 * replays a cached executable when the full configuration (key) matches,
 * otherwise runs the phase callback in the COLLECT mode to record the
 * grouped gemm pointer arrays, uploads them together with the wavefront
 * descriptors into a cache-owned device arena (the captured graph must not
 * read host or reusable workspace memory at replay time), captures the
 * phase, and either updates a cached executable of the same structure
 * (cudaGraphExecUpdate, new pointers) or instantiates a new one
 * sets *handled = 0 and returns 0 if the caller should fall back to the
 * regular eager path (capture unsupported or failed, no graph support)
 *-----------------------------------------------------------------------------*/
template <typename T, typename PhaseFn>
static inline int culme_trGraphRun(const uint64_t key, const uint64_t structKey, cudaStream_t stream,
                                      const culme_trBlockDesc *hDescs, const size_t nDescs,
                                      culme_gemmBatch<T> &batch, int *dInfo, PhaseFn phase, int *handled) {
    typedef culme_gemmBatch<T> BT;
    culme_graphCache_t &gc = culme_graphCacheRef();
    *handled = 0;

    /* replay a cached executable */
    culme_graphEntry *hit = gc.find(key);
    if (hit != nullptr) {
        CHECK_CUDA(cudaGraphLaunch(hit->exec, stream));
        *handled = 1;
        return 0;
    }

    /* collect the flush slices of the whole solve (no GPU work), at most 6
     * problems per diagonal block bound both cores */
    batch.arenaHost = gc.hostArena(nDescs * 6 * BT::sliceBytes(1) + 4096);
    if (batch.arenaHost == nullptr) {
        return 0;
    }
    CHECK_CULME(phase(BT::COLLECT, hDescs));
    const size_t sliceTotal = batch.cursor;

    /* device arena owned by the cache entry: descriptors + flush slices */
    const size_t descBytes = culme_alignup(nDescs * sizeof(culme_trBlockDesc));
    const size_t arenaBytes = descBytes + sliceTotal;
    void *arena = nullptr;
    if (cudaMalloc(&arena, arenaBytes) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }

    int rc = 0;
    cudaGraph_t graph = nullptr;
    do {
        if (cudaMemcpyAsync(arena, hDescs, nDescs * sizeof(culme_trBlockDesc), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            rc = 1;
            break;
        }
        if (sliceTotal > 0 && cudaMemcpyAsync(static_cast<char *>(arena) + descBytes, gc.hArena, sliceTotal, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            rc = 1;
            break;
        }
        batch.arenaDev = reinterpret_cast<const unsigned char *>(static_cast<char *>(arena) + descBytes);
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            rc = 1;
            break;
        }
        int prc = (cudaMemsetAsync(dInfo, 0, sizeof(int), stream) == cudaSuccess) ? 0 : 1;
        if (prc == 0) {
            prc = phase(BT::GRAPH, reinterpret_cast<const culme_trBlockDesc *>(arena));
        }
        const cudaError_t endSt = cudaStreamEndCapture(stream, &graph);
        if (prc != 0 || endSt != cudaSuccess || graph == nullptr) {
            rc = 1;
            break;
        }
    } while (false);
    if (rc != 0) {
        cudaGetLastError();
        if (graph != nullptr) {
            cudaGraphDestroy(graph);
        }
        cudaFree(arena);
        return 0;
    }

    /* same structure with new pointers: update the cached executable in
     * place instead of paying a new instantiation */
    culme_graphEntry *se = gc.findStruct(structKey);
    if (se != nullptr) {
        cudaGraphExecUpdateResultInfo upInfo = {};
        if (cudaGraphExecUpdate(se->exec, graph, &upInfo) == cudaSuccess) {
            cudaGraphDestroy(graph);
            cudaFree(se->dArena);
            se->dArena = arena;
            se->dArenaBytes = arenaBytes;
            se->key = key;
            CHECK_CUDA(cudaGraphLaunch(se->exec, stream));
            *handled = 1;
            return 0;
        }
        cudaGetLastError();
    }

    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) {
        cudaGetLastError();
        cudaGraphDestroy(graph);
        cudaFree(arena);
        return 0;
    }
    cudaGraphDestroy(graph);
    culme_graphEntry *slot = gc.lru();
    slot->key = key;
    slot->structKey = structKey;
    slot->exec = exec;
    slot->dArena = arena;
    slot->dArenaBytes = arenaBytes;
    slot->tick = ++gc.tick;
    CHECK_CUDA(cudaGraphLaunch(exec, stream));
    *handled = 1;
    return 0;
}

/*-----------------------------------------------------------------------------
 * batch capacity of one grouped gemm call: the widest wavefront contributes
 * up to two problems per diagonal block (coupled core / combined prestages)
 *-----------------------------------------------------------------------------*/
static inline size_t culme_trBatchCap(const int m, const int n, const int nb) {
    const size_t mk = culme_trMaxBlocks(m, nb);
    const size_t nl = culme_trMaxBlocks(n, nb);
    return 2 * ((mk < nl) ? mk : nl) + 2;
}

/*-----------------------------------------------------------------------------
 * workspace map of the triangular engine: prestage buffers of the two-sided
 * updates, grouped gemm pointer staging, wavefront descriptors and the info
 * word on the device, block partition and staging mirrors on the host, the
 * sizes only depend on the dimensions and the (coupled) block size
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline void culme_trBufferSizes(const int m, const int n, const bool coupled, size_t *d_bufferSize, size_t *h_bufferSize) {
    const int NB = coupled ? culme_traits<T>::NBcpl : culme_traits<T>::NBtri;
    const size_t maxDescs = culme_trMaxBlocks(m, NB) * culme_trMaxBlocks(n, NB);
    const size_t zcap = culme_trPrestageCap(m, n, NB);
    size_t d = 0;
    if (!coupled) {
        d += culme_alignup(zcap * static_cast<size_t>(m) * NB * sizeof(T)); /* Z prestage buffers */
        d += culme_alignup(zcap * static_cast<size_t>(NB) * NB * sizeof(T)); /* W prestage buffers */
    }
    d += culme_gemmBatch<T>::dbytes(culme_trBatchCap(m, n, NB)); /* grouped gemm pointer arrays */
    d += culme_alignup(maxDescs * sizeof(culme_trBlockDesc)); /* wavefront descriptors */
    d += 256; /* d_info */
    *d_bufferSize = d;

    const int mx = (m > n) ? m : n;
    size_t h = 0;
    h += culme_alignup(static_cast<size_t>(mx) * sizeof(T));         /* subdiagonal staging */
    h += culme_alignup(static_cast<size_t>(m + n) + 2);              /* bump flags */
    h += culme_alignup(static_cast<size_t>(m + n + 8) * sizeof(int)); /* block starts */
    h += culme_alignup(maxDescs * sizeof(culme_trBlockDesc));     /* wavefront descriptor staging */
    h += culme_gemmBatch<T>::bytes(culme_trBatchCap(m, n, NB));   /* grouped gemm staging */
    h += 256;                                                           /* info staging */
    *h_bufferSize = h;
}

/*-----------------------------------------------------------------------------
 * wavefront ordering of the diagonal block pairs of one block range
 * blocks on the same antidiagonal w = kk + ll of the normalized processing
 * coordinates are mutually independent because all updates of the previous
 * wavefronts have been applied eagerly, the descriptors are stored
 * contiguously per wavefront so that one batched kernel launch per wavefront
 * consumes one segment, returns the number of descriptors written
 *-----------------------------------------------------------------------------*/
static inline int culme_trBuildWavefrontRange(const int kb0, const int kb1, const int lb0, const int lb1,
                                                 const bool rowAsc, const bool colAsc,
                                                 const int *hRowStarts, const int *hColStarts,
                                                 culme_trBlockDesc *hDescs) {
    const int KK = kb1 - kb0;
    const int LL = lb1 - lb0;
    int idx = 0;
    for (int w = 0; w <= KK + LL - 2; ++w) {
        const int kkLo = (w - (LL - 1) > 0) ? (w - (LL - 1)) : 0;
        const int kkHi = (w < KK - 1) ? w : (KK - 1);
        for (int kk = kkLo; kk <= kkHi; ++kk) {
            const int ll = w - kk;
            const int k = kb0 + (rowAsc ? kk : (KK - 1 - kk));
            const int l = lb0 + (colAsc ? ll : (LL - 1 - ll));
            culme_trBlockDesc &d = hDescs[idx++];
            d.k0 = hRowStarts[k];
            d.mb = hRowStarts[k + 1] - d.k0;
            d.l0 = hColStarts[l];
            d.nb = hColStarts[l + 1] - d.l0;
        }
    }
    return idx;
}

/*-----------------------------------------------------------------------------
 * recursive blocking threshold (M5)
 * block ranges whose larger dimension exceeds the threshold are split at a
 * block boundary near the middle, the halves are solved in dependency order
 * and the cross updates run as few large gemms, ranges below the threshold
 * are solved by the wavefront core
 * the threshold trades the cross-gemm gain against the extra wavefront
 * kernel launches of the leaves (4096 measured best against 1024/2048)
 *-----------------------------------------------------------------------------*/
/* default 4096, see culme_tuning() for the runtime override */

/*-----------------------------------------------------------------------------
 * cublas op helper
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline cublasOperation_t culme_opOf(const bool trans) {
    if (!trans) {
        return CUBLAS_OP_N;
    }
    return culme_traits<T>::isComplex ? CUBLAS_OP_C : CUBLAS_OP_T;
}

/*-----------------------------------------------------------------------------
 * submatrix pointer of op(M)[r0:, c0:] given the raw matrix M
 * for the transposed op the raw source block is M[c0:, r0:] and the gemm op
 * flag performs the transposition
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline const T *culme_subPtr(const T *M, const int ld, const bool trans, const int r0, const int c0) {
    if (!trans) {
        return M + r0 + static_cast<size_t>(c0) * ld;
    }
    return M + c0 + static_cast<size_t>(r0) * ld;
}

/*-----------------------------------------------------------------------------
 * host driver of the non-coupled core
 * loops over the diagonal blocks in dependency order, solves each diagonal
 * block with the kernel and applies the level-3 updates with gemm
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_trSolveDriver(const int m, const int n,
                                         const culme_trslot<T> L1, const culme_trslot<T> R1,
                                         const culme_trslot<T> L2, const culme_trslot<T> R2,
                                         const T sgn, T *X, const int ldX, void *d_buffer, void *h_buffer) {
    using TR = culme_traits<T>;
    const int NB = TR::NBtri;

    if (m == 0 || n == 0) {
        return 0;
    }

    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));
    cudaStream_t stream = culme_getStream();

    /* device buffer layout */
    const size_t maxDescs = culme_trMaxBlocks(m, NB) * culme_trMaxBlocks(n, NB);
    const int zcap = culme_trPrestageCap(m, n, NB);
    const size_t zstride = static_cast<size_t>(m) * NB;
    const size_t wstride = static_cast<size_t>(NB) * NB;
    const int bcap = static_cast<int>(culme_trBatchCap(m, n, NB));
    T *dZ = reinterpret_cast<T *>(d_buffer);
    T *dW = reinterpret_cast<T *>(culme_ptrAlign(dZ + zcap * zstride));
    void *dPtrs = culme_ptrAlign(dW + zcap * wstride);
    culme_trBlockDesc *dDescs = reinterpret_cast<culme_trBlockDesc *>(static_cast<unsigned char *>(dPtrs) + culme_gemmBatch<T>::dbytes(bcap));
    int *dInfo = reinterpret_cast<int *>(culme_ptrAlign(dDescs + maxDescs));

    /* host buffer layout */
    const int mx = (m > n) ? m : n;
    T *hStaging = reinterpret_cast<T *>(h_buffer);
    unsigned char *hBump = reinterpret_cast<unsigned char *>(culme_ptrAlign(hStaging + mx));
    int *hRowStarts = reinterpret_cast<int *>(culme_ptrAlign(hBump + m + n + 2));
    int *hColStarts = hRowStarts + m + 4;
    culme_trBlockDesc *hDescs = reinterpret_cast<culme_trBlockDesc *>(culme_ptrAlign(hColStarts + n + 4));
    culme_gemmBatch<T> batch;
    void *hPastBatch = batch.init(culme_ptrAlign(hDescs + maxDescs), dPtrs, bcap);
    int *hInfo = reinterpret_cast<int *>(hPastBatch);

    /* block partitions, the row structure follows the left and the column
     * structure the right coefficient slots */
    int K = 0;
    int L = 0;
    CHECK_CULME(culme_trPartition<T>(L1.ptr, L1.ld, L2.ptr, L2.ld, m, NB, hStaging, hBump, hRowStarts, &K, stream));
    CHECK_CULME(culme_trPartition<T>(R1.ptr, R1.ld, R2.ptr, R2.ld, n, NB, hStaging, hBump, hColStarts, &L, stream));

    /* processing directions */
    const bool rowAsc = (L1.ptr != nullptr) ? L1.trans : L2.trans;
    const bool colAsc = (R1.ptr != nullptr) ? !R1.trans : !R2.trans;

    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);

    typedef culme_gemmBatch<T> BT;

    /* recursive blocking (M5): ranges above the threshold split the larger
     * dimension at a block boundary near the middle, 0 = leaf, 1 = row
     * split, 2 = column split, *mid receives the splitting block index */
    auto splitOf = [&](const int kb0, const int kb1, const int lb0, const int lb1, int *mid) -> int {
        const int rows = hRowStarts[kb1] - hRowStarts[kb0];
        const int cols = hColStarts[lb1] - hColStarts[lb0];
        if (rows >= cols && rows > culme_tuning().trRecTh && kb1 - kb0 > 1) {
            const int half = hRowStarts[kb0] + rows / 2;
            int kbM = kb0 + 1;
            while (kbM < kb1 - 1 && hRowStarts[kbM] < half) {
                ++kbM;
            }
            *mid = kbM;
            return 1;
        }
        if (cols > rows && cols > culme_tuning().trRecTh && lb1 - lb0 > 1) {
            const int half = hColStarts[lb0] + cols / 2;
            int lbM = lb0 + 1;
            while (lbM < lb1 - 1 && hColStarts[lbM] < half) {
                ++lbM;
            }
            *mid = lbM;
            return 2;
        }
        return 0;
    };

    /* wavefront descriptors in leaf execution order */
    {
        int doff = 0;
        auto build = [&](auto &&self, const int kb0, const int kb1, const int lb0, const int lb1) -> void {
            int mid = 0;
            const int sp = splitOf(kb0, kb1, lb0, lb1, &mid);
            if (sp == 0) {
                doff += culme_trBuildWavefrontRange(kb0, kb1, lb0, lb1, rowAsc, colAsc, hRowStarts, hColStarts, hDescs + doff);
            } else if (sp == 1) {
                self(self, rowAsc ? kb0 : mid, rowAsc ? mid : kb1, lb0, lb1);
                self(self, rowAsc ? mid : kb0, rowAsc ? kb1 : mid, lb0, lb1);
            } else {
                self(self, kb0, kb1, colAsc ? lb0 : mid, colAsc ? mid : lb1);
                self(self, kb0, kb1, colAsc ? mid : lb0, colAsc ? lb1 : mid);
            }
        };
        build(build, 0, K, 0, L);
    }

    /* substitution phase: recursive blocking down to the wavefront leaves,
     * bmode selects the regular run, the collect pass (records the grouped
     * gemm slices, no GPU work) or the graph capture pass (consumes the
     * uploaded device arena), the traversal is identical in all modes */
    auto phase = [&](const int bmode, const culme_trBlockDesc *dDescUse) -> int {
        batch.mode = bmode;
        batch.cursor = 0;
        batch.cnt = 0;
        int doff = 0;

        /* wavefront substitution over one leaf range, the level-3 updates
         * are clipped to the leaf, everything outside is handled by the
         * cross updates of the recursion */
        auto leaf = [&](const int kb0, const int kb1, const int lb0, const int lb1) -> int {
            const int KK = kb1 - kb0;
            const int LL = lb1 - lb0;
            const int rLo = hRowStarts[kb0];
            const int rHi = hRowStarts[kb1];
            const int cLo = hColStarts[lb0];
            const int cHi = hColStarts[lb1];
            int off = doff;
            doff += KK * LL;
            for (int w = 0; w <= KK + LL - 2; ++w) {
                const int kkLo = (w - (LL - 1) > 0) ? (w - (LL - 1)) : 0;
                const int kkHi = (w < KK - 1) ? w : (KK - 1);
                const int cnt = kkHi - kkLo + 1;

            /* batched solve of all diagonal blocks of the wavefront */
            if (bmode != BT::COLLECT) {
                int maxMb = 0;
                int maxNb = 0;
                for (int e = off; e < off + cnt; ++e) {
                    maxMb = (hDescs[e].mb > maxMb) ? hDescs[e].mb : maxMb;
                    maxNb = (hDescs[e].nb > maxNb) ? hDescs[e].nb : maxNb;
                }
                const size_t smem = ((L1.ptr ? static_cast<size_t>(maxMb) * maxMb : 0) + (L2.ptr ? static_cast<size_t>(maxMb) * maxMb : 0) +
                                     (R1.ptr ? static_cast<size_t>(maxNb) * maxNb : 0) + (R2.ptr ? static_cast<size_t>(maxNb) * maxNb : 0) +
                                     static_cast<size_t>(maxMb) * maxNb) * sizeof(T) +
                                    static_cast<size_t>(2 * (maxMb + maxNb) + 4) * sizeof(int);
                dim3 block(maxMb, maxNb);
                culme_trDiagKernel<T><<<cnt, block, smem, stream>>>(
                    dDescUse + off,
                    L1.ptr, L1.ld, L1.trans,
                    R1.ptr, R1.ld, R1.trans,
                    L2.ptr, L2.ld, L2.trans,
                    R2.ptr, R2.ld, R2.trans,
                    sgn, X, ldX, rowAsc, colAsc, dInfo);
                CHECK_CUDA(cudaGetLastError());
            }

            /* level-3 updates of the remaining right-hand side
             * the updates of one disjoint family (left-only column panels,
             * right-only row panels, two-sided prestages into private
             * buffers, two-sided row updates) are issued as one grouped
             * batched gemm per wavefront, only the two-sided column updates
             * overlap and stay sequential in stream order */
            const culme_trslot<T> Ls[2] = {L1, L2};
            const culme_trslot<T> Rs[2] = {R1, R2};
            const T coeffs[2] = {one, sgn};
            struct geom {
                int k0, mb, l0, nb, ir0, nir, jr0, njr, ja0, nja;
            };
            auto geomOf = [&](const int e) {
                geom g;
                g.k0 = hDescs[e].k0;
                g.mb = hDescs[e].mb;
                g.l0 = hDescs[e].l0;
                g.nb = hDescs[e].nb;
                const int k1 = g.k0 + g.mb;
                const int l1 = g.l0 + g.nb;
                g.ir0 = rowAsc ? k1 : rLo;
                g.nir = (rowAsc ? rHi : g.k0) - g.ir0;
                g.jr0 = colAsc ? l1 : cLo;
                g.njr = (colAsc ? cHi : g.l0) - g.jr0;
                g.ja0 = colAsc ? g.l0 : cLo;
                g.nja = (colAsc ? cHi : l1) - g.ja0;
                return g;
            };
            for (int t = 0; t < 2; ++t) {
                const culme_trslot<T> &Lt = Ls[t];
                const culme_trslot<T> &Rt = Rs[t];
                const T mcoeff = cm_neg(coeffs[t]);
                if (Lt.ptr != nullptr && Rt.ptr != nullptr) {
                    /* two-sided term, chunked by the prestage buffer capacity */
                    for (int c0 = off; c0 < off + cnt; c0 += zcap) {
                        const int c1 = (c0 + zcap < off + cnt) ? (c0 + zcap) : (off + cnt);
                        /* prestages Z_e = op(Lt)[Irem, Ik] * Xkl and
                         * W_e = op(Lt)[Ik, Ik] * Xkl into private buffers */
                        for (int e = c0; e < c1; ++e) {
                            const geom g = geomOf(e);
                            const T *Xkl = X + g.k0 + static_cast<size_t>(g.l0) * ldX;
                            if (g.nir > 0 && g.nja > 0) {
                                batch.add(culme_opOf<T>(Lt.trans), CUBLAS_OP_N, g.nir, g.nb, g.mb, one,
                                          culme_subPtr(Lt.ptr, Lt.ld, Lt.trans, g.ir0, g.k0), Lt.ld, Xkl, ldX, zero,
                                          dZ + (e - c0) * zstride, m);
                            }
                            if (g.njr > 0) {
                                batch.add(culme_opOf<T>(Lt.trans), CUBLAS_OP_N, g.mb, g.nb, g.mb, one,
                                          culme_subPtr(Lt.ptr, Lt.ld, Lt.trans, g.k0, g.k0), Lt.ld, Xkl, ldX, zero,
                                          dW + (e - c0) * wstride, NB);
                            }
                        }
                        CHECK_CUBLAS(culme_gemmBatchFlush(cublasH, stream, batch));
                        /* row updates Y[Ik, Jrem] -= coeff * W_e * op(Rt)[Jl, Jrem]
                         * target disjoint row panels */
                        for (int e = c0; e < c1; ++e) {
                            const geom g = geomOf(e);
                            if (g.njr > 0) {
                                batch.add(CUBLAS_OP_N, culme_opOf<T>(Rt.trans), g.mb, g.njr, g.nb, mcoeff,
                                          dW + (e - c0) * wstride, NB, culme_subPtr(Rt.ptr, Rt.ld, Rt.trans, g.l0, g.jr0), Rt.ld, one,
                                          X + g.k0 + static_cast<size_t>(g.jr0) * ldX, ldX);
                            }
                        }
                        CHECK_CUBLAS(culme_gemmBatchFlush(cublasH, stream, batch));
                        /* column updates Y[Irem, Jall] -= coeff * Z_e * op(Rt)[Jl, Jall]
                         * overlap between blocks, keep them in stream order */
                        if (bmode != BT::COLLECT) {
                            for (int e = c0; e < c1; ++e) {
                                const geom g = geomOf(e);
                                if (g.nir > 0 && g.nja > 0) {
                                    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, culme_opOf<T>(Rt.trans), g.nir, g.nja, g.nb, &mcoeff,
                                                                 dZ + (e - c0) * zstride, m, culme_subPtr(Rt.ptr, Rt.ld, Rt.trans, g.l0, g.ja0), Rt.ld, &one,
                                                                 X + g.ir0 + static_cast<size_t>(g.ja0) * ldX, ldX));
                                }
                            }
                        }
                    }
                } else if (Lt.ptr != nullptr) {
                    /* left-only term: column updates target disjoint column panels */
                    for (int e = off; e < off + cnt; ++e) {
                        const geom g = geomOf(e);
                        if (g.nir > 0) {
                            batch.add(culme_opOf<T>(Lt.trans), CUBLAS_OP_N, g.nir, g.nb, g.mb, mcoeff,
                                      culme_subPtr(Lt.ptr, Lt.ld, Lt.trans, g.ir0, g.k0), Lt.ld,
                                      X + g.k0 + static_cast<size_t>(g.l0) * ldX, ldX, one,
                                      X + g.ir0 + static_cast<size_t>(g.l0) * ldX, ldX);
                        }
                    }
                    CHECK_CUBLAS(culme_gemmBatchFlush(cublasH, stream, batch));
                } else if (Rt.ptr != nullptr) {
                    /* right-only term: row updates target disjoint row panels */
                    for (int e = off; e < off + cnt; ++e) {
                        const geom g = geomOf(e);
                        if (g.njr > 0) {
                            batch.add(CUBLAS_OP_N, culme_opOf<T>(Rt.trans), g.mb, g.njr, g.nb, mcoeff,
                                      X + g.k0 + static_cast<size_t>(g.l0) * ldX, ldX,
                                      culme_subPtr(Rt.ptr, Rt.ld, Rt.trans, g.l0, g.jr0), Rt.ld, one,
                                      X + g.k0 + static_cast<size_t>(g.jr0) * ldX, ldX);
                        }
                    }
                    CHECK_CUBLAS(culme_gemmBatchFlush(cublasH, stream, batch));
                }
            }
            off += cnt;
            }
            return 0;
        };

        /* cross update after a row split: the solved rows F feed the
         * remaining rows S over the full column range of the recursion
         * node, two-sided terms stage X[F, :] * op(Rt) in the Z buffers,
         * chunked over the output columns, right-only terms have no
         * cross-row contribution */
        auto crossRow = [&](const int rF0, const int nF, const int rS0, const int nS, const int c0, const int nc) -> int {
            const culme_trslot<T> Ls[2] = {L1, L2};
            const culme_trslot<T> Rs[2] = {R1, R2};
            const T coeffs[2] = {one, sgn};
            for (int t = 0; t < 2; ++t) {
                const culme_trslot<T> &Lt = Ls[t];
                const culme_trslot<T> &Rt = Rs[t];
                const T mcoeff = cm_neg(coeffs[t]);
                if (Lt.ptr != nullptr && Rt.ptr != nullptr) {
                    int cw = static_cast<int>((static_cast<size_t>(zcap) * zstride) / nF);
                    cw = (cw > nc) ? nc : cw;
                    for (int q0 = 0; q0 < nc; q0 += cw) {
                        const int qw = (q0 + cw < nc) ? cw : (nc - q0);
                        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, culme_opOf<T>(Rt.trans), nF, qw, nc, &one,
                                                     X + rF0 + static_cast<size_t>(c0) * ldX, ldX,
                                                     culme_subPtr(Rt.ptr, Rt.ld, Rt.trans, c0, c0 + q0), Rt.ld, &zero,
                                                     dZ, nF));
                        CHECK_CUBLAS(TR::cublasXgemm(cublasH, culme_opOf<T>(Lt.trans), CUBLAS_OP_N, nS, qw, nF, &mcoeff,
                                                     culme_subPtr(Lt.ptr, Lt.ld, Lt.trans, rS0, rF0), Lt.ld, dZ, nF, &one,
                                                     X + rS0 + static_cast<size_t>(c0 + q0) * ldX, ldX));
                    }
                } else if (Lt.ptr != nullptr) {
                    CHECK_CUBLAS(TR::cublasXgemm(cublasH, culme_opOf<T>(Lt.trans), CUBLAS_OP_N, nS, nc, nF, &mcoeff,
                                                 culme_subPtr(Lt.ptr, Lt.ld, Lt.trans, rS0, rF0), Lt.ld,
                                                 X + rF0 + static_cast<size_t>(c0) * ldX, ldX, &one,
                                                 X + rS0 + static_cast<size_t>(c0) * ldX, ldX));
                }
            }
            return 0;
        };

        /* cross update after a column split, two-sided terms stage
         * op(Lt) * X[:, F] in the Z buffers, chunked over the output rows,
         * left-only terms have no cross-column contribution */
        auto crossCol = [&](const int cF0, const int nF, const int cS0, const int nS, const int r0, const int nr) -> int {
            const culme_trslot<T> Ls[2] = {L1, L2};
            const culme_trslot<T> Rs[2] = {R1, R2};
            const T coeffs[2] = {one, sgn};
            for (int t = 0; t < 2; ++t) {
                const culme_trslot<T> &Lt = Ls[t];
                const culme_trslot<T> &Rt = Rs[t];
                const T mcoeff = cm_neg(coeffs[t]);
                if (Lt.ptr != nullptr && Rt.ptr != nullptr) {
                    int rw = static_cast<int>((static_cast<size_t>(zcap) * zstride) / nF);
                    rw = (rw > nr) ? nr : rw;
                    for (int q0 = 0; q0 < nr; q0 += rw) {
                        const int qh = (q0 + rw < nr) ? rw : (nr - q0);
                        CHECK_CUBLAS(TR::cublasXgemm(cublasH, culme_opOf<T>(Lt.trans), CUBLAS_OP_N, qh, nF, nr, &one,
                                                     culme_subPtr(Lt.ptr, Lt.ld, Lt.trans, r0 + q0, r0), Lt.ld,
                                                     X + r0 + static_cast<size_t>(cF0) * ldX, ldX, &zero,
                                                     dZ, qh));
                        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, culme_opOf<T>(Rt.trans), qh, nS, nF, &mcoeff,
                                                     dZ, qh, culme_subPtr(Rt.ptr, Rt.ld, Rt.trans, cF0, cS0), Rt.ld, &one,
                                                     X + r0 + q0 + static_cast<size_t>(cS0) * ldX, ldX));
                    }
                } else if (Rt.ptr != nullptr) {
                    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, culme_opOf<T>(Rt.trans), nr, nS, nF, &mcoeff,
                                                 X + r0 + static_cast<size_t>(cF0) * ldX, ldX,
                                                 culme_subPtr(Rt.ptr, Rt.ld, Rt.trans, cF0, cS0), Rt.ld, &one,
                                                 X + r0 + static_cast<size_t>(cS0) * ldX, ldX));
                }
            }
            return 0;
        };

        auto rec = [&](auto &&self, const int kb0, const int kb1, const int lb0, const int lb1) -> int {
            int mid = 0;
            const int sp = splitOf(kb0, kb1, lb0, lb1, &mid);
            if (sp == 0) {
                return leaf(kb0, kb1, lb0, lb1);
            }
            if (sp == 1) {
                const int kf0 = rowAsc ? kb0 : mid;
                const int kf1 = rowAsc ? mid : kb1;
                const int ks0 = rowAsc ? mid : kb0;
                const int ks1 = rowAsc ? kb1 : mid;
                CHECK_CULME(self(self, kf0, kf1, lb0, lb1));
                if (bmode != BT::COLLECT) {
                    CHECK_CULME(crossRow(hRowStarts[kf0], hRowStarts[kf1] - hRowStarts[kf0],
                                            hRowStarts[ks0], hRowStarts[ks1] - hRowStarts[ks0],
                                            hColStarts[lb0], hColStarts[lb1] - hColStarts[lb0]));
                }
                return self(self, ks0, ks1, lb0, lb1);
            }
            const int lf0 = colAsc ? lb0 : mid;
            const int lf1 = colAsc ? mid : lb1;
            const int ls0 = colAsc ? mid : lb0;
            const int ls1 = colAsc ? lb1 : mid;
            CHECK_CULME(self(self, kb0, kb1, lf0, lf1));
            if (bmode != BT::COLLECT) {
                CHECK_CULME(crossCol(hColStarts[lf0], hColStarts[lf1] - hColStarts[lf0],
                                        hColStarts[ls0], hColStarts[ls1] - hColStarts[ls0],
                                        hRowStarts[kb0], hRowStarts[kb1] - hRowStarts[kb0]));
            }
            return self(self, kb0, kb1, ls0, ls1);
        };

        const int prc = rec(rec, 0, K, 0, L);
        batch.mode = BT::RUN;
        return prc;
    };

    /* opt-in graph path: replay or capture, falls back to the eager path */
    int handledGraph = 0;
    if (culme_graphModeRef() != 0 && stream != nullptr) {
        int dev = 0;
        CHECK_CUDA(cudaGetDevice(&dev));
        culme_fnv fnv;
        fnv.addInt(1); /* non-coupled core */
        fnv.addInt(dev);
        fnv.addInt(static_cast<int>(TR::dataType));
        fnv.addInt(m);
        fnv.addInt(n);
        fnv.addInt(ldX);
        const culme_trslot<T> slots[4] = {L1, R1, L2, R2};
        for (int s = 0; s < 4; ++s) {
            fnv.addInt(slots[s].ptr != nullptr);
            fnv.addInt(slots[s].trans);
            fnv.addInt(slots[s].ld);
        }
        fnv.add(&sgn, sizeof(T));
        fnv.add(hRowStarts, (K + 1) * sizeof(int));
        fnv.add(hColStarts, (L + 1) * sizeof(int));
        const uint64_t structKey = fnv.h;
        fnv.addPtr(L1.ptr);
        fnv.addPtr(R1.ptr);
        fnv.addPtr(L2.ptr);
        fnv.addPtr(R2.ptr);
        fnv.addPtr(X);
        fnv.addPtr(d_buffer);
        CHECK_CULME(culme_trGraphRun<T>(fnv.h, structKey, stream, hDescs, static_cast<size_t>(K) * L, batch, dInfo, phase, &handledGraph));
    }
    if (!handledGraph) {
        CHECK_CUDA(cudaMemsetAsync(dInfo, 0, sizeof(int), stream));
        CHECK_CUDA(cudaMemcpyAsync(dDescs, hDescs, static_cast<size_t>(K) * L * sizeof(culme_trBlockDesc), cudaMemcpyHostToDevice, stream));
        CHECK_CULME(phase(BT::RUN, dDescs));
    }

    /* check for singular micro systems */
    CHECK_CUDA(cudaMemcpyAsync(hInfo, dInfo, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (*hInfo != 0) {
        fprintf(stderr, "culme Error: the (quasi-)triangular matrix equation is singular or not solvable in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 1;
    }
    return 0;
}

/*-----------------------------------------------------------------------------
 * host driver of the coupled core
 * the trans flags of the slots are the effective ones (the dual form already
 * includes the conjugate transposes of the coefficients)
 *-----------------------------------------------------------------------------*/
template <typename T>
static inline int culme_trCplSolveDriver(const int m, const int n,
                                            const culme_trslot<T> A, const culme_trslot<T> B,
                                            const culme_trslot<T> C, const culme_trslot<T> D,
                                            const T sgn1, const T sgn2, T *E, const int ldE, T *F, const int ldF,
                                            const bool dual, void *d_buffer, void *h_buffer) {
    using TR = culme_traits<T>;
    const int NB = TR::NBcpl;

    if (m == 0 || n == 0) {
        return 0;
    }

    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));
    cudaStream_t stream = culme_getStream();

    const size_t maxDescs = culme_trMaxBlocks(m, NB) * culme_trMaxBlocks(n, NB);
    const int bcap = static_cast<int>(culme_trBatchCap(m, n, NB));
    void *dPtrs = d_buffer;
    culme_trBlockDesc *dDescs = reinterpret_cast<culme_trBlockDesc *>(static_cast<unsigned char *>(dPtrs) + culme_gemmBatch<T>::dbytes(bcap));
    int *dInfo = reinterpret_cast<int *>(culme_ptrAlign(dDescs + maxDescs));

    const int mx = (m > n) ? m : n;
    T *hStaging = reinterpret_cast<T *>(h_buffer);
    unsigned char *hBump = reinterpret_cast<unsigned char *>(culme_ptrAlign(hStaging + mx));
    int *hRowStarts = reinterpret_cast<int *>(culme_ptrAlign(hBump + m + n + 2));
    int *hColStarts = hRowStarts + m + 4;
    culme_trBlockDesc *hDescs = reinterpret_cast<culme_trBlockDesc *>(culme_ptrAlign(hColStarts + n + 4));
    culme_gemmBatch<T> batch;
    void *hPastBatch = batch.init(culme_ptrAlign(hDescs + maxDescs), dPtrs, bcap);
    int *hInfo = reinterpret_cast<int *>(hPastBatch);

    int K = 0;
    int L = 0;
    CHECK_CULME(culme_trPartition<T>(A.ptr, A.ld, C.ptr, C.ld, m, NB, hStaging, hBump, hRowStarts, &K, stream));
    CHECK_CULME(culme_trPartition<T>(B.ptr, B.ld, D.ptr, D.ld, n, NB, hStaging, hBump, hColStarts, &L, stream));

    const bool rowAsc = A.trans;
    const bool colAsc = !B.trans;

    const T one = cm_fromReal<T>(1.0);
    const T mone = cm_fromReal<T>(-1.0);
    const T msgn1 = cm_neg(sgn1);
    const T msgn2 = cm_neg(sgn2);

    typedef culme_gemmBatch<T> BT;

    /* recursive blocking split decision, see the non-coupled driver */
    auto splitOf = [&](const int kb0, const int kb1, const int lb0, const int lb1, int *mid) -> int {
        const int rows = hRowStarts[kb1] - hRowStarts[kb0];
        const int cols = hColStarts[lb1] - hColStarts[lb0];
        if (rows >= cols && rows > culme_tuning().trRecTh && kb1 - kb0 > 1) {
            const int half = hRowStarts[kb0] + rows / 2;
            int kbM = kb0 + 1;
            while (kbM < kb1 - 1 && hRowStarts[kbM] < half) {
                ++kbM;
            }
            *mid = kbM;
            return 1;
        }
        if (cols > rows && cols > culme_tuning().trRecTh && lb1 - lb0 > 1) {
            const int half = hColStarts[lb0] + cols / 2;
            int lbM = lb0 + 1;
            while (lbM < lb1 - 1 && hColStarts[lbM] < half) {
                ++lbM;
            }
            *mid = lbM;
            return 2;
        }
        return 0;
    };

    /* wavefront descriptors in leaf execution order */
    {
        int doff = 0;
        auto build = [&](auto &&self, const int kb0, const int kb1, const int lb0, const int lb1) -> void {
            int mid = 0;
            const int sp = splitOf(kb0, kb1, lb0, lb1, &mid);
            if (sp == 0) {
                doff += culme_trBuildWavefrontRange(kb0, kb1, lb0, lb1, rowAsc, colAsc, hRowStarts, hColStarts, hDescs + doff);
            } else if (sp == 1) {
                self(self, rowAsc ? kb0 : mid, rowAsc ? mid : kb1, lb0, lb1);
                self(self, rowAsc ? mid : kb0, rowAsc ? kb1 : mid, lb0, lb1);
            } else {
                self(self, kb0, kb1, colAsc ? lb0 : mid, colAsc ? mid : lb1);
                self(self, kb0, kb1, colAsc ? mid : lb0, colAsc ? lb1 : mid);
            }
        };
        build(build, 0, K, 0, L);
    }

    /* substitution phase, see the non-coupled driver for the bmode semantics */
    auto phase = [&](const int bmode, const culme_trBlockDesc *dDescUse) -> int {
        batch.mode = bmode;
        batch.cursor = 0;
        batch.cnt = 0;
        int doff = 0;

        /* wavefront substitution over one leaf range, updates clipped to it */
        auto leaf = [&](const int kb0, const int kb1, const int lb0, const int lb1) -> int {
            const int KK = kb1 - kb0;
            const int LL = lb1 - lb0;
            const int rLo = hRowStarts[kb0];
            const int rHi = hRowStarts[kb1];
            const int cLo = hColStarts[lb0];
            const int cHi = hColStarts[lb1];
            int off = doff;
            doff += KK * LL;
            for (int w = 0; w <= KK + LL - 2; ++w) {
                const int kkLo = (w - (LL - 1) > 0) ? (w - (LL - 1)) : 0;
                const int kkHi = (w < KK - 1) ? w : (KK - 1);
                const int cnt = kkHi - kkLo + 1;

            /* batched solve of all diagonal blocks of the wavefront */
            if (bmode != BT::COLLECT) {
                int maxMb = 0;
                int maxNb = 0;
                for (int e = off; e < off + cnt; ++e) {
                    maxMb = (hDescs[e].mb > maxMb) ? hDescs[e].mb : maxMb;
                    maxNb = (hDescs[e].nb > maxNb) ? hDescs[e].nb : maxNb;
                }
                const size_t smem = (2 * static_cast<size_t>(maxMb) * maxMb + 2 * static_cast<size_t>(maxNb) * maxNb +
                                     2 * static_cast<size_t>(maxMb) * maxNb) * sizeof(T) +
                                    static_cast<size_t>(2 * (maxMb + maxNb) + 4) * sizeof(int);
                dim3 block(maxMb, maxNb);
                culme_trCplDiagKernel<T><<<cnt, block, smem, stream>>>(
                    dDescUse + off,
                    A.ptr, A.ld, A.trans,
                    B.ptr, B.ld, B.trans,
                    C.ptr, C.ld, C.trans,
                    D.ptr, D.ld, D.trans,
                    sgn1, sgn2,
                    E, ldE, F, ldF,
                    dual, rowAsc, colAsc, dInfo);
                CHECK_CUDA(cudaGetLastError());
            }

            /* level-3 updates of the remaining right-hand sides, batched per
             * disjoint family: column updates target disjoint column panels,
             * row updates disjoint row panels, in the dual form the two
             * contributions to the same target are split into two calls */
            for (int e = off; e < off + cnt; ++e) {
                const int k0 = hDescs[e].k0;
                const int mb = hDescs[e].mb;
                const int l0 = hDescs[e].l0;
                const int nb = hDescs[e].nb;
                const int ir0 = rowAsc ? (k0 + mb) : rLo;
                const int nir = (rowAsc ? rHi : k0) - ir0;
                const T *Rkl = E + k0 + static_cast<size_t>(l0) * ldE;
                const T *Lkl = F + k0 + static_cast<size_t>(l0) * ldF;
                if (nir > 0) {
                    if (!dual) {
                        /* E[Irem, Jl] -= op(A)[Irem, Ik] * Rkl, F[Irem, Jl] -= op(C)[Irem, Ik] * Rkl */
                        batch.add(culme_opOf<T>(A.trans), CUBLAS_OP_N, nir, nb, mb, mone,
                                  culme_subPtr(A.ptr, A.ld, A.trans, ir0, k0), A.ld, Rkl, ldE, one,
                                  E + ir0 + static_cast<size_t>(l0) * ldE, ldE);
                        batch.add(culme_opOf<T>(C.trans), CUBLAS_OP_N, nir, nb, mb, mone,
                                  culme_subPtr(C.ptr, C.ld, C.trans, ir0, k0), C.ld, Rkl, ldE, one,
                                  F + ir0 + static_cast<size_t>(l0) * ldF, ldF);
                    } else {
                        /* E[Irem, Jl] -= op(A)[Irem, Ik] * Rkl (the op(C) * Lkl
                         * contribution to the same target follows separately) */
                        batch.add(culme_opOf<T>(A.trans), CUBLAS_OP_N, nir, nb, mb, mone,
                                  culme_subPtr(A.ptr, A.ld, A.trans, ir0, k0), A.ld, Rkl, ldE, one,
                                  E + ir0 + static_cast<size_t>(l0) * ldE, ldE);
                    }
                }
            }
            CHECK_CUBLAS(culme_gemmBatchFlush(cublasH, stream, batch));
            if (dual) {
                /* E[Irem, Jl] -= op(C)[Irem, Ik] * Lkl */
                for (int e = off; e < off + cnt; ++e) {
                    const int k0 = hDescs[e].k0;
                    const int mb = hDescs[e].mb;
                    const int l0 = hDescs[e].l0;
                    const int nb = hDescs[e].nb;
                    const int ir0 = rowAsc ? (k0 + mb) : rLo;
                    const int nir = (rowAsc ? rHi : k0) - ir0;
                    const T *Lkl = F + k0 + static_cast<size_t>(l0) * ldF;
                    if (nir > 0) {
                        batch.add(culme_opOf<T>(C.trans), CUBLAS_OP_N, nir, nb, mb, mone,
                                  culme_subPtr(C.ptr, C.ld, C.trans, ir0, k0), C.ld, Lkl, ldF, one,
                                  E + ir0 + static_cast<size_t>(l0) * ldE, ldE);
                    }
                }
                CHECK_CUBLAS(culme_gemmBatchFlush(cublasH, stream, batch));
            }
            for (int e = off; e < off + cnt; ++e) {
                const int k0 = hDescs[e].k0;
                const int mb = hDescs[e].mb;
                const int l0 = hDescs[e].l0;
                const int nb = hDescs[e].nb;
                const int jr0 = colAsc ? (l0 + nb) : cLo;
                const int njr = (colAsc ? cHi : l0) - jr0;
                const T *Rkl = E + k0 + static_cast<size_t>(l0) * ldE;
                const T *Lkl = F + k0 + static_cast<size_t>(l0) * ldF;
                if (njr > 0) {
                    if (!dual) {
                        /* E[Ik, Jrem] -= sgn1 * Lkl * op(B)[Jl, Jrem], F[Ik, Jrem] -= sgn2 * Lkl * op(D)[Jl, Jrem] */
                        batch.add(CUBLAS_OP_N, culme_opOf<T>(B.trans), mb, njr, nb, msgn1,
                                  Lkl, ldF, culme_subPtr(B.ptr, B.ld, B.trans, l0, jr0), B.ld, one,
                                  E + k0 + static_cast<size_t>(jr0) * ldE, ldE);
                        batch.add(CUBLAS_OP_N, culme_opOf<T>(D.trans), mb, njr, nb, msgn2,
                                  Lkl, ldF, culme_subPtr(D.ptr, D.ld, D.trans, l0, jr0), D.ld, one,
                                  F + k0 + static_cast<size_t>(jr0) * ldF, ldF);
                    } else {
                        /* F[Ik, Jrem] -= sgn1 * Rkl * op(B)[Jl, Jrem] (the Lkl
                         * contribution to the same target follows separately) */
                        batch.add(CUBLAS_OP_N, culme_opOf<T>(B.trans), mb, njr, nb, msgn1,
                                  Rkl, ldE, culme_subPtr(B.ptr, B.ld, B.trans, l0, jr0), B.ld, one,
                                  F + k0 + static_cast<size_t>(jr0) * ldF, ldF);
                    }
                }
            }
            CHECK_CUBLAS(culme_gemmBatchFlush(cublasH, stream, batch));
            if (dual) {
                /* F[Ik, Jrem] -= sgn2 * Lkl * op(D)[Jl, Jrem] */
                for (int e = off; e < off + cnt; ++e) {
                    const int k0 = hDescs[e].k0;
                    const int mb = hDescs[e].mb;
                    const int l0 = hDescs[e].l0;
                    const int nb = hDescs[e].nb;
                    const int jr0 = colAsc ? (l0 + nb) : cLo;
                    const int njr = (colAsc ? cHi : l0) - jr0;
                    const T *Lkl = F + k0 + static_cast<size_t>(l0) * ldF;
                    if (njr > 0) {
                        batch.add(CUBLAS_OP_N, culme_opOf<T>(D.trans), mb, njr, nb, msgn2,
                                  Lkl, ldF, culme_subPtr(D.ptr, D.ld, D.trans, l0, jr0), D.ld, one,
                                  F + k0 + static_cast<size_t>(jr0) * ldF, ldF);
                    }
                }
                CHECK_CUBLAS(culme_gemmBatchFlush(cublasH, stream, batch));
            }
            off += cnt;
            }
            return 0;
        };

        /* cross update after a row split: in the primal form both E and F
         * receive the R part (stored in E), in the dual form E receives the
         * op(A) * R and op(C) * L contributions */
        auto crossRow = [&](const int rF0, const int nF, const int rS0, const int nS, const int c0, const int nc) -> int {
            const T *Rf = E + rF0 + static_cast<size_t>(c0) * ldE;
            const T *Lf = F + rF0 + static_cast<size_t>(c0) * ldF;
            T *Es = E + rS0 + static_cast<size_t>(c0) * ldE;
            T *Fs = F + rS0 + static_cast<size_t>(c0) * ldF;
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, culme_opOf<T>(A.trans), CUBLAS_OP_N, nS, nc, nF, &mone,
                                         culme_subPtr(A.ptr, A.ld, A.trans, rS0, rF0), A.ld, Rf, ldE, &one, Es, ldE));
            if (!dual) {
                CHECK_CUBLAS(TR::cublasXgemm(cublasH, culme_opOf<T>(C.trans), CUBLAS_OP_N, nS, nc, nF, &mone,
                                             culme_subPtr(C.ptr, C.ld, C.trans, rS0, rF0), C.ld, Rf, ldE, &one, Fs, ldF));
            } else {
                CHECK_CUBLAS(TR::cublasXgemm(cublasH, culme_opOf<T>(C.trans), CUBLAS_OP_N, nS, nc, nF, &mone,
                                             culme_subPtr(C.ptr, C.ld, C.trans, rS0, rF0), C.ld, Lf, ldF, &one, Es, ldE));
            }
            return 0;
        };

        /* cross update after a column split: in the primal form both E and
         * F receive the L part (stored in F), in the dual form F receives
         * the R * op(B) and L * op(D) contributions */
        auto crossCol = [&](const int cF0, const int nF, const int cS0, const int nS, const int r0, const int nr) -> int {
            const T *Rf = E + r0 + static_cast<size_t>(cF0) * ldE;
            const T *Lf = F + r0 + static_cast<size_t>(cF0) * ldF;
            T *Es = E + r0 + static_cast<size_t>(cS0) * ldE;
            T *Fs = F + r0 + static_cast<size_t>(cS0) * ldF;
            if (!dual) {
                CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, culme_opOf<T>(B.trans), nr, nS, nF, &msgn1,
                                             Lf, ldF, culme_subPtr(B.ptr, B.ld, B.trans, cF0, cS0), B.ld, &one, Es, ldE));
                CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, culme_opOf<T>(D.trans), nr, nS, nF, &msgn2,
                                             Lf, ldF, culme_subPtr(D.ptr, D.ld, D.trans, cF0, cS0), D.ld, &one, Fs, ldF));
            } else {
                CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, culme_opOf<T>(B.trans), nr, nS, nF, &msgn1,
                                             Rf, ldE, culme_subPtr(B.ptr, B.ld, B.trans, cF0, cS0), B.ld, &one, Fs, ldF));
                CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, culme_opOf<T>(D.trans), nr, nS, nF, &msgn2,
                                             Lf, ldF, culme_subPtr(D.ptr, D.ld, D.trans, cF0, cS0), D.ld, &one, Fs, ldF));
            }
            return 0;
        };

        auto rec = [&](auto &&self, const int kb0, const int kb1, const int lb0, const int lb1) -> int {
            int mid = 0;
            const int sp = splitOf(kb0, kb1, lb0, lb1, &mid);
            if (sp == 0) {
                return leaf(kb0, kb1, lb0, lb1);
            }
            if (sp == 1) {
                const int kf0 = rowAsc ? kb0 : mid;
                const int kf1 = rowAsc ? mid : kb1;
                const int ks0 = rowAsc ? mid : kb0;
                const int ks1 = rowAsc ? kb1 : mid;
                CHECK_CULME(self(self, kf0, kf1, lb0, lb1));
                if (bmode != BT::COLLECT) {
                    CHECK_CULME(crossRow(hRowStarts[kf0], hRowStarts[kf1] - hRowStarts[kf0],
                                            hRowStarts[ks0], hRowStarts[ks1] - hRowStarts[ks0],
                                            hColStarts[lb0], hColStarts[lb1] - hColStarts[lb0]));
                }
                return self(self, ks0, ks1, lb0, lb1);
            }
            const int lf0 = colAsc ? lb0 : mid;
            const int lf1 = colAsc ? mid : lb1;
            const int ls0 = colAsc ? mid : lb0;
            const int ls1 = colAsc ? lb1 : mid;
            CHECK_CULME(self(self, kb0, kb1, lf0, lf1));
            if (bmode != BT::COLLECT) {
                CHECK_CULME(crossCol(hColStarts[lf0], hColStarts[lf1] - hColStarts[lf0],
                                        hColStarts[ls0], hColStarts[ls1] - hColStarts[ls0],
                                        hRowStarts[kb0], hRowStarts[kb1] - hRowStarts[kb0]));
            }
            return self(self, kb0, kb1, ls0, ls1);
        };

        const int prc = rec(rec, 0, K, 0, L);
        batch.mode = BT::RUN;
        return prc;
    };

    /* opt-in graph path: replay or capture, falls back to the eager path */
    int handledGraph = 0;
    if (culme_graphModeRef() != 0 && stream != nullptr) {
        int dev = 0;
        CHECK_CUDA(cudaGetDevice(&dev));
        culme_fnv fnv;
        fnv.addInt(2); /* coupled core */
        fnv.addInt(dev);
        fnv.addInt(static_cast<int>(TR::dataType));
        fnv.addInt(m);
        fnv.addInt(n);
        fnv.addInt(ldE);
        fnv.addInt(ldF);
        fnv.addInt(dual);
        const culme_trslot<T> slots[4] = {A, B, C, D};
        for (int s = 0; s < 4; ++s) {
            fnv.addInt(slots[s].ptr != nullptr);
            fnv.addInt(slots[s].trans);
            fnv.addInt(slots[s].ld);
        }
        fnv.add(&sgn1, sizeof(T));
        fnv.add(&sgn2, sizeof(T));
        fnv.add(hRowStarts, (K + 1) * sizeof(int));
        fnv.add(hColStarts, (L + 1) * sizeof(int));
        const uint64_t structKey = fnv.h;
        fnv.addPtr(A.ptr);
        fnv.addPtr(B.ptr);
        fnv.addPtr(C.ptr);
        fnv.addPtr(D.ptr);
        fnv.addPtr(E);
        fnv.addPtr(F);
        fnv.addPtr(d_buffer);
        CHECK_CULME(culme_trGraphRun<T>(fnv.h, structKey, stream, hDescs, static_cast<size_t>(K) * L, batch, dInfo, phase, &handledGraph));
    }
    if (!handledGraph) {
        CHECK_CUDA(cudaMemsetAsync(dInfo, 0, sizeof(int), stream));
        CHECK_CUDA(cudaMemcpyAsync(dDescs, hDescs, static_cast<size_t>(K) * L * sizeof(culme_trBlockDesc), cudaMemcpyHostToDevice, stream));
        CHECK_CULME(phase(BT::RUN, dDescs));
    }

    CHECK_CUDA(cudaMemcpyAsync(hInfo, dInfo, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (*hInfo != 0) {
        fprintf(stderr, "culme Error: the (quasi-)triangular coupled matrix equation is singular or not solvable in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 1;
    }
    return 0;
}

/*-----------------------------------------------------------------------------
 * trans argument parsing, for the complex types 'T' is treated as the
 * conjugate transpose 'C'
 *-----------------------------------------------------------------------------*/
static inline int culme_parseTrans(const char trans, bool *t) {
    if (trans == 'N' || trans == 'n') {
        *t = false;
        return 0;
    }
    if (trans == 'T' || trans == 't' || trans == 'C' || trans == 'c') {
        *t = true;
        return 0;
    }
    return -1;
}
