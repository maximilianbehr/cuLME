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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "culme.h"
#include "culme_gecore.h"

/*-----------------------------------------------------------------------------
 * SCHUR (experimental prototype): Schur decomposition A = Q * T * Q^H by
 * spectral divide and conquer over the matrix sign function, see
 *   Bai, Demmel (1998), Using the matrix sign function to compute invariant
 *   subspaces
 *   Banks, Garza-Vargas, Kulkarni, Srivastava (2022), Pseudospectral
 *   shattering, the sign function, and diagonalization in nearly matrix
 *   multiplication time
 *
 * one divide step:
 *   1. shift candidates sigma from the diagonal of the active block
 *      (median, quartiles of the Gershgorin centers)
 *   2. S = sign(M - sigma I) by the Newton iteration with determinantal
 *      scaling, the rank of the spectral projector P = (I - S)/2 follows
 *      from trace(S)
 *   3. orthogonal basis [Q1 Q2] by a Householder QR of the randomized
 *      sample B = P * G (G random), the first k columns span range(P)
 *      with probability one
 *   4. M := Qf^H M Qf becomes block triangular, the off-diagonal block
 *      norm is checked before it is zeroed, the outer panels of T and the
 *      accumulated Q are updated with the same transformation
 *   5. recurse on the two diagonal blocks
 *
 * shift stages of one divide step (each stage retries with quartile
 * candidates):
 *   - stage 1: vertical lines, S = sign(M - sigma I) splits by Re(lambda)
 *   - stage 1b (complex types): horizontal lines, S = sign(-i (M - i tau I))
 *     splits by Im(lambda)
 *   - stage 2: spectra clustered in one point direction are separated
 *     through N = (M - a I)^2, a polynomial in M whose sign splits still
 *     yield invariant subspaces of M (real types: clusters on one vertical
 *     line map a +- i b to the real values -b^2)
 *
 * base cases (blocks of size <= CULME_SCHURNB):
 *   - real types: Hessenberg reduction followed by the Francis double
 *     shift QR iteration (real Schur form with 1x1/2x2 blocks)
 *   - complex types: Hessenberg reduction followed by the single shift
 *     QR iteration with Givens rotations (triangular Schur form)
 *   one CUDA block per matrix, scalar control flow redundant in all
 *   threads, row/column/Q updates partitioned across the threads
 *
 * limitation of the prototype: a single m-fold eigenvalue beyond the base
 * case size (e.g. one large Jordan block) admits no spectral split at all
 * and fails with return code 3
 *-----------------------------------------------------------------------------*/

constexpr int CULME_SCHURSHIFTS = 5; /* shift candidates per stage */
constexpr int CULME_SCHURIT = 100;   /* max sign iterations */

/* base case capacity: the kernel tiles H and Q live in dynamic shared
 * memory, the z tile pair must stay below the opt-in limits of the
 * supported architectures */
template <typename T>
__host__ __device__ constexpr int culme_schurNbOf() {
    return (sizeof(T) == 16) ? 64 : 80;
}
constexpr int CULME_SCHURNB = 80; /* real/double capacity (workspace sizing) */

/*-----------------------------------------------------------------------------
 * small device helpers
 *-----------------------------------------------------------------------------*/
template <typename T>
__global__ static void culme_schurShiftDiagKernel(const int m, T *W, const int ldW, const T alpha) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += gridDim.x * blockDim.x) {
        W[i + static_cast<size_t>(i) * ldW] = cm_add(W[i + static_cast<size_t>(i) * ldW], alpha);
    }
}

/* pseudo random fill (splitmix64), values in [-0.5, 0.5] per component */
template <typename T>
__global__ static void culme_schurRandKernel(const size_t n, T *G, const uint64_t seed) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint64_t z = seed + (2 * i + 1) * 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        const double re = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0) - 0.5;
        if constexpr (culme_traits<T>::isComplex) {
            uint64_t z2 = seed + (2 * i + 2) * 0x9E3779B97F4A7C15ULL;
            z2 = (z2 ^ (z2 >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z2 = (z2 ^ (z2 >> 27)) * 0x94D049BB133111EBULL;
            z2 = z2 ^ (z2 >> 31);
            const double im = static_cast<double>(z2 >> 11) * (1.0 / 9007199254740992.0) - 0.5;
            G[i].x = static_cast<decltype(G[i].x)>(re);
            G[i].y = static_cast<decltype(G[i].y)>(im);
        } else {
            G[i] = static_cast<T>(re);
        }
    }
}

/*-----------------------------------------------------------------------------
 * real base case kernel: real Schur form of one small block by the Francis
 * double shift QR iteration with accumulation of the local Schur vectors
 * one thread block per matrix: the scalar control flow (deflation,
 * shifts, reflector generation) is computed redundantly by all threads
 * from the shared matrix, the row/column/Q updates are partitioned across
 * the threads (the dominant O(nb) work per reflector), __syncthreads()
 * separates the read/write phases, H and Q live in dynamic shared memory
 * H is loaded from / stored back to Tb (leading dimension ldT), Z receives
 * the local Schur vectors (leading dimension nb), info != 0 on convergence
 * failure
 *-----------------------------------------------------------------------------*/
template <typename T>
__global__ static void __launch_bounds__(80) culme_schurSmallKernelReal(const int nb, T *Tb, const int ldT, T *Z, int *info) {
    constexpr int NB = culme_schurNbOf<T>();
    constexpr int BS = NB;
    extern __shared__ unsigned char culme_schurSmemRaw[];
    T *H = reinterpret_cast<T *>(culme_schurSmemRaw);
    T *Q = H + NB * NB;
    T *v = Q + NB * NB;
    const T eps = static_cast<T>(culme_traits<T>::eps);
    const int t = threadIdx.x;

    /* load */
    for (int idx = t; idx < nb * nb; idx += BS) {
        const int r = idx % nb;
        const int c = idx / nb;
        H[r + c * NB] = Tb[r + static_cast<size_t>(c) * ldT];
        Q[r + c * NB] = (r == c) ? static_cast<T>(1.0) : static_cast<T>(0.0);
    }
    __syncthreads();

    /* Householder reduction to Hessenberg form */
    for (int j = 0; j + 2 < nb; ++j) {
        T xnorm = 0.0;
        for (int r = j + 1; r < nb; ++r) {
            xnorm += H[r + j * NB] * H[r + j * NB];
        }
        xnorm = sqrt(xnorm);
        if (xnorm == static_cast<T>(0.0)) {
            continue;
        }
        const T x0 = H[j + 1 + j * NB];
        const T alpha = (x0 >= static_cast<T>(0.0)) ? -xnorm : xnorm;
        T vnorm2 = 0.0;
        if (t == 0) {
            v[j + 1] = x0 - alpha;
        }
        vnorm2 += (x0 - alpha) * (x0 - alpha);
        for (int r = j + 2; r < nb; ++r) {
            if (t == 0) {
                v[r] = H[r + j * NB];
            }
            vnorm2 += H[r + j * NB] * H[r + j * NB];
        }
        if (vnorm2 == static_cast<T>(0.0)) {
            continue;
        }
        const T beta = static_cast<T>(2.0) / vnorm2;
        __syncthreads();
        /* H = (I - beta v v^T) H : rows j+1..nb-1, one lane per column */
        for (int c = j + t; c < nb; c += BS) {
            T s = 0.0;
            for (int r = j + 1; r < nb; ++r) {
                s += v[r] * H[r + c * NB];
            }
            s *= beta;
            for (int r = j + 1; r < nb; ++r) {
                H[r + c * NB] -= s * v[r];
            }
        }
        __syncthreads();
        /* H = H (I - beta v v^T) and Q = Q (I - beta v v^T), one lane per row */
        for (int r = t; r < nb; r += BS) {
            T s = 0.0;
            T sq = 0.0;
            for (int c = j + 1; c < nb; ++c) {
                s += H[r + c * NB] * v[c];
                sq += Q[r + c * NB] * v[c];
            }
            s *= beta;
            sq *= beta;
            for (int c = j + 1; c < nb; ++c) {
                H[r + c * NB] -= s * v[c];
                Q[r + c * NB] -= sq * v[c];
            }
        }
        __syncthreads();
        if (t == 0) {
            H[j + 1 + j * NB] = alpha;
            for (int r = j + 2; r < nb; ++r) {
                H[r + j * NB] = 0.0;
            }
        }
        __syncthreads();
    }

    /* Francis double shift QR iteration with deflation */
    int hi = nb - 1;
    int iter = 0;
    int fail = 0;
    while (hi > 0) {
        /* zero negligible subdiagonals, find the active window [lo, hi] */
        int lo = hi;
        while (lo > 0) {
            const T sub = fabs(H[lo + (lo - 1) * NB]);
            if (sub <= eps * (fabs(H[lo - 1 + (lo - 1) * NB]) + fabs(H[lo + lo * NB]))) {
                if (t == 0) {
                    H[lo + (lo - 1) * NB] = 0.0;
                }
                __syncthreads();
                break;
            }
            --lo;
        }
        if (lo == hi) { /* 1x1 deflated */
            --hi;
            iter = 0;
            continue;
        }
        if (lo == hi - 1) { /* 2x2 block: triangularize if the eigenvalues are real */
            const T a = H[lo + lo * NB];
            const T b = H[lo + hi * NB];
            const T c = H[hi + lo * NB];
            const T d = H[hi + hi * NB];
            const T disc = static_cast<T>(0.25) * (a - d) * (a - d) + b * c;
            if (disc >= static_cast<T>(0.0)) {
                const T mu = static_cast<T>(0.5) * (a + d);
                const T r = sqrt(disc);
                const T lam = (mu >= static_cast<T>(0.0)) ? (mu + r) : (mu - r); /* larger magnitude first */
                /* (lam - d, c)^T is an eigenvector for lam, rotating it to
                 * the e1 direction triangularizes the block */
                const T gx = lam - d;
                const T gy = c;
                const T gn = sqrt(gx * gx + gy * gy);
                if (gn > static_cast<T>(0.0)) {
                    const T cs = gx / gn;
                    const T sn = gy / gn;
                    for (int cc = t; cc < nb; cc += BS) { /* rows lo, hi */
                        const T t1 = H[lo + cc * NB];
                        const T t2 = H[hi + cc * NB];
                        H[lo + cc * NB] = cs * t1 + sn * t2;
                        H[hi + cc * NB] = -sn * t1 + cs * t2;
                    }
                    __syncthreads();
                    for (int rr = t; rr < nb; rr += BS) { /* cols lo, hi */
                        const T t1 = H[rr + lo * NB];
                        const T t2 = H[rr + hi * NB];
                        H[rr + lo * NB] = cs * t1 + sn * t2;
                        H[rr + hi * NB] = -sn * t1 + cs * t2;
                        const T q1 = Q[rr + lo * NB];
                        const T q2 = Q[rr + hi * NB];
                        Q[rr + lo * NB] = cs * q1 + sn * q2;
                        Q[rr + hi * NB] = -sn * q1 + cs * q2;
                    }
                    __syncthreads();
                    /* only force the zero when the rotation really
                     * annihilated the entry, nearly defective real pairs
                     * (disc ~ 0) stay as an accepted 2x2 bump instead of
                     * taking a backward error hit */
                    if (t == 0 && fabs(H[hi + lo * NB]) <= eps * (fabs(H[lo + lo * NB]) + fabs(H[hi + hi * NB]))) {
                        H[hi + lo * NB] = 0.0;
                    }
                    __syncthreads();
                }
            }
            hi -= 2;
            iter = 0;
            continue;
        }
        if (iter >= 30 * nb) {
            fail = hi + 1;
            break;
        }
        /* first column of (H - s1)(H - s2) with the trailing 2x2 shifts,
         * every 10th iteration uses the exceptional ad-hoc shifts */
        T x, y, z;
        if (iter > 0 && iter % 10 == 0) {
            const T s1 = fabs(H[hi + (hi - 1) * NB]) + fabs(H[hi - 1 + (hi - 2) * NB]);
            x = H[lo + lo * NB] * H[lo + lo * NB] - static_cast<T>(1.5) * s1 * H[lo + lo * NB] + static_cast<T>(0.5625) * s1 * s1 + H[lo + (lo + 1) * NB] * H[lo + 1 + lo * NB];
            y = H[lo + 1 + lo * NB] * (H[lo + lo * NB] + H[lo + 1 + (lo + 1) * NB] - static_cast<T>(1.5) * s1);
            z = H[lo + 2 + (lo + 1) * NB] * H[lo + 1 + lo * NB];
        } else {
            const T s = H[hi - 1 + (hi - 1) * NB] + H[hi + hi * NB];
            const T tt = H[hi - 1 + (hi - 1) * NB] * H[hi + hi * NB] - H[hi - 1 + hi * NB] * H[hi + (hi - 1) * NB];
            x = H[lo + lo * NB] * H[lo + lo * NB] + H[lo + (lo + 1) * NB] * H[lo + 1 + lo * NB] - s * H[lo + lo * NB] + tt;
            y = H[lo + 1 + lo * NB] * (H[lo + lo * NB] + H[lo + 1 + (lo + 1) * NB] - s);
            z = H[lo + 2 + (lo + 1) * NB] * H[lo + 1 + lo * NB];
        }
        /* bulge chasing with 3x3 Householder reflectors */
        for (int k = lo; k <= hi - 2; ++k) {
            T w[3] = {x, y, z};
            const int len = 3;
            const T nrm = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
            if (nrm > static_cast<T>(0.0)) {
                const T alpha = (w[0] >= static_cast<T>(0.0)) ? -nrm : nrm;
                w[0] -= alpha;
                const T vn2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
                if (vn2 > static_cast<T>(0.0)) {
                    const T beta = static_cast<T>(2.0) / vn2;
                    const int c0 = (k - 1 > lo) ? (k - 1) : lo;
                    for (int cc = c0 + t; cc < nb; cc += BS) { /* rows k..k+2 */
                        T s = 0.0;
                        for (int r = 0; r < len; ++r) {
                            s += w[r] * H[k + r + cc * NB];
                        }
                        s *= beta;
                        for (int r = 0; r < len; ++r) {
                            H[k + r + cc * NB] -= s * w[r];
                        }
                    }
                    __syncthreads();
                    const int rEnd = ((k + 3 < hi) ? (k + 3) : hi) + 1;
                    for (int rr = t; rr < nb; rr += BS) { /* cols k..k+2 of H (rows < rEnd) and Q */
                        if (rr < rEnd) {
                            T s = 0.0;
                            for (int c = 0; c < len; ++c) {
                                s += H[rr + (k + c) * NB] * w[c];
                            }
                            s *= beta;
                            for (int c = 0; c < len; ++c) {
                                H[rr + (k + c) * NB] -= s * w[c];
                            }
                        }
                        T s = 0.0;
                        for (int c = 0; c < len; ++c) {
                            s += Q[rr + (k + c) * NB] * w[c];
                        }
                        s *= beta;
                        for (int c = 0; c < len; ++c) {
                            Q[rr + (k + c) * NB] -= s * w[c];
                        }
                    }
                    __syncthreads();
                }
            }
            x = H[k + 1 + k * NB];
            y = H[k + 2 + k * NB];
            if (k < hi - 2) {
                z = H[k + 3 + k * NB];
            }
        }
        /* trailing 2x2 reflector on rows/cols hi-1, hi */
        {
            T w[2] = {x, y};
            const T nrm = sqrt(w[0] * w[0] + w[1] * w[1]);
            if (nrm > static_cast<T>(0.0)) {
                const T alpha = (w[0] >= static_cast<T>(0.0)) ? -nrm : nrm;
                w[0] -= alpha;
                const T vn2 = w[0] * w[0] + w[1] * w[1];
                if (vn2 > static_cast<T>(0.0)) {
                    const T beta = static_cast<T>(2.0) / vn2;
                    for (int cc = hi - 2 + t; cc < nb; cc += BS) {
                        T s = w[0] * H[hi - 1 + cc * NB] + w[1] * H[hi + cc * NB];
                        s *= beta;
                        H[hi - 1 + cc * NB] -= s * w[0];
                        H[hi + cc * NB] -= s * w[1];
                    }
                    __syncthreads();
                    for (int rr = t; rr < nb; rr += BS) {
                        if (rr <= hi) {
                            T s = H[rr + (hi - 1) * NB] * w[0] + H[rr + hi * NB] * w[1];
                            s *= beta;
                            H[rr + (hi - 1) * NB] -= s * w[0];
                            H[rr + hi * NB] -= s * w[1];
                        }
                        T s = Q[rr + (hi - 1) * NB] * w[0] + Q[rr + hi * NB] * w[1];
                        s *= beta;
                        Q[rr + (hi - 1) * NB] -= s * w[0];
                        Q[rr + hi * NB] -= s * w[1];
                    }
                    __syncthreads();
                }
            }
        }
        /* clean the bulge remainders below the first subdiagonal */
        for (int c = lo + t; c <= hi - 2; c += BS) {
            for (int r = c + 2; r <= hi; ++r) {
                H[r + c * NB] = 0.0;
            }
        }
        __syncthreads();
        ++iter;
    }

    /* store, Z with leading dimension nb */
    for (int idx = t; idx < nb * nb; idx += BS) {
        const int r = idx % nb;
        const int c = idx / nb;
        Tb[r + static_cast<size_t>(c) * ldT] = H[r + c * NB];
        Z[r + c * nb] = Q[r + c * NB];
    }
    if (t == 0) {
        *info = fail;
    }
}

/*-----------------------------------------------------------------------------
 * complex base case kernel: triangular Schur form of one small block by
 * the single shift QR iteration with Givens rotations, same execution
 * model as the real kernel (redundant scalar control flow, partitioned
 * row/column/Q updates)
 *-----------------------------------------------------------------------------*/
template <typename T>
__device__ static inline T culme_csqrt(const T w) {
    /* principal square root: sqrt(w) = sqrt((r+x)/2) + i sgn(y) sqrt((r-x)/2) */
    using S = decltype(w.x);
    const double x = static_cast<double>(w.x);
    const double y = static_cast<double>(w.y);
    const double r = sqrt(x * x + y * y);
    const double re = sqrt(0.5 * (r + x));
    double im = sqrt(0.5 * ((r - x) > 0.0 ? (r - x) : 0.0));
    if (y < 0.0) {
        im = -im;
    }
    T out;
    out.x = static_cast<S>(re);
    out.y = static_cast<S>(im);
    return out;
}

template <typename T>
__global__ static void __launch_bounds__(80) culme_schurSmallKernelCplx(const int nb, T *Tb, const int ldT, T *Z, int *info) {
    constexpr int NB = culme_schurNbOf<T>();
    constexpr int BS = (NB < 80) ? NB : 80;
    extern __shared__ unsigned char culme_schurSmemRawC[];
    T *H = reinterpret_cast<T *>(culme_schurSmemRawC);
    T *Q = H + NB * NB;
    T *v = Q + NB * NB;
    const double eps = culme_traits<T>::eps;
    const int t = threadIdx.x;
    const T zero = cm_fromReal<T>(0.0);
    const T one = cm_fromReal<T>(1.0);

    for (int idx = t; idx < nb * nb; idx += BS) {
        const int r = idx % nb;
        const int c = idx / nb;
        H[r + c * NB] = Tb[r + static_cast<size_t>(c) * ldT];
        Q[r + c * NB] = (r == c) ? one : zero;
    }
    __syncthreads();

    /* Householder reduction to Hessenberg form: v = x + e^{i arg(x0)}||x|| e1,
     * H := (I - beta v v^H) H (I - beta v v^H) with beta = 2 / v^H v */
    for (int j = 0; j + 2 < nb; ++j) {
        double xnorm2 = 0.0;
        for (int r = j + 1; r < nb; ++r) {
            const T h = H[r + j * NB];
            xnorm2 += static_cast<double>(h.x) * h.x + static_cast<double>(h.y) * h.y;
        }
        const double xnorm = sqrt(xnorm2);
        if (xnorm == 0.0) {
            continue;
        }
        const T x0 = H[j + 1 + j * NB];
        const double x0a = cm_abs1(x0) > 0 ? sqrt(static_cast<double>(x0.x) * x0.x + static_cast<double>(x0.y) * x0.y) : 0.0;
        /* alpha = -e^{i arg(x0)} ||x||, phase 1 for x0 = 0 */
        T phase = one;
        if (x0a > 0.0) {
            phase.x = static_cast<decltype(phase.x)>(x0.x / x0a);
            phase.y = static_cast<decltype(phase.y)>(x0.y / x0a);
        }
        const T alpha = cm_mul(cm_fromReal<T>(-xnorm), phase);
        double vnorm2 = 0.0;
        {
            const T v0 = cm_sub(x0, alpha);
            if (t == 0) {
                v[j + 1] = v0;
            }
            vnorm2 += static_cast<double>(v0.x) * v0.x + static_cast<double>(v0.y) * v0.y;
        }
        for (int r = j + 2; r < nb; ++r) {
            const T h = H[r + j * NB];
            if (t == 0) {
                v[r] = h;
            }
            vnorm2 += static_cast<double>(h.x) * h.x + static_cast<double>(h.y) * h.y;
        }
        if (vnorm2 == 0.0) {
            continue;
        }
        const T beta = cm_fromReal<T>(2.0 / vnorm2);
        __syncthreads();
        /* rows: H = (I - beta v v^H) H, s = beta * v^H H[:,c] */
        for (int c = j + t; c < nb; c += BS) {
            T s = zero;
            for (int r = j + 1; r < nb; ++r) {
                s = cm_add(s, cm_mul(cm_conj(v[r]), H[r + c * NB]));
            }
            s = cm_mul(s, beta);
            for (int r = j + 1; r < nb; ++r) {
                H[r + c * NB] = cm_sub(H[r + c * NB], cm_mul(s, v[r]));
            }
        }
        __syncthreads();
        /* cols: H = H (I - beta v v^H), s = beta * H[r,:] v, and Q */
        for (int r = t; r < nb; r += BS) {
            T s = zero;
            T sq = zero;
            for (int c = j + 1; c < nb; ++c) {
                s = cm_add(s, cm_mul(H[r + c * NB], v[c]));
                sq = cm_add(sq, cm_mul(Q[r + c * NB], v[c]));
            }
            s = cm_mul(s, beta);
            sq = cm_mul(sq, beta);
            for (int c = j + 1; c < nb; ++c) {
                H[r + c * NB] = cm_sub(H[r + c * NB], cm_mul(s, cm_conj(v[c])));
                Q[r + c * NB] = cm_sub(Q[r + c * NB], cm_mul(sq, cm_conj(v[c])));
            }
        }
        __syncthreads();
        if (t == 0) {
            H[j + 1 + j * NB] = alpha;
            for (int r = j + 2; r < nb; ++r) {
                H[r + j * NB] = zero;
            }
        }
        __syncthreads();
    }

    /* single shift QR iteration with deflation */
    int hi = nb - 1;
    int iter = 0;
    int fail = 0;
    while (hi > 0) {
        int lo = hi;
        while (lo > 0) {
            const double sub = cm_abs1(H[lo + (lo - 1) * NB]);
            if (sub <= eps * (cm_abs1(H[lo - 1 + (lo - 1) * NB]) + cm_abs1(H[lo + lo * NB]))) {
                if (t == 0) {
                    H[lo + (lo - 1) * NB] = zero;
                }
                __syncthreads();
                break;
            }
            --lo;
        }
        if (lo == hi) { /* deflated */
            --hi;
            iter = 0;
            continue;
        }
        if (iter >= 30 * nb) {
            fail = hi + 1;
            break;
        }
        /* Wilkinson shift: the eigenvalue of the trailing 2x2 closer to
         * H[hi,hi], every 10th iteration an exceptional ad-hoc shift */
        T mu;
        if (iter > 0 && iter % 10 == 0) {
            mu = cm_add(H[hi + hi * NB], cm_fromReal<T>(0.75 * cm_abs1(H[hi + (hi - 1) * NB])));
        } else {
            const T a = H[hi - 1 + (hi - 1) * NB];
            const T b = H[hi - 1 + hi * NB];
            const T c = H[hi + (hi - 1) * NB];
            const T d = H[hi + hi * NB];
            const T m0 = cm_mul(cm_fromReal<T>(0.5), cm_add(a, d));
            const T dd = cm_mul(cm_fromReal<T>(0.5), cm_sub(a, d));
            const T disc = culme_csqrt<T>(cm_add(cm_mul(dd, dd), cm_mul(b, c)));
            const T l1 = cm_add(m0, disc);
            const T l2 = cm_sub(m0, disc);
            const double d1 = cm_abs1(cm_sub(l1, d));
            const double d2 = cm_abs1(cm_sub(l2, d));
            mu = (d1 <= d2) ? l1 : l2;
        }
        /* chase the bulge with Givens rotations R = [c s; -conj(s) c],
         * c real, applied as rows (R), columns and Q (R^H) */
        T fx = cm_sub(H[lo + lo * NB], mu);
        T gx = H[lo + 1 + lo * NB];
        for (int k = lo; k <= hi - 1; ++k) {
            /* rotation that maps (fx, gx) -> (r, 0) */
            double cs = 1.0;
            T sn = zero;
            {
                const double fa = sqrt(static_cast<double>(fx.x) * fx.x + static_cast<double>(fx.y) * fx.y);
                const double ga = sqrt(static_cast<double>(gx.x) * gx.x + static_cast<double>(gx.y) * gx.y);
                if (ga > 0.0) {
                    if (fa == 0.0) {
                        cs = 0.0;
                        T gph;
                        gph.x = static_cast<decltype(gph.x)>(gx.x / ga);
                        gph.y = static_cast<decltype(gph.y)>(gx.y / ga);
                        sn = cm_conj(gph);
                    } else {
                        const double dn = sqrt(fa * fa + ga * ga);
                        cs = fa / dn;
                        T fph;
                        fph.x = static_cast<decltype(fph.x)>(fx.x / fa);
                        fph.y = static_cast<decltype(fph.y)>(fx.y / fa);
                        sn = cm_mul(cm_mul(fph, cm_conj(gx)), cm_fromReal<T>(1.0 / dn));
                    }
                }
            }
            const T csT = cm_fromReal<T>(cs);
            __syncthreads();
            /* rows k, k+1: H := R H (columns >= max(k-1, lo)) */
            const int c0 = (k - 1 > lo) ? (k - 1) : lo;
            for (int cc = c0 + t; cc < nb; cc += BS) {
                const T t1 = H[k + cc * NB];
                const T t2 = H[k + 1 + cc * NB];
                H[k + cc * NB] = cm_add(cm_mul(csT, t1), cm_mul(sn, t2));
                H[k + 1 + cc * NB] = cm_add(cm_mul(cm_neg(cm_conj(sn)), t1), cm_mul(csT, t2));
            }
            __syncthreads();
            /* cols k, k+1: H := H R^H (rows <= min(k+2, hi)) and Q := Q R^H */
            const int rEnd = ((k + 2 < hi) ? (k + 2) : hi) + 1;
            for (int rr = t; rr < nb; rr += BS) {
                if (rr < rEnd) {
                    const T t1 = H[rr + k * NB];
                    const T t2 = H[rr + (k + 1) * NB];
                    H[rr + k * NB] = cm_add(cm_mul(csT, t1), cm_mul(cm_conj(sn), t2));
                    H[rr + (k + 1) * NB] = cm_add(cm_mul(cm_neg(sn), t1), cm_mul(csT, t2));
                }
                const T q1 = Q[rr + k * NB];
                const T q2 = Q[rr + (k + 1) * NB];
                Q[rr + k * NB] = cm_add(cm_mul(csT, q1), cm_mul(cm_conj(sn), q2));
                Q[rr + (k + 1) * NB] = cm_add(cm_mul(cm_neg(sn), q1), cm_mul(csT, q2));
            }
            __syncthreads();
            if (k < hi - 1) {
                fx = H[k + 1 + k * NB];
                gx = H[k + 2 + k * NB];
            }
        }
        /* clean the rounding remainders below the subdiagonal */
        for (int c = lo + t; c <= hi - 2; c += BS) {
            for (int r = c + 2; r <= hi; ++r) {
                H[r + c * NB] = zero;
            }
        }
        __syncthreads();
        ++iter;
    }

    for (int idx = t; idx < nb * nb; idx += BS) {
        const int r = idx % nb;
        const int c = idx / nb;
        Tb[r + static_cast<size_t>(c) * ldT] = H[r + c * NB];
        Z[r + c * nb] = Q[r + c * NB];
    }
    if (t == 0) {
        *info = fail;
    }
}

/*-----------------------------------------------------------------------------
 * workspace of the divide and conquer driver, all device blocks are sized
 * for the full problem and reused on every recursion level
 *-----------------------------------------------------------------------------*/
template <typename T>
struct culme_schurWsT {
    /* device */
    T *W = nullptr;     /* sign iterate */
    T *P = nullptr;     /* spectral projector */
    T *G = nullptr;     /* random samples */
    T *B = nullptr;     /* sampled basis, becomes Qf in place */
    T *T1 = nullptr;    /* transform / panel scratch */
    T *Anext = nullptr; /* sign internals */
    double *Diff = nullptr;
    T *Inv = nullptr;
    T *tau = nullptr;
    T *Zblk = nullptr; /* base case Schur vectors */
    int *dInfo = nullptr;
    T *dQrWork = nullptr;
    int qrLwork = 0;
    culme_rbtInvWs<T> rbt; /* RBT inversion workspace of the sign iteration */
    /* host */
    T *hDiag = nullptr;
    int *hInfo = nullptr;
    uint64_t seed = 0x5DEECE66DULL;
};

/*-----------------------------------------------------------------------------
 * geqrf/orgqr dispatch (legacy typed cuSolver API)
 *-----------------------------------------------------------------------------*/
template <typename T>
struct culme_schurQr {
    static cusolverStatus_t bufferSize(cusolverDnHandle_t h, int m, T *A, T *tau, int *l1, int *l2) {
        cusolverStatus_t s;
        if constexpr (std::is_same_v<T, float>) {
            s = cusolverDnSgeqrf_bufferSize(h, m, m, A, m, l1);
            if (s != CUSOLVER_STATUS_SUCCESS) return s;
            return cusolverDnSorgqr_bufferSize(h, m, m, m, A, m, tau, l2);
        } else if constexpr (std::is_same_v<T, double>) {
            s = cusolverDnDgeqrf_bufferSize(h, m, m, A, m, l1);
            if (s != CUSOLVER_STATUS_SUCCESS) return s;
            return cusolverDnDorgqr_bufferSize(h, m, m, m, A, m, tau, l2);
        } else if constexpr (std::is_same_v<T, cuComplex>) {
            s = cusolverDnCgeqrf_bufferSize(h, m, m, A, m, l1);
            if (s != CUSOLVER_STATUS_SUCCESS) return s;
            return cusolverDnCungqr_bufferSize(h, m, m, m, A, m, tau, l2);
        } else {
            s = cusolverDnZgeqrf_bufferSize(h, m, m, A, m, l1);
            if (s != CUSOLVER_STATUS_SUCCESS) return s;
            return cusolverDnZungqr_bufferSize(h, m, m, m, A, m, tau, l2);
        }
    }
    static cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, T *A, int lda, T *tau, T *w, int lw, int *info) {
        if constexpr (std::is_same_v<T, float>) {
            return cusolverDnSgeqrf(h, m, m, A, lda, tau, w, lw, info);
        } else if constexpr (std::is_same_v<T, double>) {
            return cusolverDnDgeqrf(h, m, m, A, lda, tau, w, lw, info);
        } else if constexpr (std::is_same_v<T, cuComplex>) {
            return cusolverDnCgeqrf(h, m, m, A, lda, tau, w, lw, info);
        } else {
            return cusolverDnZgeqrf(h, m, m, A, lda, tau, w, lw, info);
        }
    }
    static cusolverStatus_t orgqr(cusolverDnHandle_t h, int m, T *A, int lda, const T *tau, T *w, int lw, int *info) {
        if constexpr (std::is_same_v<T, float>) {
            return cusolverDnSorgqr(h, m, m, m, A, lda, tau, w, lw, info);
        } else if constexpr (std::is_same_v<T, double>) {
            return cusolverDnDorgqr(h, m, m, m, A, lda, tau, w, lw, info);
        } else if constexpr (std::is_same_v<T, cuComplex>) {
            return cusolverDnCungqr(h, m, m, m, A, lda, tau, w, lw, info);
        } else {
            return cusolverDnZungqr(h, m, m, m, A, lda, tau, w, lw, info);
        }
    }
};

/*-----------------------------------------------------------------------------
 * sign function Newton iteration with determinantal scaling on the compact
 * mb x mb matrix ws.W (in place), returns 0 on success, 1 if an iterate is
 * singular (eigenvalues on the shift line), 2 without convergence
 *-----------------------------------------------------------------------------*/
template <typename T>
static int culme_schurSign(const int mb, culme_schurWsT<T> &ws) {
    using TR = culme_traits<T>;
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));
    cudaStream_t stream = culme_getStream();

    const double tol = 10.0 * std::sqrt(TR::eps);
    T *Acur = ws.W;
    T *Anext = ws.Anext;
    bool lastPass = false;
    double relPrev = 1.0;

    for (int it = 0; it < CULME_SCHURIT; ++it) {
        /* RBT inversion while far from convergence, pivoted for the final
         * quadratic steps to keep the projector quality */
        const bool accurate = lastPass || relPrev < 1e-4;
        double logdet = 0.0;
        const int sing = culme_rbtInvert<T>(mb, Acur, mb, ws.Inv, mb, accurate, &logdet, ws.rbt);
        if (sing < 0) {
            return -1;
        }
        if (sing > 0) {
            return 1;
        }
        double c = std::exp(logdet / mb);
        if (!std::isfinite(c) || c < 1e-100 || c > 1e100) {
            c = 1.0;
        }
        const T a1 = cm_fromReal<T>(0.5 / c);
        const T a2 = cm_fromReal<T>(0.5 * c);
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, mb, mb, &a1, Acur, mb, &a2, ws.Inv, mb, Anext, mb));

        /* convergence: ||Anext - Acur||_F / ||Anext||_F, fused one pass */
        CHECK_CULME(culme_diffNrm2<T>(static_cast<size_t>(mb) * mb, Anext, Acur, ws.Diff, stream));
        double hNrm[2];
        CHECK_CUDA(cudaMemcpyAsync(hNrm, ws.Diff, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        const double nrmDiff = std::sqrt(hNrm[0]);
        const double nrmA = std::sqrt(hNrm[1]);

        T *tmp = Acur;
        Acur = Anext;
        Anext = tmp;

        relPrev = (nrmA > 0) ? nrmDiff / nrmA : 1.0;
        if (lastPass) {
            if (Acur != ws.W) {
                CHECK_CUDA(cudaMemcpyAsync(ws.W, Acur, static_cast<size_t>(mb) * mb * sizeof(T), cudaMemcpyDeviceToDevice, stream));
            }
            return 0;
        }
        if (nrmA > 0 && nrmDiff <= tol * nrmA) {
            lastPass = true;
        }
    }
    return 2;
}

/*-----------------------------------------------------------------------------
 * base case: small block to (quasi-)triangular Schur form, outer panels
 * and Q updated
 *-----------------------------------------------------------------------------*/
template <typename T>
static int culme_schurBase(const int n, const int off, const int mb, T *T_, const int ldT,
                           T *Q, const int ldQ, culme_schurWsT<T> &ws) {
    using TR = culme_traits<T>;
    cublasHandle_t cublasH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, nullptr, nullptr));
    cudaStream_t stream = culme_getStream();
    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);
    const cublasOperation_t opH = TR::isComplex ? CUBLAS_OP_C : CUBLAS_OP_T;

    T *M = T_ + off + static_cast<size_t>(off) * ldT;
    if (mb == 1) {
        return 0;
    }
    constexpr int NB = culme_schurNbOf<T>();
    constexpr size_t smem = (2 * static_cast<size_t>(NB) * NB + NB) * sizeof(T);
    if constexpr (TR::isComplex) {
        static const cudaError_t attrRc = cudaFuncSetAttribute(culme_schurSmallKernelCplx<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        CHECK_CUDA(attrRc);
        culme_schurSmallKernelCplx<T><<<1, (NB < 80 ? NB : 80), smem, stream>>>(mb, M, ldT, ws.Zblk, ws.dInfo);
    } else {
        static const cudaError_t attrRc = cudaFuncSetAttribute(culme_schurSmallKernelReal<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        CHECK_CUDA(attrRc);
        culme_schurSmallKernelReal<T><<<1, NB, smem, stream>>>(mb, M, ldT, ws.Zblk, ws.dInfo);
    }
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaMemcpyAsync(ws.hInfo, ws.dInfo, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (*ws.hInfo != 0) {
        fprintf(stderr, "culme Error: the QR iteration of the base case did not converge in %s:%d\n", __FILE__, __LINE__);
        fflush(stderr);
        return 2;
    }

    /* T[0:off, blk] = T[0:off, blk] * Z, T[blk, end:] = Z^H * T[blk, end:],
     * Q[:, blk] = Q[:, blk] * Z */
    const int rest = n - off - mb;
    if (off > 0) {
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, off, mb, mb, &one,
                                     T_ + static_cast<size_t>(off) * ldT, ldT, ws.Zblk, mb, &zero, ws.T1, off));
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, off, mb, &one, ws.T1, off, &zero,
                                     T_ + static_cast<size_t>(off) * ldT, ldT, T_ + static_cast<size_t>(off) * ldT, ldT));
    }
    if (rest > 0) {
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, opH, CUBLAS_OP_N, mb, rest, mb, &one,
                                     ws.Zblk, mb, T_ + off + static_cast<size_t>(off + mb) * ldT, ldT, &zero, ws.T1, mb));
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, mb, rest, &one, ws.T1, mb, &zero,
                                     T_ + off + static_cast<size_t>(off + mb) * ldT, ldT, T_ + off + static_cast<size_t>(off + mb) * ldT, ldT));
    }
    CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, n, mb, mb, &one,
                                 Q + static_cast<size_t>(off) * ldQ, ldQ, ws.Zblk, mb, &zero, ws.T1, n));
    CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, n, mb, &one, ws.T1, n, &zero,
                                 Q + static_cast<size_t>(off) * ldQ, ldQ, Q + static_cast<size_t>(off) * ldQ, ldQ));
    return 0;
}

/*-----------------------------------------------------------------------------
 * one divide step on T[off:off+mb, off:off+mb], recurses on the halves
 *-----------------------------------------------------------------------------*/
template <typename T>
static int culme_schurRecurse(const int n, const int off, const int mb, T *T_, const int ldT,
                              T *Q, const int ldQ, culme_schurWsT<T> &ws) {
    using TR = culme_traits<T>;
    /* the base case size is tunable up to the kernel capacity
     * (CULME_SCHUR_NB), the kernel buffers stay sized for the capacity */
    {
        int nbCap = culme_tuning().schurNB;
        nbCap = (nbCap < culme_schurNbOf<T>()) ? nbCap : culme_schurNbOf<T>();
        if (mb <= nbCap) {
            return culme_schurBase<T>(n, off, mb, T_, ldT, Q, ldQ, ws);
        }
    }
    cublasHandle_t cublasH = nullptr;
    cusolverDnHandle_t cusolverH = nullptr;
    CHECK_CULME(culme_getHandles(&cublasH, &cusolverH, nullptr));
    cudaStream_t stream = culme_getStream();
    const T one = cm_fromReal<T>(1.0);
    const T zero = cm_fromReal<T>(0.0);
    const T mhalf = cm_fromReal<T>(-0.5);
    const cublasOperation_t opH = TR::isComplex ? CUBLAS_OP_C : CUBLAS_OP_T;

    T *M = T_ + off + static_cast<size_t>(off) * ldT;

    /* fetch the diagonal of the active block to the host */
    auto loadDiag = [&](const T *src, const int ld) -> int {
        CHECK_CUDA(cudaMemcpy2DAsync(ws.hDiag, sizeof(T), src, (static_cast<size_t>(ld) + 1) * sizeof(T),
                                     sizeof(T), mb, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        return 0;
    };

    double cand[CULME_SCHURSHIFTS];

    /* compact norm of the active block for the accept threshold */
    double nrmM = 0.0;
    {
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, mb, mb, &one, M, ldT, &zero, ws.T1, mb, ws.T1, mb));
        typename TR::S nrm = 0;
        CHECK_CUBLAS(TR::cublasXnrm2(cublasH, mb * mb, ws.T1, &nrm));
        nrmM = static_cast<double>(nrm);
    }
    /* accept threshold of the off-diagonal block after a divide step, tight
     * enough that a sloppy projector triggers a retry with the next shift
     * instead of a large backward error */
    const double splitTol = 1e4 * TR::eps * ((nrmM > 1.0) ? nrmM : 1.0);

    /* trySplit consumes ws.W (the matrix whose sign function separates the
     * spectrum, any polynomial in M so the invariant subspaces transfer),
     * applies the orthogonal transform and recurses on both halves
     * returns 1 on success (*prc holds the result), 0 to try the next
     * shift, < 0 on errors */
    auto trySplit = [&](int *prc) -> int {
        const int src = culme_schurSign<T>(mb, ws);
        if (src < 0) {
            return -1;
        }
        if (src != 0) {
            return 0; /* eigenvalues on the shift line or no convergence */
        }

        /* rank of P = (I - S)/2 from trace(S) */
        CHECK_CULME(loadDiag(ws.W, mb));
        double tr = 0.0;
        for (int i = 0; i < mb; ++i) {
            if constexpr (TR::isComplex) {
                tr += static_cast<double>(ws.hDiag[i].x);
            } else {
                tr += static_cast<double>(ws.hDiag[i]);
            }
        }
        const int k = static_cast<int>(std::lround(0.5 * (mb - tr)));
        if (k <= 0 || k >= mb) {
            return 0; /* all eigenvalues on one side, try the next shift */
        }

        /* P = (I - S)/2 */
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, mb, mb, &mhalf, ws.W, mb, &zero, ws.P, mb, ws.P, mb));
        culme_schurShiftDiagKernel<T><<<(mb + 255) / 256, 256, 0, stream>>>(mb, ws.P, mb, cm_fromReal<T>(0.5));
        CHECK_CUDA(cudaGetLastError());

        /* randomized sample B = P * G, Householder QR, Qf = full Q in B */
        ws.seed += 0x9E3779B97F4A7C15ULL;
        culme_schurRandKernel<T><<<256, 256, 0, stream>>>(static_cast<size_t>(mb) * mb, ws.G, ws.seed);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, mb, mb, mb, &one, ws.P, mb, ws.G, mb, &zero, ws.B, mb));
        CHECK_CUSOLVER(culme_schurQr<T>::geqrf(cusolverH, mb, ws.B, mb, ws.tau, ws.dQrWork, ws.qrLwork, ws.dInfo));
        CHECK_CUSOLVER(culme_schurQr<T>::orgqr(cusolverH, mb, ws.B, mb, ws.tau, ws.dQrWork, ws.qrLwork, ws.dInfo));

        /* M := Qf^H M Qf */
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, opH, CUBLAS_OP_N, mb, mb, mb, &one, ws.B, mb, M, ldT, &zero, ws.T1, mb));
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, mb, mb, mb, &one, ws.T1, mb, ws.B, mb, &zero, ws.W, mb));
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, mb, mb, &one, ws.W, mb, &zero, M, ldT, M, ldT));

        /* outer panels and accumulated Q */
        const int rest = n - off - mb;
        if (off > 0) {
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, off, mb, mb, &one,
                                         T_ + static_cast<size_t>(off) * ldT, ldT, ws.B, mb, &zero, ws.T1, off));
            CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, off, mb, &one, ws.T1, off, &zero,
                                         T_ + static_cast<size_t>(off) * ldT, ldT, T_ + static_cast<size_t>(off) * ldT, ldT));
        }
        if (rest > 0) {
            CHECK_CUBLAS(TR::cublasXgemm(cublasH, opH, CUBLAS_OP_N, mb, rest, mb, &one,
                                         ws.B, mb, T_ + off + static_cast<size_t>(off + mb) * ldT, ldT, &zero, ws.T1, mb));
            CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, mb, rest, &one, ws.T1, mb, &zero,
                                         T_ + off + static_cast<size_t>(off + mb) * ldT, ldT, T_ + off + static_cast<size_t>(off + mb) * ldT, ldT));
        }
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, n, mb, mb, &one,
                                     Q + static_cast<size_t>(off) * ldQ, ldQ, ws.B, mb, &zero, ws.T1, n));
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, n, mb, &one, ws.T1, n, &zero,
                                     Q + static_cast<size_t>(off) * ldQ, ldQ, Q + static_cast<size_t>(off) * ldQ, ldQ));

        /* split quality ||M21||_F against the tolerance, then zero M21 */
        const int k2 = mb - k;
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, k2, k, &one, M + k, ldT, &zero, ws.T1, k2, ws.T1, k2));
        typename TR::S nrm21 = 0;
        CHECK_CUBLAS(TR::cublasXnrm2(cublasH, k2 * k, ws.T1, &nrm21));
        if (static_cast<double>(nrm21) > splitTol) {
            /* the transform was orthogonal and stays applied, retry with
             * the next shift on the rotated block */
            return 0;
        }
        CHECK_CUDA(cudaMemset2DAsync(M + k, static_cast<size_t>(ldT) * sizeof(T), 0,
                                     static_cast<size_t>(k2) * sizeof(T), k, stream));

        CHECK_CULME(culme_schurRecurse<T>(n, off, k, T_, ldT, Q, ldQ, ws));
        *prc = culme_schurRecurse<T>(n, off + k, k2, T_, ldT, Q, ldQ, ws);
        return 1;
    };

    /* shift candidates of one diagonal component: midpoints of the largest
     * gaps of the inner half of the sorted diagonal values, a split line
     * through a sparse region keeps the sign iteration away from the
     * eigenvalues (proxied by the diagonal values, after failed rotations
     * the diagonal approaches the spectrum and a shift directly on a value
     * would be nearly singular) */
    std::vector<double> dv(mb);
    auto quartiles = [&](const int cmp, double *out) {
        for (int i = 0; i < mb; ++i) {
            if constexpr (TR::isComplex) {
                dv[i] = (cmp == 0) ? static_cast<double>(ws.hDiag[i].x) : static_cast<double>(ws.hDiag[i].y);
            } else {
                dv[i] = static_cast<double>(ws.hDiag[i]);
            }
        }
        std::sort(dv.begin(), dv.end());
        const double spread = dv[mb - 1] - dv[0];
        std::vector<std::pair<double, int>> gaps;
        const int lo = mb / 4;
        const int hi = std::min((3 * mb) / 4, mb - 2);
        for (int i = lo; i <= hi; ++i) {
            gaps.emplace_back(dv[i + 1] - dv[i], i);
        }
        std::sort(gaps.rbegin(), gaps.rend());
        for (int j = 0; j < CULME_SCHURSHIFTS; ++j) {
            if (j < static_cast<int>(gaps.size())) {
                const int gi = gaps[j].second;
                out[j] = 0.5 * (dv[gi] + dv[gi + 1]);
            } else {
                out[j] = dv[mb / 2] + ((j % 2) ? 0.25 : -0.25) * spread;
            }
        }
    };

    /* stage 1: vertical lines, S = sign(M - sigma I) splits by Re(lambda) */
    CHECK_CULME(loadDiag(M, ldT));
    quartiles(0, cand);
    for (int attempt = 0; attempt < CULME_SCHURSHIFTS; ++attempt) {
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, mb, mb, &one, M, ldT, &zero, ws.W, mb, ws.W, mb));
        culme_schurShiftDiagKernel<T><<<(mb + 255) / 256, 256, 0, stream>>>(mb, ws.W, mb, cm_fromReal<T>(-cand[attempt]));
        CHECK_CUDA(cudaGetLastError());
        int rc = 0;
        const int done = trySplit(&rc);
        if (done < 0) {
            return done;
        }
        if (done) {
            return rc;
        }
    }

    /* stage 1b (complex types): horizontal lines, the spectrum of
     * -i (M - i tau I) has real part Im(lambda) - tau */
    if constexpr (TR::isComplex) {
        CHECK_CULME(loadDiag(M, ldT));
        quartiles(1, cand);
        for (int attempt = 0; attempt < CULME_SCHURSHIFTS; ++attempt) {
            T mi = zero; /* -i */
            mi.y = -1;
            CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, mb, mb, &mi, M, ldT, &zero, ws.W, mb, ws.W, mb));
            /* -i (M - i tau I) = -i M - tau I */
            culme_schurShiftDiagKernel<T><<<(mb + 255) / 256, 256, 0, stream>>>(mb, ws.W, mb, cm_fromReal<T>(-cand[attempt]));
            CHECK_CUDA(cudaGetLastError());
            int rc = 0;
            const int done = trySplit(&rc);
            if (done < 0) {
                return done;
            }
            if (done) {
                return rc;
            }
        }
    }

    /* stage 2: spectra clustered around one point direction are separated
     * through N = (M - a I)^2: real types with eigenvalues a +- i b on one
     * vertical line map to the real values -b^2 (in general (x + i y)^2 =
     * x^2 - y^2 + 2 i x y with x ~ 0 on the cluster line), N is a
     * polynomial in M so sign splits of N yield invariant subspaces of M,
     * conjugate pairs map to the same point and stay together (the real
     * Schur form keeps them in one 2x2 block anyway)
     * the shift candidates are drawn from the diagonal of N like in stage
     * 1, N is rebuilt per attempt because failed attempts rotate M */
    for (int attempt = 0; attempt < CULME_SCHURSHIFTS; ++attempt) {
        /* a = component wise median of the current diagonal */
        CHECK_CULME(loadDiag(M, ldT));
        T a = zero;
        {
            double q[CULME_SCHURSHIFTS];
            quartiles(0, q);
            if constexpr (TR::isComplex) {
                double qi[CULME_SCHURSHIFTS];
                quartiles(1, qi);
                a.x = static_cast<decltype(a.x)>(q[0]);
                a.y = static_cast<decltype(a.y)>(qi[0]);
            } else {
                a = static_cast<T>(q[0]);
            }
        }

        /* N = (M - a I)^2 into ws.W */
        CHECK_CUBLAS(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, mb, mb, &one, M, ldT, &zero, ws.T1, mb, ws.T1, mb));
        culme_schurShiftDiagKernel<T><<<(mb + 255) / 256, 256, 0, stream>>>(mb, ws.T1, mb, cm_neg(a));
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUBLAS(TR::cublasXgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, mb, mb, mb, &one, ws.T1, mb, ws.T1, mb, &zero, ws.W, mb));

        /* shift candidates from the diagonal of N */
        CHECK_CULME(loadDiag(ws.W, mb));
        quartiles(0, cand);
        culme_schurShiftDiagKernel<T><<<(mb + 255) / 256, 256, 0, stream>>>(mb, ws.W, mb, cm_fromReal<T>(-cand[attempt]));
        CHECK_CUDA(cudaGetLastError());
        int rc = 0;
        const int done = trySplit(&rc);
        if (done < 0) {
            return done;
        }
        if (done) {
            return rc;
        }
    }

    fprintf(stderr, "culme Error: no shift could split the spectrum of a %d x %d block (highly clustered eigenvalues) in %s:%d\n", mb, mb, __FILE__, __LINE__);
    fflush(stderr);
    return 3;
}

/*-----------------------------------------------------------------------------
 * workspace sizes and the public driver
 *-----------------------------------------------------------------------------*/
template <typename T>
static int culme_schurBufferSizeT(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {
    culme_arena da{};
    culme_arena ha{};
    const size_t mm = static_cast<size_t>(m) * m;
    da.take<T>(mm);                                  /* W */
    da.take<T>(mm);                                  /* P */
    da.take<T>(mm);                                  /* G */
    da.take<T>(mm);                                  /* B */
    da.take<T>(mm);                                  /* T1 */
    da.take<T>(mm);                                  /* Anext */
    da.take<double>(2);                              /* fused norms */
    da.take<T>(mm);                                  /* Inv */
    da.take<T>(m);                                   /* tau */
    da.take<T>(CULME_SCHURNB * CULME_SCHURNB);       /* Zblk */
    da.take<int>(2);                                 /* dInfo */
    culme_rbtInvWsBufferSize<T>(m, &da, &ha);
    cusolverDnHandle_t cusolverH = nullptr;
    CHECK_CULME(culme_getHandles(nullptr, &cusolverH, nullptr));
    int lgeqrf = 0;
    int lorgqr = 0;
    CHECK_CUSOLVER(culme_schurQr<T>::bufferSize(cusolverH, (m > 1 ? m : 1), nullptr, nullptr, &lgeqrf, &lorgqr));
    const int lqr = (lgeqrf > lorgqr) ? lgeqrf : lorgqr;
    da.take<T>(static_cast<size_t>(lqr));
    ha.take<T>(m); /* hDiag */
    ha.take<int>(2);
    *d_bufferSize = da.off + 256;
    *h_bufferSize = ha.off + 256;
    return 0;
}

template <typename T>
static int culme_schurT(const int m, T *d_A, const int ldA, T *d_Q, const int ldQ, void *d_buffer, void *h_buffer) {
    if (m < 0 || ldA < (m > 1 ? m : 1) || ldQ < (m > 1 ? m : 1)) {
        return -1;
    }
    if (m == 0) {
        return 0;
    }
    cudaStream_t stream = culme_getStream();
    cusolverDnHandle_t cusolverH = nullptr;
    CHECK_CULME(culme_getHandles(nullptr, &cusolverH, nullptr));

    culme_arena da{reinterpret_cast<unsigned char *>(d_buffer), 0};
    culme_arena ha{reinterpret_cast<unsigned char *>(h_buffer), 0};
    culme_schurWsT<T> ws;
    ws.seed = culme_drawSeed();
    const size_t mm = static_cast<size_t>(m) * m;
    ws.W = da.take<T>(mm);
    ws.P = da.take<T>(mm);
    ws.G = da.take<T>(mm);
    ws.B = da.take<T>(mm);
    ws.T1 = da.take<T>(mm);
    ws.Anext = da.take<T>(mm);
    ws.Diff = da.take<double>(2);
    ws.Inv = da.take<T>(mm);
    ws.tau = da.take<T>(m);
    ws.Zblk = da.take<T>(CULME_SCHURNB * CULME_SCHURNB);
    ws.dInfo = da.take<int>(2);
    CHECK_CULME(culme_rbtInvWsInit<T>(m, ws.rbt, da, ha));
    {
        int lgeqrf = 0;
        int lorgqr = 0;
        CHECK_CUSOLVER(culme_schurQr<T>::bufferSize(cusolverH, m, nullptr, nullptr, &lgeqrf, &lorgqr));
        ws.qrLwork = (lgeqrf > lorgqr) ? lgeqrf : lorgqr;
        ws.dQrWork = da.take<T>(static_cast<size_t>(ws.qrLwork));
    }
    ws.hDiag = ha.take<T>(m);
    ws.hInfo = ha.take<int>(2);

    CHECK_CULME(culme_setEye<T>(m, d_Q, ldQ, stream));
    return culme_schurRecurse<T>(m, 0, m, d_A, ldA, d_Q, ldQ, ws);
}

/*-----------------------------------------------------------------------------
 * C API, one wrapper block stamped over the four precision prefixes
 *-----------------------------------------------------------------------------*/
#define CULME_C_API(P, T)                                                                                              \
    int culme_##P##SchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize) {                          \
        if (m < 0 || !d_bufferSize || !h_bufferSize) {                                                                 \
            return -1;                                                                                                 \
        }                                                                                                              \
        return culme_schurBufferSizeT<T>(m, d_bufferSize, h_bufferSize);                                               \
    }                                                                                                                  \
    int culme_##P##Schur(const int m, T *d_A, const int ldA, T *d_Q, const int ldQ, void *d_buffer, void *h_buffer) {  \
        return culme_schurT<T>(m, d_A, ldA, d_Q, ldQ, d_buffer, h_buffer);                                             \
    }

CULME_INSTANTIATE_API(CULME_C_API)
