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

/* accuracy evaluation of the experimental Schur prototype (M7)
 * checks the backward error ||A - Q T Q^T||_F / ||A||_F, the orthogonality
 * ||Q^T Q - I||_F / sqrt(m), the quasi-triangular structure of T and, where
 * the spectrum is known by construction, the eigenvalues read off T */

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <type_traits>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "culme.h"

#define CHECK(call)                                                          \
    do {                                                                     \
        const cudaError_t err = (call);                                      \
        if (err != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %d at %s:%d\n", err, __FILE__, __LINE__); \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

static uint64_t rngState = 0x243F6A8885A308D3ULL;

static double drand() {
    rngState ^= rngState << 13;
    rngState ^= rngState >> 7;
    rngState ^= rngState << 17;
    return static_cast<double>(rngState >> 11) * (1.0 / 9007199254740992.0) - 0.5;
}

/* A = H1 H2 M H2 H1 with Householder reflectors Hi = I - 2 v v^T applies an
 * orthogonal similarity, used to hide a constructed spectrum */
static void orthSimilarity(const int m, std::vector<double> &A) {
    std::vector<double> v(m), w(m);
    for (int pass = 0; pass < 2; ++pass) {
        double nrm2 = 0.0;
        for (int i = 0; i < m; ++i) {
            v[i] = drand();
            nrm2 += v[i] * v[i];
        }
        const double beta = 2.0 / nrm2;
        /* rows: A = (I - beta v v^T) A */
        for (int c = 0; c < m; ++c) {
            double s = 0.0;
            for (int r = 0; r < m; ++r) {
                s += v[r] * A[r + static_cast<size_t>(c) * m];
            }
            s *= beta;
            for (int r = 0; r < m; ++r) {
                A[r + static_cast<size_t>(c) * m] -= s * v[r];
            }
        }
        /* cols: A = A (I - beta v v^T) */
        for (int r = 0; r < m; ++r) {
            double s = 0.0;
            for (int c = 0; c < m; ++c) {
                s += A[r + static_cast<size_t>(c) * m] * v[c];
            }
            s *= beta;
            for (int c = 0; c < m; ++c) {
                A[r + static_cast<size_t>(c) * m] -= s * v[c];
            }
        }
    }
}

struct result {
    int rc = 0;
    double bwerr = 0.0;
    double orth = 0.0;
    bool quasiTri = false;
    std::vector<double> evRe; /* eigenvalues read off T */
    std::vector<double> evIm;
    float ms = 0.0f;
};

static result runSchur(const int m, const std::vector<double> &hA, cublasHandle_t cublasH) {
    result res;
    const size_t bytes = static_cast<size_t>(m) * m * sizeof(double);
    double *dA = nullptr, *dA0 = nullptr, *dQ = nullptr, *dW = nullptr;
    CHECK(cudaMalloc(&dA, bytes));
    CHECK(cudaMalloc(&dA0, bytes));
    CHECK(cudaMalloc(&dQ, bytes));
    CHECK(cudaMalloc(&dW, bytes));
    CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dA0, dA, bytes, cudaMemcpyDeviceToDevice));

    size_t dB = 0, hB = 0;
    if (culme_dSchurBufferSize(m, &dB, &hB) != 0) {
        fprintf(stderr, "bufferSize failed\n");
        exit(1);
    }
    void *dBuf = nullptr;
    void *hBuf = malloc(hB);
    CHECK(cudaMalloc(&dBuf, dB));

    cudaEvent_t ev0, ev1;
    CHECK(cudaEventCreate(&ev0));
    CHECK(cudaEventCreate(&ev1));
    CHECK(cudaEventRecord(ev0));
    res.rc = culme_dSchur(m, dA, m, dQ, m, dBuf, hBuf);
    CHECK(cudaEventRecord(ev1));
    CHECK(cudaEventSynchronize(ev1));
    CHECK(cudaEventElapsedTime(&res.ms, ev0, ev1));
    CHECK(cudaEventDestroy(ev0));
    CHECK(cudaEventDestroy(ev1));

    if (res.rc == 0) {
        const double one = 1.0;
        const double zero = 0.0;
        const double mone = -1.0;
        double nrmA = 0.0;
        cublasDnrm2(cublasH, m * m, dA0, 1, &nrmA);
        /* W = Q T, A0 := Q T Q^T - A0 */
        cublasDgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, m, &one, dQ, m, dA, m, &zero, dW, m);
        cublasDgemm(cublasH, CUBLAS_OP_N, CUBLAS_OP_T, m, m, m, &one, dW, m, dQ, m, &mone, dA0, m);
        double nrmR = 0.0;
        cublasDnrm2(cublasH, m * m, dA0, 1, &nrmR);
        res.bwerr = nrmR / ((nrmA > 0) ? nrmA : 1.0);

        /* W = Q^T Q, orthogonality on the host */
        cublasDgemm(cublasH, CUBLAS_OP_T, CUBLAS_OP_N, m, m, m, &one, dQ, m, dQ, m, &zero, dW, m);
        std::vector<double> hW(static_cast<size_t>(m) * m), hT(static_cast<size_t>(m) * m);
        CHECK(cudaMemcpy(hW.data(), dW, bytes, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(hT.data(), dA, bytes, cudaMemcpyDeviceToHost));
        double s = 0.0;
        for (int c = 0; c < m; ++c) {
            for (int r = 0; r < m; ++r) {
                const double v = hW[r + static_cast<size_t>(c) * m] - ((r == c) ? 1.0 : 0.0);
                s += v * v;
            }
        }
        res.orth = std::sqrt(s) / std::sqrt(static_cast<double>(m));

        /* quasi-triangular: zeros below the first subdiagonal and no two
         * consecutive nonzero subdiagonal entries, read the eigenvalues */
        res.quasiTri = true;
        for (int c = 0; c < m; ++c) {
            for (int r = c + 2; r < m; ++r) {
                if (hT[r + static_cast<size_t>(c) * m] != 0.0) {
                    res.quasiTri = false;
                }
            }
        }
        for (int i = 0; i + 2 < m; ++i) {
            if (hT[i + 1 + static_cast<size_t>(i) * m] != 0.0 && hT[i + 2 + static_cast<size_t>(i + 1) * m] != 0.0) {
                res.quasiTri = false;
            }
        }
        for (int i = 0; i < m;) {
            if (i + 1 < m && hT[i + 1 + static_cast<size_t>(i) * m] != 0.0) {
                const double a = hT[i + static_cast<size_t>(i) * m];
                const double b = hT[i + static_cast<size_t>(i + 1) * m];
                const double c = hT[i + 1 + static_cast<size_t>(i) * m];
                const double d = hT[i + 1 + static_cast<size_t>(i + 1) * m];
                const double mu = 0.5 * (a + d);
                const double disc = 0.25 * (a - d) * (a - d) + b * c;
                if (disc >= 0.0) { /* real pair left in a 2x2 block */
                    const double r = std::sqrt(disc);
                    res.evRe.push_back(mu + r);
                    res.evIm.push_back(0.0);
                    res.evRe.push_back(mu - r);
                    res.evIm.push_back(0.0);
                } else {
                    const double w = std::sqrt(-disc);
                    res.evRe.push_back(mu);
                    res.evIm.push_back(w);
                    res.evRe.push_back(mu);
                    res.evIm.push_back(-w);
                }
                i += 2;
            } else {
                res.evRe.push_back(hT[i + static_cast<size_t>(i) * m]);
                res.evIm.push_back(0.0);
                ++i;
            }
        }
    }

    free(hBuf);
    CHECK(cudaFree(dBuf));
    CHECK(cudaFree(dW));
    CHECK(cudaFree(dQ));
    CHECK(cudaFree(dA0));
    CHECK(cudaFree(dA));
    return res;
}

/*-----------------------------------------------------------------------------
 * type generic accuracy check of the s/c/z variants: random dense matrix,
 * host side residual || A - Q T Q^H ||_F / || A ||_F, orthogonality
 * || Q^H Q - I ||_F / sqrt(m) and the (quasi-)triangular structure of T
 *-----------------------------------------------------------------------------*/
template <typename T>
struct schurApi;

#define SCHUR_API(T, P)                                                                                                          \
    template <>                                                                                                                  \
    struct schurApi<T> {                                                                                                         \
        static const char *name() { return #P; }                                                                                \
        static int bufferSize(int m, size_t *d, size_t *h) { return culme_##P##SchurBufferSize(m, d, h); }                       \
        static int schur(int m, T *A, int la, T *Q, int lq, void *db, void *hb) { return culme_##P##Schur(m, A, la, Q, lq, db, hb); } \
    };

SCHUR_API(float, s)
SCHUR_API(cuComplex, c)
SCHUR_API(cuDoubleComplex, z)

/* hide a constructed complex spectrum behind two unitary Householder passes */
static void unitarySimilarity(const int m, std::vector<std::complex<double>> &A) {
    using cd = std::complex<double>;
    std::vector<cd> v(m);
    for (int pass = 0; pass < 2; ++pass) {
        double nrm2 = 0.0;
        for (int i = 0; i < m; ++i) {
            v[i] = cd(drand(), drand());
            nrm2 += std::norm(v[i]);
        }
        const double beta = 2.0 / nrm2;
        /* rows: A = (I - beta v v^H) A */
        for (int c = 0; c < m; ++c) {
            cd s = 0.0;
            for (int r = 0; r < m; ++r) {
                s += std::conj(v[r]) * A[r + static_cast<size_t>(c) * m];
            }
            s *= beta;
            for (int r = 0; r < m; ++r) {
                A[r + static_cast<size_t>(c) * m] -= s * v[r];
            }
        }
        /* cols: A = A (I - beta v v^H) */
        for (int r = 0; r < m; ++r) {
            cd s = 0.0;
            for (int c = 0; c < m; ++c) {
                s += A[r + static_cast<size_t>(c) * m] * v[c];
            }
            s *= beta;
            for (int c = 0; c < m; ++c) {
                A[r + static_cast<size_t>(c) * m] -= s * std::conj(v[c]);
            }
        }
    }
}

template <typename T>
static int runSchurT(const int m, const double tolBw, const double tolOrth,
                     const std::vector<std::complex<double>> *A0 = nullptr, const char *label = "random") {
    using cd = std::complex<double>;
    constexpr bool isC = std::is_same<T, cuComplex>::value || std::is_same<T, cuDoubleComplex>::value;

    std::vector<cd> A(static_cast<size_t>(m) * m);
    if (A0 != nullptr) {
        A = *A0;
    } else {
        for (auto &x : A) {
            x = cd(drand(), isC ? drand() : 0.0);
        }
    }
    /* host -> T */
    std::vector<T> hA(static_cast<size_t>(m) * m);
    for (size_t i = 0; i < hA.size(); ++i) {
        if constexpr (std::is_same<T, float>::value) {
            hA[i] = static_cast<float>(A[i].real());
        } else if constexpr (std::is_same<T, cuComplex>::value) {
            hA[i] = make_cuComplex(static_cast<float>(A[i].real()), static_cast<float>(A[i].imag()));
        } else {
            hA[i] = make_cuDoubleComplex(A[i].real(), A[i].imag());
        }
    }

    const size_t bytes = hA.size() * sizeof(T);
    T *dA = nullptr, *dQ = nullptr;
    CHECK(cudaMalloc(&dA, bytes));
    CHECK(cudaMalloc(&dQ, bytes));
    CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    size_t dB = 0, hB = 0;
    if (schurApi<T>::bufferSize(m, &dB, &hB) != 0) {
        fprintf(stderr, "bufferSize failed\n");
        exit(1);
    }
    void *dBuf = nullptr;
    void *hBuf = malloc(hB);
    CHECK(cudaMalloc(&dBuf, dB));
    const int rc = schurApi<T>::schur(m, dA, m, dQ, m, dBuf, hBuf);

    double bwerr = 1.0;
    double orth = 1.0;
    bool tri = false;
    if (rc == 0) {
        std::vector<T> hT(hA.size()), hQ(hA.size());
        CHECK(cudaMemcpy(hT.data(), dA, bytes, cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(hQ.data(), dQ, bytes, cudaMemcpyDeviceToHost));
        auto toCd = [&](const T &v) -> cd {
            if constexpr (std::is_same<T, float>::value) {
                return cd(v, 0.0);
            } else {
                return cd(v.x, v.y);
            }
        };
        std::vector<cd> Tm(hA.size()), Qm(hA.size()), W(hA.size());
        for (size_t i = 0; i < hA.size(); ++i) {
            Tm[i] = toCd(hT[i]);
            Qm[i] = toCd(hQ[i]);
        }
        /* W = Q * T */
        for (int c = 0; c < m; ++c) {
            for (int r = 0; r < m; ++r) {
                cd s = 0.0;
                for (int k = 0; k < m; ++k) {
                    s += Qm[r + static_cast<size_t>(k) * m] * Tm[k + static_cast<size_t>(c) * m];
                }
                W[r + static_cast<size_t>(c) * m] = s;
            }
        }
        /* bwerr = || A - W Q^H || / || A ||, orth = || Q^H Q - I || / sqrt(m) */
        double nrmA = 0.0, nrmR = 0.0, nrmO = 0.0;
        for (int c = 0; c < m; ++c) {
            for (int r = 0; r < m; ++r) {
                cd s = 0.0;
                cd o = 0.0;
                for (int k = 0; k < m; ++k) {
                    s += W[r + static_cast<size_t>(k) * m] * std::conj(Qm[c + static_cast<size_t>(k) * m]);
                    o += std::conj(Qm[k + static_cast<size_t>(r) * m]) * Qm[k + static_cast<size_t>(c) * m];
                }
                const cd dR = A[r + static_cast<size_t>(c) * m] - s;
                const cd dO = o - ((r == c) ? cd(1.0) : cd(0.0));
                nrmA += std::norm(A[r + static_cast<size_t>(c) * m]);
                nrmR += std::norm(dR);
                nrmO += std::norm(dO);
            }
        }
        bwerr = std::sqrt(nrmR) / ((nrmA > 0) ? std::sqrt(nrmA) : 1.0);
        orth = std::sqrt(nrmO) / std::sqrt(static_cast<double>(m));
        /* structure: complex strictly triangular, real quasi-triangular */
        tri = true;
        for (int c = 0; c < m; ++c) {
            for (int r = c + (isC ? 1 : 2); r < m; ++r) {
                if (std::abs(Tm[r + static_cast<size_t>(c) * m]) != 0.0) {
                    tri = false;
                }
            }
        }
        if (!isC) {
            for (int i = 0; i + 2 < m; ++i) {
                if (std::abs(Tm[i + 1 + static_cast<size_t>(i) * m]) != 0.0 && std::abs(Tm[i + 2 + static_cast<size_t>(i + 1) * m]) != 0.0) {
                    tri = false;
                }
            }
        }
    }
    free(hBuf);
    CHECK(cudaFree(dBuf));
    CHECK(cudaFree(dQ));
    CHECK(cudaFree(dA));

    const bool ok = (rc == 0) && (bwerr < tolBw) && (orth < tolOrth) && tri;
    printf("%s %-9s m = %4d  rc = %d  bwerr = %8.2e  orth = %8.2e  tri = %d  %s\n",
           schurApi<T>::name(), label, m, rc, bwerr, orth, tri, ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}

int main() {
    cublasHandle_t cublasH = nullptr;
    cublasCreate(&cublasH);
    int failed = 0;
    const double tolBw = 1e-11;
    const double tolOrth = 1e-12;

    printf("culme Schur prototype evaluation (double, real)\n");

    /* 1. random dense matrices, the sizes cover the trivial cases (1, 2),
     * tiny and odd sizes, both sides of the base case block (NB = 80) and
     * larger sizes that take several recursion levels */
    for (const int m : {1, 2, 3, 4, 5, 7, 11, 17, 33, 53, 64, 79, 80, 81, 97, 127, 161, 200, 331, 500, 1000, 2000}) {
        std::vector<double> A(static_cast<size_t>(m) * m);
        for (auto &x : A) {
            x = drand();
        }
        const result r = runSchur(m, A, cublasH);
        const bool ok = (r.rc == 0) && (r.bwerr < tolBw) && (r.orth < tolOrth) && r.quasiTri;
        failed += !ok;
        printf("random      m = %4d  rc = %d  bwerr = %8.2e  orth = %8.2e  quasiTri = %d  time = %8.2f ms  %s\n",
               m, r.rc, r.bwerr, r.orth, r.quasiTri, r.ms, ok ? "PASSED" : "FAILED");
    }

    /* 2. symmetric matrix (real spectrum) */
    {
        const int m = 300;
        std::vector<double> A(static_cast<size_t>(m) * m);
        for (int c = 0; c < m; ++c) {
            for (int r = 0; r <= c; ++r) {
                const double v = drand();
                A[r + static_cast<size_t>(c) * m] = v;
                A[c + static_cast<size_t>(r) * m] = v;
            }
        }
        const result r = runSchur(m, A, cublasH);
        double maxIm = 0.0;
        for (const double v : r.evIm) {
            maxIm = std::max(maxIm, std::fabs(v));
        }
        const bool ok = (r.rc == 0) && (r.bwerr < tolBw) && (r.orth < tolOrth) && r.quasiTri && (maxIm == 0.0);
        failed += !ok;
        printf("symmetric   m = %4d  rc = %d  bwerr = %8.2e  orth = %8.2e  quasiTri = %d  maxIm = %8.2e  %s\n",
               m, r.rc, r.bwerr, r.orth, r.quasiTri, maxIm, ok ? "PASSED" : "FAILED");
    }

    /* 3. known real spectrum: A = U D U^T with separated diagonal D */
    {
        const int m = 256;
        std::vector<double> A(static_cast<size_t>(m) * m, 0.0);
        std::vector<double> ev(m);
        for (int i = 0; i < m; ++i) {
            ev[i] = -2.0 + 4.0 * i / (m - 1); /* separated in [-2, 2] */
            A[i + static_cast<size_t>(i) * m] = ev[i];
        }
        orthSimilarity(m, A);
        result r = runSchur(m, A, cublasH);
        double maxDiff = 0.0;
        if (r.rc == 0) {
            std::sort(r.evRe.begin(), r.evRe.end());
            for (int i = 0; i < m; ++i) {
                maxDiff = std::max(maxDiff, std::fabs(r.evRe[i] - ev[i]));
            }
        }
        const bool ok = (r.rc == 0) && (r.bwerr < tolBw) && (r.orth < tolOrth) && r.quasiTri && (maxDiff < 1e-8);
        failed += !ok;
        printf("known evs   m = %4d  rc = %d  bwerr = %8.2e  orth = %8.2e  quasiTri = %d  evdiff = %8.2e  %s\n",
               m, r.rc, r.bwerr, r.orth, r.quasiTri, maxDiff, ok ? "PASSED" : "FAILED");
    }

    /* 4. known complex pairs: block diagonal rotation blocks, hidden by an
     * orthogonal similarity */
    {
        const int m = 128;
        std::vector<double> A(static_cast<size_t>(m) * m, 0.0);
        for (int i = 0; i < m / 2; ++i) {
            const double re = -1.0 + 2.0 * i / (m / 2 - 1);
            const double im = 0.5 + 1.5 * i / (m / 2 - 1);
            A[2 * i + static_cast<size_t>(2 * i) * m] = re;
            A[2 * i + static_cast<size_t>(2 * i + 1) * m] = im;
            A[2 * i + 1 + static_cast<size_t>(2 * i) * m] = -im;
            A[2 * i + 1 + static_cast<size_t>(2 * i + 1) * m] = re;
        }
        orthSimilarity(m, A);
        const result r = runSchur(m, A, cublasH);
        int pairs = 0;
        for (const double v : r.evIm) {
            pairs += (v > 0.0);
        }
        const bool ok = (r.rc == 0) && (r.bwerr < tolBw) && (r.orth < tolOrth) && r.quasiTri && (pairs == m / 2);
        failed += !ok;
        printf("cplx pairs  m = %4d  rc = %d  bwerr = %8.2e  orth = %8.2e  quasiTri = %d  pairs = %d/%d  %s\n",
               m, r.rc, r.bwerr, r.orth, r.quasiTri, pairs, m / 2, ok ? "PASSED" : "FAILED");
    }

    /* 5. vertical cluster: all eigenvalues share one real part, the real
     * axis shifts of stage 1 cannot separate them, the squared splits of
     * stage 2 (N = (M - aI)^2) must divide by the imaginary parts */
    {
        const int m = 128;
        std::vector<double> A(static_cast<size_t>(m) * m, 0.0);
        for (int i = 0; i < m / 2; ++i) {
            const double re = 0.7; /* shared real part */
            const double im = 0.25 + 2.0 * i / (m / 2 - 1);
            A[2 * i + static_cast<size_t>(2 * i) * m] = re;
            A[2 * i + static_cast<size_t>(2 * i + 1) * m] = im;
            A[2 * i + 1 + static_cast<size_t>(2 * i) * m] = -im;
            A[2 * i + 1 + static_cast<size_t>(2 * i + 1) * m] = re;
        }
        orthSimilarity(m, A);
        const result r = runSchur(m, A, cublasH);
        int pairs = 0;
        for (const double v : r.evIm) {
            pairs += (v > 0.0);
        }
        const bool ok = (r.rc == 0) && (r.bwerr < tolBw) && (r.orth < tolOrth) && r.quasiTri && (pairs == m / 2);
        failed += !ok;
        printf("vert clust  m = %4d  rc = %d  bwerr = %8.2e  orth = %8.2e  quasiTri = %d  pairs = %d/%d  %s\n",
               m, r.rc, r.bwerr, r.orth, r.quasiTri, pairs, m / 2, ok ? "PASSED" : "FAILED");
    }

    /* 6. documented limitation: a Jordan block has one m-fold eigenvalue,
     * no real axis shift can split it, the driver must fail cleanly with 3 */
    {
        const int m = 100;
        std::vector<double> A(static_cast<size_t>(m) * m, 0.0);
        for (int i = 0; i < m; ++i) {
            A[i + static_cast<size_t>(i) * m] = 1.0;
            if (i + 1 < m) {
                A[i + static_cast<size_t>(i + 1) * m] = 1.0;
            }
        }
        const result r = runSchur(m, A, cublasH);
        const bool ok = (r.rc == 3);
        failed += !ok;
        printf("jordan      m = %4d  rc = %d (expected 3, clustered spectrum is a documented limitation)  %s\n",
               m, r.rc, ok ? "PASSED" : "FAILED");
    }

    /* 7. the float and complex variants: random matrices on both sides of
     * the base case capacity (80 for s/c, 64 for z) */
    printf("culme Schur prototype evaluation (s, c, z)\n");
    for (const int m : {3, 33, 100, 200}) {
        failed += runSchurT<float>(m, 5e-4, 1e-5);
        failed += runSchurT<cuComplex>(m, 5e-4, 1e-5);
        failed += runSchurT<cuDoubleComplex>(m, 1e-11, 1e-12);
    }

    /* 8. all eigenvalues on one vertical line: the stage 1 real axis
     * shifts cannot separate anything, the horizontal stage 1b splits of
     * the complex path have to do the work */
    {
        const int m = 96;
        std::vector<std::complex<double>> A(static_cast<size_t>(m) * m, 0.0);
        for (int i = 0; i < m; ++i) {
            A[i + static_cast<size_t>(i) * m] = std::complex<double>(0.5, 0.1 * (i - m / 2));
        }
        unitarySimilarity(m, A);
        failed += runSchurT<cuDoubleComplex>(m, 1e-11, 1e-12, &A, "vert line");
    }

    cublasDestroy(cublasH);
    if (failed == 0) {
        printf("ALL SCHUR TESTS PASSED\n");
        return 0;
    }
    printf("%d SCHUR TESTS FAILED\n", failed);
    return 1;
}
