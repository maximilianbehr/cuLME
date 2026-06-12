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

/* unit tests of the internal numerical building blocks
 *
 * the tests check mathematical invariants of the internal primitives
 * directly instead of only end-to-end solver residuals:
 *   - log|det| of the LU factorizations against a host reference
 *   - || A Inv - I || of the RBT/pivoted/Schulz inversion paths
 *   - quadratic convergence (iteration budget), || S^2 - I || and the
 *     trace of the matrix sign function Newton iteration
 *   - precision scaling: the same problem solved in single and double
 *     precision must show errors that scale with the machine epsilon,
 *     precision independent errors signal algorithmic bugs
 */

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

#include "culme.h"
#include "culme_gecore.h"

using cd = std::complex<double>;

/*-----------------------------------------------------------------------------
 * deterministic host RNG and type conversion helpers
 *-----------------------------------------------------------------------------*/
static uint64_t tRngState = 0x853C49E6748FEA9BULL;

static double tDrand() {
    tRngState ^= tRngState << 13;
    tRngState ^= tRngState >> 7;
    tRngState ^= tRngState << 17;
    return static_cast<double>(tRngState >> 11) * (1.0 / 9007199254740992.0) - 0.5;
}

template <typename T>
static T tFromCd(const cd v) {
    if constexpr (std::is_same_v<T, float>) {
        return static_cast<float>(v.real());
    } else if constexpr (std::is_same_v<T, double>) {
        return v.real();
    } else if constexpr (std::is_same_v<T, cuComplex>) {
        return make_cuComplex(static_cast<float>(v.real()), static_cast<float>(v.imag()));
    } else {
        return make_cuDoubleComplex(v.real(), v.imag());
    }
}

template <typename T>
static cd tToCd(const T v) {
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
        return cd(v, 0.0);
    } else {
        return cd(v.x, v.y);
    }
}

/* random m x m matrix in complex<double>, imaginary parts only for complex
 * target types, optional diagonal shift for conditioning */
template <typename T>
static std::vector<cd> tRandMatrix(const int m, const double diagShift) {
    std::vector<cd> A(static_cast<size_t>(m) * m);
    constexpr bool cplx = culme_traits<T>::isComplex;
    for (auto &x : A) {
        x = cd(tDrand(), cplx ? tDrand() : 0.0);
    }
    for (int i = 0; i < m; ++i) {
        A[i + static_cast<size_t>(i) * m] += diagShift;
    }
    return A;
}

/* host LU with partial pivoting, returns log|det|, the matrix is destroyed */
static double tHostLogDet(const int m, std::vector<cd> &A) {
    double s = 0.0;
    for (int k = 0; k < m; ++k) {
        int p = k;
        for (int i = k + 1; i < m; ++i) {
            if (std::abs(A[i + static_cast<size_t>(k) * m]) > std::abs(A[p + static_cast<size_t>(k) * m])) {
                p = i;
            }
        }
        if (p != k) {
            for (int c = 0; c < m; ++c) {
                std::swap(A[k + static_cast<size_t>(c) * m], A[p + static_cast<size_t>(c) * m]);
            }
        }
        const cd piv = A[k + static_cast<size_t>(k) * m];
        s += std::log(std::abs(piv));
        for (int i = k + 1; i < m; ++i) {
            const cd l = A[i + static_cast<size_t>(k) * m] / piv;
            A[i + static_cast<size_t>(k) * m] = l;
            for (int c = k + 1; c < m; ++c) {
                A[i + static_cast<size_t>(c) * m] -= l * A[k + static_cast<size_t>(c) * m];
            }
        }
    }
    return s;
}

/* || A B - I ||_F on the host */
static double tHostInvResidual(const int m, const std::vector<cd> &A, const std::vector<cd> &B) {
    double s = 0.0;
    for (int c = 0; c < m; ++c) {
        for (int r = 0; r < m; ++r) {
            cd v = 0.0;
            for (int k = 0; k < m; ++k) {
                v += A[r + static_cast<size_t>(k) * m] * B[k + static_cast<size_t>(c) * m];
            }
            v -= (r == c) ? cd(1.0) : cd(0.0);
            s += std::norm(v);
        }
    }
    return std::sqrt(s);
}

/*-----------------------------------------------------------------------------
 * device helpers: upload/download, RBT inversion workspace
 *-----------------------------------------------------------------------------*/
template <typename T>
struct tDeviceWs {
    int m = 0;
    T *dA = nullptr;
    T *dInv = nullptr;
    void *dBuf = nullptr;
    void *hBuf = nullptr;
    culme_rbtInvWs<T> rbt;

    explicit tDeviceWs(const int m_) : m(m_) {
        const size_t bytes = static_cast<size_t>(m) * m * sizeof(T);
        EXPECT_EQ(cudaMalloc(&dA, bytes), cudaSuccess);
        EXPECT_EQ(cudaMalloc(&dInv, bytes), cudaSuccess);
        culme_arena daSize{};
        culme_arena haSize{};
        culme_rbtInvWsBufferSize<T>(m, &daSize, &haSize);
        EXPECT_EQ(cudaMalloc(&dBuf, daSize.off + 256), cudaSuccess);
        hBuf = malloc(haSize.off + 256);
        culme_arena da{reinterpret_cast<unsigned char *>(dBuf), 0};
        culme_arena ha{reinterpret_cast<unsigned char *>(hBuf), 0};
        EXPECT_EQ(culme_rbtInvWsInit<T>(m, rbt, da, ha), 0);
    }

    ~tDeviceWs() {
        cudaFree(dA);
        cudaFree(dInv);
        cudaFree(dBuf);
        free(hBuf);
    }

    void upload(const std::vector<cd> &A) {
        std::vector<T> h(A.size());
        for (size_t i = 0; i < A.size(); ++i) {
            h[i] = tFromCd<T>(A[i]);
        }
        EXPECT_EQ(cudaMemcpy(dA, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
    }

    std::vector<cd> download(const T *dPtr) {
        std::vector<T> h(static_cast<size_t>(m) * m);
        EXPECT_EQ(cudaMemcpy(h.data(), dPtr, h.size() * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
        std::vector<cd> out(h.size());
        for (size_t i = 0; i < h.size(); ++i) {
            out[i] = tToCd<T>(h[i]);
        }
        return out;
    }
};

/*-----------------------------------------------------------------------------
 * typed fixture
 *-----------------------------------------------------------------------------*/
template <typename T>
class Internals : public ::testing::Test {
   protected:
    void SetUp() override {
        tRngState = 0x853C49E6748FEA9BULL; /* deterministic per test */
        culme_setSeed(42);
    }
};

using CulmeTypes = ::testing::Types<float, double, cuComplex, cuDoubleComplex>;
TYPED_TEST_SUITE(Internals, CulmeTypes);

/*-----------------------------------------------------------------------------
 * log|det| of the pivoted LU against the host reference, this is the direct
 * detector for the |U_ii| modulus bug class (e.g. |Re| + |Im| instead of
 * hypot underneath the logarithm)
 *-----------------------------------------------------------------------------*/
TYPED_TEST(Internals, LogDetMatchesHostReference) {
    using T = TypeParam;
    for (const int m : {7, 53, 128}) {
        auto A = tRandMatrix<T>(m, 2.0);
        tDeviceWs<T> ws(m);
        ws.upload(A);

        double logdet = 0.0;
        ASSERT_EQ(culme_luFactor<T>(m, ws.dA, m, ws.rbt.ipiv, ws.rbt.dLuWork, ws.rbt.dLuBytes,
                                    ws.rbt.hLuWork, ws.rbt.hLuBytes, ws.rbt.dInfo, ws.rbt.hInfo,
                                    ws.rbt.hStage, &logdet, culme_getStream()),
                  0)
            << "m = " << m;

        const double ref = tHostLogDet(m, A);
        /* the absolute log|det| error grows like m * eps * growth, the
         * |Re| + |Im| bug produced ~0.077 * m for complex types */
        const double tol = 5e3 * culme_traits<T>::eps * m;
        EXPECT_NEAR(logdet, ref, tol) << "m = " << m;
    }
}

/*-----------------------------------------------------------------------------
 * || A Inv - I ||_F of all inversion paths: pivoted (small m), RBT window
 * (m >= 384 for real types), and the accurate mode whose Schulz attempt
 * must stay correct for arbitrary matrices through the residual probe
 *-----------------------------------------------------------------------------*/
TYPED_TEST(Internals, RbtInvertResidual) {
    using T = TypeParam;
    for (const int m : {64, 448}) {
        for (const bool accurate : {false, true}) {
            auto A = tRandMatrix<T>(m, static_cast<double>(m) / 3.0);
            tDeviceWs<T> ws(m);
            ws.upload(A);

            double logdet = 0.0;
            ASSERT_EQ(culme_rbtInvert<T>(m, ws.dA, m, ws.dInv, m, accurate, &logdet, ws.rbt), 0)
                << "m = " << m << " accurate = " << accurate;
            EXPECT_EQ(cudaStreamSynchronize(culme_getStream()), cudaSuccess);

            const auto Inv = ws.download(ws.dInv);
            const double res = tHostInvResidual(m, A, Inv);
            /* diagonally dominant input: condition O(1), residual scales
             * with eps * m */
            const double tol = 1e3 * culme_traits<T>::eps * m;
            EXPECT_LT(res, tol) << "m = " << m << " accurate = " << accurate;

            if (!accurate) {
                auto Acopy = A;
                const double ref = tHostLogDet(m, Acopy);
                EXPECT_NEAR(logdet, ref, 5e3 * culme_traits<T>::eps * m) << "m = " << m;
            }
        }
    }
}

/*-----------------------------------------------------------------------------
 * matrix sign function Newton iteration (the loop of culme_schurSign and
 * culme_signLyapCore): two spectral clusters at +-3, so sign(A) is well
 * conditioned with known trace 2k - m
 * checks the iteration budget (quadratic convergence), || S^2 - I || and
 * the trace, a precision independent floor in any of them signals a bug
 * in the inversion or the determinantal scaling
 *-----------------------------------------------------------------------------*/
TYPED_TEST(Internals, SignIterationInvariants) {
    using T = TypeParam;
    using TR = culme_traits<T>;
    const int m = 107;
    const int k = 47; /* eigenvalues left of the imaginary axis */

    /* D + E with D = diag(+-3) and a small full perturbation: the circular
     * law radius of E is ~0.4, so the two spectral clusters stay strictly
     * separated by the imaginary axis and trace(sign) = m - 2k is exact */
    auto A = tRandMatrix<T>(m, 0.0);
    for (auto &x : A) {
        x *= 0.2;
    }
    for (int i = 0; i < m; ++i) {
        A[i + static_cast<size_t>(i) * m] += (i < k) ? -3.0 : 3.0;
    }

    tDeviceWs<T> ws(m);
    ws.upload(A);
    T *dNext = nullptr;
    double *dNrm = nullptr;
    ASSERT_EQ(cudaMalloc(&dNext, static_cast<size_t>(m) * m * sizeof(T)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dNrm, 2 * sizeof(double)), cudaSuccess);

    cublasHandle_t cublasH = nullptr;
    ASSERT_EQ(culme_getHandles(&cublasH, nullptr, nullptr), 0);
    cudaStream_t stream = culme_getStream();

    const double tol = 10.0 * std::sqrt(TR::eps);
    T *Acur = ws.dA;
    T *Anext = dNext;
    bool lastPass = false;
    double relPrev = 1.0;
    int iters = -1;

    for (int it = 0; it < 40; ++it) {
        const bool accurate = lastPass || relPrev < 1e-4;
        double logdet = 0.0;
        ASSERT_EQ(culme_rbtInvert<T>(m, Acur, m, ws.dInv, m, accurate, &logdet, ws.rbt), 0) << "it = " << it;
        double c = std::exp(logdet / m);
        const T a1 = cm_fromReal<T>(0.5 / c);
        const T a2 = cm_fromReal<T>(0.5 * c);
        ASSERT_EQ(TR::cublasXgeam(cublasH, CUBLAS_OP_N, CUBLAS_OP_N, m, m, &a1, Acur, m, &a2, ws.dInv, m, Anext, m),
                  CUBLAS_STATUS_SUCCESS);

        ASSERT_EQ(culme_diffNrm2<T>(static_cast<size_t>(m) * m, Anext, Acur, dNrm, stream), 0);
        double hNrm[2];
        ASSERT_EQ(cudaMemcpyAsync(hNrm, dNrm, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);

        std::swap(Acur, Anext);
        relPrev = (hNrm[1] > 0) ? std::sqrt(hNrm[0] / hNrm[1]) : 1.0;
        if (lastPass) {
            iters = it + 1;
            break;
        }
        if (hNrm[1] > 0 && std::sqrt(hNrm[0]) <= tol * std::sqrt(hNrm[1])) {
            lastPass = true;
        }
    }

    /* iteration budget: determinantal scaling reaches the quadratic phase
     * of this well separated spectrum in far under 25 steps, linear tails
     * indicate a broken scaling or inversion */
    ASSERT_GT(iters, 0) << "sign iteration did not converge";
    EXPECT_LE(iters, 25);

    const auto S = ws.download(Acur);

    /* trace(S) counts the half plane split exactly */
    cd tr = 0.0;
    for (int i = 0; i < m; ++i) {
        tr += S[i + static_cast<size_t>(i) * m];
    }
    const double trTol = (TR::eps > 1e-10) ? 1e-2 : 1e-8;
    EXPECT_NEAR(tr.real(), static_cast<double>(m - 2 * k), trTol);
    EXPECT_NEAR(tr.imag(), 0.0, trTol);

    /* || S^2 - I ||_F, the projector quality */
    double s2 = 0.0;
    for (int c = 0; c < m; ++c) {
        for (int r = 0; r < m; ++r) {
            cd v = 0.0;
            for (int j = 0; j < m; ++j) {
                v += S[r + static_cast<size_t>(j) * m] * S[j + static_cast<size_t>(c) * m];
            }
            v -= (r == c) ? cd(1.0) : cd(0.0);
            s2 += std::norm(v);
        }
    }
    EXPECT_LT(std::sqrt(s2), 1e4 * TR::eps * m);

    cudaFree(dNext);
    cudaFree(dNrm);
}

/*-----------------------------------------------------------------------------
 * precision scaling of the public GeLyap solver: the same problem solved in
 * single and double precision, the double residual must be orders of
 * magnitude below the single one (eps ratio ~1.9e-9, asserted with slack),
 * a comparable residual signals a precision independent algorithmic error
 *-----------------------------------------------------------------------------*/
template <typename T>
static double tGeLyapResidual(const int m, const std::vector<cd> &A, const std::vector<cd> &Y) {
    /* solve A X + X A^H = Y on the device */
    const size_t bytes = static_cast<size_t>(m) * m * sizeof(T);
    T *dA = nullptr;
    T *dX = nullptr;
    EXPECT_EQ(cudaMalloc(&dA, bytes), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dX, bytes), cudaSuccess);
    std::vector<T> h(static_cast<size_t>(m) * m);
    for (size_t i = 0; i < h.size(); ++i) {
        h[i] = tFromCd<T>(A[i]);
    }
    EXPECT_EQ(cudaMemcpy(dA, h.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
    for (size_t i = 0; i < h.size(); ++i) {
        h[i] = tFromCd<T>(Y[i]);
    }
    EXPECT_EQ(cudaMemcpy(dX, h.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);

    size_t dB = 0;
    size_t hB = 0;
    int rc = -1;
    if constexpr (std::is_same_v<T, float>) {
        rc = culme_sGeLyapBufferSize(m, &dB, &hB);
    } else if constexpr (std::is_same_v<T, double>) {
        rc = culme_dGeLyapBufferSize(m, &dB, &hB);
    } else if constexpr (std::is_same_v<T, cuComplex>) {
        rc = culme_cGeLyapBufferSize(m, &dB, &hB);
    } else {
        rc = culme_zGeLyapBufferSize(m, &dB, &hB);
    }
    EXPECT_EQ(rc, 0);
    void *dBuf = nullptr;
    void *hBuf = malloc(hB);
    EXPECT_EQ(cudaMalloc(&dBuf, dB), cudaSuccess);

    if constexpr (std::is_same_v<T, float>) {
        rc = culme_sGeLyap('N', m, dA, m, dX, m, dBuf, hBuf);
    } else if constexpr (std::is_same_v<T, double>) {
        rc = culme_dGeLyap('N', m, dA, m, dX, m, dBuf, hBuf);
    } else if constexpr (std::is_same_v<T, cuComplex>) {
        rc = culme_cGeLyap('N', m, dA, m, dX, m, dBuf, hBuf);
    } else {
        rc = culme_zGeLyap('N', m, dA, m, dX, m, dBuf, hBuf);
    }
    EXPECT_EQ(rc, 0);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_EQ(cudaMemcpy(h.data(), dX, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    std::vector<cd> X(h.size());
    for (size_t i = 0; i < h.size(); ++i) {
        X[i] = tToCd<T>(h[i]);
    }

    /* host residual || A X + X A^H - Y ||_F / || Y ||_F */
    double rNum = 0.0;
    double rDen = 0.0;
    for (int c = 0; c < m; ++c) {
        for (int r = 0; r < m; ++r) {
            cd v = -Y[r + static_cast<size_t>(c) * m];
            for (int j = 0; j < m; ++j) {
                v += A[r + static_cast<size_t>(j) * m] * X[j + static_cast<size_t>(c) * m];
                v += X[r + static_cast<size_t>(j) * m] * std::conj(A[c + static_cast<size_t>(j) * m]);
            }
            rNum += std::norm(v);
            rDen += std::norm(Y[r + static_cast<size_t>(c) * m]);
        }
    }

    cudaFree(dA);
    cudaFree(dX);
    cudaFree(dBuf);
    free(hBuf);
    return std::sqrt(rNum / rDen);
}

TEST(PrecisionScaling, GeLyapRealPair) {
    tRngState = 0x9E3779B97F4A7C15ULL;
    culme_setSeed(42);
    const int m = 130;
    auto A = tRandMatrix<double>(m, 0.0);
    for (int i = 0; i < m; ++i) {
        A[i + static_cast<size_t>(i) * m] -= static_cast<double>(m) / 3.0; /* stable */
    }
    std::vector<cd> Y(static_cast<size_t>(m) * m, 0.0);
    for (int i = 0; i < m; ++i) {
        Y[i + static_cast<size_t>(i) * m] = -1.0;
    }
    const double resS = tGeLyapResidual<float>(m, A, Y);
    const double resD = tGeLyapResidual<double>(m, A, Y);
    EXPECT_LT(resS, 1e-3);
    EXPECT_LT(resD, 1e-11);
    /* eps ratio is 1.9e-9, generous slack still catches any precision
     * independent error floor */
    EXPECT_LT(resD, 1e-4 * resS);
}

TEST(PrecisionScaling, GeLyapComplexPair) {
    tRngState = 0x9E3779B97F4A7C15ULL;
    culme_setSeed(42);
    const int m = 130;
    auto A = tRandMatrix<cuDoubleComplex>(m, 0.0);
    for (int i = 0; i < m; ++i) {
        A[i + static_cast<size_t>(i) * m] -= static_cast<double>(m) / 3.0;
    }
    std::vector<cd> Y(static_cast<size_t>(m) * m, 0.0);
    for (int i = 0; i < m; ++i) {
        Y[i + static_cast<size_t>(i) * m] = -1.0;
    }
    const double resC = tGeLyapResidual<cuComplex>(m, A, Y);
    const double resZ = tGeLyapResidual<cuDoubleComplex>(m, A, Y);
    EXPECT_LT(resC, 1e-3);
    EXPECT_LT(resZ, 1e-11);
    EXPECT_LT(resZ, 1e-4 * resC);
}
