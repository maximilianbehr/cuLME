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

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <stdint.h>
#include <stdlib.h>

#include "checkcuda.h"

/*-----------------------------------------------------------------------------
 * thread-local stream
 * all kernels, memory transfers and library calls of subsequent culme calls
 * of the calling thread are issued to this stream, see culme_setStream
 *-----------------------------------------------------------------------------*/
/* external linkage on purpose: the thread-local stream must be shared
 * between all translation units of the library (a static inline function
 * would give every .cu file its own copy and culme_setStream would not
 * reach the solvers) */
inline cudaStream_t &culme_streamRef() {
    thread_local cudaStream_t stream = nullptr;
    return stream;
}

static inline cudaStream_t culme_getStream() {
    return culme_streamRef();
}

/*-----------------------------------------------------------------------------
 * thread-local seed for the randomized algorithms (random butterfly
 * transforms, randomized range sampling), see culme_setSeed
 *-----------------------------------------------------------------------------*/
/* external linkage on purpose, see culme_streamRef */
inline uint64_t &culme_seedRef() {
    thread_local uint64_t seed = 0x9E3779B97F4A7C15ULL;
    return seed;
}

/* draw a fresh non-zero xorshift state from the thread-local seed via a
 * splitmix64 step, consecutive calls yield independent streams while the
 * whole sequence is reproducible after culme_setSeed */
static inline uint64_t culme_drawSeed() {
    uint64_t &g = culme_seedRef();
    g += 0x9E3779B97F4A7C15ULL;
    uint64_t z = g;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return z ? z : 0x9E3779B97F4A7C15ULL;
}

/*-----------------------------------------------------------------------------
 * thread-local pinned staging scratch
 * the sign iterations stage tiny host buffers (butterfly diagonals, probe
 * vectors, LU diagonals) with asynchronous copies in every iteration, from
 * pageable memory each such copy silently synchronizes the stream and is
 * routed through an internal staging buffer
 * the scratch is allocated lazily, grows monotonically and is shared by all
 * subsequent solves of the thread (the staging content never has to survive
 * a call), on allocation failure the callers fall back to their pageable
 * workspace slices
 *-----------------------------------------------------------------------------*/
struct culme_pinned_t {
    void *p = nullptr;
    size_t cap = 0;
    ~culme_pinned_t() {
        if (p) {
            cudaFreeHost(p);
        }
    }
};

/* external linkage on purpose, see culme_streamRef */
inline void *culme_pinnedScratch(const size_t bytes) {
    thread_local culme_pinned_t s;
    if (bytes > s.cap) {
        if (s.p) {
            cudaFreeHost(s.p);
            s.p = nullptr;
            s.cap = 0;
        }
        if (cudaMallocHost(&s.p, bytes) != cudaSuccess) {
            s.p = nullptr;
            return nullptr;
        }
        s.cap = bytes;
    }
    return s.p;
}

/*-----------------------------------------------------------------------------
 * architecture dependent tuning parameters
 * the block sizes and algorithmic windows were tuned on data center GPUs
 * with full rate FP64, on consumer and visualization parts (throttled FP64)
 * the O(m^3) FP64 refinement of the RBT inversion outgrows the saved
 * pivoting earlier, so the window is narrowed there
 * the defaults are resolved once per device from the compute capability and
 * can be overridden at run time without a rebuild:
 *   CULME_RBT_MIN     lower bound of the RBT window (default 384)
 *   CULME_RBT_MAX     upper bound for real types (complex uses half of it)
 *   CULME_SCHUR_NB    Schur base case size, clamped to the kernel capacity
 *   CULME_TRRECTH     recursive blocking threshold of the triangular solvers
 *-----------------------------------------------------------------------------*/
struct culme_tuning_t {
    int rbtMin = 384;      /* RBT window lower bound */
    int rbtMaxReal = 6144; /* RBT window upper bound, real types */
    int rbtMaxCplx = 3072; /* RBT window upper bound, complex types */
    int schurNB = 80;      /* Schur base case size (kernel capacity 80) */
    int trRecTh = 4096;    /* recursive blocking threshold */
};

inline const culme_tuning_t &culme_tuning() {
    constexpr int kMaxDev = 64;
    thread_local culme_tuning_t tab[kMaxDev];
    thread_local bool init[kMaxDev] = {};

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDev) {
        dev = 0;
    }
    if (!init[dev]) {
        culme_tuning_t t;
        int ccMajor = 8;
        int ccMinor = 0;
        cudaDeviceGetAttribute(&ccMajor, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&ccMinor, cudaDevAttrComputeCapabilityMinor, dev);
        /* x.0 parts are the data center line (7.0, 8.0, 9.0, 10.0), the
         * derived parts (7.5, 8.6, 8.9, 12.x) ship throttled FP64 */
        const bool fullFp64 = (ccMinor == 0) && (ccMajor >= 7) && (ccMajor != 12);
        if (!fullFp64) {
            t.rbtMaxReal = 3072;
            t.rbtMaxCplx = 1536;
        }
        const char *e = nullptr;
        if ((e = getenv("CULME_RBT_MIN")) != nullptr && atoi(e) > 0) {
            t.rbtMin = atoi(e);
        }
        if ((e = getenv("CULME_RBT_MAX")) != nullptr && atoi(e) > 0) {
            t.rbtMaxReal = atoi(e);
            t.rbtMaxCplx = atoi(e) / 2;
        }
        if ((e = getenv("CULME_SCHUR_NB")) != nullptr && atoi(e) > 0) {
            t.schurNB = atoi(e);
        }
        if (t.schurNB < 8) {
            t.schurNB = 8;
        }
        if (t.schurNB > 80) {
            t.schurNB = 80; /* kernel shared memory and launch bounds capacity */
        }
        if ((e = getenv("CULME_TRRECTH")) != nullptr && atoi(e) > 256) {
            t.trRecTh = atoi(e);
        }
        tab[dev] = t;
        init[dev] = true;
    }
    return tab[dev];
}

/*-----------------------------------------------------------------------------
 * cached cuBlas and cuSolver handles
 * creating and destroying the handles costs up to a millisecond per call and
 * dominates the runtime for small matrices, therefore the handles are created
 * lazily on first use and cached per thread and device
 *-----------------------------------------------------------------------------*/
constexpr int CULME_MAXDEVICES = 64;

struct culme_handles_t {
    cublasHandle_t cublasH[CULME_MAXDEVICES] = {};
    cusolverDnHandle_t cusolverH[CULME_MAXDEVICES] = {};
    cusolverDnParams_t params[CULME_MAXDEVICES] = {};

    ~culme_handles_t() {
        for (int dev = 0; dev < CULME_MAXDEVICES; ++dev) {
            if (params[dev]) {
                cusolverDnDestroyParams(params[dev]);
            }
            if (cusolverH[dev]) {
                cusolverDnDestroy(cusolverH[dev]);
            }
            if (cublasH[dev]) {
                cublasDestroy(cublasH[dev]);
            }
        }
    }
};

/* external linkage on purpose, see culme_streamRef */
inline int culme_getHandles(cublasHandle_t *cublasH, cusolverDnHandle_t *cusolverH, cusolverDnParams_t *params) {
    thread_local culme_handles_t handles;

    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    if (dev < 0 || dev >= CULME_MAXDEVICES) {
        fprintf(stderr, "%s-%s:%d device %d exceeds the supported maximum of %d devices\n", __func__, __FILE__, __LINE__, dev, CULME_MAXDEVICES);
        fflush(stderr);
        return -1;
    }

    if (cublasH) {
        if (!handles.cublasH[dev]) {
            CHECK_CUBLAS(cublasCreate(&handles.cublasH[dev]));
        }
        CHECK_CUBLAS(cublasSetStream(handles.cublasH[dev], culme_getStream()));
        *cublasH = handles.cublasH[dev];
    }

    if (cusolverH) {
        if (!handles.cusolverH[dev]) {
            CHECK_CUSOLVER(cusolverDnCreate(&handles.cusolverH[dev]));
        }
        CHECK_CUSOLVER(cusolverDnSetStream(handles.cusolverH[dev], culme_getStream()));
        *cusolverH = handles.cusolverH[dev];
    }

    if (params) {
        if (!handles.params[dev]) {
            CHECK_CUSOLVER(cusolverDnCreateParams(&handles.params[dev]));
        }
        *params = handles.params[dev];
    }

    return 0;
}
