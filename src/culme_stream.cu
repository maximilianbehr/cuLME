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

#include <cuda_runtime.h>

#include "culme.h"
#include "culme_graphs.h"
#include "culme_handles.h"

int culme_setStream(cudaStream_t stream) {
    /*-----------------------------------------------------------------------------
     * set the stream for all subsequent culme calls of the calling thread
     * all kernels, memory transfers and cuBlas/cuSolver calls are issued to
     * this stream so that independent solves on different streams can overlap,
     * host synchronizations (block partitioning, iteration control and the
     * final info check) only synchronize this stream and no longer serialize
     * the whole device
     *-----------------------------------------------------------------------------*/
    culme_streamRef() = stream;
    return 0;
}

cudaStream_t culme_stream(void) {
    /*-----------------------------------------------------------------------------
     * return the stream used by culme calls of the calling thread
     *-----------------------------------------------------------------------------*/
    return culme_streamRef();
}

int culme_setGraphMode(int enable) {
    /*-----------------------------------------------------------------------------
     * enable or disable the CUDA graph capture of the triangular solvers for
     * the calling thread, disabling clears the graph cache
     *-----------------------------------------------------------------------------*/
    culme_graphModeRef() = enable;
    if (!enable) {
        culme_graphCacheRef().clear();
    }
    return 0;
}

int culme_graphMode(void) {
    return culme_graphModeRef();
}

int culme_setSeed(unsigned long long seed) {
    /*-----------------------------------------------------------------------------
     * reset the thread-local generator of the randomized components so that
     * subsequent solves of the calling thread are bitwise reproducible
     *-----------------------------------------------------------------------------*/
    culme_seedRef() = (uint64_t)seed;
    return 0;
}

unsigned long long culme_seed(void) {
    return (unsigned long long)culme_seedRef();
}

const char *culme_errorString(int error) {
    /*-----------------------------------------------------------------------------
     * human readable description of a culme return code
     *-----------------------------------------------------------------------------*/
    switch (error) {
        case 0:
            return "success";
        case -1:
            return "invalid argument (dimensions, leading dimensions or flags)";
        case -2:
            return "CUDA runtime error (see stderr for details)";
        case -3:
            return "cuBLAS error (see stderr for details)";
        case -4:
            return "cuSOLVER error (see stderr for details)";
        case 1:
            return "singular input or iterate (spectral assumptions violated or singular coefficient matrix)";
        case 2:
            return "iteration did not converge";
        case 3:
            return "Schur decomposition could not split a clustered spectrum";
        default:
            return "unknown error code";
    }
}
