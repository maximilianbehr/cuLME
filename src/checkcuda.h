#pragma once

#include <cublas_v2.h>
#include <cusolverDn.h>

/*-----------------------------------------------------------------------------
 * error propagation macros
 * every fallible call is wrapped in the CHECK_* macro of its origin, on
 * failure the macro prints the failing location to stderr and returns the
 * public error code of the category from the enclosing function:
 *   CHECK_CULME    -1  internal/argument errors (also forwards negative
 *                      codes of nested culme calls)
 *   CHECK_CUDA     -2  CUDA runtime errors
 *   CHECK_CUBLAS   -3  cuBLAS errors
 *   CHECK_CUSOLVER -4  cuSOLVER errors
 * the macros require the enclosing function to return int and implement
 * the early-return error chain used throughout the library, positive
 * return codes (singular input, no convergence) are produced explicitly
 * by the solvers and never by these macros
 *-----------------------------------------------------------------------------*/
#define CHECK_CULME(err)                                                       \
    do {                                                                          \
        int error_code = (err);                                                   \
        if (error_code) {                                                         \
            fprintf(stderr, "culme Error %d in %s:%d\n", error_code, __FILE__, \
                    __LINE__);                                                    \
            fflush(stderr);                                                       \
            return -1;                                                            \
        }                                                                         \
    } while (false)

#define CHECK_CUDA(err)                                                  \
    do {                                                                 \
        cudaError_t error_code = (err);                                  \
        if (error_code != cudaSuccess) {                                 \
            fprintf(stderr, "CUDA Error %d-%s in %s:%d\n", error_code,   \
                    cudaGetErrorString(error_code), __FILE__, __LINE__); \
            fflush(stderr);                                              \
            return -2;                                                   \
        }                                                                \
    } while (false)

#define CHECK_CUBLAS(err)                                                   \
    do {                                                                    \
        cublasStatus_t error_code = (err);                                  \
        if (error_code != CUBLAS_STATUS_SUCCESS) {                          \
            fprintf(stderr, "CUBLAS Error %d-%s in %s:%d\n", error_code,    \
                    cublasGetStatusString(error_code), __FILE__, __LINE__); \
            fflush(stderr);                                                 \
            return -3;                                                      \
        }                                                                   \
    } while (false)

static inline const char *culme_cusolverGetErrorEnum(cusolverStatus_t error) {
    switch (error) {
        case CUSOLVER_STATUS_SUCCESS:
            return "CUSOLVER_STATUS_SUCCESS";

        case CUSOLVER_STATUS_ALLOC_FAILED:
            return "CUSOLVER_STATUS_ALLOC_FAILED";

        case CUSOLVER_STATUS_INVALID_VALUE:
            return "CUSOLVER_STATUS_INVALID_VALUE";

        case CUSOLVER_STATUS_ARCH_MISMATCH:
            return "CUSOLVER_STATUS_ARCH_MISMATCH";

        case CUSOLVER_STATUS_EXECUTION_FAILED:
            return "CUSOLVER_STATUS_EXECUTION_FAILED";

        case CUSOLVER_STATUS_INTERNAL_ERROR:
            return "CUSOLVER_STATUS_INTERNAL_ERROR";
        default:
            return "unknown";
    }
}

#define CHECK_CUSOLVER(err)                                                         \
    do {                                                                            \
        cusolverStatus_t error_code = (err);                                        \
        if (error_code != CUSOLVER_STATUS_SUCCESS) {                                \
            fprintf(stderr, "CUSOLVER Error %d-%s in %s:%d\n", error_code,          \
                    culme_cusolverGetErrorEnum(error_code), __FILE__, __LINE__); \
            fflush(stderr);                                                         \
            return -4;                                                              \
        }                                                                           \
    } while (false)
