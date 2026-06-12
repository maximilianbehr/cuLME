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
#include <cuda_runtime.h>

#include <type_traits>

/*-----------------------------------------------------------------------------
 * scalar arithmetic helpers for the four supported types
 * the solvers are implemented as type-generic templates, these overloads
 * provide a uniform arithmetic interface for float, double, cuComplex and
 * cuDoubleComplex on the host and the device
 *-----------------------------------------------------------------------------*/
__host__ __device__ static inline float cm_add(const float a, const float b) { return a + b; }
__host__ __device__ static inline double cm_add(const double a, const double b) { return a + b; }
__host__ __device__ static inline cuComplex cm_add(const cuComplex a, const cuComplex b) { return cuCaddf(a, b); }
__host__ __device__ static inline cuDoubleComplex cm_add(const cuDoubleComplex a, const cuDoubleComplex b) { return cuCadd(a, b); }

__host__ __device__ static inline float cm_sub(const float a, const float b) { return a - b; }
__host__ __device__ static inline double cm_sub(const double a, const double b) { return a - b; }
__host__ __device__ static inline cuComplex cm_sub(const cuComplex a, const cuComplex b) { return cuCsubf(a, b); }
__host__ __device__ static inline cuDoubleComplex cm_sub(const cuDoubleComplex a, const cuDoubleComplex b) { return cuCsub(a, b); }

__host__ __device__ static inline float cm_mul(const float a, const float b) { return a * b; }
__host__ __device__ static inline double cm_mul(const double a, const double b) { return a * b; }
__host__ __device__ static inline cuComplex cm_mul(const cuComplex a, const cuComplex b) { return cuCmulf(a, b); }
__host__ __device__ static inline cuDoubleComplex cm_mul(const cuDoubleComplex a, const cuDoubleComplex b) { return cuCmul(a, b); }

__host__ __device__ static inline float cm_div(const float a, const float b) { return a / b; }
__host__ __device__ static inline double cm_div(const double a, const double b) { return a / b; }
__host__ __device__ static inline cuComplex cm_div(const cuComplex a, const cuComplex b) { return cuCdivf(a, b); }
__host__ __device__ static inline cuDoubleComplex cm_div(const cuDoubleComplex a, const cuDoubleComplex b) { return cuCdiv(a, b); }

__host__ __device__ static inline float cm_neg(const float a) { return -a; }
__host__ __device__ static inline double cm_neg(const double a) { return -a; }
__host__ __device__ static inline cuComplex cm_neg(const cuComplex a) { return make_cuComplex(-a.x, -a.y); }
__host__ __device__ static inline cuDoubleComplex cm_neg(const cuDoubleComplex a) { return make_cuDoubleComplex(-a.x, -a.y); }

__host__ __device__ static inline float cm_conj(const float a) { return a; }
__host__ __device__ static inline double cm_conj(const double a) { return a; }
__host__ __device__ static inline cuComplex cm_conj(const cuComplex a) { return cuConjf(a); }
__host__ __device__ static inline cuDoubleComplex cm_conj(const cuDoubleComplex a) { return cuConj(a); }

/*-----------------------------------------------------------------------------
 * magnitude |re| + |im| (cheap, used for pivoting) and real part
 *-----------------------------------------------------------------------------*/
__host__ __device__ static inline float cm_abs1(const float a) { return fabsf(a); }
__host__ __device__ static inline double cm_abs1(const double a) { return fabs(a); }
__host__ __device__ static inline float cm_abs1(const cuComplex a) { return fabsf(a.x) + fabsf(a.y); }
__host__ __device__ static inline double cm_abs1(const cuDoubleComplex a) { return fabs(a.x) + fabs(a.y); }

__host__ __device__ static inline float cm_real(const float a) { return a; }
__host__ __device__ static inline double cm_real(const double a) { return a; }
__host__ __device__ static inline float cm_real(const cuComplex a) { return a.x; }
__host__ __device__ static inline double cm_real(const cuDoubleComplex a) { return a.x; }

/*-----------------------------------------------------------------------------
 * construction from a real scalar
 *-----------------------------------------------------------------------------*/
template <typename T>
__host__ __device__ static inline constexpr T cm_fromReal(const double a) {
    if constexpr (std::is_same_v<T, cuComplex>) {
        return cuComplex{static_cast<float>(a), 0.0f};
    } else if constexpr (std::is_same_v<T, cuDoubleComplex>) {
        return cuDoubleComplex{a, 0.0};
    } else {
        return static_cast<T>(a);
    }
}

/*-----------------------------------------------------------------------------
 * fused multiply add c += a * b
 *-----------------------------------------------------------------------------*/
template <typename T>
__host__ __device__ static inline T cm_fma(const T a, const T b, const T c) {
    return cm_add(cm_mul(a, b), c);
}
