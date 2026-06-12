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
#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/*-----------------------------------------------------------------------------
 * stream support
 * culme_setStream sets the stream for all subsequent culme calls of the
 * calling thread (kernels, memory transfers and cuBlas/cuSolver calls),
 * culme_stream returns the currently set stream, the default is the legacy
 * default stream
 *-----------------------------------------------------------------------------*/
int culme_setStream(cudaStream_t stream);
cudaStream_t culme_stream(void);

/*-----------------------------------------------------------------------------
 * opt-in CUDA graph capture of the triangular solvers (experimental)
 * when enabled, the substitution phase of the triangular solvers is captured
 * into a CUDA graph on first use and replayed on subsequent calls with the
 * same configuration (equation, dimensions, block structure and device
 * pointers), which removes the per-call kernel launch overhead for repeated
 * solves of the same problem shape
 * requires a non-default stream (culme_setStream), falls back to the
 * regular execution otherwise, the graph cache is thread local and owns a
 * small amount of additional device memory per cached configuration
 *-----------------------------------------------------------------------------*/
int culme_setGraphMode(int enable);
int culme_graphMode(void);

/*-----------------------------------------------------------------------------
 * reproducibility
 * the randomized components (random butterfly transforms of the sign
 * iterations, randomized range sampling of the Schur divide and conquer)
 * draw their random numbers from a thread-local generator, culme_setSeed
 * resets this generator so that subsequent solves of the calling thread are
 * bitwise reproducible, culme_seed returns the current generator state
 *-----------------------------------------------------------------------------*/
int culme_setSeed(unsigned long long seed);
unsigned long long culme_seed(void);

/*-----------------------------------------------------------------------------
 * error codes
 * all functions return 0 on success, the shared error codes are
 *    -1  invalid argument (dimensions, leading dimensions, flags)
 *    -2  CUDA runtime error          -3  cuBLAS error
 *    -4  cuSOLVER error
 *     1  singular input or iterate (e.g. spectral assumptions violated,
 *        singular coefficient matrix, singular micro system)
 *     2  iteration did not converge
 *     3  Schur prototype could not split a clustered spectrum
 * culme_errorString returns a human readable description of a return code
 *-----------------------------------------------------------------------------*/
const char *culme_errorString(int error);

/*-----------------------------------------------------------------------------
 * naming and conventions
 *
 * function names follow culme_<p><Eq>[Variant] with the precision prefix
 * <p> in s (float), d (double), c (cuComplex), z (cuDoubleComplex), the
 * four variants of one equation only differ in the matrix element type
 *
 * triangular solvers (Tr*, Tg*) expect the coefficient matrices in (generalized)
 * Schur form as computed by LAPACK GEES/GGES:
 *   - real types (s, d): upper quasi-triangular matrices with 1x1/2x2 diagonal
 *     blocks, trans options 'N' and 'T'
 *   - complex types (c, z): upper triangular matrices, trans options 'N' and
 *     'C' (the conjugate transpose, 'T' is accepted as a synonym for 'C')
 * the right-hand side is passed in d_X (d_E/d_F for the coupled equations) and
 * is overwritten by the solution
 *
 * general solvers (Ge*, Gg*) accept general coefficient matrices and use
 * matrix sign function and squared Smith iterations, see the README for the
 * spectral requirements of each solver, they return > 0 if the iteration did
 * not converge
 *
 * common parameters (in order of appearance in the signatures):
 *   transA, transB   'N' applies the coefficient as stored, 'T' its
 *                    transpose and 'C' its conjugate transpose, for the
 *                    real types 'T' and 'C' coincide, for the complex
 *                    types 'T' is accepted as a synonym for 'C', op1/op2
 *                    in the equations refer to transA/transB
 *   sgn, sgn1, sgn2  sign coupling of the equation terms, +1 or -1
 *   m, n             matrix dimensions, >= 0, m = 0 or n = 0 is a no-op
 *   d_A, ldA, ...    device pointers to column-major matrices and their
 *                    leading dimensions, ld* >= max(1, rows), coefficient
 *                    matrices are read-only and never overwritten (except
 *                    by the Schur frontends with fact = 'N')
 *   d_X, ldX         right-hand side on entry, overwritten in place by
 *                    the solution on successful return
 *   d_buffer         device workspace of at least the *BufferSize size,
 *                    obtain with cudaMalloc (the internal sub-allocations
 *                    assume the 256 byte alignment it guarantees)
 *   h_buffer         host workspace of at least the *BufferSize size, a
 *                    plain malloc allocation suffices
 *
 * workspace contract: every solver has a *BufferSize companion that takes
 * only the dimensions and returns the required device and host workspace
 * in bytes, the sizes depend on the dimensions only (never on the matrix
 * values), so one allocation can be reused for all subsequent solves of
 * the same or smaller size, the contents are scratch and carry no state
 * between calls
 *
 * execution semantics: all work runs on the stream of the calling thread
 * (culme_setStream), the iterative solvers synchronize this stream
 * internally for their convergence control, so the solution is ready when
 * the call returns, the library keeps all of its state (stream, seed,
 * handles, tuning) in thread locals, concurrent calls from different host
 * threads are safe and serialize only inside CUDA
 *
 * all matrices are stored column-major on the device, like in LAPACK a
 * function validates its arguments first and returns -1 without touching
 * any data if the dimensions, leading dimensions or flags are invalid
 *-----------------------------------------------------------------------------*/

/*-----------------------------------------------------------------------------
 * TRSYLV: standard Sylvester equation
 *   op1(A) * X + sgn * X * op2(B) = Y
 * A m-by-m and B n-by-n upper (quasi-)triangular, sgn = +1 or -1
 *-----------------------------------------------------------------------------*/
int culme_sTrSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dTrSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cTrSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zTrSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sTrSylv(const char transA, const char transB, const float sgn, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dTrSylv(const char transA, const char transB, const double sgn, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cTrSylv(const char transA, const char transB, const float sgn, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zTrSylv(const char transA, const char transB, const double sgn, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * TRSYLV2: discrete-time Sylvester equation
 *   op1(A) * X * op2(B) + sgn * X = Y
 *-----------------------------------------------------------------------------*/
int culme_sTrSylv2BufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dTrSylv2BufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cTrSylv2BufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zTrSylv2BufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sTrSylv2(const char transA, const char transB, const float sgn, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dTrSylv2(const char transA, const char transB, const double sgn, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cTrSylv2(const char transA, const char transB, const float sgn, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zTrSylv2(const char transA, const char transB, const double sgn, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * TRLYAP: standard Lyapunov equation
 *   op1(A) * X + X * op1(A)^H = Y
 *-----------------------------------------------------------------------------*/
int culme_sTrLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dTrLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cTrLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zTrLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sTrLyap(const char transA, const int m, const float *d_A, const int ldA, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dTrLyap(const char transA, const int m, const double *d_A, const int ldA, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cTrLyap(const char transA, const int m, const cuComplex *d_A, const int ldA, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zTrLyap(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * TRSTEIN: standard Stein (discrete-time Lyapunov) equation
 *   op1(A) * X * op1(A)^H - X = Y
 *-----------------------------------------------------------------------------*/
int culme_sTrSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dTrSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cTrSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zTrSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sTrStein(const char transA, const int m, const float *d_A, const int ldA, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dTrStein(const char transA, const int m, const double *d_A, const int ldA, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cTrStein(const char transA, const int m, const cuComplex *d_A, const int ldA, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zTrStein(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * TGSYLV: generalized Sylvester equation
 *   op1(A) * X * op2(B) + sgn * op1(C) * X * op2(D) = Y
 * (A, C) m-by-m and (B, D) n-by-n in generalized Schur form, A (quasi-)upper
 * triangular, C upper triangular, B or D may be quasi upper triangular
 *-----------------------------------------------------------------------------*/
int culme_sTgSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dTgSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cTgSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zTgSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sTgSylv(const char transA, const char transB, const float sgn, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, const float *d_C, const int ldC, const float *d_D, const int ldD, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dTgSylv(const char transA, const char transB, const double sgn, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, const double *d_C, const int ldC, const double *d_D, const int ldD, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cTgSylv(const char transA, const char transB, const float sgn, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, const cuComplex *d_C, const int ldC, const cuComplex *d_D, const int ldD, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zTgSylv(const char transA, const char transB, const double sgn, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, const cuDoubleComplex *d_C, const int ldC, const cuDoubleComplex *d_D, const int ldD, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * TGLYAP: generalized Lyapunov equation
 *   op1(A) * X * op1(B)^H + op1(B) * X * op1(A)^H = Y
 * (A, B) m-by-m in generalized Schur form, A (quasi-)upper triangular and B
 * upper triangular
 *-----------------------------------------------------------------------------*/
int culme_sTgLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dTgLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cTgLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zTgLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sTgLyap(const char transA, const int m, const float *d_A, const int ldA, const float *d_B, const int ldB, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dTgLyap(const char transA, const int m, const double *d_A, const int ldA, const double *d_B, const int ldB, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cTgLyap(const char transA, const int m, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zTgLyap(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * TGSTEIN: generalized Stein (discrete-time Lyapunov) equation
 *   op1(A) * X * op1(A)^H - op1(B) * X * op1(B)^H = Y
 * (A, B) m-by-m in generalized Schur form, A (quasi-)upper triangular and B
 * upper triangular
 *-----------------------------------------------------------------------------*/
int culme_sTgSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dTgSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cTgSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zTgSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sTgStein(const char transA, const int m, const float *d_A, const int ldA, const float *d_B, const int ldB, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dTgStein(const char transA, const int m, const double *d_A, const int ldA, const double *d_B, const int ldB, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cTgStein(const char transA, const int m, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zTgStein(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * TGCSYLV: generalized coupled Sylvester equation
 *   op1(A) * R + sgn1 * L * op2(B) = E
 *   op1(C) * R + sgn2 * L * op2(D) = F
 * the right-hand sides E and F are overwritten by the solutions R and L
 *-----------------------------------------------------------------------------*/
int culme_sTgCSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dTgCSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cTgCSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zTgCSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sTgCSylv(const char transA, const char transB, const float sgn1, const float sgn2, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, const float *d_C, const int ldC, const float *d_D, const int ldD, float *d_E, const int ldE, float *d_F, const int ldF, void *d_buffer, void *h_buffer);
int culme_dTgCSylv(const char transA, const char transB, const double sgn1, const double sgn2, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, const double *d_C, const int ldC, const double *d_D, const int ldD, double *d_E, const int ldE, double *d_F, const int ldF, void *d_buffer, void *h_buffer);
int culme_cTgCSylv(const char transA, const char transB, const float sgn1, const float sgn2, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, const cuComplex *d_C, const int ldC, const cuComplex *d_D, const int ldD, cuComplex *d_E, const int ldE, cuComplex *d_F, const int ldF, void *d_buffer, void *h_buffer);
int culme_zTgCSylv(const char transA, const char transB, const double sgn1, const double sgn2, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, const cuDoubleComplex *d_C, const int ldC, const cuDoubleComplex *d_D, const int ldD, cuDoubleComplex *d_E, const int ldE, cuDoubleComplex *d_F, const int ldF, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * TGCSYLV_DUAL: dual generalized coupled Sylvester equation
 *   op1(A)^H * R + op1(C)^H * L = E
 *   sgn1 * R * op2(B)^H + sgn2 * L * op2(D)^H = F
 * the right-hand sides E and F are overwritten by the solutions R and L
 *-----------------------------------------------------------------------------*/
int culme_sTgCSylvDualBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dTgCSylvDualBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cTgCSylvDualBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zTgCSylvDualBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sTgCSylvDual(const char transA, const char transB, const float sgn1, const float sgn2, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, const float *d_C, const int ldC, const float *d_D, const int ldD, float *d_E, const int ldE, float *d_F, const int ldF, void *d_buffer, void *h_buffer);
int culme_dTgCSylvDual(const char transA, const char transB, const double sgn1, const double sgn2, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, const double *d_C, const int ldC, const double *d_D, const int ldD, double *d_E, const int ldE, double *d_F, const int ldF, void *d_buffer, void *h_buffer);
int culme_cTgCSylvDual(const char transA, const char transB, const float sgn1, const float sgn2, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, const cuComplex *d_C, const int ldC, const cuComplex *d_D, const int ldD, cuComplex *d_E, const int ldE, cuComplex *d_F, const int ldF, void *d_buffer, void *h_buffer);
int culme_zTgCSylvDual(const char transA, const char transB, const double sgn1, const double sgn2, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, const cuDoubleComplex *d_C, const int ldC, const cuDoubleComplex *d_D, const int ldD, cuDoubleComplex *d_E, const int ldE, cuDoubleComplex *d_F, const int ldF, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * GELYAP: standard Lyapunov equation with general coefficient matrix
 *   op1(A) * X + X * op1(A)^H = Y
 * solved by the matrix sign function Newton iteration, requires all
 * eigenvalues of A in the open left or open right half plane
 *-----------------------------------------------------------------------------*/
int culme_sGeLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGeLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGeLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGeLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGeLyap(const char transA, const int m, const float *d_A, const int ldA, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dGeLyap(const char transA, const int m, const double *d_A, const int ldA, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cGeLyap(const char transA, const int m, const cuComplex *d_A, const int ldA, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zGeLyap(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * batched solvers: many small equations at once,  i = 0..batchCount-1
 *   GELYAPBATCHED   op1(A_i) X_i + X_i op1(A_i)^H = Y_i
 *   GESYLVBATCHED   op1(A_i) X_i + sgn X_i op2(B_i) = Y_i
 *   GESTEINBATCHED  op1(A_i) X_i op1(A_i)^H - X_i = Y_i
 *   GESYLV2BATCHED  op1(A_i) X_i op2(B_i) + sgn X_i = Y_i
 * strided batched storage like cublas<t>gemmStridedBatched: problem i reads
 * its coefficients at d_A + i * strideA (d_B + i * strideB) and iterates
 * its right-hand side in place at d_X + i * strideX
 * one batched iteration drives the whole batch: the sign function Newton
 * iteration (LYAP/SYLV) with batched LU inversions and per-problem
 * determinantal scaling, the squared Smith iteration (STEIN/SYLV2) from
 * strided batched GEMMs only; convergence is tracked per problem and
 * converged sign problems are frozen while the rest keeps iterating
 * intended for many small problems (dimensions up to a few hundred) where
 * individual Ge* calls cannot saturate the device
 * the spectral requirements of the corresponding single-problem solvers
 * apply to every batch entry: eigenvalues of each A_i (and sgn B_i) in a
 * common open half plane for LYAP/SYLV, rho(A_i) < 1 for STEIN and
 * rho(A_i) rho(B_i) < 1 for SYLV2
 *-----------------------------------------------------------------------------*/
int culme_sGeLyapBatchedBufferSize(const int m, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGeLyapBatchedBufferSize(const int m, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGeLyapBatchedBufferSize(const int m, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGeLyapBatchedBufferSize(const int m, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGeLyapBatched(const char transA, const int m, const float *d_A, const int ldA, const long long strideA, float *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);
int culme_dGeLyapBatched(const char transA, const int m, const double *d_A, const int ldA, const long long strideA, double *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);
int culme_cGeLyapBatched(const char transA, const int m, const cuComplex *d_A, const int ldA, const long long strideA, cuComplex *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);
int culme_zGeLyapBatched(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, const long long strideA, cuDoubleComplex *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);

int culme_sGeSylvBatchedBufferSize(const int m, const int n, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGeSylvBatchedBufferSize(const int m, const int n, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGeSylvBatchedBufferSize(const int m, const int n, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGeSylvBatchedBufferSize(const int m, const int n, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGeSylvBatched(const char transA, const char transB, const float sgn, const int m, const int n, const float *d_A, const int ldA, const long long strideA, const float *d_B, const int ldB, const long long strideB, float *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);
int culme_dGeSylvBatched(const char transA, const char transB, const double sgn, const int m, const int n, const double *d_A, const int ldA, const long long strideA, const double *d_B, const int ldB, const long long strideB, double *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);
int culme_cGeSylvBatched(const char transA, const char transB, const float sgn, const int m, const int n, const cuComplex *d_A, const int ldA, const long long strideA, const cuComplex *d_B, const int ldB, const long long strideB, cuComplex *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);
int culme_zGeSylvBatched(const char transA, const char transB, const double sgn, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const long long strideA, const cuDoubleComplex *d_B, const int ldB, const long long strideB, cuDoubleComplex *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);

int culme_sGeSteinBatchedBufferSize(const int m, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGeSteinBatchedBufferSize(const int m, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGeSteinBatchedBufferSize(const int m, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGeSteinBatchedBufferSize(const int m, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGeSteinBatched(const char transA, const int m, const float *d_A, const int ldA, const long long strideA, float *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);
int culme_dGeSteinBatched(const char transA, const int m, const double *d_A, const int ldA, const long long strideA, double *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);
int culme_cGeSteinBatched(const char transA, const int m, const cuComplex *d_A, const int ldA, const long long strideA, cuComplex *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);
int culme_zGeSteinBatched(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, const long long strideA, cuDoubleComplex *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);

int culme_sGeSylv2BatchedBufferSize(const int m, const int n, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGeSylv2BatchedBufferSize(const int m, const int n, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGeSylv2BatchedBufferSize(const int m, const int n, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGeSylv2BatchedBufferSize(const int m, const int n, const int batchCount, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGeSylv2Batched(const char transA, const char transB, const float sgn, const int m, const int n, const float *d_A, const int ldA, const long long strideA, const float *d_B, const int ldB, const long long strideB, float *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);
int culme_dGeSylv2Batched(const char transA, const char transB, const double sgn, const int m, const int n, const double *d_A, const int ldA, const long long strideA, const double *d_B, const int ldB, const long long strideB, double *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);
int culme_cGeSylv2Batched(const char transA, const char transB, const float sgn, const int m, const int n, const cuComplex *d_A, const int ldA, const long long strideA, const cuComplex *d_B, const int ldB, const long long strideB, cuComplex *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);
int culme_zGeSylv2Batched(const char transA, const char transB, const double sgn, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const long long strideA, const cuDoubleComplex *d_B, const int ldB, const long long strideB, cuDoubleComplex *d_X, const int ldX, const long long strideX, const int batchCount, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * GESTEIN: standard Stein equation with general coefficient matrix
 *   op1(A) * X * op1(A)^H - X = Y
 * solved by the squared Smith iteration, requires the spectral radius of A
 * less than one
 *-----------------------------------------------------------------------------*/
int culme_sGeSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGeSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGeSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGeSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGeStein(const char transA, const int m, const float *d_A, const int ldA, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dGeStein(const char transA, const int m, const double *d_A, const int ldA, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cGeStein(const char transA, const int m, const cuComplex *d_A, const int ldA, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zGeStein(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * GESYLV: standard Sylvester equation with general coefficient matrices
 *   op1(A) * X + sgn * X * op2(B) = Y
 * solved by the matrix sign function Newton iteration, requires the
 * eigenvalues of op1(A) and sgn * op2(B) in the same open half plane
 *-----------------------------------------------------------------------------*/
int culme_sGeSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGeSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGeSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGeSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGeSylv(const char transA, const char transB, const float sgn, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dGeSylv(const char transA, const char transB, const double sgn, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cGeSylv(const char transA, const char transB, const float sgn, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zGeSylv(const char transA, const char transB, const double sgn, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * GESYLV2: discrete-time Sylvester equation with general coefficient matrices
 *   op1(A) * X * op2(B) + sgn * X = Y
 * solved by the squared Smith iteration, requires the product of the spectral
 * radii of A and B less than one
 *-----------------------------------------------------------------------------*/
int culme_sGeSylv2BufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGeSylv2BufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGeSylv2BufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGeSylv2BufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGeSylv2(const char transA, const char transB, const float sgn, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dGeSylv2(const char transA, const char transB, const double sgn, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cGeSylv2(const char transA, const char transB, const float sgn, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zGeSylv2(const char transA, const char transB, const double sgn, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * GGLYAP: generalized Lyapunov equation with general coefficient matrices
 *   op1(A) * X * op1(B)^H + op1(B) * X * op1(A)^H = Y
 * reduced with the LU factorization of B to a standard Lyapunov equation and
 * solved by the matrix sign function Newton iteration, requires B invertible
 * and all eigenvalues of the pencil (A, B) in the open left or open right
 * half plane
 *-----------------------------------------------------------------------------*/
int culme_sGgLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGgLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGgLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGgLyapBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGgLyap(const char transA, const int m, const float *d_A, const int ldA, const float *d_B, const int ldB, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dGgLyap(const char transA, const int m, const double *d_A, const int ldA, const double *d_B, const int ldB, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cGgLyap(const char transA, const int m, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zGgLyap(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * GGSTEIN: generalized Stein equation with general coefficient matrices
 *   op1(A) * X * op1(A)^H - op1(B) * X * op1(B)^H = Y
 * reduced with the LU factorization of B to a standard Stein equation and
 * solved by the squared Smith iteration, requires B invertible and all
 * eigenvalues of the pencil (A, B) inside the unit circle
 *-----------------------------------------------------------------------------*/
int culme_sGgSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGgSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGgSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGgSteinBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGgStein(const char transA, const int m, const float *d_A, const int ldA, const float *d_B, const int ldB, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dGgStein(const char transA, const int m, const double *d_A, const int ldA, const double *d_B, const int ldB, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cGgStein(const char transA, const int m, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zGgStein(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * GGSYLV: generalized Sylvester equation with general coefficient matrices
 *   op1(A) * X * op2(B) + sgn * op1(C) * X * op2(D) = Y
 * reduced with the LU factorizations of C and B to a standard Sylvester
 * equation and solved by the matrix sign function Newton iteration, requires
 * B and C invertible and the eigenvalues of the pencils (A, C) and
 * sgn * (D, B) in the same open half plane
 *-----------------------------------------------------------------------------*/
int culme_sGgSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGgSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGgSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGgSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGgSylv(const char transA, const char transB, const float sgn, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, const float *d_C, const int ldC, const float *d_D, const int ldD, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dGgSylv(const char transA, const char transB, const double sgn, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, const double *d_C, const int ldC, const double *d_D, const int ldD, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cGgSylv(const char transA, const char transB, const float sgn, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, const cuComplex *d_C, const int ldC, const cuComplex *d_D, const int ldD, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zGgSylv(const char transA, const char transB, const double sgn, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, const cuDoubleComplex *d_C, const int ldC, const cuDoubleComplex *d_D, const int ldD, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * GGCSYLV: generalized coupled Sylvester equation with general coefficient
 * matrices
 *   op1(A) * R + sgn1 * L * op2(B) = E
 *   op1(C) * R + sgn2 * L * op2(D) = F
 * reduced by eliminating L to a discrete-time Sylvester equation and solved
 * by the squared Smith iteration, requires B and C invertible and the product
 * of the spectral radii of op1(C)^-1 op1(A) and op2(D) op2(B)^-1 less than
 * one, the right-hand sides E and F are overwritten by the solutions R and L
 *-----------------------------------------------------------------------------*/
int culme_sGgCSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGgCSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGgCSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGgCSylvBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGgCSylv(const char transA, const char transB, const float sgn1, const float sgn2, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, const float *d_C, const int ldC, const float *d_D, const int ldD, float *d_E, const int ldE, float *d_F, const int ldF, void *d_buffer, void *h_buffer);
int culme_dGgCSylv(const char transA, const char transB, const double sgn1, const double sgn2, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, const double *d_C, const int ldC, const double *d_D, const int ldD, double *d_E, const int ldE, double *d_F, const int ldF, void *d_buffer, void *h_buffer);
int culme_cGgCSylv(const char transA, const char transB, const float sgn1, const float sgn2, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, const cuComplex *d_C, const int ldC, const cuComplex *d_D, const int ldD, cuComplex *d_E, const int ldE, cuComplex *d_F, const int ldF, void *d_buffer, void *h_buffer);
int culme_zGgCSylv(const char transA, const char transB, const double sgn1, const double sgn2, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, const cuDoubleComplex *d_C, const int ldC, const cuDoubleComplex *d_D, const int ldD, cuDoubleComplex *d_E, const int ldE, cuDoubleComplex *d_F, const int ldF, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * GGCSYLV_DUAL: dual generalized coupled Sylvester equation with general
 * coefficient matrices
 *   op1(A)^H * R + op1(C)^H * L = E
 *   sgn1 * R * op2(B)^H + sgn2 * L * op2(D)^H = F
 * reduced by eliminating R to a discrete-time Sylvester equation and solved
 * by the squared Smith iteration, requires A and D invertible, the right-hand
 * sides E and F are overwritten by the solutions R and L
 *-----------------------------------------------------------------------------*/
int culme_sGgCSylvDualBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGgCSylvDualBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGgCSylvDualBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGgCSylvDualBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGgCSylvDual(const char transA, const char transB, const float sgn1, const float sgn2, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, const float *d_C, const int ldC, const float *d_D, const int ldD, float *d_E, const int ldE, float *d_F, const int ldF, void *d_buffer, void *h_buffer);
int culme_dGgCSylvDual(const char transA, const char transB, const double sgn1, const double sgn2, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, const double *d_C, const int ldC, const double *d_D, const int ldD, double *d_E, const int ldE, double *d_F, const int ldF, void *d_buffer, void *h_buffer);
int culme_cGgCSylvDual(const char transA, const char transB, const float sgn1, const float sgn2, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, const cuComplex *d_C, const int ldC, const cuComplex *d_D, const int ldD, cuComplex *d_E, const int ldE, cuComplex *d_F, const int ldF, void *d_buffer, void *h_buffer);
int culme_zGgCSylvDual(const char transA, const char transB, const double sgn1, const double sgn2, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, const cuDoubleComplex *d_C, const int ldC, const cuDoubleComplex *d_D, const int ldD, cuDoubleComplex *d_E, const int ldE, cuDoubleComplex *d_F, const int ldF, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * relative residuals
 * the residuals of all supported matrix equations are computed entirely on
 * the GPU as
 *   res = || Y - eq(X) ||_F / ( (sum of coefficient norm products) ||X||_F + ||Y||_F )
 * e.g. for SYLV
 *   res = || Y - op1(A) X - sgn X op2(B) ||_F / ( (||A||_F + ||B||_F) ||X||_F + ||Y||_F )
 * the coefficient matrices are treated as general dense matrices, so the
 * routines apply to the triangular (Tr, Tg) and the general (Ge, Gg)
 * solvers alike, d_X is the computed solution and d_Y the original right-hand
 * side (d_R/d_L and d_E/d_F for the coupled equations), the workspace is
 * queried with the *BufferSize functions (device memory only)
 *-----------------------------------------------------------------------------*/
int culme_sSylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_dSylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_cSylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_zSylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize);

int culme_sSylvResidual(const char transA, const char transB, const float sgn, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, const float *d_X, const int ldX, const float *d_Y, const int ldY, float *residual, void *d_buffer);
int culme_dSylvResidual(const char transA, const char transB, const double sgn, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, const double *d_X, const int ldX, const double *d_Y, const int ldY, double *residual, void *d_buffer);
int culme_cSylvResidual(const char transA, const char transB, const float sgn, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, const cuComplex *d_X, const int ldX, const cuComplex *d_Y, const int ldY, float *residual, void *d_buffer);
int culme_zSylvResidual(const char transA, const char transB, const double sgn, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, const cuDoubleComplex *d_X, const int ldX, const cuDoubleComplex *d_Y, const int ldY, double *residual, void *d_buffer);

int culme_sSylv2ResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_dSylv2ResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_cSylv2ResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_zSylv2ResidualBufferSize(const int m, const int n, size_t *d_bufferSize);

int culme_sSylv2Residual(const char transA, const char transB, const float sgn, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, const float *d_X, const int ldX, const float *d_Y, const int ldY, float *residual, void *d_buffer);
int culme_dSylv2Residual(const char transA, const char transB, const double sgn, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, const double *d_X, const int ldX, const double *d_Y, const int ldY, double *residual, void *d_buffer);
int culme_cSylv2Residual(const char transA, const char transB, const float sgn, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, const cuComplex *d_X, const int ldX, const cuComplex *d_Y, const int ldY, float *residual, void *d_buffer);
int culme_zSylv2Residual(const char transA, const char transB, const double sgn, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, const cuDoubleComplex *d_X, const int ldX, const cuDoubleComplex *d_Y, const int ldY, double *residual, void *d_buffer);

int culme_sLyapResidualBufferSize(const int m, size_t *d_bufferSize);
int culme_dLyapResidualBufferSize(const int m, size_t *d_bufferSize);
int culme_cLyapResidualBufferSize(const int m, size_t *d_bufferSize);
int culme_zLyapResidualBufferSize(const int m, size_t *d_bufferSize);

int culme_sLyapResidual(const char transA, const int m, const float *d_A, const int ldA, const float *d_X, const int ldX, const float *d_Y, const int ldY, float *residual, void *d_buffer);
int culme_dLyapResidual(const char transA, const int m, const double *d_A, const int ldA, const double *d_X, const int ldX, const double *d_Y, const int ldY, double *residual, void *d_buffer);
int culme_cLyapResidual(const char transA, const int m, const cuComplex *d_A, const int ldA, const cuComplex *d_X, const int ldX, const cuComplex *d_Y, const int ldY, float *residual, void *d_buffer);
int culme_zLyapResidual(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_X, const int ldX, const cuDoubleComplex *d_Y, const int ldY, double *residual, void *d_buffer);

int culme_sSteinResidualBufferSize(const int m, size_t *d_bufferSize);
int culme_dSteinResidualBufferSize(const int m, size_t *d_bufferSize);
int culme_cSteinResidualBufferSize(const int m, size_t *d_bufferSize);
int culme_zSteinResidualBufferSize(const int m, size_t *d_bufferSize);

int culme_sSteinResidual(const char transA, const int m, const float *d_A, const int ldA, const float *d_X, const int ldX, const float *d_Y, const int ldY, float *residual, void *d_buffer);
int culme_dSteinResidual(const char transA, const int m, const double *d_A, const int ldA, const double *d_X, const int ldX, const double *d_Y, const int ldY, double *residual, void *d_buffer);
int culme_cSteinResidual(const char transA, const int m, const cuComplex *d_A, const int ldA, const cuComplex *d_X, const int ldX, const cuComplex *d_Y, const int ldY, float *residual, void *d_buffer);
int culme_zSteinResidual(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_X, const int ldX, const cuDoubleComplex *d_Y, const int ldY, double *residual, void *d_buffer);

int culme_sGSylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_dGSylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_cGSylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_zGSylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize);

int culme_sGSylvResidual(const char transA, const char transB, const float sgn, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, const float *d_C, const int ldC, const float *d_D, const int ldD, const float *d_X, const int ldX, const float *d_Y, const int ldY, float *residual, void *d_buffer);
int culme_dGSylvResidual(const char transA, const char transB, const double sgn, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, const double *d_C, const int ldC, const double *d_D, const int ldD, const double *d_X, const int ldX, const double *d_Y, const int ldY, double *residual, void *d_buffer);
int culme_cGSylvResidual(const char transA, const char transB, const float sgn, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, const cuComplex *d_C, const int ldC, const cuComplex *d_D, const int ldD, const cuComplex *d_X, const int ldX, const cuComplex *d_Y, const int ldY, float *residual, void *d_buffer);
int culme_zGSylvResidual(const char transA, const char transB, const double sgn, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, const cuDoubleComplex *d_C, const int ldC, const cuDoubleComplex *d_D, const int ldD, const cuDoubleComplex *d_X, const int ldX, const cuDoubleComplex *d_Y, const int ldY, double *residual, void *d_buffer);

int culme_sGLyapResidualBufferSize(const int m, size_t *d_bufferSize);
int culme_dGLyapResidualBufferSize(const int m, size_t *d_bufferSize);
int culme_cGLyapResidualBufferSize(const int m, size_t *d_bufferSize);
int culme_zGLyapResidualBufferSize(const int m, size_t *d_bufferSize);

int culme_sGLyapResidual(const char transA, const int m, const float *d_A, const int ldA, const float *d_B, const int ldB, const float *d_X, const int ldX, const float *d_Y, const int ldY, float *residual, void *d_buffer);
int culme_dGLyapResidual(const char transA, const int m, const double *d_A, const int ldA, const double *d_B, const int ldB, const double *d_X, const int ldX, const double *d_Y, const int ldY, double *residual, void *d_buffer);
int culme_cGLyapResidual(const char transA, const int m, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, const cuComplex *d_X, const int ldX, const cuComplex *d_Y, const int ldY, float *residual, void *d_buffer);
int culme_zGLyapResidual(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, const cuDoubleComplex *d_X, const int ldX, const cuDoubleComplex *d_Y, const int ldY, double *residual, void *d_buffer);

int culme_sGSteinResidualBufferSize(const int m, size_t *d_bufferSize);
int culme_dGSteinResidualBufferSize(const int m, size_t *d_bufferSize);
int culme_cGSteinResidualBufferSize(const int m, size_t *d_bufferSize);
int culme_zGSteinResidualBufferSize(const int m, size_t *d_bufferSize);

int culme_sGSteinResidual(const char transA, const int m, const float *d_A, const int ldA, const float *d_B, const int ldB, const float *d_X, const int ldX, const float *d_Y, const int ldY, float *residual, void *d_buffer);
int culme_dGSteinResidual(const char transA, const int m, const double *d_A, const int ldA, const double *d_B, const int ldB, const double *d_X, const int ldX, const double *d_Y, const int ldY, double *residual, void *d_buffer);
int culme_cGSteinResidual(const char transA, const int m, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, const cuComplex *d_X, const int ldX, const cuComplex *d_Y, const int ldY, float *residual, void *d_buffer);
int culme_zGSteinResidual(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, const cuDoubleComplex *d_X, const int ldX, const cuDoubleComplex *d_Y, const int ldY, double *residual, void *d_buffer);

int culme_sCSylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_dCSylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_cCSylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_zCSylvResidualBufferSize(const int m, const int n, size_t *d_bufferSize);

int culme_sCSylvResidual(const char transA, const char transB, const float sgn1, const float sgn2, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, const float *d_C, const int ldC, const float *d_D, const int ldD, const float *d_R, const int ldR, const float *d_L, const int ldL, const float *d_E, const int ldE, const float *d_F, const int ldF, float *residual, void *d_buffer);
int culme_dCSylvResidual(const char transA, const char transB, const double sgn1, const double sgn2, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, const double *d_C, const int ldC, const double *d_D, const int ldD, const double *d_R, const int ldR, const double *d_L, const int ldL, const double *d_E, const int ldE, const double *d_F, const int ldF, double *residual, void *d_buffer);
int culme_cCSylvResidual(const char transA, const char transB, const float sgn1, const float sgn2, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, const cuComplex *d_C, const int ldC, const cuComplex *d_D, const int ldD, const cuComplex *d_R, const int ldR, const cuComplex *d_L, const int ldL, const cuComplex *d_E, const int ldE, const cuComplex *d_F, const int ldF, float *residual, void *d_buffer);
int culme_zCSylvResidual(const char transA, const char transB, const double sgn1, const double sgn2, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, const cuDoubleComplex *d_C, const int ldC, const cuDoubleComplex *d_D, const int ldD, const cuDoubleComplex *d_R, const int ldR, const cuDoubleComplex *d_L, const int ldL, const cuDoubleComplex *d_E, const int ldE, const cuDoubleComplex *d_F, const int ldF, double *residual, void *d_buffer);

int culme_sCSylvDualResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_dCSylvDualResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_cCSylvDualResidualBufferSize(const int m, const int n, size_t *d_bufferSize);
int culme_zCSylvDualResidualBufferSize(const int m, const int n, size_t *d_bufferSize);

int culme_sCSylvDualResidual(const char transA, const char transB, const float sgn1, const float sgn2, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, const float *d_C, const int ldC, const float *d_D, const int ldD, const float *d_R, const int ldR, const float *d_L, const int ldL, const float *d_E, const int ldE, const float *d_F, const int ldF, float *residual, void *d_buffer);
int culme_dCSylvDualResidual(const char transA, const char transB, const double sgn1, const double sgn2, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, const double *d_C, const int ldC, const double *d_D, const int ldD, const double *d_R, const int ldR, const double *d_L, const int ldL, const double *d_E, const int ldE, const double *d_F, const int ldF, double *residual, void *d_buffer);
int culme_cCSylvDualResidual(const char transA, const char transB, const float sgn1, const float sgn2, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, const cuComplex *d_C, const int ldC, const cuComplex *d_D, const int ldD, const cuComplex *d_R, const int ldR, const cuComplex *d_L, const int ldL, const cuComplex *d_E, const int ldE, const cuComplex *d_F, const int ldF, float *residual, void *d_buffer);
int culme_zCSylvDualResidual(const char transA, const char transB, const double sgn1, const double sgn2, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, const cuDoubleComplex *d_C, const int ldC, const cuDoubleComplex *d_D, const int ldD, const cuDoubleComplex *d_R, const int ldR, const cuDoubleComplex *d_L, const int ldL, const cuDoubleComplex *d_E, const int ldE, const cuDoubleComplex *d_F, const int ldF, double *residual, void *d_buffer);

/*-----------------------------------------------------------------------------
 * GECARE: continuous-time algebraic Riccati equation with general dense
 * coefficients
 *   trans = 'N':      op(A) = A,    A^H X + X A - X G X + Q = 0
 *   trans = 'T'/'C':  op(A) = A^H,  A X + X A^H - X G X + Q = 0
 * G and Q Hermitian positive semidefinite, (op(A), G) stabilizable and
 * (Q, op(A)) detectable, the right-hand side Q is passed in d_X and
 * overwritten by the stabilizing solution X
 * algorithm: matrix sign function of the 2m x 2m Hamiltonian followed by
 * Newton polishing steps with the sign function Lyapunov solver
 *-----------------------------------------------------------------------------*/
int culme_sGeCAREBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGeCAREBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGeCAREBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGeCAREBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGeCARE(const char trans, const int m, const float *d_A, const int ldA, const float *d_G, const int ldG, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dGeCARE(const char trans, const int m, const double *d_A, const int ldA, const double *d_G, const int ldG, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cGeCARE(const char trans, const int m, const cuComplex *d_A, const int ldA, const cuComplex *d_G, const int ldG, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zGeCARE(const char trans, const int m, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_G, const int ldG, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * GEDARE: discrete-time algebraic Riccati equation with general dense
 * coefficients
 *   trans = 'N':      op(A) = A,    X = A^H X (I + G X)^-1 A + Q
 *   trans = 'T'/'C':  op(A) = A^H,  X = A X (I + G X)^-1 A^H + Q
 * G and Q Hermitian positive semidefinite, (op(A), G) stabilizable and
 * (Q, op(A)) detectable, the right-hand side Q is passed in d_X and
 * overwritten by the stabilizing solution X
 * algorithm: structure preserving doubling (quadratically convergent)
 *-----------------------------------------------------------------------------*/
int culme_sGeDAREBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGeDAREBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGeDAREBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGeDAREBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGeDARE(const char trans, const int m, const float *d_A, const int ldA, const float *d_G, const int ldG, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dGeDARE(const char trans, const int m, const double *d_A, const int ldA, const double *d_G, const int ldG, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cGeDARE(const char trans, const int m, const cuComplex *d_A, const int ldA, const cuComplex *d_G, const int ldG, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zGeDARE(const char trans, const int m, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_G, const int ldG, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * separation estimation
 *   sep(T) = sigma_min(T)   with   T : X -> op1(A) X + sgn X op2(B)
 * for the triangular Sylvester operator (TrSylvSep) and the triangular
 * Lyapunov operator op1(A) X + X op1(A)^H (TrLyapSep), the reciprocal
 * 1/sep bounds the sensitivity of the computed solution
 * the estimate runs a few power iteration steps on the inverse operator
 * (two triangular solves per step) and converges to sep from above,
 * *sep = 0 is returned if the operator is singular
 *-----------------------------------------------------------------------------*/
int culme_sTrSylvSepBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dTrSylvSepBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cTrSylvSepBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zTrSylvSepBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sTrSylvSep(const char transA, const char transB, const float sgn, const int m, const int n, const float *d_A, const int ldA, const float *d_B, const int ldB, double *sep, void *d_buffer, void *h_buffer);
int culme_dTrSylvSep(const char transA, const char transB, const double sgn, const int m, const int n, const double *d_A, const int ldA, const double *d_B, const int ldB, double *sep, void *d_buffer, void *h_buffer);
int culme_cTrSylvSep(const char transA, const char transB, const float sgn, const int m, const int n, const cuComplex *d_A, const int ldA, const cuComplex *d_B, const int ldB, double *sep, void *d_buffer, void *h_buffer);
int culme_zTrSylvSep(const char transA, const char transB, const double sgn, const int m, const int n, const cuDoubleComplex *d_A, const int ldA, const cuDoubleComplex *d_B, const int ldB, double *sep, void *d_buffer, void *h_buffer);

int culme_sTrLyapSepBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dTrLyapSepBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cTrLyapSepBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zTrLyapSepBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sTrLyapSep(const char transA, const int m, const float *d_A, const int ldA, double *sep, void *d_buffer, void *h_buffer);
int culme_dTrLyapSep(const char transA, const int m, const double *d_A, const int ldA, double *sep, void *d_buffer, void *h_buffer);
int culme_cTrLyapSep(const char transA, const int m, const cuComplex *d_A, const int ldA, double *sep, void *d_buffer, void *h_buffer);
int culme_zTrLyapSep(const char transA, const int m, const cuDoubleComplex *d_A, const int ldA, double *sep, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * SCHUR (experimental prototype): Schur decomposition A = Q * T * Q^H by
 * spectral divide and conquer over the matrix sign function
 * d_A (m x m) is overwritten by the Schur form T (real types: upper
 * quasi-triangular with 1x1/2x2 blocks, complex types: upper triangular),
 * d_Q receives the unitary Schur vectors (initialized internally)
 * the splits run along vertical lines (real types additionally separate
 * vertical clusters through the squared shifted block, complex types also
 * split along horizontal lines), a single m-fold eigenvalue beyond the
 * internal base case size cannot be separated and the routine returns 3,
 * 1/2 signal sign iteration failures
 *-----------------------------------------------------------------------------*/
int culme_sSchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dSchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cSchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zSchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sSchur(const int m, float *d_A, const int ldA, float *d_Q, const int ldQ, void *d_buffer, void *h_buffer);
int culme_dSchur(const int m, double *d_A, const int ldA, double *d_Q, const int ldQ, void *d_buffer, void *h_buffer);
int culme_cSchur(const int m, cuComplex *d_A, const int ldA, cuComplex *d_Q, const int ldQ, void *d_buffer, void *h_buffer);
int culme_zSchur(const int m, cuDoubleComplex *d_A, const int ldA, cuDoubleComplex *d_Q, const int ldQ, void *d_buffer, void *h_buffer);

/*-----------------------------------------------------------------------------
 * Schur frontends for the non-generalized equations with general dense
 * coefficients: reduction via culme_Schur, transform of the right-hand
 * side, triangular solve, back transform
 * no spectral requirements beyond solvability (unlike the sign/Smith based
 * Ge* solvers), the Schur prototype limitations apply (return 3 for
 * spectra clustered on one real part)
 * fact = 'N': d_A is overwritten by the Schur form T, d_Q receives the
 *             Schur vectors
 * fact = 'F': d_A/d_Q already hold T and Q from a previous call, the
 *             reduction is skipped (cheap solves for further right-hand
 *             sides)
 * the right-hand side Y is passed in d_X and overwritten by the solution
 *-----------------------------------------------------------------------------*/
int culme_sGeLyapSchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGeLyapSchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGeLyapSchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGeLyapSchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGeLyapSchur(const char fact, const char transA, const int m, float *d_A, const int ldA, float *d_Q, const int ldQ, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dGeLyapSchur(const char fact, const char transA, const int m, double *d_A, const int ldA, double *d_Q, const int ldQ, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cGeLyapSchur(const char fact, const char transA, const int m, cuComplex *d_A, const int ldA, cuComplex *d_Q, const int ldQ, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zGeLyapSchur(const char fact, const char transA, const int m, cuDoubleComplex *d_A, const int ldA, cuDoubleComplex *d_Q, const int ldQ, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

int culme_sGeSteinSchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGeSteinSchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGeSteinSchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGeSteinSchurBufferSize(const int m, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGeSteinSchur(const char fact, const char transA, const int m, float *d_A, const int ldA, float *d_Q, const int ldQ, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dGeSteinSchur(const char fact, const char transA, const int m, double *d_A, const int ldA, double *d_Q, const int ldQ, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cGeSteinSchur(const char fact, const char transA, const int m, cuComplex *d_A, const int ldA, cuComplex *d_Q, const int ldQ, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zGeSteinSchur(const char fact, const char transA, const int m, cuDoubleComplex *d_A, const int ldA, cuDoubleComplex *d_Q, const int ldQ, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

int culme_sGeSylvSchurBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGeSylvSchurBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGeSylvSchurBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGeSylvSchurBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGeSylvSchur(const char factA, const char factB, const char transA, const char transB, const float sgn, const int m, const int n, float *d_A, const int ldA, float *d_QA, const int ldQA, float *d_B, const int ldB, float *d_QB, const int ldQB, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dGeSylvSchur(const char factA, const char factB, const char transA, const char transB, const double sgn, const int m, const int n, double *d_A, const int ldA, double *d_QA, const int ldQA, double *d_B, const int ldB, double *d_QB, const int ldQB, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cGeSylvSchur(const char factA, const char factB, const char transA, const char transB, const float sgn, const int m, const int n, cuComplex *d_A, const int ldA, cuComplex *d_QA, const int ldQA, cuComplex *d_B, const int ldB, cuComplex *d_QB, const int ldQB, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zGeSylvSchur(const char factA, const char factB, const char transA, const char transB, const double sgn, const int m, const int n, cuDoubleComplex *d_A, const int ldA, cuDoubleComplex *d_QA, const int ldQA, cuDoubleComplex *d_B, const int ldB, cuDoubleComplex *d_QB, const int ldQB, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

int culme_sGeSylv2SchurBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_dGeSylv2SchurBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_cGeSylv2SchurBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);
int culme_zGeSylv2SchurBufferSize(const int m, const int n, size_t *d_bufferSize, size_t *h_bufferSize);

int culme_sGeSylv2Schur(const char factA, const char factB, const char transA, const char transB, const float sgn, const int m, const int n, float *d_A, const int ldA, float *d_QA, const int ldQA, float *d_B, const int ldB, float *d_QB, const int ldQB, float *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_dGeSylv2Schur(const char factA, const char factB, const char transA, const char transB, const double sgn, const int m, const int n, double *d_A, const int ldA, double *d_QA, const int ldQA, double *d_B, const int ldB, double *d_QB, const int ldQB, double *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_cGeSylv2Schur(const char factA, const char factB, const char transA, const char transB, const float sgn, const int m, const int n, cuComplex *d_A, const int ldA, cuComplex *d_QA, const int ldQA, cuComplex *d_B, const int ldB, cuComplex *d_QB, const int ldQB, cuComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);
int culme_zGeSylv2Schur(const char factA, const char factB, const char transA, const char transB, const double sgn, const int m, const int n, cuDoubleComplex *d_A, const int ldA, cuDoubleComplex *d_QA, const int ldQA, cuDoubleComplex *d_B, const int ldB, cuDoubleComplex *d_QB, const int ldQB, cuDoubleComplex *d_X, const int ldX, void *d_buffer, void *h_buffer);

#ifdef __cplusplus
}
#endif
