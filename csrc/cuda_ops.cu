#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>

static inline bool cuda_check(cudaError_t err, const char* file, int line) {
  if (err != cudaSuccess) {
    fprintf(stderr, "CUDA error %s:%d: %s\n", file, line, cudaGetErrorString(err));
    return false;
  }
  return true;
}

#define CUDA_CHECK(call) cuda_check((call), __FILE__, __LINE__)

extern "C" {

bool cuda_alloc(float** out, size_t count) {
  return CUDA_CHECK(cudaMalloc((void**)out, count * sizeof(float)));
}

bool cuda_free(float* ptr) {
  return CUDA_CHECK(cudaFree(ptr));
}

bool cuda_memcpy_htod(float* dst, const float* src, size_t count) {
  return CUDA_CHECK(cudaMemcpy(dst, src, count * sizeof(float), cudaMemcpyHostToDevice));
}

bool cuda_memcpy_dtoh(float* dst, const float* src, size_t count) {
  return CUDA_CHECK(cudaMemcpy(dst, src, count * sizeof(float), cudaMemcpyDeviceToHost));
}

__global__ void fill_kernel(float* out, float val, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = val;
}

bool cuda_fill(float* out, float val, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  fill_kernel<<<blocks, threads>>>(out, val, n);
  return CUDA_CHECK(cudaGetLastError());
}

__global__ void add_kernel(const float* a, const float* b, float* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = a[idx] + b[idx];
}

__global__ void sub_kernel(const float* a, const float* b, float* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = a[idx] - b[idx];
}

__global__ void mul_kernel(const float* a, const float* b, float* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = a[idx] * b[idx];
}

__global__ void mul_scalar_kernel(const float* a, float scalar, float* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = a[idx] * scalar;
}

__global__ void div_scalar_kernel(const float* a, float scalar, float* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = a[idx] / scalar;
}

__global__ void relu_kernel(const float* a, float* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = a[idx] > 0.0f ? a[idx] : 0.0f;
}

__global__ void relu_backward_kernel(const float* grad, const float* input, float* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = input[idx] > 0.0f ? grad[idx] : 0.0f;
}

__global__ void add_bias_kernel(const float* a, const float* b, float* out, int m, int n) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < m && col < n) {
    out[row * n + col] = a[row * n + col] + b[col];
  }
}

__global__ void sum_rows_kernel(const float* a, float* out, int m, int n) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < m && col < n) {
    atomicAdd(&out[col], a[row * n + col]);
  }
}

__global__ void matmul_kernel(const float* A, const float* B, float* C,
                              int a_rows, int a_cols, int b_rows, int b_cols,
                              int transA, int transB) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  int A_rows_t = transA ? a_cols : a_rows;
  int A_cols_t = transA ? a_rows : a_cols;
  int B_rows_t = transB ? b_cols : b_rows;
  int B_cols_t = transB ? b_rows : b_cols;

  if (row < A_rows_t && col < B_cols_t) {
    float sum = 0.0f;
    for (int k = 0; k < A_cols_t; ++k) {
      float aval = transA ? A[k * a_cols + row] : A[row * a_cols + k];
      float bval = transB ? B[col * b_cols + k] : B[k * b_cols + col];
      sum += aval * bval;
    }
    C[row * B_cols_t + col] = sum;
  }
}

bool cuda_add(const float* a, const float* b, float* out, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  add_kernel<<<blocks, threads>>>(a, b, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_sub(const float* a, const float* b, float* out, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  sub_kernel<<<blocks, threads>>>(a, b, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_mul(const float* a, const float* b, float* out, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  mul_kernel<<<blocks, threads>>>(a, b, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_mul_scalar(const float* a, float scalar, float* out, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  mul_scalar_kernel<<<blocks, threads>>>(a, scalar, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_div_scalar(const float* a, float scalar, float* out, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  div_scalar_kernel<<<blocks, threads>>>(a, scalar, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_relu(const float* a, float* out, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  relu_kernel<<<blocks, threads>>>(a, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_relu_backward(const float* grad, const float* input, float* out, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  relu_backward_kernel<<<blocks, threads>>>(grad, input, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_add_bias(const float* a, const float* b, float* out, int m, int n) {
  dim3 threads(16, 16);
  dim3 blocks((n + threads.x - 1) / threads.x, (m + threads.y - 1) / threads.y);
  add_bias_kernel<<<blocks, threads>>>(a, b, out, m, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_sum_rows(const float* a, float* out, int m, int n) {
  dim3 threads(16, 16);
  dim3 blocks((n + threads.x - 1) / threads.x, (m + threads.y - 1) / threads.y);
  sum_rows_kernel<<<blocks, threads>>>(a, out, m, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_matmul(const float* A, const float* B, float* C,
                 int a_rows, int a_cols, int b_rows, int b_cols,
                 int transA, int transB) {
  int A_rows_t = transA ? a_cols : a_rows;
  int B_cols_t = transB ? b_rows : b_cols;
  dim3 threads(16, 16);
  dim3 blocks((B_cols_t + threads.x - 1) / threads.x, (A_rows_t + threads.y - 1) / threads.y);
  matmul_kernel<<<blocks, threads>>>(A, B, C, a_rows, a_cols, b_rows, b_cols, transA, transB);
  return CUDA_CHECK(cudaGetLastError());
}

__global__ void sum_kernel(const float* a, float* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    atomicAdd(out, a[idx]);
  }
}

bool cuda_sum(const float* a, float* out, int n) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  sum_kernel<<<blocks, threads>>>(a, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

}
