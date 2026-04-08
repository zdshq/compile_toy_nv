#include <cuda_runtime.h>
#include <stdio.h>

// `cuda_check` 统一检查 CUDA API 调用是否成功。
static inline bool cuda_check(cudaError_t err, const char* file, int line) {
  if (err != cudaSuccess) {
    fprintf(stderr, "CUDA error %s:%d: %s\n", file, line, cudaGetErrorString(err));
    return false;
  }
  return true;
}

#define CUDA_CHECK(call) cuda_check((call), __FILE__, __LINE__)

namespace {

// `kElementwiseThreads` 是一维逐元素 kernel 默认线程数。
constexpr int kElementwiseThreads = 256;
// `kMatmulTile` 是 shared-memory matmul 使用的 tile 大小。
constexpr int kMatmulTile = 16;

template <bool HasBias>
__global__ void matmul_tiled_kernel(const float* A, const float* B, const float* bias, float* C,
                                    int a_rows, int a_cols, int b_rows, int b_cols,
                                    int transA, int transB) {
  // `As` 与 `Bs` 是当前 tile 的 shared-memory 缓冲区。
  __shared__ float As[kMatmulTile][kMatmulTile];
  __shared__ float Bs[kMatmulTile][kMatmulTile];

  // `row` 与 `col` 是当前线程负责输出元素的全局坐标。
  const int row = blockIdx.y * kMatmulTile + threadIdx.y;
  const int col = blockIdx.x * kMatmulTile + threadIdx.x;

  // `M`、`K`、`N` 是考虑转置后的矩阵乘维度。
  const int M = transA ? a_cols : a_rows;
  const int K = transA ? a_rows : a_cols;
  const int N = transB ? b_rows : b_cols;

  // `acc` 累积当前输出元素的乘加结果。
  float acc = 0.0f;
  // `tiles` 是沿着 K 维要遍历的 tile 数量。
  const int tiles = (K + kMatmulTile - 1) / kMatmulTile;

  for (int tile = 0; tile < tiles; ++tile) {
    // `a_k` 是当前线程从 A 中装载的数据所在的 K 坐标。
    const int a_k = tile * kMatmulTile + threadIdx.x;
    if (row < M && a_k < K) {
      // `a_index` 是 A 中对应元素的一维线性下标。
      const int a_index = transA ? (a_k * a_cols + row) : (row * a_cols + a_k);
      As[threadIdx.y][threadIdx.x] = A[a_index];
    } else {
      As[threadIdx.y][threadIdx.x] = 0.0f;
    }

    // `b_k` 是当前线程从 B 中装载的数据所在的 K 坐标。
    const int b_k = tile * kMatmulTile + threadIdx.y;
    if (col < N && b_k < K) {
      // `b_index` 是 B 中对应元素的一维线性下标。
      const int b_index = transB ? (col * b_cols + b_k) : (b_k * b_cols + col);
      Bs[threadIdx.y][threadIdx.x] = B[b_index];
    } else {
      Bs[threadIdx.y][threadIdx.x] = 0.0f;
    }

    __syncthreads();

#pragma unroll
    for (int k = 0; k < kMatmulTile; ++k) {
      acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    }

    __syncthreads();
  }

  if (row < M && col < N) {
    if (HasBias) {
      acc += bias[col];
    }
    C[row * N + col] = acc;
  }
}

__global__ void fill_kernel(float* out, float val, int n) {
  // `idx` 是当前线程处理的一维下标。
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = val;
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
  // `row` 与 `col` 是二维输出坐标。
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

__global__ void sum_kernel(const float* a, float* out, int n) {
  // `block_sum` 暂存当前 block 的局部规约结果。
  __shared__ float block_sum[kElementwiseThreads];
  // `tid` 是线程在线程块内的编号。
  int tid = threadIdx.x;
  // `idx` 是当前线程负责的起始全局下标。
  int idx = blockIdx.x * blockDim.x + tid;
  // `stride` 是网格跨步，用于处理超长向量。
  int stride = blockDim.x * gridDim.x;

  // `local` 累积当前线程负责的所有元素和。
  float local = 0.0f;
  for (int i = idx; i < n; i += stride) {
    local += a[i];
  }
  block_sum[tid] = local;
  __syncthreads();

  for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
    if (tid < offset) {
      block_sum[tid] += block_sum[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    atomicAdd(out, block_sum[0]);
  }
}

}  // namespace

extern "C" {

bool cuda_alloc(float** out, size_t count) {
  return CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(out), count * sizeof(float)));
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

bool cuda_fill(float* out, float val, int n) {
  // `blocks` 是一维 kernel 需要启动的 block 数。
  int blocks = (n + kElementwiseThreads - 1) / kElementwiseThreads;
  fill_kernel<<<blocks, kElementwiseThreads>>>(out, val, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_add(const float* a, const float* b, float* out, int n) {
  int blocks = (n + kElementwiseThreads - 1) / kElementwiseThreads;
  add_kernel<<<blocks, kElementwiseThreads>>>(a, b, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_sub(const float* a, const float* b, float* out, int n) {
  int blocks = (n + kElementwiseThreads - 1) / kElementwiseThreads;
  sub_kernel<<<blocks, kElementwiseThreads>>>(a, b, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_mul(const float* a, const float* b, float* out, int n) {
  int blocks = (n + kElementwiseThreads - 1) / kElementwiseThreads;
  mul_kernel<<<blocks, kElementwiseThreads>>>(a, b, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_mul_scalar(const float* a, float scalar, float* out, int n) {
  int blocks = (n + kElementwiseThreads - 1) / kElementwiseThreads;
  mul_scalar_kernel<<<blocks, kElementwiseThreads>>>(a, scalar, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_div_scalar(const float* a, float scalar, float* out, int n) {
  int blocks = (n + kElementwiseThreads - 1) / kElementwiseThreads;
  div_scalar_kernel<<<blocks, kElementwiseThreads>>>(a, scalar, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_relu(const float* a, float* out, int n) {
  int blocks = (n + kElementwiseThreads - 1) / kElementwiseThreads;
  relu_kernel<<<blocks, kElementwiseThreads>>>(a, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_relu_backward(const float* grad, const float* input, float* out, int n) {
  int blocks = (n + kElementwiseThreads - 1) / kElementwiseThreads;
  relu_backward_kernel<<<blocks, kElementwiseThreads>>>(grad, input, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_add_bias(const float* a, const float* b, float* out, int m, int n) {
  // `threads` 是二维块大小，`blocks` 是二维网格大小。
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
  // `M` 与 `N` 是输出矩阵的行列数。
  int M = transA ? a_cols : a_rows;
  int N = transB ? b_rows : b_cols;
  dim3 threads(kMatmulTile, kMatmulTile);
  dim3 blocks((N + kMatmulTile - 1) / kMatmulTile, (M + kMatmulTile - 1) / kMatmulTile);
  matmul_tiled_kernel<false><<<blocks, threads>>>(A, B, nullptr, C, a_rows, a_cols, b_rows, b_cols, transA, transB);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_matmul_bias(const float* A, const float* B, const float* bias, float* C,
                      int a_rows, int a_cols, int b_rows, int b_cols,
                      int transA, int transB) {
  int M = transA ? a_cols : a_rows;
  int N = transB ? b_rows : b_cols;
  dim3 threads(kMatmulTile, kMatmulTile);
  dim3 blocks((N + kMatmulTile - 1) / kMatmulTile, (M + kMatmulTile - 1) / kMatmulTile);
  matmul_tiled_kernel<true><<<blocks, threads>>>(A, B, bias, C, a_rows, a_cols, b_rows, b_cols, transA, transB);
  return CUDA_CHECK(cudaGetLastError());
}

bool cuda_sum(const float* a, float* out, int n) {
  int blocks = (n + kElementwiseThreads - 1) / kElementwiseThreads;
  blocks = blocks > 1024 ? 1024 : blocks;
  sum_kernel<<<blocks, kElementwiseThreads>>>(a, out, n);
  return CUDA_CHECK(cudaGetLastError());
}

}  // extern "C"
