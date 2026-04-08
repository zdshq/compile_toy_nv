#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>
#include <vector>

namespace py = pybind11;

// `DevicePtr` 把裸 CUDA 指针和元素个数一起包装起来，便于 Python capsule 管理生命周期。
struct DevicePtr {
  // `ptr` 是设备端 float 指针。
  float* ptr;
  // `count` 是该缓冲区包含的 float 元素个数。
  size_t count;
};

extern "C" {
// 这些函数都由 `cuda_ops.cu` 实现，这里只声明给 pybind11 包装层调用。
bool cuda_alloc(float** out, size_t count);
bool cuda_free(float* ptr);
bool cuda_memcpy_htod(float* dst, const float* src, size_t count);
bool cuda_memcpy_dtoh(float* dst, const float* src, size_t count);
bool cuda_fill(float* out, float val, int n);
bool cuda_add(const float* a, const float* b, float* out, int n);
bool cuda_sub(const float* a, const float* b, float* out, int n);
bool cuda_mul(const float* a, const float* b, float* out, int n);
bool cuda_mul_scalar(const float* a, float scalar, float* out, int n);
bool cuda_div_scalar(const float* a, float scalar, float* out, int n);
bool cuda_relu(const float* a, float* out, int n);
bool cuda_relu_backward(const float* grad, const float* input, float* out, int n);
bool cuda_add_bias(const float* a, const float* b, float* out, int m, int n);
bool cuda_sum_rows(const float* a, float* out, int m, int n);
bool cuda_matmul(const float* A, const float* B, float* C,
                 int a_rows, int a_cols, int b_rows, int b_cols,
                 int transA, int transB);
bool cuda_matmul_bias(const float* A, const float* B, const float* bias, float* C,
                      int a_rows, int a_cols, int b_rows, int b_cols,
                      int transA, int transB);
bool cuda_sum(const float* a, float* out, int n);
}

static DevicePtr* get_ptr(const py::capsule& cap) {
  // `ptr` 是从 Python capsule 中取出的 `DevicePtr` 指针。
  auto* ptr = reinterpret_cast<DevicePtr*>(cap.get_pointer());
  if (!ptr || std::string(cap.name()) != "devptr") {
    throw std::runtime_error("Invalid device pointer capsule");
  }
  return ptr;
}

static py::capsule make_capsule(float* ptr, size_t count) {
  // `dev` 是新创建的设备指针包装对象。
  auto* dev = new DevicePtr{ptr, count};
  return py::capsule(dev, "devptr", [](PyObject* cap) {
    // `devp` 是 capsule 销毁时取回来的包装对象。
    auto* devp = reinterpret_cast<DevicePtr*>(PyCapsule_GetPointer(cap, "devptr"));
    if (devp) {
      cuda_free(devp->ptr);
      delete devp;
    }
  });
}

py::capsule from_numpy(py::array_t<float, py::array::c_style | py::array::forcecast> arr) {
  // `buf` 持有 NumPy 数组底层缓冲区信息。
  auto buf = arr.request();
  // `dev` 是即将分配出的设备指针。
  float* dev = nullptr;
  // `count` 是需要复制的元素个数。
  size_t count = static_cast<size_t>(buf.size);
  if (!cuda_alloc(&dev, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_memcpy_htod(dev, static_cast<float*>(buf.ptr), count)) {
    cuda_free(dev);
    throw std::runtime_error("cuda_memcpy_htod failed");
  }
  return make_capsule(dev, count);
}

py::array_t<float> to_numpy(const py::capsule& cap, std::vector<int> shape) {
  // `dev` 是设备端缓冲区包装对象。
  auto* dev = get_ptr(cap);
  // `count` 是待复制元素个数。
  size_t count = dev->count;
  // `out` 是返回给 Python 的 NumPy 数组。
  py::array_t<float> out(count);
  // `buf` 是输出数组的底层缓冲区视图。
  auto buf = out.request();
  if (!cuda_memcpy_dtoh(static_cast<float*>(buf.ptr), dev->ptr, count)) {
    throw std::runtime_error("cuda_memcpy_dtoh failed");
  }
  out.resize(shape);
  return out;
}

py::capsule empty(int count) {
  // `dev` 是未初始化的设备缓冲区指针。
  float* dev = nullptr;
  if (!cuda_alloc(&dev, count)) throw std::runtime_error("cuda_alloc failed");
  return make_capsule(dev, count);
}

void fill(const py::capsule& cap, float val, int count) {
  // `dev` 是待填充的设备缓冲区。
  auto* dev = get_ptr(cap);
  if (!cuda_fill(dev->ptr, val, count)) throw std::runtime_error("cuda_fill failed");
}

py::capsule add(const py::capsule& a, const py::capsule& b, int count) {
  // `ap` 与 `bp` 分别是两个输入缓冲区。
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  // `out` 是新分配的输出缓冲区。
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_add(ap->ptr, bp->ptr, out, count)) throw std::runtime_error("cuda_add failed");
  return make_capsule(out, count);
}

void add_out(const py::capsule& a, const py::capsule& b, const py::capsule& out, int count) {
  // `ap`、`bp`、`op` 分别是输入 A、输入 B 和输出缓冲区。
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  auto* op = get_ptr(out);
  if (!cuda_add(ap->ptr, bp->ptr, op->ptr, count)) throw std::runtime_error("cuda_add failed");
}

py::capsule sub(const py::capsule& a, const py::capsule& b, int count) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_sub(ap->ptr, bp->ptr, out, count)) throw std::runtime_error("cuda_sub failed");
  return make_capsule(out, count);
}

void sub_out(const py::capsule& a, const py::capsule& b, const py::capsule& out, int count) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  auto* op = get_ptr(out);
  if (!cuda_sub(ap->ptr, bp->ptr, op->ptr, count)) throw std::runtime_error("cuda_sub failed");
}

py::capsule mul(const py::capsule& a, const py::capsule& b, int count) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_mul(ap->ptr, bp->ptr, out, count)) throw std::runtime_error("cuda_mul failed");
  return make_capsule(out, count);
}

void mul_out(const py::capsule& a, const py::capsule& b, const py::capsule& out, int count) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  auto* op = get_ptr(out);
  if (!cuda_mul(ap->ptr, bp->ptr, op->ptr, count)) throw std::runtime_error("cuda_mul failed");
}

py::capsule mul_scalar(const py::capsule& a, float scalar, int count) {
  // `ap` 是输入缓冲区，`scalar` 是标量系数。
  auto* ap = get_ptr(a);
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_mul_scalar(ap->ptr, scalar, out, count)) throw std::runtime_error("cuda_mul_scalar failed");
  return make_capsule(out, count);
}

void mul_scalar_out(const py::capsule& a, float scalar, const py::capsule& out, int count) {
  auto* ap = get_ptr(a);
  auto* op = get_ptr(out);
  if (!cuda_mul_scalar(ap->ptr, scalar, op->ptr, count)) throw std::runtime_error("cuda_mul_scalar failed");
}

py::capsule div_scalar(const py::capsule& a, float scalar, int count) {
  auto* ap = get_ptr(a);
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_div_scalar(ap->ptr, scalar, out, count)) throw std::runtime_error("cuda_div_scalar failed");
  return make_capsule(out, count);
}

void div_scalar_out(const py::capsule& a, float scalar, const py::capsule& out, int count) {
  auto* ap = get_ptr(a);
  auto* op = get_ptr(out);
  if (!cuda_div_scalar(ap->ptr, scalar, op->ptr, count)) throw std::runtime_error("cuda_div_scalar failed");
}

py::capsule relu(const py::capsule& a, int count) {
  auto* ap = get_ptr(a);
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_relu(ap->ptr, out, count)) throw std::runtime_error("cuda_relu failed");
  return make_capsule(out, count);
}

void relu_out(const py::capsule& a, const py::capsule& out, int count) {
  auto* ap = get_ptr(a);
  auto* op = get_ptr(out);
  if (!cuda_relu(ap->ptr, op->ptr, count)) throw std::runtime_error("cuda_relu failed");
}

py::capsule relu_backward(const py::capsule& grad, const py::capsule& input, int count) {
  // `gp` 是上游梯度，`ip` 是前向输入。
  auto* gp = get_ptr(grad);
  auto* ip = get_ptr(input);
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_relu_backward(gp->ptr, ip->ptr, out, count)) throw std::runtime_error("cuda_relu_backward failed");
  return make_capsule(out, count);
}

void relu_backward_out(const py::capsule& grad, const py::capsule& input, const py::capsule& out, int count) {
  auto* gp = get_ptr(grad);
  auto* ip = get_ptr(input);
  auto* op = get_ptr(out);
  if (!cuda_relu_backward(gp->ptr, ip->ptr, op->ptr, count)) throw std::runtime_error("cuda_relu_backward failed");
}

py::capsule add_bias(const py::capsule& a, const py::capsule& b, int m, int n) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  float* out = nullptr;
  // `count` 是二维矩阵输出的总元素个数。
  int count = m * n;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_add_bias(ap->ptr, bp->ptr, out, m, n)) throw std::runtime_error("cuda_add_bias failed");
  return make_capsule(out, count);
}

void add_bias_out(const py::capsule& a, const py::capsule& b, const py::capsule& out, int m, int n) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  auto* op = get_ptr(out);
  if (!cuda_add_bias(ap->ptr, bp->ptr, op->ptr, m, n)) throw std::runtime_error("cuda_add_bias failed");
}

py::capsule sum_rows(const py::capsule& a, int m, int n) {
  auto* ap = get_ptr(a);
  float* out = nullptr;
  // `count` 是规约后输出向量的长度。
  int count = n;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_fill(out, 0.0f, count)) throw std::runtime_error("cuda_fill failed");
  if (!cuda_sum_rows(ap->ptr, out, m, n)) throw std::runtime_error("cuda_sum_rows failed");
  return make_capsule(out, count);
}

void sum_rows_out(const py::capsule& a, const py::capsule& out, int m, int n) {
  auto* ap = get_ptr(a);
  auto* op = get_ptr(out);
  if (!cuda_fill(op->ptr, 0.0f, n)) throw std::runtime_error("cuda_fill failed");
  if (!cuda_sum_rows(ap->ptr, op->ptr, m, n)) throw std::runtime_error("cuda_sum_rows failed");
}

py::capsule matmul(const py::capsule& a, const py::capsule& b,
                   int a_rows, int a_cols, int b_rows, int b_cols,
                   bool transA, bool transB) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  // `a_rows_t` 与 `b_cols_t` 是考虑转置之后的输出行列数。
  int a_rows_t = transA ? a_cols : a_rows;
  int b_cols_t = transB ? b_rows : b_cols;
  int count = a_rows_t * b_cols_t;
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_matmul(ap->ptr, bp->ptr, out, a_rows, a_cols, b_rows, b_cols, transA ? 1 : 0, transB ? 1 : 0)) {
    throw std::runtime_error("cuda_matmul failed");
  }
  return make_capsule(out, count);
}

void matmul_out(const py::capsule& a, const py::capsule& b, const py::capsule& out,
                int a_rows, int a_cols, int b_rows, int b_cols, bool transA, bool transB) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  auto* op = get_ptr(out);
  if (!cuda_matmul(ap->ptr, bp->ptr, op->ptr, a_rows, a_cols, b_rows, b_cols, transA ? 1 : 0, transB ? 1 : 0)) {
    throw std::runtime_error("cuda_matmul failed");
  }
}

py::capsule matmul_bias(const py::capsule& a, const py::capsule& b, const py::capsule& bias,
                        int a_rows, int a_cols, int b_rows, int b_cols,
                        bool transA, bool transB) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  auto* biasp = get_ptr(bias);
  int a_rows_t = transA ? a_cols : a_rows;
  int b_cols_t = transB ? b_rows : b_cols;
  int count = a_rows_t * b_cols_t;
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_matmul_bias(ap->ptr, bp->ptr, biasp->ptr, out, a_rows, a_cols, b_rows, b_cols, transA ? 1 : 0, transB ? 1 : 0)) {
    throw std::runtime_error("cuda_matmul_bias failed");
  }
  return make_capsule(out, count);
}

void matmul_bias_out(const py::capsule& a, const py::capsule& b, const py::capsule& bias, const py::capsule& out,
                     int a_rows, int a_cols, int b_rows, int b_cols, bool transA, bool transB) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  auto* biasp = get_ptr(bias);
  auto* op = get_ptr(out);
  if (!cuda_matmul_bias(ap->ptr, bp->ptr, biasp->ptr, op->ptr, a_rows, a_cols, b_rows, b_cols, transA ? 1 : 0, transB ? 1 : 0)) {
    throw std::runtime_error("cuda_matmul_bias failed");
  }
}

py::capsule sum_tensor(const py::capsule& a, int count) {
  auto* ap = get_ptr(a);
  float* out = nullptr;
  if (!cuda_alloc(&out, 1)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_fill(out, 0.0f, 1)) throw std::runtime_error("cuda_fill failed");
  if (!cuda_sum(ap->ptr, out, count)) throw std::runtime_error("cuda_sum failed");
  return make_capsule(out, 1);
}

void sum_tensor_out(const py::capsule& a, const py::capsule& out, int count) {
  auto* ap = get_ptr(a);
  auto* op = get_ptr(out);
  if (!cuda_fill(op->ptr, 0.0f, 1)) throw std::runtime_error("cuda_fill failed");
  if (!cuda_sum(ap->ptr, op->ptr, count)) throw std::runtime_error("cuda_sum failed");
}

float sum(const py::capsule& a, int count) {
  auto* ap = get_ptr(a);
  float* out = nullptr;
  if (!cuda_alloc(&out, 1)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_fill(out, 0.0f, 1)) throw std::runtime_error("cuda_fill failed");
  if (!cuda_sum(ap->ptr, out, count)) throw std::runtime_error("cuda_sum failed");
  // `host` 是从设备规约结果复制回来的主机侧标量。
  float host = 0.0f;
  if (!cuda_memcpy_dtoh(&host, out, 1)) throw std::runtime_error("cuda_memcpy_dtoh failed");
  cuda_free(out);
  return host;
}

PYBIND11_MODULE(_minigrad_cuda, m) {
  // 依次把 C++ 包装函数注册成 Python 可调用接口。
  m.def("from_numpy", &from_numpy);
  m.def("to_numpy", &to_numpy);
  m.def("empty", &empty);
  m.def("fill", &fill);
  m.def("add", &add);
  m.def("add_out", &add_out);
  m.def("sub", &sub);
  m.def("sub_out", &sub_out);
  m.def("mul", &mul);
  m.def("mul_out", &mul_out);
  m.def("mul_scalar", &mul_scalar);
  m.def("mul_scalar_out", &mul_scalar_out);
  m.def("div_scalar", &div_scalar);
  m.def("div_scalar_out", &div_scalar_out);
  m.def("relu", &relu);
  m.def("relu_out", &relu_out);
  m.def("relu_backward", &relu_backward);
  m.def("relu_backward_out", &relu_backward_out);
  m.def("add_bias", &add_bias);
  m.def("add_bias_out", &add_bias_out);
  m.def("sum_rows", &sum_rows);
  m.def("sum_rows_out", &sum_rows_out);
  m.def("matmul", &matmul);
  m.def("matmul_out", &matmul_out);
  m.def("matmul_bias", &matmul_bias);
  m.def("matmul_bias_out", &matmul_bias_out);
  m.def("sum_tensor", &sum_tensor);
  m.def("sum_tensor_out", &sum_tensor_out);
  m.def("sum", &sum);
}
