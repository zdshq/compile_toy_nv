#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <string>

namespace py = pybind11;

struct DevicePtr {
  float* ptr;
  size_t count;
};

extern "C" {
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
bool cuda_sum(const float* a, float* out, int n);
}

static DevicePtr* get_ptr(const py::capsule& cap) {
  auto ptr = reinterpret_cast<DevicePtr*>(cap.get_pointer());
  if (!ptr || std::string(cap.name()) != "devptr") {
    throw std::runtime_error("Invalid device pointer capsule");
  }
  return ptr;
}

static py::capsule make_capsule(float* ptr, size_t count) {
  auto* dev = new DevicePtr{ptr, count};
  return py::capsule(dev, "devptr", [](PyObject* cap) {
    auto* devp = reinterpret_cast<DevicePtr*>(PyCapsule_GetPointer(cap, "devptr"));
    if (devp) {
      cuda_free(devp->ptr);
      delete devp;
    }
  });
}

py::capsule from_numpy(py::array_t<float, py::array::c_style | py::array::forcecast> arr) {
  auto buf = arr.request();
  float* dev = nullptr;
  size_t count = (size_t)buf.size;
  if (!cuda_alloc(&dev, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_memcpy_htod(dev, static_cast<float*>(buf.ptr), count)) {
    cuda_free(dev);
    throw std::runtime_error("cuda_memcpy_htod failed");
  }
  return make_capsule(dev, count);
}

py::array_t<float> to_numpy(const py::capsule& cap, std::vector<int> shape) {
  auto* dev = get_ptr(cap);
  size_t count = dev->count;
  py::array_t<float> out(count);
  auto buf = out.request();
  if (!cuda_memcpy_dtoh(static_cast<float*>(buf.ptr), dev->ptr, count)) {
    throw std::runtime_error("cuda_memcpy_dtoh failed");
  }
  out.resize(shape);
  return out;
}

py::capsule empty(int count) {
  float* dev = nullptr;
  if (!cuda_alloc(&dev, count)) throw std::runtime_error("cuda_alloc failed");
  return make_capsule(dev, count);
}

void fill(const py::capsule& cap, float val, int count) {
  auto* dev = get_ptr(cap);
  if (!cuda_fill(dev->ptr, val, count)) throw std::runtime_error("cuda_fill failed");
}

py::capsule add(const py::capsule& a, const py::capsule& b, int count) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_add(ap->ptr, bp->ptr, out, count)) throw std::runtime_error("cuda_add failed");
  return make_capsule(out, count);
}

py::capsule sub(const py::capsule& a, const py::capsule& b, int count) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_sub(ap->ptr, bp->ptr, out, count)) throw std::runtime_error("cuda_sub failed");
  return make_capsule(out, count);
}

py::capsule mul(const py::capsule& a, const py::capsule& b, int count) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_mul(ap->ptr, bp->ptr, out, count)) throw std::runtime_error("cuda_mul failed");
  return make_capsule(out, count);
}

py::capsule mul_scalar(const py::capsule& a, float scalar, int count) {
  auto* ap = get_ptr(a);
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_mul_scalar(ap->ptr, scalar, out, count)) throw std::runtime_error("cuda_mul_scalar failed");
  return make_capsule(out, count);
}

py::capsule div_scalar(const py::capsule& a, float scalar, int count) {
  auto* ap = get_ptr(a);
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_div_scalar(ap->ptr, scalar, out, count)) throw std::runtime_error("cuda_div_scalar failed");
  return make_capsule(out, count);
}

py::capsule relu(const py::capsule& a, int count) {
  auto* ap = get_ptr(a);
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_relu(ap->ptr, out, count)) throw std::runtime_error("cuda_relu failed");
  return make_capsule(out, count);
}

py::capsule relu_backward(const py::capsule& grad, const py::capsule& input, int count) {
  auto* gp = get_ptr(grad);
  auto* ip = get_ptr(input);
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_relu_backward(gp->ptr, ip->ptr, out, count)) throw std::runtime_error("cuda_relu_backward failed");
  return make_capsule(out, count);
}

py::capsule add_bias(const py::capsule& a, const py::capsule& b, int m, int n) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  float* out = nullptr;
  int count = m * n;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_add_bias(ap->ptr, bp->ptr, out, m, n)) throw std::runtime_error("cuda_add_bias failed");
  return make_capsule(out, count);
}

py::capsule sum_rows(const py::capsule& a, int m, int n) {
  auto* ap = get_ptr(a);
  float* out = nullptr;
  int count = n;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_fill(out, 0.0f, count)) throw std::runtime_error("cuda_fill failed");
  if (!cuda_sum_rows(ap->ptr, out, m, n)) throw std::runtime_error("cuda_sum_rows failed");
  return make_capsule(out, count);
}

py::capsule matmul(const py::capsule& a, const py::capsule& b,
                   int a_rows, int a_cols, int b_rows, int b_cols,
                   bool transA, bool transB) {
  auto* ap = get_ptr(a);
  auto* bp = get_ptr(b);
  int A_rows_t = transA ? a_cols : a_rows;
  int B_cols_t = transB ? b_rows : b_cols;
  int count = A_rows_t * B_cols_t;
  float* out = nullptr;
  if (!cuda_alloc(&out, count)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_matmul(ap->ptr, bp->ptr, out, a_rows, a_cols, b_rows, b_cols, transA ? 1 : 0, transB ? 1 : 0)) {
    throw std::runtime_error("cuda_matmul failed");
  }
  return make_capsule(out, count);
}

float sum(const py::capsule& a, int count) {
  auto* ap = get_ptr(a);
  float* out = nullptr;
  if (!cuda_alloc(&out, 1)) throw std::runtime_error("cuda_alloc failed");
  if (!cuda_fill(out, 0.0f, 1)) throw std::runtime_error("cuda_fill failed");
  if (!cuda_sum(ap->ptr, out, count)) throw std::runtime_error("cuda_sum failed");
  float host = 0.0f;
  if (!cuda_memcpy_dtoh(&host, out, 1)) throw std::runtime_error("cuda_memcpy_dtoh failed");
  cuda_free(out);
  return host;
}

PYBIND11_MODULE(_minigrad_cuda, m) {
  m.def("from_numpy", &from_numpy);
  m.def("to_numpy", &to_numpy);
  m.def("empty", &empty);
  m.def("fill", &fill);
  m.def("add", &add);
  m.def("sub", &sub);
  m.def("mul", &mul);
  m.def("mul_scalar", &mul_scalar);
  m.def("div_scalar", &div_scalar);
  m.def("relu", &relu);
  m.def("relu_backward", &relu_backward);
  m.def("add_bias", &add_bias);
  m.def("sum_rows", &sum_rows);
  m.def("matmul", &matmul);
  m.def("sum", &sum);
}
