"""Python 到 CUDA 扩展的轻量封装层。"""

import numpy as np

from . import _minigrad_cuda as cuda


def from_numpy(arr: np.ndarray):
    """把 NumPy 数组复制到设备端。"""

    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    return cuda.from_numpy(arr)


def to_numpy(ptr, shape):
    """把设备端指针复制回 NumPy 数组。"""

    return cuda.to_numpy(ptr, list(shape))


def empty(count: int):
    """在设备端分配未初始化的一维存储。"""

    return cuda.empty(int(count))


def fill(ptr, val: float, count: int):
    """用标量值填充设备端缓冲区。"""

    return cuda.fill(ptr, float(val), int(count))


def add(a, b, count: int):
    """分配新输出并执行逐元素加法。"""

    return cuda.add(a, b, int(count))


def add_out(a, b, out, count: int):
    """把逐元素加法结果写入既有输出缓冲区。"""

    return cuda.add_out(a, b, out, int(count))


def sub(a, b, count: int):
    """分配新输出并执行逐元素减法。"""

    return cuda.sub(a, b, int(count))


def sub_out(a, b, out, count: int):
    """把逐元素减法结果写入既有输出缓冲区。"""

    return cuda.sub_out(a, b, out, int(count))


def mul(a, b, count: int):
    """分配新输出并执行逐元素乘法。"""

    return cuda.mul(a, b, int(count))


def mul_out(a, b, out, count: int):
    """把逐元素乘法结果写入既有输出缓冲区。"""

    return cuda.mul_out(a, b, out, int(count))


def mul_scalar(a, scalar: float, count: int):
    """分配新输出并执行标量乘法。"""

    return cuda.mul_scalar(a, float(scalar), int(count))


def mul_scalar_out(a, scalar: float, out, count: int):
    """把标量乘法结果写入既有输出缓冲区。"""

    return cuda.mul_scalar_out(a, float(scalar), out, int(count))


def div_scalar(a, scalar: float, count: int):
    """分配新输出并执行标量除法。"""

    return cuda.div_scalar(a, float(scalar), int(count))


def div_scalar_out(a, scalar: float, out, count: int):
    """把标量除法结果写入既有输出缓冲区。"""

    return cuda.div_scalar_out(a, float(scalar), out, int(count))


def relu(a, count: int):
    """分配新输出并执行 ReLU。"""

    return cuda.relu(a, int(count))


def relu_out(a, out, count: int):
    """把 ReLU 结果写入既有输出缓冲区。"""

    return cuda.relu_out(a, out, int(count))


def relu_backward(grad, input_, count: int):
    """分配新输出并执行 ReLU 反向。"""

    return cuda.relu_backward(grad, input_, int(count))


def relu_backward_out(grad, input_, out, count: int):
    """把 ReLU 反向结果写入既有输出缓冲区。"""

    return cuda.relu_backward_out(grad, input_, out, int(count))


def add_bias(a, b, m: int, n: int):
    """分配新输出并执行矩阵加偏置。"""

    return cuda.add_bias(a, b, int(m), int(n))


def add_bias_out(a, b, out, m: int, n: int):
    """把矩阵加偏置结果写入既有输出缓冲区。"""

    return cuda.add_bias_out(a, b, out, int(m), int(n))


def sum_rows(a, m: int, n: int):
    """分配新输出并按行规约。"""

    return cuda.sum_rows(a, int(m), int(n))


def sum_rows_out(a, out, m: int, n: int):
    """把按行规约结果写入既有输出缓冲区。"""

    return cuda.sum_rows_out(a, out, int(m), int(n))


def matmul(a, b, a_rows: int, a_cols: int, b_rows: int, b_cols: int, trans_a: bool = False, trans_b: bool = False):
    """分配新输出并执行矩阵乘。"""

    return cuda.matmul(a, b, int(a_rows), int(a_cols), int(b_rows), int(b_cols), bool(trans_a), bool(trans_b))


def matmul_out(a, b, out, a_rows: int, a_cols: int, b_rows: int, b_cols: int, trans_a: bool = False, trans_b: bool = False):
    """把矩阵乘结果写入既有输出缓冲区。"""

    return cuda.matmul_out(a, b, out, int(a_rows), int(a_cols), int(b_rows), int(b_cols), bool(trans_a), bool(trans_b))


def matmul_bias(a, b, bias, a_rows: int, a_cols: int, b_rows: int, b_cols: int, trans_a: bool = False, trans_b: bool = False):
    """分配新输出并执行矩阵乘加偏置。"""

    return cuda.matmul_bias(a, b, bias, int(a_rows), int(a_cols), int(b_rows), int(b_cols), bool(trans_a), bool(trans_b))


def matmul_bias_out(a, b, bias, out, a_rows: int, a_cols: int, b_rows: int, b_cols: int, trans_a: bool = False, trans_b: bool = False):
    """把矩阵乘加偏置结果写入既有输出缓冲区。"""

    return cuda.matmul_bias_out(a, b, bias, out, int(a_rows), int(a_cols), int(b_rows), int(b_cols), bool(trans_a), bool(trans_b))


def sum_tensor(a, count: int):
    """分配新输出并把张量规约成一个标量张量。"""

    return cuda.sum_tensor(a, int(count))


def sum_tensor_out(a, out, count: int):
    """把张量规约结果写入既有标量张量。"""

    return cuda.sum_tensor_out(a, out, int(count))


def sum_all(a, count: int):
    """把张量规约成主机侧浮点数。"""

    return cuda.sum(a, int(count))
