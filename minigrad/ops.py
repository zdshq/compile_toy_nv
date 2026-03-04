import numpy as np
from . import _minigrad_cuda as cuda


def from_numpy(arr: np.ndarray):
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    return cuda.from_numpy(arr)


def to_numpy(ptr, shape):
    return cuda.to_numpy(ptr, list(shape))


def empty(count: int):
    return cuda.empty(int(count))


def fill(ptr, val: float, count: int):
    return cuda.fill(ptr, float(val), int(count))


def add(a, b, count: int):
    return cuda.add(a, b, int(count))


def sub(a, b, count: int):
    return cuda.sub(a, b, int(count))


def mul(a, b, count: int):
    return cuda.mul(a, b, int(count))


def mul_scalar(a, scalar: float, count: int):
    return cuda.mul_scalar(a, float(scalar), int(count))


def div_scalar(a, scalar: float, count: int):
    return cuda.div_scalar(a, float(scalar), int(count))


def relu(a, count: int):
    return cuda.relu(a, int(count))


def relu_backward(grad, input_, count: int):
    return cuda.relu_backward(grad, input_, int(count))


def add_bias(a, b, m: int, n: int):
    return cuda.add_bias(a, b, int(m), int(n))


def sum_rows(a, m: int, n: int):
    return cuda.sum_rows(a, int(m), int(n))


def matmul(a, b, a_rows: int, a_cols: int, b_rows: int, b_cols: int, trans_a: bool = False, trans_b: bool = False):
    return cuda.matmul(a, b, int(a_rows), int(a_cols), int(b_rows), int(b_cols), bool(trans_a), bool(trans_b))


def sum_all(a, count: int):
    return cuda.sum(a, int(count))
