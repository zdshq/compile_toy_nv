"""运行时：负责设备张量与 kernel 调度。"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from . import ops
from .program import KernelCall


def _prod(shape):
    """计算形状对应的元素个数。"""

    # `p` 逐步累乘 shape 的各个维度。
    p = 1
    for s in shape:
        p *= int(s)
    return int(p)


class DeviceTensor:
    """设备端张量句柄。"""

    def __init__(self, ptr, shape):
        """保存设备指针与张量形状。"""

        # `self.ptr` 是底层 CUDA 设备指针 capsule。
        self.ptr = ptr
        # `self.shape` 是张量形状。
        self.shape = tuple(int(x) for x in shape)
        # `self.size` 是张量元素总数。
        self.size = _prod(self.shape)

    @staticmethod
    def from_numpy(arr: np.ndarray):
        """把主机侧数组复制成设备张量。"""

        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        # `ptr` 是复制到设备后得到的指针 capsule。
        ptr = ops.from_numpy(arr)
        return DeviceTensor(ptr, arr.shape)

    @staticmethod
    def empty(shape):
        """创建未初始化的设备张量。"""

        # `shape` 在这里会被规范化成整型元组。
        shape = tuple(int(x) for x in shape)
        # `ptr` 是按元素个数分配出来的设备指针。
        ptr = ops.empty(_prod(shape))
        return DeviceTensor(ptr, shape)

    @staticmethod
    def zeros(shape):
        """创建全零设备张量。"""

        # `tensor` 是先分配后填零的目标张量。
        tensor = DeviceTensor.empty(shape)
        ops.fill(tensor.ptr, 0.0, tensor.size)
        return tensor

    def to_numpy(self):
        """把设备张量复制回 NumPy 数组。"""

        return ops.to_numpy(self.ptr, self.shape)


class Runtime:
    """保存图执行期间的 value 到设备张量绑定关系。"""

    def __init__(self):
        """初始化 runtime 状态。"""

        # `self.tensors` 保存当前所有活跃 value 的设备张量。
        self.tensors: Dict[int, DeviceTensor] = {}
        # `self._temp_vids` 记录哪些 value 当前被视为临时值。
        self._temp_vids = set()
        # `self._temp_pool` 按元素个数缓存可复用的临时张量。
        self._temp_pool: Dict[int, List[DeviceTensor]] = {}

    def bind(self, vid, tensor: DeviceTensor, is_temp: bool = False):
        """把某个 value id 绑定到设备张量。"""

        self.tensors[vid] = tensor
        if is_temp:
            self._temp_vids.add(vid)
        else:
            self._temp_vids.discard(vid)

    def get(self, vid) -> DeviceTensor:
        """读取某个 value 当前绑定的设备张量。"""

        return self.tensors[vid]

    def ensure(self, vid, shape):
        """确保某个 value 有绑定张量，不存在就创建全零张量。"""

        if vid not in self.tensors:
            self.bind(vid, DeviceTensor.zeros(shape))
        return self.tensors[vid]

    def alloc_temp(self, shape):
        """分配或复用一个临时张量。"""

        # `count` 是该形状对应的元素个数。
        count = _prod(shape)
        # `bucket` 是相同元素数的临时池。
        bucket = self._temp_pool.get(count)
        if bucket:
            return bucket.pop()
        return DeviceTensor.empty(shape)

    def release(self, vid):
        """回收一个临时 value 绑定的张量。"""

        if vid not in self._temp_vids:
            return

        # `tensor` 是即将回收到临时池的设备张量。
        tensor = self.tensors.pop(vid, None)
        if tensor is None:
            self._temp_vids.discard(vid)
            return
        self._temp_vids.discard(vid)
        self._temp_pool.setdefault(tensor.size, []).append(tensor)

    def scalar(self, vid) -> float:
        """把某个 value 读取为 Python 浮点标量。"""

        # `t` 是对应的设备张量。
        t = self.tensors[vid]
        # `arr` 是复制回主机的一维或多维 NumPy 数组。
        arr = t.to_numpy()
        return float(arr.reshape(-1)[0])


class Executable:
    """runtime 可直接运行的执行计划。"""

    def __init__(self, graph, calls):
        """保存图和对应的 kernel 调用计划。"""

        # `self.graph` 是这份执行计划所属的图。
        self.graph = graph
        # `self.calls` 是 codegen 生成的调用序列。
        self.calls = calls

    def run(self, runtime: Runtime):
        """在给定 runtime 上顺序执行所有调用。"""

        self._bind_const_tensors(runtime)
        for call in self.calls:
            self._execute_call(runtime, call)
            for vid in call.release_inputs:
                runtime.release(vid)

    def _bind_const_tensors(self, runtime: Runtime):
        """把图里的常量值绑定到 runtime。"""

        for vid, initial in self.graph.initial_tensors.items():
            if vid in runtime.tensors or initial is None:
                continue

            # `value` 是这个常量 value 的元数据。
            value = self.graph.values.get(vid)
            if value is None or not value.is_const:
                continue
            if isinstance(initial, DeviceTensor):
                runtime.bind(vid, initial)
            else:
                runtime.bind(vid, DeviceTensor.from_numpy(np.asarray(initial, dtype=np.float32)))

    def _prepare_output(self, runtime: Runtime, call: KernelCall, index: int = 0) -> DeviceTensor:
        """为某个调用准备输出张量。"""

        # `out_vid` 是当前准备写入的输出 value id。
        out_vid = call.outputs[index]
        # `shape` 是这个输出的期望形状。
        shape = call.output_shapes[index] if call.output_shapes else self.graph.values[out_vid].shape

        if call.temp_output:
            # `tensor` 是从临时池中分配或复用出的目标张量。
            tensor = runtime.alloc_temp(shape)
            runtime.bind(out_vid, tensor, is_temp=True)
            return tensor

        # `existing` 是 runtime 中已经绑定的旧输出张量。
        existing = runtime.tensors.get(out_vid)
        if existing is not None and existing.shape == tuple(shape):
            runtime.bind(out_vid, existing, is_temp=False)
            return existing

        # `tensor` 是为这个持久输出新分配的张量。
        tensor = DeviceTensor.empty(shape)
        runtime.bind(out_vid, tensor, is_temp=False)
        return tensor

    def _execute_call(self, runtime: Runtime, call: KernelCall):
        """执行单个 kernel 调用。"""

        # `op` 是当前要执行的算子名字。
        op = call.op
        if op == "add":
            a, b = call.inputs
            # `ta` 与 `tb` 是两个输入张量。
            ta = runtime.get(a)
            tb = runtime.get(b)
            # `out` 是准备写入的输出张量。
            out = self._prepare_output(runtime, call)
            ops.add_out(ta.ptr, tb.ptr, out.ptr, ta.size)
        elif op == "sub":
            a, b = call.inputs
            ta = runtime.get(a)
            tb = runtime.get(b)
            out = self._prepare_output(runtime, call)
            ops.sub_out(ta.ptr, tb.ptr, out.ptr, ta.size)
        elif op == "mul":
            a, b = call.inputs
            ta = runtime.get(a)
            tb = runtime.get(b)
            out = self._prepare_output(runtime, call)
            ops.mul_out(ta.ptr, tb.ptr, out.ptr, ta.size)
        elif op == "mul_scalar":
            a = call.inputs[0]
            ta = runtime.get(a)
            out = self._prepare_output(runtime, call)
            ops.mul_scalar_out(ta.ptr, float(call.attrs["scalar"]), out.ptr, ta.size)
        elif op == "div_scalar":
            a = call.inputs[0]
            ta = runtime.get(a)
            out = self._prepare_output(runtime, call)
            ops.div_scalar_out(ta.ptr, float(call.attrs["scalar"]), out.ptr, ta.size)
        elif op == "relu":
            a = call.inputs[0]
            ta = runtime.get(a)
            out = self._prepare_output(runtime, call)
            ops.relu_out(ta.ptr, out.ptr, ta.size)
        elif op == "relu_backward":
            grad, inp = call.inputs
            # `tg` 是上游梯度张量，`ti` 是前向输入张量。
            tg = runtime.get(grad)
            ti = runtime.get(inp)
            out = self._prepare_output(runtime, call)
            ops.relu_backward_out(tg.ptr, ti.ptr, out.ptr, tg.size)
        elif op == "matmul":
            a, b = call.inputs
            ta = runtime.get(a)
            tb = runtime.get(b)
            out = self._prepare_output(runtime, call)
            ops.matmul_out(
                ta.ptr,
                tb.ptr,
                out.ptr,
                call.attrs["a_rows"],
                call.attrs["a_cols"],
                call.attrs["b_rows"],
                call.attrs["b_cols"],
                call.attrs.get("transA", False),
                call.attrs.get("transB", False),
            )
        elif op == "matmul_bias":
            a, b, bias = call.inputs
            # `ta`、`tb`、`tbias` 分别是矩阵乘的两个输入和偏置。
            ta = runtime.get(a)
            tb = runtime.get(b)
            tbias = runtime.get(bias)
            out = self._prepare_output(runtime, call)
            ops.matmul_bias_out(
                ta.ptr,
                tb.ptr,
                tbias.ptr,
                out.ptr,
                call.attrs["a_rows"],
                call.attrs["a_cols"],
                call.attrs["b_rows"],
                call.attrs["b_cols"],
                call.attrs.get("transA", False),
                call.attrs.get("transB", False),
            )
        elif op == "add_bias":
            a, b = call.inputs
            ta = runtime.get(a)
            tb = runtime.get(b)
            out = self._prepare_output(runtime, call)
            ops.add_bias_out(ta.ptr, tb.ptr, out.ptr, call.attrs["m"], call.attrs["n"])
        elif op == "sum_rows":
            a = call.inputs[0]
            ta = runtime.get(a)
            out = self._prepare_output(runtime, call)
            ops.sum_rows_out(ta.ptr, out.ptr, call.attrs["m"], call.attrs["n"])
        elif op == "sum":
            a = call.inputs[0]
            ta = runtime.get(a)
            out = self._prepare_output(runtime, call)
            ops.sum_tensor_out(ta.ptr, out.ptr, ta.size)
        elif op == "fill_like":
            # `scalar_vid` 是广播标量所在的 value id。
            scalar_vid = call.inputs[0]
            out = self._prepare_output(runtime, call)
            # `scalar` 是 runtime 读回来的主机侧标量值。
            scalar = runtime.scalar(scalar_vid)
            ops.fill(out.ptr, scalar, int(call.attrs["count"]))
        else:
            raise RuntimeError(f"Unknown op: {op}")
