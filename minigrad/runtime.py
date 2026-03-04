import numpy as np
from . import ops


def _prod(shape):
    p = 1
    for s in shape:
        p *= int(s)
    return int(p)


class DeviceTensor:
    def __init__(self, ptr, shape):
        self.ptr = ptr
        self.shape = tuple(int(x) for x in shape)
        self.size = _prod(self.shape)

    @staticmethod
    def from_numpy(arr: np.ndarray):
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        ptr = ops.from_numpy(arr)
        return DeviceTensor(ptr, arr.shape)

    @staticmethod
    def zeros(shape):
        shape = tuple(int(x) for x in shape)
        count = _prod(shape)
        ptr = ops.empty(count)
        ops.fill(ptr, 0.0, count)
        return DeviceTensor(ptr, shape)

    def to_numpy(self):
        return ops.to_numpy(self.ptr, self.shape)


class Runtime:
    def __init__(self):
        self.tensors = {}

    def bind(self, vid, tensor: DeviceTensor):
        self.tensors[vid] = tensor

    def get(self, vid) -> DeviceTensor:
        return self.tensors[vid]

    def ensure(self, vid, shape):
        if vid not in self.tensors:
            self.tensors[vid] = DeviceTensor.zeros(shape)
        return self.tensors[vid]

    def scalar(self, vid) -> float:
        t = self.tensors[vid]
        arr = t.to_numpy()
        return float(arr.reshape(-1)[0])


class KernelCall:
    def __init__(self, op, inputs, outputs, attrs=None):
        self.op = op
        self.inputs = inputs
        self.outputs = outputs
        self.attrs = attrs or {}


class Executable:
    def __init__(self, graph, calls):
        self.graph = graph
        self.calls = calls

    def run(self, runtime: Runtime):
        for call in self.calls:
            self._execute_call(runtime, call)

    def _execute_call(self, runtime: Runtime, call: KernelCall):
        op = call.op
        if op == "add":
            a, b = call.inputs
            out = call.outputs[0]
            ta = runtime.get(a)
            tb = runtime.get(b)
            ptr = ops.add(ta.ptr, tb.ptr, ta.size)
            runtime.bind(out, DeviceTensor(ptr, ta.shape))
        elif op == "sub":
            a, b = call.inputs
            out = call.outputs[0]
            ta = runtime.get(a)
            tb = runtime.get(b)
            ptr = ops.sub(ta.ptr, tb.ptr, ta.size)
            runtime.bind(out, DeviceTensor(ptr, ta.shape))
        elif op == "mul":
            a, b = call.inputs
            out = call.outputs[0]
            ta = runtime.get(a)
            tb = runtime.get(b)
            ptr = ops.mul(ta.ptr, tb.ptr, ta.size)
            runtime.bind(out, DeviceTensor(ptr, ta.shape))
        elif op == "mul_scalar":
            a = call.inputs[0]
            out = call.outputs[0]
            ta = runtime.get(a)
            scalar = call.attrs["scalar"]
            ptr = ops.mul_scalar(ta.ptr, float(scalar), ta.size)
            runtime.bind(out, DeviceTensor(ptr, ta.shape))
        elif op == "div_scalar":
            a = call.inputs[0]
            out = call.outputs[0]
            ta = runtime.get(a)
            scalar = call.attrs["scalar"]
            ptr = ops.div_scalar(ta.ptr, float(scalar), ta.size)
            runtime.bind(out, DeviceTensor(ptr, ta.shape))
        elif op == "relu":
            a = call.inputs[0]
            out = call.outputs[0]
            ta = runtime.get(a)
            ptr = ops.relu(ta.ptr, ta.size)
            runtime.bind(out, DeviceTensor(ptr, ta.shape))
        elif op == "relu_backward":
            grad, inp = call.inputs
            out = call.outputs[0]
            tg = runtime.get(grad)
            ti = runtime.get(inp)
            ptr = ops.relu_backward(tg.ptr, ti.ptr, tg.size)
            runtime.bind(out, DeviceTensor(ptr, tg.shape))
        elif op == "matmul":
            a, b = call.inputs
            out = call.outputs[0]
            ta = runtime.get(a)
            tb = runtime.get(b)
            m = call.attrs["a_rows"]
            k = call.attrs["a_cols"]
            k2 = call.attrs["b_rows"]
            n = call.attrs["b_cols"]
            transA = call.attrs.get("transA", False)
            transB = call.attrs.get("transB", False)
            ptr = ops.matmul(ta.ptr, tb.ptr, m, k, k2, n, transA, transB)
            out_shape = (m if not transA else k, n if not transB else k2)
            runtime.bind(out, DeviceTensor(ptr, out_shape))
        elif op == "add_bias":
            a, b = call.inputs
            out = call.outputs[0]
            ta = runtime.get(a)
            tb = runtime.get(b)
            m = call.attrs["m"]
            n = call.attrs["n"]
            ptr = ops.add_bias(ta.ptr, tb.ptr, m, n)
            runtime.bind(out, DeviceTensor(ptr, (m, n)))
        elif op == "sum_rows":
            a = call.inputs[0]
            out = call.outputs[0]
            ta = runtime.get(a)
            m = call.attrs["m"]
            n = call.attrs["n"]
            ptr = ops.sum_rows(ta.ptr, m, n)
            runtime.bind(out, DeviceTensor(ptr, (n,)))
        elif op == "sum":
            a = call.inputs[0]
            out = call.outputs[0]
            ta = runtime.get(a)
            total = ops.sum_all(ta.ptr, ta.size)
            out_tensor = DeviceTensor.from_numpy(np.array([total], dtype=np.float32))
            runtime.bind(out, out_tensor)
        elif op == "fill_like":
            scalar_vid = call.inputs[0]
            out = call.outputs[0]
            shape = call.attrs["shape"]
            count = call.attrs["count"]
            scalar = runtime.scalar(scalar_vid)
            ptr = ops.empty(count)
            ops.fill(ptr, scalar, count)
            runtime.bind(out, DeviceTensor(ptr, shape))
        else:
            raise RuntimeError(f"Unknown op: {op}")
