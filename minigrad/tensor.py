import numpy as np
from .ir import Graph
from .compiler import compile_graph
from .runtime import Runtime, DeviceTensor


def _prod(shape):
    p = 1
    for s in shape:
        p *= int(s)
    return int(p)


class GraphSession:
    def __init__(self):
        self.graph = Graph()
        self.runtime = Runtime()
        self.compiled = None
        self.compiled_output_vid = None
        self.param_tensors = []

    def tensor_from_numpy(self, arr, requires_grad=False, name=None, is_param=False):
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        vid = self.graph.new_value(arr.shape, name=name, requires_grad=requires_grad)
        if is_param:
            self.graph.params.append(vid)
        else:
            self.graph.inputs.append(vid)
        dt = DeviceTensor.from_numpy(arr)
        self.graph.initial_tensors[vid] = dt
        self.runtime.bind(vid, dt)
        t = Tensor(self, vid)
        if is_param:
            self.param_tensors.append(t)
        return t

    def zeros(self, shape, requires_grad=False, name=None, is_param=False):
        vid = self.graph.new_value(shape, name=name, requires_grad=requires_grad)
        if is_param:
            self.graph.params.append(vid)
        else:
            self.graph.inputs.append(vid)
        dt = DeviceTensor.zeros(shape)
        self.graph.initial_tensors[vid] = dt
        self.runtime.bind(vid, dt)
        t = Tensor(self, vid)
        if is_param:
            self.param_tensors.append(t)
        return t

    def compile(self, output_vid):
        self.graph.outputs = [output_vid]
        self.compiled = compile_graph(self.graph)
        self.compiled_output_vid = self.compiled.fwd_graph.outputs[0]

    def run(self):
        if self.compiled is None:
            raise RuntimeError("Graph is not compiled")
        self.compiled.run_forward(self.runtime)

    def backward(self):
        if self.compiled is None:
            raise RuntimeError("Graph is not compiled")
        self.compiled.run_backward(self.runtime)


class Tensor:
    def __init__(self, session: GraphSession, vid: int):
        self.session = session
        self.vid = vid
        self.grad = None

    @property
    def shape(self):
        return self.session.graph.values[self.vid].shape

    @property
    def requires_grad(self):
        return self.session.graph.values[self.vid].requires_grad

    @property
    def data(self):
        return self.session.runtime.get(self.vid)

    def numpy(self):
        return self.data.to_numpy()

    @staticmethod
    def randn(session, shape, requires_grad=False, scale=0.01, name=None, is_param=False):
        arr = (np.random.randn(*shape).astype(np.float32) * scale)
        return session.tensor_from_numpy(arr, requires_grad=requires_grad, name=name, is_param=is_param)

    def _binary_op(self, op, other):
        if not isinstance(other, Tensor):
            raise TypeError("Tensor operations require Tensor inputs")
        if self.session is not other.session:
            raise RuntimeError("Tensors must belong to the same GraphSession")
        assert self.shape == other.shape
        out_shape = self.shape
        outs = self.session.graph.add_node(op, [self.vid, other.vid], [out_shape])
        return Tensor(self.session, outs[0])

    def __add__(self, other):
        return self._binary_op("add", other)

    def __sub__(self, other):
        return self._binary_op("sub", other)

    def __mul__(self, other):
        if isinstance(other, Tensor):
            return self._binary_op("mul", other)
        if isinstance(other, (int, float)):
            outs = self.session.graph.add_node("mul_scalar", [self.vid], [self.shape], attrs={"scalar": float(other)})
            return Tensor(self.session, outs[0])
        raise TypeError("mul supports Tensor or scalar")

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            outs = self.session.graph.add_node("div_scalar", [self.vid], [self.shape], attrs={"scalar": float(other)})
            return Tensor(self.session, outs[0])
        raise TypeError("div supports scalar")

    def __matmul__(self, other):
        if not isinstance(other, Tensor):
            raise TypeError("matmul requires Tensor")
        if self.session is not other.session:
            raise RuntimeError("Tensors must belong to the same GraphSession")
        assert len(self.shape) == 2 and len(other.shape) == 2
        m, k = self.shape
        k2, n = other.shape
        assert k == k2
        outs = self.session.graph.add_node(
            "matmul",
            [self.vid, other.vid],
            [(m, n)],
            attrs={"a_rows": m, "a_cols": k, "b_rows": k2, "b_cols": n, "transA": False, "transB": False},
        )
        return Tensor(self.session, outs[0])

    def relu(self):
        outs = self.session.graph.add_node("relu", [self.vid], [self.shape])
        return Tensor(self.session, outs[0])

    def mean(self):
        outs = self.session.graph.add_node("mean", [self.vid], [(1,)], attrs={"size": _prod(self.shape)})
        return Tensor(self.session, outs[0])

    def linear(self, weight, bias):
        if self.session is not weight.session or self.session is not bias.session:
            raise RuntimeError("Tensors must belong to the same GraphSession")
        m, k = self.shape
        k2, n = weight.shape
        assert k == k2
        outs = self.session.graph.add_node(
            "linear",
            [self.vid, weight.vid, bias.vid],
            [(m, n)],
            attrs={"m": m, "k": k, "n": n},
        )
        return Tensor(self.session, outs[0])

    def backward(self):
        if self.session.compiled is None or self.session.graph.outputs != [self.vid]:
            self.session.compile(self.vid)
        self.session.run()
        self.session.backward()
        # populate grads for parameters
        fwd_params = self.session.graph.params
        bwd_outputs = self.session.compiled.bwd_graph.outputs
        vid_to_param = {t.vid: t for t in self.session.param_tensors}
        for p_vid, g_vid in zip(fwd_params, bwd_outputs):
            if p_vid in vid_to_param:
                vid_to_param[p_vid].grad = Tensor(self.session, g_vid)
        # return loss value
        loss_vid = self.session.compiled_output_vid if self.session.compiled_output_vid is not None else self.vid
        return float(self.session.runtime.get(loss_vid).to_numpy().reshape(-1)[0])

    def __repr__(self):
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"
