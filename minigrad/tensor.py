"""用户侧张量 API 与图会话。"""

import numpy as np

from .compiler import compile_graph
from .ir import Graph
from .runtime import DeviceTensor, Runtime


def _prod(shape):
    """计算形状对应的元素个数。"""

    # `p` 逐步累乘 shape 中的各个维度。
    p = 1
    for s in shape:
        p *= int(s)
    return int(p)


class GraphSession:
    """一次静态图构建与执行的上下文。"""

    def __init__(self):
        """初始化图、runtime 和编译结果容器。"""

        # `self.graph` 保存当前会话正在构建的计算图。
        self.graph = Graph()
        # `self.runtime` 保存设备张量绑定关系。
        self.runtime = Runtime()
        # `self.compiled` 保存最近一次编译得到的可执行图。
        self.compiled = None
        # `self.compiled_output_vid` 保存编译后前向输出的 value id。
        self.compiled_output_vid = None
        # `self.compile_report` 保存最近一次编译的报告。
        self.compile_report = None
        # `self.param_tensors` 保存所有被登记为参数的 Tensor 对象。
        self.param_tensors = []

    def tensor_from_numpy(self, arr, requires_grad=False, name=None, is_param=False):
        """从 NumPy 数组创建图输入或参数张量。"""

        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)

        # `vid` 是新张量在图中的 value id。
        vid = self.graph.new_value(arr.shape, name=name, requires_grad=requires_grad)
        if is_param:
            self.graph.params.append(vid)
        else:
            self.graph.inputs.append(vid)
        # `dt` 是复制到设备后的设备张量。
        dt = DeviceTensor.from_numpy(arr)
        self.graph.initial_tensors[vid] = dt
        self.runtime.bind(vid, dt)
        # `t` 是返回给用户的前端张量对象。
        t = Tensor(self, vid)
        if is_param:
            self.param_tensors.append(t)
        return t

    def zeros(self, shape, requires_grad=False, name=None, is_param=False):
        """创建全零图输入或参数张量。"""

        # `vid` 是新张量在图中的 value id。
        vid = self.graph.new_value(shape, name=name, requires_grad=requires_grad)
        if is_param:
            self.graph.params.append(vid)
        else:
            self.graph.inputs.append(vid)
        # `dt` 是设备端的全零张量。
        dt = DeviceTensor.zeros(shape)
        self.graph.initial_tensors[vid] = dt
        self.runtime.bind(vid, dt)
        # `t` 是包装这个 value id 的前端张量对象。
        t = Tensor(self, vid)
        if is_param:
            self.param_tensors.append(t)
        return t

    def compile(self, output_vid, options=None):
        """把当前图编译成前向/反向执行计划。"""

        self.graph.outputs = [output_vid]
        self.compiled = compile_graph(self.graph, options=options)
        self.compiled_output_vid = self.compiled.fwd_graph.outputs[0]
        self.compile_report = self.compiled.report

    def run(self):
        """执行已编译的前向图。"""

        if self.compiled is None:
            raise RuntimeError("Graph is not compiled")
        self.compiled.run_forward(self.runtime)

    def backward(self):
        """执行已编译的反向图。"""

        if self.compiled is None:
            raise RuntimeError("Graph is not compiled")
        self.compiled.run_backward(self.runtime)


class Tensor:
    """用户可操作的张量前端对象。"""

    def __init__(self, session: GraphSession, vid: int):
        """绑定张量所在会话和 value id。"""

        # `self.session` 指向张量所属的图会话。
        self.session = session
        # `self.vid` 是这个张量在图中的 value id。
        self.vid = vid
        # `self.grad` 保存该张量对应的梯度张量。
        self.grad = None

    @property
    def shape(self):
        """返回张量的静态形状。"""

        return self.session.graph.values[self.vid].shape

    @property
    def requires_grad(self):
        """返回张量是否需要梯度。"""

        return self.session.graph.values[self.vid].requires_grad

    @property
    def data(self):
        """返回张量当前绑定的设备数据。"""

        return self.session.runtime.get(self.vid)

    def numpy(self):
        """把张量复制回 NumPy 数组。"""

        return self.data.to_numpy()

    @staticmethod
    def randn(session, shape, requires_grad=False, scale=0.01, name=None, is_param=False):
        """创建服从高斯分布初始化的张量。"""

        # `arr` 是主机侧随机初始化数组。
        arr = np.random.randn(*shape).astype(np.float32) * scale
        return session.tensor_from_numpy(arr, requires_grad=requires_grad, name=name, is_param=is_param)

    def _binary_op(self, op, other):
        """构建二元逐元素算子。"""

        if not isinstance(other, Tensor):
            raise TypeError("Tensor operations require Tensor inputs")
        if self.session is not other.session:
            raise RuntimeError("Tensors must belong to the same GraphSession")
        assert self.shape == other.shape

        # `out_shape` 是该二元算子的输出形状。
        out_shape = self.shape
        # `outs` 是 IR 节点返回的新输出 value 列表。
        outs = self.session.graph.add_node(op, [self.vid, other.vid], [out_shape])
        return Tensor(self.session, outs[0])

    def __add__(self, other):
        """构建逐元素加法。"""

        return self._binary_op("add", other)

    def __sub__(self, other):
        """构建逐元素减法。"""

        return self._binary_op("sub", other)

    def __mul__(self, other):
        """构建逐元素乘法或标量乘法。"""

        if isinstance(other, Tensor):
            return self._binary_op("mul", other)
        if isinstance(other, (int, float)):
            # `outs` 是标量乘法节点产生的输出 value 列表。
            outs = self.session.graph.add_node("mul_scalar", [self.vid], [self.shape], attrs={"scalar": float(other)})
            return Tensor(self.session, outs[0])
        raise TypeError("mul supports Tensor or scalar")

    def __rmul__(self, other):
        """支持标量在左侧的乘法表达式。"""

        return self.__mul__(other)

    def __truediv__(self, other):
        """构建标量除法。"""

        if isinstance(other, (int, float)):
            # `outs` 是标量除法节点产生的输出 value 列表。
            outs = self.session.graph.add_node("div_scalar", [self.vid], [self.shape], attrs={"scalar": float(other)})
            return Tensor(self.session, outs[0])
        raise TypeError("div supports scalar")

    def __matmul__(self, other):
        """构建矩阵乘法。"""

        if not isinstance(other, Tensor):
            raise TypeError("matmul requires Tensor")
        if self.session is not other.session:
            raise RuntimeError("Tensors must belong to the same GraphSession")
        assert len(self.shape) == 2 and len(other.shape) == 2

        # `m`、`k`、`k2`、`n` 是矩阵乘形状参数。
        m, k = self.shape
        k2, n = other.shape
        assert k == k2
        # `outs` 是矩阵乘节点产生的输出 value 列表。
        outs = self.session.graph.add_node(
            "matmul",
            [self.vid, other.vid],
            [(m, n)],
            attrs={"a_rows": m, "a_cols": k, "b_rows": k2, "b_cols": n, "transA": False, "transB": False},
        )
        return Tensor(self.session, outs[0])

    def relu(self):
        """构建 ReLU 节点。"""

        # `outs` 是 ReLU 节点产生的输出 value 列表。
        outs = self.session.graph.add_node("relu", [self.vid], [self.shape])
        return Tensor(self.session, outs[0])

    def mean(self):
        """构建均值规约节点。"""

        # `outs` 是 mean 节点产生的输出 value 列表。
        outs = self.session.graph.add_node("mean", [self.vid], [(1,)], attrs={"size": _prod(self.shape)})
        return Tensor(self.session, outs[0])

    def linear(self, weight, bias):
        """构建高层 linear 节点。"""

        if self.session is not weight.session or self.session is not bias.session:
            raise RuntimeError("Tensors must belong to the same GraphSession")

        # `m`、`k`、`k2`、`n` 是线性层的形状参数。
        m, k = self.shape
        k2, n = weight.shape
        assert k == k2
        # `outs` 是 linear 节点产生的输出 value 列表。
        outs = self.session.graph.add_node(
            "linear",
            [self.vid, weight.vid, bias.vid],
            [(m, n)],
            attrs={"m": m, "k": k, "n": n},
        )
        return Tensor(self.session, outs[0])

    def backward(self):
        """执行以当前张量为目标的前向与反向。"""

        if self.session.compiled is None or self.session.graph.outputs != [self.vid]:
            self.session.compile(self.vid)
        self.session.run()
        self.session.backward()

        # `fwd_params` 是前向图中的参数 value 列表。
        fwd_params = self.session.graph.params
        # `bwd_outputs` 是反向图输出的梯度 value 列表。
        bwd_outputs = self.session.compiled.bwd_graph.outputs
        # `vid_to_param` 用于把参数 value id 映射回 Tensor 对象。
        vid_to_param = {t.vid: t for t in self.session.param_tensors}
        for p_vid, g_vid in zip(fwd_params, bwd_outputs):
            if p_vid in vid_to_param:
                vid_to_param[p_vid].grad = Tensor(self.session, g_vid)

        # `loss_vid` 是返回给用户读取 loss 数值的前向输出 id。
        loss_vid = self.session.compiled_output_vid if self.session.compiled_output_vid is not None else self.vid
        return float(self.session.runtime.get(loss_vid).to_numpy().reshape(-1)[0])

    def __repr__(self):
        """返回便于调试的字符串表示。"""

        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"
