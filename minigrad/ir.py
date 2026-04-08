"""MiniGrad 图 IR 的核心数据结构。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# `_MISSING` 用来区分“没有传入初始值”和“初始值就是 None”。
_MISSING = object()


@dataclass
class Value:
    """图中一个 SSA value 的元数据。"""

    # `vid` 是 value 的唯一编号。
    vid: int
    # `shape` 是 value 对应张量的形状。
    shape: Tuple[int, ...]
    # `name` 是便于调试的人类可读名字。
    name: Optional[str] = None
    # `is_const` 标记这个 value 是否来自常量。
    is_const: bool = False
    # `requires_grad` 标记这个 value 是否需要梯度。
    requires_grad: bool = False


@dataclass
class Node:
    """图中的一个算子节点。"""

    # `op` 是算子名字。
    op: str
    # `inputs` 保存输入 value id。
    inputs: List[int]
    # `outputs` 保存输出 value id。
    outputs: List[int]
    # `attrs` 保存算子附加属性。
    attrs: Dict[str, Any] = field(default_factory=dict)


class Graph:
    """一个静态计算图。"""

    def __init__(self):
        """初始化空图的所有状态。"""

        # `self.values` 保存 value id 到 `Value` 的映射。
        self.values: Dict[int, Value] = {}
        # `self.nodes` 保存按拓扑顺序排列的算子节点。
        self.nodes: List[Node] = []
        # `self.inputs` 保存图输入的 value id。
        self.inputs: List[int] = []
        # `self.outputs` 保存图输出的 value id。
        self.outputs: List[int] = []
        # `self.params` 保存参数 value id。
        self.params: List[int] = []
        # `self._next_vid` 记录下一个可分配的 value id。
        self._next_vid = 0
        # `self.initial_tensors` 保存常量、参数和输入的初始绑定。
        self.initial_tensors: Dict[int, Any] = {}
        # `self.external_map` 保存反向图 value 到前向图 value 的映射。
        self.external_map: Dict[int, int] = {}
        # `self.metadata` 保存 pass 或编译器附加的元信息。
        self.metadata: Dict[str, Any] = {}

    def new_value(self, shape, name=None, is_const=False, requires_grad=False) -> int:
        """创建一个新的 SSA value。

        Args:
            shape: value 的张量形状。
            name: 可选调试名字。
            is_const: 是否为常量。
            requires_grad: 是否需要梯度。

        Returns:
            新分配的 value id。
        """

        # `vid` 是本次分配给新 value 的唯一编号。
        vid = self._next_vid
        self._next_vid += 1
        self.values[vid] = Value(vid=vid, shape=tuple(int(x) for x in shape), name=name, is_const=is_const, requires_grad=requires_grad)
        return vid

    def add_node(self, op, inputs, output_shapes, attrs=None) -> List[int]:
        """向图中追加一个节点并创建它的输出 value。"""

        # `outs` 保存这个节点新建出来的所有输出 value id。
        outs = [self.new_value(s) for s in output_shapes]
        self.nodes.append(Node(op=op, inputs=list(inputs), outputs=outs, attrs=attrs or {}))
        return outs

    def clone_value(self, vid, new_name=None) -> int:
        """按已有 value 的元数据复制一个新 value。"""

        # `v` 是被克隆的原始 value 元数据。
        v = self.values[vid]
        return self.new_value(v.shape, name=new_name, is_const=v.is_const, requires_grad=v.requires_grad)

    def add_existing_value(self, value: Value, initial_tensor=_MISSING) -> int:
        """把已有的 value 元数据插入当前图。"""

        self.values[value.vid] = Value(
            vid=value.vid,
            shape=value.shape,
            name=value.name,
            is_const=value.is_const,
            requires_grad=value.requires_grad,
        )
        self._next_vid = max(self._next_vid, value.vid + 1)
        if initial_tensor is not _MISSING:
            self.initial_tensors[value.vid] = initial_tensor
        return value.vid

    def copy_value_from(self, other: "Graph", vid: int) -> int:
        """把另一个图中的 value 拷贝进来。"""

        if vid in self.values:
            return vid

        # `initial_tensor` 是源图里这个 value 的初始绑定。
        initial_tensor = other.initial_tensors.get(vid, _MISSING)
        return self.add_existing_value(other.values[vid], initial_tensor=initial_tensor)

    def new_const(self, data, name=None) -> int:
        """创建一个新的常量 value。"""

        # `arr` 是规范化成 float32 的常量数组。
        arr = np.asarray(data, dtype=np.float32)
        # `vid` 是这个常量对应的新 value id。
        vid = self.new_value(arr.shape, name=name, is_const=True)
        self.initial_tensors[vid] = arr
        return vid

    def copy(self) -> "Graph":
        """深拷贝当前图结构。"""

        # `new` 是复制出来的新图对象。
        new = Graph()
        for vid in sorted(self.values):
            new.copy_value_from(self, vid)
        new.nodes = [
            Node(op=node.op, inputs=list(node.inputs), outputs=list(node.outputs), attrs=dict(node.attrs))
            for node in self.nodes
        ]
        new.inputs = list(self.inputs)
        new.outputs = list(self.outputs)
        new.params = list(self.params)
        new.external_map = dict(self.external_map)
        new.metadata = dict(self.metadata)
        new._next_vid = self._next_vid
        return new
