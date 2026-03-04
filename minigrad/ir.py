from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any


@dataclass
class Value:
    vid: int
    shape: Tuple[int, ...]
    name: Optional[str] = None
    is_const: bool = False
    requires_grad: bool = False


@dataclass
class Node:
    op: str
    inputs: List[int]
    outputs: List[int]
    attrs: Dict[str, Any] = field(default_factory=dict)


class Graph:
    def __init__(self):
        self.values: Dict[int, Value] = {}
        self.nodes: List[Node] = []
        self.inputs: List[int] = []
        self.outputs: List[int] = []
        self.params: List[int] = []
        self._next_vid = 0
        # runtime bindings for constants/params/inputs
        self.initial_tensors: Dict[int, Any] = {}
        # external value mapping for backward graphs
        self.external_map: Dict[int, int] = {}

    def new_value(self, shape, name=None, is_const=False, requires_grad=False) -> int:
        vid = self._next_vid
        self._next_vid += 1
        self.values[vid] = Value(vid=vid, shape=tuple(int(x) for x in shape), name=name, is_const=is_const, requires_grad=requires_grad)
        return vid

    def add_node(self, op, inputs, output_shapes, attrs=None) -> List[int]:
        outs = [self.new_value(s) for s in output_shapes]
        self.nodes.append(Node(op=op, inputs=list(inputs), outputs=outs, attrs=attrs or {}))
        return outs

    def clone_value(self, vid, new_name=None) -> int:
        v = self.values[vid]
        return self.new_value(v.shape, name=new_name, is_const=v.is_const, requires_grad=v.requires_grad)
