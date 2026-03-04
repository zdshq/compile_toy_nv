from typing import Dict, List, Tuple
from .ir import Graph
from .passes import run_passes, add_default_schedule
from .autodiff import build_backward
from .runtime import Runtime, KernelCall, Executable, DeviceTensor
import numpy as np


class CompiledGraph:
    def __init__(self, fwd_graph: Graph, bwd_graph: Graph, fwd_exec: Executable, bwd_exec: Executable):
        self.fwd_graph = fwd_graph
        self.bwd_graph = bwd_graph
        self.fwd_exec = fwd_exec
        self.bwd_exec = bwd_exec

    def run_forward(self, runtime: Runtime):
        self.fwd_exec.run(runtime)

    def run_backward(self, runtime: Runtime):
        # seed grad for loss
        for vid in self.bwd_graph.initial_tensors:
            runtime.bind(vid, DeviceTensor.from_numpy(np.array([1.0], dtype=np.float32)))
        # bind external values from forward runtime
        for b_vid, f_vid in self.bwd_graph.external_map.items():
            runtime.bind(b_vid, runtime.get(f_vid))
        self.bwd_exec.run(runtime)


def _lower_to_calls(graph: Graph) -> List[KernelCall]:
    calls: List[KernelCall] = []
    for node in graph.nodes:
        calls.append(KernelCall(node.op, node.inputs, node.outputs, node.attrs))
    return calls


def _offset_graph(graph: Graph, offset: int) -> Graph:
    if offset == 0:
        return graph
    vid_map = {vid: vid + offset for vid in graph.values.keys()}

    new_values = {}
    for old_vid, v in graph.values.items():
        new_vid = vid_map[old_vid]
        new_values[new_vid] = type(v)(vid=new_vid, shape=v.shape, name=v.name, is_const=v.is_const, requires_grad=v.requires_grad)

    graph.values = new_values
    graph.nodes = [
        type(n)(op=n.op, inputs=[vid_map[i] for i in n.inputs], outputs=[vid_map[o] for o in n.outputs], attrs=dict(n.attrs))
        for n in graph.nodes
    ]
    graph.inputs = [vid_map[v] for v in graph.inputs]
    graph.outputs = [vid_map[v] for v in graph.outputs]
    graph.params = [vid_map[v] for v in graph.params]
    graph.initial_tensors = {vid_map[k]: v for k, v in graph.initial_tensors.items()}
    graph.external_map = {vid_map[b_vid]: f_vid for b_vid, f_vid in graph.external_map.items()}
    graph._next_vid = max(graph.values.keys()) + 1 if graph.values else offset
    return graph


def compile_graph(graph: Graph) -> CompiledGraph:
    # high-level -> low-level -> schedule
    fwd = run_passes(graph)
    fwd = add_default_schedule(fwd)

    # build backward graph from lowered forward
    bwd = build_backward(fwd, fwd.outputs[0])
    bwd = run_passes(bwd)
    bwd = add_default_schedule(bwd)
    # avoid value id collisions between forward/backward graphs
    max_fwd_vid = max(fwd.values.keys()) if fwd.values else 0
    bwd = _offset_graph(bwd, max_fwd_vid + 1)

    fwd_exec = Executable(fwd, _lower_to_calls(fwd))
    bwd_exec = Executable(bwd, _lower_to_calls(bwd))
    return CompiledGraph(fwd, bwd, fwd_exec, bwd_exec)
