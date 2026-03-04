from typing import Set
from .ir import Graph, Node


def dead_code_elim(graph: Graph) -> Graph:
    live: Set[int] = set(graph.outputs)
    changed = True
    while changed:
        changed = False
        for node in reversed(graph.nodes):
            if any(o in live for o in node.outputs):
                for i in node.inputs:
                    if i not in live:
                        live.add(i)
                        changed = True
    # rebuild graph
    new = Graph()
    # map old vid -> new vid
    vid_map = {}

    def map_vid(old_vid):
        if old_vid in vid_map:
            return vid_map[old_vid]
        v = graph.values[old_vid]
        new_vid = new.new_value(v.shape, name=v.name, is_const=v.is_const, requires_grad=v.requires_grad)
        vid_map[old_vid] = new_vid
        if old_vid in graph.initial_tensors:
            new.initial_tensors[new_vid] = graph.initial_tensors[old_vid]
        return new_vid

    new.inputs = [map_vid(v) for v in graph.inputs if v in live]
    new.params = [map_vid(v) for v in graph.params if v in live]
    new.outputs = [map_vid(v) for v in graph.outputs]

    for node in graph.nodes:
        if not any(o in live for o in node.outputs):
            continue
        inputs = [map_vid(i) for i in node.inputs]
        outputs = [map_vid(o) for o in node.outputs]
        new.nodes.append(Node(op=node.op, inputs=inputs, outputs=outputs, attrs=dict(node.attrs)))

    # external map
    for bwd_vid, fwd_vid in graph.external_map.items():
        if bwd_vid in vid_map:
            new.external_map[vid_map[bwd_vid]] = fwd_vid
    return new


def lower_linear(graph: Graph) -> Graph:
    new = Graph()
    vid_map = {}

    def map_vid(old_vid):
        if old_vid in vid_map:
            return vid_map[old_vid]
        v = graph.values[old_vid]
        new_vid = new.new_value(v.shape, name=v.name, is_const=v.is_const, requires_grad=v.requires_grad)
        vid_map[old_vid] = new_vid
        if old_vid in graph.initial_tensors:
            new.initial_tensors[new_vid] = graph.initial_tensors[old_vid]
        return new_vid

    new.inputs = [map_vid(v) for v in graph.inputs]
    new.params = [map_vid(v) for v in graph.params]
    new.outputs = [map_vid(v) for v in graph.outputs]

    for node in graph.nodes:
        if node.op != "linear":
            inputs = [map_vid(i) for i in node.inputs]
            outputs = [map_vid(o) for o in node.outputs]
            new.nodes.append(Node(op=node.op, inputs=inputs, outputs=outputs, attrs=dict(node.attrs)))
            continue

        x, w, b = [map_vid(i) for i in node.inputs]
        out = map_vid(node.outputs[0])
        x_shape = new.values[x].shape
        w_shape = new.values[w].shape
        m, k = x_shape
        k2, n = w_shape
        assert k == k2
        # matmul
        mm_out = new.new_value((m, n))
        new.nodes.append(Node(op="matmul", inputs=[x, w], outputs=[mm_out], attrs={"a_rows": m, "a_cols": k, "b_rows": k2, "b_cols": n, "transA": False, "transB": False}))
        # add_bias
        new.nodes.append(Node(op="add_bias", inputs=[mm_out, b], outputs=[out], attrs={"m": m, "n": n}))

    for bwd_vid, fwd_vid in graph.external_map.items():
        if bwd_vid in vid_map:
            new.external_map[vid_map[bwd_vid]] = fwd_vid
    return new


def lower_mean(graph: Graph) -> Graph:
    new = Graph()
    vid_map = {}

    def map_vid(old_vid):
        if old_vid in vid_map:
            return vid_map[old_vid]
        v = graph.values[old_vid]
        new_vid = new.new_value(v.shape, name=v.name, is_const=v.is_const, requires_grad=v.requires_grad)
        vid_map[old_vid] = new_vid
        if old_vid in graph.initial_tensors:
            new.initial_tensors[new_vid] = graph.initial_tensors[old_vid]
        return new_vid

    new.inputs = [map_vid(v) for v in graph.inputs]
    new.params = [map_vid(v) for v in graph.params]
    new.outputs = [map_vid(v) for v in graph.outputs]

    for node in graph.nodes:
        if node.op != "mean":
            inputs = [map_vid(i) for i in node.inputs]
            outputs = [map_vid(o) for o in node.outputs]
            new.nodes.append(Node(op=node.op, inputs=inputs, outputs=outputs, attrs=dict(node.attrs)))
            continue

        x = map_vid(node.inputs[0])
        out = map_vid(node.outputs[0])
        size = node.attrs["size"]
        # sum -> mul_scalar
        s_out = new.new_value((1,))
        new.nodes.append(Node(op="sum", inputs=[x], outputs=[s_out], attrs={"count": size}))
        new.nodes.append(Node(op="mul_scalar", inputs=[s_out], outputs=[out], attrs={"scalar": 1.0 / float(size)}))

    for bwd_vid, fwd_vid in graph.external_map.items():
        if bwd_vid in vid_map:
            new.external_map[vid_map[bwd_vid]] = fwd_vid
    return new


def add_default_schedule(graph: Graph) -> Graph:
    for node in graph.nodes:
        node.attrs.setdefault("schedule", {})
        if node.op in ("matmul", "add_bias"):
            node.attrs["schedule"].setdefault("block", (16, 16))
        else:
            node.attrs["schedule"].setdefault("block", (256,))
    return graph


def run_passes(graph: Graph) -> Graph:
    g = dead_code_elim(graph)
    g = lower_linear(g)
    g = lower_mean(g)
    g = dead_code_elim(g)
    g = add_default_schedule(g)
    return g
