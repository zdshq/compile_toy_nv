from typing import Dict, List
from .ir import Graph, Node


def build_backward(fwd: Graph, loss_vid: int) -> Graph:
    bwd = Graph()

    # map forward value id -> backward value id (for gradient values)
    grad_of: Dict[int, int] = {}

    # external value mapping: backward graph may reference forward tensors
    def ensure_external(fwd_vid: int) -> int:
        if fwd_vid in bwd.external_map.values():
            for b_vid, f_vid in bwd.external_map.items():
                if f_vid == fwd_vid:
                    return b_vid
        v = fwd.values[fwd_vid]
        b_vid = bwd.new_value(v.shape, name=f"ext_{v.name}")
        bwd.external_map[b_vid] = fwd_vid
        return b_vid

    def add_grad(fwd_vid: int, grad_vid: int):
        if fwd_vid in grad_of:
            existing = grad_of[fwd_vid]
            out = bwd.add_node("add", [existing, grad_vid], [bwd.values[existing].shape])[0]
            grad_of[fwd_vid] = out
        else:
            grad_of[fwd_vid] = grad_vid

    # seed grad for loss as constant 1.0
    loss_shape = fwd.values[loss_vid].shape
    one = bwd.new_value(loss_shape, name="grad_seed", is_const=True)
    bwd.initial_tensors[one] = None  # filled at runtime
    grad_of[loss_vid] = one

    # traverse nodes in reverse order
    for node in reversed(fwd.nodes):
        out_vid = node.outputs[0]
        if out_vid not in grad_of:
            continue
        gout = grad_of[out_vid]

        if node.op == "add":
            a, b = node.inputs
            add_grad(a, gout)
            add_grad(b, gout)
        elif node.op == "sub":
            a, b = node.inputs
            add_grad(a, gout)
            neg = bwd.add_node("mul_scalar", [gout], [bwd.values[gout].shape], attrs={"scalar": -1.0})[0]
            add_grad(b, neg)
        elif node.op == "mul":
            a, b = node.inputs
            ea = ensure_external(a)
            eb = ensure_external(b)
            ga = bwd.add_node("mul", [gout, eb], [bwd.values[ea].shape])[0]
            gb = bwd.add_node("mul", [gout, ea], [bwd.values[eb].shape])[0]
            add_grad(a, ga)
            add_grad(b, gb)
        elif node.op == "mul_scalar":
            a = node.inputs[0]
            ga = bwd.add_node("mul_scalar", [gout], [bwd.values[gout].shape], attrs={"scalar": node.attrs["scalar"]})[0]
            add_grad(a, ga)
        elif node.op == "div_scalar":
            a = node.inputs[0]
            ga = bwd.add_node("div_scalar", [gout], [bwd.values[gout].shape], attrs={"scalar": node.attrs["scalar"]})[0]
            add_grad(a, ga)
        elif node.op == "relu":
            x = node.inputs[0]
            ex = ensure_external(x)
            gx = bwd.add_node("relu_backward", [gout, ex], [bwd.values[ex].shape])[0]
            add_grad(x, gx)
        elif node.op == "matmul":
            a, b = node.inputs
            ea = ensure_external(a)
            eb = ensure_external(b)
            m = node.attrs["a_rows"]
            k = node.attrs["a_cols"]
            k2 = node.attrs["b_rows"]
            n = node.attrs["b_cols"]
            ga = bwd.add_node("matmul", [gout, eb], [bwd.values[ea].shape], attrs={"a_rows": m, "a_cols": n, "b_rows": k2, "b_cols": n, "transA": False, "transB": True})[0]
            gb = bwd.add_node("matmul", [ea, gout], [bwd.values[eb].shape], attrs={"a_rows": m, "a_cols": k, "b_rows": m, "b_cols": n, "transA": True, "transB": False})[0]
            add_grad(a, ga)
            add_grad(b, gb)
        elif node.op == "add_bias":
            a, b = node.inputs
            m = node.attrs["m"]
            n = node.attrs["n"]
            add_grad(a, gout)
            gb = bwd.add_node("sum_rows", [gout], [(n,)], attrs={"m": m, "n": n})[0]
            add_grad(b, gb)
        elif node.op == "sum":
            a = node.inputs[0]
            shape = fwd.values[a].shape
            count = 1
            for s in shape:
                count *= int(s)
            ga = bwd.add_node("fill_like", [gout], [shape], attrs={"shape": shape, "count": count})[0]
            add_grad(a, ga)
        else:
            raise RuntimeError(f"No grad rule for op: {node.op}")

    # set outputs to grads of params
    bwd.outputs = [grad_of[p] for p in fwd.params if p in grad_of]
    bwd.params = []
    bwd.inputs = list(bwd.external_map.keys())
    return bwd
