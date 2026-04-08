"""从前向图构建反向传播图。"""

from typing import Dict

from .ir import Graph


def build_backward(fwd: Graph, loss_vid: int) -> Graph:
    """根据前向图和损失 value 生成反向图。"""

    # `bwd` 是正在构建的反向图。
    bwd = Graph()
    # `grad_of` 映射前向 value id 到它的梯度 value id。
    grad_of: Dict[int, int] = {}

    def sanitize_name(name: str) -> str:
        """把任意 value 名字规整成适合调试展示的 token。"""

        pieces = []
        for char in name:
            if char.isalnum():
                pieces.append(char)
            else:
                pieces.append("_")
        token = "".join(pieces)
        while "__" in token:
            token = token.replace("__", "_")
        return token.strip("_") or "value"

    def fwd_name(fwd_vid: int) -> str:
        """获取前向 value 的稳定语义名。"""

        value = fwd.values[fwd_vid]
        return sanitize_name(value.name or f"v{fwd_vid}")

    def grad_name(fwd_vid: int) -> str:
        """生成某个前向 value 的梯度名。"""

        return f"{fwd_name(fwd_vid)}_grad"

    def grad_contrib_name(fwd_vid: int, suffix: str) -> str:
        """生成某个前向 value 的梯度贡献名。"""

        return f"{grad_name(fwd_vid)}_{suffix}"

    def set_name(vid: int, name: str):
        """为反向图中的 value 写入名字。"""

        bwd.values[vid].name = sanitize_name(name)

    def ensure_external(fwd_vid: int) -> int:
        """确保反向图里有一个可引用的前向外部 value。"""

        if fwd_vid in bwd.external_map.values():
            for b_vid, mapped_fwd_vid in bwd.external_map.items():
                if mapped_fwd_vid == fwd_vid:
                    return b_vid

        # `v` 是前向图里被引用的 value 元数据。
        v = fwd.values[fwd_vid]
        # `b_vid` 是在反向图里代表这个前向 value 的新 id。
        b_vid = bwd.new_value(v.shape, name=f"ext_{fwd_name(fwd_vid)}")
        bwd.external_map[b_vid] = fwd_vid
        return b_vid

    def add_grad(fwd_vid: int, grad_vid: int):
        """把一份新的梯度贡献累加到某个前向 value。"""

        if fwd_vid in grad_of:
            # `existing` 是此前已经累积到该 value 的梯度。
            existing = grad_of[fwd_vid]
            # `out` 是把新旧两份梯度相加后的结果。
            out = bwd.add_node("add", [existing, grad_vid], [bwd.values[existing].shape])[0]
            set_name(out, grad_name(fwd_vid))
            grad_of[fwd_vid] = out
        else:
            grad_of[fwd_vid] = grad_vid
            if not bwd.values[grad_vid].name:
                set_name(grad_vid, grad_name(fwd_vid))

    # `loss_shape` 是损失张量的形状。
    loss_shape = fwd.values[loss_vid].shape
    # `one` 是损失梯度种子 value，对应运行时填入的 1.0。
    one = bwd.new_value(loss_shape, name=f"{grad_name(loss_vid)}_seed", is_const=True)
    bwd.initial_tensors[one] = None
    grad_of[loss_vid] = one

    for node in reversed(fwd.nodes):
        # `out_vid` 是当前前向节点的主输出。
        out_vid = node.outputs[0]
        if out_vid not in grad_of:
            continue

        # `gout` 是这个输出对应的上游梯度。
        gout = grad_of[out_vid]

        if node.op == "add":
            a, b = node.inputs
            add_grad(a, gout)
            add_grad(b, gout)
        elif node.op == "sub":
            a, b = node.inputs
            add_grad(a, gout)
            # `neg` 是对第二个输入的负梯度。
            neg = bwd.add_node("mul_scalar", [gout], [bwd.values[gout].shape], attrs={"scalar": -1.0})[0]
            set_name(neg, grad_contrib_name(b, "neg"))
            add_grad(b, neg)
        elif node.op == "mul":
            a, b = node.inputs
            # `ea` 与 `eb` 是反向图里引用的前向输入值。
            ea = ensure_external(a)
            eb = ensure_external(b)
            # `ga` 是对第一个输入的梯度贡献。
            ga = bwd.add_node("mul", [gout, eb], [bwd.values[ea].shape])[0]
            # `gb` 是对第二个输入的梯度贡献。
            gb = bwd.add_node("mul", [gout, ea], [bwd.values[eb].shape])[0]
            set_name(ga, grad_contrib_name(a, f"via_{fwd_name(b)}"))
            set_name(gb, grad_contrib_name(b, f"via_{fwd_name(a)}"))
            add_grad(a, ga)
            add_grad(b, gb)
        elif node.op == "mul_scalar":
            a = node.inputs[0]
            # `ga` 是乘法对输入的梯度贡献。
            ga = bwd.add_node("mul_scalar", [gout], [bwd.values[gout].shape], attrs={"scalar": node.attrs["scalar"]})[0]
            set_name(ga, grad_name(a))
            add_grad(a, ga)
        elif node.op == "div_scalar":
            a = node.inputs[0]
            # `ga` 是除法对输入的梯度贡献。
            ga = bwd.add_node("div_scalar", [gout], [bwd.values[gout].shape], attrs={"scalar": node.attrs["scalar"]})[0]
            set_name(ga, grad_name(a))
            add_grad(a, ga)
        elif node.op == "relu":
            x = node.inputs[0]
            # `ex` 是反向图里对前向输入 x 的外部引用。
            ex = ensure_external(x)
            # `gx` 是 ReLU 的反向结果。
            gx = bwd.add_node("relu_backward", [gout, ex], [bwd.values[ex].shape])[0]
            set_name(gx, grad_name(x))
            add_grad(x, gx)
        elif node.op == "matmul":
            a, b = node.inputs
            # `ea` 与 `eb` 是反向图里引用的两个前向输入。
            ea = ensure_external(a)
            eb = ensure_external(b)
            # `m`、`k`、`k2`、`n` 是矩阵乘的形状参数。
            m = node.attrs["a_rows"]
            k = node.attrs["a_cols"]
            k2 = node.attrs["b_rows"]
            n = node.attrs["b_cols"]
            # `ga` 是输出梯度乘以转置后的 B。
            ga = bwd.add_node("matmul", [gout, eb], [bwd.values[ea].shape], attrs={"a_rows": m, "a_cols": n, "b_rows": k2, "b_cols": n, "transA": False, "transB": True})[0]
            # `gb` 是转置后的 A 乘以输出梯度。
            gb = bwd.add_node("matmul", [ea, gout], [bwd.values[eb].shape], attrs={"a_rows": m, "a_cols": k, "b_rows": m, "b_cols": n, "transA": True, "transB": False})[0]
            set_name(ga, grad_name(a))
            set_name(gb, grad_name(b))
            add_grad(a, ga)
            add_grad(b, gb)
        elif node.op == "add_bias":
            a, b = node.inputs
            # `m` 与 `n` 是矩阵的行列数。
            m = node.attrs["m"]
            n = node.attrs["n"]
            add_grad(a, gout)
            # `gb` 是偏置梯度，对 batch 维做按行求和。
            gb = bwd.add_node("sum_rows", [gout], [(n,)], attrs={"m": m, "n": n})[0]
            set_name(gb, grad_name(b))
            add_grad(b, gb)
        elif node.op == "sum":
            a = node.inputs[0]
            # `shape` 是被规约输入的原始形状。
            shape = fwd.values[a].shape
            # `count` 是输入张量的元素总数。
            count = 1
            for s in shape:
                count *= int(s)
            # `ga` 把标量梯度广播回输入形状。
            ga = bwd.add_node("fill_like", [gout], [shape], attrs={"shape": shape, "count": count})[0]
            set_name(ga, grad_name(a))
            add_grad(a, ga)
        else:
            raise RuntimeError(f"No grad rule for op: {node.op}")

    # `bwd.outputs` 只输出前向参数对应的梯度。
    bwd.outputs = [grad_of[p] for p in fwd.params if p in grad_of]
    for output_vid in bwd.outputs:
        if bwd.values[output_vid].name is None:
            for param_vid, grad_vid in grad_of.items():
                if grad_vid == output_vid:
                    set_name(output_vid, grad_name(param_vid))
                    break
    bwd.params = []
    bwd.inputs = list(bwd.external_map.keys())
    return bwd
