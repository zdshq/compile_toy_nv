"""图优化与 lowering pass pipeline。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .analysis import AnalysisManager, GraphStats, compute_graph_stats, compute_use_def, validate_ssa
from .ir import Graph, Node


def _ordered_unique(values: Iterable[int]) -> List[int]:
    """保留输入顺序地去重。"""

    # `seen` 记录已经出现过的值。
    seen = set()
    # `ordered` 保存最终去重后的顺序结果。
    ordered: List[int] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _freeze_attr(value: Any):
    """把属性结构转换成可哈希形式，供 CSE 使用。"""

    if isinstance(value, dict):
        return tuple(sorted((k, _freeze_attr(v)) for k, v in value.items() if k != "schedule"))
    if isinstance(value, list):
        return tuple(_freeze_attr(v) for v in value)
    if isinstance(value, tuple):
        return tuple(_freeze_attr(v) for v in value)
    return value


def _copy_graph_scaffold(src: Graph) -> Graph:
    """创建只复制 metadata 的空图骨架。"""

    # `graph` 是即将被 pass 重建的新图对象。
    graph = Graph()
    graph.metadata = dict(src.metadata)
    return graph


def _ensure_value(dst: Graph, src: Graph, vid: int) -> None:
    """确保目标图里已经存在给定 value。"""

    if vid not in dst.values:
        dst.copy_value_from(src, vid)


def _copy_persistent_lists(dst: Graph, src: Graph, *, live: Optional[set[int]] = None) -> None:
    """复制输入、输出、参数和外部映射。"""

    def maybe_keep(vid: int) -> bool:
        """决定一个 value 是否应该从源图复制到目标图。"""

        return live is None or vid in live

    dst.inputs = [vid for vid in src.inputs if maybe_keep(vid)]
    dst.params = [vid for vid in src.params if maybe_keep(vid)]
    dst.outputs = [vid for vid in src.outputs if maybe_keep(vid)]
    dst.external_map = {vid: f_vid for vid, f_vid in src.external_map.items() if maybe_keep(vid)}

    for vid in dst.inputs + dst.params + dst.outputs + list(dst.external_map.keys()):
        _ensure_value(dst, src, vid)


def _persistent_values(graph: Graph) -> set[int]:
    """计算一张图里天然应被保留的 value 集合。"""

    return set(graph.inputs) | set(graph.params) | set(graph.outputs) | set(graph.external_map.keys())


def _shape_prod(shape: Tuple[int, ...]) -> int:
    """计算形状包含的元素总数。"""

    # `total` 逐步累乘各维大小。
    total = 1
    for dim in shape:
        total *= int(dim)
    return int(total)


def _sanitize_name(name: str) -> str:
    """把任意字符串规整成适合 value 命名的 token。"""

    chars = []
    for char in name:
        if char.isalnum():
            chars.append(char)
        else:
            chars.append("_")
    token = "".join(chars)
    while "__" in token:
        token = token.replace("__", "_")
    return token.strip("_") or "value"


def _derived_value_name(graph: Graph, vid: int, suffix: str) -> str:
    """基于某个已有 value 名字推导更可读的中间值名字。"""

    base_name = graph.values[vid].name or f"v{vid}"
    base_name = _sanitize_name(base_name)
    if base_name.endswith(f"_{suffix}"):
        return base_name
    return f"{base_name}_{suffix}"


@dataclass
class PassResult:
    """单个 pass 执行后的结果。"""

    # `graph` 是 pass 产出的新图。
    graph: Graph
    # `changed` 标记图结构是否发生变化。
    changed: bool
    # `notes` 保存 pass 的补充说明和统计。
    notes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PassReport:
    """单个 pass 的统计报告。"""

    # `name` 是 pass 名称。
    name: str
    # `changed` 标记 pass 是否改动了图。
    changed: bool
    # `before_stats` 是执行前的图统计。
    before_stats: GraphStats
    # `after_stats` 是执行后的图统计。
    after_stats: GraphStats
    # `notes` 保存 pass 的额外说明。
    notes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PassSnapshot:
    """单个 pass 的前后图快照。"""

    # `name` 是 pass 名称。
    name: str
    # `changed` 标记 pass 是否改动了图。
    changed: bool
    # `before_stats` 是执行前的图统计。
    before_stats: GraphStats
    # `after_stats` 是执行后的图统计。
    after_stats: GraphStats
    # `notes` 保存 pass 的额外说明。
    notes: Dict[str, Any] = field(default_factory=dict)
    # `before_graph` 是执行前的整图副本。
    before_graph: Graph = field(default_factory=Graph)
    # `after_graph` 是执行后的整图副本。
    after_graph: Graph = field(default_factory=Graph)


@dataclass
class PipelineReport:
    """整条 pass pipeline 的统计报告。"""

    # `input_stats` 是输入图的统计信息。
    input_stats: GraphStats
    # `output_stats` 是输出图的统计信息。
    output_stats: GraphStats
    # `passes` 保存每个 pass 的明细报告。
    passes: List[PassReport] = field(default_factory=list)
    # `snapshots` 按需保存每个 pass 的图前后快照。
    snapshots: List[PassSnapshot] = field(default_factory=list)


class PassContext:
    """在 pass 之间共享分析缓存。"""

    def __init__(self):
        """初始化分析管理器。"""

        # `self.analyses` 负责缓存 use-def 等分析结果。
        self.analyses = AnalysisManager()


class GraphPass:
    """图 pass 的基类。"""

    # `name` 是 pass 的默认名字。
    name = "graph-pass"

    def run(self, graph: Graph, ctx: PassContext) -> PassResult:
        """执行 pass，子类必须重写。"""

        raise NotImplementedError


class EnsureSSAPass(GraphPass):
    """校验图是否满足 SSA 约束。"""

    name = "ensure-ssa"

    def run(self, graph: Graph, ctx: PassContext) -> PassResult:
        """执行 SSA 校验并写回 metadata。"""

        validate_ssa(graph)
        # `use_def` 提供每个 value 的使用次数统计。
        use_def = ctx.analyses.get("use-def", compute_use_def, graph)
        graph.metadata["ssa"] = {
            "validated": True,
            "values": len(graph.values),
            "nodes": len(graph.nodes),
            "max_uses": max(use_def.use_counts.values(), default=0),
        }
        return PassResult(graph=graph, changed=False, notes={"validated": True})


class DeadCodeEliminationPass(GraphPass):
    """删除对图输出无贡献的死代码。"""

    name = "dce"

    def run(self, graph: Graph, ctx: PassContext) -> PassResult:
        """执行死代码删除。"""

        # `live` 是当前被判定为活跃的 value 集合。
        live = set(graph.outputs)
        live.update(graph.external_map.keys())

        # `changed` 用来驱动反向传播活跃性直到收敛。
        changed = True
        while changed:
            changed = False
            for node in reversed(graph.nodes):
                if any(output_vid in live for output_vid in node.outputs):
                    for input_vid in node.inputs:
                        if input_vid not in live:
                            live.add(input_vid)
                            changed = True

        # `new` 是删掉死代码后重建的新图。
        new = _copy_graph_scaffold(graph)
        _copy_persistent_lists(new, graph, live=live)

        for node in graph.nodes:
            if not any(output_vid in live for output_vid in node.outputs):
                continue
            for vid in node.inputs + node.outputs:
                _ensure_value(new, graph, vid)
            new.nodes.append(Node(op=node.op, inputs=list(node.inputs), outputs=list(node.outputs), attrs=dict(node.attrs)))

        for vid in live:
            if vid in graph.values:
                _ensure_value(new, graph, vid)

        # `graph_changed` 标记节点或 value 数量是否发生变化。
        graph_changed = (
            len(new.nodes) != len(graph.nodes)
            or len(new.values) != len(graph.values)
            or new.inputs != graph.inputs
            or new.params != graph.params
        )
        return PassResult(
            graph=new,
            changed=graph_changed,
            notes={"live_values": len(live), "removed_nodes": len(graph.nodes) - len(new.nodes)},
        )


class CommonSubexpressionEliminationPass(GraphPass):
    """消除重复计算。"""

    name = "cse"

    def run(self, graph: Graph, ctx: PassContext) -> PassResult:
        """执行公共子表达式消除。"""

        # `new` 是 CSE 输出的新图。
        new = _copy_graph_scaffold(graph)
        # `expr_table` 把表达式 key 映射到第一个产出的 value id。
        expr_table: Dict[Any, int] = {}
        # `aliases` 把被消除的输出映射到可复用的旧 value id。
        aliases: Dict[int, int] = {}
        # `changed` 标记是否真正做了消除。
        changed = False

        def resolve(vid: int) -> int:
            """把 value id 沿着 alias 链解析到最终代表值。"""

            while vid in aliases:
                vid = aliases[vid]
            return vid

        _copy_persistent_lists(new, graph)

        for node in graph.nodes:
            # `inputs` 是将 alias 解析后的输入列表。
            inputs = [resolve(vid) for vid in node.inputs]
            # `key` 是当前节点表达式的可哈希签名。
            key = (node.op, tuple(inputs), _freeze_attr(node.attrs))
            if len(node.outputs) == 1 and key in expr_table:
                aliases[node.outputs[0]] = expr_table[key]
                changed = True
                continue

            for vid in inputs + node.outputs:
                _ensure_value(new, graph, vid)
            new.nodes.append(Node(op=node.op, inputs=inputs, outputs=list(node.outputs), attrs=dict(node.attrs)))
            if len(node.outputs) == 1:
                expr_table[key] = node.outputs[0]

        new.outputs = [resolve(vid) for vid in graph.outputs]
        new.outputs = _ordered_unique(new.outputs)
        for vid in new.outputs:
            _ensure_value(new, graph, vid)
        return PassResult(graph=new, changed=changed, notes={"aliases": len(aliases)})


def _compose_scalar_node(node: Node) -> float:
    """把 `mul_scalar` / `div_scalar` 节点统一转换成乘法缩放系数。"""

    # `scalar` 是节点保存的原始标量属性。
    scalar = float(node.attrs["scalar"])
    if node.op == "mul_scalar":
        return scalar
    if node.op == "div_scalar":
        return 1.0 / scalar
    raise RuntimeError(f"unsupported scalar node {node.op}")


class AlgebraicSimplificationPass(GraphPass):
    """做一些简单但高收益的代数化简。"""

    name = "simplify"

    def run(self, graph: Graph, ctx: PassContext) -> PassResult:
        """执行代数化简。"""

        # `new` 是化简后输出的新图。
        new = _copy_graph_scaffold(graph)
        # `aliases` 保存被化简掉的 value 到替代 value 的映射。
        aliases: Dict[int, int] = {}
        # `use_def` 用于判断某个中间值是否只有单一使用者。
        use_def = ctx.analyses.get("use-def", compute_use_def, graph)
        # `changed` 标记是否发生了任何化简。
        changed = False

        def resolve(vid: int) -> int:
            """把 value id 解析成最终替代值。"""

            while vid in aliases:
                vid = aliases[vid]
            return vid

        _copy_persistent_lists(new, graph)

        for node in graph.nodes:
            # `inputs` 是 alias 解析后的输入。
            inputs = [resolve(vid) for vid in node.inputs]
            # `replacement` 是需要用来替换当前节点的新节点。
            replacement: Optional[Node] = None

            if node.op == "mul_scalar" and abs(float(node.attrs["scalar"]) - 1.0) < 1e-8:
                aliases[node.outputs[0]] = inputs[0]
                changed = True
                continue

            if node.op == "div_scalar" and abs(float(node.attrs["scalar"]) - 1.0) < 1e-8:
                aliases[node.outputs[0]] = inputs[0]
                changed = True
                continue

            if node.op == "add" and len(inputs) == 2 and inputs[0] == inputs[1]:
                replacement = Node(
                    op="mul_scalar",
                    inputs=[inputs[0]],
                    outputs=list(node.outputs),
                    attrs={"scalar": 2.0},
                )
                changed = True

            if node.op == "relu" and len(inputs) == 1:
                # `producer_index` 是当前输入的定义节点编号。
                producer_index = use_def.producers.get(inputs[0])
                if producer_index is not None and graph.nodes[producer_index].op == "relu":
                    aliases[node.outputs[0]] = inputs[0]
                    changed = True
                    continue

            if node.op in ("mul_scalar", "div_scalar") and len(inputs) == 1:
                # `producer_vid` 是当前输入 value id。
                producer_vid = inputs[0]
                # `producer_index` 是这个输入的定义节点位置。
                producer_index = use_def.producers.get(producer_vid)
                if producer_index is not None and use_def.use_counts.get(producer_vid, 0) == 1:
                    # `producer` 是定义当前输入的前一个节点。
                    producer = graph.nodes[producer_index]
                    if producer.op in ("mul_scalar", "div_scalar"):
                        # `total_scale` 是把两次标量缩放合并后的系数。
                        total_scale = _compose_scalar_node(producer) * _compose_scalar_node(
                            Node(op=node.op, inputs=node.inputs, outputs=node.outputs, attrs=node.attrs)
                        )
                        # `base_input` 是合并前两层缩放最原始的输入。
                        base_input = resolve(producer.inputs[0])
                        if abs(total_scale - 1.0) < 1e-8:
                            aliases[node.outputs[0]] = base_input
                        else:
                            replacement = Node(
                                op="mul_scalar",
                                inputs=[base_input],
                                outputs=list(node.outputs),
                                attrs={"scalar": float(total_scale)},
                            )
                        changed = True
                        if replacement is None:
                            continue

            # `emitted` 是最终写入新图的节点，可能是替换节点，也可能是原节点。
            emitted = replacement or Node(op=node.op, inputs=inputs, outputs=list(node.outputs), attrs=dict(node.attrs))
            for vid in emitted.inputs + emitted.outputs:
                _ensure_value(new, graph, vid)
            new.nodes.append(emitted)

        new.outputs = [resolve(vid) for vid in graph.outputs]
        for vid in new.outputs:
            _ensure_value(new, graph, vid)
        return PassResult(graph=new, changed=changed, notes={"aliases": len(aliases)})


class LowerLinearPass(GraphPass):
    """把高层 `linear` 节点 lower 成低层算子序列。"""

    name = "lower-linear"

    def run(self, graph: Graph, ctx: PassContext) -> PassResult:
        """执行 linear lowering。"""

        # `new` 是 lowering 之后的新图。
        new = _copy_graph_scaffold(graph)
        # `changed` 标记是否真的遇到了 `linear` 节点。
        changed = False
        _copy_persistent_lists(new, graph)

        for node in graph.nodes:
            if node.op != "linear":
                for vid in node.inputs + node.outputs:
                    _ensure_value(new, graph, vid)
                new.nodes.append(Node(op=node.op, inputs=list(node.inputs), outputs=list(node.outputs), attrs=dict(node.attrs)))
                continue

            changed = True
            # `x`、`w`、`b` 是 linear 的输入，`out` 是最终输出。
            x, w, b = node.inputs
            out = node.outputs[0]
            for vid in (x, w, b, out):
                _ensure_value(new, graph, vid)

            # `x_shape` 与 `w_shape` 是输入和权重的形状。
            x_shape = new.values[x].shape
            w_shape = new.values[w].shape
            # `m`、`k`、`k2`、`n` 是矩阵乘形状参数。
            m, k = x_shape
            k2, n = w_shape
            if k != k2:
                raise ValueError(f"linear lowering shape mismatch: {x_shape} vs {w_shape}")

            # `mm_out` 是中间 matmul 的输出 value。
            mm_out = new.new_value((m, n), name=_derived_value_name(new, out, "matmul"))
            new.nodes.append(
                Node(
                    op="matmul",
                    inputs=[x, w],
                    outputs=[mm_out],
                    attrs={
                        "a_rows": m,
                        "a_cols": k,
                        "b_rows": k2,
                        "b_cols": n,
                        "transA": False,
                        "transB": False,
                    },
                )
            )
            new.nodes.append(Node(op="add_bias", inputs=[mm_out, b], outputs=[out], attrs={"m": m, "n": n}))

        return PassResult(graph=new, changed=changed, notes={})


class LowerMeanPass(GraphPass):
    """把高层 `mean` 节点 lower 成 `sum + mul_scalar`。"""

    name = "lower-mean"

    def run(self, graph: Graph, ctx: PassContext) -> PassResult:
        """执行 mean lowering。"""

        # `new` 是 lowering 之后的新图。
        new = _copy_graph_scaffold(graph)
        # `changed` 标记是否发生了 lowering。
        changed = False
        _copy_persistent_lists(new, graph)

        for node in graph.nodes:
            if node.op != "mean":
                for vid in node.inputs + node.outputs:
                    _ensure_value(new, graph, vid)
                new.nodes.append(Node(op=node.op, inputs=list(node.inputs), outputs=list(node.outputs), attrs=dict(node.attrs)))
                continue

            changed = True
            # `x` 是输入 value，`out` 是 mean 的输出 value。
            x = node.inputs[0]
            out = node.outputs[0]
            # `size` 是参与平均的元素个数。
            size = int(node.attrs["size"])
            for vid in (x, out):
                _ensure_value(new, graph, vid)

            # `sum_out` 是中间 sum 的输出 value。
            sum_out = new.new_value((1,), name=_derived_value_name(new, out, "sum"))
            new.nodes.append(Node(op="sum", inputs=[x], outputs=[sum_out], attrs={"count": size}))
            new.nodes.append(Node(op="mul_scalar", inputs=[sum_out], outputs=[out], attrs={"scalar": 1.0 / float(size)}))

        return PassResult(graph=new, changed=changed, notes={})


class SchedulePass(GraphPass):
    """为不同算子附加默认调度元数据。"""

    name = "schedule"

    def run(self, graph: Graph, ctx: PassContext) -> PassResult:
        """根据算子类型与形状写入调度配置。"""

        # `new` 是复制出来并将被原位写入调度信息的新图。
        new = graph.copy()
        # `changed` 标记是否有任何调度字段发生变化。
        changed = False

        for node in new.nodes:
            # `schedule` 是当前节点已有或即将创建的调度字典。
            schedule = dict(node.attrs.get("schedule", {}))
            # `updated` 标记当前节点的 schedule 是否被修改。
            updated = False

            if node.op in ("matmul", "matmul_bias"):
                # `m`、`n`、`k` 是矩阵乘的核心维度。
                m = int(node.attrs["a_rows"])
                n = int(node.attrs["b_cols"])
                k = int(node.attrs["a_cols"])
                # `tile` 是按规模启发式挑选出来的 tile 大小。
                tile = 32 if min(m, n, k) >= 128 else 16 if min(m, n, k) >= 32 else 8
                # `desired` 是希望写入的调度配置。
                desired = {"block": (tile, tile), "tile_k": 16}
            elif node.op in ("add_bias", "sum_rows"):
                # `m` 与 `n` 是二维算子的行列数。
                m = int(node.attrs["m"])
                n = int(node.attrs["n"])
                tile = 32 if min(m, n) >= 128 else 16 if min(m, n) >= 32 else 8
                desired = {"block": (tile, tile)}
            else:
                # `out_vid` 是当前节点的第一个输出 value。
                out_vid = node.outputs[0]
                # `count` 是这个输出张量的元素个数。
                count = _shape_prod(new.values[out_vid].shape)
                # `threads` 是按启发式选出的线程数。
                threads = 512 if count >= 32768 else 256 if count >= 2048 else 128
                desired = {"block": (threads,)}

            for key, value in desired.items():
                if schedule.get(key) != value:
                    schedule[key] = value
                    updated = True

            if updated:
                node.attrs["schedule"] = schedule
                changed = True

        return PassResult(graph=new, changed=changed, notes={})


class PassManager:
    """顺序执行一组图 pass。"""

    def __init__(
        self,
        passes: Sequence[GraphPass],
        validate_after_each_pass: bool = True,
        capture_snapshots: bool = False,
    ):
        """保存 pass 列表和校验策略。"""

        # `self.passes` 是将按顺序执行的 pass 列表。
        self.passes = list(passes)
        # `self.validate_after_each_pass` 控制每个 pass 之后是否做 SSA 校验。
        self.validate_after_each_pass = validate_after_each_pass
        # `self.capture_snapshots` 控制是否记录每个 pass 的图前后副本。
        self.capture_snapshots = capture_snapshots

    def run(self, graph: Graph) -> Tuple[Graph, PipelineReport]:
        """执行整条 pass pipeline。"""

        # `current` 是 pipeline 当前阶段持有的图。
        current = graph.copy()
        # `ctx` 在整个 pipeline 生命周期内共享分析缓存。
        ctx = PassContext()
        validate_ssa(current)

        # `report` 是最终返回给调用方的 pipeline 报告对象。
        report = PipelineReport(
            input_stats=compute_graph_stats(current),
            output_stats=compute_graph_stats(current),
        )

        for graph_pass in self.passes:
            # `before_graph` 只在调试导出时才复制，避免常规路径额外开销。
            before_graph = current.copy() if self.capture_snapshots else None
            # `before_stats` 记录执行当前 pass 之前的图统计。
            before_stats = compute_graph_stats(current)
            # `result` 是当前 pass 的执行结果。
            result = graph_pass.run(current, ctx)
            current = result.graph
            if result.changed:
                ctx.analyses.invalidate_all()
            if self.validate_after_each_pass:
                validate_ssa(current)
            # `after_stats` 记录执行当前 pass 之后的图统计。
            after_stats = compute_graph_stats(current)
            report.passes.append(
                PassReport(
                    name=graph_pass.name,
                    changed=result.changed,
                    before_stats=before_stats,
                    after_stats=after_stats,
                    notes=dict(result.notes),
                )
            )
            if self.capture_snapshots and before_graph is not None:
                report.snapshots.append(
                    PassSnapshot(
                        name=graph_pass.name,
                        changed=result.changed,
                        before_stats=before_stats,
                        after_stats=after_stats,
                        notes=dict(result.notes),
                        before_graph=before_graph,
                        after_graph=current.copy(),
                    )
                )

        report.output_stats = compute_graph_stats(current)
        return current, report


def dead_code_elim(graph: Graph) -> Graph:
    """兼容旧接口：执行一次 DCE。"""

    return DeadCodeEliminationPass().run(graph, PassContext()).graph


def lower_linear(graph: Graph) -> Graph:
    """兼容旧接口：执行 linear lowering。"""

    return LowerLinearPass().run(graph, PassContext()).graph


def lower_mean(graph: Graph) -> Graph:
    """兼容旧接口：执行 mean lowering。"""

    return LowerMeanPass().run(graph, PassContext()).graph


def add_default_schedule(graph: Graph) -> Graph:
    """兼容旧接口：附加默认 schedule。"""

    return SchedulePass().run(graph, PassContext()).graph


def build_default_pass_pipeline(enable_schedule: bool = True) -> List[GraphPass]:
    """构建默认 pass pipeline。"""

    # `pipeline` 是默认启用的 pass 顺序。
    pipeline: List[GraphPass] = [
        EnsureSSAPass(),
        DeadCodeEliminationPass(),
        AlgebraicSimplificationPass(),
        CommonSubexpressionEliminationPass(),
        DeadCodeEliminationPass(),
        LowerLinearPass(),
        LowerMeanPass(),
        AlgebraicSimplificationPass(),
        CommonSubexpressionEliminationPass(),
        DeadCodeEliminationPass(),
    ]
    if enable_schedule:
        pipeline.append(SchedulePass())
    return pipeline


def run_pass_pipeline(
    graph: Graph,
    enable_schedule: bool = True,
    capture_snapshots: bool = False,
) -> Tuple[Graph, PipelineReport]:
    """运行默认 pass pipeline。"""

    # `manager` 是执行默认 pass pipeline 的调度器。
    manager = PassManager(
        build_default_pass_pipeline(enable_schedule=enable_schedule),
        capture_snapshots=capture_snapshots,
    )
    return manager.run(graph)


def run_passes(graph: Graph) -> Graph:
    """兼容旧接口：只返回优化后的图。"""

    return run_pass_pipeline(graph)[0]
