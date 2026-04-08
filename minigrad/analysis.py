"""图分析与图合法性校验。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .ir import Graph


@dataclass(frozen=True)
class UseSite:
    """描述某个 value 被使用的一处位置。"""

    # `node_index` 是使用该 value 的节点编号。
    node_index: int
    # `input_index` 是该 value 在节点输入列表中的位置。
    input_index: int


@dataclass
class UseDefInfo:
    """use-def 分析结果。"""

    # `producers` 映射 value id 到定义它的节点编号。
    producers: Dict[int, Optional[int]]
    # `users` 映射 value id 到所有使用点。
    users: Dict[int, List[UseSite]]
    # `use_counts` 记录每个 value 被使用的总次数。
    use_counts: Dict[int, int]
    # `last_use` 记录每个 value 的最后使用节点编号。
    last_use: Dict[int, int]


@dataclass
class GraphStats:
    """图统计信息。"""

    # `node_count` 是节点总数。
    node_count: int
    # `value_count` 是 value 总数。
    value_count: int
    # `input_count` 是输入总数。
    input_count: int
    # `output_count` 是输出总数。
    output_count: int
    # `param_count` 是参数总数。
    param_count: int
    # `const_count` 是常量总数。
    const_count: int
    # `op_counts` 按算子类型统计节点个数。
    op_counts: Dict[str, int]


class GraphValidationError(ValueError):
    """图结构非法时抛出的异常。"""


class AnalysisManager:
    """管理和缓存分析结果。"""

    def __init__(self):
        """初始化空分析缓存。"""

        # `self._cache` 保存分析名到分析结果的映射。
        self._cache: Dict[str, Any] = {}

    def get(self, name: str, builder: Callable[[Graph], Any], graph: Graph):
        """获取缓存分析，如果不存在就现场构建。"""

        if name not in self._cache:
            self._cache[name] = builder(graph)
        return self._cache[name]

    def invalidate(self, *names: str):
        """按名字使部分分析缓存失效。"""

        for name in names:
            self._cache.pop(name, None)

    def invalidate_all(self):
        """清空全部分析缓存。"""

        self._cache.clear()


def compute_use_def(graph: Graph) -> UseDefInfo:
    """计算图的 use-def 信息。"""

    # `producers` 先把所有 value 默认标成“尚未由节点定义”。
    producers: Dict[int, Optional[int]] = {vid: None for vid in graph.values}
    # `users` 为每个 value 准备使用点列表。
    users: Dict[int, List[UseSite]] = {vid: [] for vid in graph.values}

    for node_index, node in enumerate(graph.nodes):
        for output_vid in node.outputs:
            if output_vid not in producers:
                producers[output_vid] = node_index
            elif producers[output_vid] is None:
                producers[output_vid] = node_index
        for input_index, input_vid in enumerate(node.inputs):
            users.setdefault(input_vid, []).append(UseSite(node_index=node_index, input_index=input_index))

    # `use_counts` 统计每个 value 被使用的次数。
    use_counts = {vid: len(users.get(vid, [])) for vid in graph.values}
    # `last_use` 记录每个 value 最晚一次被使用的节点位置。
    last_use = {
        vid: max((site.node_index for site in users.get(vid, [])), default=-1)
        for vid in graph.values
    }
    return UseDefInfo(producers=producers, users=users, use_counts=use_counts, last_use=last_use)


def compute_graph_stats(graph: Graph) -> GraphStats:
    """统计图的规模与算子分布。"""

    # `op_counts` 统计每种算子在图中出现的次数。
    op_counts = Counter(node.op for node in graph.nodes)
    # `const_count` 统计被标记为常量的 value 数量。
    const_count = sum(1 for value in graph.values.values() if value.is_const)
    return GraphStats(
        node_count=len(graph.nodes),
        value_count=len(graph.values),
        input_count=len(graph.inputs),
        output_count=len(graph.outputs),
        param_count=len(graph.params),
        const_count=const_count,
        op_counts=dict(sorted(op_counts.items())),
    )


def validate_graph(graph: Graph, require_ssa: bool = True) -> None:
    """校验图结构是否合法。

    Args:
        graph: 待校验的图。
        require_ssa: 是否要求每个 value 只被定义一次。
    """

    # `errors` 用来收集全部校验错误，而不是遇到一个就提前退出。
    errors: List[str] = []

    for group_name, vids in (
        ("inputs", graph.inputs),
        ("outputs", graph.outputs),
        ("params", graph.params),
        ("initial_tensors", list(graph.initial_tensors.keys())),
        ("external_map", list(graph.external_map.keys())),
    ):
        for vid in vids:
            if vid not in graph.values:
                errors.append(f"{group_name} references missing value {vid}")

    # `defined` 保存当前已经被视为“可用”的 value 集合。
    defined = set(graph.inputs) | set(graph.params) | set(graph.external_map.keys())
    for vid, value in graph.values.items():
        if value.is_const:
            if vid not in graph.initial_tensors:
                errors.append(f"const value {vid} is missing initial data")
            else:
                defined.add(vid)

    for node_index, node in enumerate(graph.nodes):
        if not node.outputs:
            errors.append(f"node {node_index} ({node.op}) has no outputs")
        for input_vid in node.inputs:
            if input_vid not in graph.values:
                errors.append(f"node {node_index} ({node.op}) uses missing value {input_vid}")
            elif input_vid not in defined:
                errors.append(f"node {node_index} ({node.op}) uses value {input_vid} before it is defined")
        for output_vid in node.outputs:
            if output_vid not in graph.values:
                errors.append(f"node {node_index} ({node.op}) defines missing value {output_vid}")
                continue
            if require_ssa and output_vid in defined:
                errors.append(f"node {node_index} ({node.op}) redefines SSA value {output_vid}")
            defined.add(output_vid)

    for output_vid in graph.outputs:
        if output_vid not in defined:
            errors.append(f"graph output {output_vid} is never defined")

    if errors:
        # `joined` 把所有错误合并成一个便于阅读的异常消息。
        joined = "\n".join(errors)
        raise GraphValidationError(joined)


def validate_ssa(graph: Graph) -> None:
    """以 SSA 约束校验图结构。"""

    validate_graph(graph, require_ssa=True)
