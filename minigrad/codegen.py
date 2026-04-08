"""把图 IR 变成执行计划。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from .analysis import compute_use_def
from .ir import Graph
from .program import KernelCall


@dataclass
class CodegenOptions:
    """控制 codegen 行为的选项。"""

    # `enable_linear_fusion` 控制是否把 `matmul + add_bias` 融合成一个调用。
    enable_linear_fusion: bool = True
    # `enable_buffer_reuse` 控制是否启用临时缓冲区复用。
    enable_buffer_reuse: bool = True
    # `preserved_values` 记录即便是中间值也必须保留的前向结果。
    preserved_values: Tuple[int, ...] = ()


@dataclass
class CodegenReport:
    """记录 codegen 阶段的统计信息。"""

    # `input_node_count` 是输入图中的节点数量。
    input_node_count: int
    # `emitted_call_count` 是最终生成的执行调用数量。
    emitted_call_count: int
    # `fused_call_count` 是发生融合的调用数量。
    fused_call_count: int
    # `temp_value_count` 是被识别为临时输出的 value 数量。
    temp_value_count: int
    # `peak_live_temps` 是峰值同时存活的临时值数量。
    peak_live_temps: int


def _persistent_values(graph: Graph, options: CodegenOptions) -> set[int]:
    """计算必须常驻、不可作为临时值回收的 value 集合。"""

    return (
        set(graph.inputs)
        | set(graph.params)
        | set(graph.outputs)
        | set(graph.external_map.keys())
        | set(options.preserved_values)
    )


def _ordered_unique(values: List[int]) -> List[int]:
    """保留顺序地去重。"""

    # `seen` 记录已经出现过的值。
    seen = set()
    # `ordered` 保存最终按原顺序去重后的结果。
    ordered: List[int] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _release_after(
    graph: Graph,
    input_vids: List[int],
    last_node_index: int,
    use_last_use: dict[int, int],
    options: CodegenOptions,
) -> List[int]:
    """计算一个调用结束后哪些输入可以回收。"""

    if not options.enable_buffer_reuse:
        return []

    # `persistent` 是不能回收的 value 集合。
    persistent = _persistent_values(graph, options)
    # `release` 保存本次调用结束后可回收的输入 value。
    release: List[int] = []
    for vid in _ordered_unique(input_vids):
        if vid in persistent:
            continue
        if use_last_use.get(vid, -1) <= last_node_index:
            release.append(vid)
    return release


def _is_temp_output(graph: Graph, output_vid: int, options: CodegenOptions) -> bool:
    """判断某个输出是否可被视为临时值。"""

    if not options.enable_buffer_reuse:
        return False
    return output_vid not in _persistent_values(graph, options)


def build_execution_plan(graph: Graph, options: CodegenOptions | None = None) -> Tuple[List[KernelCall], CodegenReport]:
    """从图生成 runtime 可执行的调用序列。"""

    # `options` 是本轮 codegen 使用的配置。
    options = options or CodegenOptions()
    # `use_def` 提供 value 的使用次数和最后使用位置。
    use_def = compute_use_def(graph)
    # `calls` 保存最终生成出来的调用列表。
    calls: List[KernelCall] = []
    # `fused_call_count` 统计发生融合的调用数。
    fused_call_count = 0

    # `node_index` 用于线性扫描图节点并支持双节点融合。
    node_index = 0
    while node_index < len(graph.nodes):
        # `node` 是当前准备 codegen 的图节点。
        node = graph.nodes[node_index]

        if (
            options.enable_linear_fusion
            and node.op == "matmul"
            and node_index + 1 < len(graph.nodes)
            and len(node.outputs) == 1
        ):
            # `next_node` 是 `matmul` 之后紧邻的下一个节点。
            next_node = graph.nodes[node_index + 1]
            # `mm_out` 是 `matmul` 的输出 value。
            mm_out = node.outputs[0]
            if (
                next_node.op == "add_bias"
                and next_node.inputs[0] == mm_out
                and use_def.use_counts.get(mm_out, 0) == 1
                and mm_out not in graph.outputs
            ):
                # `out_vid` 是融合后调用的最终输出 value。
                out_vid = next_node.outputs[0]
                # `release_inputs` 是这个融合调用执行完后可释放的输入。
                release_inputs = _release_after(
                    graph,
                    [node.inputs[0], node.inputs[1], next_node.inputs[1]],
                    node_index + 1,
                    use_def.last_use,
                    options,
                )
                # `fused_attrs` 把 `matmul` 与 `add_bias` 的属性合并到一起。
                fused_attrs = dict(node.attrs)
                fused_attrs["schedule"] = dict(node.attrs.get("schedule", next_node.attrs.get("schedule", {})))
                fused_attrs["m"] = next_node.attrs["m"]
                fused_attrs["n"] = next_node.attrs["n"]
                calls.append(
                    KernelCall(
                        op="matmul_bias",
                        inputs=[node.inputs[0], node.inputs[1], next_node.inputs[1]],
                        outputs=[out_vid],
                        attrs=fused_attrs,
                        output_shapes=[graph.values[out_vid].shape],
                        temp_output=_is_temp_output(graph, out_vid, options),
                        release_inputs=release_inputs,
                        fused_from=[node_index, node_index + 1],
                    )
                )
                fused_call_count += 1
                node_index += 2
                continue

        # `out_vid` 是当前节点的第一个输出，用于标记临时值属性。
        out_vid = node.outputs[0]
        calls.append(
            KernelCall(
                op=node.op,
                inputs=list(node.inputs),
                outputs=list(node.outputs),
                attrs=dict(node.attrs),
                output_shapes=[graph.values[vid].shape for vid in node.outputs],
                temp_output=_is_temp_output(graph, out_vid, options),
                release_inputs=_release_after(
                    graph,
                    list(node.inputs),
                    node_index,
                    use_def.last_use,
                    options,
                ),
                fused_from=[node_index],
            )
        )
        node_index += 1

    # `live_temps` 跟踪当前活跃的临时值数量。
    live_temps = 0
    # `peak_live_temps` 记录扫描过程中看到的峰值。
    peak_live_temps = 0
    # `temp_values` 保存当前仍未被释放的临时 value id。
    temp_values = set()
    for call in calls:
        if call.temp_output:
            temp_values.add(call.outputs[0])
            live_temps += 1
            peak_live_temps = max(peak_live_temps, live_temps)
        for vid in call.release_inputs:
            if vid in temp_values:
                temp_values.remove(vid)
                live_temps -= 1

    # `report` 保存本轮 codegen 的最终统计信息。
    report = CodegenReport(
        input_node_count=len(graph.nodes),
        emitted_call_count=len(calls),
        fused_call_count=fused_call_count,
        temp_value_count=sum(1 for call in calls if call.temp_output),
        peak_live_temps=peak_live_temps,
    )
    return calls, report
