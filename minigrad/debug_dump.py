"""把编译各阶段的中间产物落盘成可读调试文件。"""

from __future__ import annotations

import pprint
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from .analysis import GraphStats, compute_graph_stats, compute_use_def, validate_ssa
from .codegen import CodegenReport
from .ir import Graph, Node
from .passes import PipelineReport
from .program import KernelCall


@dataclass
class CompilationDebugBundle:
    """一次编译调试导出所需的全部产物。"""

    # `input_graph` 是编译入口收到的原始高层图。
    input_graph: Graph
    # `forward_graph` 是前向 pass pipeline 最终产物。
    forward_graph: Graph
    # `forward_pipeline` 保存前向 pipeline 报告和可选快照。
    forward_pipeline: PipelineReport
    # `raw_backward_graph` 是 autodiff 刚构造出的反向图。
    raw_backward_graph: Graph
    # `backward_graph` 是反向 pass pipeline 最终产物。
    backward_graph: Graph
    # `backward_pipeline` 保存反向 pipeline 报告和可选快照。
    backward_pipeline: PipelineReport
    # `runtime_backward_graph` 是做过 value id 偏移后的反向图。
    runtime_backward_graph: Graph
    # `forward_calls` 是前向 codegen 生成的 KernelCall 序列。
    forward_calls: List[KernelCall]
    # `forward_codegen` 是前向 codegen 统计。
    forward_codegen: CodegenReport
    # `backward_calls` 是反向 codegen 生成的 KernelCall 序列。
    backward_calls: List[KernelCall]
    # `backward_codegen` 是反向 codegen 统计。
    backward_codegen: CodegenReport
    # `preserved_forward_values` 是前向 codegen 必须保活的值。
    preserved_forward_values: Tuple[int, ...] = ()
    # `compilation_options` 保存本次编译使用的配置摘要。
    compilation_options: Dict[str, object] = field(default_factory=dict)


def _write_text(path: Path, content: str) -> None:
    """把文本写入目标文件。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip() + "\n", encoding="utf-8")


def _format_attrs(attrs: Dict[str, object]) -> str:
    """稳定格式化属性字典。"""

    return pprint.pformat(attrs, width=100, compact=True, sort_dicts=True)


def _format_stats(stats: GraphStats) -> str:
    """格式化图统计。"""

    return "\n".join(
        [
            f"counts: nodes={stats.node_count} values={stats.value_count} inputs={stats.input_count} outputs={stats.output_count} params={stats.param_count} consts={stats.const_count}",
            f"op_counts={_format_attrs(stats.op_counts)}",
        ]
    )


def _format_stats_delta(before: GraphStats, after: GraphStats) -> str:
    """格式化统计量变化。"""

    return "\n".join(
        [
            f"counts: nodes {before.node_count}->{after.node_count}, values {before.value_count}->{after.value_count}, inputs {before.input_count}->{after.input_count}, outputs {before.output_count}->{after.output_count}, params {before.param_count}->{after.param_count}, consts {before.const_count}->{after.const_count}",
            f"op_counts_before: {_format_attrs(before.op_counts)}",
            f"op_counts_after: {_format_attrs(after.op_counts)}",
        ]
    )


def _format_initial_tensor(graph: Graph, vid: int) -> str:
    """格式化某个 value 的初始绑定。"""

    if vid not in graph.initial_tensors:
        return "<none>"

    initial = graph.initial_tensors[vid]
    if initial is None:
        return "None (runtime seeded later)"
    if hasattr(initial, "shape") and hasattr(initial, "size"):
        return f"{type(initial).__name__}(shape={getattr(initial, 'shape', '?')}, size={getattr(initial, 'size', '?')})"
    if hasattr(initial, "shape"):
        return f"{type(initial).__name__}(shape={getattr(initial, 'shape', '?')})"
    return repr(initial)


def _sanitize_token(text: str) -> str:
    """把任意名字压缩成适合自动命名的 token。"""

    chars = []
    for char in text:
        if char.isalnum():
            chars.append(char.lower())
        else:
            chars.append("_")
    token = "".join(chars)
    while "__" in token:
        token = token.replace("__", "_")
    return token.strip("_") or "v"


def _short_token(text: str, limit: int = 24) -> str:
    """生成较短的名字片段，避免自动名过长。"""

    token = _sanitize_token(text)
    return token[:limit] if len(token) > limit else token


def _dedupe_name(base_name: str, used_names: set[str], vid: int) -> str:
    """保证自动生成的名字在图内唯一。"""

    if base_name not in used_names:
        used_names.add(base_name)
        return base_name

    candidate = f"{base_name}_{vid}"
    if candidate not in used_names:
        used_names.add(candidate)
        return candidate

    index = 1
    while True:
        candidate = f"{base_name}_{vid}_{index}"
        if candidate not in used_names:
            used_names.add(candidate)
            return candidate
        index += 1


def _auto_name_from_node(node: Node, input_names: List[str], producer_index: int, vid: int) -> str:
    """根据生产者节点和输入语义推断更可读的中间值名字。"""

    op = node.op
    a = input_names[0] if input_names else "x"
    b = input_names[1] if len(input_names) > 1 else "y"

    if op == "fill_like":
        return f"broadcast_{a}"
    if op == "mul_scalar":
        scalar = node.attrs.get("scalar")
        if scalar == -1.0:
            return f"neg_{a}"
        if scalar == 2.0:
            return f"double_{a}"
        if scalar == 1.0:
            return f"copy_{a}"
        return f"scale_{a}"
    if op == "div_scalar":
        return f"div_{a}"
    if op == "relu":
        return f"relu_{a}"
    if op == "relu_backward":
        return f"relu_grad_{_short_token(input_names[1] if len(input_names) > 1 else a)}"
    if op == "sum":
        return f"sum_{a}"
    if op == "sum_rows":
        return f"row_sum_{a}"
    if op == "mean":
        return f"mean_{a}"
    if op == "matmul":
        return f"matmul_{a}_{b}"
    if op == "matmul_bias":
        return f"matmul_bias_{a}_{b}"
    if op == "add_bias":
        return f"biased_{a}"
    if op == "linear":
        return f"linear_{a}"
    if op == "add":
        if a == b:
            return f"double_{a}"
        return f"add_{a}_{b}"
    if op == "sub":
        return f"sub_{a}_{b}"
    if op == "mul":
        if a == b:
            return f"square_{a}"
        return f"mul_{a}_{b}"
    return f"{_sanitize_token(op)}_{producer_index}_v{vid}"


def _apply_generated_names(graph: Graph) -> Graph:
    """为没有名字的 value 自动补充可读名。"""

    graph = graph.copy()
    use_def = compute_use_def(graph)
    used_names = {value.name for value in graph.values.values() if value.name}
    resolved: Dict[int, str] = {}
    visiting: set[int] = set()

    def resolve(vid: int) -> str:
        if vid in resolved:
            return resolved[vid]

        value = graph.values[vid]
        if value.name:
            resolved[vid] = value.name
            return value.name

        if vid in visiting:
            fallback = _dedupe_name(f"v{vid}", used_names, vid)
            graph.values[vid].name = fallback
            resolved[vid] = fallback
            return fallback

        visiting.add(vid)
        if vid in graph.inputs:
            base_name = f"input_{vid}"
        elif vid in graph.params:
            base_name = f"param_{vid}"
        elif value.is_const:
            base_name = f"const_{vid}"
        else:
            producer_index = use_def.producers.get(vid)
            if producer_index is None:
                base_name = f"v{vid}"
            else:
                node = graph.nodes[producer_index]
                input_names = [_short_token(resolve(input_vid)) for input_vid in node.inputs]
                base_name = _auto_name_from_node(node, input_names, producer_index, vid)

        generated = _dedupe_name(base_name, used_names, vid)
        graph.values[vid].name = generated
        resolved[vid] = generated
        visiting.remove(vid)
        return generated

    for vid in sorted(graph.values):
        resolve(vid)

    return graph


def _format_graph_dump(graph: Graph, title: str) -> str:
    """把一整张图完整格式化到一个文件中。"""

    graph = _apply_generated_names(graph)
    validate_ssa(graph)
    stats = compute_graph_stats(graph)
    use_def = compute_use_def(graph)

    lines = [
        title,
        "=" * len(title),
        "",
        "Summary",
        _format_stats(stats),
        "",
        "IO",
        f"inputs={graph.inputs}",
        f"params={graph.params}",
        f"outputs={graph.outputs}",
        "",
        "Metadata",
        _format_attrs(graph.metadata),
        "",
        "External Map",
    ]

    if graph.external_map:
        for bwd_vid, fwd_vid in graph.external_map.items():
            value = graph.values[bwd_vid]
            lines.append(f"bwd_vid=%{bwd_vid} name={value.name!r} shape={value.shape} -> fwd_vid=%{fwd_vid}")
    else:
        lines.append("<empty>")

    lines.extend(["", "Initial Tensors"])
    if graph.initial_tensors:
        for vid in sorted(graph.initial_tensors):
            lines.append(f"%{vid}: {_format_initial_tensor(graph, vid)}")
    else:
        lines.append("<empty>")

    lines.extend(["", "Values"])
    for vid in sorted(graph.values):
        value = graph.values[vid]
        flags: List[str] = []
        if vid in graph.inputs:
            flags.append("input")
        if vid in graph.params:
            flags.append("param")
        if vid in graph.outputs:
            flags.append("output")
        if value.is_const:
            flags.append("const")
        if value.requires_grad:
            flags.append("requires_grad")
        if vid in graph.external_map:
            flags.append(f"external_from_fwd=%{graph.external_map[vid]}")

        users = use_def.users.get(vid, [])
        user_text = ", ".join(f"({site.node_index},{site.input_index})" for site in users) if users else "-"
        lines.append(
            f"%{vid:<3} name={value.name!r:<18} shape={str(value.shape):<14} flags={flags or ['-']} prod={use_def.producers.get(vid)} uses={use_def.use_counts.get(vid, 0)} last={use_def.last_use.get(vid, -1)} init={_format_initial_tensor(graph, vid)} users={user_text}"
        )

    lines.extend(["", "Nodes"])
    for index, node in enumerate(graph.nodes):
        if node.inputs:
            input_details = ", ".join(f"%{vid}:{graph.values[vid].name!r}:{graph.values[vid].shape}" for vid in node.inputs)
        else:
            input_details = "<none>"
        if node.outputs:
            output_details = ", ".join(f"%{vid}:{graph.values[vid].name!r}:{graph.values[vid].shape}" for vid in node.outputs)
        else:
            output_details = "<none>"
        lines.append(
            f"[{index:03d}] op={node.op:<14} in={node.inputs!s:<18} out={node.outputs!s:<12} attrs={_format_attrs(node.attrs)}"
        )
        lines.append(f"       in_detail={input_details}")
        lines.append(f"       out_detail={output_details}")

    return "\n".join(lines)


def _multiset_diff(before: List[str], after: List[str]) -> Tuple[List[str], List[str]]:
    """返回多重集意义上的新增和删除。"""

    before_counts: Dict[str, int] = {}
    after_counts: Dict[str, int] = {}
    for item in before:
        before_counts[item] = before_counts.get(item, 0) + 1
    for item in after:
        after_counts[item] = after_counts.get(item, 0) + 1

    added: List[str] = []
    removed: List[str] = []
    for item in sorted(set(before_counts) | set(after_counts)):
        before_count = before_counts.get(item, 0)
        after_count = after_counts.get(item, 0)
        if after_count > before_count:
            added.extend([item] * (after_count - before_count))
        elif before_count > after_count:
            removed.extend([item] * (before_count - after_count))
    return added, removed


def _format_graph_diff(before: Graph, after: Graph, before_stats: GraphStats, after_stats: GraphStats, name: str) -> str:
    """把两张图之间的差异写成一个文件。"""

    before = _apply_generated_names(before)
    after = _apply_generated_names(after)
    before_values = [f"%{vid}: name={before.values[vid].name!r} shape={before.values[vid].shape}" for vid in sorted(before.values)]
    after_values = [f"%{vid}: name={after.values[vid].name!r} shape={after.values[vid].shape}" for vid in sorted(after.values)]
    before_nodes = [f"[{idx:03d}] {node.op} in={node.inputs} out={node.outputs} attrs={_format_attrs(node.attrs)}" for idx, node in enumerate(before.nodes)]
    after_nodes = [f"[{idx:03d}] {node.op} in={node.inputs} out={node.outputs} attrs={_format_attrs(node.attrs)}" for idx, node in enumerate(after.nodes)]
    added_values, removed_values = _multiset_diff(before_values, after_values)
    added_nodes, removed_nodes = _multiset_diff(before_nodes, after_nodes)

    lines = [
        f"{name} Diff",
        "=" * (len(name) + 5),
        "",
        "Stats Delta",
        _format_stats_delta(before_stats, after_stats),
        "",
        "IO Delta",
        f"inputs: {before.inputs} -> {after.inputs}",
        f"params: {before.params} -> {after.params}",
        f"outputs: {before.outputs} -> {after.outputs}",
        f"external_map: {before.external_map} -> {after.external_map}",
        "",
        "Metadata Delta",
        f"before={_format_attrs(before.metadata)}",
        f"after={_format_attrs(after.metadata)}",
        "",
        "Values Added",
    ]
    lines.extend(added_values or ["<empty>"])
    lines.extend(["", "Values Removed"])
    lines.extend(removed_values or ["<empty>"])
    lines.extend(["", "Nodes Added"])
    lines.extend(added_nodes or ["<empty>"])
    lines.extend(["", "Nodes Removed"])
    lines.extend(removed_nodes or ["<empty>"])
    return "\n".join(lines)


def _write_stage_graph(stage_dir: Path, filename: str, graph: Graph, title: str) -> None:
    """把阶段图写成单个合并文件。"""

    _write_text(stage_dir / filename, _format_graph_dump(graph, title))


def _write_pipeline_tree(root_dir: Path, input_graph: Graph, input_title: str, final_graph: Graph, report: PipelineReport) -> None:
    """把一整条 pipeline 写成目录树。"""

    input_dir = root_dir / "00_input_graph"
    _write_stage_graph(input_dir, "graph.txt", input_graph.copy(), input_title)

    for index, snapshot in enumerate(report.snapshots, start=1):
        pass_dir = root_dir / f"{index:02d}_pass_{snapshot.name}"
        _write_text(
            pass_dir / "pass.txt",
            "\n".join(
                [
                    f"name={snapshot.name}",
                    f"changed={snapshot.changed}",
                    f"notes={_format_attrs(snapshot.notes)}",
                ]
            ),
        )
        _write_stage_graph(pass_dir, "before_graph.txt", snapshot.before_graph, f"{snapshot.name} before")
        _write_stage_graph(pass_dir, "after_graph.txt", snapshot.after_graph, f"{snapshot.name} after")
        _write_text(
            pass_dir / "diff.txt",
            _format_graph_diff(snapshot.before_graph, snapshot.after_graph, snapshot.before_stats, snapshot.after_stats, snapshot.name),
        )

    final_dir = root_dir / "99_final_graph"
    _write_stage_graph(final_dir, "graph.txt", final_graph.copy(), "final graph")
    _write_text(
        root_dir / "pipeline_summary.txt",
        "\n".join(
            [
                "Pipeline Summary",
                "================",
                "",
                f"snapshot_count={len(report.snapshots)}",
                f"pass_count={len(report.passes)}",
                "",
                "Input Stats",
                _format_stats(report.input_stats),
                "",
                "Output Stats",
                _format_stats(report.output_stats),
            ]
        ),
    )


def _format_codegen_plan(title: str, graph: Graph, calls: List[KernelCall], report: CodegenReport, preserved_values: Tuple[int, ...]) -> str:
    """把 codegen 结果写成单个计划文件。"""

    graph = _apply_generated_names(graph)
    lines = [
        title,
        "=" * len(title),
        "",
        "Summary",
        f"counts: input_nodes={report.input_node_count} emitted_calls={report.emitted_call_count} fused_calls={report.fused_call_count} temp_values={report.temp_value_count} peak_live_temps={report.peak_live_temps}",
        f"preserved_values={preserved_values}",
        "",
        "Calls",
    ]

    for index, call in enumerate(calls):
        if call.inputs:
            input_details = ", ".join(f"%{vid}:{graph.values[vid].name!r}:{graph.values[vid].shape}" for vid in call.inputs)
        else:
            input_details = "<none>"
        if call.outputs:
            output_details = ", ".join(f"%{vid}:{graph.values[vid].name!r}:{graph.values[vid].shape}" for vid in call.outputs)
        else:
            output_details = "<none>"
        lines.append(
            f"[{index:03d}] op={call.op:<12} in={call.inputs!s:<18} out={call.outputs!s:<12} shapes={call.output_shapes} temp={call.temp_output} release={call.release_inputs} fused_from={call.fused_from}"
        )
        lines.append(f"       attrs={_format_attrs(call.attrs)}")
        lines.append(f"       in_detail={input_details}")
        lines.append(f"       out_detail={output_details}")

    return "\n".join(lines)


def _format_compilation_summary(bundle: CompilationDebugBundle) -> str:
    """格式化本次编译的顶层摘要。"""

    return "\n".join(
        [
            "Compilation Debug Summary",
            "=========================",
            "",
            "Options",
            _format_attrs(bundle.compilation_options),
            "",
            "Forward Pipeline",
            _format_stats(bundle.forward_pipeline.input_stats),
            f"pass_count={len(bundle.forward_pipeline.passes)}",
            f"snapshot_count={len(bundle.forward_pipeline.snapshots)}",
            "",
            "Backward Pipeline",
            _format_stats(bundle.backward_pipeline.input_stats),
            f"pass_count={len(bundle.backward_pipeline.passes)}",
            f"snapshot_count={len(bundle.backward_pipeline.snapshots)}",
            "",
            "Codegen",
            f"forward: input_nodes={bundle.forward_codegen.input_node_count} emitted_calls={bundle.forward_codegen.emitted_call_count} fused_calls={bundle.forward_codegen.fused_call_count} temp_values={bundle.forward_codegen.temp_value_count} peak_live_temps={bundle.forward_codegen.peak_live_temps}",
            f"backward: input_nodes={bundle.backward_codegen.input_node_count} emitted_calls={bundle.backward_codegen.emitted_call_count} fused_calls={bundle.backward_codegen.fused_call_count} temp_values={bundle.backward_codegen.temp_value_count} peak_live_temps={bundle.backward_codegen.peak_live_temps}",
            f"preserved_forward_values={bundle.preserved_forward_values}",
        ]
    )


def _cleanup_previous_outputs(output_dir: Path) -> None:
    """清理上一版生成结果。"""

    for name in ["index.txt", "summary.txt", "forward_pipeline", "backward_pipeline", "codegen"]:
        path = output_dir / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def dump_compilation_debug_artifacts(output_dir: str | Path, bundle: CompilationDebugBundle) -> Path:
    """把编译各阶段的中间产物写到指定目录。"""

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    _cleanup_previous_outputs(output_root)

    forward_root = output_root / "forward_pipeline"
    backward_root = output_root / "backward_pipeline"
    codegen_root = output_root / "codegen"

    _write_text(output_root / "summary.txt", _format_compilation_summary(bundle))
    _write_pipeline_tree(
        forward_root,
        bundle.input_graph,
        "forward high-level input",
        bundle.forward_graph,
        bundle.forward_pipeline,
    )
    _write_stage_graph(
        backward_root / "00_raw_backward_from_autodiff",
        "graph.txt",
        bundle.raw_backward_graph.copy(),
        "raw backward from autodiff",
    )
    _write_pipeline_tree(
        backward_root,
        bundle.raw_backward_graph,
        "backward raw input",
        bundle.backward_graph,
        bundle.backward_pipeline,
    )
    _write_stage_graph(
        backward_root / "98_runtime_offset_graph",
        "graph.txt",
        bundle.runtime_backward_graph.copy(),
        "runtime offset backward graph",
    )

    _write_text(
        codegen_root / "forward_plan.txt",
        _format_codegen_plan(
            "forward codegen plan",
            bundle.forward_graph,
            bundle.forward_calls,
            bundle.forward_codegen,
            bundle.preserved_forward_values,
        ),
    )
    _write_text(
        codegen_root / "backward_plan.txt",
        _format_codegen_plan(
            "backward codegen plan",
            bundle.runtime_backward_graph,
            bundle.backward_calls,
            bundle.backward_codegen,
            (),
        ),
    )

    _write_text(
        output_root / "index.txt",
        "\n".join(
            [
                "debug/ layout",
                "=============",
                "",
                "summary.txt",
                "codegen/forward_plan.txt",
                "codegen/backward_plan.txt",
                "forward_pipeline/00_input_graph/graph.txt",
                "forward_pipeline/pipeline_summary.txt",
                "forward_pipeline/*/before_graph.txt | after_graph.txt | diff.txt | pass.txt",
                "forward_pipeline/99_final_graph/graph.txt",
                "backward_pipeline/00_raw_backward_from_autodiff/graph.txt",
                "backward_pipeline/00_input_graph/graph.txt",
                "backward_pipeline/pipeline_summary.txt",
                "backward_pipeline/*/before_graph.txt | after_graph.txt | diff.txt | pass.txt",
                "backward_pipeline/98_runtime_offset_graph/graph.txt",
                "backward_pipeline/99_final_graph/graph.txt",
            ]
        ),
    )

    return output_root
