"""生成按阶段合并的编译器调试文档到 debug/ 目录。"""

from __future__ import annotations

import os
import pprint
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple


# `REPO_ROOT` 指向仓库根目录，便于脚本从任意路径启动。
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minigrad.analysis import GraphStats, compute_graph_stats, compute_use_def, validate_ssa
from minigrad.autodiff import build_backward
from minigrad.codegen import CodegenOptions, build_execution_plan
from minigrad.ir import Graph, Node, Value
from minigrad.passes import PassContext, build_default_pass_pipeline


@dataclass
class PassSnapshot:
    """记录单个 pass 的前后快照。"""

    # `name` 是 pass 名字。
    name: str
    # `changed` 标记图是否发生变化。
    changed: bool
    # `notes` 保存 pass 补充统计。
    notes: Dict[str, object]
    # `before_stats` 是执行前统计。
    before_stats: GraphStats
    # `after_stats` 是执行后统计。
    after_stats: GraphStats
    # `before_graph` 是执行前图。
    before_graph: Graph
    # `after_graph` 是执行后图。
    after_graph: Graph


def _write_text(path: Path, content: str) -> None:
    """把文本写入目标文件。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.rstrip() + "\n", encoding="utf-8")


def _format_attrs(attrs: Dict[str, object]) -> str:
    """稳定格式化属性字典。"""

    return pprint.pformat(attrs, width=100, compact=True, sort_dicts=True)


def _run_command(args: List[str]) -> str:
    """执行外部命令并返回标准输出。"""

    try:
        return subprocess.check_output(args, cwd=REPO_ROOT, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:  # pragma: no cover
        return f"<command failed: {' '.join(args)} | {exc}>"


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

    before_counter = Counter(before)
    after_counter = Counter(after)
    added = sorted((after_counter - before_counter).elements())
    removed = sorted((before_counter - after_counter).elements())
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


def _capture_pipeline(graph: Graph, enable_schedule: bool = True) -> Tuple[Graph, List[PassSnapshot]]:
    """执行 pass pipeline 并保留快照。"""

    current = graph.copy()
    validate_ssa(current)
    ctx = PassContext()
    snapshots: List[PassSnapshot] = []

    for graph_pass in build_default_pass_pipeline(enable_schedule=enable_schedule):
        before_graph = current.copy()
        before_stats = compute_graph_stats(before_graph)
        result = graph_pass.run(current, ctx)
        current = result.graph
        if result.changed:
            ctx.analyses.invalidate_all()
        validate_ssa(current)
        after_graph = current.copy()
        after_stats = compute_graph_stats(after_graph)
        snapshots.append(
            PassSnapshot(
                name=graph_pass.name,
                changed=result.changed,
                notes=dict(result.notes),
                before_stats=before_stats,
                after_stats=after_stats,
                before_graph=before_graph,
                after_graph=after_graph,
            )
        )
    return current, snapshots


def _offset_graph(graph: Graph, offset: int) -> Graph:
    """把图中所有 value id 向后平移。"""

    if offset == 0:
        return graph.copy()

    vid_map = {vid: vid + offset for vid in graph.values}
    new = Graph()
    new.metadata = dict(graph.metadata)
    new.metadata["offset"] = offset

    for old_vid, value in graph.values.items():
        copied = Value(
            vid=vid_map[old_vid],
            shape=value.shape,
            name=value.name,
            is_const=value.is_const,
            requires_grad=value.requires_grad,
        )
        if old_vid in graph.initial_tensors:
            new.add_existing_value(copied, initial_tensor=graph.initial_tensors[old_vid])
        else:
            new.add_existing_value(copied)

    new.nodes = [
        Node(
            op=node.op,
            inputs=[vid_map[input_vid] for input_vid in node.inputs],
            outputs=[vid_map[output_vid] for output_vid in node.outputs],
            attrs=dict(node.attrs),
        )
        for node in graph.nodes
    ]
    new.inputs = [vid_map[vid] for vid in graph.inputs]
    new.outputs = [vid_map[vid] for vid in graph.outputs]
    new.params = [vid_map[vid] for vid in graph.params]
    new.external_map = {vid_map[vid]: fwd_vid for vid, fwd_vid in graph.external_map.items()}
    return new


def _build_demo_training_graph() -> Graph:
    """构建与示例训练一致的高层前向图。"""

    graph = Graph()
    graph.metadata["debug_model"] = "mlp_32_64_10_mse"
    graph.metadata["batch_size"] = 128

    x = graph.new_value((128, 32), name="x")
    target = graph.new_value((128, 10), name="target")
    w0 = graph.new_value((32, 64), name="W0", requires_grad=True)
    b0 = graph.new_value((64,), name="b0", requires_grad=True)
    w1 = graph.new_value((64, 10), name="W1", requires_grad=True)
    b1 = graph.new_value((10,), name="b1", requires_grad=True)
    graph.inputs = [x, target]
    graph.params = [w0, b0, w1, b1]

    hidden_linear = graph.add_node("linear", [x, w0, b0], [(128, 64)], attrs={"m": 128, "k": 32, "n": 64})[0]
    graph.values[hidden_linear].name = "hidden_linear"
    hidden_relu = graph.add_node("relu", [hidden_linear], [(128, 64)])[0]
    graph.values[hidden_relu].name = "hidden_relu"
    pred = graph.add_node("linear", [hidden_relu, w1, b1], [(128, 10)], attrs={"m": 128, "k": 64, "n": 10})[0]
    graph.values[pred].name = "pred"
    diff = graph.add_node("sub", [pred, target], [(128, 10)])[0]
    graph.values[diff].name = "diff"
    sq = graph.add_node("mul", [diff, diff], [(128, 10)])[0]
    graph.values[sq].name = "sq_error"
    loss = graph.add_node("mean", [sq], [(1,)], attrs={"size": 1280})[0]
    graph.values[loss].name = "loss"
    graph.outputs = [loss]
    return graph


def _write_stage_graph(stage_dir: Path, filename: str, graph: Graph, title: str) -> None:
    """把阶段图写成单个合并文件。"""

    _write_text(stage_dir / filename, _format_graph_dump(graph, title))


def _write_pipeline_tree(root_dir: Path, graph: Graph, input_title: str) -> Tuple[Graph, List[PassSnapshot]]:
    """写入一整条 pipeline。"""

    final_graph, snapshots = _capture_pipeline(graph, enable_schedule=True)
    input_dir = root_dir / "00_input_graph"
    _write_stage_graph(input_dir, "graph.txt", graph.copy(), input_title)

    for index, snapshot in enumerate(snapshots, start=1):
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
    return final_graph, snapshots


def _format_codegen_plan(title: str, graph: Graph, calls, report, preserved_values: Tuple[int, ...]) -> str:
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


def _collect_hardware_facts() -> Dict[str, str]:
    """收集当前机器硬件与工具链信息。"""

    return {
        "timestamp": datetime.now().astimezone().isoformat(),
        "python": sys.version.replace("\n", " "),
        "python_executable": sys.executable,
        "repo_root": str(REPO_ROOT),
        "git_head": _run_command(["git", "rev-parse", "--short", "HEAD"]),
        "gpu": _run_command(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,driver_version,power.limit,clocks.max.sm",
                "--format=csv,noheader",
            ]
        ),
        "nvcc_version": _run_command(["/usr/local/cuda/bin/nvcc", "--version"]),
        "cuda_home": os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda",
        "cuda_arch": os.environ.get("CUDA_ARCH") or "<unset>",
    }


def _write_environment_tree(root_dir: Path, hardware: Dict[str, str], graph: Graph) -> None:
    """写入环境与入口信息。"""

    _write_text(
        root_dir / "runtime_environment.txt",
        "\n".join(
            [
                "Runtime Environment",
                "===================",
                "",
                f"generated_at={hardware['timestamp']}",
                f"python={hardware['python']}",
                f"python_executable={hardware['python_executable']}",
                f"repo_root={hardware['repo_root']}",
                f"git_head={hardware['git_head']}",
                f"cuda_home={hardware['cuda_home']}",
                f"cuda_arch_env={hardware['cuda_arch']}",
                "",
                "GPU",
                hardware["gpu"],
                "",
                "nvcc --version",
                hardware["nvcc_version"],
                "",
                "Suggested Commands",
                "build=CUDA_ARCH=sm_89 conda run -n pt39 python setup.py build_ext --inplace",
                "tests=conda run -n pt39 python -m unittest discover -s tests -v",
                "train=CUDA_ARCH=sm_89 conda run -n pt39 python examples/train_mlp.py",
                "regenerate=CUDA_ARCH=sm_89 conda run -n pt39 python scripts/generate_debug_docs.py",
                "",
                _format_graph_dump(graph, "debug model high-level graph"),
            ]
        ),
    )


def _write_hardware_tree(root_dir: Path, hardware: Dict[str, str], forward_calls, backward_calls) -> None:
    """写入硬件调优文档。"""

    schedule_lines = []
    for call in list(forward_calls) + list(backward_calls):
        if call.op in ("matmul", "matmul_bias", "sum_rows"):
            schedule_lines.append(
                f"{call.op}: block={call.attrs.get('schedule', {}).get('block')} "
                f"tile_k={call.attrs.get('schedule', {}).get('tile_k')} attrs={_format_attrs(call.attrs)}"
            )

    _write_text(
        root_dir / "hardware_tuning.txt",
        "\n".join(
            [
                "Hardware Tuning Notes",
                "=====================",
                "",
                f"gpu={hardware['gpu']}",
                f"cuda_home={hardware['cuda_home']}",
                f"cuda_arch_env={hardware['cuda_arch']}",
                "",
                "Keep Enabled",
                "- linear_fusion",
                "- buffer_reuse",
                "- out_kernel_path",
                "",
                "Observed Schedules",
            ]
            + (schedule_lines or ["<empty>"])
            + [
                "",
                "Recommendations",
                "1. 在这台 RTX 4070 SUPER 上固定使用 CUDA_ARCH=sm_89 编译。",
                "2. matmul 目前是 16x16 shared-memory tile，下一步优先 benchmark 32x8、16x32 和 Tensor Core 路径。",
                "3. 第二层 linear 输出列数很窄，保持较小二维 block 可以减少尾部浪费。",
                "4. sum_rows / sum 还依赖 atomicAdd；更大规模时优先改为 block reduction。",
                "5. 如果 launch overhead 开始明显，继续做 relu 之后的 elementwise 融合。",
                "6. correctness 调试时临时加 CUDA_LAUNCH_BLOCKING=1，性能测试时保持 unset。",
            ]
        ),
    )


def _cleanup_previous_outputs(output_dir: Path) -> None:
    """清理上一版生成结果。"""

    for name in ["index.txt", "environment", "hardware", "forward_pipeline", "backward_pipeline", "codegen"]:
        path = output_dir / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def main() -> None:
    """生成按阶段合并的 debug 文档。"""

    output_dir = REPO_ROOT / "debug"
    output_dir.mkdir(exist_ok=True)
    _cleanup_previous_outputs(output_dir)

    graph = _build_demo_training_graph()
    forward_root = output_dir / "forward_pipeline"
    backward_root = output_dir / "backward_pipeline"
    codegen_root = output_dir / "codegen"
    environment_root = output_dir / "environment"
    hardware_root = output_dir / "hardware"

    forward_graph, forward_snapshots = _write_pipeline_tree(forward_root, graph, "forward high-level input")
    raw_backward = build_backward(forward_graph, forward_graph.outputs[0])
    _write_stage_graph(backward_root / "00_raw_backward_from_autodiff", "graph.txt", raw_backward.copy(), "raw backward from autodiff")
    backward_graph, backward_snapshots = _write_pipeline_tree(backward_root, raw_backward, "backward raw input")
    runtime_backward = _offset_graph(backward_graph, (max(forward_graph.values) if forward_graph.values else 0) + 1)
    _write_stage_graph(backward_root / "98_runtime_offset_graph", "graph.txt", runtime_backward.copy(), "runtime offset backward graph")

    preserved_forward_values = tuple(sorted(set(backward_graph.external_map.values())))
    forward_calls, forward_codegen = build_execution_plan(
        forward_graph,
        CodegenOptions(enable_linear_fusion=True, enable_buffer_reuse=True, preserved_values=preserved_forward_values),
    )
    backward_calls, backward_codegen = build_execution_plan(
        runtime_backward,
        CodegenOptions(enable_linear_fusion=True, enable_buffer_reuse=True),
    )

    _write_text(
        codegen_root / "forward_plan.txt",
        _format_codegen_plan("forward codegen plan", forward_graph, forward_calls, forward_codegen, preserved_forward_values),
    )
    _write_text(
        codegen_root / "backward_plan.txt",
        _format_codegen_plan("backward codegen plan", runtime_backward, backward_calls, backward_codegen, ()),
    )

    hardware = _collect_hardware_facts()
    _write_environment_tree(environment_root, hardware, graph)
    _write_hardware_tree(hardware_root, hardware, forward_calls, backward_calls)

    _write_text(
        output_dir / "index.txt",
        "\n".join(
            [
                "debug/ layout",
                "=============",
                "",
                "environment/runtime_environment.txt",
                "hardware/hardware_tuning.txt",
                "codegen/forward_plan.txt",
                "codegen/backward_plan.txt",
                "forward_pipeline/00_input_graph/graph.txt",
                "forward_pipeline/*/before_graph.txt | after_graph.txt | diff.txt | pass.txt",
                "backward_pipeline/00_raw_backward_from_autodiff/graph.txt",
                "backward_pipeline/*/before_graph.txt | after_graph.txt | diff.txt | pass.txt",
                "backward_pipeline/98_runtime_offset_graph/graph.txt",
                "",
                f"forward_pass_count={len(forward_snapshots)}",
                f"backward_pass_count={len(backward_snapshots)}",
                "",
                "regenerate=CUDA_ARCH=sm_89 conda run -n pt39 python scripts/generate_debug_docs.py",
            ]
        ),
    )

    for path in [
        output_dir / "index.txt",
        environment_root / "runtime_environment.txt",
        hardware_root / "hardware_tuning.txt",
        codegen_root / "forward_plan.txt",
        codegen_root / "backward_plan.txt",
    ]:
        print(path.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
