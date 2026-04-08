"""编译入口：从图 IR 生成可执行对象。"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .autodiff import build_backward
from .codegen import CodegenOptions, CodegenReport, build_execution_plan
from .debug_dump import CompilationDebugBundle, dump_compilation_debug_artifacts
from .ir import Graph, Node, Value
from .passes import PipelineReport, run_pass_pipeline
from .runtime import DeviceTensor, Executable, Runtime


@dataclass
class CompilationOptions:
    """控制整条编译流程的选项。"""

    # `enable_schedule` 控制是否附加调度元数据。
    enable_schedule: bool = True
    # `enable_linear_fusion` 控制是否启用 codegen 层的线性融合。
    enable_linear_fusion: bool = True
    # `enable_buffer_reuse` 控制是否启用临时缓冲区复用。
    enable_buffer_reuse: bool = True
    # `debug_dump_dir` 控制是否把编译中间产物写入目录。
    debug_dump_dir: str | None = None


@dataclass
class CompilationReport:
    """保存前向和反向编译阶段的报告。"""

    # `forward_pipeline` 是前向 pass pipeline 的统计结果。
    forward_pipeline: PipelineReport
    # `backward_pipeline` 是反向 pass pipeline 的统计结果。
    backward_pipeline: PipelineReport
    # `forward_codegen` 是前向 codegen 的统计结果。
    forward_codegen: CodegenReport
    # `backward_codegen` 是反向 codegen 的统计结果。
    backward_codegen: CodegenReport


class CompiledGraph:
    """前向与反向都已经准备好的可执行图。"""

    def __init__(
        self,
        fwd_graph: Graph,
        bwd_graph: Graph,
        fwd_exec: Executable,
        bwd_exec: Executable,
        report: CompilationReport,
        options: CompilationOptions,
    ):
        """保存编译产物。"""

        # `self.fwd_graph` 是优化后的前向图。
        self.fwd_graph = fwd_graph
        # `self.bwd_graph` 是优化后的反向图。
        self.bwd_graph = bwd_graph
        # `self.fwd_exec` 是前向执行计划。
        self.fwd_exec = fwd_exec
        # `self.bwd_exec` 是反向执行计划。
        self.bwd_exec = bwd_exec
        # `self.report` 保存本次编译的分析报告。
        self.report = report
        # `self.options` 保存本次编译使用的配置。
        self.options = options

    def run_forward(self, runtime: Runtime):
        """执行前向图。"""

        self.fwd_exec.run(runtime)

    def run_backward(self, runtime: Runtime):
        """执行反向图。"""

        for vid, initial in self.bwd_graph.initial_tensors.items():
            if self.bwd_graph.values[vid].is_const and initial is None:
                runtime.bind(vid, DeviceTensor.from_numpy(np.array([1.0], dtype=np.float32)))
        for b_vid, f_vid in self.bwd_graph.external_map.items():
            runtime.bind(b_vid, runtime.get(f_vid))
        self.bwd_exec.run(runtime)


def _offset_graph(graph: Graph, offset: int) -> Graph:
    """把整张图的 value id 向后平移，避免前后向 id 冲突。"""

    if offset == 0:
        return graph.copy()

    # `vid_map` 把旧 value id 映射到平移后的新 id。
    vid_map = {vid: vid + offset for vid in graph.values.keys()}
    # `new` 是平移 id 后生成的新图。
    new = Graph()
    new.metadata = dict(graph.metadata)
    new.metadata["offset"] = offset

    for old_vid, value in graph.values.items():
        # `new_vid` 是当前 value 平移之后的新编号。
        new_vid = vid_map[old_vid]
        # `copied_value` 是写入新图的 value 元数据副本。
        copied_value = Value(
            vid=new_vid,
            shape=value.shape,
            name=value.name,
            is_const=value.is_const,
            requires_grad=value.requires_grad,
        )
        if old_vid in graph.initial_tensors:
            new.add_existing_value(copied_value, initial_tensor=graph.initial_tensors[old_vid])
        else:
            new.add_existing_value(copied_value)

    new.nodes = [
        Node(
            op=node.op,
            inputs=[vid_map[i] for i in node.inputs],
            outputs=[vid_map[o] for o in node.outputs],
            attrs=dict(node.attrs),
        )
        for node in graph.nodes
    ]
    new.inputs = [vid_map[v] for v in graph.inputs]
    new.outputs = [vid_map[v] for v in graph.outputs]
    new.params = [vid_map[v] for v in graph.params]
    new.external_map = {vid_map[b_vid]: f_vid for b_vid, f_vid in graph.external_map.items()}
    return new


def compile_graph(graph: Graph, options: CompilationOptions | None = None) -> CompiledGraph:
    """把高层图编译成前向/反向执行对象。"""

    # `options` 是调用方传入或自动补上的编译配置。
    options = options or CompilationOptions()
    # `capture_snapshots` 只在需要导出调试文件时开启。
    capture_snapshots = options.debug_dump_dir is not None

    # `fwd` 是经过 pass pipeline 处理后的前向图。
    fwd, fwd_pipeline = run_pass_pipeline(
        graph,
        enable_schedule=options.enable_schedule,
        capture_snapshots=capture_snapshots,
    )
    # `bwd` 是从前向图自动微分出来的反向图。
    bwd = build_backward(fwd, fwd.outputs[0])
    # `raw_bwd` 保留 autodiff 刚生成的反向图，便于调试导出。
    raw_bwd = bwd.copy()
    bwd, bwd_pipeline = run_pass_pipeline(
        bwd,
        enable_schedule=options.enable_schedule,
        capture_snapshots=capture_snapshots,
    )
    # `final_bwd` 保留反向 pipeline 结束后的未 offset 图，便于调试导出。
    final_bwd = bwd.copy()
    # `preserved_forward_values` 记录反向图回读前向中间值时必须保活的 id。
    preserved_forward_values = tuple(sorted(set(bwd.external_map.values())))
    # `fwd_calls` 和 `fwd_codegen` 分别是前向执行计划和统计报告。
    fwd_calls, fwd_codegen = build_execution_plan(
        fwd,
        CodegenOptions(
            enable_linear_fusion=options.enable_linear_fusion,
            enable_buffer_reuse=options.enable_buffer_reuse,
            preserved_values=preserved_forward_values,
        ),
    )
    # `max_fwd_vid` 是前向图使用的最大 value id。
    max_fwd_vid = max(fwd.values.keys()) if fwd.values else 0
    bwd = _offset_graph(bwd, max_fwd_vid + 1)
    # `bwd_calls` 和 `bwd_codegen` 分别是反向执行计划和统计报告。
    bwd_calls, bwd_codegen = build_execution_plan(
        bwd,
        CodegenOptions(
            enable_linear_fusion=options.enable_linear_fusion,
            enable_buffer_reuse=options.enable_buffer_reuse,
        ),
    )

    # `report` 汇总了前向与反向的编译统计。
    report = CompilationReport(
        forward_pipeline=fwd_pipeline,
        backward_pipeline=bwd_pipeline,
        forward_codegen=fwd_codegen,
        backward_codegen=bwd_codegen,
    )
    # `fwd_exec` 是前向 runtime 可直接执行的对象。
    fwd_exec = Executable(fwd, fwd_calls)
    # `bwd_exec` 是反向 runtime 可直接执行的对象。
    bwd_exec = Executable(bwd, bwd_calls)
    if options.debug_dump_dir is not None:
        dump_compilation_debug_artifacts(
            options.debug_dump_dir,
            CompilationDebugBundle(
                input_graph=graph.copy(),
                forward_graph=fwd.copy(),
                forward_pipeline=fwd_pipeline,
                raw_backward_graph=raw_bwd,
                backward_graph=final_bwd,
                backward_pipeline=bwd_pipeline,
                runtime_backward_graph=bwd.copy(),
                forward_calls=list(fwd_calls),
                forward_codegen=fwd_codegen,
                backward_calls=list(bwd_calls),
                backward_codegen=bwd_codegen,
                preserved_forward_values=preserved_forward_values,
                compilation_options=asdict(options),
            ),
        )
    return CompiledGraph(fwd, bwd, fwd_exec, bwd_exec, report, options)
