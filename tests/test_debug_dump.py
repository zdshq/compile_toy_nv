"""调试导出相关回归测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from minigrad.autodiff import build_backward
from minigrad.codegen import CodegenOptions, build_execution_plan
from minigrad.debug_dump import CompilationDebugBundle, dump_compilation_debug_artifacts
from minigrad.ir import Graph
from minigrad.passes import run_pass_pipeline


class DebugDumpTests(unittest.TestCase):
    """覆盖编译调试文件导出。"""

    def test_dump_writes_pipeline_and_codegen_files(self):
        """确认导出目录会包含关键阶段文件。"""

        graph = Graph()
        x = graph.new_value((4, 8), name="x")
        target = graph.new_value((4, 16), name="target")
        w = graph.new_value((8, 16), name="w", requires_grad=True)
        b = graph.new_value((16,), name="b", requires_grad=True)
        graph.inputs = [x, target]
        graph.params = [w, b]

        pred = graph.add_node("linear", [x, w, b], [(4, 16)], attrs={"m": 4, "k": 8, "n": 16})[0]
        diff = graph.add_node("sub", [pred, target], [(4, 16)])[0]
        loss = graph.add_node("mean", [diff], [(1,)], attrs={"size": 64})[0]
        graph.outputs = [loss]

        fwd, fwd_report = run_pass_pipeline(graph, capture_snapshots=True)
        raw_bwd = build_backward(fwd, fwd.outputs[0])
        bwd, bwd_report = run_pass_pipeline(raw_bwd, capture_snapshots=True)
        preserved = tuple(sorted(set(bwd.external_map.values())))
        fwd_calls, fwd_codegen = build_execution_plan(
            fwd,
            CodegenOptions(
                enable_linear_fusion=True,
                enable_buffer_reuse=True,
                preserved_values=preserved,
            ),
        )
        runtime_bwd = bwd.copy()
        bwd_calls, bwd_codegen = build_execution_plan(runtime_bwd, CodegenOptions())

        with tempfile.TemporaryDirectory() as tmpdir:
            output_root = dump_compilation_debug_artifacts(
                tmpdir,
                CompilationDebugBundle(
                    input_graph=graph,
                    forward_graph=fwd,
                    forward_pipeline=fwd_report,
                    raw_backward_graph=raw_bwd,
                    backward_graph=bwd,
                    backward_pipeline=bwd_report,
                    runtime_backward_graph=runtime_bwd,
                    forward_calls=fwd_calls,
                    forward_codegen=fwd_codegen,
                    backward_calls=bwd_calls,
                    backward_codegen=bwd_codegen,
                    preserved_forward_values=preserved,
                    compilation_options={"enable_schedule": True, "debug_dump_dir": tmpdir},
                ),
            )

            expected = [
                "index.txt",
                "summary.txt",
                "codegen/forward_plan.txt",
                "codegen/backward_plan.txt",
                "forward_pipeline/00_input_graph/graph.txt",
                "forward_pipeline/99_final_graph/graph.txt",
                "backward_pipeline/00_raw_backward_from_autodiff/graph.txt",
                "backward_pipeline/98_runtime_offset_graph/graph.txt",
            ]
            for relative in expected:
                self.assertTrue((Path(output_root) / relative).exists(), relative)

            summary = (Path(output_root) / "summary.txt").read_text(encoding="utf-8")
            self.assertIn("Compilation Debug Summary", summary)
            self.assertIn("preserved_forward_values", summary)

            forward_plan = (Path(output_root) / "codegen/forward_plan.txt").read_text(encoding="utf-8")
            self.assertIn("forward codegen plan", forward_plan)
            self.assertIn("matmul_bias", forward_plan)

            pipeline_summary = (Path(output_root) / "forward_pipeline/pipeline_summary.txt").read_text(encoding="utf-8")
            self.assertIn("snapshot_count=", pipeline_summary)
            self.assertGreater(len(fwd_report.snapshots), 0)


if __name__ == "__main__":
    unittest.main()
