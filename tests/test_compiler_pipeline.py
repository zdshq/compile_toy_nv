"""编译管线相关回归测试。"""

import unittest

from minigrad.codegen import build_execution_plan
from minigrad.ir import Graph, Node
from minigrad.passes import run_pass_pipeline


class CompilerPipelineTests(unittest.TestCase):
    """覆盖 pass pipeline 与 codegen 的基础行为。"""

    def test_pipeline_lowers_linear_and_mean(self):
        """确认高层 `linear` 和 `mean` 能被正确 lower。"""

        # `graph` 是本测试构造的前向图。
        graph = Graph()
        # `x`、`w`、`b` 分别是输入、权重和偏置 value。
        x = graph.new_value((4, 8), name="x")
        w = graph.new_value((8, 16), name="w")
        b = graph.new_value((16,), name="b")
        graph.inputs = [x]
        graph.params = [w, b]

        # `linear_out`、`relu_out`、`doubled`、`loss` 是测试图的中间和最终输出。
        linear_out = graph.add_node("linear", [x, w, b], [(4, 16)])[0]
        relu_out = graph.add_node("relu", [linear_out], [(4, 16)])[0]
        doubled = graph.add_node("add", [relu_out, relu_out], [(4, 16)])[0]
        loss = graph.add_node("mean", [doubled], [(1,)], attrs={"size": 64})[0]
        graph.outputs = [loss]

        # `optimized` 是 pipeline 处理后的图，`report` 是统计报告。
        optimized, report = run_pass_pipeline(graph)
        # `ops` 收集优化后节点的算子名序列。
        ops = [node.op for node in optimized.nodes]

        self.assertEqual(ops, ["matmul", "add_bias", "relu", "mul_scalar", "sum", "mul_scalar"])
        self.assertTrue(all("schedule" in node.attrs for node in optimized.nodes))
        self.assertTrue(any(pass_report.name == "ensure-ssa" for pass_report in report.passes))

    def test_cse_reuses_duplicate_expression(self):
        """确认重复表达式会被 CSE 合并。"""

        graph = Graph()
        # `a` 与 `b` 是测试图输入。
        a = graph.new_value((4,), name="a")
        b = graph.new_value((4,), name="b")
        graph.inputs = [a, b]

        # `left` 与 `right` 故意构造成相同表达式，`out` 是最终输出。
        left = graph.add_node("add", [a, b], [(4,)])[0]
        right = graph.add_node("add", [a, b], [(4,)])[0]
        out = graph.add_node("mul", [left, right], [(4,)])[0]
        graph.outputs = [out]

        # `optimized` 是执行 pipeline 之后的图。
        optimized, _ = run_pass_pipeline(graph)
        # `ops` 是优化后节点类型序列。
        ops = [node.op for node in optimized.nodes]

        self.assertEqual(ops, ["add", "mul"])
        self.assertEqual(optimized.nodes[-1].inputs[0], optimized.nodes[-1].inputs[1])

    def test_codegen_fuses_linear_pattern_and_tracks_temp_lifetime(self):
        """确认 codegen 会融合 linear 模式并统计临时值生命周期。"""

        graph = Graph()
        x = graph.new_value((4, 8), name="x")
        w = graph.new_value((8, 16), name="w")
        b = graph.new_value((16,), name="b")
        graph.inputs = [x]
        graph.params = [w, b]

        linear_out = graph.add_node("linear", [x, w, b], [(4, 16)])[0]
        relu_out = graph.add_node("relu", [linear_out], [(4, 16)])[0]
        loss = graph.add_node("mean", [relu_out], [(1,)], attrs={"size": 64})[0]
        graph.outputs = [loss]

        # `optimized` 是 pass pipeline 输出，`plan` 与 `report` 是 codegen 结果。
        optimized, _ = run_pass_pipeline(graph)
        plan, report = build_execution_plan(optimized)

        self.assertEqual(plan[0].op, "matmul_bias")
        self.assertGreaterEqual(report.fused_call_count, 1)
        self.assertGreater(report.temp_value_count, 0)
        self.assertGreaterEqual(report.peak_live_temps, 1)
        self.assertIn(plan[1].inputs[0], plan[1].release_inputs)

    def test_ssa_validation_rejects_redefinitions(self):
        """确认 SSA 校验会拒绝 value 重定义。"""

        graph = Graph()
        # `inp` 是被故意重定义的 value。
        inp = graph.new_value((4,), name="inp")
        graph.inputs = [inp]
        graph.nodes.append(Node(op="relu", inputs=[inp], outputs=[inp], attrs={}))
        graph.outputs = [inp]

        with self.assertRaises(ValueError):
            run_pass_pipeline(graph)


if __name__ == "__main__":
    unittest.main()
