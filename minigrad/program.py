"""执行计划层的数据结构定义。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class KernelCall:
    """描述一次即将发往 runtime 的 kernel 调用。"""

    # `op` 是本次调用的算子名字。
    op: str
    # `inputs` 保存输入 value id 列表。
    inputs: List[int]
    # `outputs` 保存输出 value id 列表。
    outputs: List[int]
    # `attrs` 保存算子附带的调度与形状属性。
    attrs: Dict[str, Any] = field(default_factory=dict)
    # `output_shapes` 保存每个输出张量的形状。
    output_shapes: List[Tuple[int, ...]] = field(default_factory=list)
    # `temp_output` 标记输出是否属于可回收临时值。
    temp_output: bool = False
    # `release_inputs` 记录本次调用结束后可以回收的输入 value id。
    release_inputs: List[int] = field(default_factory=list)
    # `fused_from` 记录这个调用来自哪些原始图节点。
    fused_from: List[int] = field(default_factory=list)
