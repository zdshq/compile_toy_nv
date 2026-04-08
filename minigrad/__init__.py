"""MiniGrad 的顶层导出入口。"""

from __future__ import annotations

from importlib import import_module


# `_LAZY_EXPORTS` 记录顶层符号到实际模块位置的映射，
# 这样只有在用户真正访问某个对象时才去导入对应模块。
_LAZY_EXPORTS = {
    "Graph": (".ir", "Graph"),
    "Node": (".ir", "Node"),
    "Value": (".ir", "Value"),
    "compile_graph": (".compiler", "compile_graph"),
    "CompilationOptions": (".compiler", "CompilationOptions"),
    "CompiledGraph": (".compiler", "CompiledGraph"),
    "CompilationDebugBundle": (".debug_dump", "CompilationDebugBundle"),
    "dump_compilation_debug_artifacts": (".debug_dump", "dump_compilation_debug_artifacts"),
    "Tensor": (".tensor", "Tensor"),
    "GraphSession": (".tensor", "GraphSession"),
    "Linear": (".nn", "Linear"),
    "ReLU": (".nn", "ReLU"),
    "Sequential": (".nn", "Sequential"),
    "MSELoss": (".nn", "MSELoss"),
    "SGD": (".optim", "SGD"),
}

# `__all__` 控制 `from minigrad import *` 时可见的公开 API。
__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name):
    """按需导入顶层 API。

    Args:
        name: 用户从 `minigrad` 顶层访问的属性名。

    Returns:
        已经解析好的模块对象属性。
    """

    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    # `module_name` 是目标模块路径，`attr_name` 是模块内实际符号名。
    module_name, attr_name = _LAZY_EXPORTS[name]
    try:
        # `module` 是被延迟导入的真实 Python 模块对象。
        module = import_module(module_name, __name__)
    except ImportError as exc:
        raise ImportError(
            f"failed to import {name}; build the CUDA extension first if you need runtime features"
        ) from exc

    # `value` 是最终返回给调用方的真实对象。
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
