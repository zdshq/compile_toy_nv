"""MiniGrad CUDA 扩展的 setuptools 构建脚本。"""

import os

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

try:
    import pybind11
except ImportError:
    print("pybind11 is required. Install with: pip install pybind11")
    raise


# `CUDA_HOME` 是 CUDA Toolkit 根目录。
CUDA_HOME = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
# `NVCC` 是 nvcc 编译器可执行文件路径。
NVCC = os.path.join(CUDA_HOME, "bin", "nvcc")
# `CUDA_ARCH` 是目标 GPU 架构，比如 `sm_89`。
CUDA_ARCH = os.environ.get("CUDA_ARCH") or "sm_70"
# `CUDA_ARCH_NUM` 是去掉 `sm_` 前缀后的纯数字架构号。
CUDA_ARCH_NUM = CUDA_ARCH.replace("sm_", "")

if not os.path.exists(NVCC):
    print("nvcc not found. Set CUDA_HOME to your CUDA toolkit path.")
    raise SystemExit(1)


class BuildExt(build_ext):
    """自定义扩展构建逻辑，同时处理 C++ 和 CUDA 源文件。"""

    def build_extension(self, ext):
        """编译一个 pybind11 + CUDA 混合扩展。"""

        # `ext_fullpath` 是最终产出的动态库路径。
        ext_fullpath = self.get_ext_fullpath(ext.name)
        # `objects` 累积所有待链接的目标文件。
        objects = []
        # `include_args` 保存传给 nvcc 的 include 目录参数。
        include_args = []
        for d in ext.include_dirs:
            include_args += ["-I", d]

        # 先用宿主编译器编译 C++ 源文件。
        for src in ext.sources:
            # `obj` 是当前 C++ 源文件编译出的目标文件路径。
            obj = self.compiler.compile(
                [src],
                extra_postargs=ext.extra_compile_args.get("cxx", []),
                include_dirs=ext.include_dirs,
            )[0]
            objects.append(obj)

        # 再用 nvcc 编译 CUDA 源文件。
        os.makedirs(self.build_temp, exist_ok=True)
        # `cuda_sources` 保存需要用 nvcc 单独编译的 `.cu` 文件。
        cuda_sources = ["csrc/cuda_ops.cu"]
        for src in cuda_sources:
            # `base` 是 CUDA 文件去掉扩展名后的文件名。
            base = os.path.splitext(os.path.basename(src))[0]
            # `obj` 是 nvcc 输出的目标文件路径。
            obj = os.path.join(self.build_temp, base + ".o")
            self.spawn([
                NVCC,
                "-c",
                src,
                "-o",
                obj,
                "-O3",
                "--use_fast_math",
                f"-gencode=arch=compute_{CUDA_ARCH_NUM},code={CUDA_ARCH}",
                "-Xcompiler", "-fPIC",
            ] + include_args)
            objects.append(obj)

        self.compiler.link_shared_object(
            objects,
            ext_fullpath,
            libraries=ext.libraries,
            library_dirs=ext.library_dirs,
            runtime_library_dirs=ext.runtime_library_dirs,
            extra_postargs=ext.extra_link_args,
        )


# `include_dirs` 保存编译时需要的头文件目录。
include_dirs = [
    pybind11.get_include(),
    os.path.join(CUDA_HOME, "include"),
]

# `library_dirs` 保存 CUDA 运行时库目录。
library_dirs = [os.path.join(CUDA_HOME, "lib64")]

# `ext_modules` 描述整个 Python 扩展模块的构建方式。
ext_modules = [
    Extension(
        "minigrad._minigrad_cuda",
        sources=[
            "csrc/bindings.cpp",
        ],
        include_dirs=include_dirs,
        libraries=["cudart", "stdc++"],
        library_dirs=library_dirs,
        extra_compile_args={
            "cxx": ["-O3", "-std=c++14"],
            "nvcc": ["-O3", "--use_fast_math"],
        },
        extra_link_args=[],
        language="c++",
    )
]

setup(
    name="minigrad",
    version="0.1.0",
    packages=["minigrad"],
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExt},
)
