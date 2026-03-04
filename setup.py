from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import os
import sysconfig

try:
    import pybind11
except ImportError:
    print("pybind11 is required. Install with: pip install pybind11")
    raise

CUDA_HOME = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
NVCC = os.path.join(CUDA_HOME, "bin", "nvcc")
CUDA_ARCH = os.environ.get("CUDA_ARCH") or "sm_70"
CUDA_ARCH_NUM = CUDA_ARCH.replace("sm_", "")

if not os.path.exists(NVCC):
    print("nvcc not found. Set CUDA_HOME to your CUDA toolkit path.")
    raise SystemExit(1)


class BuildExt(build_ext):
    def build_extension(self, ext):
        ext_fullpath = self.get_ext_fullpath(ext.name)
        extdir = os.path.abspath(os.path.dirname(ext_fullpath))
        objects = []
        include_args = []
        for d in ext.include_dirs:
            include_args += ["-I", d]

        # Compile C++ sources via the host compiler
        for src in ext.sources:
            obj = self.compiler.compile(
                [src],
                extra_postargs=ext.extra_compile_args.get("cxx", []),
                include_dirs=ext.include_dirs,
            )[0]
            objects.append(obj)

        # Compile CUDA sources with nvcc
        os.makedirs(self.build_temp, exist_ok=True)
        cuda_sources = ["csrc/cuda_ops.cu"]
        for src in cuda_sources:
            base = os.path.splitext(os.path.basename(src))[0]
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


include_dirs = [
    pybind11.get_include(),
    os.path.join(CUDA_HOME, "include"),
]

library_dirs = [os.path.join(CUDA_HOME, "lib64")]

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
