# MiniGrad CUDA (Pipeline Edition)

A tiny deep learning framework (Python API + CUDA C++ core) built around a traditional compiler pipeline:

1. Parsing (Python model builds a high-level IR graph)
2. High-level IR
3. Graph Passes (SSA validation, DCE, CSE, algebraic simplification, lowering)
4. Lower (to low-level ops)
5. Schedule (attach schedule metadata)
6. Codegen (emit fused kernel call sequence + temp buffer plan)
7. Runtime execution (CUDA kernels)

It can train a small MLP on NVIDIA GPUs and is structured for future extension.

## Requirements
- NVIDIA GPU + CUDA Toolkit (nvcc)
- Python 3.8+
- `pybind11`

## Build
```bash
conda activate pt39
pip install pybind11
CUDA_ARCH=sm_89 python setup.py build_ext --inplace
```

If CUDA is not in `/usr/local/cuda`, set:
```bash
export CUDA_HOME=/path/to/cuda
```

If your GPU is Ada (e.g. RTX 40xx), set arch before build:
```bash
export CUDA_ARCH=sm_89
```

## Run example
```bash
conda activate pt39
CUDA_ARCH=sm_89 python examples/train_mlp.py
```

You should see the MSE loss decrease over epochs.

## What Changed
- Pass infrastructure now uses an explicit pipeline with reports and SSA validation.
- IR optimization now includes stronger DCE, CSE, and algebraic simplification.
- Codegen now performs `matmul + add_bias` fusion and plans temp buffer reuse.
- Runtime now supports `out` kernels, temp tensor pooling, and device-side `sum`.
