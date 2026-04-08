# MiniGrad CUDA 运行文档（由浅入深，含 Mermaid）

## 0. 快速开始（最少步骤）

1. 安装依赖并编译扩展：
```bash
conda activate pt39
pip install pybind11
export CUDA_ARCH=sm_89   # RTX 4070 SUPER
python setup.py build_ext --inplace
```

2. 运行示例：
```bash
conda activate pt39
python examples/train_mlp.py
```

你应该看到 loss 逐步下降。

---

## 1. 项目结构速览

- `minigrad/`：Python 前端 + IR/编译/运行时
- `csrc/`：CUDA/C++ 核心算子与绑定
- `examples/`：训练示例

---

## 2. 运行流程总览（Mermaid）

```mermaid
flowchart LR
    A[Python 模型代码] --> B[构建高层 IR 图]
    B --> C[SSA/Graph Passes]
    C --> D[Lower 到低层算子]
    D --> E[Schedule]
    E --> F[Codegen
融合调用 + 临时值规划]
    F --> G[Runtime 执行 CUDA Kernel]
    G --> H[得到前向输出]
    H --> I[IR 自动微分]
    I --> J[反向图 Pass/Lower/Schedule/Codegen]
    J --> K[Runtime 执行反向 Kernel]
    K --> L[梯度更新]
```

---

## 3. 训练路径（代码级）

1. 构图（只做一次）：
```python
session = GraphSession()
x_t = session.tensor_from_numpy(x)
y_t = session.tensor_from_numpy(y)
model = Sequential(
    Linear(session, in_f, hidden),
    ReLU(),
    Linear(session, hidden, out_f),
)
loss = MSELoss()(model(x_t), y_t)
```

2. 编译（只做一次）：
```python
session.compile(loss.vid)
```

如果你想把每一层编译产物都落到文件里：
```python
from minigrad import CompilationOptions

session.compile(
    loss.vid,
    options=CompilationOptions(debug_dump_dir="debug/latest_compile"),
)
```

会生成这些可读文件：
- `debug/latest_compile/forward_pipeline/*`
- `debug/latest_compile/backward_pipeline/*`
- `debug/latest_compile/codegen/forward_plan.txt`
- `debug/latest_compile/codegen/backward_plan.txt`

3. 训练循环（每轮执行）：
```python
for epoch in range(200):
    optim.zero_grad()
    loss_val = loss.backward()  # forward + backward
    optim.step()                # 参数更新
```

---

## 4. 静态图与执行时序（Mermaid）

```mermaid
sequenceDiagram
    participant U as User Code
    participant S as GraphSession
    participant C as Compiler
    participant R as Runtime

    U->>S: 构建 Tensor/Layer
    S->>S: 生成高层 IR
    U->>C: session.compile(loss)
    C->>C: Passes/Lower/Schedule
    C->>C: 生成 KernelCall 序列
    U->>R: loss.backward()
    R->>R: 执行前向 Kernel
    R->>R: 执行反向 Kernel
    R-->>U: 返回 loss
```

---

## 5. CUDA 构建说明

### 设置架构
- RTX 40 系列：`sm_89`
- 如需查询显卡型号：
```bash
nvidia-smi --query-gpu=name --format=csv,noheader
```

### 编译命令
```bash
export CUDA_ARCH=sm_89
python setup.py build_ext --inplace
```

---

## 6. 常见问题

### 6.1 loss 不变
通常是梯度未回写或参数未更新。

### 6.2 loss 为负数
通常是读取了错误的 value id。请确保读取的是编译后输出值。

---

## 7. 如何扩展（进阶）

1. 新算子：
- 在 `minigrad/tensor.py` 增加构图 op
- 在 `minigrad/passes.py` 或 `minigrad/runtime.py` 增加 lower/执行逻辑

2. 新 Pass：
- 在 `minigrad/passes.py` 注册并放进 pass pipeline

3. 新后端：
- 新增 Runtime/Codegen 层
- 保持 IR 不变

---

## 8. 最小复现命令集

```bash
pip install pybind11
export CUDA_ARCH=sm_89
python setup.py build_ext --inplace
python examples/train_mlp.py
```
