"""最小 MLP 训练示例。"""

import numpy as np

from minigrad import GraphSession, Linear, MSELoss, ReLU, SGD, Sequential


def main():
    """构图、编译并训练一个两层 MLP。"""

    np.random.seed(42)

    # `batch` 是 batch size。
    batch = 128
    # `in_f` 是输入特征维度。
    in_f = 32
    # `hidden` 是隐藏层宽度。
    hidden = 64
    # `out_f` 是输出特征维度。
    out_f = 10

    # `x` 是随机生成的输入样本。
    x = np.random.randn(batch, in_f).astype(np.float32)
    # `true_w` 是合成标签时使用的真实线性映射。
    true_w = np.random.randn(in_f, out_f).astype(np.float32)
    # `y` 是根据 `x @ true_w` 加噪声构造的目标值。
    y = x @ true_w + 0.05 * np.random.randn(batch, out_f).astype(np.float32)

    # `session` 是当前静态图构建与执行上下文。
    session = GraphSession()
    # `x_t` 与 `y_t` 是输入和标签对应的图张量。
    x_t = session.tensor_from_numpy(x, requires_grad=False, name="x")
    x_t = session.tensor_from_numpy(x, requires_grad=False, name="x")
    x_t = session.tensor_from_numpy(x, requires_grad=False, name="x")
    y_t = session.tensor_from_numpy(y, requires_grad=False, name="y")

    # `model` 是两层 MLP 模型。
    model = Sequential(
        Linear(session, in_f, hidden),
        ReLU(),
        Linear(session, hidden, out_f),
    )

    # `loss_fn` 是均方误差损失函数。
    loss_fn = MSELoss()
    # `optim` 是模型参数对应的 SGD 优化器。
    optim = SGD(model.parameters(), lr=0.05)

    # `pred` 是模型预测结果，`loss` 是最终损失张量。
    pred = model(x_t)
    loss = loss_fn(pred, y_t)
    session.compile(loss.vid)

    for epoch in range(1000):
        optim.zero_grad()
        # `loss_val` 是本轮训练完成后返回的标量 loss。
        loss_val = loss.backward()
        optim.step()
        if epoch % 10 == 0 or epoch == 49:
            print(f"epoch {epoch:02d} loss {loss_val:.6f}")


if __name__ == "__main__":
    main()
