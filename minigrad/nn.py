"""高层神经网络模块。"""

from .tensor import Tensor


class Linear:
    """全连接层。"""

    def __init__(self, session, in_features, out_features):
        """创建线性层参数。

        Args:
            session: 当前图会话。
            in_features: 输入特征维度。
            out_features: 输出特征维度。
        """

        # `scale` 是权重初始化时使用的标准差缩放因子。
        scale = (2.0 / max(1, in_features)) ** 0.5
        # `self.W` 保存线性层权重矩阵。
        self.W = Tensor.randn(session, (in_features, out_features), requires_grad=True, scale=scale, is_param=True, name="W")
        # `self.b` 保存线性层偏置向量。
        self.b = session.zeros((out_features,), requires_grad=True, is_param=True, name="b")

    def __call__(self, x: Tensor):
        """把输入张量映射到线性层输出。"""

        return x.linear(self.W, self.b)

    def parameters(self):
        """返回当前层包含的全部可训练参数。"""

        return [self.W, self.b]


class ReLU:
    """ReLU 激活层。"""

    def __call__(self, x: Tensor):
        """对输入张量应用 ReLU。"""

        return x.relu()

    def parameters(self):
        """ReLU 层没有可训练参数。"""

        return []


class Sequential:
    """按顺序串联多个子层的容器。"""

    def __init__(self, *layers):
        """保存顺序执行的层列表。"""

        # `self.layers` 保存顺序模型中的所有层。
        self.layers = list(layers)

    def __call__(self, x: Tensor):
        """按顺序把输入穿过所有子层。"""

        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        """收集所有子层的参数。"""

        # `params` 用于累积整个顺序容器里的参数列表。
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params


class MSELoss:
    """均方误差损失。"""

    def __call__(self, pred: Tensor, target: Tensor):
        """计算预测值与目标值的均方误差。"""

        # `diff` 是预测值与目标值之间的差。
        diff = pred - target
        return (diff * diff).mean()
