"""优化器实现。"""

from . import ops
from .runtime import DeviceTensor


class SGD:
    """最简单的随机梯度下降优化器。"""

    def __init__(self, params, lr=0.01):
        """初始化优化器状态。

        Args:
            params: 需要更新的参数张量集合。
            lr: 学习率。
        """

        # `self.params` 保存当前优化器负责更新的参数。
        self.params = list(params)
        # `self.lr` 保存每一步更新使用的学习率。
        self.lr = lr

    def step(self):
        """根据参数梯度执行一次原地参数更新。"""

        for p in self.params:
            if p.grad is None:
                continue

            # `data` 是当前参数的设备端数据。
            data = p.data
            # `grad` 是当前参数的设备端梯度。
            grad = p.grad.data
            # `scaled` 是乘上学习率后的梯度指针。
            scaled = ops.mul_scalar(grad.ptr, float(self.lr), grad.size)
            # `new_ptr` 是更新后的参数数据指针。
            new_ptr = ops.sub(data.ptr, scaled, data.size)
            p.session.runtime.bind(p.vid, DeviceTensor(new_ptr, data.shape))

    def zero_grad(self):
        """清空本轮训练缓存的梯度对象。"""

        for p in self.params:
            p.grad = None
