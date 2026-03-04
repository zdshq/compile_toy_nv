from . import ops
from .runtime import DeviceTensor


class SGD:
    def __init__(self, params, lr=0.01):
        self.params = list(params)
        self.lr = lr

    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            data = p.data
            grad = p.grad.data
            scaled = ops.mul_scalar(grad.ptr, float(self.lr), grad.size)
            new_ptr = ops.sub(data.ptr, scaled, data.size)
            p.session.runtime.bind(p.vid, DeviceTensor(new_ptr, data.shape))

    def zero_grad(self):
        for p in self.params:
            p.grad = None
