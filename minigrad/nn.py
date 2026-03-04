from .tensor import Tensor


class Linear:
    def __init__(self, session, in_features, out_features):
        scale = (2.0 / max(1, in_features)) ** 0.5
        self.W = Tensor.randn(session, (in_features, out_features), requires_grad=True, scale=scale, is_param=True, name="W")
        self.b = session.zeros((out_features,), requires_grad=True, is_param=True, name="b")

    def __call__(self, x: Tensor):
        return x.linear(self.W, self.b)

    def parameters(self):
        return [self.W, self.b]


class ReLU:
    def __call__(self, x: Tensor):
        return x.relu()

    def parameters(self):
        return []


class Sequential:
    def __init__(self, *layers):
        self.layers = list(layers)

    def __call__(self, x: Tensor):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params


class MSELoss:
    def __call__(self, pred: Tensor, target: Tensor):
        diff = pred - target
        return (diff * diff).mean()
