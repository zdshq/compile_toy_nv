import numpy as np
from minigrad import GraphSession, Linear, ReLU, Sequential, MSELoss, SGD


def main():
    np.random.seed(42)
    batch = 128
    in_f = 32
    hidden = 64
    out_f = 10

    # Synthetic data
    x = np.random.randn(batch, in_f).astype(np.float32)
    true_w = np.random.randn(in_f, out_f).astype(np.float32)
    y = x @ true_w + 0.05 * np.random.randn(batch, out_f).astype(np.float32)

    session = GraphSession()
    x_t = session.tensor_from_numpy(x, requires_grad=False, name="x")
    y_t = session.tensor_from_numpy(y, requires_grad=False, name="y")

    model = Sequential(
        Linear(session, in_f, hidden),
        ReLU(),
        Linear(session, hidden, out_f),
    )

    loss_fn = MSELoss()
    optim = SGD(model.parameters(), lr=0.05)

    pred = model(x_t)
    loss = loss_fn(pred, y_t)
    session.compile(loss.vid)

    for epoch in range(1000):
        optim.zero_grad()
        loss_val = loss.backward()
        optim.step()
        if epoch % 10 == 0 or epoch == 49:
            print(f"epoch {epoch:02d} loss {loss_val:.6f}")


if __name__ == "__main__":
    main()
