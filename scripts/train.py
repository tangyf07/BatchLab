"""可选。用 NumPy 从合成线条训练一个 256→32→4 的分类器，并生成 C++ 校验样本。"""
from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parents[1] / 'model'
out.mkdir(exist_ok=True)
rng = np.random.default_rng(2027)
def samples(n):
    x = np.zeros((n, 16, 16))
    y = rng.integers(0, 4, size=n)
    for i, c in enumerate(y):
        offset = rng.integers(-4, 5)
        t = np.arange(16)
        if c == 0:
            x[i, 8 + offset, :] = 1
        elif c == 1:
            x[i, :, 8 + offset] = 1
        else:
            column = (t if c == 2 else 15 - t) + offset
            keep = (column >= 0) & (column < 16)
            x[i, t[keep], column[keep]] = 1
    x = np.clip(x + rng.normal(0, .13, x.shape), 0, 1)
    return x.reshape(n, 256), y

x, y = samples(4096)
xt, yt = samples(256)
w = rng.normal(0, .09, (256, 32))
b = np.zeros(32)
v = rng.normal(0, .20, (32, 4))
c = np.zeros(4)

def forward(z):
    h = np.maximum(z @ w + b, 0)
    return h, h @ v + c

for epoch in range(16):
    for idx in rng.permutation(len(x)).reshape(-1, 64):
        h, logits = forward(x[idx])
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        grad = (prob / prob.sum(axis=1, keepdims=True) - np.eye(4)[y[idx]]) / len(idx)
        dh = (grad @ v.T) * (h > 0)
        rate = .12
        v -= rate * h.T @ grad
        c -= rate * grad.sum(axis=0)
        w -= rate * x[idx].T @ dh
        b -= rate * dh.sum(axis=0)
_, ref = forward(xt)
print('synthetic holdout accuracy', np.mean(ref.argmax(axis=1) == yt))
np.savetxt(out/'weights.txt', np.concatenate([a.ravel() for a in [w, b, v, c]]), fmt='%.9g')
np.savetxt(out/'samples.txt', np.column_stack([xt[:32], ref[:32]]), fmt='%.9g')
