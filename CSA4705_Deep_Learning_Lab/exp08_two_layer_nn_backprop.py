# Experiment 8: Two-Layer Neural Network with Backpropagation
# Aim: Build a two-layer neural network from scratch and implement forward and backward propagation using NumPy.

import numpy as np

np.random.seed(42)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
y = np.array([[0], [1], [1], [0]], float)
sig = lambda z: 1 / (1 + np.exp(-z))

W1 = np.random.randn(2, 4)
b1 = np.zeros((1, 4))
W2 = np.random.randn(4, 1)
b2 = np.zeros((1, 1))
lr = 0.5

for _ in range(10000):
    h = sig(X @ W1 + b1)
    o = sig(h @ W2 + b2)
    e = o - y
    dW2 = h.T @ e / 4
    db2 = e.mean(0, keepdims=True)
    dh = (e @ W2.T) * h * (1 - h)
    dW1 = X.T @ dh / 4
    db1 = dh.mean(0, keepdims=True)
    W2 -= lr * dW2
    b2 -= lr * db2
    W1 -= lr * dW1
    b1 -= lr * db1

print("Predictions:", np.round(o.ravel(), 2))
print("Classes:", (o >= 0.5).astype(int).ravel())
