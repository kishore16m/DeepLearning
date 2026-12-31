# Experiment 6: Gradient Descent, SGD, Momentum and Adam Comparison
# Aim: Implement and compare optimisation algorithms based on convergence and learning performance.

import numpy as np

def run(method, steps=100, lr=0.1):
    x = 0.0
    velocity = 0.0
    m = 0.0
    v = 0.0
    for t in range(1, steps + 1):
        g = 2 * (x - 3)
        if method == "Momentum":
            velocity = 0.9 * velocity + g
            x -= lr * velocity
        elif method == "Adam":
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            x -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        else:
            x -= lr * g
    return x, (x - 3) ** 2

for name in ["GD", "SGD", "Momentum", "Adam"]:
    x, loss = run(name)
    print(name, "x:", round(x, 4), "loss:", round(loss, 8))
