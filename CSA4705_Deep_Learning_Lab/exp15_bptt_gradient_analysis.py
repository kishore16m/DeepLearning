# Experiment 15: BPTT Flow and Gradient Analysis
# Aim: Implement backpropagation through time and analyse gradient magnitudes across different sequence lengths.

import numpy as np

def analyse(n):
    W = 0.5
    h = 0.0
    states = []
    for _ in range(n):
        h = np.tanh(W + W * h)
        states.append(h)
    g = 1.0
    result = []
    for h in states[::-1]:
        g *= W * (1 - h * h)
        result.append(abs(g))
    return result[::-1]

for n in [5, 10, 20]:
    g = analyse(n)
    print("Length:", n, "Gradients:", np.round(g, 6))
