# Experiment 25: Restricted Boltzmann Machine Energy and Reconstruction
# Aim: Implement an RBM, calculate its energy function and reconstruct input samples using visible and hidden units.

import numpy as np

np.random.seed(42)
V = np.array([[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
W = np.random.normal(0, 0.1, (4, 3))
vb = np.zeros(4)
hb = np.zeros(3)
sig = lambda x: 1 / (1 + np.exp(-x))

for v in V:
    h = (sig(v @ W + hb) > 0.5).astype(int)
    rec = (sig(h @ W.T + vb) > 0.5).astype(int)
    energy = -(vb @ v + hb @ h + v @ W @ h)
    print("Input:", v, "Reconstruction:", rec, "Energy:", round(energy, 4))
