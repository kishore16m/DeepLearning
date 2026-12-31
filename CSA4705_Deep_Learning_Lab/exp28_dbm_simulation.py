# Experiment 28: Deep Boltzmann Machine / Convolutional Boltzmann Machine Simulation
# Aim: Simulate a multilayer energy-based architecture and analyse hidden-layer representations and reconstructed samples.

import numpy as np

np.random.seed(42)
v = np.array([[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 0]], float)
W1 = np.random.normal(0, 0.2, (4, 5))
W2 = np.random.normal(0, 0.2, (5, 3))
sig = lambda x: 1 / (1 + np.exp(-x))

h1 = sig(v @ W1)
h2 = sig(h1 @ W2)
rec = sig(h2 @ W2.T @ W1.T)

print("Visible:
", v)
print("Hidden layer 1:
", np.round(h1, 3))
print("Hidden layer 2:
", np.round(h2, 3))
print("Reconstruction:
", np.round(rec, 3))
