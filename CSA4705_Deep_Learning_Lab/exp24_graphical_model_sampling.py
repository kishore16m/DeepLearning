# Experiment 24: Graphical Model Sampling and Probabilistic Inference
# Aim: Perform exact and approximate probabilistic inference using sampling techniques and compare the results.

import numpy as np
from itertools import product

np.random.seed(42)
pa, pb = 0.3, 0.4

def pc(a, b):
    return 0.95 if a and b else (0.80 if a or b else 0.10)

joint = evidence = 0.0
for a, b, c in product([0, 1], repeat=3):
    p = (pa if a else 1 - pa) * (pb if b else 1 - pb)
    q = pc(a, b)
    p *= q if c else 1 - q
    if c:
        evidence += p
        if a:
            joint += p

exact = joint / evidence
N = 100000
A = np.random.rand(N) < pa
B = np.random.rand(N) < pb
C = np.random.rand(N) < np.array([pc(a, b) for a, b in zip(A, B)])

print("Exact P(A|C):", round(exact, 4))
print("Sampling estimate:", round(A[C].mean(), 4))
