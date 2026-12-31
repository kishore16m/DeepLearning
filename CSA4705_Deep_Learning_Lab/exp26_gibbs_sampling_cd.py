# Experiment 26: Gibbs Sampling and Contrastive Divergence Analysis
# Aim: Implement Gibbs sampling and compare CD-1, CD-k and Persistent Contrastive Divergence approaches in an RBM.

import numpy as np

np.random.seed(42)
data = np.array([[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], float)
W = np.random.normal(0, 0.1, (4, 3))
vb = np.zeros(4)
hb = np.zeros(3)
sig = lambda x: 1 / (1 + np.exp(-x))
sample = lambda p: (np.random.rand(*p.shape) < p).astype(float)
hs = lambda v: sample(sig(v @ W + hb))
vs = lambda h: sample(sig(h @ W.T + vb))

def cd(k):
    v = data.copy()
    for _ in range(k):
        v = vs(hs(v))
    return np.mean((data - v) ** 2)

for k in [1, 3, 5]:
    print("CD", k, "MSE", round(cd(k), 4))

v = np.random.randint(0, 2, (4, 4)).astype(float)
for _ in range(5):
    v = vs(hs(v))
print("Persistent-chain MSE:", round(np.mean((data - v) ** 2), 4))
