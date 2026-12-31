# Experiment 22: Independent Component Analysis and Component Visualization
# Aim: Apply ICA to separate mixed signals and compare the results with PCA.

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import FastICA, PCA

t = np.linspace(0, 8, 1000)
S = np.c_[np.sin(2 * t), np.sign(np.sin(3 * t))]
M = np.array([[1, 0.5], [0.5, 1]])
mixed = S @ M.T

ica = FastICA(n_components=2, random_state=42)
R = ica.fit_transform(mixed)
P = PCA(n_components=2).fit_transform(mixed)

print("Mixed shape:", mixed.shape, "ICA:", R.shape, "PCA:", P.shape)
plt.plot(R[:200, 0], label="ICA component 1")
plt.plot(R[:200, 1], label="ICA component 2")
plt.legend()
plt.title("Recovered Independent Components")
plt.show()
