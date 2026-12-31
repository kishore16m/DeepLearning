# Experiment 20: Probabilistic PCA and Reconstruction Analysis
# Aim: Apply PPCA, estimate noise variance and compare data reconstruction with standard PCA.

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.metrics import mean_squared_error

np.random.seed(42)
X = np.random.randn(200, 5)
X[:, 1] = 0.8 * X[:, 0] + np.random.randn(200) * 0.2
X = StandardScaler().fit_transform(X)

p = PCA(2).fit(X)
rp = p.inverse_transform(p.transform(X))
fa = FactorAnalysis(n_components=2).fit(X)
rf = fa.transform(X) @ fa.components_ + fa.mean_

print("PCA MSE:", round(mean_squared_error(X, rp), 4))
print("PPCA-style MSE:", round(mean_squared_error(X, rf), 4))
print("Noise variance:", np.round(fa.noise_variance_, 4))
