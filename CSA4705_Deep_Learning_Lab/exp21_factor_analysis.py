# Experiment 21: Factor Analysis and Latent Factor Interpretation
# Aim: Identify latent factors from survey data and compare Factor Analysis with PCA.

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import FactorAnalysis, PCA

np.random.seed(42)
L = np.random.randn(200, 2)
X = np.column_stack([
    L[:, 0] + np.random.randn(200) * 0.2,
    L[:, 0] + np.random.randn(200) * 0.2,
    L[:, 1] + np.random.randn(200) * 0.2,
    L[:, 1] + np.random.randn(200) * 0.2,
    L.sum(axis=1) + np.random.randn(200) * 0.2
])
X = StandardScaler().fit_transform(X)

fa = FactorAnalysis(n_components=2).fit(X)
p = PCA(n_components=2).fit(X)

print("Factor loadings:
", np.round(fa.components_.T, 3))
print("PCA components:
", np.round(p.components_.T, 3))
print("Explained variance:", np.round(p.explained_variance_ratio_, 3))
