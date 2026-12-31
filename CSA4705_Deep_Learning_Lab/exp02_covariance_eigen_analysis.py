# Experiment 2: Covariance, Eigenvalues and Eigenvectors Analysis
# Aim: Compute covariance and correlation matrices, eigenvalues, eigenvectors and explained variance.

import numpy as np

X = np.array([[2, 4, 6], [3, 5, 7], [4, 7, 8], [5, 8, 10], [6, 9, 12]], float)
cov = np.cov(X, rowvar=False)
corr = np.corrcoef(X, rowvar=False)
val, vec = np.linalg.eigh(cov)
idx = np.argsort(val)[::-1]
val = val[idx]
vec = vec[:, idx]

print("Covariance:
", np.round(cov, 3))
print("Correlation:
", np.round(corr, 3))
print("Eigenvalues:", np.round(val, 3))
print("Eigenvectors:
", np.round(vec, 3))
print("Explained variance:", np.round(val / val.sum(), 3))
