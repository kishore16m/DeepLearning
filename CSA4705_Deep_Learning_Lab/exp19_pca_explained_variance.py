# Experiment 19: PCA and Explained Variance Analysis
# Aim: Implement PCA, analyse principal components and reconstruct reduced-dimensional data.

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

X = np.array([[2, 4, 6], [3, 5, 7], [4, 7, 8], [5, 8, 10], [6, 9, 12]], float)
s = StandardScaler()
Z = s.fit_transform(X)
p = PCA(n_components=2)
R = p.fit_transform(Z)
rec = s.inverse_transform(p.inverse_transform(R))

print("Reduced:", np.round(R, 3))
print("Explained variance:", np.round(p.explained_variance_ratio_, 3))
print("Reconstructed:", np.round(rec, 2))
