# Experiment 1: Vector and Matrix Operations for Deep Learning
# Aim: Perform vector operations, matrix multiplication, transpose, cosine similarity and dense-layer computation using NumPy.

import numpy as np

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
A = np.array([[1, 2], [3, 4]])
B = np.array([[2, 0], [1, 2]])
dot = a @ b
cos = dot / (np.linalg.norm(a) * np.linalg.norm(b))
W = np.array([[0.2, 0.5], [0.3, 0.1]])
x = np.array([1.0, 2.0])
bias = np.array([0.1, 0.2])

print("Addition:", a + b)
print("Dot product:", dot)
print("Matrix product:
", A @ B)
print("Transpose:
", A.T)
print("Cosine similarity:", round(cos, 4))
print("Dense output:", x @ W + bias)
