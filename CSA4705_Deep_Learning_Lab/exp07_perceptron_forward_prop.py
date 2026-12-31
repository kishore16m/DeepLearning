# Experiment 7: Perceptron and Forward Propagation
# Aim: Implement a perceptron, perform forward propagation and analyse linear classification limitations.

import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])
w = np.array([1.0, 1.0])
b = -1.5

for x, actual in zip(X, y):
    pred = int(x @ w + b >= 0)
    print(x, "Actual:", actual, "Predicted:", pred)
