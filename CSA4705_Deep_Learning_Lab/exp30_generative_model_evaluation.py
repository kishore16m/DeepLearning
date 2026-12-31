# Experiment 30: Generative Model Output Comparison and Evaluation
# Aim: Compare generated samples using image quality, diversity and distribution-based evaluation metrics.

import numpy as np
from tensorflow.keras.datasets import mnist

np.random.seed(42)
(real, _), _ = mnist.load_data()
real = real[:100].astype("float32") / 255.0
A = np.clip(real + np.random.normal(0, 0.05, real.shape), 0, 1)
B = np.random.rand(*real.shape)

def evaluate(name, G):
    mse = np.mean((real - G) ** 2)
    diversity = np.mean(np.std(G.reshape(100, -1), axis=0))
    dist = np.linalg.norm(real.reshape(100, -1).mean(0) - G.reshape(100, -1).mean(0))
    print(name, "MSE", round(mse, 4), "Diversity", round(diversity, 4), "Distribution distance", round(dist, 4))

evaluate("Generated set A", A)
evaluate("Generated set B", B)
