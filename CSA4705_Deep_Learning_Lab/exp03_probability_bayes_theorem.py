# Experiment 3: Probability Distributions and Bayes' Theorem
# Aim: Generate probability distributions, apply Bayes' theorem and verify results through simulation.

import numpy as np

np.random.seed(42)
samples = np.random.normal(50, 10, 1000)
prior, sensitivity, false_positive = 0.01, 0.95, 0.05
posterior = sensitivity * prior / (sensitivity * prior + false_positive * (1 - prior))

N = 200000
disease = np.random.rand(N) < prior
positive = np.where(
    disease,
    np.random.rand(N) < sensitivity,
    np.random.rand(N) < false_positive
)

print("Sample mean:", round(samples.mean(), 2))
print("Sample SD:", round(samples.std(), 2))
print("Bayes posterior:", round(posterior, 4))
print("Simulated posterior:", round(disease[positive].mean(), 4))
