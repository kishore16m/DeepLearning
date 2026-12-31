# Experiment 5: Bias-Variance, Overfitting and Underfitting Analysis
# Aim: Compare polynomial models and analyse bias, variance and model complexity.

import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

np.random.seed(42)
X = np.linspace(-3, 3, 120).reshape(-1, 1)
y = X.ravel() ** 3 - 2 * X.ravel() + np.random.normal(0, 2, 120)
Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.25, random_state=42)

for degree in [1, 3, 10]:
    m = make_pipeline(PolynomialFeatures(degree), LinearRegression()).fit(Xt, yt)
    print(
        "Degree", degree,
        "Train MSE", round(mean_squared_error(yt, m.predict(Xt)), 3),
        "Test MSE", round(mean_squared_error(yv, m.predict(Xv)), 3)
    )
