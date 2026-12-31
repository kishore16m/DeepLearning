# Experiment 16: LSTM and RNN Performance Comparison
# Aim: Compare SimpleRNN and LSTM models for forecasting sequential data.

import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_squared_error

d = np.sin(np.arange(300) * 0.1)
X = np.array([d[i - 10:i] for i in range(10, len(d))]).reshape(-1, 10, 1)
y = d[10:]
s = int(0.8 * len(X))

for name, layer in [("SimpleRNN", tf.keras.layers.SimpleRNN), ("LSTM", tf.keras.layers.LSTM)]:
    m = tf.keras.Sequential([
        tf.keras.layers.Input((10, 1)),
        layer(32),
        tf.keras.layers.Dense(1)
    ])
    m.compile(optimizer="adam", loss="mse")
    m.fit(X[:s], y[:s], epochs=10, verbose=0)
    p = m.predict(X[s:], verbose=0).ravel()
    print(name, "MSE:", round(mean_squared_error(y[s:], p), 5))
