# Experiment 13: Sequential Dataset Preparation and RNN Prediction
# Aim: Prepare time-series sequences and develop a SimpleRNN model for sequential data prediction.

import numpy as np
import tensorflow as tf

d = np.sin(np.arange(300) * 0.1)
X = np.array([d[i - 10:i] for i in range(10, len(d))]).reshape(-1, 10, 1)
y = d[10:]
s = int(0.8 * len(X))

m = tf.keras.Sequential([
    tf.keras.layers.Input((10, 1)),
    tf.keras.layers.SimpleRNN(32),
    tf.keras.layers.Dense(1)
])
m.compile(optimizer="adam", loss="mse")
m.fit(X[:s], y[:s], epochs=10, verbose=0)
p = m.predict(X[s:s + 5], verbose=0).ravel()

print("Actual:", np.round(y[s:s + 5], 3))
print("Predicted:", np.round(p, 3))
