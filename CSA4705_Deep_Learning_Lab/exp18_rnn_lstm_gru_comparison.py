# Experiment 18: RNN, LSTM and GRU Hyperparameter Experimentation
# Aim: Tune recurrent architectures and compare accuracy, parameter count and training time.

import time
import numpy as np
import tensorflow as tf

np.random.seed(42)
tf.random.set_seed(42)
X = np.random.rand(1000, 10, 3).astype("float32")
y = (X.mean(axis=(1, 2)) > 0.5).astype("int32")

for name, layer in [
    ("SimpleRNN", tf.keras.layers.SimpleRNN),
    ("LSTM", tf.keras.layers.LSTM),
    ("GRU", tf.keras.layers.GRU)
]:
    m = tf.keras.Sequential([
        tf.keras.layers.Input((10, 3)),
        layer(32),
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    t = time.time()
    m.fit(X[:800], y[:800], epochs=5, verbose=0)
    loss, acc = m.evaluate(X[800:], y[800:], verbose=0)
    print(
        name, "accuracy", round(acc, 4),
        "parameters", m.count_params(),
        "seconds", round(time.time() - t, 2)
    )
