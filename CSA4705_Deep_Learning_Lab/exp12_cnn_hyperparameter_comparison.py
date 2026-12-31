# Experiment 12: CNN Architecture and Hyperparameter Comparison
# Aim: Compare CNN architectures, filter sizes, pooling methods, learning rates and batch sizes.

import time
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, AveragePooling2D, Flatten, Dense

(x, y), (xt, yt) = tf.keras.datasets.mnist.load_data()
x = x[..., None] / 255.0
xt = xt[..., None] / 255.0

configs = [
    ((3, 3), "max", 0.001, 32),
    ((5, 5), "max", 0.001, 64),
    ((3, 3), "average", 0.0005, 32)
]

for fs, pool, lr, batch in configs:
    pl = MaxPooling2D() if pool == "max" else AveragePooling2D()
    m = Sequential([
        tf.keras.layers.Input((28, 28, 1)),
        Conv2D(32, fs, activation="relu"),
        pl,
        Flatten(),
        Dense(64, activation="relu"),
        Dense(10, activation="softmax")
    ])
    m.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    t = time.time()
    m.fit(x, y, epochs=3, batch_size=batch, verbose=0)
    loss, acc = m.evaluate(xt, yt, verbose=0)
    print(fs, pool, lr, batch, "accuracy", round(acc, 4), "seconds", round(time.time() - t, 2))
