# Experiment 10: L2, Dropout and Early Stopping Comparison
# Aim: Apply L2 regularisation, dropout and early stopping to reduce overfitting and compare model performance.

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping

(x, y), (xt, yt) = tf.keras.datasets.mnist.load_data()
x = x / 255.0
xt = xt / 255.0

def build(reg=False):
    m = Sequential([Flatten(input_shape=(28, 28))])
    m.add(Dense(256, activation="relu", kernel_regularizer=l2(0.001) if reg else None))
    if reg:
        m.add(Dropout(0.3))
    m.add(Dense(128, activation="relu"))
    m.add(Dense(10, activation="softmax"))
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

a = build()
b = build(True)
a.fit(x, y, epochs=10, validation_split=0.2, verbose=0)
b.fit(
    x, y, epochs=10, validation_split=0.2,
    callbacks=[EarlyStopping(patience=3, restore_best_weights=True)],
    verbose=0
)

print("Baseline:", a.evaluate(xt, yt, verbose=0))
print("Regularised:", b.evaluate(xt, yt, verbose=0))
