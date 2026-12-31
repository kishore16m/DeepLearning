# Experiment 11: CNN for Image Classification
# Aim: Develop a CNN using convolution, pooling and dense layers for multi-class image classification.

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

(x, y), (xt, yt) = tf.keras.datasets.cifar10.load_data()
x = x / 255.0
xt = xt / 255.0
names = ["Airplane", "Automobile", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"]

m = Sequential([
    tf.keras.layers.Input((32, 32, 3)),
    Conv2D(32, 3, activation="relu"),
    MaxPooling2D(),
    Conv2D(64, 3, activation="relu"),
    MaxPooling2D(),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(10, activation="softmax")
])
m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
m.fit(x, y, epochs=5, batch_size=64, verbose=0)
loss, acc = m.evaluate(xt, yt, verbose=0)
pred = m.predict(xt[:1], verbose=0).argmax()

print("Predicted:", names[pred], "Actual:", names[int(yt[0, 0])], "Accuracy:", round(acc, 4))
