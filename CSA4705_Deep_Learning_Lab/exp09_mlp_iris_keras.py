# Experiment 9: Multilayer Perceptron Implementation
# Aim: Develop and evaluate an MLP classifier using TensorFlow and Keras.

import tensorflow as tf
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

d = load_iris()
Xt, Xv, yt, yv = train_test_split(d.data, d.target, test_size=0.2, random_state=42)
s = StandardScaler()
Xt = s.fit_transform(Xt)
Xv = s.transform(Xv)

m = tf.keras.Sequential([
    tf.keras.layers.Input((4,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(3, activation="softmax")
])
m.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
m.fit(Xt, yt, epochs=50, verbose=0)
loss, acc = m.evaluate(Xv, yv, verbose=0)

print("Test loss:", round(loss, 4), "Accuracy:", round(acc, 4))
print("Predicted:", m.predict(Xv[:5], verbose=0).argmax(1))
