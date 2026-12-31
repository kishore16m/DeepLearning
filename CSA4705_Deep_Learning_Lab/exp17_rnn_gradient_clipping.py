# Experiment 17: RNN Gradient Analysis and Gradient Clipping
# Aim: Identify exploding gradients in recurrent neural networks and apply gradient clipping to stabilise training.

import tensorflow as tf

tf.random.set_seed(42)
X = tf.random.normal((32, 50, 5))
y = tf.random.normal((32, 1))
m = tf.keras.Sequential([
    tf.keras.layers.Input((50, 5)),
    tf.keras.layers.SimpleRNN(32),
    tf.keras.layers.Dense(1)
])

with tf.GradientTape() as tape:
    pred = m(X, training=True)
    loss = tf.reduce_mean((pred - y) ** 2)

g = tape.gradient(loss, m.trainable_variables)
before = tf.linalg.global_norm(g)
clipped, _ = tf.clip_by_global_norm(g, 1.0)
after = tf.linalg.global_norm(clipped)

print("Original gradient norm:", float(before))
print("Clipped gradient norm:", float(after))
