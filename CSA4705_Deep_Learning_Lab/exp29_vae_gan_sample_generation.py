# Experiment 29: VAE/GAN Sample Generation
# Aim: Build Variational Autoencoder and GAN models to generate synthetic images.

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

(x, _), _ = tf.keras.datasets.mnist.load_data()
x = x[:10000].astype("float32").reshape(-1, 784) / 255.0
zdim = 16

i = layers.Input((784,))
h = layers.Dense(128, activation="relu")(i)
mu = layers.Dense(zdim)(h)
lv = layers.Dense(zdim)(h)

def sampling(a):
    m, l = a
    return m + tf.exp(0.5 * l) * tf.random.normal(tf.shape(m))

z = layers.Lambda(sampling)([mu, lv])
enc = Model(i, [mu, lv, z])

zi = layers.Input((zdim,))
q = layers.Dense(128, activation="relu")(zi)
dec = Model(zi, layers.Dense(784, activation="sigmoid")(q))

class VAE(Model):
    def __init__(self):
        super().__init__()
        self.e = enc
        self.d = dec

    def train_step(self, x):
        with tf.GradientTape() as tape:
            m, l, z = self.e(x)
            rec = self.d(z)
            b = tf.reduce_mean(tf.reduce_sum(tf.keras.losses.binary_crossentropy(x, rec), axis=-1))
            kl = -0.5 * tf.reduce_mean(tf.reduce_sum(1 + l - m * m - tf.exp(l), axis=1))
            loss = b + kl
        g = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(g, self.trainable_variables))
        return {"loss": loss}

vae = VAE()
vae.compile(optimizer="adam")
vae.fit(x, epochs=3, batch_size=128, verbose=0)
print("VAE generated shape:", dec(tf.random.normal((5, zdim))).shape)

gen = tf.keras.Sequential([
    layers.Input((zdim,)),
    layers.Dense(128, activation="relu"),
    layers.Dense(784, activation="sigmoid")
])
disc = tf.keras.Sequential([
    layers.Input((784,)),
    layers.Dense(128, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])
disc.compile(optimizer="adam", loss="binary_crossentropy")
disc.trainable = False
gan = tf.keras.Sequential([gen, disc])
gan.compile(optimizer="adam", loss="binary_crossentropy")

for _ in range(3):
    idx = np.random.randint(0, len(x), 128)
    real = x[idx]
    fake = gen.predict(np.random.randn(128, zdim), verbose=0)
    disc.trainable = True
    disc.train_on_batch(np.vstack([real, fake]), np.vstack([np.ones((128, 1)), np.zeros((128, 1))]))
    disc.trainable = False
    gan.train_on_batch(np.random.randn(128, zdim), np.ones((128, 1)))

print("GAN generated shape:", gen.predict(np.random.randn(5, zdim), verbose=0).shape)
