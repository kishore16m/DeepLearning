# Experiment 27: Deep Belief Network Representation Learning
# Aim: Build a DBN using stacked RBMs and compare pretrained and randomly initialised networks.

from sklearn.datasets import load_digits
from sklearn.preprocessing import MinMaxScaler
from sklearn.neural_network import BernoulliRBM
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

d = load_digits()
X = MinMaxScaler().fit_transform(d.data)
y = d.target
Xt, Xv, yt, yv = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

r1 = BernoulliRBM(n_components=64, n_iter=10, random_state=42)
r2 = BernoulliRBM(n_components=32, n_iter=10, random_state=42)
h = r2.fit_transform(r1.fit_transform(Xt))
hv = r2.transform(r1.transform(Xv))

a = LogisticRegression(max_iter=1000).fit(h, yt)
b = LogisticRegression(max_iter=1000).fit(Xt, yt)

print("Stacked RBM accuracy:", accuracy_score(yv, a.predict(hv)))
print("Baseline accuracy:", accuracy_score(yv, b.predict(Xv)))
