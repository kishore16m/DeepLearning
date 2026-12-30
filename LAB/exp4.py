import numpy as np
from scipy.stats import entropy
p=np.array([.7,.2,.1]); q=np.array([.6,.3,.1])
H=entropy(p,base=2)
CE=-np.sum(p*np.log2(q))
KL=entropy(p,q,base=2)
print("Entropy:",round(H,4))
print("Cross-entropy:",round(CE,4))
print("KL divergence:",round(KL,4))
print("CE - H:",round(CE-H,4))
