# Experiment 14: Unfolded RNN Architecture Visualization
# Aim: Visualise an RNN across time steps and examine hidden-state values and recurrent connections.

import numpy as np
import matplotlib.pyplot as plt

seq = [1, 2, 3, 4, 5]
Wx, Wh, b = 0.5, 0.4, 0.1
h = 0.0
states = []

for x in seq:
    h = np.tanh(Wx * x + Wh * h + b)
    states.append(h)

print("Input:", seq)
print("Hidden states:", np.round(states, 3))

plt.plot(range(1, 6), states, marker="o")
plt.xlabel("Time step")
plt.ylabel("Hidden state")
plt.title("Unfolded RNN Hidden States")
plt.grid()
plt.show()
