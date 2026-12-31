# Experiment 23: Bayesian Network Construction and Visualization
# Aim: Construct a Bayesian network, define conditional probability distributions and visualise its structure.

import networkx as nx
import matplotlib.pyplot as plt

G = nx.DiGraph()
G.add_edges_from([
    ("Rain", "Wet Ground"),
    ("Sprinkler", "Wet Ground"),
    ("Wet Ground", "Traffic Delay")
])

print("Nodes:", list(G.nodes))
print("Edges:", list(G.edges))

nx.draw(G, with_labels=True, node_size=2200, node_color="lightblue", arrows=True, arrowsize=18)
plt.title("Bayesian Network")
plt.show()
