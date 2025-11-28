import random

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# ------------------------------
# Parameters
# ------------------------------
N = 100  # number of agents
avg_deg = 6  # initial average degree
eps = 0.2  # confidence bound: agree iff |x_i - x_j| < eps
mu = 0.2  # compromise strength
p_newfriendship = 0.05  # probability of connecting with someone random
p_losefriendship_agree = 0.01  # probability of losing friendship with agreement
p_losefriendship_disagree = 0.95  # probability of losing friendship with disagreement
# steps = 5000  # number of update events
steps = 10000  # number of update events
vis_step = 10000  # interval between visualizations
seed = 0
initialize_extremes = True
extremes_fraction = 0.2


# ------------------------------
# Special parameter sets
# ------------------------------
# For simple small case and visualization of polarization
# N = 5  # number of agents
# avg_deg = 6  # initial average degree
# eps = 0.3  # confidence bound: agree iff |x_i - x_j| < eps
# mu = 0.4  # compromise strength
# p_newfriendship = 0.01  # probability of connecting with someone random
# p_losefriendship_agree = 0.01  # probability of losing friendship with agreement
# p_losefriendship_disagree = 0.9  # probability of losing friendship with disagreement
# steps = 20  # number of update events
# vis_step = 1  # interval between visualizations
# seed = 0

# 2 Clusters case with quite a few agents
# N = 50  # number of agents
# avg_deg = 6  # initial average degree
# eps = 0.2  # confidence bound: agree iff |x_i - x_j| < eps
# mu = 0.4  # compromise strength
# p_newfriendship = 0.1  # probability of connecting with someone random
# p_losefriendship_agree = 0.01  # probability of losing friendship with agreement
# p_losefriendship_disagree = 0.99  # probability of losing friendship with disagreement
# # steps = 5000  # number of update events
# steps = 10000  # number of update events
# vis_step = 10000  # interval between visualizations
# seed = 0


random.seed(seed)
np.random.seed(seed)

# ------------------------------
# Initialize graph + continuous opinions
# ------------------------------
p_edge = avg_deg / (N - 1)
G = nx.erdos_renyi_graph(N, p_edge, seed=seed)

opinions = {i: random.random() for i in G.nodes()}  # x_i in [0,1]

if initialize_extremes:
    m = int(N * extremes_fraction)
    for i in range(m):
        opinions[i] = 0.0
    for i in range(m, m * 2):
        opinions[i] = 1.0
nx.set_node_attributes(G, opinions, "opinion")

# ------------------------------
# Helper functions
# ------------------------------
def pick_random_edge(G):
    edges = list(G.edges())
    return random.choice(edges) if edges else None


def add_random_friend(G, i):
    candidates = [w for w in G.nodes() if w != i and not G.has_edge(i, w)]
    if not candidates:
        return
    w = random.choice(candidates)
    G.add_edge(i, w)


# def rewire(G, i, j, opinions):
#     """
#     i rewires away from j.
#     Find w such that w != i, not already adjacent, and |x_i - x_w| < eps (homophily).
#     If none exist, do nothing.
#     """
#     xi = opinions[i]
#     candidates = [
#         w
#         for w in G.nodes()
#         if w != i and not G.has_edge(i, w) and abs(opinions[w] - xi) < eps
#     ]
#     if not candidates:
#         return
#     w = random.choice(candidates)
#     if G.has_edge(i, j):
#         G.remove_edge(i, j)
#     G.add_edge(i, w)


def compromise(opinions, i, j, mu):
    """
    Deffuant compromise:
        x_i <- x_i + mu (x_j - x_i)
        x_j <- x_j + mu (x_i_old - x_j)
    """
    xi, xj = opinions[i], opinions[j]
    opinions[i] = xi + mu * (xj - xi)
    opinions[j] = xj + mu * (xi - xj)


# ------------------------------
# Visualization
# ------------------------------
def visualize(G, opinions, layout=nx.circular_layout, selected=None):
    fig, ax = plt.subplots(figsize=(12, 10))
    # plt.figure(figsize=(12, 10))
    pos = layout(G)

    # colors
    # cmap = plt.cm.viridis  # or any cmap
    cmap = plt.cm.summer

    vals = np.array([opinions[i] for i in G.nodes()])
    # x = (vals - vals.min()) / (vals.max() - vals.min() + 1e-9)

    # map into bright region of colormap
    # bright_x = 0.4 + 0.7 * x  # uses only the 40%–100% range → always bright
    # colors = cmap(bright_x)

    # final_values = [opinions[i] for i in G.nodes()]  # continuous in [0,1]
    # degrees = np.array([G.degree(i) for i in G.nodes()])
    # sizes = 130 * (degrees / (degrees.mean() + 1e-9))

    # labels = {i: f"{opinions[i]:.2f}" for i in G.nodes()}
    labels = {i: f"{val:.2f}" for i, val in enumerate(vals)}

    vmin = 0
    vmax = 1

    nx.draw_networkx_edges(G, pos, alpha=0.3, ax=ax)
    nx.draw_networkx_labels(
        G, pos, labels=labels, font_color="black", font_size=7, ax=ax
    )
    sc = nx.draw_networkx_nodes(
        # G, pos, node_color=final_values, node_size=sizes, cmap="viridis"
        G,
        pos,
        # node_color=final_values,
        node_color=vals,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        ax=ax,
    )

    # red circles around selected nodes
    if selected:
        nx.draw_networkx_nodes(
            G,
            pos,
            nodelist=selected,
            node_size=420,  # slightly bigger
            node_color="none",  # transparent fill
            edgecolors="red",  # red border
            linewidths=2,
            ax=ax,
        )

    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    sm = plt.cm.ScalarMappable(cmap=cmap)
    sm.set_array([])
    plt.colorbar(sm, ax=ax)
    # plt.colorbar(sc, label="Opinion (continuous in [0,1])")
    plt.title(f"Adaptive Continuous-Opinion Model (eps={eps})")
    plt.axis("off")
    plt.show()


# ------------------------------
# Dynamics
# ------------------------------

# individuals = G.nodes()

for t in range(steps + 1):

    edge = pick_random_edge(G)
    if edge is None:
        break

    i, j = edge
    xi, xj = opinions[i], opinions[j]
    dist = abs(xi - xj)

    if t % vis_step == 0:
        visualize(G, opinions, selected=[i, j])

    if random.random() < p_newfriendship:  # Add random friend to one of the nodes
        print("Add random friend!")
        # choose actor arbitrarily
        actor = i if random.random() < 0.5 else j
        add_random_friend(G, actor)

    if dist < eps:  # they agree
        if random.random() < p_losefriendship_agree:
            print("Lose friend!")
            # still can lose friendship
            G.remove_edge(i, j)
        else:
            compromise(opinions, i, j, mu)
    else:  # disagree
        if random.random() < p_losefriendship_disagree:
            print("Lose friend!")
            G.remove_edge(i, j)
        else:
            compromise(opinions, i, j, mu)

visualize(G, opinions, layout=nx.spring_layout)

plt.hist(opinions.values())
plt.show()
