import random

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.stats import pearsonr

# ------------------------------
# Parameters
# ------------------------------
N = 100  # number of agents
M = 3  # number of opinions
avg_deg = 6  # initial average degree
eps = 0.3  # confidence bound: agree iff |x_i - x_j| < eps
mu = 0.2  # compromise strength
p_newfriendship = 0.0  # probability of connecting with someone random
p_losefriendship_agree = 0.0  # probability of losing friendship with agreement
p_losefriendship_disagree = 0.9  # probability of losing friendship with disagreement
rewire = True  # Whether a new friendship is formed with an agreeable person after one is lost with a disagreable one
# steps = 5000  # number of update events
steps = 10000  # number of update events
vis_step = 20000  # interval between visualizations
seed = 0
initialize_extremes = False
extremes_fraction = 0.2
zealots_fraction = 0.0  # random zealots

# NOTE: I am now getting highly correlated polarization between opinions even if I don't initialize extremes!
#       The key was to allow for rewiring to people they agree with! This is the motor of polarization if no extremes exist at the start.
#       If extremes (for same individuals accross opinions) do exist at the start, than this biased rewiring is not necessary to create polarization.
#       Notice the correlation plots: the correlations between opinions start small but grow to large values! I think this is because: if I know your
#       opinion about topic 0, I know your cluster, and if I know your cluster, I know your opinion about 1 and 2.
#       Thus, even though the breaking of a friendship/connection happened because of only one topic, this leads to a clustering phenomenon that manes
#       the opinions correlate between themselves, basically because we cannot have different connections for different topics: they all share the same edges
#       and this ultimately creates the correlation/dependence between topics.


# ------------------------------
# Special parameter sets
# ------------------------------
#
# 2 clusters, showing hightly correlated opinions and polarization accross opinions!
#
# N = 100  # number of agents
# M = 3  # number of opinions
# avg_deg = 6  # initial average degree
# eps = 0.3  # confidence bound: agree iff |x_i - x_j| < eps
# mu = 0.2  # compromise strength
# p_newfriendship = 0.0  # probability of connecting with someone random
# p_losefriendship_agree = 0.0  # probability of losing friendship with agreement
# p_losefriendship_disagree = 0.9  # probability of losing friendship with disagreement
# rewire = True  # Whether a new friendship is formed with an agreeable person after one is lost with a disagreable one
# steps = 10000  # number of update events
# vis_step = 20000  # interval between visualizations
# seed = 0
# initialize_extremes = False
# extremes_fraction = 0.2
# zealots_fraction = 0.0  # random zealots
#
#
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

opinions = {i: np.random.rand(M) for i in G.nodes()}
zealots_idxs = list(range(int(zealots_fraction * N)))

if initialize_extremes:
    m = int(N * extremes_fraction)
    for i in range(m):
        opinions[i] = np.zeros(M)
    for i in range(m, m * 2):
        opinions[i] = np.ones(M)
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


def add_random_agreeable_friend(G, i):
    candidates = [
        w
        for w in G.nodes()
        if w != i and not G.has_edge(i, w) and np.max(np.abs(opinions[w] - xi)) < eps
    ]
    if not candidates:
        return
    w = random.choice(candidates)
    G.add_edge(i, w)


def opinion_corrs(opinions, plot=True):

    opinions_lsts = []
    for m in range(M):
        opinions_lsts += [np.array([v[m] for v in opinions.values()])]

    rs = dict()
    ps = dict()
    for i in range(M):
        for j in range(i + 1, M):
            r, p = pearsonr(opinions_lsts[i], opinions_lsts[j])
            print(i, j, "r =", r, "p =", p)
            rs[(i, j)] = r
            ps[(i, j)] = p
            if plot:
                plt.scatter(opinions_lsts[i], opinions_lsts[j])
                plt.title(f"Opinion {i} (hor) vs {j} (vert)")
                plt.show()
    return rs, ps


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
    if i not in zealots_idxs:  # Zealots don't compromise
        opinions[i] = xi + mu * (xj - xi)
    if j not in zealots_idxs:
        opinions[j] = xj + mu * (xi - xj)


# ------------------------------
# Visualization
# ------------------------------
def visualize(G, opinions, layout=nx.circular_layout, selected=None, title=""):
    """opinions must be one-dim."""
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
    plt.title(f"Adaptive Continuous-Opinion Model (eps={eps})" + " " + title)
    plt.axis("off")
    plt.show()


# ------------------------------
# Dynamics
# ------------------------------


opinion_corrs(opinions)

rs0, ps0 = opinion_corrs(opinions, plot=False)
rs_history = {k: [r] for k, r in rs0.items()}
ps_history = {k: [p] for k, p in ps0.items()}
for t in range(steps + 1):
    print("Isolates:", len(list(nx.isolates(G))))

    edge = pick_random_edge(G)
    if edge is None:
        break

    i, j = edge
    xi, xj = opinions[i], opinions[j]
    # dist = np.linalg.norm(xi - xj)
    dist = np.max(np.abs(xi - xj))

    print(dist)
    if t % vis_step == 0:
        for m in range(M):
            visualize(
                G,
                {k: v[m] for k, v in opinions.items()},
                selected=[i, j],
                title=f"Opinion {m}, Iteration {t}",
            )

    if random.random() < p_newfriendship:  # Add random friend to one of the nodes
        print("Add random friend!")
        # choose actor arbitrarily
        actor = i if random.random() < 0.5 else j
        add_random_friend(G, actor)

    if dist < eps:  # they agree
        print("Agree")
        if random.random() < p_losefriendship_agree:
            print("Lose friend!")
            # still can lose friendship
            G.remove_edge(i, j)
        else:
            print("Compromise")
            compromise(opinions, i, j, mu)
    else:  # disagree
        print("Disagree")
        if random.random() < p_losefriendship_disagree:
            print("Lose friend!")
            G.remove_edge(i, j)
            if rewire:
                print("rewire")
                add_random_agreeable_friend(G, i)
        else:
            print("Compromise")
            compromise(opinions, i, j, mu)

    rs, ps = opinion_corrs(opinions, plot=False)
    for i in range(M):
        for j in range(i + 1, M):  # for each pair of opinions
            rs_history[(i, j)].append(rs[(i, j)])
            ps_history[(i, j)].append(ps[(i, j)])

for m in range(M):
    opinions_m = {k: v[m] for k, v in opinions.items()}
    visualize(G, opinions_m, layout=nx.spring_layout, title=f"Opinion {m}")
    plt.hist(opinions_m.values())
    plt.title(f"Opinion {m}")
plt.show()

for i in range(M):
    for j in range(i + 1, M):  # for each pair of opinions
        plt.plot(rs_history[(i, j)])
        plt.title(f"rs for opinions {i} and {j}.")
        plt.grid(True)
        plt.show()
        plt.plot(ps_history[(i, j)])
        plt.title(f"ps for opinions {i} and {j}.")
        plt.grid(True)
        plt.show()

# for m in range(len(opinions_lst)):
#     opinions_lst[m]
#     plt.scatter(opinions_m)
#     plt.hist(opinions_m.values())
#     plt.title(f"Opinion {m}")
# plt.show()


opinion_corrs(opinions)
