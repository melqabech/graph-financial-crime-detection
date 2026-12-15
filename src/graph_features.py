"""Construction du graphe orienté G = (V, E) et variables structurelles.

Les arêtes relient des transactions d'une même période : on calcule donc les mesures par sous-graphe temporel.
Aucune étiquette n'est utilisée ici (pas de fuite de cible)."""
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config as C


def adjacency(n, edges):
    return sp.csr_matrix((np.ones(len(edges), np.float32), (edges.src.values, edges.dst.values)), shape=(n, n))


def two_hop(Au):
    B = (Au @ Au > 0).astype(np.float32).tocsr()
    B = B + Au
    B = (B > 0).astype(np.float32).tolil()
    B.setdiag(0)
    B = B.tocsr()
    B.eliminate_zeros()
    return B


def row_norm(A):
    d = np.asarray(A.sum(1)).ravel()
    d[d == 0] = 1
    return sp.diags(1 / d) @ A


def structural_features(df, edges, betweenness_k=300):
    n = len(df)
    rows = []
    for t, g in df.groupby("time_step"):
        nodes = g.node.values
        e = edges[np.isin(edges.src.values, nodes)]
        G = nx.DiGraph()
        G.add_nodes_from(nodes)
        G.add_edges_from(zip(e.src.values, e.dst.values))
        U = G.to_undirected()
        pr = nx.pagerank(G, alpha=0.85, max_iter=200)
        bc = nx.betweenness_centrality(U, k=min(betweenness_k, len(U)), seed=C.SEED)
        cl = nx.clustering(U)
        tri = nx.triangles(U)
        core = nx.core_number(U)
        comp = {}
        for c in nx.weakly_connected_components(G):
            for v in c:
                comp[v] = len(c)
        for v in nodes:
            rows.append((v, G.in_degree(v), G.out_degree(v), pr[v] * len(nodes), bc[v], cl[v], tri[v], core[v], comp[v]))
    s = pd.DataFrame(rows, columns=["node", "g_in_degree", "g_out_degree", "g_pagerank", "g_betweenness", "g_clustering",
                                    "g_triangles", "g_core", "g_component_size"]).set_index("node").loc[df.node]
    A = adjacency(n, edges)
    Au = ((A + A.T) > 0).astype(np.float32)
    s["g_degree"] = s.g_in_degree + s.g_out_degree
    s["g_2hop_size"] = np.asarray(two_hop(Au).sum(1)).ravel()
    deg = s.g_degree.values
    s["g_neigh_mean_degree"] = row_norm(Au) @ deg
    return s.reset_index(drop=True)


def neighbour_aggregates(df, edges, cols, prefix="nb"):
    """Moyenne des variables des voisins entrants, sortants, et des voisins à 2 sauts."""
    n = len(df)
    A = adjacency(n, edges)
    X = df[cols].values.astype(np.float32)
    Au = ((A + A.T) > 0).astype(np.float32)
    out = {}
    for name, M in (("in", row_norm(A.T.tocsr())), ("out", row_norm(A)), ("2hop", row_norm(two_hop(Au)))):
        Z = M @ X
        for j, c in enumerate(cols):
            out[f"{prefix}_{name}_{c}"] = Z[:, j]
    return pd.DataFrame(out)


def neighbour_score(edges, n, score):
    """Risque moyen et maximal prédit chez les voisins (empilement en deux étapes, sans étiquettes de test)."""
    A = adjacency(n, edges)
    Au = ((A + A.T) > 0).astype(np.float32).tocsr()
    mean = row_norm(Au) @ score
    mx = np.zeros(n, np.float32)
    for i in range(n):
        lo, hi = Au.indptr[i], Au.indptr[i + 1]
        if hi > lo:
            mx[i] = score[Au.indices[lo:hi]].max()
    return mean, mx
