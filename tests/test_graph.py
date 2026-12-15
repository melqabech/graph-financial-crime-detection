import numpy as np
import pandas as pd

from src import graph_features as G
from src import metrics as MT


def toy_edges():
    # 0 -> 1 -> 2, 3 isolé
    return pd.DataFrame({"src": [0, 1], "dst": [1, 2]})


def test_two_hop_excludes_self_and_finds_path():
    A = G.adjacency(4, toy_edges())
    Au = ((A + A.T) > 0).astype(np.float32).tocsr()
    B = G.two_hop(Au).toarray()
    assert B[0, 2] == 1 and B[0, 0] == 0 and B[3].sum() == 0


def test_neighbour_aggregates_mean():
    df = pd.DataFrame({"f": [1.0, 3.0, 5.0, 7.0]})
    agg = G.neighbour_aggregates(df, toy_edges(), ["f"])
    assert agg.loc[1, "nb_in_f"] == 1.0 and agg.loc[1, "nb_out_f"] == 5.0 and agg.loc[3, "nb_in_f"] == 0.0


def test_neighbour_score_max():
    mean, mx = G.neighbour_score(toy_edges(), 4, np.array([0.9, 0.1, 0.2, 0.5], np.float32))
    assert mx[1] == np.float32(0.9) and mx[3] == 0 and abs(mean[1] - 0.55) < 1e-6


def test_precision_at_k_and_threshold():
    y = np.array([1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.1, 0.0])
    assert MT.precision_at_k(y, s, 2) == 0.5
    thr = MT.best_f1_threshold(y, s)
    assert MT.evaluate(y, s, thr)["f1"] >= 0.8
