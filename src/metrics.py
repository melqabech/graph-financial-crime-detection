import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from . import config as C


def precision_at_k(y, s, k):
    k = min(k, len(y))
    return float(np.asarray(y)[np.argsort(-np.asarray(s))[:k]].mean())


def evaluate(y, s, thr):
    y, s = np.asarray(y), np.asarray(s)
    yh = (s >= thr).astype(int)
    out = {"precision": precision_score(y, yh, zero_division=0), "recall": recall_score(y, yh, zero_division=0),
           "f1": f1_score(y, yh, zero_division=0), "pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s)}
    for k in C.K_LIST:
        out[f"p@{k}"] = precision_at_k(y, s, k)
    return out


def best_f1_threshold(y, s):
    grid = np.unique(np.quantile(s, np.linspace(0.5, 0.999, 300)))
    f = [f1_score(y, (s >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(f))])


def by_timestep(steps, y, s, thr):
    rows = []
    for t in sorted(np.unique(steps)):
        m = steps == t
        yy, ss = y[m], s[m]
        yh = ss >= thr
        rows.append({"time_step": int(t), "n": int(m.sum()), "n_illicit": int(yy.sum()),
                     "recall": yh[yy == 1].mean() if yy.sum() else np.nan,
                     "precision": yy[yh].mean() if yh.sum() else np.nan,
                     "f1": f1_score(yy, yh.astype(int), zero_division=0),
                     "p@20": precision_at_k(yy, ss, 20)})
    return pd.DataFrame(rows)
