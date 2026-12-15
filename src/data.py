"""Chargement Elliptic. Classes : 1 = illicite, 2 = licite, unknown = non étiqueté (jamais considéré licite)."""
import numpy as np
import pandas as pd

from . import config as C

LOCAL = [f"local_{i}" for i in range(1, 94)]                # 93 variables locales (hors time_step)
AGG = [f"agg_{i}" for i in range(1, 73)]                   # 72 agrégats sur les voisins (fournis par Elliptic)


def load():
    cache = C.CACHE / "elliptic.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        edges = pd.read_parquet(C.CACHE / "edges.parquet")
        return df, edges
    feats = pd.read_csv(C.RAW / "elliptic_txs_features.csv", header=None, dtype={i: (np.int64 if i < 2 else np.float32) for i in range(167)})
    feats.columns = ["txId", "time_step"] + LOCAL + AGG
    feats["time_step"] = feats["time_step"].astype(int)
    cls = pd.read_csv(C.RAW / "elliptic_txs_classes.csv", dtype={"txId": np.int64, "class": str})
    df = feats.merge(cls, on="txId", how="left")
    df["label"] = df["class"].map({"1": 1, "2": 0, "unknown": -1}).astype(int)
    df = df.drop(columns="class").reset_index(drop=True)
    df["node"] = np.arange(len(df))
    edges = pd.read_csv(C.RAW / "elliptic_txs_edgelist.csv")
    idx = pd.Series(df.node.values, index=df.txId.values)
    edges = pd.DataFrame({"src": idx.loc[edges.txId1].values, "dst": idx.loc[edges.txId2].values})
    df.to_parquet(cache)
    edges.to_parquet(C.CACHE / "edges.parquet")
    return df, edges


def masks(df):
    lab = df.label >= 0
    return {"train": (lab & df.time_step.isin(C.TRAIN_STEPS)).values,
            "valid": (lab & df.time_step.isin(C.VALID_STEPS)).values,
            "test": (lab & df.time_step.isin(C.TEST_STEPS)).values}
