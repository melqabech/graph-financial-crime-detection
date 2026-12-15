"""Pipeline Graph & Temporal Analytics sur Elliptic.

Usage : python run_pipeline.py [--fast]
Données : data/raw/elliptic_bitcoin_dataset/ (zip Kaggle « ellipticco/elliptic-data-set »).
"""
import argparse
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import shap
import torch
from lightgbm import LGBMClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import config as C
from src import data as D
from src import gnn as G
from src import graph_features as GF
from src import metrics as MT

warnings.filterwarnings("ignore")
PAL = ["#2a6f97", "#e07a5f", "#3d405b", "#81b29a", "#f2cc8f", "#9c6644", "#6d597a", "#b56576", "#577590", "#43aa8b"]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 9.5, "axes.titleweight": "bold", "axes.prop_cycle": matplotlib.cycler(color=PAL)})
T0 = time.time()
R = {}


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG / name, bbox_inches="tight")
    plt.close(fig)


def tab(df, name):
    df.to_csv(C.TAB / f"{name}.csv", index=False)
    return df


def tabular_models(pos_rate):
    spw = (1 - pos_rate) / pos_rate
    return {
        "logistique": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")),
        "random_forest": RandomForestClassifier(n_estimators=500, max_features=50, n_jobs=4, random_state=C.SEED),
        "xgboost": XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.5,
                                 scale_pos_weight=spw ** 0.5, eval_metric="aucpr", n_jobs=4, random_state=C.SEED),
        "lightgbm": LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.5, scale_pos_weight=spw ** 0.5, verbose=-1, random_state=C.SEED, n_jobs=4),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier((128, 64), alpha=1e-3, early_stopping=True, max_iter=300, random_state=C.SEED)),
    }


def fit_eval(name, fset, model, X, y, steps, m, refit=True):
    """Entraîne sur 1-29, choisit le seuil (F1) sur 30-34, puis ré-entraîne sur 1-34 et évalue sur 35-49."""
    mtr, mva, mte = m["train"], m["valid"], m["test"]
    model.fit(X[mtr], y[mtr])
    s_va = model.predict_proba(X[mva])[:, 1]
    thr = MT.best_f1_threshold(y[mva], s_va)
    ev_va = MT.evaluate(y[mva], s_va, thr)
    if refit:
        mfull = mtr | mva
        model.fit(X[mfull], y[mfull])
    s_all = model.predict_proba(X)[:, 1]
    ev_te = MT.evaluate(y[mte], s_all[mte], thr)
    ev_te05 = MT.evaluate(y[mte], s_all[mte], 0.5)
    row = {"model": name, "features": fset, "n_features": X.shape[1], "threshold": thr,
           **{f"valid_{k}": v for k, v in ev_va.items()}, **{f"test_{k}": v for k, v in ev_te.items()}, "test_f1_at_0.5": ev_te05["f1"]}
    log(f"{fset:>28s} | {name:<14s} PR-AUC valid {ev_va['pr_auc']:.3f} | test F1 {ev_te['f1']:.3f} PR-AUC {ev_te['pr_auc']:.3f}")
    return row, s_all, model


def main(fast):
    df, edges = D.load()
    n = len(df)
    y = df.label.values
    steps = df.time_step.values
    m = D.masks(df)
    R["data"] = {"n_nodes": n, "n_edges": len(edges), "n_illicit": int((y == 1).sum()), "n_licit": int((y == 0).sum()),
                 "n_unknown": int((y == -1).sum()), "n_steps": int(steps.max()),
                 "split": {k: {"n": int(v.sum()), "illicit_rate": float(y[v].mean())} for k, v in m.items()}}
    log(f"Données : {R['data']}")

    # ---------------- Phase 1 : exploration du graphe ----------------
    per = df.groupby(["time_step", "label"]).size().unstack(fill_value=0).rename(columns={-1: "inconnu", 0: "licite", 1: "illicite"})
    e_step = pd.Series(steps[edges.src.values]).value_counts().sort_index()
    per["edges"] = e_step.reindex(per.index).values
    per["illicit_share_labelled"] = per["illicite"] / (per["illicite"] + per["licite"])
    tab(per.reset_index(), "eda_per_timestep")
    A = GF.adjacency(n, edges)
    indeg, outdeg = np.asarray(A.sum(0)).ravel(), np.asarray(A.sum(1)).ravel()
    lab_src, lab_dst = y[edges.src.values], y[edges.dst.values]
    pairs = pd.crosstab(pd.Series(lab_src, name="source").map({-1: "inconnu", 0: "licite", 1: "illicite"}),
                        pd.Series(lab_dst, name="destination").map({-1: "inconnu", 0: "licite", 1: "illicite"}))
    tab(pairs.reset_index(), "eda_edge_label_pairs")
    Au = ((A + A.T) > 0).astype(np.float32).tocsr()
    hom = []
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        nb_lab = []
        for i in idx:
            nb = Au.indices[Au.indptr[i]:Au.indptr[i + 1]]
            ln = y[nb][y[nb] >= 0]
            if len(ln):
                nb_lab.append(ln.mean())
        hom.append({"class": "illicite" if cls else "licite", "n_with_labelled_neighbour": len(nb_lab), "mean_share_illicit_neighbours": float(np.mean(nb_lab))})
    hom = tab(pd.DataFrame(hom), "eda_homophily")
    Gall = nx.Graph()
    Gall.add_nodes_from(range(n))
    Gall.add_edges_from(zip(edges.src.values, edges.dst.values))
    comps = [len(c) for c in nx.connected_components(Gall)]
    R["graph"] = {"mean_in_degree": float(indeg.mean()), "max_in_degree": int(indeg.max()), "max_out_degree": int(outdeg.max()),
                  "n_components": len(comps), "largest_component": int(max(comps)), "median_component": float(np.median(comps)),
                  "isolated_share": float((indeg + outdeg == 0).mean()), "homophily": hom.to_dict("records"),
                  "edges_cross_timestep": int((steps[edges.src.values] != steps[edges.dst.values]).sum())}
    log(f"Graphe : {R['graph']}")
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
    ax[0].bar(per.index, per["licite"], label="licite", color=PAL[0])
    ax[0].bar(per.index, per["illicite"], bottom=per["licite"], label="illicite", color=PAL[1])
    ax[0].axvspan(34.5, 49.5, color="grey", alpha=0.12, label="test (35-49)")
    ax[0].axvline(43, color="k", ls=":", lw=1)
    ax[0].text(43.3, ax[0].get_ylim()[1] * 0.9, "fermeture\nd'un dark market", fontsize=7)
    ax[0].set(xlabel="Période (≈ 2 semaines)", ylabel="Transactions étiquetées", title="Étiquettes par période")
    ax[0].legend(fontsize=7)
    for d_, lab in ((indeg, "degré entrant"), (outdeg, "degré sortant")):
        v = pd.Series(d_[d_ > 0]).value_counts().sort_index()
        ax[1].loglog(v.index, v.values / v.sum(), "o", ms=3, label=lab)
    ax[1].set(xlabel="degré", ylabel="P(degré)", title="Distribution des degrés (log-log)")
    ax[1].legend()
    v = pd.Series(comps).value_counts().sort_index()
    ax[2].loglog(v.index, v.values, "o", ms=3, color=PAL[2])
    ax[2].set(xlabel="taille de la composante", ylabel="nombre", title=f"{len(comps)} composantes connexes")
    save(fig, "01_graph_exploration.png")

    # ---------------- Phase 3 : variables de graphe ----------------
    cache = C.CACHE / "structural.parquet"
    if cache.exists():
        S = pd.read_parquet(cache)
    else:
        S = GF.structural_features(df, edges)
        S.to_parquet(cache)
    log("Variables structurelles calculées")
    NB = GF.neighbour_aggregates(df, edges, D.LOCAL)
    log(f"Agrégats de voisinage : {NB.shape[1]} variables")
    XL = df[D.LOCAL].values
    XA = df[D.LOCAL + D.AGG].values
    XS = S.values.astype(np.float32)
    XNB = NB.values.astype(np.float32)
    pos_rate = y[m["train"]].mean()

    rows, scores = [], {}
    fsets = {"LF (locales)": XL, "AF (locales + agrégats Elliptic)": XA}
    for fs, X in fsets.items():
        for nm, mdl in tabular_models(pos_rate).items():
            if fast and nm in ("mlp", "logistique") and fs.startswith("AF"):
                continue
            r, s, _ = fit_eval(nm, fs, mdl, X, y, steps, m)
            rows.append(r)
            scores[(nm, fs)] = s
    # Variables de graphe ajoutées
    graph_sets = {"LF + structure": np.hstack([XL, XS]), "LF + structure + voisinage": np.hstack([XL, XS, XNB]),
                  "AF + structure + voisinage": np.hstack([XA, XS, XNB])}
    for fs, X in graph_sets.items():
        for nm in ("random_forest", "lightgbm"):
            r, s, mdl = fit_eval(nm, fs, tabular_models(pos_rate)[nm], X, y, steps, m)
            rows.append(r)
            scores[(nm, fs)] = s
    # Empilement : risque prédit chez les voisins (scores hors échantillon pour les nœuds d'entraînement)
    base = np.hstack([XA, XS])
    oof = np.zeros(n, np.float32)
    trm = m["train"] | m["valid"]
    lab_idx = np.where(trm)[0]
    for a, b in GroupKFold(5).split(lab_idx, groups=steps[lab_idx]):
        mm = tabular_models(pos_rate)["lightgbm"].fit(base[lab_idx[a]], y[lab_idx[a]])
        oof[lab_idx[b]] = mm.predict_proba(base[lab_idx[b]])[:, 1]
    mm = tabular_models(pos_rate)["lightgbm"].fit(base[m["train"]], y[m["train"]])
    other = ~trm
    oof[other] = mm.predict_proba(base[other])[:, 1]
    nb_mean, nb_max = GF.neighbour_score(edges, n, oof)
    X_stack = np.hstack([XA, XS, XNB, nb_mean[:, None], nb_max[:, None]])
    for nm in ("random_forest", "lightgbm"):
        r, s, mdl_stack = fit_eval(nm, "AF + graphe + risque des voisins", tabular_models(pos_rate)[nm], X_stack, y, steps, m)
        rows.append(r)
        scores[(nm, "AF + graphe + risque des voisins")] = s

    # ---------------- Phase 4 : GNN ----------------
    ei = torch.tensor(np.vstack([np.r_[edges.src.values, edges.dst.values], np.r_[edges.dst.values, edges.src.values]]), dtype=torch.long)
    gnn_info = {}
    mu, sd = XA[m["train"]].mean(0), XA[m["train"]].std(0) + 1e-6
    for fs, X in (("LF (locales)", XL), ("AF (locales + agrégats Elliptic)", XA)):
        xs = torch.tensor(((X - mu[:X.shape[1]]) / sd[:X.shape[1]]).astype(np.float32))
        for kind in ("gcn", "sage", "gat"):
            for skip in ((False, True) if kind == "gcn" else (True,)):
                t = time.time()
                yy = np.where(y < 0, 0, y)
                model, s, info = G.train_gnn(kind, xs, ei, yy, m["train"], m["valid"], epochs=60 if fast else C.GNN_EPOCHS, skip=skip)
                thr = MT.best_f1_threshold(y[m["valid"]], s[m["valid"]])
                nm = f"{kind.upper()}{' + skip' if skip else ''}"
                ev_va, ev_te = MT.evaluate(y[m["valid"]], s[m["valid"]], thr), MT.evaluate(y[m["test"]], s[m["test"]], thr)
                rows.append({"model": nm, "features": fs, "n_features": X.shape[1], "threshold": thr,
                             **{f"valid_{k}": v for k, v in ev_va.items()}, **{f"test_{k}": v for k, v in ev_te.items()},
                             "test_f1_at_0.5": MT.evaluate(y[m["test"]], s[m["test"]], 0.5)["f1"]})
                scores[(nm, fs)] = s
                gnn_info[f"{nm} | {fs}"] = {k: v for k, v in info.items() if k != "history"} | {"fit_s": round(time.time() - t, 1)}
                log(f"{fs:>28s} | {nm:<14s} PR-AUC valid {ev_va['pr_auc']:.3f} | test F1 {ev_te['f1']:.3f} PR-AUC {ev_te['pr_auc']:.3f} ({time.time() - t:.0f}s)")
                if kind == "gcn" and skip and fs.startswith("AF"):
                    with torch.no_grad():
                        emb = model.embed(xs, ei).numpy()
    # Embeddings GCN + Random Forest (Weber et al., 2019)
    r, s, _ = fit_eval("random_forest", "AF + embeddings GCN", tabular_models(pos_rate)["random_forest"], np.hstack([XA, emb]), y, steps, m)
    rows.append(r)
    scores[("random_forest", "AF + embeddings GCN")] = s
    res = tab(pd.DataFrame(rows), "model_comparison")
    R["models"] = res[["model", "features", "valid_pr_auc", "test_precision", "test_recall", "test_f1", "test_pr_auc", "test_p@100", "test_f1_at_0.5"]].round(4).to_dict("records")
    R["gnn"] = gnn_info

    best_row = res.loc[res.valid_pr_auc.idxmax()]
    best_key = (best_row.model, best_row.features)
    R["best_on_valid"] = {"model": best_row.model, "features": best_row.features, "test_f1": best_row.test_f1, "test_pr_auc": best_row.test_pr_auc}
    log(f"Meilleur modèle (validation) : {best_key}")

    # Questions de recherche : gains incrémentaux (test, PR-AUC et F1)
    def get(mn, fs):
        r_ = res[(res.model == mn) & (res.features == fs)]
        return r_.iloc[0] if len(r_) else None
    q = []
    for mn in ("random_forest", "lightgbm"):
        for a, b, question in (("LF (locales)", "LF + structure", "Q2 structure du graphe"), ("LF + structure", "LF + structure + voisinage", "Q2 agrégats de voisinage"),
                               ("LF (locales)", "AF (locales + agrégats Elliptic)", "Q2 agrégats Elliptic"),
                               ("AF (locales + agrégats Elliptic)", "AF + structure + voisinage", "Q2 graphe au-delà d'AF"),
                               ("AF + structure + voisinage", "AF + graphe + risque des voisins", "Q2 risque des voisins")):
            ra, rb = get(mn, a), get(mn, b)
            if ra is not None and rb is not None:
                q.append({"question": question, "model": mn, "from": a, "to": b, "delta_test_pr_auc": rb.test_pr_auc - ra.test_pr_auc, "delta_test_f1": rb.test_f1 - ra.test_f1})
    tab(pd.DataFrame(q), "incremental_gains")

    # ---------------- Phase 5 : dimension temporelle ----------------
    thr_best = best_row.threshold
    s_best = scores[best_key]
    ts_rows = []
    for key in [best_key, ("random_forest", "AF (locales + agrégats Elliptic)"), ("GCN + skip", "AF (locales + agrégats Elliptic)"), ("logistique", "AF (locales + agrégats Elliptic)")]:
        if key not in scores:
            continue
        rr = res[(res.model == key[0]) & (res.features == key[1])].iloc[0]
        t_ = MT.by_timestep(steps[m["test"]], y[m["test"]], scores[key][m["test"]], rr.threshold)
        t_.insert(0, "model", f"{key[0]} | {key[1]}")
        ts_rows.append(t_)
    ts = tab(pd.concat(ts_rows), "test_by_timestep")
    # Fenêtres d'apprentissage et pondération temporelle (RF sur AF, mêmes hyperparamètres)
    win = []
    lab = y >= 0
    for w in (5, 10, 20, 34):
        mtr = lab & (steps <= 34) & (steps > 34 - w)
        mdl = tabular_models(pos_rate)["random_forest"].fit(XA[mtr], y[mtr])
        s = mdl.predict_proba(XA[m["test"]])[:, 1]
        ev = MT.evaluate(y[m["test"]], s, 0.5)
        pre = MT.evaluate(y[m["test"] & (steps < 43)], s[steps[m["test"]] < 43], 0.5)
        post = MT.evaluate(y[m["test"] & (steps >= 43)], s[steps[m["test"]] >= 43], 0.5)
        win.append({"strategy": f"fenêtre glissante {w} périodes" if w < 34 else "historique complet (1-34)", "f1": ev["f1"], "pr_auc": ev["pr_auc"], "f1_35_42": pre["f1"], "f1_43_49": post["f1"]})
    for hl in (5, 10):
        mtr = lab & (steps <= 34)
        wts = 0.5 ** ((34 - steps[mtr]) / hl)
        mdl = tabular_models(pos_rate)["random_forest"].fit(XA[mtr], y[mtr], sample_weight=wts)
        s = mdl.predict_proba(XA[m["test"]])[:, 1]
        ev = MT.evaluate(y[m["test"]], s, 0.5)
        pre = MT.evaluate(y[m["test"] & (steps < 43)], s[steps[m["test"]] < 43], 0.5)
        post = MT.evaluate(y[m["test"] & (steps >= 43)], s[steps[m["test"]] >= 43], 0.5)
        win.append({"strategy": f"décroissance exponentielle (demi-vie {hl})", "f1": ev["f1"], "pr_auc": ev["pr_auc"], "f1_35_42": pre["f1"], "f1_43_49": post["f1"]})
    # Mise à jour en ligne : réentraînement à chaque période avec les étiquettes des périodes passées (étiquettes supposées disponibles avec 1 période de délai)
    online = np.zeros(n)
    for t in C.TEST_STEPS:
        mtr = lab & (steps < t)
        mdl = tabular_models(pos_rate)["random_forest"].set_params(n_estimators=200).fit(XA[mtr], y[mtr])
        cur = steps == t
        online[cur] = mdl.predict_proba(XA[cur])[:, 1]
    ev = MT.evaluate(y[m["test"]], online[m["test"]], 0.5)
    pre = MT.evaluate(y[m["test"] & (steps < 43)], online[m["test"] & (steps < 43)], 0.5)
    post = MT.evaluate(y[m["test"] & (steps >= 43)], online[m["test"] & (steps >= 43)], 0.5)
    win.append({"strategy": "réentraînement à chaque période (délai 1)", "f1": ev["f1"], "pr_auc": ev["pr_auc"], "f1_35_42": pre["f1"], "f1_43_49": post["f1"]})
    win = tab(pd.DataFrame(win), "temporal_strategies")
    t_on = MT.by_timestep(steps[m["test"]], y[m["test"]], online[m["test"]], 0.5)
    t_on.insert(0, "model", "RF | AF — réentraînement à chaque période")
    ts = tab(pd.concat([ts, t_on]), "test_by_timestep")
    # Dérive des variables entre périodes : classifieur de domaine « avant 43 / après 43 » sur les illicites
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_auc_score
    ill = (y == 1) & (steps >= 25)
    dom = (steps[ill] >= 43).astype(int)
    pdm = cross_val_predict(LGBMClassifier(n_estimators=200, verbose=-1), XL[ill], dom, cv=3, method="predict_proba")[:, 1]
    R["temporal"] = {"domain_auc_illicit_before_after_43": float(roc_auc_score(dom, pdm)), "strategies": win.to_dict("records")}

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for mdl_name in ts.model.unique():
        d_ = ts[ts.model == mdl_name]
        ax[0].plot(d_.time_step, d_.f1, "o-", ms=3.5, label=mdl_name)
    ax[0].axvline(43, color="k", ls=":")
    ax[0].set(xlabel="Période de test", ylabel="F1 (classe illicite)", title="Performance par période : effondrement après la fermeture du dark market (43)")
    ax[0].legend(fontsize=7)
    a2 = ax[1]
    x = np.arange(len(win))
    a2.barh(x - 0.2, win.f1_35_42, 0.4, label="périodes 35-42")
    a2.barh(x + 0.2, win.f1_43_49, 0.4, label="périodes 43-49")
    a2.set_yticks(x, win.strategy)
    a2.set(xlabel="F1 illicite", title="Stratégies temporelles d'apprentissage (RF, AF)")
    a2.legend(fontsize=8)
    save(fig, "04_temporal_analysis.png")

    # ---------------- Communautés et anomalies ----------------
    comm = nx.community.louvain_communities(Gall, seed=C.SEED, resolution=1.0)
    cid = np.zeros(n, int)
    for k, c in enumerate(comm):
        cid[list(c)] = k
    cdf = pd.DataFrame({"cid": cid, "y": y, "step": steps})
    agg = cdf.groupby("cid").agg(size=("y", "size"), n_lab=("y", lambda v: (v >= 0).sum()), n_ill=("y", lambda v: (v == 1).sum()), step=("step", "first"))
    agg = agg[agg["size"] >= 10]
    agg["illicit_share_labelled"] = agg.n_ill / agg.n_lab.replace(0, np.nan)
    base_rate = (y == 1).sum() / (y >= 0).sum()
    agg["enrichment"] = agg.illicit_share_labelled / base_rate
    tab(agg.sort_values("n_ill", ascending=False).head(50).reset_index(), "communities_top")
    conc = agg.sort_values("illicit_share_labelled", ascending=False)
    top_share = conc[conc.n_lab >= 10]
    R["communities"] = {"n_communities": len(comm), "n_size_ge_10": int(len(agg)), "modularity": float(nx.community.modularity(Gall, comm)),
                        "share_illicit_in_communities_enriched_x3": float(agg.loc[agg.enrichment >= 3, "n_ill"].sum() / (y == 1).sum()),
                        "n_communities_enriched_x3": int((agg.enrichment >= 3).sum())}
    iso = IsolationForest(n_estimators=300, random_state=C.SEED, n_jobs=4).fit(np.hstack([XL, XS])[m["train"] | (y < 0)])
    s_iso = -iso.score_samples(np.hstack([XL, XS]))
    R["anomaly_isolation_forest_test"] = MT.evaluate(y[m["test"]], s_iso[m["test"]], np.quantile(s_iso, 0.95))
    log(f"Communautés : {R['communities']} | IF test PR-AUC {R['anomaly_isolation_forest_test']['pr_auc']:.3f}")

    # ---------------- Phase 6/7 : comparaison, explicabilité et alertes ----------------
    fig, ax = plt.subplots(figsize=(10, 6.5))
    rr = res.sort_values("test_pr_auc")
    labels = [f"{a} | {b}" for a, b in zip(rr.model, rr.features)]
    fam = ["#e07a5f" if mn.startswith(("GCN", "SAGE", "GAT")) else ("#81b29a" if ("structure" in f or "graphe" in f or "GCN" in f) else "#2a6f97") for mn, f in zip(rr.model, rr.features)]
    ax.barh(labels, rr.test_pr_auc, color=fam)
    ax.scatter(rr.test_f1, labels, color="k", s=12, zorder=3, label="F1 (seuil choisi sur la validation)")
    ax.set(xlabel="PR-AUC test (barres) et F1 test (points)", title="Classe illicite, périodes 35-49 — bleu : tabulaire, vert : + graphe, orange : GNN")
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "02_model_comparison.png")

    # SHAP sur le modèle tabulaire « AF + structure + voisinage » (LightGBM, interprétable par arbres)
    fs_names = D.LOCAL + D.AGG + list(S.columns) + list(NB.columns)
    Xexp = graph_sets["AF + structure + voisinage"]
    lgb = tabular_models(pos_rate)["lightgbm"].fit(Xexp[m["train"] | m["valid"]], y[m["train"] | m["valid"]])
    te_idx = np.where(m["test"])[0]
    samp = np.random.default_rng(C.SEED).choice(te_idx, 3000, replace=False)
    ex = shap.TreeExplainer(lgb)
    sv = ex.shap_values(Xexp[samp])
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.DataFrame({"feature": fs_names, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
    imp["group"] = np.select([imp.feature.str.startswith("local_"), imp.feature.str.startswith("agg_"), imp.feature.str.startswith("g_"), imp.feature.str.startswith("nb_")],
                             ["locale", "agrégat Elliptic", "structure", "voisinage"], "autre")
    tab(imp, "shap_importance")
    R["shap_group_share"] = (imp.groupby("group").mean_abs_shap.sum() / imp.mean_abs_shap.sum()).round(4).to_dict()
    plt.figure(figsize=(8, 6))
    shap.summary_plot(sv, Xexp[samp], feature_names=fs_names, max_display=15, show=False)
    plt.title("SHAP — LightGBM (AF + structure + voisinage), test")
    save(plt.gcf(), "03_shap_summary.png")

    # Alertes : score, priorité, raisons (top SHAP), contexte de voisinage
    s_alert = scores[best_key]
    p_va = s_alert[m["valid"]]
    yv = y[m["valid"]]
    # P1 : sous-ensemble des alertes (score >= seuil F1) où la précision de validation atteint 98 % ;
    # si la précision est déjà >= 98 % au seuil F1, P1 = moitié haute des alertes de validation.
    above = p_va[p_va >= thr_best]
    grid = np.unique(np.quantile(above, np.linspace(0, 0.95, 96))) if len(above) else np.array([thr_best])
    prec = np.array([yv[p_va >= t].mean() if (p_va >= t).sum() > 10 else 0 for t in grid])
    ok = np.where(prec >= 0.98)[0]
    thr_p1 = float(grid[ok[0]]) if len(ok) and ok[0] > 0 else float(np.median(above) if len(above) else thr_best)
    thr_p1 = max(thr_p1, thr_best)
    test_nodes = np.where(df.time_step.values >= 35)[0]
    al = pd.DataFrame({"txId": df.txId.values[test_nodes], "node": test_nodes, "time_step": steps[test_nodes], "score": s_alert[test_nodes],
                       "label": pd.Series(y[test_nodes]).map({-1: "inconnu", 0: "licite", 1: "illicite"}).values,
                       "degree": S.g_degree.values[test_nodes], "neigh_mean_risk": nb_mean[test_nodes], "neigh_max_risk": nb_max[test_nodes],
                       "community": cid[test_nodes], "component_size": S.g_component_size.values[test_nodes]})
    al["priority"] = np.select([al.score >= thr_p1, al.score >= thr_best], ["P1 — examen immédiat", "P2 — examen sous 48 h"], "P3 — surveillance")
    al = al[al.score >= thr_best].sort_values(["time_step", "score"], ascending=[True, False])
    # raisons : 3 variables à plus forte contribution positive (modèle LightGBM interprétable)
    sv_al = ex.shap_values(Xexp[al.node.values])
    sv_al = sv_al[1] if isinstance(sv_al, list) else sv_al
    top3 = np.argsort(-sv_al, axis=1)[:, :3]
    al["reasons"] = [", ".join(fs_names[j] for j in r_) for r_ in top3]
    al_lab = al[al.label != "inconnu"]
    R["alerts"] = {"thr_p2": thr_best, "thr_p1": thr_p1, "n_alerts_test_periods": int(len(al)),
                   "n_P1": int((al.priority.str.startswith("P1")).sum()),
                   "precision_P1_labelled": float((al_lab[al_lab.priority.str.startswith("P1")].label == "illicite").mean()),
                   "precision_P2_labelled": float((al_lab[al_lab.priority.str.startswith("P2")].label == "illicite").mean()),
                   "share_alerts_on_unlabelled": float((al.label == "inconnu").mean())}
    al.drop(columns="node").to_csv(C.TAB / "alerts_test_periods.csv", index=False)
    log(f"Alertes : {R['alerts']}")

    # Réseau local de deux alertes P1 étiquetées illicites
    picks = al[(al.label == "illicite") & al.priority.str.startswith("P1") & (al.degree >= 2)].head(2)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, (_, r_) in zip(ax, picks.iterrows()):
        ego = nx.ego_graph(Gall, int(r_.node), radius=2)
        pos = nx.spring_layout(ego, seed=C.SEED)
        col = [PAL[1] if y[v] == 1 else (PAL[0] if y[v] == 0 else "#cccccc") for v in ego.nodes]
        size = [40 + 260 * s_alert[v] for v in ego.nodes]
        nx.draw_networkx_edges(ego, pos, ax=a, alpha=0.4)
        nx.draw_networkx_nodes(ego, pos, ax=a, node_color=col, node_size=size, edgecolors=["k" if v == r_.node else "none" for v in ego.nodes])
        a.set_title(f"tx {int(r_.txId)} (période {int(r_.time_step)}) — score {r_.score:.2f}\nrouge = illicite, bleu = licite, gris = inconnu ; taille = score", fontsize=8.5)
        a.axis("off")
    save(fig, "05_alert_ego_networks.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    k_rows = []
    for t in C.TEST_STEPS:
        mt = m["test"] & (steps == t)
        for key in [best_key, ("logistique", "AF (locales + agrégats Elliptic)")]:
            if key in scores:
                k_rows.append({"time_step": t, "model": f"{key[0]} | {key[1]}", "p@20": MT.precision_at_k(y[mt], scores[key][mt], 20), "p@50": MT.precision_at_k(y[mt], scores[key][mt], 50)})
    kdf = tab(pd.DataFrame(k_rows), "precision_at_k_by_timestep")
    for mdl_name in kdf.model.unique():
        d_ = kdf[kdf.model == mdl_name]
        ax[0].plot(d_.time_step, d_["p@50"], "o-", ms=3.5, label=mdl_name)
    ax[0].axvline(43, color="k", ls=":")
    ax[0].set(xlabel="Période", ylabel="Precision@50", title="Qualité des 50 premières alertes de chaque période")
    ax[0].legend(fontsize=7)
    pr = al.groupby(["time_step", "priority"]).size().unstack(fill_value=0)
    pr.plot(kind="bar", stacked=True, ax=ax[1], color=[PAL[1], PAL[4], PAL[0]][:pr.shape[1]])
    ax[1].set(xlabel="Période", ylabel="Alertes", title="Volume d'alertes par priorité")
    ax[1].legend(fontsize=7)
    save(fig, "06_alerts_precision_at_k.png")

    joblib.dump({"model": mdl_stack, "features": "AF + graphe + risque des voisins", "threshold": thr_best, "thr_p1": thr_p1}, C.MODELS / "stacked_model.joblib", compress=3)
    pd.DataFrame({"node": np.arange(n), "txId": df.txId.values, "time_step": steps, "label": y, "score_best": s_alert.astype(np.float32),
                  "nb_mean": nb_mean, "community": cid}).to_parquet(C.CACHE / "scores.parquet")
    R["runtime_s"] = round(time.time() - T0, 1)
    (C.ROOT / "reports" / "results.json").write_text(json.dumps(R, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("Terminé")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(ap.parse_args().fast)
