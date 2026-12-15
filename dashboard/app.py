"""Dashboard d'alertes — streamlit run dashboard/app.py

Par période : alertes priorisées (P1 / P2), raisons (contributions SHAP), réseau local de la transaction
et performance des modèles. Une alerte est un signal à examiner, pas une preuve.
"""
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "reports" / "tables"
st.set_page_config(page_title="Graph AML — Elliptic", layout="wide")
R = json.loads((ROOT / "reports" / "results.json").read_text())
st.title("Détection de transactions suspectes par graphes — Elliptic")
st.caption("Benchmark Bitcoin public : méthodologie de détection sur graphe, pas un système AML bancaire opérationnel.")

alerts = pd.read_csv(T / "alerts_test_periods.csv")
step = st.sidebar.selectbox("Période", sorted(alerts.time_step.unique()))
prio = st.sidebar.multiselect("Priorité", sorted(alerts.priority.unique()), sorted(alerts.priority.unique())[:2])
a = alerts[(alerts.time_step == step) & alerts.priority.isin(prio)]
c = st.columns(4)
c[0].metric("Alertes (période)", len(a))
c[1].metric("dont P1", int(a.priority.str.startswith("P1").sum()))
lab = a[a.label != "inconnu"]
c[2].metric("Précision (alertes étiquetées)", f"{(lab.label == 'illicite').mean():.0%}" if len(lab) else "n.d.")
c[3].metric("Alertes sur transactions non étiquetées", f"{(a.label == 'inconnu').mean():.0%}" if len(a) else "n.d.")
st.dataframe(a[["txId", "score", "priority", "label", "degree", "neigh_mean_risk", "neigh_max_risk", "component_size", "reasons"]].round(3), use_container_width=True, height=320)

tx = st.selectbox("Transaction à examiner", a.txId.head(200)) if len(a) else None
scores_p = ROOT / "data" / "processed" / "scores.parquet"
edges_p = ROOT / "data" / "processed" / "edges.parquet"
if tx is not None and scores_p.exists() and edges_p.exists():
    sc = pd.read_parquet(scores_p)
    ed = pd.read_parquet(edges_p)
    node = int(sc.loc[sc.txId == tx, "node"].iloc[0])
    G = nx.Graph()
    sub = ed[(ed.src.isin([node])) | (ed.dst.isin([node]))]
    nb = set(sub.src) | set(sub.dst)
    sub2 = ed[ed.src.isin(nb) | ed.dst.isin(nb)]
    G.add_edges_from(zip(sub2.src, sub2.dst))
    G.add_node(node)
    pos = nx.spring_layout(G, seed=0)
    s = sc.set_index("node")
    ex, ey = [], []
    for u, v in G.edges():
        ex += [pos[u][0], pos[v][0], None]
        ey += [pos[u][1], pos[v][1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="#bbb", width=1), hoverinfo="none"))
    nodes = list(G.nodes())
    lab_map = {1: "illicite", 0: "licite", -1: "inconnu"}
    fig.add_scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers",
                    marker=dict(size=[10 + 25 * s.loc[n, "score_best"] for n in nodes], color=[s.loc[n, "score_best"] for n in nodes],
                                colorscale="Reds", line=dict(width=[3 if n == node else 0 for n in nodes], color="black"), showscale=True),
                    text=[f"tx {s.loc[n, 'txId']} — score {s.loc[n, 'score_best']:.2f} — {lab_map[s.loc[n, 'label']]}" for n in nodes], hoverinfo="text")
    fig.update_layout(showlegend=False, title=f"Voisinage à 2 sauts de la transaction {tx}", height=500)
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Comparaison des modèles (périodes 35-49)")
mc = pd.read_csv(T / "model_comparison.csv")
st.dataframe(mc[["model", "features", "valid_pr_auc", "test_precision", "test_recall", "test_f1", "test_pr_auc", "test_p@100"]].sort_values("test_pr_auc", ascending=False).round(3), use_container_width=True)
ts = pd.read_csv(T / "test_by_timestep.csv")
st.plotly_chart(px.line(ts, x="time_step", y="f1", color="model", markers=True, title="F1 par période (fermeture d'un dark market à la période 43)"), use_container_width=True)
