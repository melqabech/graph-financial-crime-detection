"""Notebooks de présentation. Usage : python tools/build_notebooks.py && jupyter nbconvert --execute --inplace notebooks/*.ipynb"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nbbuild import build, code, md  # noqa: E402

NB = Path(__file__).resolve().parents[1] / "notebooks"
build(NB, "01_exploration_du_graphe.ipynb", [
    md("# 1. Le graphe Elliptic : transactions Bitcoin, flux de paiement, étiquettes\n\n203 769 transactions (nœuds), 234 355 flux (arêtes orientées), 49 périodes d'environ deux semaines. 2 % des nœuds sont étiquetés illicites, 21 % licites, 77 % inconnus."),
    code('pd.Series(R["data"]).to_frame("valeur")'),
    code('{k: v for k, v in R["graph"].items() if k != "homophily"}'),
    md("**Homophilie** : la part de voisins illicites est de 51 % autour d'une transaction illicite, contre 2 % autour d'une transaction licite. Le voisinage porte donc de l'information."),
    code('tab("eda_homophily")'),
    code('tab("eda_edge_label_pairs")'),
    code('tab("eda_per_timestep").head(10)'),
    code('fig("01_graph_exploration.png")'),
])
build(NB, "02_modeles_et_apport_du_graphe.ipynb", [
    md("# 2. Modèles : variables locales, variables de graphe, GNN\n\nDécoupage temporel : entraînement périodes 1-29, validation 30-34 (seuils, choix du modèle), test 35-49 (modèles réentraînés sur 1-34)."),
    code('m = tab("model_comparison"); m[["model", "features", "n_features", "valid_pr_auc", "test_precision", "test_recall", "test_f1", "test_pr_auc", "test_roc_auc", "test_p@100"]].round(3)'),
    code('fig("02_model_comparison.png")'),
    md("## Apport incrémental de chaque famille de variables"),
    code('tab("incremental_gains").round(3)'),
    code('pd.Series(R["best_on_valid"])'),
    code('pd.DataFrame(R["gnn"]).T'),
])
build(NB, "03_dimension_temporelle.ipynb", [
    md("# 3. Dimension temporelle : la fermeture d'une place de marché à la période 43\n\nAprès la période 43, plus aucun modèle ne détecte les transactions illicites : un nouveau schéma apparaît. Stratégies comparées : fenêtres glissantes, pondération décroissante, réentraînement à chaque période."),
    code('tab("test_by_timestep").round(3)'),
    code('fig("04_temporal_analysis.png")'),
    code('tab("temporal_strategies").round(3)'),
    code('R["temporal"]["domain_auc_illicit_before_after_43"]'),
])
build(NB, "04_explicabilite_alertes_communautes.ipynb", [
    md("# 4. Explicabilité, communautés et file d'alertes"),
    code('pd.Series(R["shap_group_share"], name="part SHAP")'),
    code('tab("shap_importance").head(20).round(4)'),
    code('fig("03_shap_summary.png")'),
    md("## Communautés (Louvain) et détection d'anomalies non supervisée"),
    code('R["communities"]'),
    code('tab("communities_top").head(15).round(3)'),
    code('pd.Series(R["anomaly_isolation_forest_test"]).round(3)'),
    md("## Alertes : priorité, raisons, contexte de voisinage"),
    code('pd.Series(R["alerts"])'),
    code('tab("alerts_test_periods").head(20)'),
    code('tab("precision_at_k_by_timestep").round(3)'),
    code('fig("06_alerts_precision_at_k.png")'),
    code('fig("05_alert_ego_networks.png")'),
])
print("ok")
