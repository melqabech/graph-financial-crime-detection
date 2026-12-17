# Graphes et analyse temporelle pour la détection de criminalité financière (Elliptic)

Projet de portfolio Data Science (LCB-FT, *Anti-Money Laundering*). Il s'agit de repérer les transactions illicites dans un réseau de paiements, en exploitant à la fois les caractéristiques de chaque transaction et la **structure du graphe** (qui paie qui). Le projet mesure aussi comment la performance se dégrade **dans le temps**, quand les fraudeurs changent de méthode.

## Données
Le jeu de données est **Elliptic** (Weber et al., 2019). C'est le seul graphe de transactions réelles étiquetées en accès public.

| | |
|---|---|
| Nœuds (transactions Bitcoin) | 203 769 |
| Arêtes orientées (flux de bitcoins) | 234 355 |
| Périodes (≈ 2 semaines) | 49 ; aucune arête entre périodes |
| Illicites / licites / inconnus | 4 545 (2 %) / 42 019 (21 %) / 157 205 (77 %) |
| Variables | 93 locales (LF) + 72 agrégats sur les voisins fournis par Elliptic (AF), anonymisées |

*Pourquoi Elliptic ?*
- **Réel et temporel** : c'est un graphe réel, temporel et étiqueté, la référence des publications sur les GNN en LCB-FT.
- **Alternatives écartées** :
  - **IBM AML (AMLworld)** : synthétique.
  - **PaySim** : synthétique, et sans structure de graphe exploitable.
  - **Elliptic++** : il n'apporte que les adresses, sans nouvelle méthode.

Les transactions **inconnues ne sont jamais traitées comme licites**. Elles servent seulement à la structure du graphe et aux variables non supervisées.

## Protocole
- **Découpage temporel** :

  | Usage | Périodes |
  |---|---|
  | Entraînement | 1 à 29 |
  | Validation (choix du modèle et des seuils) | 30 à 34 |
  | Test (modèles réentraînés sur les périodes 1 à 34) | 35 à 49 |

  Aucune information du futur n'est utilisée.
- **Métriques** : F1 de la classe illicite, PR-AUC, ROC-AUC et **Precision@K** (K = 50, 100 et 200 transactions examinées, ce qui correspond à la capacité d'une équipe d'enquête).

## Méthodologie
| Phase | Contenu |
|---|---|
| 1. Exploration | degrés, composantes, homophilie, paires d'étiquettes sur les arêtes, évolution par période |
| 2. Variables de graphe | **structure** (degrés entrant / sortant, PageRank, centralité d'intermédiarité approchée, coefficient de clustering, taille de composante, voisins à 2 sauts) ; **voisinage** (moyennes des variables des voisins entrants, sortants et à 2 sauts : 279 variables) ; **risque des voisins** (score moyen et maximal prédit chez les voisins, par empilement sur des plis temporels, sans étiquettes de test) |
| 3. Modèles tabulaires | logistique (L2), random forest, XGBoost, LightGBM, MLP, sur 6 ensembles de variables : effet incrémental de chaque famille |
| 4. GNN (PyTorch Geometric) | GCN, GCN + connexion résiduelle, GraphSAGE, GAT ; graphe non orienté ; plongements GCN réutilisés par une random forest |
| 5. Dimension temporelle | performance par période, détection de la rupture, fenêtres glissantes, pondération décroissante, réentraînement à chaque période |
| 6. Communautés et anomalies | Louvain, communautés enrichies en illicites ; Isolation Forest (non supervisé) |
| 7. Explicabilité et alertes | SHAP par famille de variables ; file d'alertes avec priorité, 3 raisons principales et contexte de voisinage ; Precision@K par période |

## Résultats (test, périodes 35 à 49)
| Modèle | Variables | Précision | Rappel | F1 | PR-AUC |
|---|---|---|---|---|---|
| Logistique | AF | 0,33 | 0,57 | 0,42 | 0,34 |
| Random forest | LF | 0,86 | 0,71 | 0,78 | 0,78 |
| Random forest | AF | 0,60 | 0,74 | 0,66 | 0,79 |
| LightGBM | AF | 0,91 | 0,73 | 0,81 | 0,81 |
| LightGBM | LF + structure + voisinage | 0,96 | 0,72 | 0,82 | 0,81 |
| LightGBM | AF + structure + voisinage | 0,96 | 0,73 | **0,83** | 0,81 |
| **LightGBM (retenu sur validation)** | **AF + graphe + risque des voisins** | **0,96** | **0,72** | **0,82** | **0,82** |
| Meilleur GNN (GCN + skip) | AF | 0,75 | 0,49 | 0,59 | 0,62 |
| Random forest | AF + plongements GCN | 0,58 | 0,73 | 0,65 | 0,76 |

Les 100 transactions les mieux classées de la période de test sont toutes illicites (Precision@100 = 1,00).

### Lecture
1. **Le graphe aide, surtout par le voisinage, et l'on peut le construire soi-même.**
   - Les agrégats de voisinage que nous avons construits remplacent ceux fournis par Elliptic : LF + structure + voisinage atteint F1 0,82, contre 0,81 pour AF.
   - Ils améliorent nettement la précision : 0,96 contre 0,82 pour LightGBM sur les seules variables locales.
   - Les variables de structure seules (degré, PageRank…) apportent peu : 1 % des contributions SHAP.
   - Les contributions SHAP se répartissent ainsi : 49 % variables locales, 29 % voisinage construit, 21 % agrégats Elliptic.
2. **Les GNN restent en dessous des arbres sur variables de graphe** : F1 de 0,48 à 0,60, contre 0,82. C'est cohérent avec l'article d'origine, où la random forest battait le GCN.
   - Les GNN sont sensibles au déséquilibre et au décalage temporel.
   - Les gradient boostings exploitent mieux des variables tabulaires riches.
   - Conclusion pratique : **une ingénierie de variables de graphe et un modèle d'arbres** constituent la base à battre.
3. **Rupture à la période 43 : la fermeture d'une place de marché du dark web.**
   - Avant la rupture (périodes 35 à 42), le modèle retenu atteint F1 0,78 à 0,98 selon la période. Après (43 à 49), il ne détecte presque plus rien : F1 ≈ 0,03.
   - Un classifieur distingue les transactions illicites d'avant et d'après la rupture avec une AUC de 0,92 : c'est un **nouveau schéma**, pas du bruit.
   - Les fenêtres glissantes et la pondération décroissante ne changent rien, puisque le passé ne contient pas ce schéma.
   - **Seul le réentraînement à chaque période**, en supposant les étiquettes connues avec un délai d'une période, améliore la PR-AUC (0,88 contre 0,79). Il rétablit aussi la Precision@20 sur les périodes 48 et 49 (0,95 et 1,00).
   - Il ne résout pas la rupture pour autant : au seuil retenu, le F1 des périodes 43 à 49 reste de 0,06 (contre 0,03 sans réentraînement). Le gain porte sur le classement des premières alertes, pas sur la détection d'ensemble.
   - En exploitation, cela plaide pour une **boucle de retour des enquêteurs** et une surveillance de la dérive plutôt que pour un modèle figé.
4. **L'approche non supervisée est trompeuse ici.** L'Isolation Forest classe les transactions illicites comme *plus normales* que les licites (ROC-AUC 0,18). Les transactions licites atypiques, par exemple celles des plateformes d'échange, dominent les anomalies. Une alerte « anomalie » ne vaut pas soupçon de blanchiment.
5. **Communautés (Louvain)** :
   - modularité 0,98 ;
   - 25 communautés sur 304 ont une part d'illicites au moins 3 fois supérieure à la moyenne, et elles regroupent 29 % des transactions illicites.
   - C'est un outil utile pour l'**investigation par réseau** (examiner un groupe plutôt qu'une transaction isolée).
6. **Alertes** : sur les périodes de test, le seuil F1 génère 3 799 alertes, dont 79 % portent sur des transactions non étiquetées.

   | Priorité | Nombre d'alertes | Précision sur les étiquetées |
   |---|---|---|
   | P1 | 132 | 100 % |
   | P2 | les autres | 95 % |

   Chaque alerte est accompagnée de ses 3 variables les plus contributives (SHAP), du risque moyen et maximal de ses voisins et de sa communauté.

## Structure
```
graph_financial_crime/
├── data/raw/elliptic_bitcoin_dataset/   # 3 fichiers csv (non versionnés)
├── data/processed/                      # caches parquet, scores et arêtes pour le dashboard
├── src/
│   ├── config.py, data.py               # chargement, masques temporels
│   ├── graph_features.py                # structure, voisinage, 2 sauts, risque des voisins
│   ├── gnn.py                           # GCN / GraphSAGE / GAT (PyG)
│   └── metrics.py                       # F1, PR-AUC, Precision@K, analyse par période
├── run_pipeline.py                      # pipeline complet (≈ 52 min sur 4 CPU ; --fast ≈ 34 min)
├── dashboard/app.py                     # file d'alertes par période, raisons, réseau local
├── notebooks/                           # 01 → 04, exécutés
├── reports/                             # rapport, figures, tables, results.json
├── models/                              # modèle d'alerte (LightGBM empilé)
└── tests/
```

## Reproduire
```bash
pip install -r requirements.txt
# déposer elliptic_txs_features.csv, elliptic_txs_classes.csv, elliptic_txs_edgelist.csv dans data/raw/elliptic_bitcoin_dataset/
python run_pipeline.py            # ou --fast
python tools/build_notebooks.py && jupyter nbconvert --execute --inplace notebooks/*.ipynb
streamlit run dashboard/app.py
pytest -q
```

## Limites
- **Variables anonymisées** : on ne peut pas donner de sens métier aux variables les plus importantes. L'explicabilité reste donc statistique.
- **Étiquettes heuristiques** : les étiquettes d'Elliptic sont partielles et 77 % des transactions sont inconnues. La « précision sur les alertes » ne porte que sur les transactions étiquetées.
- **Bitcoin n'est pas un réseau bancaire** : un réseau de virements bancaires aurait des comptes persistants, des montants en clair et des liens client–compte. La méthode se transpose (variables de voisinage, analyse temporelle, file d'alertes), mais les résultats chiffrés ne se transposent pas.
- **Usage** : une alerte est un signal à examiner par un analyste, jamais une décision automatique.
