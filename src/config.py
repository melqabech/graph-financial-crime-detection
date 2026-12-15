from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "elliptic_bitcoin_dataset"
CACHE = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
MODELS = ROOT / "models"
for p in (CACHE, FIG, TAB, MODELS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
TRAIN_STEPS = range(1, 30)    # apprentissage
VALID_STEPS = range(30, 35)   # sélection des modèles, du seuil et des hyperparamètres
TEST_STEPS = range(35, 50)    # évaluation finale (protocole de Weber et al., 2019 : test = 35-49)
N_LOCAL = 93                  # 93 variables locales (hors time_step) + 72 agrégées
K_LIST = (50, 100, 200)       # capacités d'investigation pour Precision@K
GNN_EPOCHS = 300
