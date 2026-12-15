"""Graph Neural Networks (PyTorch Geometric) : GCN, GraphSAGE, GAT. Apprentissage semi-supervisé :
tous les nœuds (y compris non étiquetés) participent au passage de messages ; la perte n'utilise
que les nœuds étiquetés des périodes d'entraînement."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

from . import config as C

torch.set_num_threads(4)


class GNN(nn.Module):
    def __init__(self, kind, n_in, hidden=64, heads=4, drop=0.3, skip=True):
        super().__init__()
        self.kind, self.drop, self.skip = kind, drop, skip
        if kind == "gcn":
            self.c1, self.c2 = GCNConv(n_in, hidden), GCNConv(hidden, hidden)
        elif kind == "sage":
            self.c1, self.c2 = SAGEConv(n_in, hidden), SAGEConv(hidden, hidden)
        else:
            self.c1 = GATConv(n_in, hidden // heads, heads=heads, dropout=0.1)
            self.c2 = GATConv(hidden, hidden // heads, heads=heads, dropout=0.1)
        self.lin_skip = nn.Linear(n_in, hidden) if skip else None
        self.out = nn.Sequential(nn.Linear(hidden * (2 if skip else 1), 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x, ei):
        h = F.relu(self.c1(x, ei))
        h = F.dropout(h, self.drop, self.training)
        h = F.relu(self.c2(h, ei))
        if self.skip:  # connexion directe vers les variables propres du nœud (évite la dilution par les voisins)
            h = torch.cat([h, F.relu(self.lin_skip(x))], 1)
        return self.out(F.dropout(h, self.drop, self.training)).squeeze(-1)

    def embed(self, x, ei):
        return F.relu(self.c2(F.relu(self.c1(x, ei)), ei))


def train_gnn(kind, x, ei, y, m_tr, m_va, epochs=C.GNN_EPOCHS, lr=0.005, seed=C.SEED, skip=True, patience=40):
    from sklearn.metrics import average_precision_score
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GNN(kind, x.shape[1], skip=skip)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    yt = torch.tensor(y, dtype=torch.float32)
    tr, va = torch.tensor(m_tr), torch.tensor(m_va)
    pos_w = torch.tensor((1 - y[m_tr].mean()) / y[m_tr].mean())
    best, state, wait, hist = -1, None, 0, []
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(x, ei)
        loss = F.binary_cross_entropy_with_logits(out[tr], yt[tr], pos_weight=pos_w ** 0.5)
        loss.backward()
        opt.step()
        if ep % 5 == 0:
            model.eval()
            with torch.no_grad():
                s = torch.sigmoid(model(x, ei)).numpy()
            ap = average_precision_score(y[m_va], s[m_va])
            hist.append((ep, float(loss), ap))
            if ap > best:
                best, state, wait = ap, {k: v.clone() for k, v in model.state_dict().items()}, 0
            else:
                wait += 5
                if wait >= patience:
                    break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        s = torch.sigmoid(model(x, ei)).numpy()
    return model, s, {"best_valid_pr_auc": best, "epochs": ep + 1, "history": hist}
