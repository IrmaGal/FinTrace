"""Experiment 8, phase C2: baseline models for group classification (proxy labels).

Models (all see the SAME structural inputs, no labels, no scores; step is never an input):
  size_control   logistic regression on log(n_tx), log(n_addr) only - the bar every other model must clear
  S1             XGBoost on the structural group features (handoff settings, no tuning)
  S2             small MLP on the same features
  S3             GraphSAGE written in plain PyTorch (separate mean aggregation of in- and out-neighbours)
                 on the real TX->TX graph of the group + group size; mean/max readout
S0 (no training) is handled in subgraph_training: mean of the 3 highest RATH logits in the group.

Every `fit_predict_*` returns (probability scores for the test groups, info dict). Early stopping for the
neural models uses an inner hold-out made of the LATEST steps of the training groups (time order is kept);
if that hold-out lacks a class the model trains a fixed number of epochs instead.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .subgraph_features import ALL_FEATURES, HISTORY_FEATURES, NODE_FEATURES

SEEDS = (42, 123, 2026)
MODEL_FEATURES = [f for f in ALL_FEATURES if f != "has_addr"]       # has_addr is constant (every group has addresses)
NO_HISTORY_FEATURES = [f for f in MODEL_FEATURES if f not in HISTORY_FEATURES]
SIZE_COLS = ["n_tx", "n_addr"]

XGB_PARAMS = dict(n_estimators=350, max_depth=4, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85,
                  tree_method="hist", eval_metric="logloss", n_jobs=2)
NN_PARAMS = dict(hidden=64, dropout=0.3, lr=1e-3, weight_decay=1e-4, max_epochs=120, patience=20, batch=32,
                 fixed_epochs_without_holdout=60, holdout_fraction=0.2)


# ----------------------------------------------------------------------------- preprocessing

def fit_standardizer(X: np.ndarray):
    """log1p then z-score. Statistics come from TRAINING rows only."""
    Z = np.log1p(np.maximum(np.asarray(X, dtype=np.float64), 0.0))
    mu, sd = Z.mean(0), Z.std(0)
    return mu, np.where(sd < 1e-8, 1.0, sd)


def apply_standardizer(X, mu, sd) -> np.ndarray:
    return (np.log1p(np.maximum(np.asarray(X, dtype=np.float64), 0.0)) - mu) / sd


def pos_weight(y) -> float:
    y = np.asarray(y)
    return float((len(y) - y.sum()) / max(y.sum(), 1))


def inner_split(train: pd.DataFrame, fraction: float = 0.2, min_each: int = 3):
    """(fit_idx, hold_idx) as positions in `train`; hold-out = latest steps. hold_idx is None when the
    hold-out would be empty or lack a class (then no early stopping)."""
    steps = train["step"].to_numpy()
    order = np.argsort(steps, kind="mergesort")
    k = int(round(len(train) * (1 - fraction)))
    if k <= 0 or k >= len(train):
        return np.arange(len(train)), None
    cutoff = steps[order[k - 1]]
    fit_idx, hold_idx = np.where(steps <= cutoff)[0], np.where(steps > cutoff)[0]
    y = train["y"].to_numpy()
    if len(hold_idx) == 0 or y[hold_idx].sum() < min_each or (1 - y[hold_idx]).sum() < min_each:
        return np.arange(len(train)), None
    return fit_idx, hold_idx


# ----------------------------------------------------------------------------- classical models

def fit_predict_size(train: pd.DataFrame, test: pd.DataFrame, seed: int):
    from sklearn.linear_model import LogisticRegression
    mu, sd = fit_standardizer(train[SIZE_COLS].to_numpy())
    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)
    clf.fit(apply_standardizer(train[SIZE_COLS].to_numpy(), mu, sd), train["y"])
    return clf.predict_proba(apply_standardizer(test[SIZE_COLS].to_numpy(), mu, sd))[:, 1], {"n_params": 3}


def fit_predict_xgb(train: pd.DataFrame, test: pd.DataFrame, seed: int, cols=None):
    from xgboost import XGBClassifier
    cols = MODEL_FEATURES if cols is None else cols
    clf = XGBClassifier(**XGB_PARAMS, scale_pos_weight=pos_weight(train["y"]), random_state=seed)
    clf.fit(train[cols].to_numpy(dtype=float), train["y"])
    return clf.predict_proba(test[cols].to_numpy(dtype=float))[:, 1], {"n_params": XGB_PARAMS["n_estimators"]}


# ----------------------------------------------------------------------------- neural building blocks

def _torch():
    import torch
    return torch


def get_device():
    torch = _torch()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TabData:
    """Tabular items; `batch(idx)` returns the feature tensor of those rows."""

    def __init__(self, X: np.ndarray, device):
        torch = _torch()
        self.X, self.device, self.n = torch.tensor(np.asarray(X, dtype=np.float32), device=device), device, len(X)

    def batch(self, idx):
        return self.X[_torch().as_tensor(np.asarray(idx), device=self.device)]


class GraphData:
    """Graph items: graphs[i] = (X [n,f] float32, src, dst local int64); S = group-size inputs [N,2]."""

    def __init__(self, graphs, S: np.ndarray, device):
        torch = _torch()
        self.graphs, self.device, self.n = graphs, device, len(graphs)
        self.S = torch.tensor(np.asarray(S, dtype=np.float32), device=device)

    def batch(self, idx):
        torch = _torch()
        idx = np.asarray(idx)
        xs, src, dst, bidx, off = [], [], [], [], 0
        for j, i in enumerate(idx):
            X, s, d = self.graphs[i]
            xs.append(X), src.append(s + off), dst.append(d + off), bidx.append(np.full(len(X), j, dtype=np.int64))
            off += len(X)
        t = lambda a, dt: torch.as_tensor(np.concatenate(a), dtype=dt, device=self.device)
        return {"x": t(xs, torch.float32), "src": t(src, torch.long), "dst": t(dst, torch.long),
                "batch": t(bidx, torch.long), "B": len(idx), "S": self.S[torch.as_tensor(idx, device=self.device)]}


def make_mlp(d_in: int, hidden: int, dropout: float):
    nn = _torch().nn
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, 1))


def make_sage(d_node: int, hidden: int, dropout: float, d_size: int = 2, n_out: int = 1):
    torch = _torch()
    nn = torch.nn

    class SageLayer(nn.Module):
        """h' = ReLU(W_self h + W_in mean_{u->v} h_u + W_out mean_{v->u} h_u): direction of TT links is kept."""

        def __init__(self, din, dout):
            super().__init__()
            self.w_self, self.w_in, self.w_out = nn.Linear(din, dout), nn.Linear(din, dout, bias=False), nn.Linear(din, dout, bias=False)

        def forward(self, h, src, dst):
            n = h.size(0)
            deg_in = torch.bincount(dst, minlength=n).clamp(min=1).to(h.dtype)[:, None]
            deg_out = torch.bincount(src, minlength=n).clamp(min=1).to(h.dtype)[:, None]
            agg_in = torch.zeros_like(h).index_add_(0, dst, h[src]) / deg_in
            agg_out = torch.zeros_like(h).index_add_(0, src, h[dst]) / deg_out
            return torch.relu(self.w_self(h) + self.w_in(agg_in) + self.w_out(agg_out))

    class GraphSage(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1, self.l2 = SageLayer(d_node, hidden), SageLayer(hidden, hidden)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Sequential(nn.Linear(2 * hidden + d_size, hidden), nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(hidden, n_out))

        def forward(self, b):
            h = self.drop(self.l1(b["x"], b["src"], b["dst"]))
            h = self.l2(h, b["src"], b["dst"])
            B, d = b["B"], h.size(1)
            cnt = torch.bincount(b["batch"], minlength=B).clamp(min=1).to(h.dtype)[:, None]
            mean = torch.zeros(B, d, device=h.device, dtype=h.dtype).index_add_(0, b["batch"], h) / cnt
            mx = torch.full((B, d), float("-inf"), device=h.device, dtype=h.dtype).scatter_reduce(
                0, b["batch"][:, None].expand(-1, d), h, reduce="amax", include_self=False)
            return self.head(torch.cat([mean, mx, b["S"]], 1)).squeeze(-1)

    return GraphSage()


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def predict_proba(model, data, chunk: int = 64) -> np.ndarray:
    torch = _torch()
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, data.n, chunk):
            out.append(torch.sigmoid(model(data.batch(np.arange(i, min(i + chunk, data.n))))).squeeze().reshape(-1).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def train_torch(model, data, y: np.ndarray, idx_fit, idx_hold, seed: int, p=NN_PARAMS):
    """Weighted BCE, Adam, mini-batches; early stopping on hold-out AP when a hold-out exists.
    Returns the number of epochs run."""
    from sklearn.metrics import average_precision_score
    torch = _torch()
    rng = np.random.RandomState(seed)
    y_t = torch.tensor(np.asarray(y, dtype=np.float32), device=data.device)
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight(np.asarray(y)[idx_fit]), device=data.device))
    max_epochs = p["max_epochs"] if idx_hold is not None else p["fixed_epochs_without_holdout"]
    best, best_ap, bad, epochs = None, -1.0, 0, 0
    for epochs in range(1, max_epochs + 1):
        model.train()
        perm = np.asarray(idx_fit)[rng.permutation(len(idx_fit))]
        for i in range(0, len(perm), p["batch"]):
            b = perm[i:i + p["batch"]]
            if len(b) < 2:                                       # skip a trailing batch of one item
                continue
            opt.zero_grad()
            loss_fn(model(data.batch(b)).reshape(-1), y_t[torch.as_tensor(b, device=data.device)]).backward()
            opt.step()
        if idx_hold is not None:
            model.eval()
            with torch.no_grad():
                s = torch.sigmoid(model(data.batch(idx_hold))).reshape(-1).cpu().numpy()
            ap = average_precision_score(np.asarray(y)[idx_hold], s)
            if ap > best_ap + 1e-9:
                best_ap, best, bad = ap, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= p["patience"]:
                    break
    if best is not None:
        model.load_state_dict(best)
    return epochs


def fit_predict_mlp(train: pd.DataFrame, test: pd.DataFrame, seed: int, cols=None):
    torch = _torch()
    cols = MODEL_FEATURES if cols is None else cols
    mu, sd = fit_standardizer(train[cols].to_numpy())
    dev = get_device()
    torch.manual_seed(seed)
    model = make_mlp(len(cols), NN_PARAMS["hidden"], NN_PARAMS["dropout"]).to(dev)
    data_tr = TabData(apply_standardizer(train[cols].to_numpy(), mu, sd), dev)
    fit_idx, hold_idx = inner_split(train, NN_PARAMS["holdout_fraction"])
    epochs = train_torch(model, data_tr, train["y"].to_numpy(), fit_idx, hold_idx, seed)
    pred = predict_proba(model, TabData(apply_standardizer(test[cols].to_numpy(), mu, sd), dev))
    return pred, {"n_params": n_params(model), "epochs": epochs, "early_stopping": hold_idx is not None}


def fit_predict_sage(train: pd.DataFrame, test: pd.DataFrame, seed: int, store: dict):
    """`store[network_id] = (X raw node features, src, dst)`."""
    torch = _torch()
    mu, sd = fit_standardizer(np.concatenate([store[g][0] for g in train.network_id]))
    smu, ssd = fit_standardizer(train[SIZE_COLS].to_numpy())
    dev = get_device()

    def graphs(df):
        return [(apply_standardizer(store[g][0], mu, sd).astype(np.float32), store[g][1], store[g][2]) for g in df.network_id]

    torch.manual_seed(seed)
    model = make_sage(len(NODE_FEATURES), NN_PARAMS["hidden"], NN_PARAMS["dropout"]).to(dev)
    data_tr = GraphData(graphs(train), apply_standardizer(train[SIZE_COLS].to_numpy(), smu, ssd), dev)
    fit_idx, hold_idx = inner_split(train, NN_PARAMS["holdout_fraction"])
    epochs = train_torch(model, data_tr, train["y"].to_numpy(), fit_idx, hold_idx, seed)
    pred = predict_proba(model, GraphData(graphs(test), apply_standardizer(test[SIZE_COLS].to_numpy(), smu, ssd), dev))
    return pred, {"n_params": n_params(model), "epochs": epochs, "early_stopping": hold_idx is not None}
