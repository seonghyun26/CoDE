"""Scalar affinity regression with early stopping on validation Spearman."""

from __future__ import annotations


from . import _threads  # noqa: F401  (before numpy and torch: caps their CPU threads)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from scipy.stats import spearmanr


class MLP2(nn.Module):
    """Probe head: input_dim → [hidden → SiLU → Dropout] × (n_layers-1) → out_dim.
    n_layers=2 (default) reproduces the original input→hidden→out 2-layer head; larger
    n_layers stacks extra hidden blocks (Tönshoff-et-al. LRGB observation: a deeper/tuned
    readout head can move a 'frozen-feature' benchmark a lot). n_layers=1 → bare Linear."""

    def __init__(
        self,
        input_dim: int,
        hidden: int = 128,
        dropout: float = 0.1,
        out_dim: int = 1,
        n_layers: int = 2,
    ):
        super().__init__()
        self.out_dim = out_dim
        layers, d = [], input_dim
        for _ in range(max(0, n_layers - 1)):
            layers += [nn.Linear(d, hidden), nn.SiLU(), nn.Dropout(dropout)]
            d = hidden
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out.squeeze(-1) if self.out_dim == 1 else out


def _pearson_term(p, y):
    """1 − Pearson r over the batch (GenScore / S1+P Pearson auxiliary). Scale-free."""
    p = p - p.mean()
    y = y - y.mean()
    return 1.0 - (p * y).sum() / (p.norm() * y.norm() + 1e-8)


def train_one(
    data: dict,
    *,
    seed: int,
    device: str,
    max_epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    hidden: int,
    dropout: float,
    head: str = "scalar",
    probe_loss: str = "mse",
    aux_weight: float = 1.0,
    n_layers: int = 2,
    standardize: bool = False,
) -> dict:
    """Fit one seed and return metrics and predictions in the original label units."""
    if head != "scalar" or probe_loss not in {"mse", "mse+corr"}:
        raise ValueError(f"Unsupported affinity probe: {head=}, {probe_loss=}")
    use_correlation = probe_loss == "mse+corr"
    torch.manual_seed(seed)
    np.random.seed(seed)

    X = {k: data[k]["X"] for k in ("train", "val", "test")}
    y_mean, y_std = 0.0, 1.0
    if standardize:
        mu, sd = X["train"].mean(0, keepdims=True), X["train"].std(0, keepdims=True) + 1e-6
        X = {k: ((v - mu) / sd).astype(np.float32) for k, v in X.items()}
        y_mean, y_std = float(data["train"]["y"].mean()), float(data["train"]["y"].std())
    Xtr, ytr = torch.from_numpy(X["train"]), torch.from_numpy(data["train"]["y"])
    Xva, yva = torch.from_numpy(X["val"]), torch.from_numpy(data["val"]["y"])
    Xte, yte = torch.from_numpy(X["test"]), torch.from_numpy(data["test"]["y"])
    Xtr, ytr, Xva, yva, Xte, yte = (t.to(device) for t in (Xtr, ytr, Xva, yva, Xte, yte))
    ytr_fit = (ytr - y_mean) / y_std

    model = MLP2(Xtr.shape[1], hidden=hidden, dropout=dropout, n_layers=n_layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    def predict(features):
        return model(features) * y_std + y_mean

    n_train = Xtr.shape[0]
    best_val = -np.inf
    best_state = None
    best_epoch = -1
    epochs_since_best = 0
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for s in range(0, n_train, batch_size):
            idx = perm[s : s + batch_size]
            if use_correlation and idx.numel() < 4:
                continue
            opt.zero_grad()
            out = model(Xtr[idx])
            target = ytr_fit[idx]
            loss = F.mse_loss(out, target)
            if use_correlation:
                loss = loss + aux_weight * _pearson_term(out, target)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            pred_va = predict(Xva).cpu().numpy()
        val_spearman = spearmanr(pred_va, yva.cpu().numpy()).statistic
        if val_spearman > best_val:
            best_val = val_spearman
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_since_best = 0
        else:
            epochs_since_best += 1
            if epochs_since_best >= patience:
                break

    if best_state is None:
        raise ValueError("No finite validation Spearman score")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_va = predict(Xva).cpu().numpy()
        pred_te = predict(Xte).cpu().numpy()
    yva_np = yva.cpu().numpy()
    yte_np = yte.cpu().numpy()

    out = {
        "n_train": int(n_train),
        "n_val": int(Xva.shape[0]),
        "n_test": int(Xte.shape[0]),
        "best_val_spearman": float(best_val),
        "val_pearson": float(pearsonr(pred_va, yva_np).statistic),
        "val_rmse": float(np.sqrt(((pred_va - yva_np) ** 2).mean())),
        "test_spearman": float(spearmanr(pred_te, yte_np).statistic),
        "test_pearson": float(pearsonr(pred_te, yte_np).statistic),
        "test_rmse": float(np.sqrt(((pred_te - yte_np) ** 2).mean())),
        "test_mae": float(np.abs(pred_te - yte_np).mean()),
        "epoch_stopped": int(best_epoch),
    }
    out["_pred_te"] = np.asarray(pred_te, dtype=float)
    out["_yte"] = np.asarray(yte_np, dtype=float)
    return out
