"""Classifier evaluation metrics from both GalaxyFlow papers.

1. Paper 1 (arXiv:2211.11765v2, Sec. 5.3): Multi-Model Classifier Test
   - 4-hidden-layer MLP [2048, 1024, 128, 128] with LeakyReLU
   - Trained with categorical cross-entropy on upsampled datasets (uniform prior 1/N)
   - Evaluates ROC AUC between upsamplers and average log-posterior LP(C) on held-out test star particles:
         LP(C) = (1 / N_ref) * sum_i log p(C | r_i, v_i)

2. Paper 2 (arXiv:2612.13932v1, Sec. 3.2): Two-Sample Residual MLP Classifier Test
   - Distinguishes held-out star particles from CFM-generated samples across 5 feature subsets:
     (positions only, velocities only, age+metallicities, positions+velocities, all 9 features)
   - Reports ROC AUC (target: 0.500 +/- 0.001 for an indistinguishable generative model)
"""

from __future__ import annotations

import copy
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score


class Paper1ClassifierMLP(nn.Module):
    """Exact classifier from Lim et al. (2024) Sec. 5.3: [2048, 1024, 128, 128] + LeakyReLU."""

    def __init__(self, in_dim: int = 6, num_classes: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 2048),
            nn.LeakyReLU(0.01),
            nn.Linear(2048, 1024),
            nn.LeakyReLU(0.01),
            nn.Linear(1024, 128),
            nn.LeakyReLU(0.01),
            nn.Linear(128, 128),
            nn.LeakyReLU(0.01),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_multi_model_classifier_test(
    upsampled_dict: Dict[str, np.ndarray],
    test_particles: np.ndarray,
    seed: int = 0,
    device: str = "cuda",
    num_batches_per_epoch: int = 200,
    lr_stage1: float = 1e-3,
    lr_stage2: float = 1e-4,
    patience: int = 25,
    max_epochs_stage1: int = 200,
    max_epochs_stage2: int = 100,
    verbose: bool = True,
) -> dict:
    """Train Paper 1 multi-model classifier on upsampled datasets and score held-out test star particles.

    Args:
        upsampled_dict: ordered mapping {model_name: array (N_m, 6)} in physical (r, v) coordinates
        test_particles: held-out real star particles (N_ref, 6) in physical (r, v) coordinates
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    names = list(upsampled_dict.keys())
    num_classes = len(names)
    min_n = min(len(upsampled_dict[k]) for k in names)

    rng = np.random.default_rng(seed)
    xs_tr, ys_tr, xs_val, ys_val = [], [], [], []
    half = min_n // 2
    for cid, name in enumerate(names):
        arr = upsampled_dict[name]
        idx = rng.permutation(len(arr))[:min_n]
        sub = arr[idx]
        xs_tr.append(sub[:half])
        ys_tr.append(np.full(half, cid, dtype=np.int64))
        xs_val.append(sub[half:])
        ys_val.append(np.full(min_n - half, cid, dtype=np.int64))

    X_tr = np.concatenate(xs_tr, axis=0)
    y_tr = np.concatenate(ys_tr, axis=0)
    X_val = np.concatenate(xs_val, axis=0)
    y_val = np.concatenate(ys_val, axis=0)

    # Standardize inputs strictly using classifier training split
    mean = X_tr.mean(axis=0, dtype=np.float64)
    std = np.maximum(X_tr.std(axis=0, dtype=np.float64), 1e-8)
    X_tr_t = torch.from_numpy(((X_tr - mean) / std).astype(np.float32)).to(dev)
    y_tr_t = torch.from_numpy(y_tr).to(dev)
    X_val_t = torch.from_numpy(((X_val - mean) / std).astype(np.float32)).to(dev)
    y_val_t = torch.from_numpy(y_val).to(dev)
    X_test_t = torch.from_numpy(((test_particles - mean) / std).astype(np.float32)).to(dev)

    model = Paper1ClassifierMLP(in_dim=X_tr.shape[1], num_classes=num_classes).to(dev)
    criterion = nn.CrossEntropyLoss()

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    n_tr = len(X_tr_t)
    batch_size = max(512, (n_tr + num_batches_per_epoch - 1) // num_batches_per_epoch)

    def _eval_loss() -> float:
        model.eval()
        total = 0.0
        with torch.no_grad():
            for s in range(0, len(X_val_t), 65536):
                logits = model(X_val_t[s : s + 65536])
                total += float(criterion(logits, y_val_t[s : s + 65536]).item()) * len(logits)
        return total / len(X_val_t)

    for stage, (lr, max_ep) in enumerate([(lr_stage1, max_epochs_stage1), (lr_stage2, max_epochs_stage2)], start=1):
        model.load_state_dict(best_state)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        no_imp = 0
        for ep in range(1, max_ep + 1):
            model.train()
            order = torch.randperm(n_tr, device=dev)
            for s in range(0, n_tr, batch_size):
                idx_b = order[s : s + batch_size]
                opt.zero_grad(set_to_none=True)
                loss = criterion(model(X_tr_t[idx_b]), y_tr_t[idx_b])
                loss.backward()
                opt.step()
            vloss = _eval_loss()
            if vloss < best_val_loss - 1e-6:
                best_val_loss = vloss
                best_state = copy.deepcopy(model.state_dict())
                no_imp = 0
            else:
                no_imp += 1
            if no_imp >= patience:
                break
        if verbose:
            print(
                f"  [MultiModelClf {' vs '.join(names)} seed={seed} stage={stage}] "
                f"ep={ep} best_val_ce={best_val_loss:.6f}",
                flush=True,
            )

    model.load_state_dict(best_state)
    model.eval()

    @torch.no_grad()
    def _predict_probs(x_t: torch.Tensor) -> np.ndarray:
        chunks = []
        for s in range(0, len(x_t), 65536):
            logits = model(x_t[s : s + 65536])
            chunks.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(chunks, axis=0)

    probs_val = _predict_probs(X_val_t)
    probs_test = _predict_probs(X_test_t)

    # Log-posterior LP(C) on held-out test star particles (Eq. 13)
    eps = 1e-12
    log_posteriors = {
        name: float(np.mean(np.log(np.clip(probs_test[:, cid], eps, 1.0))))
        for cid, name in enumerate(names)
    }

    auc = None
    if num_classes == 2:
        auc = float(roc_auc_score(y_val, probs_val[:, 1]))

    return {
        "names": names,
        "val_ce": float(best_val_loss),
        "val_auc": auc,
        "log_posteriors": log_posteriors,
        "probs_val": probs_val,
        "y_val": y_val,
        "probs_test": probs_test,
    }


class ResidualClassifierMLP(nn.Module):
    """Residual MLP for Paper 2 Section 3.2 two-sample classifier test."""

    def __init__(self, in_dim: int, width: int = 256, num_blocks: int = 3) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, width), nn.SiLU())
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(width, width),
                    nn.SiLU(),
                    nn.Dropout(0.05),
                    nn.Linear(width, width),
                    nn.SiLU(),
                )
                for _ in range(num_blocks)
            ]
        )
        self.head = nn.Linear(width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h).squeeze(-1)


def run_two_sample_classifier_test(
    real_data: np.ndarray,
    gen_data: np.ndarray,
    feature_indices: List[int],
    label: str = "all",
    seed: int = 42,
    device: str = "cuda",
    epochs: int = 40,
    batch_size: int = 8192,
    lr: float = 1e-3,
    verbose: bool = True,
) -> dict:
    """Paper 2 Sec. 3.2 two-sample residual MLP classifier test (real vs generated).

    Uses an exact 60/20/20 train/val/test split over equal counts of real and generated samples
    to avoid any overfitting bias in reported ROC AUC.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    rng = np.random.default_rng(seed)
    n = min(len(real_data), len(gen_data))
    r_sub = real_data[rng.permutation(len(real_data))[:n]][:, feature_indices]
    g_sub = gen_data[rng.permutation(len(gen_data))[:n]][:, feature_indices]

    # Split 60/20/20 independently on real and generated
    n_tr = int(0.6 * n)
    n_va = int(0.2 * n)

    X_tr = np.concatenate([r_sub[:n_tr], g_sub[:n_tr]], axis=0)
    y_tr = np.concatenate([np.zeros(n_tr), np.ones(n_tr)]).astype(np.float32)

    X_va = np.concatenate([r_sub[n_tr : n_tr + n_va], g_sub[n_tr : n_tr + n_va]], axis=0)
    y_va = np.concatenate([np.zeros(n_va), np.ones(n_va)]).astype(np.float32)

    X_te = np.concatenate([r_sub[n_tr + n_va :], g_sub[n_tr + n_va :]], axis=0)
    y_te = np.concatenate([np.zeros(n - n_tr - n_va), np.ones(n - n_tr - n_va)]).astype(np.float32)

    # Fit standardization strictly on training split
    mean = X_tr.mean(axis=0, dtype=np.float64)
    std = np.maximum(X_tr.std(axis=0, dtype=np.float64), 1e-8)

    X_tr_t = torch.from_numpy(((X_tr - mean) / std).astype(np.float32)).to(dev)
    y_tr_t = torch.from_numpy(y_tr).to(dev)
    X_va_t = torch.from_numpy(((X_va - mean) / std).astype(np.float32)).to(dev)
    y_va_t = torch.from_numpy(y_va).to(dev)
    X_te_t = torch.from_numpy(((X_te - mean) / std).astype(np.float32)).to(dev)

    model = ResidualClassifierMLP(in_dim=len(feature_indices), width=256, num_blocks=3).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0

    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(X_tr_t), device=dev)
        for s in range(0, len(X_tr_t), batch_size):
            idx = order[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        vsum = 0.0
        with torch.no_grad():
            for s in range(0, len(X_va_t), 32768):
                logits = model(X_va_t[s : s + 32768])
                vsum += float(loss_fn(logits, y_va_t[s : s + 32768]).item()) * len(logits)
        vloss = vsum / len(X_va_t)
        if vloss < best_val - 1e-6:
            best_val = vloss
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 10:
            break

    model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(X_te_t), 32768):
            preds.append(torch.sigmoid(model(X_te_t[s : s + 32768])).cpu().numpy())
    probs = np.concatenate(preds, axis=0)
    auc = float(roc_auc_score(y_te, probs))

    # Bootstrap 1-sigma CI on test ROC AUC (100 resamples)
    boot_aucs = []
    for _ in range(100):
        bidx = rng.integers(0, len(y_te), size=len(y_te))
        boot_aucs.append(roc_auc_score(y_te[bidx], probs[bidx]))
    auc_std = float(np.std(boot_aucs))

    if verbose:
        print(f"  [TwoSampleClf {label:20s}] test_AUC = {auc:.4f} +/- {auc_std:.4f} (best_val_bce={best_val:.5f})", flush=True)

    return {
        "label": label,
        "auc": auc,
        "auc_std": auc_std,
        "val_bce": float(best_val),
        "n_test_per_class": int(n - n_tr - n_va),
    }
