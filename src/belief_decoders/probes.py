"""Linear, logistic/KL, and nonlinear MLP belief-geometry probes, strata, and selectivity controls."""

from __future__ import annotations

import copy
import hashlib

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from torch import nn


def compute_strata_masks(
    slice_bitmasks: np.ndarray,
    entropy_bits: np.ndarray,
    t: int,
) -> dict[str, np.ndarray]:
    """Return boolean shot masks for the 4 pre-registered RQ1 strata at slice t."""
    n = slice_bitmasks.shape[0]
    all_mask = np.ones(n, dtype=bool)
    active_mask = np.any(slice_bitmasks[:, : t + 1] != 0, axis=1)
    ambiguous_mask = entropy_bits > 0.10
    if t >= 2:
        recent_silent = (slice_bitmasks[:, t] == 0) & (slice_bitmasks[:, t - 1] == 0)
        early_active = np.any(slice_bitmasks[:, : t - 1] != 0, axis=1)
        pure_memory = recent_silent & early_active
    else:
        pure_memory = np.zeros(n, dtype=bool)
    return {
        "all": all_mask,
        "active": active_mask,
        "ambiguous": ambiguous_mask,
        "pure_memory": pure_memory,
    }


def uniform_r2_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute uniform-mean (unweighted across live targets), median, and min out-of-sample R^2."""
    yt = np.atleast_2d(y_true.astype(np.float64))
    yp = np.atleast_2d(y_pred.astype(np.float64))
    if yt.shape[0] == 1 and yt.shape[1] > 1 and y_true.ndim == 1:
        yt = yt.T
        yp = yp.T

    if yt.shape[0] < 10:
        return {"mean_r2": float("nan"), "median_r2": float("nan"), "min_r2": float("nan"), "n_live_dims": 0}

    ss_tot = np.sum((yt - np.mean(yt, axis=0, keepdims=True)) ** 2, axis=0)
    ss_res = np.sum((yt - yp) ** 2, axis=0)
    live = ss_tot > 1e-9 * yt.shape[0]
    if not np.any(live):
        return {"mean_r2": float("nan"), "median_r2": float("nan"), "min_r2": float("nan"), "n_live_dims": 0}

    r2_dims = 1.0 - ss_res[live] / ss_tot[live]
    return {
        "mean_r2": float(np.mean(r2_dims)),
        "median_r2": float(np.median(r2_dims)),
        "min_r2": float(np.min(r2_dims)),
        "n_live_dims": int(np.sum(live)),
    }


class StandardizedRidgeProbe:
    def __init__(self, alphas: np.ndarray | None = None) -> None:
        if alphas is None:
            alphas = np.logspace(-3, 4, 15)
        self.scaler = StandardScaler()
        self.ridge = RidgeCV(alphas=alphas)

    def fit(self, x_cal: np.ndarray, y_cal: np.ndarray) -> StandardizedRidgeProbe:
        xs = self.scaler.fit_transform(x_cal.astype(np.float64))
        self.ridge.fit(xs, y_cal.astype(np.float64))
        return self

    def predict(self, x_eval: np.ndarray) -> np.ndarray:
        xs = self.scaler.transform(x_eval.astype(np.float64))
        return self.ridge.predict(xs)


class TwoLayerMLPProbe(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def fit_and_predict_mlp_probe(
    x_cal: np.ndarray,
    y_cal: np.ndarray,
    x_test: np.ndarray,
    seed: int = 0,
    hidden_dim: int = 256,
    max_epochs: int = 35,
    batch_size: int = 512,
) -> np.ndarray:
    """Fit a weight-decayed, early-stopped 2-layer MLP regressor on calibration data."""
    torch.manual_seed(int(seed))
    yc = y_cal.astype(np.float32)
    is_1d = yc.ndim == 1
    if is_1d:
        yc = yc[:, None]

    scaler_x = StandardScaler()
    xc = scaler_x.fit_transform(x_cal.astype(np.float64)).astype(np.float32)
    xt = scaler_x.transform(x_test.astype(np.float64)).astype(np.float32)

    y_mean = np.mean(yc, axis=0, keepdims=True)
    y_std = np.maximum(np.std(yc, axis=0, keepdims=True), 1e-5)
    yc_norm = (yc - y_mean) / y_std

    n = xc.shape[0]
    n_train = int(0.85 * n)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    tr_idx, va_idx = perm[:n_train], perm[n_train:]

    probe = TwoLayerMLPProbe(xc.shape[1], yc.shape[1], hidden_dim=hidden_dim)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-3)

    x_tr = torch.from_numpy(xc[tr_idx])
    y_tr = torch.from_numpy(yc_norm[tr_idx])
    x_va = torch.from_numpy(xc[va_idx])
    y_va = torch.from_numpy(yc_norm[va_idx])

    best_va = float("inf")
    best_w = copy.deepcopy(probe.state_dict())
    patience = 6
    stale = 0

    for _ in range(max_epochs):
        probe.train()
        order = rng.permutation(n_train)
        for s in range(0, n_train, batch_size):
            idx_b = order[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            pred = probe(x_tr[idx_b])
            loss = torch.mean((pred - y_tr[idx_b]) ** 2)
            loss.backward()
            opt.step()

        probe.eval()
        with torch.no_grad():
            va_loss = float(torch.mean((probe(x_va) - y_va) ** 2).item())
        if va_loss < best_va - 1e-5:
            best_va = va_loss
            best_w = copy.deepcopy(probe.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    probe.load_state_dict(best_w)
    probe.eval()
    with torch.no_grad():
        pred_norm = probe(torch.from_numpy(xt)).numpy()
    pred = pred_norm * y_std + y_mean
    return pred[:, 0] if is_1d else pred


def fit_logistic_kl_probe(
    x_cal: np.ndarray,
    p_cal: np.ndarray,
    x_test: np.ndarray,
    p_test: np.ndarray,
    eval_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Tail-safe linear-to-logistic readout minimizing soft binary cross-entropy against exact probabilities."""
    scaler = StandardScaler()
    xc = torch.from_numpy(scaler.fit_transform(x_cal.astype(np.float64)).astype(np.float32))
    xt = torch.from_numpy(scaler.transform(x_test.astype(np.float64)).astype(np.float32))

    pc = p_cal.astype(np.float32)
    pt = p_test.astype(np.float64)
    if pc.ndim == 1:
        pc = pc[:, None]
        pt = pt[:, None]

    pc_t = torch.from_numpy(np.clip(pc, 1e-7, 1.0 - 1e-7))
    layer = nn.Linear(xc.shape[1], pc.shape[1])
    opt = torch.optim.LBFGS(layer.parameters(), lr=0.5, max_iter=60, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        logits = layer(xc)
        # Soft BCE + tiny L2 weight decay
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, pc_t)
        reg = 1e-4 * torch.sum(layer.weight**2)
        loss = bce + reg
        loss.backward()
        return loss

    opt.step(closure)

    with torch.no_grad():
        logits_test = layer(xt).numpy().astype(np.float64)
    p_hat = 1.0 / (1.0 + np.exp(-np.clip(logits_test, -30.0, 30.0)))

    if eval_mask is not None:
        pt = pt[eval_mask]
        p_hat = p_hat[eval_mask]

    if pt.shape[0] < 10:
        return {"mean_kl": float("nan"), "kl_pseudo_r2": float("nan"), "brier": float("nan")}

    eps = 1e-12
    pt_c = np.clip(pt, eps, 1.0 - eps)
    ph_c = np.clip(p_hat, eps, 1.0 - eps)
    p_bar = np.clip(np.mean(pt_c, axis=0, keepdims=True), eps, 1.0 - eps)

    kl_model = pt_c * np.log(pt_c / ph_c) + (1.0 - pt_c) * np.log((1.0 - pt_c) / (1.0 - ph_c))
    kl_null = pt_c * np.log(pt_c / p_bar) + (1.0 - pt_c) * np.log((1.0 - pt_c) / (1.0 - p_bar))

    mean_kl_dims = np.mean(kl_model, axis=0)
    null_kl_dims = np.mean(kl_null, axis=0)
    live = null_kl_dims > 1e-9
    pseudo_r2 = float(np.mean(1.0 - mean_kl_dims[live] / null_kl_dims[live])) if np.any(live) else float("nan")
    brier = float(np.mean((pt - p_hat) ** 2))
    return {
        "mean_kl": float(np.mean(mean_kl_dims)),
        "kl_pseudo_r2": pseudo_r2,
        "brier": brier,
    }


def prefix_hash_control_targets(
    slice_bitmasks_prefix: np.ndarray,
    y_reference: np.ndarray,
    seed: int = 17,
) -> np.ndarray:
    """Hewitt & Liang (EMNLP 2019) prefix-level control task:
    Assigns a deterministic pseudo-random target vector matched to y_reference's empirical distribution
    strictly as a function of the discrete observation prefix d_{0:t}.
    """
    y_ref = y_reference.astype(np.float32)
    is_1d = y_ref.ndim == 1
    if is_1d:
        y_ref = y_ref[:, None]

    n_ref, n_dims = y_ref.shape
    n_shots = slice_bitmasks_prefix.shape[0]
    sorted_cols = np.sort(y_ref, axis=0)
    out = np.empty((n_shots, n_dims), dtype=np.float32)
    salt = str(seed).encode("ascii")

    for i in range(n_shots):
        raw_bytes = slice_bitmasks_prefix[i].astype(np.int32).tobytes()
        for d in range(n_dims):
            digest = hashlib.blake2b(
                raw_bytes + salt + d.to_bytes(2, "little"),
                digest_size=8,
            ).digest()
            u_int = int.from_bytes(digest, "little")
            q_idx = u_int % n_ref
            out[i, d] = sorted_cols[q_idx, d]

    return out[:, 0] if is_1d else out


def fit_hellinger_pca(
    hellinger_cal: np.ndarray,
    hellinger_test: np.ndarray,
    n_components: int = 32,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit PCA strictly on calibration Hellinger sqrt(b_t) over live support columns."""
    live_cols = np.var(hellinger_cal, axis=0) > 1e-12
    h_cal_live = hellinger_cal[:, live_cols]
    h_test_live = hellinger_test[:, live_cols]
    k = min(n_components, h_cal_live.shape[1], h_cal_live.shape[0] - 1)
    pca = PCA(n_components=k, random_state=0)
    z_cal = pca.fit_transform(h_cal_live).astype(np.float32)
    z_test = pca.transform(h_test_live).astype(np.float32)
    var_explained = float(np.sum(pca.explained_variance_ratio_))
    return z_cal, z_test, var_explained
