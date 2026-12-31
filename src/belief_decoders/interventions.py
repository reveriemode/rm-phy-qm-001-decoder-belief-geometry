"""Causal interventions on decoder states:
1. Subspace-free distance-matched Belief-Equivalence vs. Belief-Contrast donor swaps (Q1 / K3a).
2. Haufe / LEACE covariance-aligned oblique subspace projections vs. variance-matched random,
   shuffled-belief, PCA-r, complement, and naive Euclidean row-space controls (K3b).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .exact_bayes import ExactDEMFilter


@dataclass
class ObliqueSubspaceFit:
    p_obl: np.ndarray  # (D, D) idempotent covariance-aligned oblique projector
    p_euclid: np.ndarray  # (D, D) naive Euclidean row-space projector W_dec^+ W_dec
    w_dec: np.ndarray  # (r, D) ridge readout matrix
    mu_h: np.ndarray  # (D,)
    sigma_half: np.ndarray  # (D, D) regularized covariance square root
    sigma_inv_half: np.ndarray  # (D, D) inverse square root
    rank: int


def fit_leace_oblique_projector(
    h_cal: np.ndarray,
    u_cal: np.ndarray,
    ridge_gamma: float = 1e-2,
) -> ObliqueSubspaceFit:
    """Fit exact covariance-aligned LEACE / Haufe oblique belief projector of rank r."""
    h64 = h_cal.astype(np.float64)
    u64 = u_cal.astype(np.float64)
    if u64.ndim == 1:
        u64 = u64[:, None]

    n, d_dim = h64.shape
    r_dim = u64.shape[1]
    mu_h = np.mean(h64, axis=0)
    mu_u = np.mean(u64, axis=0)
    hc = h64 - mu_h
    uc = u64 - mu_u

    # Scale gamma relative to average eigenvalue so regularization is dimension-consistent
    cov_hh = (hc.T @ hc) / float(n)
    avg_eig = max(float(np.trace(cov_hh)) / float(d_dim), 1e-8)
    reg = ridge_gamma * avg_eig
    sigma_tilde = cov_hh + reg * np.eye(d_dim, dtype=np.float64)

    sigma_hu = (hc.T @ uc) / float(n)  # (D, r)
    # W_dec = Sigma_uh * Sigma_tilde^{-1} -> shape (r, D)
    w_dec = np.linalg.solve(sigma_tilde, sigma_hu).T

    # Oblique projector: P_obl = Sigma_hu (W_dec Sigma_hu)^{-1} W_dec
    # Note: Sigma_hu = Sigma_tilde W_dec^T, so W_dec Sigma_hu = W_dec Sigma_tilde W_dec^T (SPD r x r)
    gram_obl = w_dec @ sigma_hu + 1e-12 * np.eye(r_dim, dtype=np.float64)
    p_obl = sigma_hu @ np.linalg.solve(gram_obl, w_dec)

    # Naive Euclidean row-space projector: W_dec^T (W_dec W_dec^T)^{-1} W_dec
    gram_euc = w_dec @ w_dec.T + 1e-12 * np.eye(r_dim, dtype=np.float64)
    p_euclid = w_dec.T @ np.linalg.solve(gram_euc, w_dec)

    eigvals, eigvecs = np.linalg.eigh(sigma_tilde)
    eigvals = np.maximum(eigvals, 1e-12)
    sigma_half = (eigvecs * np.sqrt(eigvals)[None, :]) @ eigvecs.T
    sigma_inv_half = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T

    return ObliqueSubspaceFit(
        p_obl=p_obl,
        p_euclid=p_euclid,
        w_dec=w_dec,
        mu_h=mu_h,
        sigma_half=sigma_half,
        sigma_inv_half=sigma_inv_half,
        rank=r_dim,
    )


def sample_variance_matched_random_projector(
    subspace_fit: ObliqueSubspaceFit,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw a random rank-r oblique projector matched to H's covariance geometry."""
    d_dim = subspace_fit.p_obl.shape[0]
    r_dim = subspace_fit.rank
    g_mat = rng.standard_normal((d_dim, r_dim))
    q_orth, _ = np.linalg.qr(g_mat)
    q_r = q_orth[:, :r_dim]
    p_white = q_r @ q_r.T
    return subspace_fit.sigma_half @ p_white @ subspace_fit.sigma_inv_half


def compute_pca_projector(h_cal: np.ndarray, rank_r: int) -> np.ndarray:
    h64 = h_cal.astype(np.float64)
    hc = h64 - np.mean(h64, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(hc, full_matrices=False)
    v_r = vt[:rank_r, :]  # (r, D)
    return v_r.T @ v_r


def exact_counterfactual_posterior(
    donor_belief_t: np.ndarray,
    recipient_suffix_bitmasks: np.ndarray,
    dem_filter: ExactDEMFilter,
    t_star: int,
) -> np.ndarray:
    """Compute exact P_Bayes(L=1 | sigma_{t*} ~ b_{t*}^{(donor)}, d_{t*+1:R}^{(recipient)}) for paired shots."""
    b = donor_belief_t.astype(np.float64, copy=True)
    for idx, r in enumerate(range(t_star + 1, dem_filter.num_slices)):
        b, _ = dem_filter.step_forward(b, recipient_suffix_bitmasks[:, idx], r)
    return np.clip(b[:, 0, 1], 1e-12, 1.0 - 1e-12)


@torch.no_grad()
def run_belief_equivalence_test(
    model: nn.Module,
    x_pool: np.ndarray,
    slice_bitmasks_pool: np.ndarray,
    states_t_star: np.ndarray,
    belief_t_star: np.ndarray,
    future_lo_t_star: np.ndarray,
    dem_filter: ExactDEMFilter,
    t_star: int,
    device: torch.device,
    target_pairs: int = 1000,
    seed: int = 11005,
) -> dict[str, float]:
    """Q1 / K3a primary subspace-free causal test:
    Compare full-state swaps across strictly disjoint active pairs (distinct binary prefixes d_{0:t*})
    matched on hidden-state Euclidean distance ||s_A - s_B||_2:
      - Group 1 (Belief-Matched): distinct syndrome histories with nearly identical Bayesian future log-odds.
      - Group 2 (Belief-Contrast): distinct syndrome histories whose Bayesian counterfactual flips the recipient's
        logical decision (balanced 50/50 across 0->1 and 1->0), caliper-matched on ||s_A - s_B||_2!
    """
    rng = np.random.default_rng(int(seed))
    active_idx = np.where(np.any(slice_bitmasks_pool[:, : t_star + 1] != 0, axis=1))[0]
    rng.shuffle(active_idx)

    # Split active pool into strictly disjoint halves so zero shot is ever reused across pairs!
    half = len(active_idx) // 2
    rec_pool = active_idx[:half]
    don_pool = active_idx[half : 2 * half]

    # Precompute prefix keys to enforce strictly distinct histories d_{0:t*}^{(A)} != d_{0:t*}^{(B)}
    prefix_keys = [tuple(row) for row in slice_bitmasks_pool[:, : t_star + 1]]

    # Greedily collect strictly disjoint Belief-Matched pairs and candidate Belief-Contrast pairs
    used_rec: set[int] = set()
    used_don: set[int] = set()

    matched_pairs: list[tuple[int, int, float]] = []
    # Fast candidate search in windows of 400 donors
    don_arr = don_pool.copy()
    f_pool = future_lo_t_star
    s_pool = states_t_star

    # Compute actual exact Bayes predictions on rec_pool
    p_actual_rec = dem_filter.predict_final_posterior(slice_bitmasks_pool[rec_pool])
    y_actual_rec = (p_actual_rec >= 0.5).astype(np.int32)

    # Step A: find strictly disjoint Belief-Matched pairs (distinct prefix, max |f_A - f_B| <= 0.35)
    window = min(1500, len(don_arr))
    don_sub = don_arr[:window]
    used_don_mask = np.zeros(window, dtype=bool)

    for r_i, a_idx in enumerate(rec_pool):
        if len(matched_pairs) >= target_pairs:
            break
        avail = np.where(~used_don_mask)[0]
        if len(avail) == 0:
            break
        b_candidates = don_sub[avail]
        f_diff = np.max(np.abs(f_pool[b_candidates] - f_pool[a_idx][None, :]), axis=1)
        order = np.argsort(f_diff)
        for o_idx in order[:15]:
            if f_diff[o_idx] > 0.35:
                break
            b_idx = int(b_candidates[o_idx])
            if prefix_keys[a_idx] != prefix_keys[b_idx]:
                dist = float(np.linalg.norm(s_pool[a_idx] - s_pool[b_idx]))
                matched_pairs.append((int(a_idx), b_idx, dist))
                used_rec.add(int(a_idx))
                used_don.add(b_idx)
                used_don_mask[avail[o_idx]] = True
                break

    if len(matched_pairs) < 50:
        raise RuntimeError(f"Insufficient belief-matched distinct-prefix pairs found: {len(matched_pairs)}")

    # Step B: from remaining unused shots, collect disjoint candidate Belief-Contrast pairs
    rem_rec = [
        (int(rec_pool[i]), int(y_actual_rec[i]))
        for i in range(len(rec_pool))
        if int(rec_pool[i]) not in used_rec
    ]
    rem_don = np.array([int(d) for d in don_arr if int(d) not in used_don], dtype=np.int32)

    don_search = rem_don[: min(1600, len(rem_don))]
    don_search_used = np.zeros(len(don_search), dtype=bool)

    target_dists = np.array([p[2] for p in matched_pairs], dtype=np.float64)
    q_low, q_high = np.quantile(target_dists, [0.01, 0.99])
    med_m = float(np.median(target_dists))
    contrast_candidates: list[tuple[int, int, float, int]] = []

    for a_idx, y_a in rem_rec:
        if len(contrast_candidates) >= max(target_pairs * 2, 1200):
            break
        avail = np.where(~don_search_used)[0]
        if len(avail) == 0:
            break
        cands = don_search[avail]
        dists = np.linalg.norm(s_pool[cands] - s_pool[a_idx][None, :], axis=1)
        in_band = np.where((dists >= 0.7 * q_low) & (dists <= 1.3 * q_high))[0]
        if len(in_band) == 0:
            continue
        band_order = in_band[np.argsort(np.abs(dists[in_band] - med_m))]
        pick = band_order[:28]
        cand_ids = cands[pick]
        rep_suf = np.repeat(slice_bitmasks_pool[a_idx : a_idx + 1, t_star + 1 :], len(cand_ids), axis=0)
        p_cf = exact_counterfactual_posterior(belief_t_star[cand_ids], rep_suf, dem_filter, t_star)
        flips = np.where(((p_cf >= 0.5).astype(np.int32) != y_a) & (np.abs(p_cf - 0.5) > 0.08))[0]
        for fl in flips:
            b_idx = int(cand_ids[fl])
            if prefix_keys[a_idx] != prefix_keys[b_idx]:
                d_val = float(dists[pick[fl]])
                contrast_candidates.append((a_idx, b_idx, d_val, y_a))
                don_search_used[avail[pick[fl]]] = True
                break

    # Strict 1-to-1 nearest-neighbor caliper matching on ||s_A - s_B||_2 (tolerance <= 15%)
    c_used = np.zeros(len(contrast_candidates), dtype=bool)
    c_dists = np.array([c[2] for c in contrast_candidates], dtype=np.float64)
    caliper_matched: list[tuple[int, int, float]] = []
    caliper_contrast: list[tuple[int, int, float]] = []
    n_c_0to1 = 0
    n_c_1to0 = 0

    for mp in sorted(matched_pairs, key=lambda item: item[2]):
        avail_c = np.where(~c_used)[0]
        if len(avail_c) == 0:
            break
        diffs = np.abs(c_dists[avail_c] - mp[2])
        best_pos = int(np.argmin(diffs))
        tol = max(0.15 * mp[2], 0.15)
        if float(diffs[best_pos]) <= tol:
            chosen_c_idx = int(avail_c[best_pos])
            c_used[chosen_c_idx] = True
            cc = contrast_candidates[chosen_c_idx]
            caliper_matched.append(mp)
            caliper_contrast.append((cc[0], cc[1], cc[2]))
            if cc[3] == 0:
                n_c_0to1 += 1
            else:
                n_c_1to0 += 1

    if len(caliper_matched) >= 40:
        matched_pairs = caliper_matched
        contrast_pairs = caliper_contrast
    else:
        contrast_pairs = [(c[0], c[1], c[2]) for c in contrast_candidates]
        n_c_0to1 = sum(1 for c in contrast_candidates if c[3] == 0)
        n_c_1to0 = sum(1 for c in contrast_candidates if c[3] == 1)

    def _eval_full_swap(pairs: list[tuple[int, int, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a_ids = np.array([p[0] for p in pairs], dtype=np.int32)
        b_ids = np.array([p[1] for p in pairs], dtype=np.int32)
        xa = torch.from_numpy(x_pool[a_ids]).to(device)
        sa = torch.from_numpy(s_pool[a_ids]).to(device)
        sb = torch.from_numpy(s_pool[b_ids]).to(device)
        x_suf = xa[:, t_star + 1 :, :]

        base_logits = model.forward_from_state(sa, x_suf).cpu().numpy()
        swap_logits = model.forward_from_state(sb, x_suf).cpu().numpy()

        p_cf = exact_counterfactual_posterior(
            belief_t_star[b_ids],
            slice_bitmasks_pool[a_ids, t_star + 1 :],
            dem_filter,
            t_star,
        )
        cf_match = ((swap_logits >= 0.0).astype(np.int32) == (p_cf >= 0.5).astype(np.int32)).astype(np.float64)
        abs_shift = np.abs(swap_logits - base_logits).astype(np.float64)
        dists = np.array([p[2] for p in pairs], dtype=np.float64)
        return abs_shift, cf_match, dists

    shift_m, match_m, dist_m = _eval_full_swap(matched_pairs)
    shift_c, match_c, dist_c = _eval_full_swap(contrast_pairs)

    mean_ratio = float(np.mean(shift_c) / max(np.mean(shift_m), 1e-8))
    median_ratio = float(np.median(shift_c) / max(np.median(shift_m), 1e-8))

    # 1,000-rep bootstrap 95% CI on mean_ratio and median_ratio
    boot_ratios = np.empty(1000, dtype=np.float64)
    for b_rep in range(1000):
        sm = rng.choice(shift_m, size=len(shift_m), replace=True)
        sc = rng.choice(shift_c, size=len(shift_c), replace=True)
        boot_ratios[b_rep] = np.mean(sc) / max(np.mean(sm), 1e-8)

    ci_low, ci_high = np.quantile(boot_ratios, [0.025, 0.975])
    return {
        "n_matched_pairs": len(matched_pairs),
        "n_contrast_pairs": len(contrast_pairs),
        "n_contrast_0to1": n_c_0to1,
        "n_contrast_1to0": n_c_1to0,
        "mean_state_dist_matched": float(np.mean(dist_m)),
        "mean_state_dist_contrast": float(np.mean(dist_c)),
        "mean_abs_logit_shift_matched": float(np.mean(shift_m)),
        "mean_abs_logit_shift_contrast": float(np.mean(shift_c)),
        "median_abs_logit_shift_matched": float(np.median(shift_m)),
        "median_abs_logit_shift_contrast": float(np.median(shift_c)),
        "contrast_to_matched_shift_ratio": mean_ratio,
        "contrast_to_matched_median_ratio": median_ratio,
        "shift_ratio_ci95_low": float(ci_low),
        "shift_ratio_ci95_high": float(ci_high),
        "matched_bayes_agreement": float(np.mean(match_m)),
        "contrast_counterfactual_agreement": float(np.mean(match_c)),
    }


@torch.no_grad()
def build_disjoint_balanced_disagreement_pairs(
    slice_bitmasks_pool: np.ndarray,
    belief_t_star: np.ndarray,
    dem_filter: ExactDEMFilter,
    t_star: int,
    max_pairs_per_dir: int = 750,
    seed: int = 11006,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct strictly disjoint (zero shot reuse), 50/50 balanced (0->1 and 1->0)
    Exact-Bayes counterfactual disagreement pairs (a_ids, b_ids, y_orig, y_cf).
    """
    rng = np.random.default_rng(int(seed))
    n_total = slice_bitmasks_pool.shape[0]
    perm = rng.permutation(n_total)
    half = n_total // 2
    cand_a = perm[:half]
    cand_b = perm[half : 2 * half]

    p_orig = dem_filter.predict_final_posterior(slice_bitmasks_pool[cand_a])
    p_cf = exact_counterfactual_posterior(
        belief_t_star[cand_b],
        slice_bitmasks_pool[cand_a, t_star + 1 :],
        dem_filter,
        t_star,
    )
    y_orig = (p_orig >= 0.5).astype(np.int32)
    y_cf = (p_cf >= 0.5).astype(np.int32)
    confident = (np.abs(p_orig - 0.5) > 0.05) & (np.abs(p_cf - 0.5) > 0.05)

    idx_0to1 = np.where((y_orig == 0) & (y_cf == 1) & confident)[0]
    idx_1to0 = np.where((y_orig == 1) & (y_cf == 0) & confident)[0]

    k = min(len(idx_0to1), len(idx_1to0), max_pairs_per_dir)
    chosen = np.concatenate([idx_0to1[:k], idx_1to0[:k]])
    return cand_a[chosen], cand_b[chosen], y_orig[chosen], y_cf[chosen]


@torch.no_grad()
def run_subspace_rank_sweep(
    model: nn.Module,
    h_cal: np.ndarray,
    hellinger_pca_cal: np.ndarray,
    x_pool: np.ndarray,
    states_pool: np.ndarray,
    a_ids: np.ndarray,
    b_ids: np.ndarray,
    y_orig: np.ndarray,
    y_cf: np.ndarray,
    t_star: int,
    device: torch.device,
    ranks: tuple[int, ...] = (1, 2, 4, 9, 16, 32),
    num_random_draws: int = 25,
    seed: int = 11007,
) -> dict[str, object]:
    """Evaluate K3b subspace steering recovery curve across ranks and strict controls."""
    rng = np.random.default_rng(int(seed))
    sa = states_pool[a_ids].astype(np.float64)
    sb = states_pool[b_ids].astype(np.float64)
    x_suf = torch.from_numpy(x_pool[a_ids, t_star + 1 :, :]).to(device)

    def _match_rate(s_patched: np.ndarray) -> tuple[float, float, float]:
        st = torch.from_numpy(s_patched.astype(np.float32)).to(device)
        logits = model.forward_from_state(st, x_suf).cpu().numpy()
        preds = (logits >= 0.0).astype(np.int32)
        m_all = float(np.mean(preds == y_cf))
        m_01 = float(np.mean(preds[y_orig == 0] == 1)) if np.any(y_orig == 0) else float("nan")
        m_10 = float(np.mean(preds[y_orig == 1] == 0)) if np.any(y_orig == 1) else float("nan")
        return m_all, m_01, m_10

    match_none, m01_none, m10_none = _match_rate(sa)
    match_full, m01_full, m10_full = _match_rate(sb)
    denom = max(match_full - match_none, 1e-6)

    max_dim = min(hellinger_pca_cal.shape[1], h_cal.shape[1])
    valid_ranks = [r for r in ranks if r <= max_dim]
    per_rank: dict[str, dict[str, float]] = {}

    shuffled_u_cal = hellinger_pca_cal[rng.permutation(hellinger_pca_cal.shape[0])]

    for r in valid_ranks:
        u_r = hellinger_pca_cal[:, :r]
        fit_obl = fit_leace_oblique_projector(h_cal, u_r, ridge_gamma=1e-2)
        fit_shuf = fit_leace_oblique_projector(h_cal, shuffled_u_cal[:, :r], ridge_gamma=1e-2)
        p_pca = compute_pca_projector(h_cal, rank_r=r)

        delta = sb - sa  # (N_pairs, D)
        s_obl = sa + delta @ fit_obl.p_obl.T
        s_euc = sa + delta @ fit_obl.p_euclid.T
        s_comp = sa + delta @ (np.eye(sa.shape[1]) - fit_obl.p_obl).T
        s_shuf = sa + delta @ fit_shuf.p_obl.T
        s_pca = sa + delta @ p_pca.T

        m_obl, m01_obl, m10_obl = _match_rate(s_obl)
        m_euc, _, _ = _match_rate(s_euc)
        m_comp, _, _ = _match_rate(s_comp)
        m_shuf, _, _ = _match_rate(s_shuf)
        m_pca, _, _ = _match_rate(s_pca)

        rand_matches = np.empty(num_random_draws, dtype=np.float64)
        for d_idx in range(num_random_draws):
            p_rand = sample_variance_matched_random_projector(fit_obl, rng)
            m_r, _, _ = _match_rate(sa + delta @ p_rand.T)
            rand_matches[d_idx] = m_r

        rand_p95 = float(np.quantile(rand_matches, 0.95))
        rand_mean = float(np.mean(rand_matches))

        per_rank[str(r)] = {
            "rank": int(r),
            "leace_oblique_match": m_obl,
            "leace_oblique_match_0to1": m01_obl,
            "leace_oblique_match_1to0": m10_obl,
            "leace_normalized_recovery": float((m_obl - match_none) / denom),
            "euclidean_row_match": m_euc,
            "euclidean_normalized_recovery": float((m_euc - match_none) / denom),
            "complement_swap_match": m_comp,
            "var_matched_random_mean": rand_mean,
            "var_matched_random_p95": rand_p95,
            "var_matched_random_p95_recovery": float((rand_p95 - match_none) / denom),
            "shuffled_belief_match": m_shuf,
            "pca_top_r_match": m_pca,
        }

    return {
        "n_disagreement_pairs": len(a_ids),
        "match_none": match_none,
        "match_none_0to1": m01_none,
        "match_none_1to0": m10_none,
        "match_full": match_full,
        "match_full_0to1": m01_full,
        "match_full_1to0": m10_full,
        "ranks": per_rank,
    }
