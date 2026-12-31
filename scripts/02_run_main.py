"""Checkpointed, resumable Gate-4 Main Study runner (seeds 20000+)."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from belief_decoders.circuits import CircuitSpec, build_circuit, extract_layout, sample_batch
from belief_decoders.exact_bayes import ExactDEMFilter, MWPMBaseline, summarize_belief_slice
from belief_decoders.interventions import (
    build_disjoint_balanced_disagreement_pairs,
    fit_leace_oblique_projector,
    run_belief_equivalence_test,
    run_subspace_rank_sweep,
)
from belief_decoders.models import build_decoder
from belief_decoders.probes import (
    StandardizedRidgeProbe,
    compute_strata_masks,
    fit_and_predict_mlp_probe,
    fit_hellinger_pca,
    fit_logistic_kl_probe,
    prefix_hash_control_targets,
    uniform_r2_summary,
)
from belief_decoders.train import predict_logits_and_states, train_streaming_decoder


def release_accelerator_cache() -> None:
    gc.collect()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def compute_output_kl_and_brier(logits: np.ndarray, p_exact: np.ndarray) -> tuple[float, float]:
    p_hat = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -30.0, 30.0)))
    eps = 1e-12
    pe = np.clip(p_exact.astype(np.float64), eps, 1.0 - eps)
    ph = np.clip(p_hat, eps, 1.0 - eps)
    kl = pe * np.log(pe / ph) + (1.0 - pe) * np.log((1.0 - pe) / (1.0 - ph))
    brier = (pe - ph) ** 2
    return float(np.mean(kl)), float(np.mean(brier))


def stabilizer_relabeling_spread(
    h_cal: np.ndarray,
    h_test: np.ndarray,
    b_cal: np.ndarray,
    b_test: np.ndarray,
    active_mask: np.ndarray,
) -> dict[str, float]:
    """Check sensitivity of cumulative logical log-odds R^2 under ell_t -> ell_t ^ pi_{t+1, s}."""
    n_states = b_cal.shape[1]
    m_bits = round(np.log2(n_states)) if n_states > 1 else 0
    r2_vals: list[float] = []
    state_idx = np.arange(n_states, dtype=np.int32)

    for s_bit in range(-1, m_bits):
        if s_bit == -1:
            p1_cal = np.sum(b_cal[:, :, 1], axis=1)
            p1_test = np.sum(b_test[:, :, 1], axis=1)
        else:
            flip = ((state_idx >> s_bit) & 1) == 1
            p1_cal = np.sum(b_cal[:, ~flip, 1], axis=1) + np.sum(b_cal[:, flip, 0], axis=1)
            p1_test = np.sum(b_test[:, ~flip, 1], axis=1) + np.sum(b_test[:, flip, 0], axis=1)
        p1_cal = np.clip(p1_cal.astype(np.float64), 1e-12, 1.0 - 1e-12)
        p1_test = np.clip(p1_test.astype(np.float64), 1e-12, 1.0 - 1e-12)
        lam_cal = np.clip(np.log(p1_cal / (1.0 - p1_cal)), -6.0, 6.0)
        lam_test = np.clip(np.log(p1_test / (1.0 - p1_test)), -6.0, 6.0)
        pred = StandardizedRidgeProbe().fit(h_cal, lam_cal).predict(h_test)
        r2_vals.append(uniform_r2_summary(lam_test[active_mask], pred[active_mask])["mean_r2"])

    return {
        "default_tmin_r2": float(r2_vals[0]),
        "relabel_min_r2": float(min(r2_vals)),
        "relabel_max_r2": float(max(r2_vals)),
        "relabel_mean_r2": float(np.mean(r2_vals)),
    }


def build_shared_cell_cache(
    spec: CircuitSpec,
    t_star: int,
    sz: dict[str, int],
    ds_seeds: dict[str, int],
    cell_offset: int,
    need_all_slices: bool = False,
) -> dict[str, object]:
    """Precompute deterministic splits, exact/graphlike filters, MWPM predictions, and raw-history baselines once per (circuit, p) cell."""
    circuit = build_circuit(spec)
    layout = extract_layout(circuit)
    filt_exact = ExactDEMFilter.from_circuit(circuit, layout, decompose_errors=False)
    filt_graph = ExactDEMFilter.from_circuit(circuit, layout, decompose_errors=True)
    mwpm = MWPMBaseline(circuit)

    _, val_y, val_x, _ = sample_batch(circuit, layout, sz["val_shots"], seed=ds_seeds["val_base"] + cell_offset)
    _, cal_y, cal_x, cal_bm = sample_batch(circuit, layout, sz["cal_shots"], seed=ds_seeds["cal_base"] + cell_offset)
    test_raw, test_y, test_x, test_bm = sample_batch(
        circuit, layout, sz["test_shots"], seed=ds_seeds["test_base"] + cell_offset
    )
    _, _, pool_x, pool_bm = sample_batch(circuit, layout, sz["pool_shots"], seed=ds_seeds["pool_base"] + cell_offset)

    # Panel of 64 active suffixes for t_star (and per bulk slice if flagship)
    _, _, _, panel_bm = sample_batch(circuit, layout, 1024, seed=ds_seeds["panel_base"] + cell_offset)
    slices_to_extract = list(range(1, layout.num_slices - 1)) if need_all_slices else [t_star]

    alpha_panels: dict[int, np.ndarray] = {}
    alpha_panels_graph: dict[int, np.ndarray] = {}
    for sl in slices_to_extract:
        act_suf = np.where(np.any(panel_bm[:, sl + 1 :] != 0, axis=1))[0]
        if len(act_suf) < sz["panel_futures"]:
            act_suf = np.arange(sz["panel_futures"])
        suf = panel_bm[act_suf[: sz["panel_futures"]], sl + 1 :]
        alpha_panels[sl] = filt_exact.backward_suffix_likelihoods(suf, t_star=sl)
        alpha_panels_graph[sl] = filt_graph.backward_suffix_likelihoods(suf, t_star=sl)

    p_exact_test = filt_exact.predict_final_posterior(test_bm)
    p_graph_test = filt_graph.predict_final_posterior(test_bm)
    pred_mwpm_std = mwpm.decode_std(test_raw)
    pred_mwpm_corr = mwpm.decode_corr(test_raw)

    b_cal_dict = filt_exact.extract_round_beliefs(cal_bm, slices_to_extract)
    b_test_dict = filt_exact.extract_round_beliefs(test_bm, slices_to_extract)
    bg_cal_dict = filt_graph.extract_round_beliefs(cal_bm, [t_star])
    bg_test_dict = filt_graph.extract_round_beliefs(test_bm, [t_star])

    sum_cal_t = summarize_belief_slice(b_cal_dict[t_star], alpha_panel=alpha_panels[t_star])
    sum_test_t = summarize_belief_slice(b_test_dict[t_star], alpha_panel=alpha_panels[t_star])
    sum_g_cal_t = summarize_belief_slice(bg_cal_dict[t_star], alpha_panel=alpha_panels_graph[t_star])
    sum_g_test_t = summarize_belief_slice(bg_test_dict[t_star], alpha_panel=alpha_panels_graph[t_star])

    strata_t = compute_strata_masks(test_bm, sum_test_t["entropy_bits"], t=t_star)

    # Precompute raw-history & myopic-2 controls once per cell!
    f_cal = sum_cal_t["future_log_odds"]
    f_test = sum_test_t["future_log_odds"]
    raw_cal = cal_x[:, : t_star + 1, :].reshape(cal_x.shape[0], -1)
    raw_test = test_x[:, : t_star + 1, :].reshape(test_x.shape[0], -1)
    myo_cal = cal_x[:, t_star - 1 : t_star + 1, :].reshape(cal_x.shape[0], -1)
    myo_test = test_x[:, t_star - 1 : t_star + 1, :].reshape(test_x.shape[0], -1)

    pred_rawhist_ridge = StandardizedRidgeProbe().fit(raw_cal, f_cal).predict(raw_test)
    pred_rawhist_mlp = fit_and_predict_mlp_probe(raw_cal, f_cal, raw_test, seed=39001 + cell_offset)
    pred_myopic2_mlp = fit_and_predict_mlp_probe(myo_cal, f_cal, myo_test, seed=39101 + cell_offset)

    raw_controls_by_stratum: dict[str, dict[str, float]] = {}
    for s_name, mask in strata_t.items():
        raw_controls_by_stratum[s_name] = {
            "n_shots": int(np.sum(mask)),
            "rawhist_ridge_r2": uniform_r2_summary(f_test[mask], pred_rawhist_ridge[mask])["mean_r2"],
            "rawhist_mlp_r2": uniform_r2_summary(f_test[mask], pred_rawhist_mlp[mask])["mean_r2"],
            "myopic2_mlp_r2": uniform_r2_summary(f_test[mask], pred_myopic2_mlp[mask])["mean_r2"],
        }

    b_pool_t = filt_exact.extract_round_beliefs(pool_bm, [t_star])[t_star]
    sum_pool_t = summarize_belief_slice(b_pool_t, alpha_panel=alpha_panels[t_star])

    return {
        "spec": spec,
        "circuit": circuit,
        "layout": layout,
        "filt_exact": filt_exact,
        "filt_graph": filt_graph,
        "mwpm": mwpm,
        "val_x": val_x,
        "val_y": val_y,
        "cal_x": cal_x,
        "cal_y": cal_y,
        "cal_bm": cal_bm,
        "test_raw": test_raw,
        "test_x": test_x,
        "test_y": test_y,
        "test_bm": test_bm,
        "pool_x": pool_x,
        "pool_bm": pool_bm,
        "alpha_panels": alpha_panels,
        "p_exact_test": p_exact_test,
        "p_graph_test": p_graph_test,
        "pred_mwpm_std": pred_mwpm_std,
        "pred_mwpm_corr": pred_mwpm_corr,
        "b_cal_dict": b_cal_dict,
        "b_test_dict": b_test_dict,
        "sum_cal_t": sum_cal_t,
        "sum_test_t": sum_test_t,
        "sum_g_cal_t": sum_g_cal_t,
        "sum_g_test_t": sum_g_test_t,
        "strata_t": strata_t,
        "raw_controls_by_stratum": raw_controls_by_stratum,
        "b_pool_t": b_pool_t,
        "sum_pool_t": sum_pool_t,
    }


@torch.no_grad()
def evaluate_causal_tf_kv_bypass(
    model: torch.nn.Module,
    h_cal_layer1: np.ndarray,
    hellinger_pca_cal: np.ndarray,
    pool_x: np.ndarray,
    pool_bm: np.ndarray,
    b_pool_t: np.ndarray,
    filt_exact: ExactDEMFilter,
    t_star: int,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    """Contrast single-token patching at t* (KV attention bypass) vs full-prefix 0..t* swap in UntiedCausalTransformer."""
    a_ids, b_ids, _, y_cf = build_disjoint_balanced_disagreement_pairs(
        slice_bitmasks_pool=pool_bm[20000:],
        belief_t_star=b_pool_t[20000:],
        dem_filter=filt_exact,
        t_star=t_star,
        max_pairs_per_dir=500,
        seed=seed,
    )
    px = pool_x[20000:]
    xa = torch.from_numpy(px[a_ids]).to(device)
    xb = torch.from_numpy(px[b_ids]).to(device)

    logits_none, acts_a = model.forward_all_layers(xa)
    _, acts_b = model.forward_all_layers(xb)

    logits_full_prefix = model.forward_with_intervention(
        xa, acts_b, t_star=t_star, mode="full_prefix_all_layers"
    )
    logits_single_tok_all = model.forward_with_intervention(
        xa, acts_b, t_star=t_star, mode="single_token_all_layers"
    )

    # Also test rank-16 LEACE oblique patch on layer-1 token t* alone
    fit16 = fit_leace_oblique_projector(h_cal_layer1, hellinger_pca_cal[:, :16], ridge_gamma=1e-2)
    h1_a = acts_a[2][:, t_star, :].cpu().numpy().astype(np.float64)
    h1_b = acts_b[2][:, t_star, :].cpu().numpy().astype(np.float64)
    h1_patched = torch.from_numpy((h1_a + (h1_b - h1_a) @ fit16.p_obl.T).astype(np.float32)).to(device)
    logits_single_subspace = model.forward_patch_at_layer(xa, t_star=t_star, patched_vec=h1_patched, layer_idx=1)

    m_none = float(np.mean((logits_none.cpu().numpy() >= 0.0).astype(np.int32) == y_cf))
    m_full_pref = float(np.mean((logits_full_prefix.cpu().numpy() >= 0.0).astype(np.int32) == y_cf))
    m_single_all = float(np.mean((logits_single_tok_all.cpu().numpy() >= 0.0).astype(np.int32) == y_cf))
    m_single_sub = float(np.mean((logits_single_subspace.cpu().numpy() >= 0.0).astype(np.int32) == y_cf))

    return {
        "n_pairs": len(a_ids),
        "match_none": m_none,
        "match_full_prefix_0_to_tstar": m_full_pref,
        "match_single_token_tstar_all_layers": m_single_all,
        "match_single_token_tstar_rank16_layer1": m_single_sub,
    }


def run_standard_cell_seed(
    run_id: str,
    block_name: str,
    cache: dict[str, object],
    arch: str,
    seed: int,
    d_model: int,
    tr_cfg: dict[str, object],
    sz: dict[str, int],
    t_star: int,
    is_flagship: bool = False,
    eval_loop_counts: list[int] | None = None,
) -> dict[str, object]:
    t0 = time.perf_counter()
    spec: CircuitSpec = cache["spec"]  # type: ignore[assignment]
    layout = cache["layout"]
    val_x = cache["val_x"]
    val_y = cache["val_y"]
    cal_x = cache["cal_x"]
    cal_bm = cache["cal_bm"]
    test_x = cache["test_x"]
    test_y = cache["test_y"]
    test_bm = cache["test_bm"]
    pool_x = cache["pool_x"]
    pool_bm = cache["pool_bm"]
    filt_exact: ExactDEMFilter = cache["filt_exact"]  # type: ignore[assignment]

    torch.manual_seed(int(seed) + 50000)
    init_model = build_decoder(
        arch,
        input_dim=val_x.shape[2],
        m_max=layout.max_spatial_slots,
        d_model=d_model,
        k_loops=int(tr_cfg["k_loops_default"]),
    )

    model = build_decoder(
        arch,
        input_dim=val_x.shape[2],
        m_max=layout.max_spatial_slots,
        d_model=d_model,
        k_loops=int(tr_cfg["k_loops_default"]),
    )
    n_params = int(sum(p.numel() for p in model.parameters()))
    rand_loops = (2, 3, 4) if (is_flagship and arch in ("looped_tf", "gated_looped_tf") and eval_loop_counts) else None

    train_res = train_streaming_decoder(
        model=model,
        specs=[spec],
        val_x=val_x,
        val_y=val_y,
        train_seed=seed,
        num_steps=int(tr_cfg["num_steps"]),
        batch_size=int(tr_cfg["batch_size"]),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
        eval_every=int(tr_cfg["eval_every"]),
        random_k_loops=rand_loops,
    )
    device = torch.device(train_res.device_used)
    init_model.to(device)

    slices_needed = list(range(1, layout.num_slices - 1)) if is_flagship else [t_star]
    test_logits, test_states = predict_logits_and_states(model, test_x, device=device, target_slices=slices_needed)
    _, cal_states = predict_logits_and_states(model, cal_x, device=device, target_slices=slices_needed)
    _, init_cal_states = predict_logits_and_states(init_model, cal_x, device=device, target_slices=slices_needed)
    _, init_test_states = predict_logits_and_states(init_model, test_x, device=device, target_slices=slices_needed)

    p_exact = cache["p_exact_test"]
    p_graph = cache["p_graph_test"]
    y_u8 = test_y.astype(np.uint8)
    pred_neural = (test_logits >= 0.0).astype(np.uint8)
    pred_exact = (p_exact >= 0.5).astype(np.uint8)
    pred_graph = (p_graph >= 0.5).astype(np.uint8)
    pred_mwpm_std = cache["pred_mwpm_std"]
    pred_mwpm_corr = cache["pred_mwpm_corr"]

    out_kl, out_brier = compute_output_kl_and_brier(test_logits, p_exact)

    # RQ4: Hyperedge disagreement alignment & hyperedge residual R^2
    disagree_eg = pred_exact != pred_graph
    n_eg_disagree = int(np.sum(disagree_eg))
    if n_eg_disagree >= 10:
        neural_sides_exact = float(np.mean(pred_neural[disagree_eg] == pred_exact[disagree_eg]))
        mwpm_corr_sides_exact = float(np.mean(pred_mwpm_corr[disagree_eg] == pred_exact[disagree_eg]))
        exact_acc_on_disagree = float(np.mean(pred_exact[disagree_eg] == y_u8[disagree_eg]))
    else:
        neural_sides_exact = float("nan")
        mwpm_corr_sides_exact = float("nan")
        exact_acc_on_disagree = float("nan")

    sum_cal_t = cache["sum_cal_t"]
    sum_test_t = cache["sum_test_t"]
    sum_g_cal_t = cache["sum_g_cal_t"]
    sum_g_test_t = cache["sum_g_test_t"]
    strata_t = cache["strata_t"]

    h_cal = cal_states[t_star]
    h_test = test_states[t_star]
    hi_cal = init_cal_states[t_star]
    hi_test = init_test_states[t_star]

    f_cal = sum_cal_t["future_log_odds"]
    f_test = sum_test_t["future_log_odds"]

    ridge_probe = StandardizedRidgeProbe().fit(h_cal, f_cal)
    pred_ridge_f = ridge_probe.predict(h_test)
    pred_init_f = StandardizedRidgeProbe().fit(hi_cal, f_cal).predict(hi_test)
    pred_mlp_f = fit_and_predict_mlp_probe(h_cal, f_cal, h_test, seed=seed + 101)

    ctrl_cal = prefix_hash_control_targets(cal_bm[:, : t_star + 1], f_cal[:, :8], seed=seed + 202)
    ctrl_test = prefix_hash_control_targets(test_bm[:, : t_star + 1], f_cal[:, :8], seed=seed + 202)
    pred_ctrl = StandardizedRidgeProbe().fit(h_cal, ctrl_cal).predict(h_test)

    hel_pca_cal, hel_pca_test, hel_var = fit_hellinger_pca(sum_cal_t["hellinger"], sum_test_t["hellinger"], 32)
    pred_hel16 = StandardizedRidgeProbe().fit(h_cal, hel_pca_cal[:, :16]).predict(h_test)
    pred_carry_q = StandardizedRidgeProbe().fit(h_cal, sum_cal_t["carry_marginals"]).predict(h_test)

    # Hyperedge residual probing (Delta f_t^hyper = f_exact - f_graphlike)
    df_hyper_cal = f_cal - sum_g_cal_t["future_log_odds"]
    df_hyper_test = f_test - sum_g_test_t["future_log_odds"]
    act_mask = strata_t["active"]
    if float(np.var(df_hyper_test[act_mask])) > 1e-7:
        pred_df_h = StandardizedRidgeProbe().fit(h_cal, df_hyper_cal).predict(h_test)
        pred_df_init = StandardizedRidgeProbe().fit(hi_cal, df_hyper_cal).predict(hi_test)
        r2_hyper_trained = uniform_r2_summary(df_hyper_test[act_mask], pred_df_h[act_mask])["mean_r2"]
        r2_hyper_init = uniform_r2_summary(df_hyper_test[act_mask], pred_df_init[act_mask])["mean_r2"]
    else:
        r2_hyper_trained = 0.0
        r2_hyper_init = 0.0

    probing_by_stratum: dict[str, dict[str, float]] = {}
    for s_name, mask in strata_t.items():
        kl_res = fit_logistic_kl_probe(h_cal, sum_cal_t["future_probs"], h_test, sum_test_t["future_probs"], mask)
        r2_lin = uniform_r2_summary(f_test[mask], pred_ridge_f[mask])["mean_r2"]
        r2_mlp = uniform_r2_summary(f_test[mask], pred_mlp_f[mask])["mean_r2"]
        probing_by_stratum[s_name] = {
            **cache["raw_controls_by_stratum"][s_name],
            "ridge_trained_r2": r2_lin,
            "mlp_trained_r2": r2_mlp,
            "linearity_ratio": float(r2_lin / max(r2_mlp, 1e-6)) if not np.isnan(r2_lin) else float("nan"),
            "ridge_init_r2": uniform_r2_summary(f_test[mask], pred_init_f[mask])["mean_r2"],
            "selectivity_hash_r2": uniform_r2_summary(ctrl_test[mask], pred_ctrl[mask])["mean_r2"],
            "hellinger_pca16_r2": uniform_r2_summary(hel_pca_test[mask, :16], pred_hel16[mask])["mean_r2"],
            "carry_marginals_r2": uniform_r2_summary(sum_test_t["carry_marginals"][mask], pred_carry_q[mask])["mean_r2"],
            "kl_pseudo_r2": kl_res["kl_pseudo_r2"],
            "mean_kl": kl_res["mean_kl"],
        }

    relabel_info = stabilizer_relabeling_spread(
        h_cal, h_test, cache["b_cal_dict"][t_star], cache["b_test_dict"][t_star], act_mask
    )

    # RQ3 Causal Interventions
    causal_result: dict[str, object] = {}
    if getattr(model, "is_markov_bottleneck", False):
        _, pool_st_dict = predict_logits_and_states(model, pool_x, device=device, target_slices=[t_star])
        pool_states = pool_st_dict[t_star]
        k3a = run_belief_equivalence_test(
            model=model,
            x_pool=pool_x[:30000],
            slice_bitmasks_pool=pool_bm[:30000],
            states_t_star=pool_states[:30000],
            belief_t_star=cache["b_pool_t"][:30000],
            future_lo_t_star=cache["sum_pool_t"]["future_log_odds"][:30000],
            dem_filter=filt_exact,
            t_star=t_star,
            device=device,
            target_pairs=sz["equivalence_target_pairs"],
            seed=seed + 303,
        )
        a_ids, b_ids, y_orig, y_cf = build_disjoint_balanced_disagreement_pairs(
            slice_bitmasks_pool=pool_bm[30000:],
            belief_t_star=cache["b_pool_t"][30000:],
            dem_filter=filt_exact,
            t_star=t_star,
            max_pairs_per_dir=sz["disagreement_pairs_per_dir"],
            seed=seed + 404,
        )
        k3b = run_subspace_rank_sweep(
            model=model,
            h_cal=h_cal,
            hellinger_pca_cal=hel_pca_cal,
            x_pool=pool_x[30000:],
            states_pool=pool_states[30000:],
            a_ids=a_ids,
            b_ids=b_ids,
            y_orig=y_orig,
            y_cf=y_cf,
            t_star=t_star,
            device=device,
            ranks=(1, 2, 4, 9, 16, 32),
            num_random_draws=sz["random_subspace_draws"],
            seed=seed + 505,
        )
        causal_result = {"mode": "markov_bottleneck", "belief_equivalence": k3a, "subspace_sweep": k3b}
    elif is_flagship and arch == "causal_tf":
        with torch.no_grad():
            # Extract layer-1 activations at t_star on cal_x
            h_cal_l1_list = []
            for s in range(0, cal_x.shape[0], 2048):
                _, acts = model.forward_all_layers(torch.from_numpy(cal_x[s : s + 2048]).to(device))
                h_cal_l1_list.append(acts[2][:, t_star, :].cpu().numpy())
            h_cal_l1 = np.concatenate(h_cal_l1_list, axis=0)
        kv_res = evaluate_causal_tf_kv_bypass(
            model=model,
            h_cal_layer1=h_cal_l1,
            hellinger_pca_cal=hel_pca_cal,
            pool_x=pool_x,
            pool_bm=pool_bm,
            b_pool_t=cache["b_pool_t"],
            filt_exact=filt_exact,
            t_star=t_star,
            device=device,
            seed=seed + 606,
        )
        causal_result = {"mode": "distributed_kv_bypass", "kv_bypass": kv_res}

    # Optional Flagship Diagnostics: slice trajectory (t=1..R-1), cross-round transfer, and test-time loop scaling
    slice_trajectory: dict[str, dict[str, float]] = {}
    cross_round_transfer: dict[str, float] = {}
    loop_scaling: dict[str, dict[str, float]] = {}

    if is_flagship:
        # Fit stationary probe on logical belief lambda_t at t=3 and transfer across t' in 2..7
        sum_cal_by_sl: dict[int, dict[str, np.ndarray]] = {}
        sum_test_by_sl: dict[int, dict[str, np.ndarray]] = {}
        for sl in slices_needed:
            sc_sl = summarize_belief_slice(cache["b_cal_dict"][sl], alpha_panel=cache["alpha_panels"][sl])
            st_sl = summarize_belief_slice(cache["b_test_dict"][sl], alpha_panel=cache["alpha_panels"][sl])
            sum_cal_by_sl[sl] = sc_sl
            sum_test_by_sl[sl] = st_sl
            masks_sl = compute_strata_masks(test_bm, st_sl["entropy_bits"], t=sl)
            act_sl = masks_sl["active"]
            pm_sl = masks_sl["pure_memory"]

            pr_tr = StandardizedRidgeProbe().fit(cal_states[sl], sc_sl["future_log_odds"]).predict(test_states[sl])
            pr_in = StandardizedRidgeProbe().fit(init_cal_states[sl], sc_sl["future_log_odds"]).predict(
                init_test_states[sl]
            )
            slice_trajectory[str(sl)] = {
                "active_ridge_r2": uniform_r2_summary(st_sl["future_log_odds"][act_sl], pr_tr[act_sl])["mean_r2"],
                "active_init_r2": uniform_r2_summary(st_sl["future_log_odds"][act_sl], pr_in[act_sl])["mean_r2"],
                "pure_memory_ridge_r2": uniform_r2_summary(st_sl["future_log_odds"][pm_sl], pr_tr[pm_sl])["mean_r2"],
            }

        if 3 in cal_states:
            # Stationary logical log-odds probe fit at t=3 transferred across bulk slices 2..7
            stat_probe = StandardizedRidgeProbe().fit(cal_states[3], sum_cal_by_sl[3]["lambda_logical"])
            for sl_eval in [2, 3, 4, 5, 6, 7]:
                if sl_eval in test_states:
                    masks_ev = compute_strata_masks(test_bm, sum_test_by_sl[sl_eval]["entropy_bits"], t=sl_eval)
                    pred_trf = stat_probe.predict(test_states[sl_eval])
                    cross_round_transfer[f"3_to_{sl_eval}"] = uniform_r2_summary(
                        sum_test_by_sl[sl_eval]["lambda_logical"][masks_ev["active"]],
                        pred_trf[masks_ev["active"]],
                    )["mean_r2"]

        if arch in ("looped_tf", "gated_looped_tf") and eval_loop_counts:
            for k_val in eval_loop_counts:
                k_logits, k_states_test = predict_logits_and_states(
                    model, test_x, device=device, target_slices=[t_star], k_loops=k_val
                )
                _, k_states_cal = predict_logits_and_states(
                    model, cal_x, device=device, target_slices=[t_star], k_loops=k_val
                )
                k_ler = float(np.mean((k_logits >= 0.0).astype(np.uint8) != y_u8))
                k_kl, _ = compute_output_kl_and_brier(k_logits, p_exact)
                k_pred_f = StandardizedRidgeProbe().fit(k_states_cal[t_star], f_cal).predict(k_states_test[t_star])
                k_r2 = uniform_r2_summary(f_test[act_mask], k_pred_f[act_mask])["mean_r2"]
                loop_scaling[str(k_val)] = {"k_loops": k_val, "ler": k_ler, "output_kl": k_kl, "active_ridge_r2": k_r2}

    return {
        "run_id": run_id,
        "block": block_name,
        "circuit": spec.name,
        "family": spec.family,
        "distance": spec.distance,
        "rounds": spec.rounds,
        "noise_p": spec.noise_p,
        "t_star": t_star,
        "arch": arch,
        "d_model": d_model,
        "n_params": n_params,
        "seed": seed,
        "wall_seconds": time.perf_counter() - t0,
        "training": {
            "device": train_res.device_used,
            "best_step": train_res.best_step,
            "best_val_ler": train_res.best_val_ler,
            "train_seconds": train_res.wall_seconds,
        },
        "decoding": {
            "ler_exact_bayes": float(np.mean(pred_exact != y_u8)),
            "ler_graphlike_bayes": float(np.mean(pred_graph != y_u8)),
            "ler_mwpm_corr": float(np.mean(pred_mwpm_corr != y_u8)),
            "ler_mwpm_std": float(np.mean(pred_mwpm_std != y_u8)),
            "ler_neural": float(np.mean(pred_neural != y_u8)),
            "output_kl_to_exact": out_kl,
            "output_brier_to_exact": out_brier,
        },
        "rq4_hyperedges": {
            "n_exact_vs_graphlike_disagree": n_eg_disagree,
            "exact_acc_on_disagree": exact_acc_on_disagree,
            "neural_sides_with_exact": neural_sides_exact,
            "mwpm_corr_sides_with_exact": mwpm_corr_sides_exact,
            "hyperedge_residual_r2_trained": r2_hyper_trained,
            "hyperedge_residual_r2_init": r2_hyper_init,
        },
        "rq1_probing": probing_by_stratum,
        "hellinger_pca32_var_explained": hel_var,
        "stabilizer_relabeling": relabel_info,
        "rq3_causal": causal_result,
        "slice_trajectory": slice_trajectory,
        "cross_round_transfer": cross_round_transfer,
        "loop_scaling": loop_scaling,
    }


def export_interactive_showcase(
    root: Path,
    cache: dict[str, object],
    arch_models: dict[str, tuple[torch.nn.Module, torch.device]],
    t_star: int,
) -> None:
    """Export 20 real held-out surface-code test shots with round-by-round ExactBayes, GraphlikeBayes,
    and probed GRU / Looped-TF logical beliefs for the interactive GitHub Pages instrument.
    """
    test_x = cache["test_x"]
    test_y = cache["test_y"]
    test_bm = cache["test_bm"]
    cal_x = cache["cal_x"]
    cal_bm = cache["cal_bm"]
    layout = cache["layout"]
    filt_exact: ExactDEMFilter = cache["filt_exact"]  # type: ignore[assignment]
    filt_graph: ExactDEMFilter = cache["filt_graph"]  # type: ignore[assignment]

    all_slices = list(range(layout.num_slices))
    b_exact_all = filt_exact.extract_round_beliefs(test_bm[:512], all_slices)
    b_graph_all = filt_graph.extract_round_beliefs(test_bm[:512], all_slices)
    b_cal_all = filt_exact.extract_round_beliefs(cal_bm[:4000], all_slices)

    # Pick 20 interesting active ambiguous/multi-event shots (including hyperedge disagreement shots!)
    p_ex_fin = b_exact_all[layout.num_slices - 1][:, 0, 1]
    p_gr_fin = b_graph_all[layout.num_slices - 1][:, 0, 1]
    disagree = np.where((p_ex_fin >= 0.5) != (p_gr_fin >= 0.5))[0]
    active_multi = np.where(np.sum(test_bm[:512] > 0, axis=1) >= 3)[0]
    chosen_ids: list[int] = []
    for idx in list(disagree[:10]) + list(active_multi[:25]):
        if int(idx) not in chosen_ids:
            chosen_ids.append(int(idx))
        if len(chosen_ids) == 20:
            break

    model_trajs: dict[str, np.ndarray] = {}
    for m_name, (mod, dev) in arch_models.items():
        _, cal_st = predict_logits_and_states(mod, cal_x[:4000], device=dev, target_slices=all_slices)
        _, tst_st = predict_logits_and_states(mod, test_x[:512], device=dev, target_slices=all_slices)
        preds_m = np.zeros((len(chosen_ids), layout.num_slices), dtype=np.float64)
        for sl in all_slices:
            p_cal_sl = np.clip(b_cal_all[sl][:, :, 1].sum(axis=1), 1e-6, 1.0 - 1e-6)
            lam_cal_sl = np.clip(np.log(p_cal_sl / (1.0 - p_cal_sl)), -6.0, 6.0)
            pr = StandardizedRidgeProbe().fit(cal_st[sl], lam_cal_sl).predict(tst_st[sl][chosen_ids])
            preds_m[:, sl] = 1.0 / (1.0 + np.exp(-np.clip(pr, -12.0, 12.0)))
        model_trajs[m_name] = preds_m

    shots_payload = []
    for row_i, s_id in enumerate(chosen_ids):
        ex_curve = [round(float(b_exact_all[sl][s_id, :, 1].sum()), 4) for sl in all_slices]
        gr_curve = [round(float(b_graph_all[sl][s_id, :, 1].sum()), 4) for sl in all_slices]
        det_counts = [int(np.sum(test_x[s_id, sl, : layout.max_spatial_slots])) for sl in all_slices]
        slot_events = [
            [int(v) for v in test_x[s_id, sl, : layout.max_spatial_slots]] for sl in all_slices
        ]
        entry = {
            "shot_index": int(s_id),
            "true_logical_flip": int(test_y[s_id]),
            "hyperedge_disagreement": bool((ex_curve[-1] >= 0.5) != (gr_curve[-1] >= 0.5)),
            "detector_counts_per_slice": det_counts,
            "slot_events": slot_events,
            "exact_bayes_p": ex_curve,
            "graphlike_bayes_p": gr_curve,
            "t_star": t_star,
        }
        for m_name, arr in model_trajs.items():
            entry[f"{m_name}_probed_p"] = [round(float(x), 4) for x in arr[row_i]]
        shots_payload.append(entry)

    out_path = root / "results" / "main" / "interactive_showcase.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"circuit": "surf_d3_R8_p0.0100", "shots": shots_payload}, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/main_study.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / args.config).read_text())
    runs_dir = root / "results" / "main" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    sz = cfg["sample_sizes"]
    tr_cfg = cfg["training"]
    ds_seeds = cfg["dataset_seeds"]

    # ---------------- BLOCK A: Flagship Surface Code Grid ----------------
    ba = cfg["block_a_surface_flagship"]
    showcase_models: dict[str, tuple[torch.nn.Module, torch.device]] = {}
    flagship_cache: dict[str, object] | None = None

    for c_idx, cell in enumerate(ba["cells"]):
        p_val = float(cell["noise_p"])
        is_flag = bool(cell["flagship"])
        spec = CircuitSpec(ba["family"], int(ba["distance"]), int(ba["rounds"]), p_val)
        pending = [
            (arch, int(sd))
            for arch in ba["architectures"]
            for sd in cell["seeds"]
            if not (runs_dir / f"blockA_{spec.name}_{arch}_s{sd}.json").exists()
        ]
        if not pending and not (is_flag and not (root / "results" / "main" / "interactive_showcase.json").exists()):
            continue

        print(f"[Block A] Building cell cache for {spec.name} ({len(pending)} runs pending)...")
        cache = build_shared_cell_cache(
            spec=spec,
            t_star=int(ba["t_star"]),
            sz=sz,
            ds_seeds=ds_seeds,
            cell_offset=100 + c_idx * 10,
            need_all_slices=is_flag,
        )
        if is_flag:
            flagship_cache = cache

        for arch in ba["architectures"]:
            for sd in cell["seeds"]:
                run_id = f"blockA_{spec.name}_{arch}_s{sd}"
                out_file = runs_dir / f"{run_id}.json"
                if out_file.exists():
                    continue
                print(f"  -> Running {run_id}...")
                rec = run_standard_cell_seed(
                    run_id=run_id,
                    block_name="block_a_surface",
                    cache=cache,
                    arch=arch,
                    seed=int(sd),
                    d_model=int(tr_cfg["d_model"]),
                    tr_cfg=tr_cfg,
                    sz=sz,
                    t_star=int(ba["t_star"]),
                    is_flagship=is_flag,
                    eval_loop_counts=ba["eval_loop_counts_on_flagship"] if is_flag else None,
                )
                out_file.write_text(json.dumps(rec, indent=2) + "\n")
                release_accelerator_cache()

        # Train quick showcase reference on first seed if interactive_showcase.json missing
        if is_flag and not (root / "results" / "main" / "interactive_showcase.json").exists():
            for arch in ["gru", "looped_tf"]:
                mod = build_decoder(
                    arch,
                    input_dim=cache["val_x"].shape[2],
                    m_max=cache["layout"].max_spatial_slots,
                    d_model=int(tr_cfg["d_model"]),
                    k_loops=int(tr_cfg["k_loops_default"]),
                )
                tres = train_streaming_decoder(
                    model=mod,
                    specs=[spec],
                    val_x=cache["val_x"],
                    val_y=cache["val_y"],
                    train_seed=int(cell["seeds"][0]),
                    num_steps=int(tr_cfg["num_steps"]),
                    batch_size=int(tr_cfg["batch_size"]),
                    lr=float(tr_cfg["lr"]),
                )
                showcase_models[arch] = (mod, torch.device(tres.device_used))
            if flagship_cache is not None:
                export_interactive_showcase(root, flagship_cache, showcase_models, t_star=int(ba["t_star"]))

    # ---------------- BLOCK B: Repetition Graphlike Controls ----------------
    bb = cfg["block_b_repetition_controls"]
    b_offset = 300
    for d_val in bb["distances"]:
        for p_val in bb["noise_ps"]:
            b_offset += 7
            spec = CircuitSpec(bb["family"], int(d_val), int(bb["rounds"]), float(p_val))
            pending = [
                (arch, int(sd))
                for arch in bb["architectures"]
                for sd in bb["seeds"]
                if not (runs_dir / f"blockB_{spec.name}_{arch}_s{sd}.json").exists()
            ]
            if not pending:
                continue
            print(f"[Block B] Building cell cache for {spec.name} ({len(pending)} runs pending)...")
            cache = build_shared_cell_cache(
                spec=spec,
                t_star=int(bb["t_star"]),
                sz=sz,
                ds_seeds=ds_seeds,
                cell_offset=b_offset,
                need_all_slices=False,
            )
            for arch, sd in pending:
                run_id = f"blockB_{spec.name}_{arch}_s{sd}"
                print(f"  -> Running {run_id}...")
                rec = run_standard_cell_seed(
                    run_id=run_id,
                    block_name="block_b_repetition",
                    cache=cache,
                    arch=arch,
                    seed=sd,
                    d_model=int(tr_cfg["d_model"]),
                    tr_cfg=tr_cfg,
                    sz=sz,
                    t_star=int(bb["t_star"]),
                    is_flagship=False,
                )
                (runs_dir / f"{run_id}.json").write_text(json.dumps(rec, indent=2) + "\n")
                release_accelerator_cache()

    # ---------------- BLOCK C: Mixed-R Training -> Zero-Shot OOD Depth Generalization ----------------
    bc = cfg["block_c_length_generalization"]
    eval_caches_c: dict[int, dict[str, object]] = {}
    pending_c = [
        (arch, int(sd))
        for arch in bc["architectures"]
        for sd in bc["seeds"]
        if not (runs_dir / f"blockC_varR_{arch}_s{sd}.json").exists()
    ]
    if pending_c:
        print(f"[Block C] Preparing evaluation caches across R in {bc['eval_rounds']}...")
        for r_val in bc["eval_rounds"]:
            sp_r = CircuitSpec(bc["family"], int(bc["distance"]), int(r_val), float(bc["noise_p"]))
            c_r = build_circuit(sp_r)
            lay_r = extract_layout(c_r)
            fe_r = ExactDEMFilter.from_circuit(c_r, lay_r, decompose_errors=False)
            mw_r = MWPMBaseline(c_r)
            t_mid = int(r_val) // 2
            cal_raw, cal_y, cal_x, cal_bm = sample_batch(c_r, lay_r, 12000, seed=36000 + int(r_val))
            tst_raw, tst_y, tst_x, tst_bm = sample_batch(c_r, lay_r, 20000, seed=37000 + int(r_val))
            p_ex = fe_r.predict_final_posterior(tst_bm)
            pr_mw = mw_r.decode_std(tst_raw)
            b_cal_mid = fe_r.extract_round_beliefs(cal_bm, [t_mid])[t_mid]
            b_tst_mid = fe_r.extract_round_beliefs(tst_bm, [t_mid])[t_mid]
            eval_caches_c[int(r_val)] = {
                "spec": sp_r,
                "layout": lay_r,
                "t_mid": t_mid,
                "cal_x": cal_x,
                "tst_x": tst_x,
                "tst_y": tst_y,
                "tst_bm": tst_bm,
                "p_exact": p_ex,
                "pred_mwpm_std": pr_mw,
                "sum_cal_mid": summarize_belief_slice(b_cal_mid),
                "sum_tst_mid": summarize_belief_slice(b_tst_mid),
                " cal_raw": cal_raw,
                "cal_y": cal_y,
            }

        train_specs_c = [
            CircuitSpec(bc["family"], int(bc["distance"]), int(r_tr), float(bc["noise_p"]))
            for r_tr in bc["train_rounds_pool"]
        ]
        val_ref = eval_caches_c[8]

        for arch, sd in pending_c:
            run_id = f"blockC_varR_{arch}_s{sd}"
            print(f"  -> Running {run_id}...")
            t_c0 = time.perf_counter()
            mod = build_decoder(
                arch,
                input_dim=val_ref["tst_x"].shape[2],
                m_max=val_ref["layout"].max_spatial_slots,
                d_model=int(tr_cfg["d_model"]),
                k_loops=int(tr_cfg["k_loops_default"]),
            )
            tres = train_streaming_decoder(
                model=mod,
                specs=train_specs_c,
                val_x=val_ref["cal_x"],
                val_y=val_ref["cal_y"],
                train_seed=sd,
                num_steps=3000,
                batch_size=int(tr_cfg["batch_size"]),
                lr=float(tr_cfg["lr"]),
            )
            dev = torch.device(tres.device_used)

            # Fit stationary logical log-odds probe ONLY at in-distribution R=8 (t_mid=4)
            _, cal8_st = predict_logits_and_states(mod, eval_caches_c[8]["cal_x"], device=dev, target_slices=[4])
            probe_r8 = StandardizedRidgeProbe().fit(cal8_st[4], eval_caches_c[8]["sum_cal_mid"]["lambda_logical"])

            per_round_eval: dict[str, dict[str, float]] = {}
            for r_val in bc["eval_rounds"]:
                ec = eval_caches_c[int(r_val)]
                t_mid = int(ec["t_mid"])
                lg, st_t = predict_logits_and_states(mod, ec["tst_x"], device=dev, target_slices=[t_mid])
                _, st_c = predict_logits_and_states(mod, ec["cal_x"], device=dev, target_slices=[t_mid])
                y_u8 = ec["tst_y"].astype(np.uint8)
                ler_n = float(np.mean((lg >= 0.0).astype(np.uint8) != y_u8))
                ler_ex = float(np.mean((ec["p_exact"] >= 0.5).astype(np.uint8) != y_u8))
                ler_mw = float(np.mean(ec["pred_mwpm_std"] != y_u8))
                kl_v, _ = compute_output_kl_and_brier(lg, ec["p_exact"])

                masks_r = compute_strata_masks(ec["tst_bm"], ec["sum_tst_mid"]["entropy_bits"], t=t_mid)
                act_r = masks_r["active"]
                lam_tst = ec["sum_tst_mid"]["lambda_logical"]
                pred_trf = probe_r8.predict(st_t[t_mid])
                pred_refit = StandardizedRidgeProbe().fit(st_c[t_mid], ec["sum_cal_mid"]["lambda_logical"]).predict(
                    st_t[t_mid]
                )
                per_round_eval[str(r_val)] = {
                    "rounds": int(r_val),
                    "is_ood": int(r_val) not in bc["train_rounds_pool"],
                    "ler_exact_bayes": ler_ex,
                    "ler_mwpm_std": ler_mw,
                    "ler_neural": ler_n,
                    "output_kl": kl_v,
                    "transferred_r8_probe_r2": uniform_r2_summary(lam_tst[act_r], pred_trf[act_r])["mean_r2"],
                    "refit_probe_r2": uniform_r2_summary(lam_tst[act_r], pred_refit[act_r])["mean_r2"],
                }

            rec_c = {
                "run_id": run_id,
                "block": "block_c_length_gen",
                "arch": arch,
                "seed": sd,
                "train_rounds_pool": bc["train_rounds_pool"],
                "wall_seconds": time.perf_counter() - t_c0,
                "eval_by_rounds": per_round_eval,
            }
            (runs_dir / f"{run_id}.json").write_text(json.dumps(rec_c, indent=2) + "\n")
            release_accelerator_cache()

    # ---------------- BLOCK D: Hidden Width Capacity Sweep ----------------
    bd = cfg["block_d_width_sweep"]
    spec_d = CircuitSpec(bd["family"], int(bd["distance"]), int(bd["rounds"]), float(bd["noise_p"]))
    pending_d = [
        (int(w), int(sd))
        for w in bd["widths"]
        for sd in bd["seeds"]
        if not (runs_dir / f"blockD_w{w}_s{sd}.json").exists()
    ]
    if pending_d:
        cache_d = flagship_cache or build_shared_cell_cache(
            spec=spec_d,
            t_star=int(bd["t_star"]),
            sz=sz,
            ds_seeds=ds_seeds,
            cell_offset=500,
            need_all_slices=False,
        )
        for w, sd in pending_d:
            run_id = f"blockD_w{w}_s{sd}"
            print(f"  -> Running {run_id}...")
            rec_d = run_standard_cell_seed(
                run_id=run_id,
                block_name="block_d_width",
                cache=cache_d,
                arch=bd["arch"],
                seed=sd,
                d_model=w,
                tr_cfg=tr_cfg,
                sz=sz,
                t_star=int(bd["t_star"]),
                is_flagship=False,
            )
            (runs_dir / f"{run_id}.json").write_text(json.dumps(rec_d, indent=2) + "\n")
            release_accelerator_cache()

    print("All Main-Study runs complete.")


if __name__ == "__main__":
    main()
