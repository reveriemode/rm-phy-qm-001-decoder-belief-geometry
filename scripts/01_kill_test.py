"""Pre-registered Gate-3 Kill Test runner (seeds 11001..11999)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from belief_decoders.circuits import CircuitSpec, build_circuit, extract_layout, sample_batch
from belief_decoders.exact_bayes import ExactDEMFilter, MWPMBaseline, summarize_belief_slice
from belief_decoders.interventions import (
    build_disjoint_balanced_disagreement_pairs,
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


def paired_ratio_ci95(err_num: np.ndarray, err_den: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(err_num)
    ratio = float(np.mean(err_num) / max(np.mean(err_den), 1e-9))
    boots = np.empty(2000, dtype=np.float64)
    for b in range(2000):
        idx = rng.integers(0, n, size=n)
        boots[b] = np.mean(err_num[idx]) / max(np.mean(err_den[idx]), 1e-9)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return ratio, float(lo), float(hi)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/kill_test.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / args.config).read_text())
    t0 = time.perf_counter()

    c_cfg = cfg["circuit"]
    seeds = cfg["seeds"]
    tr_cfg = cfg["training"]
    sz = cfg["sample_sizes"]
    th = cfg["thresholds"]
    t_star = int(c_cfg["t_star"])

    spec = CircuitSpec(
        family=c_cfg["family"],
        distance=int(c_cfg["distance"]),
        rounds=int(c_cfg["rounds"]),
        noise_p=float(c_cfg["noise_p"]),
    )
    circuit = build_circuit(spec)
    layout = extract_layout(circuit)
    filt_exact = ExactDEMFilter.from_circuit(circuit, layout, decompose_errors=False)
    filt_graph = ExactDEMFilter.from_circuit(circuit, layout, decompose_errors=True)
    mwpm = MWPMBaseline(circuit)

    # Fixed future suffix panel (64 active suffixes)
    _, _, _, panel_bm_all = sample_batch(circuit, layout, 512, seed=int(seeds["panel"]))
    active_suf = np.where(np.any(panel_bm_all[:, t_star + 1 :] != 0, axis=1))[0]
    chosen_suf = panel_bm_all[active_suf[: int(sz["panel_futures"])], t_star + 1 :]
    alpha_panel = filt_exact.backward_suffix_likelihoods(chosen_suf, t_star=t_star)

    # Validation, Calibration, Test, and Counterfactual Pool splits
    _, val_y, val_x, _ = sample_batch(circuit, layout, int(sz["val_shots"]), seed=int(seeds["val"]))
    _, _cal_y, cal_x, cal_bm = sample_batch(circuit, layout, int(sz["cal_shots"]), seed=int(seeds["cal"]))
    test_raw, test_y, test_x, test_bm = sample_batch(circuit, layout, int(sz["test_shots"]), seed=int(seeds["test"]))
    _, _, pool_x, pool_bm = sample_batch(circuit, layout, int(sz["pool_shots"]), seed=int(seeds["pool"]))

    # Untrained Init baseline model
    torch.manual_seed(int(seeds["untrained_init"]))
    init_model = build_decoder(tr_cfg["arch"], input_dim=val_x.shape[2], m_max=layout.max_spatial_slots, d_model=int(tr_cfg["d_model"]))

    # Train GRU strictly on streaming Stim binary final logical labels
    model = build_decoder(tr_cfg["arch"], input_dim=val_x.shape[2], m_max=layout.max_spatial_slots, d_model=int(tr_cfg["d_model"]))
    train_res = train_streaming_decoder(
        model=model,
        specs=[spec],
        val_x=val_x,
        val_y=val_y,
        train_seed=int(seeds["train"]),
        num_steps=int(tr_cfg["num_steps"]),
        batch_size=int(tr_cfg["batch_size"]),
        lr=float(tr_cfg["lr"]),
        weight_decay=float(tr_cfg["weight_decay"]),
        eval_every=int(tr_cfg["eval_every"]),
    )
    device = torch.device(train_res.device_used)
    init_model.to(device)

    # K0.3 Splice equivalence check on trained model
    with torch.no_grad():
        xa_t = torch.from_numpy(test_x[:32]).to(device)
        xb_t = torch.from_numpy(test_x[32:64]).to(device)
        _, sb_list = model.forward_with_states(xb_t)
        l_patch = model.forward_from_state(sb_list[t_star], xa_t[:, t_star + 1 :, :])
        l_splice = model(torch.cat([xb_t[:, : t_star + 1, :], xa_t[:, t_star + 1 :, :]], dim=1))
        splice_max_err = float(torch.max(torch.abs(l_patch - l_splice)).item())

    # Test decoding accuracy against 4-rung classical/exact ladder
    test_logits, test_states = predict_logits_and_states(model, test_x, device=device, target_slices=[t_star])
    _, cal_states = predict_logits_and_states(model, cal_x, device=device, target_slices=[t_star])
    _, init_cal_states = predict_logits_and_states(init_model, cal_x, device=device, target_slices=[t_star])
    _, init_test_states = predict_logits_and_states(init_model, test_x, device=device, target_slices=[t_star])

    p_exact_test = filt_exact.predict_final_posterior(test_bm)
    p_graph_test = filt_graph.predict_final_posterior(test_bm)
    y_u8 = test_y.astype(np.uint8)
    err_neural = ((test_logits >= 0.0).astype(np.uint8) != y_u8).astype(np.float64)
    err_mwpm_std = (mwpm.decode_std(test_raw) != y_u8).astype(np.float64)
    err_mwpm_corr = (mwpm.decode_corr(test_raw) != y_u8).astype(np.uint8).astype(np.float64)
    err_exact = ((p_exact_test >= 0.5).astype(np.uint8) != y_u8).astype(np.float64)
    err_graph = ((p_graph_test >= 0.5).astype(np.uint8) != y_u8).astype(np.float64)

    ler_ratio, ler_ratio_lo, ler_ratio_hi = paired_ratio_ci95(err_neural, err_mwpm_std, seed=11)

    # Exact belief summaries at t_star
    b_cal = filt_exact.extract_round_beliefs(cal_bm, [t_star])[t_star]
    b_test = filt_exact.extract_round_beliefs(test_bm, [t_star])[t_star]
    sum_cal = summarize_belief_slice(b_cal, alpha_panel=alpha_panel)
    sum_test = summarize_belief_slice(b_test, alpha_panel=alpha_panel)
    strata_test = compute_strata_masks(test_bm, sum_test["entropy_bits"], t=t_star)

    # Probes on gauge-invariant 64-future log-odds f_{t*}
    h_cal = cal_states[t_star]
    h_test = test_states[t_star]
    h_init_cal = init_cal_states[t_star]
    h_init_test = init_test_states[t_star]

    f_cal = sum_cal["future_log_odds"]
    f_test = sum_test["future_log_odds"]

    pred_ridge_h = StandardizedRidgeProbe().fit(h_cal, f_cal).predict(h_test)
    pred_ridge_init = StandardizedRidgeProbe().fit(h_init_cal, f_cal).predict(h_init_test)
    pred_mlp_h = fit_and_predict_mlp_probe(h_cal, f_cal, h_test, seed=11021)

    raw_hist_cal = cal_x[:, : t_star + 1, :].reshape(cal_x.shape[0], -1)
    raw_hist_test = test_x[:, : t_star + 1, :].reshape(test_x.shape[0], -1)
    myopic2_cal = cal_x[:, t_star - 1 : t_star + 1, :].reshape(cal_x.shape[0], -1)
    myopic2_test = test_x[:, t_star - 1 : t_star + 1, :].reshape(test_x.shape[0], -1)

    pred_mlp_rawhist = fit_and_predict_mlp_probe(raw_hist_cal, f_cal, raw_hist_test, seed=11022)
    pred_mlp_myopic2 = fit_and_predict_mlp_probe(myopic2_cal, f_cal, myopic2_test, seed=11023)

    # Hewitt & Liang prefix-hash selectivity control
    ctrl_cal = prefix_hash_control_targets(cal_bm[:, : t_star + 1], f_cal[:, :8], seed=11024)
    ctrl_test = prefix_hash_control_targets(test_bm[:, : t_star + 1], f_cal[:, :8], seed=11024)
    pred_ridge_ctrl = StandardizedRidgeProbe().fit(h_cal, ctrl_cal).predict(h_test)

    act = strata_test["active"]
    pmem = strata_test["pure_memory"]
    r2_ridge_act = uniform_r2_summary(f_test[act], pred_ridge_h[act])["mean_r2"]
    r2_mlp_act = uniform_r2_summary(f_test[act], pred_mlp_h[act])["mean_r2"]
    r2_init_act = uniform_r2_summary(f_test[act], pred_ridge_init[act])["mean_r2"]
    r2_rawhist_mlp_act = uniform_r2_summary(f_test[act], pred_mlp_rawhist[act])["mean_r2"]
    r2_myopic2_mlp_act = uniform_r2_summary(f_test[act], pred_mlp_myopic2[act])["mean_r2"]
    r2_ctrl_act = uniform_r2_summary(ctrl_test[act], pred_ridge_ctrl[act])["mean_r2"]

    r2_ridge_pmem = uniform_r2_summary(f_test[pmem], pred_ridge_h[pmem])["mean_r2"]
    r2_myopic2_pmem = uniform_r2_summary(f_test[pmem], pred_mlp_myopic2[pmem])["mean_r2"]

    kl_future_act = fit_logistic_kl_probe(
        h_cal,
        sum_cal["future_probs"],
        h_test,
        sum_test["future_probs"],
        eval_mask=act,
    )

    # Secondary check on cumulative logical log-odds lambda_{t*}
    lam_pred = StandardizedRidgeProbe().fit(h_cal, sum_cal["lambda_logical"]).predict(h_test)
    r2_lambda_act = uniform_r2_summary(sum_test["lambda_logical"][act], lam_pred[act])["mean_r2"]

    # Causal Interventions on dedicated 40,000-shot pool (strictly disjoint pairs!)
    _, pool_states_dict = predict_logits_and_states(model, pool_x, device=device, target_slices=[t_star])
    pool_states = pool_states_dict[t_star]
    b_pool = filt_exact.extract_round_beliefs(pool_bm, [t_star])[t_star]
    sum_pool = summarize_belief_slice(b_pool, alpha_panel=alpha_panel)

    # K3a: Belief-Equivalence vs Belief-Contrast full-state swaps
    k3a = run_belief_equivalence_test(
        model=model,
        x_pool=pool_x[:20000],
        slice_bitmasks_pool=pool_bm[:20000],
        states_t_star=pool_states[:20000],
        belief_t_star=b_pool[:20000],
        future_lo_t_star=sum_pool["future_log_odds"][:20000],
        dem_filter=filt_exact,
        t_star=t_star,
        device=device,
        target_pairs=int(sz["equivalence_target_pairs"]),
        seed=int(seeds["pool"]),
    )

    # K3b: Subspace rank sweep on remaining 20,000 pool shots (0% overlap with K3a shots!)
    hel_pca_cal, _, hel_var_exp = fit_hellinger_pca(sum_cal["hellinger"], sum_test["hellinger"], n_components=32)
    a_ids, b_ids, y_orig, y_cf = build_disjoint_balanced_disagreement_pairs(
        slice_bitmasks_pool=pool_bm[20000:],
        belief_t_star=b_pool[20000:],
        dem_filter=filt_exact,
        t_star=t_star,
        max_pairs_per_dir=int(sz["disagreement_pairs_per_dir"]),
        seed=int(seeds["disagree"]),
    )
    k3b = run_subspace_rank_sweep(
        model=model,
        h_cal=h_cal,
        hellinger_pca_cal=hel_pca_cal,
        x_pool=pool_x[20000:],
        states_pool=pool_states[20000:],
        a_ids=a_ids,
        b_ids=b_ids,
        y_orig=y_orig,
        y_cf=y_cf,
        t_star=t_star,
        device=device,
        ranks=(1, 2, 4, 9, 16, 32),
        num_random_draws=int(sz["random_subspace_draws"]),
        seed=int(seeds["subspace"]),
    )

    # Evaluate locked GO / PIVOT / KILL rules
    r_eval = str(th["k3b_eval_rank"])
    r16 = k3b["ranks"][r_eval]

    pass_k0 = (
        splice_max_err < float(th["k0_splice_max_abs_err"])
        and float(k3b["match_full"]) >= float(th["k0_full_state_match_min"])
    )
    pass_k1 = ler_ratio_hi <= float(th["k1_ler_ratio_ci95_upper_max"])
    pass_k2 = (
        r2_ridge_act >= float(th["k2_ridge_r2_active_min"])
        and (r2_ridge_act - r2_init_act) >= float(th["k2_lift_over_init_min"])
        and (r2_ridge_act - r2_rawhist_mlp_act) >= float(th["k2_lift_over_rawhist_mlp_min"])
    )
    pass_k3a = (
        float(k3a["contrast_to_matched_shift_ratio"]) >= float(th["k3a_shift_ratio_min"])
        and float(k3a["shift_ratio_ci95_low"]) >= float(th["k3a_shift_ratio_ci95_low_min"])
        and float(k3a["contrast_counterfactual_agreement"]) >= float(th["k3a_contrast_agreement_min"])
    )
    pass_k3b = (
        float(r16["leace_oblique_match"]) > float(r16["var_matched_random_p95"])
        and (float(r16["leace_oblique_match"]) - float(r16["shuffled_belief_match"]))
        >= float(th["k3b_lift_over_shuffled_min"])
    )

    if not pass_k0:
        verdict = "HALT_CODE_DEFECT_K0"
    elif pass_k1 and pass_k2 and pass_k3a:
        verdict = "GO"
    elif pass_k1 and pass_k2 and not pass_k3a:
        verdict = "PIVOT_CAUSAL_EQUIVALENCE_FAILURE"
    else:
        verdict = "KILL"

    metrics = {
        "verdict": verdict,
        "gates": {
            "K0_validity": pass_k0,
            "K1_decoder_parity": pass_k1,
            "K2_linear_belief_geometry": pass_k2,
            "K3a_causal_belief_equivalence": pass_k3a,
            "K3b_low_rank_subspace_concentration": pass_k3b,
        },
        "wall_seconds": time.perf_counter() - t0,
        "training": {
            "device": train_res.device_used,
            "best_step": train_res.best_step,
            "best_val_ler": train_res.best_val_ler,
            "train_seconds": train_res.wall_seconds,
        },
        "k0_splice_max_abs_err": splice_max_err,
        "decoding_test": {
            "ler_exact_bayes": float(np.mean(err_exact)),
            "ler_graphlike_bayes": float(np.mean(err_graph)),
            "ler_mwpm_corr": float(np.mean(err_mwpm_corr)),
            "ler_mwpm_std": float(np.mean(err_mwpm_std)),
            "ler_gru": float(np.mean(err_neural)),
            "ler_gru_over_mwpm_std": ler_ratio,
            "ler_ratio_ci95": [ler_ratio_lo, ler_ratio_hi],
        },
        "probing_t_star_active": {
            "n_active_test": int(np.sum(act)),
            "n_pure_memory_test": int(np.sum(pmem)),
            "r2_ridge_trained_future64": r2_ridge_act,
            "r2_mlp_trained_future64": r2_mlp_act,
            "linearity_ratio": float(r2_ridge_act / max(r2_mlp_act, 1e-6)),
            "r2_ridge_untrained_init": r2_init_act,
            "r2_mlp_rawhist_full": r2_rawhist_mlp_act,
            "r2_mlp_myopic2": r2_myopic2_mlp_act,
            "r2_hewitt_liang_hash_control": r2_ctrl_act,
            "selectivity_score": float(r2_ridge_act - r2_ctrl_act),
            "r2_ridge_pure_memory": r2_ridge_pmem,
            "r2_myopic2_pure_memory": r2_myopic2_pmem,
            "kl_pseudo_r2_future64": kl_future_act["kl_pseudo_r2"],
            "r2_ridge_lambda_logical": r2_lambda_act,
            "hellinger_pca32_var_explained": hel_var_exp,
        },
        "k3a_belief_equivalence": k3a,
        "k3b_subspace_sweep": k3b,
    }

    out_dir = root / "results" / "kill_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    md_lines = [
        f"# Gate-3 Pre-Registered Kill Test Report: `{verdict}`",
        "",
        f"- **Circuit:** `{spec.name}` (`t* = {t_star}`, streaming `1,280,000` shots, seed namespace `11001..11011`)",
        f"- **Execution Device & Wall Time:** `{train_res.device_used}`, `{metrics['wall_seconds']:.1f}s` total (`$0.00` spend)",
        "",
        "## Gate Summary",
        "",
        "| Gate | Result | Measured Value | Pre-Registered Bar |",
        "| :--- | :---: | :--- | :--- |",
        f"| **K0 Validity** | `{'PASS' if pass_k0 else 'FAIL'}` | Splice err `{splice_max_err:.2e}`, Full-swap match `{k3b['match_full']:.3f}` | `< 1e-5` and `>= 0.80` |",
        f"| **K1 Decoder** | `{'PASS' if pass_k1 else 'FAIL'}` | `LER_GRU = {np.mean(err_neural):.4f}` vs `MWPM = {np.mean(err_mwpm_std):.4f}` (95% upper ratio `{ler_ratio_hi:.3f}`) | Upper 95% ratio `<= 1.05` |",
        f"| **K2 Belief (`RQ1`)** | `{'PASS' if pass_k2 else 'FAIL'}` | `R2_Ridge = {r2_ridge_act:.3f}` (`+{r2_ridge_act - r2_init_act:.3f}` vs Init, `+{r2_ridge_act - r2_rawhist_mlp_act:.3f}` vs RawHist-MLP) | `>= 0.75`, `+0.25` Init, `+0.08` RawHist-MLP |",
        f"| **K3a Causal Use (`RQ3`)** | `{'PASS' if pass_k3a else 'FAIL'}` | Contrast/Matched shift `{k3a['contrast_to_matched_shift_ratio']:.2f}x` (95% CI `{k3a['shift_ratio_ci95_low']:.2f}x..{k3a['shift_ratio_ci95_high']:.2f}x`), CF match `{k3a['contrast_counterfactual_agreement']:.3f}` | `>= 2.5x` (CI low `>= 2.0x`), CF match `>= 0.75` |",
        f"| **K3b Subspace (`r=16`)** | `{'PASS' if pass_k3b else 'INFO'}` | LEACE `{r16['leace_oblique_match']:.3f}` vs Var-Rand p95 `{r16['var_matched_random_p95']:.3f}`, Shuffled `{r16['shuffled_belief_match']:.3f}`, Euclidean `{r16['euclidean_row_match']:.3f}` | `> Var-Rand p95` and `+0.10` vs Shuffled |",
        "",
    ]
    (out_dir / "report.md").write_text("\n".join(md_lines))
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
