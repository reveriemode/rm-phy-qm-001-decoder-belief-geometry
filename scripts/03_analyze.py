"""Frozen statistical aggregation and hypothesis-test summary builder -> results/main/analysis_summary.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp


def mean_sd_ci(vals: list[float]) -> dict[str, float]:
    arr = np.array([v for v in vals if not np.isnan(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"mean": float("nan"), "sd": float("nan"), "min": float("nan"), "max": float("nan"), "n": 0}
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {
        "mean": float(np.mean(arr)),
        "sd": sd,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": len(arr),
    }


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        adjusted[k] = float(running_max)
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/main_study.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    _ = json.loads((root / args.config).read_text())
    runs_dir = root / "results" / "main" / "runs"
    run_files = sorted(runs_dir.glob("*.json"))
    if not run_files:
        raise RuntimeError(f"No completed run files found in {runs_dir}")

    runs = [json.loads(f.read_text()) for f in run_files]

    # 1. Block A & Block B cell summaries
    standard_runs = [r for r in runs if r["block"] in ("block_a_surface", "block_b_repetition")]
    by_cell_arch: dict[str, list[dict[str, object]]] = {}
    for r in standard_runs:
        key = f"{r['circuit']}__{r['arch']}"
        by_cell_arch.setdefault(key, []).append(r)

    cells_summary: dict[str, dict[str, object]] = {}
    for key, grp in sorted(by_cell_arch.items()):
        r0 = grp[0]
        ler_ex = float(r0["decoding"]["ler_exact_bayes"])
        ler_gr = float(r0["decoding"]["ler_graphlike_bayes"])
        ler_mc = float(r0["decoding"]["ler_mwpm_corr"])
        ler_ms = float(r0["decoding"]["ler_mwpm_std"])
        ler_ns = [float(g["decoding"]["ler_neural"]) for g in grp]
        denom_std = ler_ms - ler_ex
        gap_cap = [(ler_ms - ln) / denom_std for ln in ler_ns] if denom_std >= 0.001 else []

        strata_agg: dict[str, dict[str, object]] = {}
        for st in ("all", "active", "ambiguous", "pure_memory"):
            strata_agg[st] = {
                "n_shots": int(r0["rq1_probing"][st]["n_shots"]),
                "ridge_trained_r2": mean_sd_ci([float(g["rq1_probing"][st]["ridge_trained_r2"]) for g in grp]),
                "mlp_trained_r2": mean_sd_ci([float(g["rq1_probing"][st]["mlp_trained_r2"]) for g in grp]),
                "linearity_ratio": mean_sd_ci([float(g["rq1_probing"][st]["linearity_ratio"]) for g in grp]),
                "ridge_init_r2": mean_sd_ci([float(g["rq1_probing"][st]["ridge_init_r2"]) for g in grp]),
                "rawhist_mlp_r2": float(r0["rq1_probing"][st]["rawhist_mlp_r2"]),
                "rawhist_ridge_r2": float(r0["rq1_probing"][st]["rawhist_ridge_r2"]),
                "myopic2_mlp_r2": float(r0["rq1_probing"][st]["myopic2_mlp_r2"]),
                "selectivity_hash_r2": mean_sd_ci([float(g["rq1_probing"][st]["selectivity_hash_r2"]) for g in grp]),
                "hellinger_pca16_r2": mean_sd_ci([float(g["rq1_probing"][st]["hellinger_pca16_r2"]) for g in grp]),
                "carry_marginals_r2": mean_sd_ci([float(g["rq1_probing"][st]["carry_marginals_r2"]) for g in grp]),
                "kl_pseudo_r2": mean_sd_ci([float(g["rq1_probing"][st]["kl_pseudo_r2"]) for g in grp]),
            }

        causal_summary: dict[str, object] = {}
        if grp[0]["rq3_causal"].get("mode") == "markov_bottleneck":
            eq_list = [g["rq3_causal"]["belief_equivalence"] for g in grp]
            sw_list = [g["rq3_causal"]["subspace_sweep"] for g in grp]
            ranks_agg: dict[str, dict[str, object]] = {}
            for rk in sw_list[0]["ranks"]:
                ranks_agg[rk] = {
                    "leace_oblique_match": mean_sd_ci([float(s["ranks"][rk]["leace_oblique_match"]) for s in sw_list]),
                    "leace_normalized_recovery": mean_sd_ci(
                        [float(s["ranks"][rk]["leace_normalized_recovery"]) for s in sw_list]
                    ),
                    "euclidean_row_match": mean_sd_ci([float(s["ranks"][rk]["euclidean_row_match"]) for s in sw_list]),
                    "var_matched_random_p95": mean_sd_ci(
                        [float(s["ranks"][rk]["var_matched_random_p95"]) for s in sw_list]
                    ),
                    "shuffled_belief_match": mean_sd_ci(
                        [float(s["ranks"][rk]["shuffled_belief_match"]) for s in sw_list]
                    ),
                    "complement_swap_match": mean_sd_ci(
                        [float(s["ranks"][rk]["complement_swap_match"]) for s in sw_list]
                    ),
                    "pca_top_r_match": mean_sd_ci([float(s["ranks"][rk]["pca_top_r_match"]) for s in sw_list]),
                }
            causal_summary = {
                "mode": "markov_bottleneck",
                "n_matched_pairs": mean_sd_ci([float(e["n_matched_pairs"]) for e in eq_list]),
                "n_contrast_pairs": mean_sd_ci([float(e["n_contrast_pairs"]) for e in eq_list]),
                "mean_state_dist_matched": mean_sd_ci([float(e["mean_state_dist_matched"]) for e in eq_list]),
                "mean_state_dist_contrast": mean_sd_ci([float(e["mean_state_dist_contrast"]) for e in eq_list]),
                "shift_ratio": mean_sd_ci([float(e["contrast_to_matched_shift_ratio"]) for e in eq_list]),
                "median_shift_ratio": mean_sd_ci([float(e["contrast_to_matched_median_ratio"]) for e in eq_list]),
                "mean_shift_matched": mean_sd_ci([float(e["mean_abs_logit_shift_matched"]) for e in eq_list]),
                "mean_shift_contrast": mean_sd_ci([float(e["mean_abs_logit_shift_contrast"]) for e in eq_list]),
                "contrast_cf_agreement": mean_sd_ci([float(e["contrast_counterfactual_agreement"]) for e in eq_list]),
                "matched_bayes_agreement": mean_sd_ci([float(e["matched_bayes_agreement"]) for e in eq_list]),
                "subspace_match_none": mean_sd_ci([float(s["match_none"]) for s in sw_list]),
                "subspace_match_full": mean_sd_ci([float(s["match_full"]) for s in sw_list]),
                "ranks": ranks_agg,
            }
        elif grp[0]["rq3_causal"].get("mode") == "distributed_kv_bypass":
            kv_list = [g["rq3_causal"]["kv_bypass"] for g in grp]
            causal_summary = {
                "mode": "distributed_kv_bypass",
                "match_none": mean_sd_ci([float(k["match_none"]) for k in kv_list]),
                "match_full_prefix_0_to_tstar": mean_sd_ci(
                    [float(k["match_full_prefix_0_to_tstar"]) for k in kv_list]
                ),
                "match_single_token_tstar_all_layers": mean_sd_ci(
                    [float(k["match_single_token_tstar_all_layers"]) for k in kv_list]
                ),
                "match_single_token_tstar_rank16_layer1": mean_sd_ci(
                    [float(k["match_single_token_tstar_rank16_layer1"]) for k in kv_list]
                ),
            }

        # Flagship slice trajectories, cross-round transfer, and loop scaling
        traj_agg: dict[str, dict[str, object]] = {}
        if grp[0].get("slice_trajectory"):
            for sl in grp[0]["slice_trajectory"]:
                traj_agg[sl] = {
                    "active_ridge_r2": mean_sd_ci([float(g["slice_trajectory"][sl]["active_ridge_r2"]) for g in grp]),
                    "active_init_r2": mean_sd_ci([float(g["slice_trajectory"][sl]["active_init_r2"]) for g in grp]),
                    "pure_memory_ridge_r2": mean_sd_ci(
                        [float(g["slice_trajectory"][sl]["pure_memory_ridge_r2"]) for g in grp]
                    ),
                }

        trf_agg: dict[str, object] = {}
        if grp[0].get("cross_round_transfer"):
            for tk in grp[0]["cross_round_transfer"]:
                trf_agg[tk] = mean_sd_ci([float(g["cross_round_transfer"][tk]) for g in grp])

        loop_agg: dict[str, object] = {}
        if grp[0].get("loop_scaling"):
            for lk in grp[0]["loop_scaling"]:
                loop_agg[lk] = {
                    "ler": mean_sd_ci([float(g["loop_scaling"][lk]["ler"]) for g in grp]),
                    "output_kl": mean_sd_ci([float(g["loop_scaling"][lk]["output_kl"]) for g in grp]),
                    "active_ridge_r2": mean_sd_ci([float(g["loop_scaling"][lk]["active_ridge_r2"]) for g in grp]),
                }

        cells_summary[key] = {
            "circuit": r0["circuit"],
            "arch": r0["arch"],
            "n_params": r0["n_params"],
            "n_seeds": len(grp),
            "ler_exact_bayes": ler_ex,
            "ler_graphlike_bayes": ler_gr,
            "ler_mwpm_corr": ler_mc,
            "ler_mwpm_std": ler_ms,
            "ler_neural": mean_sd_ci(ler_ns),
            "excess_ler_over_exact": mean_sd_ci([ln - ler_ex for ln in ler_ns]),
            "gap_captured_vs_mwpm_std": mean_sd_ci(gap_cap) if gap_cap else None,
            "output_kl_to_exact": mean_sd_ci([float(g["decoding"]["output_kl_to_exact"]) for g in grp]),
            "output_brier_to_exact": mean_sd_ci([float(g["decoding"]["output_brier_to_exact"]) for g in grp]),
            "rq4_hyperedges": {
                "n_disagree_shots": int(r0["rq4_hyperedges"]["n_exact_vs_graphlike_disagree"]),
                "mwpm_corr_sides_with_exact": float(r0["rq4_hyperedges"]["mwpm_corr_sides_with_exact"]),
                "neural_sides_with_exact": mean_sd_ci(
                    [float(g["rq4_hyperedges"]["neural_sides_with_exact"]) for g in grp]
                ),
                "hyperedge_residual_r2_trained": mean_sd_ci(
                    [float(g["rq4_hyperedges"]["hyperedge_residual_r2_trained"]) for g in grp]
                ),
                "hyperedge_residual_r2_init": mean_sd_ci(
                    [float(g["rq4_hyperedges"]["hyperedge_residual_r2_init"]) for g in grp]
                ),
            },
            "stabilizer_relabeling": {
                "default_tmin_r2": mean_sd_ci([float(g["stabilizer_relabeling"]["default_tmin_r2"]) for g in grp]),
                "relabel_min_r2": mean_sd_ci([float(g["stabilizer_relabeling"]["relabel_min_r2"]) for g in grp]),
                "relabel_max_r2": mean_sd_ci([float(g["stabilizer_relabeling"]["relabel_max_r2"]) for g in grp]),
            },
            "probing": strata_agg,
            "causal": causal_summary,
            "slice_trajectory": traj_agg,
            "cross_round_transfer": trf_agg,
            "loop_scaling": loop_agg,
        }

    # 2. Block C: Length Generalization Summary
    c_runs = [r for r in runs if r["block"] == "block_c_length_gen"]
    length_gen_summary: dict[str, dict[str, object]] = {}
    for arch in sorted({r["arch"] for r in c_runs}):
        grp = [r for r in c_runs if r["arch"] == arch]
        by_r: dict[str, object] = {}
        for rk in grp[0]["eval_by_rounds"]:
            by_r[rk] = {
                "is_ood": grp[0]["eval_by_rounds"][rk]["is_ood"],
                "ler_exact_bayes": float(grp[0]["eval_by_rounds"][rk]["ler_exact_bayes"]),
                "ler_mwpm_std": float(grp[0]["eval_by_rounds"][rk]["ler_mwpm_std"]),
                "ler_neural": mean_sd_ci([float(g["eval_by_rounds"][rk]["ler_neural"]) for g in grp]),
                "output_kl": mean_sd_ci([float(g["eval_by_rounds"][rk]["output_kl"]) for g in grp]),
                "transferred_r8_probe_r2": mean_sd_ci(
                    [float(g["eval_by_rounds"][rk]["transferred_r8_probe_r2"]) for g in grp]
                ),
                "refit_probe_r2": mean_sd_ci([float(g["eval_by_rounds"][rk]["refit_probe_r2"]) for g in grp]),
            }
        length_gen_summary[arch] = by_r

    # 3. Block D: Width Sweep Summary
    d_runs = [r for r in runs if r["block"] == "block_d_width"]
    width_summary: dict[str, object] = {}
    for w in sorted({int(r["d_model"]) for r in d_runs}):
        grp = [r for r in d_runs if int(r["d_model"]) == w]
        width_summary[str(w)] = {
            "n_params": grp[0]["n_params"],
            "ler_neural": mean_sd_ci([float(g["decoding"]["ler_neural"]) for g in grp]),
            "active_ridge_r2": mean_sd_ci([float(g["rq1_probing"]["active"]["ridge_trained_r2"]) for g in grp]),
            "leace_r16_recovery": mean_sd_ci(
                [float(g["rq3_causal"]["subspace_sweep"]["ranks"]["16"]["leace_normalized_recovery"]) for g in grp]
            ),
        }

    # 4. Primary Pre-Registered Hypothesis Tests across 5 Flagship Seeds (Holm-Bonferroni)
    raw_pvals: dict[str, float] = {}
    for arch in ("gru", "looped_tf"):
        fkey = f"surf_d3_R8_p0.0100__{arch}"
        if fkey in by_cell_arch:
            grp = by_cell_arch[fkey]
            lifts_equal_lin = [
                float(g["rq1_probing"]["active"]["ridge_trained_r2"])
                - float(g["rq1_probing"]["active"]["rawhist_ridge_r2"])
                for g in grp
            ]
            raw_pvals[f"{arch}_rq1_linear_untangling_over_rawhist_ridge_gt_0.30"] = float(
                ttest_1samp(lifts_equal_lin, popmean=0.30, alternative="greater").pvalue
            )

            lifts_equal_mlp = [
                float(g["rq1_probing"]["active"]["mlp_trained_r2"])
                - float(g["rq1_probing"]["active"]["rawhist_mlp_r2"])
                for g in grp
            ]
            raw_pvals[f"{arch}_rq1_mlp_over_rawhist_mlp_gt_0.0"] = float(
                ttest_1samp(lifts_equal_mlp, popmean=0.0, alternative="greater").pvalue
            )

            lifts_pmem = [
                float(g["rq1_probing"]["pure_memory"]["ridge_trained_r2"])
                - float(g["rq1_probing"]["pure_memory"]["myopic2_mlp_r2"])
                for g in grp
            ]
            raw_pvals[f"{arch}_rq1_pure_memory_over_myopic2_gt_0.50"] = float(
                ttest_1samp(lifts_pmem, popmean=0.50, alternative="greater").pvalue
            )

            ratios = [float(g["rq3_causal"]["belief_equivalence"]["contrast_to_matched_shift_ratio"]) for g in grp]
            raw_pvals[f"{arch}_rq3_equivalence_ratio_gt_2.5x"] = float(
                ttest_1samp(ratios, popmean=2.5, alternative="greater").pvalue
            )

            r1_lifts = [
                float(g["rq3_causal"]["subspace_sweep"]["ranks"]["1"]["leace_oblique_match"])
                - float(g["rq3_causal"]["subspace_sweep"]["ranks"]["1"]["var_matched_random_p95"])
                for g in grp
            ]
            raw_pvals[f"{arch}_rq3_rank1_leace_over_random_p95_gt_0.50"] = float(
                ttest_1samp(r1_lifts, popmean=0.50, alternative="greater").pvalue
            )

            hyper_lifts = [
                float(g["rq4_hyperedges"]["hyperedge_residual_r2_trained"])
                - float(g["rq4_hyperedges"]["hyperedge_residual_r2_init"])
                for g in grp
            ]
            raw_pvals[f"{arch}_rq4_hyperedge_residual_lift_gt_0.10"] = float(
                ttest_1samp(hyper_lifts, popmean=0.10, alternative="greater").pvalue
            )

    holm_pvals = holm_bonferroni(raw_pvals) if raw_pvals else {}

    summary = {
        "total_runs_aggregated": len(runs),
        "cells": cells_summary,
        "length_generalization": length_gen_summary,
        "width_sweep": width_summary,
        "hypothesis_tests_raw_p": raw_pvals,
        "hypothesis_tests_holm_p": holm_pvals,
    }

    out_file = root / "results" / "main" / "analysis_summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_file} ({len(runs)} runs aggregated).")


if __name__ == "__main__":
    main()
