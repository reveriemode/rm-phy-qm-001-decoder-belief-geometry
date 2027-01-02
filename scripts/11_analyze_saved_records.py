"""Post-hoc analyses of existing JSON results, never a decoder rerun.

Exit 2 when mandatory net-count, agreement, or Shapley identities fail.
JSON consistency is not independent raw hardware reproduction.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import scipy.stats
from revision_table_render import render_tables

from belief_decoders.record_analysis import (
    assert_three_rung_shares,
    discordance_counts,
    paired_net_cluster_comparison,
    posterior_state_count,
    saved_stage1_decision_disagreements,
)

ROOT = Path(__file__).resolve().parents[1]


def load_json(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text())


def summary(values: list[float]) -> dict[str, float | int]:
    assert len(values) >= 2
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values), "n": len(values),
            "values": values}


def triad_summary(entries: list[dict]) -> dict[str, object]:
    per_seed_drift_ratios = []
    for row in entries:
        triad = row["triad_equivalence"]
        ratio = triad["neural_shift_cf"] / triad["neural_shift_eq"]
        assert math.isclose(triad["neural_shift_ratio"], ratio)
        per_seed_drift_ratios.append(ratio)
    fields = ("neural_shift_eq", "neural_shift_cf",
              "exact_bayes_shift_eq_nats", "exact_bayes_shift_cf_nats")
    if len(entries) == 1:
        means = {key: {"mean": float(entries[0]["triad_equivalence"][key]), "sd": None, "n": 1,
                        "values": [float(entries[0]["triad_equivalence"][key])]} for key in fields}
        seed_ratio = float(entries[0]["triad_equivalence"]["neural_shift_ratio"])
        means["mean_of_seed_ratios"] = {"mean": seed_ratio, "sd": None, "n": 1, "values": [seed_ratio]}
    else:
        means = {key: summary([float(r["triad_equivalence"][key]) for r in entries]) for key in fields}
        means["mean_of_seed_ratios"] = summary(per_seed_drift_ratios)
    ratio = means["neural_shift_cf"]["mean"] / means["neural_shift_eq"]["mean"]
    exact_ratio = means["exact_bayes_shift_cf_nats"]["mean"] / means["exact_bayes_shift_eq_nats"]["mean"]
    return {"seeds": [r["seed"] for r in entries], "n_seeds": len(entries),
            "identity": [f"condition={r['condition']};seed={r['seed']};best_step={r['training']['best_step']}" for r in entries],
            "n_triads_per_seed": [r["triad_equivalence"]["n_triads"] for r in entries],
            "stage": "Stage-2 exploratory factorial; one or three saved seed summaries per condition",
            "neural_eq_agreement": (summary([r["triad_equivalence"]["neural_eq_agreement"] for r in entries])
                                   if len(entries) > 1 else {"mean": entries[0]["triad_equivalence"]["neural_eq_agreement"], "sd": None, "n": 1,
                                                             "values": [entries[0]["triad_equivalence"]["neural_eq_agreement"]]}),
            "neural_cf_agreement": (summary([r["triad_equivalence"]["neural_cf_agreement"] for r in entries])
                                   if len(entries) > 1 else {"mean": entries[0]["triad_equivalence"]["neural_cf_agreement"], "sd": None, "n": 1,
                                                             "values": [entries[0]["triad_equivalence"]["neural_cf_agreement"]]}),
            "ratio_of_seed_means": ratio, "exact_ratio_of_seed_means": exact_ratio,
            "mean_of_seed_ratios_definition": (
                "Arithmetic mean of per-seed ratios of aggregate contrast and weak drifts: "
                "mean_s(mean_donor(C_s)/mean_donor(E_s)). This is not the mean of "
                "per-donor-plotted values or donor-level inverse-response fractions."
            ), **means,
            "metric": "Arithmetic mean of per-donor-pair absolute final-logit differences within each seed. MoR = mean_s(mean_donor(C_s) / mean_donor(E_s)); it is not the mean of donor-level ratio plots or inverse-response fractions.",
            "interpretation": "Constructed donor-state response, not evidence of native Bayesian computation or per-shot inversion frequency"}


def attribution_checks(willow: dict, addendum: dict) -> dict[str, object]:
    """Check two orders and final shares; preserve negative matching residuals."""
    per_dataset = []
    for name, row in addendum["willow_18patch_shapley_and_mcnemar"]["patches"].items():
        n = willow["patches"][name]["n_shots"]
        mb = (row["ler_mwpm_std"] - row["ler_exact_dem"]) * n
        pb = (row["ler_split3_first"] - row["ler_exact_dem"]) * n
        sd = (row["ler_stim_decomp"] - row["ler_split3_first"]) * n
        gap = (row["ler_mwpm_std"] - row["ler_stim_decomp"]) * n
        assert abs((pb + sd + gap) / mb - 1.0) < 1e-8
        assert abs((row["reverse_ge3_share"] + row["reverse_2det_share"] +
                    row["matching_approx_share"]) - 1.0) < 1e-8
        for shapley, forward, reverse in (
            (row["shapley_ge3_share"], row["forward_ge3_share"], row["reverse_ge3_share"]),
            (row["shapley_2det_share"], row["forward_2det_share"], row["reverse_2det_share"]),
        ):
            assert abs(shapley - (forward + reverse) / 2) < 1e-10
        assert_three_rung_shares(pb / mb, sd / mb, gap / mb, row["shapley_ge3_share"],
                                 row["shapley_2det_share"], row["matching_approx_share"],
                                 row["forward_ge3_share"], row["reverse_ge3_share"])
        per_dataset.append({"dataset": name, "shapley_sum": row["shapley_ge3_share"] +
                             row["shapley_2det_share"] + row["matching_approx_share"]})
    simulated = addendum["sim_shapley_three_rung"]
    scale = simulated["ler_mwpm_std"] - simulated["ler_exact"]
    forward_ge3 = (simulated["ler_split3_first"] - simulated["ler_exact"]) / scale
    forward_2det = (simulated["ler_stim_decomp"] - simulated["ler_split3_first"]) / scale
    reverse_2det = (simulated["ler_split2_first"] - simulated["ler_exact"]) / scale
    reverse_ge3 = (simulated["ler_stim_decomp"] - simulated["ler_split2_first"]) / scale
    matching = (simulated["ler_mwpm_std"] - simulated["ler_stim_decomp"]) / scale
    assert math.isclose(forward_ge3, simulated["forward_ge3_share"], abs_tol=1e-10)
    assert math.isclose(forward_2det, simulated["forward_2det_share"], abs_tol=1e-10)
    assert math.isclose(reverse_ge3, simulated["reverse_ge3_share"], abs_tol=1e-10)
    assert math.isclose(reverse_2det, simulated["reverse_2det_share"], abs_tol=1e-10)
    assert math.isclose(matching, simulated["matching_approx_share"], abs_tol=1e-10)
    assert_three_rung_shares(forward_ge3, forward_2det, matching, simulated["shapley_ge3_share"],
                             simulated["shapley_2det_share"], simulated["matching_approx_share"],
                             simulated["forward_ge3_share"], simulated["reverse_ge3_share"])
    return {"willow_per_dataset": per_dataset, "simulation": simulated,
            "assertion": "Both orders and final sums checked without clamping; negative residual retained"}


def triad_checks(factorial: dict, runs_dir: Path) -> dict[str, object]:
    conditions = {k: triad_summary(v["per_seed"]) for k, v in factorial.items()
                  if k != "gru_mwpm_imitator_ref"}
    stage1_runs = [json.loads(p.read_text()) for p in sorted(runs_dir.glob("blockA_surf_d3_R8_p0.0100_gru_s*.json"))]
    stage1_drift = summary([r["rq3_causal"]["belief_equivalence"]["mean_abs_logit_shift_matched"] for r in stage1_runs])
    stage1_contrast = summary([r["rq3_causal"]["belief_equivalence"]["mean_abs_logit_shift_contrast"] for r in stage1_runs])
    assert posterior_state_count(8, 0) == 512
    assert posterior_state_count(8, 9) == 2 ** (8 + 9 + 1)  # Distinct tensor factors, not one 8-bit slice.
    stage1_ratio_of_means = stage1_contrast["mean"] / stage1_drift["mean"]
    stage1_ratio = summary([
        r["rq3_causal"]["belief_equivalence"]["mean_abs_logit_shift_contrast"] /
        r["rq3_causal"]["belief_equivalence"]["mean_abs_logit_shift_matched"]
        for r in stage1_runs
    ])
    stage1_change_fraction = summary([1.0 - r["rq3_causal"]["belief_equivalence"]["matched_bayes_agreement"] for r in stage1_runs])
    stage1_contrast_search_match = summary([r["rq3_causal"]["belief_equivalence"]["contrast_counterfactual_agreement"] for r in stage1_runs])
    decisions = saved_stage1_decision_disagreements([
        r["rq3_causal"]["belief_equivalence"] for r in stage1_runs
    ])
    assert math.isclose(decisions["weak_mean_of_seed_fractions"], stage1_change_fraction["mean"])
    stage1_contrast_change = decisions["exact_decision_change_from_selection"]
    stage1_contrast_disagree_counts = decisions["contrast_disagreement_counts"]
    n_stage1 = decisions["n_contrast_pairs"]
    informative_change = decisions["contrast_pooled_fraction"]
    # The weak fraction is averaged over seeds. The contrast count is pooled.
    stage1_contrast_disagreement_mean = summary([
        1.0 - r["rq3_causal"]["belief_equivalence"]["contrast_counterfactual_agreement"]
        for r in stage1_runs
    ])
    assert math.isclose(decisions["contrast_mean_of_seed_fractions"], stage1_contrast_disagreement_mean["mean"])
    stage1_pair_counts = [r["rq3_causal"]["belief_equivalence"]["n_matched_pairs"] for r in stage1_runs]
    assert len(stage1_runs) == 5
    assert stage1_pair_counts == [r["rq3_causal"]["belief_equivalence"]["n_contrast_pairs"] for r in stage1_runs]
    assert all(r["rq3_causal"]["mode"] == "markov_bottleneck" for r in stage1_runs)
    willow_rows = []
    checkpoint_rows = []
    for path in sorted((ROOT / "results/upgrades/v11_willow").glob("w2_*.json")):
        data = load_json(str(path.relative_to(ROOT)))
        for condition, runs in data["conditions"].items():
            if condition == "gru_graphlike_ref":
                continue
            assert runs and all(run["pretrain"] for run in runs)
            for run in runs:
                for stage, key in (("zero_shot", "zero_shot_hw"), ("fine_tuned", "finetuned_hw")):
                    weak = float(run[key]["triads_hw"]["neural_shift_eq"])
                    contrast = float(run[key]["triads_hw"]["neural_shift_cf"])
                    assert math.isclose(run[key]["triads_hw"]["neural_ratio"], contrast / weak)
                    checkpoint = {"source_record": str(path.relative_to(ROOT)),
                                  "record_id": f"{path.stem};condition={condition};seed={run['seed']}",
                                  "dataset": data["patch"], "condition": condition, "seed": run["seed"],
                                  "dem_best_step": run["pretrain"]["pretrain_best_step"],
                                  "finetune_best_epoch": run.get("finetune", {}).get("ft_best_epoch")}
                    checkpoint_rows.append(checkpoint)
                    willow_rows.append({**checkpoint, "stage": stage, "weak": weak, "contrast": contrast,
                                        "n_triads": run[key]["triads_hw"]["n_triads"],
                                        "ratio_of_means": contrast / weak,
                                        "source": str(path.relative_to(ROOT))})
    # Dataset metadata distinguishes the checkpoint IDs of each saved run.
    # The summaries are not nine independent physical-patch experiments.
    willow = []
    for dataset_name, condition in sorted({(r["dataset"], r["condition"]) for r in willow_rows}):
        rows = [r for r in willow_rows if (r["dataset"], r["condition"]) == (dataset_name, condition)]
        def statistics(stage, rows=rows):
            stage_rows = [r for r in rows if r["stage"] == stage]
            weak = summary([r["weak"] for r in stage_rows])
            contrast = summary([r["contrast"] for r in stage_rows])
            return {"neural_shift_eq": weak, "neural_shift_cf": contrast,
                    "neural_ratio": {"mean": summary([r["ratio_of_means"] for r in stage_rows])["mean"]},
                    "ratio_of_preserved_means": contrast["mean"] / weak["mean"],
                    "mean_of_seed_ratios": summary([r["ratio_of_means"] for r in stage_rows]),
                    "n_triads_per_seed": [r["n_triads"] for r in stage_rows],
                    "seeds": [r["seed"] for r in stage_rows], "n_seeds": len(stage_rows)}
        # Each saved checkpoint has both pretrained and fine-tuned summaries.
        assert len(rows) == 2 * len({r["seed"] for r in rows})
        assert all(len(statistics(stage)["seeds"]) == len(rows) // 2 for stage in ("zero_shot", "fine_tuned"))
        willow.append({"dataset": dataset_name, "condition": condition,
                       "n_datasets_sharing_location": 1 if "q6_3" in dataset_name else 2,
                       "zero_shot": statistics("zero_shot"), "fine_tuned": statistics("fine_tuned")})
    checkpoint_identities = []
    for dataset_name, condition, seed in sorted({(r["dataset"], r["condition"], r["seed"]) for r in willow_rows}):
        records = [r for r in willow_rows if (r["dataset"], r["condition"], r["seed"]) == (dataset_name, condition, seed)]
        assert len(records) == 2
        first = records[0]
        assert all(r["dem_best_step"] == first["dem_best_step"] and
                   r["finetune_best_epoch"] == first["finetune_best_epoch"] for r in records)
        checkpoint_identities.append({"dataset": dataset_name, "condition": condition, "seed": seed,
                                      "dem_best_step": first["dem_best_step"],
                                      "finetune_best_epoch": first["finetune_best_epoch"]})
    n_saved_willow_checkpoints = len(checkpoint_identities)
    if n_saved_willow_checkpoints != 18:
        raise AssertionError("Expected 18 saved Willow checkpoint identities")
    exact_reference = {
            "exact_bayes_shift_eq_nats": conditions["gru_1bit"]["exact_bayes_shift_eq_nats"],
            "exact_bayes_shift_cf_nats": conditions["gru_1bit"]["exact_bayes_shift_cf_nats"],
            "source": "Exact filter on the selected Stage-2 GRU 1-Bit triples, three saved seeds"}
    willow_missing = []
    for path in sorted((ROOT / "results/upgrades/v11_willow").glob("w2_*.json")):
        data = load_json(str(path.relative_to(ROOT)))
        assert "triads_hw" not in data
        for condition, runs in data["conditions"].items():
            for run in runs:
                for stage, key in (("pretrained", "zero_shot_hw"), ("fine_tuned", "finetuned_hw")):
                    # The Graphlike control deliberately has no fine-tuned model.
                    if run.get(key) is None:
                        assert condition == "gru_graphlike_ref" and key == "finetuned_hw", (
                            path, condition, key)
                        continue
                    record_id = f"{path.stem};condition={condition};seed={run['seed']};stage={stage}"
                    triads = run[key]["triads_hw"]
                    for measure in triads:
                        if measure in {"n_triads", "neural_shift_eq", "neural_shift_cf",
                                       "neural_ratio", "exact_ratio"}:
                            # The saved exact_ratio is a reference ratio,
                            # not a test of natural trajectories or native computation.
                            continue
                        raise AssertionError(f"Unclassified triad output {measure} in {record_id}")
                    willow_missing.append({
                        "record_id": record_id,
                        "source": str(path.relative_to(ROOT)),
                        "trajectory_equivalence_fraction": None,
                        "equivalence_preserving_continuation_score": None,
                        "directed_sign_flip_fraction": None,
                        "local_rollout_recovery_fraction": None,
                        "checkpoint_gradient_or_native_sf": None,
                        "primary_triad_output_count": len(triads),
                    })
    return {"simulation_conditions": conditions, "stage1_gru_equivalent_nats": stage1_drift,
            "stage1_gru_contrast_nats": stage1_contrast,
            "stage1_gru_ratio_of_seed_means": stage1_ratio_of_means,
            "stage1_gru_mean_of_ratios": stage1_ratio,
            "stage1_gru_equivalent_counterfactual_mismatch_fraction": stage1_change_fraction,
            "stage1_gru_contrast_search_counterfactual_match": stage1_contrast_search_match,
            "stage1_gru_contrast_exact_decision_change_fraction": stage1_contrast_change,
            "stage1_gru_contrast_exact_decision_change_source": "Saved n_contrast_0to1 and n_contrast_1to0 counts, divided by n_contrast_pairs; these encode donor search selection",
            "stage1_gru_contrast_neural_exact_disagreement_fraction": informative_change,
            "stage1_gru_contrast_neural_exact_disagreement_counts": stage1_contrast_disagree_counts,
            "stage1_gru_contrast_neural_exact_disagreement_mean_of_seed_fractions": stage1_contrast_disagreement_mean,
            "stage1_gru_contrast_neural_exact_disagreement_saved_definition": "Pooled count is the sum of per-seed n_contrast_pairs times (1 - contrast_counterfactual_agreement), resolved to integer counts; its arithmetic mean is reported separately",
            "stage1_gru_contrast_saved_metric_definition": "One minus contrast_counterfactual_agreement: the neural decision after a contrast donor swap differs from the counterfactual exact decision. This is not the directed logit-flip rate and is not the selection count.",
            "stage1_saved_metric_definition": "One minus swap-output versus exact-counterfactual sign match, not a directed output-sign change",
            "stage1_matching_definition": "64 future-continuation log-odds at infinity-norm tolerance 0.35, distinct prefixes, and caliper-matched hidden-state distance; full posterior equality was not tested",
            "stage1_natural_trajectory_pair_fracs": None,
            "stage1_trajectory_gap": "Saved Stage-1 JSON has no rollout or natural-trajectory pair fractions",
            "willow_triads": willow,
            "willow_aux_triads": [r for r in willow if r["condition"] == "gru_aux"],
            "willow_checkpoint_identities": checkpoint_identities,
            "reference_1bit_triad_exact": exact_reference,
            "willow_missing_controls": {
                "n_records": len(willow_missing),
                "records": willow_missing,
                "scope": "All saved Stage-1 Willow neural conditions, both pretrained and fine-tuned summaries, carry only counts, mean absolute drifts, and ratios. None includes a trajectory equivalence rate or local rollout result.",
            },
            "willow_checkpoint_steps": checkpoint_rows,
            "n_stage1_seeds": len(stage1_runs),
            "stage1_n_contrast_pairs": n_stage1,
            "stage1_decision_disagreement_report": decisions,
            "stage1_pair_counts": [
                {"seed": r["seed"], "n_matched_pairs": r["rq3_causal"]["belief_equivalence"]["n_matched_pairs"],
                 "n_contrast_pairs": r["rq3_causal"]["belief_equivalence"]["n_contrast_pairs"]}
                for r in stage1_runs
            ],
            "trellis_state_count_m8": 512,
            "joint_slice_tensor_count_m8_m9": 2 ** (8 + 9 + 1),
            "triad_over_scope_note": "Both stages use approximate continuation matching rather than complete posterior equality. Stage 2 does not enforce a separate exact final-logit-magnitude tolerance and does not discard opposite-sign neural responses. Its contrast search requires an exact counterfactual decision change with posterior confidence >0.08. Saved aggregates contain no directed per-pair outputs or rollout coverage"}


def artifact_audit(checkpoint_relative: str, versions: dict[str, str]) -> dict[str, object]:
    names = ["pyproject.toml", "uv.lock", "src/belief_decoders/exact_bayes.py",
             "src/belief_decoders/train.py", "src/belief_decoders/circuits.py", "src/belief_decoders/models.py",
             "src/belief_decoders/spatial_models.py",
             "src/belief_decoders/interventions.py", "src/belief_decoders/record_analysis.py",
             "scripts/04_make_figures.py", "scripts/06_main_track_upgrades.py",
             "scripts/08_willow_hardware_v11.py", "scripts/09_d5_spatial_v11.py", "scripts/10_audit_addendum.py",
             "scripts/revision_table_render.py", checkpoint_relative]
    checksums = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
    checkpoints = sorted(path for pattern in ("*.pt", "*.pth", "*.ckpt", "*.safetensors")
                         for path in ROOT.rglob(pattern) if path.is_file())
    return {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "dependency_lock": checksums["uv.lock"],
            "retained_checkpoint_archives": [str(path.relative_to(ROOT)) for path in checkpoints],
            "checkpoint_identity_policy": "Per-condition seed and best_step survive; checkpoint SHA256 is unavailable",
            "willow_archive_downloaded_or_inspected": False,
            "local_runtime": {"python": platform.python_version(), **versions},
            "artifact_hashes": checksums,
            "source_claim": "This checkout, not proof of the original Colab commit or every saved result source"}





def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/revision_saved_record_analysis.json")
    args = parser.parse_args()
    fac = load_json("results/upgrades/main_track_upgrades.json")["u2_u3_controlled_factorial_and_deconfounded_steering"]
    willow = load_json("results/upgrades/v11_willow/w1_all18_three_rung.json")
    addendum = load_json("results/upgrades/v11_audit_addendum.json")
    pairwise = addendum["willow_18patch_shapley_and_mcnemar"]
    rows, agreement_audit = [], []
    for name, row in willow["patches"].items():
        n_shots = int(row["n_shots"])
        net_record = (row["ler_libra_rl"] - row["ler_exact_dem"]) * n_shots
        assert abs(net_record - round(net_record)) < 1e-6
        net = round(net_record)
        assert pairwise["patches"][name]["mcnemar_exact_vs_libra_net"] == net
        rows.append({"cluster": name.split("/")[0], "n_shots": n_shots,
                     "net_target_errors_avoided": net})
        try:
            cells = discordance_counts(n_shots, row["agr_exact_vs_libra"], row["ler_exact_dem"], row["ler_libra_rl"])
            valid, error = True, None
        except ValueError as exc:
            cells, valid, error = None, False, str(exc)
        agreement_audit.append({"dataset": name, "agreement": row["agr_exact_vs_libra"],
                                "valid_paired_table_from_agreement_and_lers": valid,
                                "derived_cells": cells, "error": error})
    assert sum(r["net_target_errors_avoided"] for r in rows) == 655
    assert pairwise["pooled_mcnemar_exact_vs"]["libra_rl"] == {
        "n_exact_only_correct": 3407, "n_other_only_correct": 2752, "net_exact_minus_other": 655,
        "z_signed": 8.346150234546448, "p_two_sided": 7.854788018370595e-17}
    compare = paired_net_cluster_comparison(rows, t_critical=scipy.stats.t.ppf(0.975, 8))
    assert compare["net_target_errors_avoided"] == 655
    assert compare["two_sided_sign_test_p"] == 0.00390625
    assert compare["two_sided_sign_flip_p"] == 0.00390625
    # The 18-dataset sign-rank check is descriptive: two complementary
    # preparation bases share each physical patch. Do not call these 18
    # independent hardware replicates, or substitute this for the patch test.
    wilcoxon_by_comparator = []
    for key in ("libra_rl", "harmony_rl", "cm_rl", "stim_decomp_bayes"):
        differences = [row[f"ler_{key}"] - row["ler_exact_dem"] for row in willow["patches"].values()]
        assert len(differences) == len(willow["patches"]) == 18
        wilcoxon_by_comparator.append({
            "comparator": key,
            "n_datasets_at_nine_physical_locations": 18,
            "one_sided_exact_wilcoxon_p": float(
                scipy.stats.wilcoxon(differences, alternative="greater", method="exact").pvalue),
            "interpretation": "Complementary-dataset pairing; not 18 independent physical patches",
        })
    libra_sign_rank = next(row for row in wilcoxon_by_comparator if row["comparator"] == "libra_rl")
    assert libra_sign_rank["one_sided_exact_wilcoxon_p"] < 0.0025
    # Require exact agreement-plus-marginal reconciliation in every dataset.
    assert all(row["valid_paired_table_from_agreement_and_lers"] for row in agreement_audit)
    pooled_cells = {key: sum(row["derived_cells"][key] for row in agreement_audit)
                    for key in ("n_shots", "agree", "discordant", "both_correct",
                                "both_wrong", "target_only", "comparator_only")}
    assert pooled_cells["target_only"] == 2752
    assert pooled_cells["comparator_only"] == 3407
    assert pooled_cells["comparator_only"] - pooled_cells["target_only"] == 655
    assert pooled_cells["discordant"] == 6159
    pooled_mcnemar = dict(pairwise["pooled_mcnemar_exact_vs"]["libra_rl"])
    pooled_mcnemar["continuity_corrected_z_signed"] = (
        pooled_cells["comparator_only"] - pooled_cells["target_only"] - 1
    ) / math.sqrt(pooled_cells["discordant"])
    pooled_mcnemar["continuity_corrected_p_two_sided"] = float(
        2 * scipy.stats.norm.sf(abs(pooled_mcnemar["continuity_corrected_z_signed"]))
    )
    pooled_mcnemar["saved_z_definition"] = "The saved z_signed is uncorrected; the archived p_two_sided uses continuity correction."
    assert math.isclose(
        pooled_mcnemar["continuity_corrected_p_two_sided"], pooled_mcnemar["p_two_sided"],
        rel_tol=1e-12,
    )
    agreement_mean = 100.0 * statistics.fmean(row["agreement"] for row in agreement_audit)
    assert round(agreement_mean, 2) == 99.32
    drift_report = triad_checks(fac, ROOT / "results/main/runs")
    decisions = drift_report["stage1_decision_disagreement_report"]
    result = {
        "analysis_scope": "Post-hoc saved JSON analysis only; no neural training, Willow archive access, or new hardware experiment",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_exact_vs_libra": compare,
        "hardware_wilcoxon_by_comparator": wilcoxon_by_comparator,
        "saved_agreement_integrity": {
            "internally_consistent": True, "per_dataset": agreement_audit,
            "pooled_cells_reconstructed_from_summaries": pooled_cells,
            "mean_dataset_agreement_pct": agreement_mean,
            "evidence_bound": "All 18 saved agreement counts and error marginals reconcile exactly; this is JSON consistency, not raw shot reproduction",
            "allowed_claim": "The saved agreement is 99.32%, and its aggregate reconstruction has 3407 ExactDEM-only-correct and 2752 Libra-only-correct shots, net 655",
            "net_comparison_is_separately_verified": True,
            "pooled_saved_mcnemar": pooled_mcnemar},
        "leftover_matching_residual": {
            "simulation_main_percent": 100.0 * float(addendum["sim_shapley_three_rung"]["matching_approx_share"]),
            "definition": "The matching/path-approximation Shapley share is averaged over both decomposition orders. Willow shares are averaged over physical locations without weighting; these are not fractions of total logical error. The simulation record is a single 30,000-shot summary, not a median.",
        },
        "three_rung_checks": attribution_checks(willow, addendum),
        "triad_drift_checks": drift_report,
        "stage1_equivariance_semantics": {
            "complete_posterior_equivalence_enforced": False,
            "matching": "64-target approximate continuation matching. Donor response tests use constructed pairs, not natural-rollout controls; complete posterior commensurability is not established",
            "counterfactual_mismatch_is_not_sign_inversion": True,
            "selection_limit": "Constructed active donor pairs have no measured natural-trajectory coverage; no directed logits survive",
            "counts": drift_report["stage1_pair_counts"],
            "natural_trajectory_pair_fracs": drift_report["stage1_natural_trajectory_pair_fracs"]
        },
        "triad_over_scope_note": drift_report["triad_over_scope_note"],
        "native_rollout_controls": {"available": False,
            "required": ["posterior-coordinate sensitivity with off-manifold controls", "gradient or suffix sensitivity", "natural-state footprint and direction alignment", "local rollout recovery after an intervention"],
            "natural_trajectory_pair_coverage": None,
            "posterior_coordinate_derivative": None,
            "checkpoint_gradients": None,
            "local_rollout_recovery": None,
            "directed_sign_flip_fraction": None,
            "reason": "Only aggregate triad moments survive; no tensors, gradients, checkpoints, or rollout records",
            "status": "Retained limitation, not an invented experiment"},
        "artifact_audit": artifact_audit(str(Path(__file__).relative_to(ROOT)),
            {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "stim", "pymatching")}),
        "limitations": ["Six pdf figures and SVG assets are generated by script 04; the archived showcase JSON is optional",
                        "Nine physical clusters describe this Willow archive and its shipped RL-DEM only",
                        "Cluster t interval is not prediction on new chips or other fitted priors",
                        "Three neural datasets are two locations and two preparation words at q6_7",
                        "Approximate continuation matching does not establish commensurability or native Bayesian routing"]}
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    result.update(render_tables(ROOT, result))
    out.write_text(json.dumps(result, indent=2) + "\n")
    check_report = {"schema_version": 1, "status": "pass", "scope": "saved_record_consistency", "checks": [
        {"check_id": "willow_centered_sign_flip", "value": compare["exact_centered_sign_flip_p_two_sided"]},
        {"check_id": "willow_exact_libra_cluster_t", "interval": compare["student_t_95_interval_per_100k"], "df": compare["student_t_df"]},
        {"check_id": "stage1_neural_exact_model_decisions", "equivalent_mean": decisions["weak_mean_of_seed_fractions"], "contrast_pooled": decisions["contrast_pooled_fraction"], "contrast_disagreements": decisions["n_contrast_disagreements"], "contrast_pairs": decisions["n_contrast_pairs"], "contrast_mean_of_seed_fractions": decisions["contrast_mean_of_seed_fractions"], "weak_selector": decisions["weak_selector"], "contrast_selector": decisions["contrast_selector"]},
        {"check_id": "stage1_selection_decision_change", "fraction": drift_report["stage1_gru_contrast_exact_decision_change_fraction"], "interpretation": "Imposed by the contrast selection, not an observed model-response rate"},
        {"check_id": "stage1_partial_matching_caveat", "value": "64 predictive continuation log-odds were approximate; no full posterior-equivalence test or natural-rollout record survives."},
        {"check_id": "saved_records_only", "value": result["analysis_scope"]}
    ]}
    check_report["n_checks"] = len(check_report["checks"])
    (ROOT / "results/revision_analysis_checks.json").write_text(json.dumps(check_report, indent=2) + "\n")

    print(json.dumps({k: result[k] for k in ("analysis_scope", "hardware_exact_vs_libra",
                                             "saved_agreement_integrity", "native_rollout_controls")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
