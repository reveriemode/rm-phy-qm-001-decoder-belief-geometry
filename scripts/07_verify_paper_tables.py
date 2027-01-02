"""Exact positional round-half-up verification asserting formatted table row/cell
values (Tables 1 to 10), caption/footnote numbers, and Abstract/Conclusion headline figures
in paper/main.tex directly against the saved JSON outputs in results/."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp, wilcoxon


def rhu(val: float, places: int) -> str:
    """Standard round-half-up decimal formatter matching manuscript table cells."""
    q = Decimal(1) if places == 0 else Decimal(f"1e-{places}")
    d = Decimal(f"{float(val):.15g}").quantize(q, rounding=ROUND_HALF_UP)
    if d == Decimal(0) and places > 0:
        d = abs(d)
    return f"{d:.{places}f}"


def fmt_params_k(n_params: int, places: int = 1) -> str:
    return f"{rhu(float(n_params) / 1000.0, places)}K"


def fmt_pval_tex(p: float, fixed_places: int = 3) -> str:
    if p >= 0.01:
        return rhu(p, fixed_places)
    exp = int(np.floor(np.log10(p)))
    mant = p / (10.0**exp)
    return f"{rhu(mant, 2)}\\text{{e-}}{abs(exp)}"


def holm_bonferroni(raw_pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(raw_pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        running_max = max(running_max, min(1.0, p * float(m - idx)))
        adj[k] = running_max
    return adj


def _val(v: dict | float) -> float:
    return float(v["mean"]) if isinstance(v, dict) else float(v)


def _mean_sd(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0


def _load_strict_json(path: Path) -> dict:
    return json.loads(
        path.read_text(),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 constant {c} in {path}")),
    )


def _extract_label_block(tex: str, label: str) -> str:
    marker = f"\\label{{{label}}}"
    idx = tex.find(marker)
    assert idx >= 0, f"Missing LaTeX label {marker}"
    start = tex.rfind("\\begin{table", 0, idx)
    end = tex.find("\\end{table", idx)
    assert start >= 0 and end > start, f"Malformed table block around {marker}"
    return tex[start : end + 20]


def _clean_cell(s: str) -> str:
    out = s.strip()
    for pat in ("\\textbf{", "\\mathbf{", "\\texttt{", "\\text{", "\\emph{"):
        out = out.replace(pat, "")
    out = out.replace("$-$", "-").replace("$", "").replace("\\,", "").replace("{,}", ",")
    out = out.replace("\\_", "_").replace("{", "").replace("}", "").replace("\\ ", " ")
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _parse_tabular_rows(block: str, tabular_idx: int = 0) -> list[list[str]]:
    """Extract data rows as lists of cleaned column strings from tabular* #tabular_idx."""
    tabs = list(re.finditer(r"\\begin\{tabular\*?\}.*?\\end\{tabular\*?\}", block, flags=re.DOTALL))
    assert tabular_idx < len(tabs), f"Requested tabular {tabular_idx}, found {len(tabs)}"
    body = tabs[tabular_idx].group(0)
    rows: list[list[str]] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("\\begin", "\\end", "\\toprule", "\\midrule", "\\bottomrule", "\\cmidrule", "\\multicolumn", "%")):
            continue
        if "\\\\" not in line:
            continue
        content = line.split("\\\\", 1)[0]
        if "&" not in content:
            continue
        cells = [_clean_cell(c) for c in content.split("&")]
        rows.append(cells)
    return rows


def _assert_row_cells(rows: list[list[str]], row_idx: int, col_checks: dict[int, str], label: str) -> int:
    assert row_idx < len(rows), f"[{label}] Row {row_idx} out of range (have {len(rows)} rows)"
    row = rows[row_idx]
    for c_idx, expected in col_checks.items():
        assert c_idx < len(row), f"[{label}] Row {row_idx} col {c_idx} out of range (len={len(row)}): {row}"
        exp_clean = _clean_cell(expected)
        actual = row[c_idx]
        assert actual == exp_clean, (
            f"[{label}] Exact positional mismatch at row {row_idx}, col {c_idx}: "
            f"expected {exp_clean!r}, got {actual!r} (full row: {row})"
        )
    return len(col_checks)


def _signed_rhu(val: float, decimals: int) -> str:
    s = rhu(val, decimals)
    return f"+{s}" if val > 0 and not s.startswith(("-", "+")) else s


def _assert_caption_tokens(block: str, label: str, tokens: list[str]) -> int:
    norm = _clean_cell(block)
    for tok in tokens:
        t_norm = _clean_cell(tok)
        assert t_norm in norm, f"[{label} text] Expected token {tok!r} (cleaned {t_norm!r}) not found!"
    return len(tokens)


def _strip0(s: str) -> str:
    return s[1:] if s.startswith("0.") else s


def verify_revision_checks(tex: str, root: Path) -> int:
    """Rebuild saved-record arithmetic and check generated numerical table cells.

    This adds to the original checks; it does not reproduce hardware experiments.
    """
    subprocess.run(
        [sys.executable, str(root / "scripts" / "11_analyze_saved_records.py")],
        cwd=root, check=True, capture_output=True, text=True,
    )
    report = _load_strict_json(root / "results" / "revision_saved_record_analysis.json")
    includes = [rf"\input{{{Path(path).stem}}}" for path in report["manuscript_table_sources"]]
    assert includes == [
        r"\input{generated_triad_drift_table}",
        r"\input{generated_willow_pair_table}",
        r"\input{generated_willow_drift_table}",
    ]
    assert all(tex.count(include) == 1 for include in includes)
    assert tex.count(r"\input{generated_") == len(includes)
    expanded = tex
    canonical = tex.replace(r"\%", "%")
    for include, relative in zip(includes, report["manuscript_table_sources"], strict=True):
        generated = (root / relative).read_text()
        assert not re.search(r"(?:nan|NaN|Infinity)", generated)
        expanded = expanded.replace(include, generated)
    canonical = expanded.replace(r"\%", "%")
    artifact_checks = _load_strict_json(root / "results/revision_analysis_checks.json")
    check_ids = {row["check_id"] for row in artifact_checks["checks"]}
    assert artifact_checks["status"] == "pass"
    assert artifact_checks["n_checks"] == len(artifact_checks["checks"]) == len(check_ids)
    assert artifact_checks["scope"] != "independent_hardware_reproduction"
    for check_id in ("willow_centered_sign_flip", "willow_exact_libra_cluster_t", "stage1_neural_exact_model_decisions", "stage1_partial_matching_caveat"):
        assert check_id in check_ids
    checks = 13
    libra = report["hardware_exact_vs_libra"]
    pairs = report["saved_agreement_integrity"]
    drift = report["triad_drift_checks"]
    assert libra["n_clusters"] == 9 and libra["n_datasets"] == 18
    assert libra["net_target_errors_avoided"] == 655
    assert pairs["internally_consistent"] is True
    assert report["native_rollout_controls"]["available"] is False
    assert report["artifact_audit"]["willow_archive_downloaded_or_inspected"] is False
    assert report["stage1_equivariance_semantics"]["complete_posterior_equivalence_enforced"] is False
    checks += 6
    for row in libra["clusters"]:
        assert row["n_datasets"] == 2 and row["n_shots"] == 100000
        assert math.isclose(row["n_shots"] * row["net_errors_avoided_per_100k"],
                            100000 * row["net_target_errors_avoided"], abs_tol=1e-8)
        checks += 2
    cells = pairs["pooled_cells_reconstructed_from_summaries"]
    assert (cells["target_only"], cells["comparator_only"]) == (2752, 3407)
    assert cells["comparator_only"] - cells["target_only"] == 655
    assert cells["discordant"] == 6159
    assert cells["both_correct"] + cells["both_wrong"] == cells["agree"] == 893841
    checks += 4
    for row in report["three_rung_checks"]["willow_per_dataset"]:
        assert math.isclose(row["shapley_sum"], 1.0, abs_tol=1e-10)
        checks += 1
    table = _extract_label_block(expanded, "tab:willow_pair")
    rows = _parse_tabular_rows(table)
    assert len(rows) == len(libra["clusters"]) + 1
    assert len(rows[0]) == 4
    checks += 2
    for idx, cluster in enumerate(libra["clusters"], start=1):
        total_asserts = _assert_row_cells(rows, idx, {
            1: "100,000", 2: str(cluster["net_target_errors_avoided"]),
            3: f"{cluster['net_errors_avoided_per_100k']:.1f}",
        }, f"Willow cluster {cluster['cluster']}")
        assert cluster["cluster"] == f"d3_at_{rows[idx][0]}"
        checks += total_asserts + 1
    for token in ("841,387", "52,454", "3,407 ExactDEM-only-correct, and 2,752 Libra-only-correct",
                  "net 655", "42.07", "103.49", "0.00390625"):
        assert token in table, token
        checks += 1
    assert "6,159" in expanded
    checks += 1
    assert libra["exact_centered_sign_flip_p_two_sided"] == libra["two_sided_sign_test_p"] == libra["two_sided_sign_flip_p"] == 2 / 512
    sign_ranks = {row["comparator"]: row["one_sided_exact_wilcoxon_p"]
                  for row in report["hardware_wilcoxon_by_comparator"]}
    assert len(sign_ranks) == 4
    assert all(row["n_datasets_at_nine_physical_locations"] == 18
               for row in report["hardware_wilcoxon_by_comparator"])
    willow = _load_strict_json(root / "results" / "upgrades" / "v11_willow" / "w1_all18_three_rung.json")
    for comparator, difference_key in (("libra_rl", "ler_libra_rl"),
                                       ("harmony_rl", "ler_harmony_rl"),
                                       ("cm_rl", "ler_cm_rl"),
                                       ("stim_decomp_bayes", "ler_stim_decomp_bayes")):
        diffs = [row[difference_key] - row["ler_exact_dem"] for row in willow["patches"].values()]
        expected = float(wilcoxon(diffs, alternative="greater", method="exact").pvalue)
        assert math.isclose(sign_ranks[comparator], expected, rel_tol=1e-14)
    assert sign_ranks["libra_rl"] < 0.0025
    assert f"p={fmt_pval_tex(sign_ranks['libra_rl'])}<0.0025" in canonical
    checks += 10
    assert "0.0078125" not in expanded
    checks += 2
    block = _extract_label_block(expanded, "tab:triad_drift")
    rows = _parse_tabular_rows(block)
    labels = [r"\texttt{GRU} (1-Bit)", r"\texttt{GRU} (+Aux)",
              r"\texttt{Gated-LTF} (1-Bit)", r"\texttt{Gated-LTF} (+Aux)",
              r"\texttt{Add-LTF} (1-Bit)", r"\texttt{Add-LTF} (+Aux)",
              r"\texttt{Graphlike GRU}"]
    keys = ["gru_1bit", "gru_aux", "gated_ltf_1bit", "gated_ltf_aux",
            "additive_ltf_1bit", "additive_ltf_aux", "gru_graphlike_ref"]
    for idx, (label, key) in enumerate(zip(labels, keys, strict=True), start=2):
        row = drift["simulation_conditions"][key]
        eq, cf = row["neural_shift_eq"], row["neural_shift_cf"]
        assert row["n_seeds"] == eq["n"] == cf["n"] == 3
        assert len(eq["values"]) == len(cf["values"]) == 3
        ratio = cf["mean"] / eq["mean"]
        assert len(rows[idx]) == 8
        total_asserts = _assert_row_cells(rows, idx, {
            0: "S2", 1: label, 2: "3",
            3: f"{rhu(eq['mean'], 3)}/{rhu(cf['mean'], 3)}",
            4: rhu(ratio, 3), 5: rhu(row["mean_of_seed_ratios"]["mean"], 3),
            6: f"{row['exact_bayes_shift_eq_nats']['mean']:.3f}/{row['exact_bayes_shift_cf_nats']['mean']:.3f}",
            7: rhu(row["exact_ratio_of_seed_means"], 3),
        }, f"revision triad {key}")
        assert len(row["seeds"]) == 3
        checks += total_asserts + 3
    eq, cf = drift["stage1_gru_equivalent_nats"], drift["stage1_gru_contrast_nats"]
    assert eq["n"] == cf["n"] == 5
    checks += _assert_row_cells(rows, 1, {
        0: "S1", 1: r"\texttt{GRU} (1-Bit)", 2: "5",
        3: f"{rhu(eq['mean'], 3)}/{rhu(cf['mean'], 3)}",
        4: rhu(cf["mean"] / eq["mean"], 3),
        5: rhu(drift["stage1_gru_mean_of_ratios"]["mean"], 3),
    }, "Stage-1 approximate continuation matching") + 1
    for token in ("64 continuation log-odds", "off-natural-state"):
        assert token in block, token
        checks += 1
    for token in ("5.917", "20.584", "20.601", "585", "2{,}842", "sign-inversion",
                  "512-state", "checkpoint gradients", "66.3%", "27.3%"):

        assert token in canonical, token
        checks += 1
    assert "93.587" not in expanded
    assert "79.98" not in expanded and "98.74" not in expanded
    checks += 3
    willow_drift = _extract_label_block(expanded, "tab:willow_triad_absolute_drift")
    willow_rows = _parse_tabular_rows(willow_drift)
    assert len(willow_rows) == 7
    assert len(drift["willow_aux_triads"]) == 3
    assert all(row["condition"] == "gru_aux" for row in drift["willow_aux_triads"])
    for index, row in enumerate(drift["willow_aux_triads"]):
        for offset, stage in enumerate(("zero_shot", "fine_tuned")):
            data = row[stage]
            checks += _assert_row_cells(willow_rows, 1 + 2 * index + offset, {
                0: row["dataset"].removeprefix("d3_at_").removesuffix("/r10"),
                2: (f"{rhu(data['neural_shift_eq']['mean'], 3)}/"
                    f"{rhu(data['neural_shift_cf']['mean'], 3)}"),
                3: rhu(data["ratio_of_preserved_means"], 3),
                4: rhu(data["mean_of_seed_ratios"]["mean"], 3),
            }, f"Willow drift for {row['dataset']} {stage}")
    for token in ("two physical locations", "two preparation-basis datasets at one patch",
                  "not independent patch replication", "No checkpoint gradients"):
        assert token in willow_drift
        checks += 1
    for token in ("two physical locations", "0.3859", "local rollout recovery",
                  "No checkpoint gradients", "same excess-error denominator"):
        assert token in expanded, token
        checks += 1
    assert "within SE" not in expanded
    title = re.search(r"\\title\{([^}]+)", expanded)
    assert title is not None and title.group(1) == "Exact DEM Attribution and Partial Belief Geometry in Quantum Error-Correction Decoders"
    sim_add = _load_strict_json(root / "results" / "upgrades" / "v11_audit_addendum.json")["sim_shapley_three_rung"]
    up_rung = _load_strict_json(root / "results" / "upgrades" / "main_track_upgrades.json")["u1_three_rung_hyperedge_split"]
    assert math.isclose(report["leftover_matching_residual"]["simulation_main_percent"], 100.0 * sim_add["matching_approx_share"], rel_tol=1e-12)
    for sh_tok in (
        f"{rhu(100.0 * sim_add['forward_ge3_share'], 1)}%",
        f"{rhu(100.0 * sim_add['reverse_ge3_share'], 1)}%",
        f"{rhu(100.0 * sim_add['shapley_ge3_share'], 1)}%",
        f"{rhu(100.0 * sim_add['shapley_2det_share'], 1)}%",
        f"{rhu(100.0 * sim_add['matching_approx_share'], 1)}%",
        f"{rhu(100.0 * up_rung['true_ge3_hyperedge_share_of_mwpm_gap'], 1)}%",
        f"{rhu(100.0 * up_rung['stim_2det_boundary_split_share_of_mwpm_gap'], 1)}%",
        f"{rhu(100.0 * up_rung['matching_approx_residual_share_of_mwpm_gap'], 1)}%",
    ):
        assert sh_tok in canonical, f"Missing exact attribution share {sh_tok}"
        checks += 1
    assert not re.search(r"(?<![0-9.])1\.2%", canonical)
    assert not re.search(r"56\.8%.*42\.0%", canonical)
    assert "\u2014" not in expanded and "\u2013" not in expanded
    assert ";" not in expanded, "Prose semicolons are disallowed in expanded manuscript"
    assert not re.search(r"(/Users/sameer|/home/ubuntu|monkfromearth|RML-PHY|tekina|gatech|heylevo|theinternetfolks)", expanded, re.IGNORECASE)
    assert "leftover" in expanded
    checks += 9
    willow = _load_strict_json(root / "results" / "upgrades" / "v11_willow" / "w1_all18_three_rung.json")
    hardware_table = _parse_tabular_rows(_extract_label_block(expanded, "tab:willow_all18"))
    hardware_rows = {r[0]: r for r in hardware_table[1:] if len(r) > 1 and r[0].startswith("q")}
    assert len(hardware_rows) == 18
    for dataset, row in willow["patches"].items():
        name = dataset.removeprefix("d3_at_").removesuffix("/r10")
        checks += _assert_row_cells([hardware_rows[name]], 0, {
            1: rhu(row["ler_exact_dem"], 4), 2: rhu(row["ler_libra_rl"], 4),
        }, f"ExactDEM and Libra for {dataset}") + 1
    print(f"REVISION SAVED-RECORD AND CLAIM CHECKS PASSED ({checks}; not independent hardware reproduction).")
    return checks


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    runs_dir = root / "results" / "main" / "runs"
    summ = json.loads((root / "results" / "main" / "analysis_summary.json").read_text())
    abl = json.loads((root / "results" / "main" / "ablation_gated_looped.json").read_text())
    up = _load_strict_json(root / "results" / "upgrades" / "main_track_upgrades.json")
    w1 = _load_strict_json(root / "results" / "upgrades" / "v11_willow" / "w1_all18_three_rung.json")
    add = _load_strict_json(root / "results" / "upgrades" / "v11_audit_addendum.json")
    kt = json.loads((root / "results" / "kill_test" / "metrics.json").read_text())
    tex = (root / "paper" / "main.tex").read_text()
    cells = summ["cells"]
    total_asserts = 0

    # ------------------------------------------------------------------
    # Table 1: Distance-3 Surface-Code Decoding (Positional Row x Col)
    # ------------------------------------------------------------------
    t1 = _extract_label_block(tex, "tab:decoding")
    t1_rows = _parse_tabular_rows(t1, 0)
    # Row 0 is header; data rows start at 1
    row_ptr = 1
    for p_str in ("0.0030", "0.0050", "0.0100"):
        g = cells[f"surf_d3_R8_p{p_str}__gru"]
        c = cells[f"surf_d3_R8_p{p_str}__causal_tf"]
        l_add = cells[f"surf_d3_R8_p{p_str}__looped_tf"]
        ex_ler, dc_ler = g["ler_exact_bayes"], g["ler_graphlike_bayes"]
        mw_std, mw_cor = g["ler_mwpm_std"], g["ler_mwpm_corr"]
        dc_gap = 100.0 * (mw_std - dc_ler) / (mw_std - ex_ler)
        cor_gap = 100.0 * (mw_std - mw_cor) / (mw_std - ex_ler)
        n_dis = round(_val(g["rq4_hyperedges"]["n_disagree_shots"]))
        n_dis_s = f"{n_dis:,}" if n_dis >= 1000 else str(n_dis)
        mw_cor_agr = 100.0 * _val(g["rq4_hyperedges"]["mwpm_corr_sides_with_exact"])
        g_agr = 100.0 * g["rq4_hyperedges"]["neural_sides_with_exact"]["mean"]
        g_agr_sd = 100.0 * g["rq4_hyperedges"]["neural_sides_with_exact"]["sd"]
        c_agr = 100.0 * c["rq4_hyperedges"]["neural_sides_with_exact"]["mean"]
        l_agr = 100.0 * l_add["rq4_hyperedges"]["neural_sides_with_exact"]["mean"]
        g_ler_str = (
            f"{rhu(g['ler_neural']['mean'], 4)}\\pm<0.0001"
            if g["ler_neural"]["sd"] < 5e-5
            else f"{rhu(g['ler_neural']['mean'], 4)}\\pm{rhu(g['ler_neural']['sd'], 4)}"
        )
        c_gap = 100.0 * c["gap_captured_vs_mwpm_std"]["mean"]
        l_gap = 100.0 * l_add["gap_captured_vs_mwpm_std"]["mean"]
        max_neg_bound = int(math.ceil(max(c_gap, l_gap) / 10.0) * 10)
        assert c_gap < max_neg_bound and l_gap < max_neg_bound
        gap_bound = f"< {max_neg_bound}\\%"
        total_asserts += _assert_row_cells(
            t1_rows, row_ptr,
            {3: f"{rhu(ex_ler, 4)}/{rhu(dc_ler, 4)}", 4: f"100/{rhu(dc_gap, 1)}\\%", 5: f"100/0\\% ({n_dis_s})"},
            f"Table 1 p={p_str} Exact",
        )
        total_asserts += _assert_row_cells(
            t1_rows, row_ptr + 1,
            {3: f"{rhu(mw_std, 4)}/{rhu(mw_cor, 4)}", 4: f"0.0/{rhu(cor_gap, 1)}\\%", 5: f"\\na/{rhu(mw_cor_agr, 1)}\\%"},
            f"Table 1 p={p_str} MWPM",
        )
        total_asserts += _assert_row_cells(
            t1_rows, row_ptr + 2,
            {
                2: fmt_params_k(g["n_params"], 1),
                3: g_ler_str,
                4: f"{rhu(100 * g['gap_captured_vs_mwpm_std']['mean'], 1)}\\pm{rhu(100 * g['gap_captured_vs_mwpm_std']['sd'], 1)}\\%",
                5: f"{rhu(g_agr, 1)}\\pm{rhu(g_agr_sd, 1)}\\%",
                6: rhu(g["probing"]["active"]["ridge_trained_r2"]["mean"], 3),
            },
            f"Table 1 p={p_str} GRU128",
        )
        if p_str == "0.0100":
            w256 = summ["width_sweep"]["256"]
            w256_runs = [json.loads(p.read_text()) for p in sorted(runs_dir.glob("blockD_w256_s*.json"))]
            w256_gap, w256_gsd = _mean_sd(
                [100.0 * (r["decoding"]["ler_mwpm_std"] - r["decoding"]["ler_neural"]) / (r["decoding"]["ler_mwpm_std"] - r["decoding"]["ler_exact_bayes"]) for r in w256_runs]
            )
            w256_agr, w256_asd = _mean_sd([100.0 * float(r["rq4_hyperedges"]["neural_sides_with_exact"]) for r in w256_runs])
            total_asserts += _assert_row_cells(
                t1_rows, row_ptr + 3,
                {
                    2: fmt_params_k(w256["n_params"], 1),
                    3: f"{rhu(w256['ler_neural']['mean'], 4)}\\pm{rhu(w256['ler_neural']['sd'], 4)}",
                    4: f"{rhu(w256_gap, 1)}\\pm{rhu(w256_gsd, 1)}\\%",
                    5: f"{rhu(w256_agr, 1)}\\pm{rhu(w256_asd, 1)}\\%",
                    6: rhu(w256["active_ridge_r2"]["mean"], 3),
                },
                "Table 1 p=0.010 GRU256",
            )
            total_asserts += _assert_row_cells(
                t1_rows, row_ptr + 4,
                {
                    2: f"{fmt_params_k(c['n_params'], 0)}/{fmt_params_k(l_add['n_params'], 1)}",
                    3: f"{rhu(c['ler_neural']['mean'], 4)}/{rhu(l_add['ler_neural']['mean'], 4)}",
                    4: gap_bound,
                    5: f"{rhu(c_agr, 1)}/{rhu(l_agr, 1)}\\%",
                    6: f"{rhu(c['probing']['active']['ridge_trained_r2']['mean'], 3)}/{rhu(l_add['probing']['active']['ridge_trained_r2']['mean'], 3)}",
                },
                "Table 1 p=0.010 Causal/Add",
            )
            total_asserts += _assert_row_cells(
                t1_rows, row_ptr + 5,
                {
                    2: fmt_params_k(abl["n_params"], 1),
                    3: f"{rhu(abl['ler_neural']['mean'], 4)}\\pm{rhu(abl['ler_neural']['sd'], 4)}",
                    4: f"{rhu(100 * abl['gap_captured_vs_mwpm_std']['mean'], 1)}\\pm{rhu(100 * abl['gap_captured_vs_mwpm_std']['sd'], 1)}\\%",
                    5: f"{rhu(100 * abl['hyperedge_sides_with_exact']['mean'], 1)}\\pm{rhu(100 * abl['hyperedge_sides_with_exact']['sd'], 1)}\\%",
                    6: rhu(abl["active_ridge_r2"]["mean"], 3),
                },
                "Table 1 p=0.010 Gated-LTF*",
            )
            row_ptr += 6
        else:
            total_asserts += _assert_row_cells(
                t1_rows, row_ptr + 3,
                {
                    2: f"{fmt_params_k(c['n_params'], 0)}/{fmt_params_k(l_add['n_params'], 1)}",
                    3: f"{rhu(c['ler_neural']['mean'], 4)}/{rhu(l_add['ler_neural']['mean'], 4)}",
                    4: gap_bound,
                    5: f"{rhu(c_agr, 1)}/{rhu(l_agr, 1)}\\%",
                    6: f"{rhu(c['probing']['active']['ridge_trained_r2']['mean'], 3)}/{rhu(l_add['probing']['active']['ridge_trained_r2']['mean'], 3)}",
                },
                f"Table 1 p={p_str} Causal/Add",
            )
            row_ptr += 4

    si = up["u4a_si1000_asymmetric_superconducting_noise"]
    si_ler, si_sd = _mean_sd([float(r["ler"]) for r in si["gru_runs"]])
    si_gap, si_gsd = _mean_sd([100.0 * float(r["gap_captured"]) for r in si["gru_runs"]])
    si_r2, _ = _mean_sd([float(r["active_f4_ridge_r2"]) for r in si["gru_runs"]])
    si_pw_gap = 100.0 * (si["ler_mwpm_std"] - si["ler_pairwise_bayes"]) / (si["ler_mwpm_std"] - si["ler_exact_bayes"])
    si_cor_gap = 100.0 * (si["ler_mwpm_std"] - si["ler_mwpm_corr"]) / (si["ler_mwpm_std"] - si["ler_exact_bayes"])
    total_asserts += _assert_row_cells(
        t1_rows, row_ptr,
        {3: f"{rhu(si['ler_exact_bayes'], 4)}/{rhu(si['ler_pairwise_bayes'], 4)}", 4: f"100/{rhu(si_pw_gap, 1)}\\%"},
        "Table 1 SI1000 Exact",
    )
    total_asserts += _assert_row_cells(
        t1_rows, row_ptr + 1,
        {3: f"{rhu(si['ler_mwpm_std'], 4)}/{rhu(si['ler_mwpm_corr'], 4)}", 4: f"0.0/{rhu(si_cor_gap, 1)}\\%"},
        "Table 1 SI1000 MWPM",
    )
    total_asserts += _assert_row_cells(
        t1_rows, row_ptr + 2,
        {
            2: fmt_params_k(up["u2_u3_controlled_factorial_and_deconfounded_steering"]["gru_1bit"]["n_params"], 1),
            3: f"{rhu(si_ler, 4)}\\pm{rhu(si_sd, 4)}",
            4: f"{rhu(si_gap, 1)}\\pm{rhu(si_gsd, 1)}\\%",
            6: rhu(si_r2, 3),
        },
        "Table 1 SI1000 GRU",
    )
    g005_sd = cells["surf_d3_R8_p0.0050__gru"]["ler_neural"]["sd"]
    total_asserts += _assert_caption_tokens(t1, "Table 1 fn", [f"{rhu(g005_sd * 1e5, 2)} \\times 10^-5"])

    # ------------------------------------------------------------------
    # Table 2: Stage-2 Factorial (Positional Row x Col; excludes bug-stopped imitator)
    # ------------------------------------------------------------------
    t2 = _extract_label_block(tex, "tab:factorial")
    t2_rows = _parse_tabular_rows(t2, 0)
    rung = up["u1_three_rung_hyperedge_split"]
    ceil = up["u1_exact_representation_ceilings"]
    fac = up["u2_u3_controlled_factorial_and_deconfounded_steering"]
    total_asserts += _assert_row_cells(t2_rows, 1, {5: rhu(ceil["exact_hellinger_to_f4_linear_r2"], 3), 8: "1.000"}, "Table 2 Ref sqrt(b)->f4")
    total_asserts += _assert_row_cells(t2_rows, 2, {5: "1.000", 7: rhu(ceil["exact_f4_to_logit_eta_linear_r2"], 3), 8: rhu(ceil["exact_f4_to_hellinger16_linear_r2"], 3)}, "Table 2 Ref f4")
    total_asserts += _assert_row_cells(t2_rows, 3, {6: rhu(ceil["rawhist_to_f4_perp_mlp_r2"], 3), 7: rhu(ceil["rawhist_to_logit_eta_mlp_r2"], 3), 8: rhu(ceil["rawhist_to_hellinger16_mlp_r2"], 3)}, "Table 2 RawMLP")
    t2_order = ("gru_1bit", "gru_aux", "gated_ltf_1bit", "gated_ltf_aux", "additive_ltf_1bit", "additive_ltf_aux", "gru_graphlike_ref")
    for idx_c, cond in enumerate(t2_order):
        entry = fac[cond]
        b = entry["bootstrap_ler_and_gap"]
        ps = entry["per_seed"]
        lam, _ = _mean_sd([float(s["probing_active"]["lambda_1d"]["ridge_r2"]) for s in ps])
        f4, _ = _mean_sd([float(s["probing_active"]["f4_64future"]["ridge_r2"]) for s in ps])
        fp, _ = _mean_sd([float(s["probing_active"]["f4_perp_spatial_interaction"]["ridge_r2"]) for s in ps])
        eta, _ = _mean_sd([float(s["probing_active"]["logit_eta_boundary"]["ridge_r2"]) for s in ps])
        hell, _ = _mean_sd([float(s["probing_active"]["hellinger_pca16_joint"]["ridge_r2"]) for s in ps])
        dfp, _ = _mean_sd([float(s["hyperedges"]["delta_f_pairwise_partial_r2"]) for s in ps])
        hyp, _ = _mean_sd([100.0 * float(s["hyperedges"]["sides_with_exact_vs_pairwise"]) for s in ps])
        nr, _ = _mean_sd([float(s["triad_equivalence"]["neural_shift_ratio"]) for s in ps])
        er, _ = _mean_sd([float(s["triad_equivalence"]["exact_bayes_shift_ratio"]) for s in ps])
        total_asserts += _assert_row_cells(
            t2_rows, 4 + idx_c,
            {
                1: fmt_params_k(entry["n_params"], 1),
                2: rhu(b["ler_mean"], 4),
                3: f"{rhu(100 * b['gap_mean'], 1)}\\% [{rhu(100 * b['gap_ci95_low'], 1)}, {rhu(100 * b['gap_ci95_high'], 1)}]",
                4: rhu(lam, 3),
                5: rhu(f4, 3),
                6: rhu(fp, 3),
                7: rhu(eta, 3),
                8: rhu(hell, 3),
                9: rhu(dfp, 3),
                10: f"{rhu(hyp, 1)}\\%",
                11: f"{rhu(nr, 2)}/{rhu(er, 1)}\\times",
            },
            f"Table 2 {cond}",
        )
    gru1_eta_mlp, _ = _mean_sd([float(s["probing_active"]["logit_eta_boundary"]["mlp_r2"]) for s in fac["gru_1bit"]["per_seed"]])
    gru1_hel_mlp, _ = _mean_sd([float(s["probing_active"]["hellinger_pca16_joint"]["mlp_r2"]) for s in fac["gru_1bit"]["per_seed"]])
    total_asserts += _assert_caption_tokens(
        t2, "Table 2 caption/fn",
        [
            rhu(rung["ler_exact_bayes"], 4),
            rhu(rung["ler_pairwise_bayes_ge3_only"], 4),
            rhu(rung["ler_stim_decomp_bayes"], 4),
            rhu(rung["ler_mwpm_corr"], 4),
            rhu(rung["ler_mwpm_std"], 4),
            f"n={rung['n_disagree_exact_vs_pairwise']:,}",
            rhu(ceil["rawhist_to_f4_perp_ridge_r2"], 3),
            rhu(_val(cells["surf_d3_R8_p0.0100__gru"]["probing"]["active"]["rawhist_ridge_r2"]), 3),
            rhu(_val(cells["surf_d3_R8_p0.0100__gru"]["probing"]["active"]["rawhist_mlp_r2"]), 3),
            rhu(gru1_eta_mlp, 3),
            rhu(gru1_hel_mlp, 3),
        ],
    )

    # ------------------------------------------------------------------
    # Table 3: Mid-Circuit Causal Subspace Steering (Positional Row x Col)
    # ------------------------------------------------------------------
    t3 = _extract_label_block(tex, "tab:causal")
    t3_rows = _parse_tabular_rows(t3, 0)
    g1_ps, gl_ps, gr_ps = fac["gru_1bit"]["per_seed"], fac["gated_ltf_aux"]["per_seed"], fac["gru_graphlike_ref"]["per_seed"]
    total_asserts += _assert_caption_tokens(
        t3, "Table 3 caption",
        [
            rhu(_mean_sd([float(s["steering_general"]["match_none"]) for s in g1_ps])[0], 3),
            rhu(_mean_sd([float(s["steering_general"]["match_full"]) for s in g1_ps])[0], 3),
            f"{rhu(_mean_sd([float(s['steering_lambda_matched']['match_none']) for s in g1_ps])[0], 3)} / {rhu(_mean_sd([float(s['steering_lambda_matched']['match_full']) for s in g1_ps])[0], 3)}",
            f"{rhu(_mean_sd([float(s['steering_lambda_matched']['match_none']) for s in gl_ps])[0], 3)} / {rhu(_mean_sd([float(s['steering_lambda_matched']['match_full']) for s in gl_ps])[0], 3)}",
            rhu(_mean_sd([float(s["steering_lambda_matched"]["ranks"]["16"]["leace_hellinger_match"]) for s in gr_ps])[0], 3),
            rhu(_mean_sd([float(s["steering_lambda_matched"]["ranks"]["16"]["pca_top_r_match"]) for s in gr_ps])[0], 3),
            f"{rhu(_mean_sd([float(s['steering_lambda_matched']['match_none']) for s in gr_ps])[0], 3)} / {rhu(_mean_sd([float(s['steering_lambda_matched']['match_full']) for s in gr_ps])[0], 3)}",
        ],
    )
    r_ptr = 1
    for mode, key, cond, ranks in (
        ("General", "steering_general", "gru_1bit", ("1", "4", "9", "16")),
        ("Lambda", "steering_lambda_matched", "gru_1bit", ("1", "2", "4", "9", "16")),
        ("Lambda", "steering_lambda_matched", "gated_ltf_aux", ("1", "4", "9", "16")),
    ):
        ps = fac[cond]["per_seed"]
        for r in ranks:
            lh, lhs = _mean_sd([float(s[key]["ranks"][r]["leace_hellinger_match"]) for s in ps])
            pc, pcs = _mean_sd([float(s[key]["ranks"][r]["pca_top_r_match"]) for s in ps])
            eu, _ = _mean_sd([float(s[key]["ranks"][r]["euclidean_row_match"]) for s in ps])
            rn, _ = _mean_sd([float(s[key]["ranks"][r]["cov_random_p95"]) for s in ps])
            das_v = [s[key]["ranks"][r]["das_orthogonal_match"] for s in ps if s[key]["ranks"][r]["das_orthogonal_match"] is not None]
            str_v = [s[key]["ranks"][r]["leace_structured_boundary_match"] for s in ps if s[key]["ranks"][r]["leace_structured_boundary_match"] is not None]
            chk = {
                2: r,
                3: rhu(das_v[0], 3),
                4: f"{rhu(lh, 3)}\\pm{rhu(lhs, 3)}",
                6: f"{rhu(pc, 3)}\\pm{rhu(pcs, 3)}",
                7: rhu(eu, 3),
                8: rhu(rn, 3),
            }
            if str_v:
                chk[5] = rhu(float(np.mean(str_v)), 3)
            total_asserts += _assert_row_cells(t3_rows, r_ptr, chk, f"Table 3 {mode} {cond} r={r}")
            r_ptr += 1

    # ------------------------------------------------------------------
    # Table 4: Family I & Family II Hypothesis Registry (Positional Row x Col)
    # ------------------------------------------------------------------
    t4 = _extract_label_block(tex, "tab:registry")
    t4_rows = _parse_tabular_rows(t4, 0)
    by_arch: dict[str, list[dict]] = {"gru": [], "looped_tf": []}
    for arch, bucket in by_arch.items():
        for p in sorted(runs_dir.glob(f"blockA_surf_d3_R8_p0.0100_{arch}_s*.json")):
            bucket.append(json.loads(p.read_text()))
    gl_seeds = abl["per_seed_runs"]
    raw_mlp_ref = float(by_arch["gru"][0]["rq1_probing"]["active"]["rawhist_mlp_r2"])
    raw_rid_ref = float(by_arch["gru"][0]["rq1_probing"]["active"]["rawhist_ridge_r2"])
    myop_ref = float(by_arch["gru"][0]["rq1_probing"]["pure_memory"]["myopic2_mlp_r2"])

    fam1_raw, fam1_stats = {}, {}
    for arch, grp in by_arch.items():
        i1 = [float(g["rq1_probing"]["active"]["ridge_trained_r2"]) - float(g["rq1_probing"]["active"]["rawhist_mlp_r2"]) for g in grp]
        i2 = [float(g["rq3_causal"]["belief_equivalence"]["contrast_to_matched_shift_ratio"]) for g in grp]
        i3 = [float(g["rq4_hyperedges"]["hyperedge_residual_r2_trained"]) - float(g["rq4_hyperedges"]["hyperedge_residual_r2_init"]) for g in grp]
        for tid, vals, bar in (("I.1", i1, 0.08), ("I.2", i2, 2.0), ("I.3", i3, 0.10)):
            res = ttest_1samp(vals, popmean=bar, alternative="greater")
            fam1_raw[f"{arch}_{tid}"] = float(res.pvalue)
            m, s = _mean_sd(vals)
            fam1_stats[f"{arch}_{tid}"] = (m, s, float(res.statistic))
    fam1_holm = holm_bonferroni(fam1_raw)

    fam2_raw, fam2_stats = {}, {}
    for arch, grp in by_arch.items():
        ii1 = [float(g["rq1_probing"]["active"]["ridge_trained_r2"]) - float(g["rq1_probing"]["active"]["rawhist_ridge_r2"]) for g in grp]
        ii2 = [float(g["rq1_probing"]["active"]["mlp_trained_r2"]) - float(g["rq1_probing"]["active"]["rawhist_mlp_r2"]) for g in grp]
        ii3 = [float(g["rq1_probing"]["pure_memory"]["ridge_trained_r2"]) - float(g["rq1_probing"]["pure_memory"]["myopic2_mlp_r2"]) for g in grp]
        ii4 = [float(g["rq3_causal"]["belief_equivalence"]["contrast_to_matched_shift_ratio"]) for g in grp]
        ii5 = [float(g["rq3_causal"]["subspace_sweep"]["ranks"]["1"]["leace_oblique_match"]) - float(g["rq3_causal"]["subspace_sweep"]["ranks"]["1"]["var_matched_random_p95"]) for g in grp]
        ii6 = [float(g["rq4_hyperedges"]["hyperedge_residual_r2_trained"]) - float(g["rq4_hyperedges"]["hyperedge_residual_r2_init"]) for g in grp]
        for tid, vals, bar in (("II.1", ii1, 0.30), ("II.2", ii2, 0.00), ("II.3", ii3, 0.50), ("II.4", ii4, 2.50), ("II.5", ii5, 0.50), ("II.6", ii6, 0.10)):
            res = ttest_1samp(vals, popmean=bar, alternative="greater")
            fam2_raw[f"{arch}_{tid}"] = float(res.pvalue)
            m, s = _mean_sd(vals)
            fam2_stats[f"{arch}_{tid}"] = (m, s, float(res.statistic))
    fam2_holm = holm_bonferroni(fam2_raw)

    gl_means = {
        "I.1": abl["active_ridge_r2"]["mean"] - raw_mlp_ref,
        "I.2": abl["belief_equivalence_shift_ratio"]["mean"],
        "I.3": float(np.mean([float(r["rq4_hyperedges"]["hyperedge_residual_r2_trained"]) - float(r["rq4_hyperedges"]["hyperedge_residual_r2_init"]) for r in gl_seeds])),
        "II.1": abl["active_ridge_r2"]["mean"] - raw_rid_ref,
        "II.2": abl["active_mlp_r2"]["mean"] - raw_mlp_ref,
        "II.3": abl["pure_memory_ridge_r2"]["mean"] - myop_ref,
        "II.4": abl["belief_equivalence_shift_ratio"]["mean"],
        "II.5": float(np.mean([float(r["rq3_causal"]["subspace_sweep"]["ranks"]["1"]["leace_oblique_match"]) - float(r["rq3_causal"]["subspace_sweep"]["ranks"]["1"]["var_matched_random_p95"]) for r in gl_seeds])),
        "II.6": float(np.mean([float(r["rq4_hyperedges"]["hyperedge_residual_r2_trained"]) - float(r["rq4_hyperedges"]["hyperedge_residual_r2_init"]) for r in gl_seeds])),
    }
    t4_specs = [
        ("I.1", fam1_stats, fam1_raw, fam1_holm),
        ("I.2", fam1_stats, fam1_raw, fam1_holm),
        ("I.3", fam1_stats, fam1_raw, fam1_holm),
        ("II.1", fam2_stats, fam2_raw, fam2_holm),
        ("II.2", fam2_stats, fam2_raw, fam2_holm),
        ("II.3", fam2_stats, fam2_raw, fam2_holm),
        ("II.4", fam2_stats, fam2_raw, fam2_holm),
        ("II.5", fam2_stats, fam2_raw, fam2_holm),
        ("II.6", fam2_stats, fam2_raw, fam2_holm),
    ]
    for idx_t, (tid, sd_map, raw_map, holm_map) in enumerate(t4_specs):
        gm, gs, gt = sd_map[f"gru_{tid}"]
        lm, _, _ = sd_map[f"looped_tf_{tid}"]
        is_ratio = tid in ("I.2", "II.4")
        gm_s = rhu(gm, 3) if is_ratio else _signed_rhu(gm, 3)
        lm_s = rhu(lm, 3) if is_ratio else ("+0.000" if abs(lm) < 5e-4 else _signed_rhu(lm, 3))
        gl_s = rhu(gl_means[tid], 3) if is_ratio else _signed_rhu(gl_means[tid], 3)
        assert t4_rows[1 + idx_t][0].startswith(f"{tid} "), f"Table 4 row order mismatch: {t4_rows[1 + idx_t][0]}"
        total_asserts += _assert_row_cells(
            t4_rows, 1 + idx_t,
            {
                2: f"{gm_s}\\pm{rhu(gs, 3)}",
                3: rhu(gt, 2),
                4: fmt_pval_tex(raw_map[f"gru_{tid}"], 4),
                5: fmt_pval_tex(holm_map[f"gru_{tid}"], 3),
                6: f"{lm_s} (1.0)",
                7: gl_s,
            },
            f"Table 4 {tid}",
        )

    # ------------------------------------------------------------------
    # Table 5: Depth Transfer, Width Sweep & Repetition Splits (Positional)
    # ------------------------------------------------------------------
    t5 = _extract_label_block(tex, "tab:scaling_rep")
    t5_ab = _parse_tabular_rows(t5, 0)
    t5_c = _parse_tabular_rows(t5, 1)
    lg = summ["length_generalization"]["gru"]
    for idx_r, r_k in enumerate(("4", "6", "8", "12", "16")):
        e = lg[r_k]
        gap = 100.0 * (e["ler_mwpm_std"] - e["ler_neural"]["mean"]) / (e["ler_mwpm_std"] - e["ler_exact_bayes"])
        chk = {1: rhu(e["ler_exact_bayes"], 4), 2: rhu(e["ler_mwpm_std"], 4), 3: rhu(e["ler_neural"]["mean"], 4), 4: f"{rhu(gap, 1)}\\%", 5: rhu(e["transferred_r8_probe_r2"]["mean"], 3)}
        if idx_r < 4:
            d_w = ("32", "64", "128", "256")[idx_r]
            w = summ["width_sweep"][d_w]
            wruns = [json.loads(p.read_text()) for p in sorted(runs_dir.glob(f"blockD_w{d_w}_s*.json"))]
            r1 = float(np.mean([x["rq3_causal"]["subspace_sweep"]["ranks"]["1"]["leace_oblique_match"] for x in wruns]))
            r16 = float(np.mean([x["rq3_causal"]["subspace_sweep"]["ranks"]["16"]["leace_oblique_match"] for x in wruns]))
            ex0, mw0 = wruns[0]["decoding"]["ler_exact_bayes"], wruns[0]["decoding"]["ler_mwpm_std"]
            wgap = 100.0 * (mw0 - w["ler_neural"]["mean"]) / (mw0 - ex0)
            chk.update({6: d_w, 7: fmt_params_k(w["n_params"], 1), 8: rhu(w["ler_neural"]["mean"], 4), 9: f"{rhu(wgap, 1)}\\%", 10: rhu(w["active_ridge_r2"]["mean"], 3), 11: f"{rhu(r1, 3)} / {rhu(r16, 3)}"})
        total_asserts += _assert_row_cells(t5_ab, 1 + idx_r, chk, f"Table 5AB R={r_k}")

    rep_nat = up["u1_repetition_native_uncorrupted_mwpm"]
    rep_idx = 1
    for d_c in (3, 5):
        for p_str in ("0.0100", "0.0200", "0.0500"):
            ck = f"rep_d{d_c}_R8_p{p_str}"
            rc = cells[f"{ck}__gru"]
            rn = rep_nat[ck]
            total_asserts += _assert_row_cells(
                t5_c, rep_idx,
                {
                    1: rhu(rc["ler_exact_bayes"], 4),
                    2: rhu(rc["ler_mwpm_std"], 4),
                    3: f"{rhu(rc['ler_neural']['mean'], 4)}\\pm{rhu(rc['ler_neural']['sd'], 4)}",
                    4: rhu(rc["probing"]["active"]["ridge_trained_r2"]["mean"], 3),
                    5: rhu(rc["probing"]["pure_memory"]["ridge_trained_r2"]["mean"], 3),
                    6: rhu(rc["probing"]["active"]["hellinger_pca16_r2"]["mean"], 3),
                    7: f"{rhu(rc['causal']['shift_ratio']['mean'], 2)}\\times",
                    8: f"{rhu(rn['ler_exact_bayes'], 4)} / {rhu(rn['ler_mwpm_native_uncorrupted'], 4)} / {rhu(rn['ler_mwpm_stim_decomposed_corrupted'], 4)}",
                },
                f"Table 5C {ck}",
            )
            rep_idx += 1
    rep_conv = up["u4b_rep_d5_converged"]
    rc_l, rc_sd = _mean_sd([float(v) for v in rep_conv["gru_aux_converged_lers"]])
    total_asserts += _assert_caption_tokens(t5, "Table 5 fn", [f"{rhu(rc_l, 4)} \\pm {rhu(rc_sd, 4)}", rhu(rep_conv["ler_mwpm_native"], 4)])

    # ------------------------------------------------------------------
    # Table 6 & Table 7: Stage-1 Probing Strata & Rank-1..32 Steering (Positional)
    # ------------------------------------------------------------------
    t6 = _extract_label_block(tex, "tab:probing_app")
    t6_rows = _parse_tabular_rows(t6, 0)
    fg = cells["surf_d3_R8_p0.0100__gru"]
    for idx_s, (st, st_lbl) in enumerate((("all", "All"), ("active", "Active"), ("ambiguous", "Ambiguous"), ("pure_memory", "Pure-Memory"))):
        pr = fg["probing"][st]
        n_sh = round(_val(pr["n_shots"]))
        total_asserts += _assert_row_cells(
            t6_rows, 1 + idx_s,
            {
                0: f"{st_lbl} ({n_sh:,})",
                1: f"{rhu(_val(pr['ridge_trained_r2']), 3)}\\pm{rhu(pr['ridge_trained_r2']['sd'], 3)}",
                2: rhu(_val(pr["mlp_trained_r2"]), 3),
                3: rhu(_val(pr["linearity_ratio"]), 3),
                4: rhu(_val(pr["kl_pseudo_r2"]), 3),
                5: rhu(_val(pr["ridge_init_r2"]), 3),
                6: rhu(_val(pr["rawhist_ridge_r2"]), 3),
                7: rhu(_val(pr["rawhist_mlp_r2"]), 3),
                8: rhu(_val(pr["myopic2_mlp_r2"]), 3),
                9: rhu(_val(pr["selectivity_hash_r2"]), 3),
            },
            f"Table 6 {st}",
        )

    t7 = _extract_label_block(tex, "tab:causal_app")
    t7_rows = _parse_tabular_rows(t7, 0)
    fg_runs = by_arch["gru"]
    mn, mns = _mean_sd([float(x["rq3_causal"]["subspace_sweep"]["match_none"]) for x in fg_runs])
    mf, mfs = _mean_sd([float(x["rq3_causal"]["subspace_sweep"]["match_full"]) for x in fg_runs])
    total_asserts += _assert_caption_tokens(t7, "Table 7 caption", [f"{rhu(mn, 3)} \\pm {rhu(mns, 3)}", f"{rhu(mf, 3)} \\pm {rhu(mfs, 3)}"])
    for idx_rk, rk in enumerate(("1", "2", "4", "9", "16", "32")):
        le, les = _mean_sd([float(x["rq3_causal"]["subspace_sweep"]["ranks"][rk]["leace_oblique_match"]) for x in fg_runs])
        rc_v, _ = _mean_sd([100.0 * float(x["rq3_causal"]["subspace_sweep"]["ranks"][rk]["leace_normalized_recovery"]) for x in fg_runs])
        pc_v, pcs = _mean_sd([float(x["rq3_causal"]["subspace_sweep"]["ranks"][rk]["pca_top_r_match"]) for x in fg_runs])
        eu_v, eus = _mean_sd([float(x["rq3_causal"]["subspace_sweep"]["ranks"][rk]["euclidean_row_match"]) for x in fg_runs])
        rn_v, rns = _mean_sd([float(x["rq3_causal"]["subspace_sweep"]["ranks"][rk]["var_matched_random_p95"]) for x in fg_runs])
        sh_v, shs = _mean_sd([float(x["rq3_causal"]["subspace_sweep"]["ranks"][rk]["shuffled_belief_match"]) for x in fg_runs])
        cp_v, cps = _mean_sd([float(x["rq3_causal"]["subspace_sweep"]["ranks"][rk]["complement_swap_match"]) for x in fg_runs])
        total_asserts += _assert_row_cells(
            t7_rows, 1 + idx_rk,
            {
                0: rk,
                1: f"{rhu(le, 3)}\\pm{rhu(les, 3)}",
                2: f"{rhu(rc_v, 1)}\\%",
                3: f"{rhu(pc_v, 3)}\\pm{rhu(pcs, 3)}",
                4: f"{rhu(eu_v, 3)}\\pm{rhu(eus, 3)}",
                5: f"{rhu(rn_v, 3)}\\pm{rhu(rns, 3)}",
                6: f"{rhu(sh_v, 3)}\\pm{rhu(shs, 3)}",
                7: f"{rhu(cp_v, 3)}\\pm{rhu(cps, 3)}",
            },
            f"Table 7 r={rk}",
        )

    # ------------------------------------------------------------------
    # Table 8: Complete 18-Patch Physical Willow Audit (Positional Row x Col)
    # ------------------------------------------------------------------
    t8 = _extract_label_block(tex, "tab:willow_all18")
    t8_rows = _parse_tabular_rows(t8, 0)
    w_add = add["willow_18patch_shapley_and_mcnemar"]
    pkeys = sorted(w1["patches"])
    assert len(pkeys) == 18
    for idx_p, pk in enumerate(pkeys):
        d1 = w1["patches"][pk]
        da = w_add["patches"][pk]
        # Exact row-by-cell check for Table 8 including continuity-corrected z on Mean and SD row
        total_asserts += _assert_row_cells(
            t8_rows, 1 + idx_p,
            {
                0: pk.replace("/r10", "").replace("d3_at_", ""),
                1: rhu(d1["ler_exact_dem"], 4),
                2: rhu(d1["ler_libra_rl"], 4),
                3: rhu(d1["ler_harmony_rl"], 4),
                4: rhu(d1["ler_cm_rl"], 4),
                5: rhu(d1["ler_pairwise_bayes"], 4),
                6: rhu(d1["ler_mwpm_std"], 4),
                7: f"{rhu(100.0 * da['forward_ge3_share'], 1)}\\%",
                8: f"{rhu(100.0 * da['shapley_ge3_share'], 1)}\\%",
                9: _signed_rhu(da["mcnemar_exact_vs_libra_z"], 2),
            },
            f"Table 8 {pk}",
        )
    # Summary rows at row 19 (Mean) and row 20 (Cross-dataset SD)
    w1_vals = list(w1["patches"].values())
    mc_lib = w_add["pooled_mcnemar_exact_vs"]["libra_rl"]
    mc_har = w_add["pooled_mcnemar_exact_vs"]["harmony_rl"]
    mc_cm = w_add["pooled_mcnemar_exact_vs"]["cm_rl"]
    z_cc_lib = (abs(mc_lib["n_exact_only_correct"] - mc_lib["n_other_only_correct"]) - 1.0) / math.sqrt(mc_lib["n_exact_only_correct"] + mc_lib["n_other_only_correct"])
    z_cc_har = (abs(mc_har["n_exact_only_correct"] - mc_har["n_other_only_correct"]) - 1.0) / math.sqrt(mc_har["n_exact_only_correct"] + mc_har["n_other_only_correct"])
    z_cc_cm = (abs(mc_cm["n_exact_only_correct"] - mc_cm["n_other_only_correct"]) - 1.0) / math.sqrt(mc_cm["n_exact_only_correct"] + mc_cm["n_other_only_correct"])
    w1_wins = sum(1 for r in w1_vals if r["ler_exact_dem"] < r["ler_libra_rl"])
    by_loc: dict[str, list[tuple[float, float, float]]] = {}
    for pk, d1 in w1["patches"].items():
        loc = pk.split("/")[0]
        by_loc.setdefault(loc, []).append((d1["ler_exact_dem"], d1["ler_libra_rl"], w_add["patches"][pk]["shapley_ge3_share"]))
    loc_wins = sum(1 for vs in by_loc.values() if float(np.mean([v[0] for v in vs])) < float(np.mean([v[1] for v in vs])))
    loc_shap_mean, loc_shap_sd = _mean_sd([float(np.mean([v[2] for v in vs])) for vs in by_loc.values()])
    total_asserts += _assert_row_cells(
        t8_rows, 19,
        {
            1: rhu(_mean_sd([r["ler_exact_dem"] for r in w1_vals])[0], 4),
            2: rhu(_mean_sd([r["ler_libra_rl"] for r in w1_vals])[0], 4),
            3: rhu(_mean_sd([r["ler_harmony_rl"] for r in w1_vals])[0], 4),
            4: rhu(_mean_sd([r["ler_cm_rl"] for r in w1_vals])[0], 4),
            5: rhu(_mean_sd([r["ler_pairwise_bayes"] for r in w1_vals])[0], 4),
            6: rhu(_mean_sd([r["ler_mwpm_std"] for r in w1_vals])[0], 4),
            7: f"{rhu(100.0 * w_add['forward_ge3_share']['mean'], 1)}\\%",
            8: f"{rhu(100.0 * w_add['shapley_ge3_share']['mean'], 1)}\\%",
            9: f"+{rhu(z_cc_lib, 2)}",
        },
        "Table 8 Mean",
    )
    total_asserts += _assert_row_cells(
        t8_rows, 20,
        {
            1: rhu(_mean_sd([r["ler_exact_dem"] for r in w1_vals])[1], 4),
            2: rhu(_mean_sd([r["ler_libra_rl"] for r in w1_vals])[1], 4),
            3: rhu(_mean_sd([r["ler_harmony_rl"] for r in w1_vals])[1], 4),
            4: rhu(_mean_sd([r["ler_cm_rl"] for r in w1_vals])[1], 4),
            5: rhu(_mean_sd([r["ler_pairwise_bayes"] for r in w1_vals])[1], 4),
            6: rhu(_mean_sd([r["ler_mwpm_std"] for r in w1_vals])[1], 4),
            7: f"{rhu(100.0 * w_add['forward_ge3_share']['sd'], 1)}\\%",
            8: f"{rhu(100.0 * w_add['shapley_ge3_share']['sd'], 1)}\\%",
            9: f"({w1_wins}/18, {loc_wins}/9 loc.)",
        },
        "Table 8 SD",
    )
    cm_si_m, cm_si_sd = _mean_sd([r["ler_cm_si1000"] for r in w1_vals])
    dc_m, dc_sd = _mean_sd([r["ler_stim_decomp_bayes"] for r in w1_vals])
    agr_lib_m = 100.0 * float(np.mean([r["agr_exact_vs_libra"] for r in w1_vals]))
    total_asserts += _assert_caption_tokens(
        t8, "Table 8 caption",
        [
            f"{rhu(agr_lib_m, 2)}\\%",
            f"+{mc_lib['net_exact_minus_other']}",
            f"z={rhu(z_cc_lib, 2)}",
            fmt_pval_tex(mc_lib["p_two_sided"], 3),
            f"z={rhu(z_cc_har, 2)}",
            f"z={rhu(z_cc_cm, 2)}",
            f"{rhu(cm_si_m, 4)} \\pm {rhu(cm_si_sd, 4)}",
            f"{rhu(dc_m, 4)} \\pm {rhu(dc_sd, 4)}",
            f"{rhu(100.0 * loc_shap_mean, 1)}\\% \\pm {rhu(100.0 * loc_shap_sd, 1)}\\%",
            rhu(w_add["patches"]["d3_at_q6_3/Z/r10"]["ler_split2_first"], 4),
        ],
    )

    # ------------------------------------------------------------------
    # Table 9: 3-Patch Willow Neural Probing & Steering (Positional Row x Col)
    # ------------------------------------------------------------------
    t9 = _extract_label_block(tex, "tab:willow_app")
    t9_rows = _parse_tabular_rows(t9, 0)
    r9_ptr = 1
    cap9_toks: list[str] = []
    willow_aux_ft_gaps: list[float] = []
    for slug in ("d3_at_q6_3_Z_r10", "d3_at_q6_7_Z_r10", "d3_at_q6_7_X_r10"):
        wd = _load_strict_json(root / "results" / "upgrades" / "v11_willow" / f"w2_{slug}.json")
        hb = wd["hw_baselines_pair4"]
        ar = wd["analytical_and_raw_refs_hw"]
        se_key = slug.replace("d3_at_", "").replace("_r10", "")
        se_p4 = add["willow_pair4_binomial_se_audit"][se_key]["binomial_se_ler"]
        cap9_toks.extend(
            [
                fmt_params_k(wd["conditions"]["gru_1bit"][0]["n_params"], 1),
                rhu(hb["ler_exact_dem"], 4),
                rhu(hb["ler_libra_rl"], 4),
                rhu(hb["ler_harmony_rl"], 4),
                rhu(hb["ler_cm_rl"], 4),
                rhu(hb["ler_pairwise_bayes"], 4),
                rhu(hb["ler_mwpm_std"], 4),
                f"\\pm {rhu(se_p4, 4)}",
                rhu(ar["exact_hellinger_to_f5_linear_r2"], 3),
                rhu(ar["rawhist_to_f5_ridge_r2"], 3),
                rhu(ar["rawhist_to_f5_mlp_r2"], 3),
            ]
        )
        for ck in ("gru_1bit", "gru_aux", "gru_graphlike_ref"):
            runs = wd["conditions"][ck]
            zs = [r["zero_shot_hw"] for r in runs]
            ft = [r["finetuned_hw"] for r in runs if r["finetuned_hw"] is not None]
            z_ler = float(np.mean([g["ler_test_hw"] for g in zs]))
            z_gap = float(np.mean([100.0 * (hb["ler_mwpm_std"] - g["ler_test_hw"]) / (hb["ler_mwpm_std"] - hb["ler_exact_dem"]) for g in zs]))
            if ft:
                f_ler = float(np.mean([g["ler_test_hw"] for g in ft]))
                f_gap = float(np.mean([100.0 * (hb["ler_mwpm_std"] - g["ler_test_hw"]) / (hb["ler_mwpm_std"] - hb["ler_exact_dem"]) for g in ft]))
                ler_cell = f"{_strip0(rhu(z_ler, 4))}/{_strip0(rhu(f_ler, 4))}"
                gap_cell = f"{rhu(z_gap, 1)}/{rhu(f_gap, 1)}\\%"
                if ck == "gru_aux":
                    willow_aux_ft_gaps.append(f_gap)
                    cap9_toks.extend(
                        [
                            rhu(float(np.mean([g["probing_active"]["f5_ridge_r2"] for g in ft])), 3),
                            rhu(float(np.mean([g["probing_active"]["logit_eta_ridge_r2"] for g in ft])), 3),
                            f"{rhu(100.0 * float(np.mean([g['hyperedge_disagree_agreement'] for g in ft])), 1)}\\%",
                            rhu(float(np.mean([g["triads_hw"]["neural_ratio"] for g in ft])), 2),
                        ]
                    )
            else:
                ler_cell = _strip0(rhu(z_ler, 4))
                gap_cell = f"{rhu(z_gap, 1)}\\%"
            cap9_toks.append(str(zs[0]["n_disagree_exact_vs_pairwise"]))
            total_asserts += _assert_row_cells(
                t9_rows, r9_ptr,
                {
                    2: ler_cell,
                    3: gap_cell,
                    4: _strip0(rhu(float(np.mean([g["probing_active"]["f5_ridge_r2"] for g in zs])), 3)),
                    5: _strip0(rhu(float(np.mean([g["probing_active"]["logit_eta_ridge_r2"] for g in zs])), 3)),
                    6: _strip0(rhu(float(np.mean([g["probing_active"]["hellinger16_ridge_r2"] for g in zs])), 3)),
                    7: _strip0(rhu(float(np.mean([g["hyperedge_partial_r2"] for g in zs])), 3)),
                    8: f"{rhu(100.0 * float(np.mean([g['hyperedge_disagree_agreement'] for g in zs])), 1)}\\%",
                    9: f"{rhu(float(np.mean([g['triads_hw']['neural_ratio'] for g in zs])), 2)}/{rhu(float(np.mean([g['triads_hw']['exact_ratio'] for g in zs])), 1)}",
                    10: _strip0(rhu(float(np.mean([g["steering_general_hw"]["ranks"]["1"]["leace_hellinger"] for g in zs])), 3)),
                    11: f"{_strip0(rhu(float(np.mean([g['steering_lambda_matched_hw']['ranks']['1']['leace_structured'] for g in zs])), 3))}/{_strip0(rhu(float(np.mean([g['steering_lambda_matched_hw']['ranks']['16']['pca'] for g in zs])), 3))}",
                },
                f"Table 9 {slug} {ck}",
            )
            r9_ptr += 1
    total_asserts += _assert_caption_tokens(t9, "Table 9 caption/fn", cap9_toks)

    # ------------------------------------------------------------------
    # Table 10: Exploratory Rotated d=5 Decoding & Steering (Positional)
    # ------------------------------------------------------------------
    t10 = _extract_label_block(tex, "tab:d5_steering_app")
    t10_a = _parse_tabular_rows(t10, 0)
    t10_b = _parse_tabular_rows(t10, 1)
    d5 = up["u4c_surface_d5_bridge"]
    d5_1b_l, d5_1b_sd = _mean_sd([float(r["ler_test"]) for r in d5["models"]["gru_d192_1bit"]])
    d5_ax_l, d5_ax_sd = _mean_sd([float(r["ler_test"]) for r in d5["models"]["gru_d192_aux"]])
    d5_gl_l, d5_gl_sd = _mean_sd([float(r["ler_test"]) for r in d5["models"]["gated_ltf_aux"]])
    d5_1b_r, _ = _mean_sd([float(r["surrogate_32suffix_ridge_r2"]) for r in d5["models"]["gru_d192_1bit"]])
    d5_ax_r, _ = _mean_sd([float(r["surrogate_32suffix_ridge_r2"]) for r in d5["models"]["gru_d192_aux"]])
    d5_gl_r, _ = _mean_sd([float(r["surrogate_32suffix_ridge_r2"]) for r in d5["models"]["gated_ltf_aux"]])
    d5_raw_r = float(d5["models"]["gru_d192_1bit"][0]["surrogate_32suffix_rawhist_ridge_r2"])

    d5_sp_1b = _load_strict_json(root / "results" / "upgrades" / "v11_d5" / "d5_spatial_1bit_s52001.json")
    d5_sp_aux = [_load_strict_json(root / "results" / "upgrades" / "v11_d5" / f"d5_spatial_aux_s{s}.json") for s in (52001, 52002)]
    d5_sp_gl = _load_strict_json(root / "results" / "upgrades" / "v11_d5" / "d5_spatial_graphlike_ref_s52001.json")
    sp_aux_ler, sp_aux_sd = _mean_sd([float(r["ler_neural"]) for r in d5_sp_aux])
    sp_aux_gap, _ = _mean_sd([100.0 * float(r["gap_vs_mwpm_std_toward_corr"]) for r in d5_sp_aux])
    sp_aux_r2, _ = _mean_sd([float(r["probing_32suffix_mwpm_corr"]["ridge_r2"]) for r in d5_sp_aux])

    total_asserts += _assert_row_cells(t10_a, 1, {2: f"{rhu(d5['ler_mwpm_std'], 4)} / {rhu(d5['ler_mwpm_corr'], 4)}", 4: f"{rhu(d5_raw_r, 3)} (Raw)"}, "Table 10A ARM64 MWPM")
    total_asserts += _assert_row_cells(t10_a, 2, {1: fmt_params_k(d5["models"]["gru_d192_1bit"][0]["n_params"], 1), 2: f"{rhu(d5_1b_l, 4)} / {rhu(d5_ax_l, 4)}", 3: "< 0\\%", 4: f"{rhu(d5_1b_r, 3)} / {rhu(d5_ax_r, 3)}", 5: f"SD \\pm {rhu(d5_1b_sd, 4)} / {rhu(d5_ax_sd, 4)}"}, "Table 10A GRU192")
    total_asserts += _assert_row_cells(t10_a, 3, {1: fmt_params_k(d5["models"]["gated_ltf_aux"][0]["n_params"], 1), 2: f"{rhu(d5_gl_l, 4)}\\pm{rhu(d5_gl_sd, 4)}", 3: "< 0\\%", 4: rhu(d5_gl_r, 3)}, "Table 10A GatedLTF")
    total_asserts += _assert_row_cells(t10_a, 4, {2: f"{rhu(d5_sp_1b['ler_mwpm_std'], 4)} / {rhu(d5_sp_1b['ler_mwpm_corr'], 4)}", 4: f"{rhu(d5_sp_1b['probing_32suffix_mwpm_corr']['rawhist_ridge_r2'], 3)} (Raw)"}, "Table 10A x86 MWPM")
    total_asserts += _assert_row_cells(t10_a, 5, {1: fmt_params_k(d5_sp_1b["n_params"], 1), 2: rhu(d5_sp_1b["ler_neural"], 4), 3: f"{rhu(100.0 * d5_sp_1b['gap_vs_mwpm_std_toward_corr'], 1)}\\%", 4: rhu(d5_sp_1b["probing_32suffix_mwpm_corr"]["ridge_r2"], 3)}, "Table 10A Spatial 1B")
    total_asserts += _assert_row_cells(t10_a, 6, {1: fmt_params_k(d5_sp_aux[0]["n_params"], 1), 2: f"{rhu(sp_aux_ler, 4)}\\pm{rhu(sp_aux_sd, 4)}", 3: f"{rhu(sp_aux_gap, 1)}\\%", 4: rhu(sp_aux_r2, 3)}, "Table 10A Spatial Aux")
    total_asserts += _assert_row_cells(t10_a, 7, {1: fmt_params_k(d5_sp_gl["n_params"], 1), 2: rhu(d5_sp_gl["ler_neural"], 4), 3: "< 0\\%", 4: rhu(d5_sp_gl["probing_32suffix_mwpm_corr"]["ridge_r2"], 3)}, "Table 10A Spatial Graph")

    # Panel B header rows: 0 is superheader, 1 is column header, data starts at 2
    for idx_rk, rk in enumerate(("1", "4", "8", "16", "24", "32")):
        chk = {0: rk}
        for c_off, grp in ((1, d5_sp_aux), (5, [d5_sp_1b])):
            for m_off, mk in enumerate(("leace_match", "pca_match", "euclidean_match", "rand_p95")):
                chk[c_off + m_off] = rhu(float(np.mean([g["steering_mwpm_corr_t4"]["ranks"][rk][mk] for g in grp])), 3)
        total_asserts += _assert_row_cells(t10_b, 2 + idx_rk, chk, f"Table 10B r={rk}")
    total_asserts += _assert_caption_tokens(
        t10, "Table 10 caption",
        [
            rhu(d5_sp_1b["probing_32suffix_mwpm_corr"]["rawhist_mlp_r2"], 3),
            f"{rhu(float(np.mean([g['steering_mwpm_corr_t4']['match_none'] for g in d5_sp_aux])), 3)} / {rhu(float(np.mean([g['steering_mwpm_corr_t4']['match_full'] for g in d5_sp_aux])), 3)}",
            f"{rhu(d5_sp_1b['steering_mwpm_corr_t4']['match_none'], 3)} / {rhu(d5_sp_1b['steering_mwpm_corr_t4']['match_full'], 3)}",
            rhu(d5_sp_gl["steering_mwpm_corr_t4"]["ranks"]["1"]["leace_match"], 3),
        ],
    )

    # ------------------------------------------------------------------
    # Abstract, Conclusion, Appendix A Kill-Test, and Addendum Diagnostics
    # ------------------------------------------------------------------
    sim_sh = add["sim_shapley_three_rung"]
    pm_d = add["pymatching_low_p_same_basis_2det_diagnostic"]
    abs_m = re.search(r"\\begin\{abstract\}.*?\\end\{abstract\}", tex, flags=re.DOTALL)
    assert abs_m is not None
    total_asserts += _assert_caption_tokens(
        abs_m.group(0), "Abstract",
        [
            f"{w_add['total_shots']:,}",
            f"{rhu(100.0 * sim_sh['shapley_ge3_share'], 1)}\\%",
            f"{rhu(100.0 * w_add['shapley_ge3_share']['mean'], 1)}\\%",
            f"{rhu(100.0 * w_add['forward_ge3_share']['mean'], 1)}\\%",
            f"{rhu(100.0 * fac['gru_1bit']['bootstrap_ler_and_gap']['gap_mean'], 1)}\\%",
            f"{rhu(min(willow_aux_ft_gaps), 1)}\\%",
            f"{rhu(max(willow_aux_ft_gaps), 1)}\\%",
            rhu(sp_aux_ler, 4),
            rhu(d5_sp_1b["ler_mwpm_std"], 4),
            rhu(d5_sp_1b["ler_mwpm_corr"], 4),
        ],
    )
    conc_m = re.search(r"\\paragraph\{Conclusion\.\}.*?\\bibliographystyle", tex, flags=re.DOTALL)
    assert conc_m is not None
    total_asserts += _assert_caption_tokens(
        conc_m.group(0), "Conclusion",
        [
            f"{w_add['total_shots']:,}",
            f"{rhu(100.0 * sim_sh['shapley_ge3_share'], 1)}\\%",
            f"{rhu(100.0 * w_add['shapley_ge3_share']['mean'], 1)}\\%",
        ],
    )
    app_a = tex[tex.find("\\label{app:registry}") : tex.find("\\label{app:scaling}")]
    total_asserts += _assert_caption_tokens(
        app_a, "Appendix A kill-test & imitator",
        [
            rhu(kt["decoding_test"]["ler_gru"], 4),
            rhu(kt["decoding_test"]["ler_mwpm_std"], 4),
            rhu(fac["gru_mwpm_imitator_ref"]["bootstrap_ler_and_gap"]["ler_mean"], 4),
        ],
    )
    total_asserts += _assert_caption_tokens(
        tex, "Shapley & PyMatching addendum",
        [
            f"{rhu(100.0 * sim_sh['shapley_2det_share'], 1)}\\%",
            rhu(pm_d["p=0.003"]["ler_mwpm_std"], 4),
            rhu(pm_d["p=0.003"]["ler_mwpm_corr_default_stim"], 4),
            rhu(pm_d["p=0.003"]["ler_mwpm_corr_merged_same_basis_2det"], 4),
        ],
    )
    legacy_count = total_asserts
    total_asserts += verify_revision_checks(tex, root)
    assert legacy_count == 956, f"Legacy verifier count changed: {legacy_count}"
    print(f"ALL 10 TABLES + ABSTRACT + CONCLUSION + ADDENDUM EXACTLY VERIFIED ({total_asserts} round-half-up assertions passed).")


if __name__ == "__main__":
    main()
