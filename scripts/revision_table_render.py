"""Deterministic LaTeX renderers for the revision's new saved-record tables.

The source report is aggregate saved JSON, not raw shots or checkpoint output.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


def triad_table(report: dict) -> str:
    checks = report["triad_drift_checks"]
    conditions = checks["simulation_conditions"]
    names = [
        ("gru_1bit", r"\texttt{GRU} (1-Bit)"),
        ("gru_aux", r"\texttt{GRU} (+Aux)"),
        ("gated_ltf_1bit", r"\texttt{Gated-LTF} (1-Bit)"),
        ("gated_ltf_aux", r"\texttt{Gated-LTF} (+Aux)"),
        ("additive_ltf_1bit", r"\texttt{Add-LTF} (1-Bit)"),
        ("additive_ltf_aux", r"\texttt{Add-LTF} (+Aux)"),
        ("gru_graphlike_ref", r"\texttt{Graphlike GRU}"),
    ]
    stage1 = {
        "n_seeds": checks["stage1_gru_equivalent_nats"]["n"],
        "neural_shift_eq": checks["stage1_gru_equivalent_nats"],
        "neural_shift_cf": checks["stage1_gru_contrast_nats"],
        "ratio_of_seed_means": checks["stage1_gru_ratio_of_seed_means"],
        "mean_of_seed_ratios": checks["stage1_gru_mean_of_ratios"],
    }
    rows = []
    for key, label in [("stage1", r"\texttt{GRU} (1-Bit)"), *names]:
        row = stage1 if key == "stage1" else conditions[key]
        eq, cf = row["neural_shift_eq"], row["neural_shift_cf"]
        if key == "stage1":
            exact_ec, exact_ratio = r"\na", r"\na"
        else:
            exact_ec = f"{row['exact_bayes_shift_eq_nats']['mean']:.3f}/{row['exact_bayes_shift_cf_nats']['mean']:.3f}"
            exact_ratio = f"{row['exact_ratio_of_seed_means']:.3f}"
        rows.append(
            f"{'S1' if key == 'stage1' else 'S2'} & {label} & {row['n_seeds']} & "
            f"${eq['mean']:.3f}$/${cf['mean']:.3f}$ & "
            f"{row['ratio_of_seed_means']:.3f} & {row['mean_of_seed_ratios']['mean']:.3f} & "
            f"{exact_ec} & {exact_ratio} " + r"\\"
        )
    return rf"""\begin{{table}}[ht]
  \centering
  \caption{{\textbf{{Absolute final-logit drift before donor-response ratios.}} S1 is the pre-specified breadth study and S2 is the exploratory factorial. Each row gives arithmetic means of per-seed weak/contrast drifts in nats, the contrast-over-weak ratio (\texttt{{C/E}}, where \texttt{{E}} denotes the weak continuation-matched donor) of unrounded seed means (RoM), and the mean of per-seed ratios (MoR). Weak pairs approximately match 64 continuation log-odds with a distance caliper and distinct prefixes, while contrast pairs change the exact decision and are selected for posterior confidence $>0.08$. Both deliver an entire donor state and retain the recipient suffix as constructed off-natural-state tests. \texttt{{ExactBayes}} gives absolute drift and RoM on the same selected Stage-2 triples, and its higher ratios do not make weak model responses evidence of exact Bayesian updates.}}
  \label{{tab:triad_drift}}
  \footnotesize
  \setlength{{\tabcolsep}}{{2.4pt}}
  \begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llrrrrrr@{{}}}}
    \toprule
    Stage & Model & Seeds & Weak/contrast nats & C/E (RoM) & C/E (MoR) & Exact E/C & Exact C/E (RoM) \\
    \midrule
{chr(10).join(rows)}
    \bottomrule
  \end{{tabular*}}
\end{{table}}
"""


def cluster_table(report: dict) -> str:
    compare = report["hardware_exact_vs_libra"]
    rows = []
    for row in compare["clusters"]:
        assert row["n_datasets"] == 2 and row["n_shots"] == 100000
        name = row["cluster"].removeprefix("d3_at_").replace("_", r"\_")
        rows.append(
            f"\\texttt{{{name}}} & $100{{,}}000$ & {row['net_target_errors_avoided']}"
            f" & {row['net_errors_avoided_per_100k']:.1f} " + r"\\"
        )
    lo, hi = compare["student_t_95_interval_per_100k"]
    pairs = report["saved_agreement_integrity"]["pooled_cells_reconstructed_from_summaries"]
    mcnemar = report["saved_agreement_integrity"]["pooled_saved_mcnemar"]
    return rf"""\begin{{table}}[ht]
  \centering
  \caption{{\textbf{{Saved-record \texttt{{ExactDEM}} versus \texttt{{Libra}} comparisons on Willow.}} All locations have $d=3,R=10$. Each location pools its two preparation-basis datasets ($X+Z$ counts the two datasets and their complementary preparation words, not four independent experiments). Net errors avoided means Libra mistakes minus ExactDEM mistakes. The unweighted nine-location mean is {compare['mean_net_errors_avoided_per_100k']:.2f} per $100{{,}}000$ shots, with $95\%$ cluster-$t$ interval $[{lo:.2f},{hi:.2f}]$ ($df={compare['student_t_df']}$). All nine effects are positive. The two-sided centered exhaustive sign-flip calculation is $p={compare['exact_centered_sign_flip_p_two_sided']:.8f}$ ($2/512$), conditional on symmetric exchangeability of the nine observed effects and no balanced basis-pair assignment (not a randomized-hardware experiment or transfer estimate). Across {pairs['discordant']:,} discordant shots, reconstructed aggregates give {pairs['both_correct']:,} both-correct, {pairs['both_wrong']:,} both-wrong, {pairs['comparator_only']:,} ExactDEM-only-correct, and {pairs['target_only']:,} Libra-only-correct shots, net {pairs['comparator_only'] - pairs['target_only']}. Continuity-corrected McNemar gives $z={mcnemar['continuity_corrected_z_signed']:.2f}$, $p={mcnemar['continuity_corrected_p_two_sided']:.2e}$. No per-shot decoder output was archived, so this agreement reconstruction is not raw-prediction reproduction.}}
  \label{{tab:willow_pair}}
  \footnotesize
  \setlength{{\tabcolsep}}{{3pt}}
  \begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lrrr@{{}}}}
    \toprule
    Location & Shots ($X+Z$) & Net avoided & Net per $100{{,}}000$ \\
    \midrule
{chr(10).join(rows)}
    \bottomrule
  \end{{tabular*}}
\end{{table}}
"""


def willow_drift_table(report: dict) -> str:
    rows = []
    for row in report["triad_drift_checks"]["willow_aux_triads"]:
        name = (row["dataset"].removeprefix("d3_at_").removesuffix("/r10")
                .replace("_", r"\_"))
        for stage, label in (
            ("zero_shot", "Pretrained"),
            ("fine_tuned", "Fine-tuned"),
        ):
            value = row[stage]
            rows.append(
                f"\\texttt{{{name}}} & {label} & "
                f"${value['neural_shift_eq']['mean']:.3f}$/${value['neural_shift_cf']['mean']:.3f}$"
                f" & {value['ratio_of_preserved_means']:.3f}"
                f" & {value['mean_of_seed_ratios']['mean']:.3f}"
                f" & {'/'.join(str(n) for n in value['n_triads_per_seed'])} " + r"\\"
            )
    return rf"""\begin{{table}}[ht]
  \centering
  \caption{{\textbf{{Saved Willow pretrained and fine-tuned donor responses for \texttt{{GRU+Aux}}.}} The three datasets occupy two physical locations (\texttt{{q6\_7/Z}} and \texttt{{q6\_7/X}} are two preparation-basis datasets at one patch, not independent patch replication). Weak/contrast gives absolute drift in nats, and \texttt{{C/E}} denotes contrast-over-weak drift (\texttt{{E}} = weak continuation-matched donor). RoM is the ratio of unrounded seed-mean shifts and MoR is the mean of three per-seed ratios across seeds 51001, 51002, and 51003 (triple counts follow that order). Each weak match tests only 64 target continuation log-odds, and these values do not reconstruct complete posterior equivalence, directed sign flips, or native use. Exact trajectory equivalence, equivalence-preserving continuation scores, and local rollout recovery are unavailable. Pair-3 selection precedes held-out pair-4 evaluation. No checkpoint gradients or per-triad outputs were saved, and rows report pooled seed summaries on separately selected triples rather than independent shot-level samples.}}
  \label{{tab:willow_triad_absolute_drift}}
  \footnotesize
  \setlength{{\tabcolsep}}{{3.5pt}}
  \begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llrrrr@{{}}}}
    \toprule
    Patch/basis & GRU+Aux stage & Weak/contrast nats & C/E (RoM) & C/E (MoR) & Triples per seed \\
    \midrule
{chr(10).join(rows)}
    \bottomrule
  \end{{tabular*}}
\end{{table}}
"""


def render_tables(root: Path, report: dict) -> dict:
    paper = root / "paper"
    renderers = (
        ("generated_triad_drift_table.tex", triad_table),
        ("generated_willow_pair_table.tex", cluster_table),
        ("generated_willow_drift_table.tex", willow_drift_table),
    )
    filenames = [name for name, _renderer in renderers]
    for name, renderer in renderers:
        (paper / name).write_text(renderer(report))
    return {
        "manuscript_table_sources": [f"paper/{name}" for name in filenames],
        "generated_table_manifest": {
            "scope": "Saved aggregate records, not independently reproduced checkpoints or raw shots",
            "files": [f"paper/{name}" for name in filenames],
            "artifact_sha256": {
                f"paper/{name}": hashlib.sha256((paper / name).read_bytes()).hexdigest()
                for name in filenames
            },
            "ratio_definitions": {
                "RoM": "ratio of unrounded seed-mean absolute shifts",
                "MoR": "mean of per-seed absolute-shift ratios",
            },
        },
    }
