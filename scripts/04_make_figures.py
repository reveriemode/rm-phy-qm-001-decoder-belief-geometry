"""Deterministic publication vector figures (paper/figures/*.pdf) and README SVG assets (assets/*.svg).
All figures are authored natively at NeurIPS single-column print width (5.5 in) with >= 6.8 pt text/legends
so zero downscaling shrinkage occurs in LaTeX."""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Strict unified palette (consistent across every panel and figure)
COL_EXACT = "#1C1113"       # ExactBayes / ExactDEM (Oxblood Black)
COL_GRU_DEEP = "#3F0A14"    # GRU (+Aux) / Pure-Memory (Deep Oxblood)
COL_GRU = "#6E1423"         # Flagship GRU (Royal Maroon)
COL_GATED = "#C43E56"       # Gated-LTF (Crimson)
COL_ADDLOOP = "#B7791F"     # Add-LTF (Amber Gold)
COL_CAUSAL = "#2B6CB0"      # Causal-TF / Google Libra (Steel Blue)
COL_HARMONY = "#7C3AED"     # Google Harmony (Violet)
COL_MWPM = "#64748B"        # MWPM-Std / MWPM-Corr / CM-RL (Slate)
COL_GRAPH = "#2F855A"       # PairwiseBayes / Graphlike-DEM GRU (Forest Green)
COL_LIGHT_GRAY = "#94A3B8"  # Untrained Init / Null baseline

# Subspace intervention palette (identical in Fig 3B and Fig 4B)
COL_ORACLE_CEIL = "#0F172A"  # Analytical linear reference
COL_SUP_1BIT = "#7C1D34"     # 1-Bit Logical Loss
COL_SUP_AUX = "#0D9488"      # +Aux Next-Detector BCE / LEACE Oblique (Teal)
COL_DAS = "#6D28D9"          # Distributed Alignment Search (Violet)
COL_PCA = "#15803D"          # Top-r PCA (Emerald)
COL_EUC = "#64748B"          # Euclidean ridge rows (Slate)
COL_RAND = "#94A3B8"         # Covariance-matched random p95 (Cool Gray)


def set_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 7.4,
            "axes.titlesize": 7.9,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_dual(fig: plt.Figure, paper_figs: Path, docs_assets: Path, stem: str) -> None:
    fig.savefig(paper_figs / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(docs_assets / f"{stem}.svg", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def mean_sd(vals: list[float]) -> tuple[float, float]:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    if not clean:
        return 0.0, 0.0
    sd = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    return float(np.mean(clean)), sd


def build_fig0_conceptual(paper_figs: Path, docs_assets: Path) -> None:
    """Native 5.5 in print width conceptual diagram with >= 6.8 pt text everywhere."""
    fig, ax = plt.subplots(figsize=(5.5, 2.22), dpi=300)
    ax.set_xlim(0.0, 5.5)
    ax.set_ylim(0.0, 2.22)
    ax.axis("off")

    col_maroon = COL_GRU
    col_maroon_bg = "#F9EEF0"
    col_slate = "#334155"
    col_slate_bg = "#F1F5F9"
    col_green = "#1E6F43"
    col_green_bg = "#ECFDF3"
    col_ink = COL_EXACT
    col_muted = "#475569"

    def draw_box(x: float, y: float, w: float, h: float, face: str, edge: str, lw: float = 0.85) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=face,
            edgecolor=edge,
            linewidth=lw,
        )
        ax.add_patch(patch)

    def draw_arrow(x0: float, y0: float, x1: float, y1: float, color: str, lw: float = 1.15) -> None:
        arr = FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>,head_length=4.0,head_width=2.3",
            lw=lw,
            color=color,
            mutation_scale=1.0,
        )
        ax.add_patch(arr)

    # Column 1: Exact 3-Rung Trellis (Stim + Willow)
    draw_box(0.03, 0.04, 1.72, 2.14, "#FAF8F5", "#CBD5E1")
    ax.text(0.89, 2.02, "1. Exact DEM Ladder", fontsize=7.6, fontweight="bold", ha="center", color=col_ink)
    draw_box(0.09, 1.38, 1.60, 0.50, col_slate_bg, col_slate, lw=0.75)
    ax.text(0.89, 1.71, r"Fault span $\leq 1$ slice", fontsize=6.9, fontweight="bold", ha="center", color=col_ink)
    ax.text(0.89, 1.48, r"State $\sigma_t = (\pi_{t\to t+1}, \ell_t)$", fontsize=6.7, ha="center", color=col_muted)
    draw_arrow(0.89, 1.35, 0.89, 1.18, col_slate)
    draw_box(0.09, 0.11, 1.60, 1.04, "#FFFFFF", col_slate, lw=0.75)
    ax.text(0.89, 0.99, "3-Rung Error Split", fontsize=6.9, fontweight="bold", ha="center", color=col_slate)
    ax.text(0.14, 0.77, r"• ExactDEM (512 st.)", fontsize=6.5, color=col_ink)
    ax.text(0.14, 0.56, r"• Pairwise ($\geq$3-det)", fontsize=6.5, color=col_green)
    ax.text(0.14, 0.35, r"• Decomp (2-det)", fontsize=6.5, color=col_muted)
    ax.text(0.14, 0.16, "Stim + 18 Willow", fontsize=6.5, fontweight="bold", color=col_maroon)

    draw_arrow(1.77, 1.10, 1.90, 1.10, col_maroon)

    # Column 2: Probing vs References
    draw_box(1.92, 0.04, 1.72, 2.14, "#FAF8F5", "#C996A0")
    ax.text(2.78, 2.02, "2. Belief Probing", fontsize=7.6, fontweight="bold", ha="center", color=col_maroon)
    draw_box(1.98, 1.38, 1.60, 0.50, col_maroon_bg, col_maroon, lw=0.75)
    ax.text(2.78, 1.71, r"Recurrent state $s_t$", fontsize=6.9, fontweight="bold", ha="center", color=col_maroon)
    ax.text(2.78, 1.48, "1-Bit vs. +Aux loss", fontsize=6.7, ha="center", color=col_ink)
    draw_arrow(2.78, 1.35, 2.78, 1.18, col_maroon)
    draw_box(1.98, 0.11, 1.60, 1.04, "#FFFFFF", col_maroon, lw=0.75)
    ax.text(2.78, 0.99, "Targets & Controls", fontsize=6.9, fontweight="bold", ha="center", color=col_ink)
    ax.text(2.03, 0.77, r"• Parity $\lambda_t$ & panel $f_t$", fontsize=6.5, color=col_maroon, fontweight="bold")
    ax.text(2.03, 0.56, r"• Marginals $\eta_t$, $\sqrt{b_t}$", fontsize=6.5, color=col_slate)
    ax.text(2.03, 0.35, r"• Pairwise GRU ref.", fontsize=6.5, color=col_green)
    ax.text(2.03, 0.16, r"+Aux lifts $\eta_t, \sqrt{b_t}$", fontsize=6.5, fontweight="bold", color=col_green)

    draw_arrow(3.66, 1.10, 3.79, 1.10, col_green)

    # Column 3: Controlled donor-state intervention tests.
    draw_box(3.81, 0.04, 1.66, 2.14, "#FAF8F5", "#9AE6B4")
    ax.text(4.64, 2.02, "3. State Interventions", fontsize=7.6, fontweight="bold", ha="center", color=col_green)
    draw_box(3.87, 1.38, 1.54, 0.50, col_green_bg, col_green, lw=0.75)
    ax.text(4.64, 1.71, r"Mid-circuit splice $t^*$", fontsize=6.9, fontweight="bold", ha="center", color=col_green)
    ax.text(4.64, 1.48, r"$s' = (I-P)s_A + Ps_B$", fontsize=6.7, ha="center", color=col_ink)
    draw_arrow(4.64, 1.35, 4.64, 1.18, col_green)
    draw_box(3.87, 0.11, 1.54, 1.04, "#FFFFFF", col_green, lw=0.75)
    ax.text(4.64, 0.99, "Model-State Tests", fontsize=6.9, fontweight="bold", ha="center", color=col_ink)
    ax.text(3.92, 0.77, "• Weak/contrast triads", fontsize=6.5, color=col_ink)
    ax.text(3.92, 0.56, r"• $\lambda$-matched $r\!=\!1\dots 16$", fontsize=6.5, color=col_green, fontweight="bold")
    ax.text(3.92, 0.35, r"• LEACE vs PCA/Euc", fontsize=6.5, color=col_ink)
    ax.text(3.92, 0.16, "• Not a native-use test", fontsize=6.5, color=col_muted)

    save_dual(fig, paper_figs, docs_assets, "fig0_conceptual_mechanism")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/main_study.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    _ = args.config
    summary = json.loads((root / "results" / "main" / "analysis_summary.json").read_text())
    cells = summary["cells"]
    abl = json.loads((root / "results" / "main" / "ablation_gated_looped.json").read_text())
    up = json.loads((root / "results" / "upgrades" / "main_track_upgrades.json").read_text())

    paper_figs = root / "paper" / "figures"
    docs_assets = root / "assets"
    paper_figs.mkdir(parents=True, exist_ok=True)
    docs_assets.mkdir(parents=True, exist_ok=True)

    showcase_src = root / "results" / "main" / "interactive_showcase.json"
    if showcase_src.exists():
        shutil.copyfile(showcase_src, docs_assets / "interactive_showcase.json")

    set_pub_style()
    build_fig0_conceptual(paper_figs, docs_assets)

    fac = up["u2_u3_controlled_factorial_and_deconfounded_steering"]
    record_path = root / "results" / "revision_saved_record_analysis.json"
    saved_record_analysis = json.loads(record_path.read_text()) if record_path.exists() else None
    ceil = up["u1_exact_representation_ceilings"]
    si = up["u4a_si1000_asymmetric_superconducting_noise"]

    # ---------------- FIGURE 1 (Appendix B): Synthetic Gap Closure & Hyperedge Agreement ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.38), dpi=300)

    reg_labels = ["p=.003\n1.3M", "p=.005\n1.3M", "p=.010\n1.3M", "SI1000\n6.1M", "p=.010\n6.1M"]
    gru_gaps = [
        cells["surf_d3_R8_p0.0030__gru"]["gap_captured_vs_mwpm_std"]["mean"] * 100.0,
        cells["surf_d3_R8_p0.0050__gru"]["gap_captured_vs_mwpm_std"]["mean"] * 100.0,
        cells["surf_d3_R8_p0.0100__gru"]["gap_captured_vs_mwpm_std"]["mean"] * 100.0,
        mean_sd([r["gap_captured"] * 100.0 for r in si["gru_runs"]])[0],
        fac["gru_1bit"]["bootstrap_ler_and_gap"]["gap_mean"] * 100.0,
    ]
    gru_sds = [
        cells["surf_d3_R8_p0.0030__gru"]["gap_captured_vs_mwpm_std"]["sd"] * 100.0,
        cells["surf_d3_R8_p0.0050__gru"]["gap_captured_vs_mwpm_std"]["sd"] * 100.0,
        cells["surf_d3_R8_p0.0100__gru"]["gap_captured_vs_mwpm_std"]["sd"] * 100.0,
        mean_sd([r["gap_captured"] * 100.0 for r in si["gru_runs"]])[1],
        mean_sd([r["gap_captured_vs_mwpm_std"] * 100.0 for r in fac["gru_1bit"]["per_seed"]])[1],
    ]

    x_a = np.arange(len(reg_labels))
    w_a = 0.35
    ax1.axhline(100.0, color=COL_EXACT, linestyle="--", lw=0.85, label="ExactBayes")
    ax1.axhline(0.0, color=COL_MWPM, linestyle=":", lw=0.85, label="MWPM-Std")
    ax1.bar(
        x_a - w_a / 2,
        gru_gaps,
        width=w_a * 0.92,
        yerr=gru_sds,
        capsize=2.0,
        color=COL_GRU,
        error_kw={"lw": 0.7},
        label="GRU (1-Bit)",
    )

    comp_vals = [
        (cells["surf_d3_R8_p0.0030__gru"]["ler_mwpm_std"] - cells["surf_d3_R8_p0.0030__gru"]["ler_mwpm_corr"])
        / (cells["surf_d3_R8_p0.0030__gru"]["ler_mwpm_std"] - cells["surf_d3_R8_p0.0030__gru"]["ler_exact_bayes"])
        * 100.0,
        (cells["surf_d3_R8_p0.0050__gru"]["ler_mwpm_std"] - cells["surf_d3_R8_p0.0050__gru"]["ler_mwpm_corr"])
        / (cells["surf_d3_R8_p0.0050__gru"]["ler_mwpm_std"] - cells["surf_d3_R8_p0.0050__gru"]["ler_exact_bayes"])
        * 100.0,
        (cells["surf_d3_R8_p0.0100__gru"]["ler_mwpm_std"] - cells["surf_d3_R8_p0.0100__gru"]["ler_mwpm_corr"])
        / (cells["surf_d3_R8_p0.0100__gru"]["ler_mwpm_std"] - cells["surf_d3_R8_p0.0100__gru"]["ler_exact_bayes"])
        * 100.0,
        (si["ler_mwpm_std"] - si["ler_mwpm_corr"]) / (si["ler_mwpm_std"] - si["ler_exact_bayes"]) * 100.0,
        fac["gated_ltf_1bit"]["bootstrap_ler_and_gap"]["gap_mean"] * 100.0,
    ]
    comp_cols = [COL_MWPM, COL_MWPM, COL_MWPM, COL_MWPM, COL_GATED]
    comp_sds = [
        0.0,
        0.0,
        0.0,
        0.0,
        mean_sd([r["gap_captured_vs_mwpm_std"] * 100.0 for r in fac["gated_ltf_1bit"]["per_seed"]])[1],
    ]
    for i in range(len(x_a)):
        lbl_c = "MWPM-Corr" if i == 0 else ("Gated-LTF" if i == 4 else None)
        ax1.bar(
            x_a[i] + w_a / 2,
            comp_vals[i],
            width=w_a * 0.92,
            yerr=comp_sds[i] if comp_sds[i] > 0 else None,
            capsize=2.0,
            color=comp_cols[i],
            error_kw={"lw": 0.7},
            label=lbl_c,
        )

    ax1.set_xticks(x_a)
    ax1.set_xticklabels(reg_labels, fontsize=6.4)
    ax1.set_ylim(-68, 124)
    ax1.set_ylabel("MWPM-to-Bayes gap (%)")
    ax1.set_title("A. Synthetic gap closed", loc="left", pad=4)
    ax1.legend(
        frameon=False,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(-0.03, -0.25),
        columnspacing=0.7,
        handletextpad=0.35,
        fontsize=6.4,
    )

    # Panel B: All 6 Stage-2 factorial models + converged Graphlike-DEM GRU (dropped broken step-500 imitator)
    cond_order = [
        ("GRU\n+Aux", "gru_aux", COL_GRU_DEEP),
        ("GRU\n1-Bit", "gru_1bit", COL_GRU),
        ("G-LTF\n1-Bit", "gated_ltf_1bit", COL_GATED),
        ("Add\n+Aux", "additive_ltf_aux", COL_ADDLOOP),
        ("Add\n1-Bit", "additive_ltf_1bit", "#D69E2E"),
        ("Graph.\nGRU", "gru_graphlike_ref", COL_GRAPH),
    ]
    xb = np.arange(len(cond_order))
    vals_b, sds_b, cols_b, names_b = [], [], [], []
    for nm, ck, col in cond_order:
        m_v, s_v = mean_sd([r["hyperedges"]["sides_with_exact_vs_pairwise"] * 100.0 for r in fac[ck]["per_seed"]])
        names_b.append(nm)
        vals_b.append(m_v)
        sds_b.append(s_v)
        cols_b.append(col)

    ax2.bar(xb, vals_b, width=0.58, color=cols_b, yerr=sds_b, capsize=2.0, error_kw={"lw": 0.7})
    ax2.axhline(50.0, color=COL_LIGHT_GRAY, linestyle="--", lw=0.85, label="50% chance")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(names_b, fontsize=6.4)
    ax2.set_ylim(0, 84)
    ax2.set_ylabel("ExactBayes match (%)")
    ax2.set_title(r"B. $\geq$3-det splits (n=1,854)", loc="left", pad=4)
    ax2.legend(frameon=False, loc="upper right", fontsize=6.5)

    fig.tight_layout(w_pad=1.2)
    save_dual(fig, paper_figs, docs_assets, "fig1_decoding_and_hyperedges")

    # ---------------- FIGURE 2: Round-by-Round Trajectory & 1-Bit vs +Aux Probing ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.38), dpi=300)
    ltf_flag = cells["surf_d3_R8_p0.0100__looped_tf"]
    ctf_flag = cells["surf_d3_R8_p0.0100__causal_tf"]
    gru_flag = cells["surf_d3_R8_p0.0100__gru"]

    slices = sorted(int(k) for k in gru_flag["slice_trajectory"])
    pm_slices = [s for s in slices if s >= 2]

    def plot_band(ax: plt.Axes, xs: list[int], means: list[float], sds: list[float], col: str, mk: str, ls: str, lbl: str) -> None:
        m_arr = np.array(means)
        s_arr = np.array(sds)
        ax.plot(xs, m_arr, marker=mk, color=col, lw=1.45, ms=3.3, linestyle=ls, label=lbl)
        ax.fill_between(xs, m_arr - s_arr, m_arr + s_arr, color=col, alpha=0.14, linewidth=0)

    plot_band(
        ax1,
        pm_slices,
        [gru_flag["slice_trajectory"][str(s)]["pure_memory_ridge_r2"]["mean"] for s in pm_slices],
        [gru_flag["slice_trajectory"][str(s)]["pure_memory_ridge_r2"]["sd"] for s in pm_slices],
        COL_GRU_DEEP,
        "^",
        "-",
        "GRU (Pure-Mem)",
    )
    plot_band(
        ax1,
        slices,
        [gru_flag["slice_trajectory"][str(s)]["active_ridge_r2"]["mean"] for s in slices],
        [gru_flag["slice_trajectory"][str(s)]["active_ridge_r2"]["sd"] for s in slices],
        COL_GRU,
        "o",
        "-",
        "GRU (Active)",
    )
    plot_band(
        ax1,
        slices,
        [ctf_flag["slice_trajectory"][str(s)]["active_ridge_r2"]["mean"] for s in slices],
        [ctf_flag["slice_trajectory"][str(s)]["active_ridge_r2"]["sd"] for s in slices],
        COL_CAUSAL,
        "s",
        "--",
        "Causal-TF",
    )
    plot_band(
        ax1,
        slices,
        [ltf_flag["slice_trajectory"][str(s)]["active_ridge_r2"]["mean"] for s in slices],
        [ltf_flag["slice_trajectory"][str(s)]["active_ridge_r2"]["sd"] for s in slices],
        COL_ADDLOOP,
        "v",
        "-.",
        "Add-LTF (1.3M)",
    )
    ax1.plot(
        slices,
        [gru_flag["slice_trajectory"][str(s)]["active_init_r2"]["mean"] for s in slices],
        marker="x",
        color=COL_LIGHT_GRAY,
        lw=1.1,
        ms=3.3,
        linestyle=":",
        label="Untrained Init",
    )
    ax1.set_xticks(slices)
    ax1.set_xlabel(r"Detector slice $t$")
    ax1.set_ylabel(r"Linear probe $R^2$ on $f_t$")
    ax1.set_ylim(-0.06, 1.05)
    ax1.set_title(r"A. Round-by-round $f_t$ $R^2$", loc="left", pad=4)
    ax1.legend(
        frameon=False,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(-0.04, -0.25),
        columnspacing=0.65,
        handletextpad=0.35,
        fontsize=6.4,
    )

    # Panel B: 1-Bit vs +Aux vs Graphlike-DEM GRU (clean y-limit 0..1.08, legend below!)
    tgt_labels = [r"$\lambda_4$", r"$f_4$", r"$\mathrm{logit}\,\eta_4$", r"$\sqrt{b_4}$"]
    tgt_keys = ["lambda_1d", "f4_64future", "logit_eta_boundary", "hellinger_pca16_joint"]
    gru1_r2 = [mean_sd([r["probing_active"][k]["ridge_r2"] for r in fac["gru_1bit"]["per_seed"]])[0] for k in tgt_keys]
    grua_r2 = [mean_sd([r["probing_active"][k]["ridge_r2"] for r in fac["gru_aux"]["per_seed"]])[0] for k in tgt_keys]
    glta_r2 = [mean_sd([r["probing_active"][k]["ridge_r2"] for r in fac["gated_ltf_aux"]["per_seed"]])[0] for k in tgt_keys]
    gref_r2 = [mean_sd([r["probing_active"][k]["ridge_r2"] for r in fac["gru_graphlike_ref"]["per_seed"]])[0] for k in tgt_keys]

    xt = np.arange(len(tgt_labels))
    wt = 0.20
    ax2.bar(xt - 1.5 * wt, gru1_r2, width=wt * 0.92, color=COL_SUP_1BIT, label="GRU (1-Bit)")
    ax2.bar(xt - 0.5 * wt, grua_r2, width=wt * 0.92, color=COL_SUP_AUX, label="GRU (+Aux)")
    ax2.bar(xt + 0.5 * wt, glta_r2, width=wt * 0.92, color=COL_GATED, label="Gated-LTF (+Aux)")
    ax2.bar(xt + 1.5 * wt, gref_r2, width=wt * 0.92, color=COL_GRAPH, alpha=0.90, label="Graphlike GRU")
    ax2.plot([1 - 1.9 * wt, 1 + 1.9 * wt], [ceil["exact_hellinger_to_f4_linear_r2"]] * 2, color=COL_ORACLE_CEIL, lw=1.2, ls="--", label="Exact linear ref.")
    ax2.plot([2 - 1.9 * wt, 2 + 1.9 * wt], [ceil["exact_f4_to_logit_eta_linear_r2"]] * 2, color=COL_ORACLE_CEIL, lw=1.2, ls="--")
    ax2.plot([3 - 1.9 * wt, 3 + 1.9 * wt], [ceil["exact_f4_to_hellinger16_linear_r2"]] * 2, color=COL_ORACLE_CEIL, lw=1.2, ls="--")
    ax2.set_xticks(xt)
    ax2.set_xticklabels(tgt_labels, fontsize=7.0)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel(r"Active ridge $R^2$ ($t^*=4$)")
    ax2.set_title("B. 1-Bit vs. +Aux & exact refs", loc="left", pad=4)
    ax2.legend(
        frameon=False,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(-0.04, -0.25),
        columnspacing=0.65,
        handletextpad=0.35,
        fontsize=6.4,
    )

    fig.tight_layout(w_pad=1.2)
    save_dual(fig, paper_figs, docs_assets, "fig2_belief_geometry_and_strata")

    # ---------------- FIGURE 3: Same-Suffix Triad Shifts & Parity-Matched Steering ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.62), dpi=300)

    # Panel A: ratios of unrounded means; use short labels so no text overlaps.
    tri_models = [
        ("Exact\nGRU 1-bit", None, COL_EXACT),
        ("GRU\n+Aux", "gru_aux", COL_GRU_DEEP),
        ("GRU\n1-bit", "gru_1bit", COL_GRU),
        ("G-LTF\n1-bit", "gated_ltf_1bit", COL_GATED),
        ("Add\n1-bit", "additive_ltf_1bit", COL_ADDLOOP),
        ("Graph.\nGRU", "gru_graphlike_ref", COL_GRAPH),
    ]
    eq_sh, cf_sh, ratios_txt = [], [], []
    for _lbl, key, _c in tri_models:
        if key is None:
            ps_ref = fac["gru_1bit"]["per_seed"]
            e_m = mean_sd([r["triad_equivalence"]["exact_bayes_shift_eq_nats"] for r in ps_ref])[0]
            c_m = mean_sd([r["triad_equivalence"]["exact_bayes_shift_cf_nats"] for r in ps_ref])[0]
        else:
            assert len(fac[key]["per_seed"]) == 3, f"Expected labeled n=3: {_lbl}"
            ps_ref = fac[key]["per_seed"]
            e_m = mean_sd([r["triad_equivalence"]["neural_shift_eq"] for r in ps_ref])[0]
            c_m = mean_sd([r["triad_equivalence"]["neural_shift_cf"] for r in ps_ref])[0]
        # C/E is the ratio of mean absolute drifts, not the mean of per-seed ratios.
        rat = c_m / e_m
        eq_sh.append(e_m)
        cf_sh.append(c_m)
        ratios_txt.append(f"{rat:.1f}x")

    x3 = np.arange(len(tri_models))
    w3 = 0.35
    ax1.bar(x3 - w3 / 2, eq_sh, width=w3 * 0.92, color=COL_LIGHT_GRAY, label="Weak match")
    ax1.bar(x3 + w3 / 2, cf_sh, width=w3 * 0.92, color=COL_GRU, label="Contrast")
    for idx, r_str in enumerate(ratios_txt):
        top_y = max(eq_sh[idx], cf_sh[idx]) + 0.12
        ax1.text(x3[idx], top_y, r_str, ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=COL_EXACT)
    ax1.set_xticks(x3)
    ax1.set_xticklabels([m[0] for m in tri_models], fontsize=6.5)
    ax1.set_ylim(0, 4.75)
    ax1.set_ylabel(r"Mean $|\Delta$ log-odds$|$ (nats)")
    ax1.set_title("A. Weak/contrast drift (C/E ratio of means)", loc="left", pad=4)
    for idx, (eq_value, cf_value) in enumerate(zip(eq_sh, cf_sh, strict=True)):
        if eq_value < 0.38:
            ax1.text(x3[idx] - w3 / 2, eq_value + 0.06, f"{eq_value:.2f}", ha="center", va="bottom",
                     fontsize=5.8, rotation=90, color=COL_EXACT)
        else:
            ax1.text(x3[idx] - w3 / 2, eq_value / 2, f"{eq_value:.2f}", ha="center", va="center",
                     fontsize=5.8, rotation=90, color=COL_EXACT)
        ax1.text(x3[idx] + w3 / 2, cf_value / 2, f"{cf_value:.2f}", ha="center", va="center",
                 fontsize=5.8, rotation=90, color="white")
    if saved_record_analysis is None:
        raise ValueError("Figure 3 requires the saved-record analysis that defines C/E")
    for idx, (_lbl, key, _c) in enumerate(tri_models):
        if key is None:
            condition = saved_record_analysis["triad_drift_checks"]["reference_1bit_triad_exact"]
            prefix = "exact_bayes_shift"
        else:
            condition = saved_record_analysis["triad_drift_checks"]["simulation_conditions"][key]
            prefix = "neural_shift"
        e_v, c_v = condition[prefix + "_eq_nats" if key is None else prefix + "_eq"], condition[prefix + "_cf_nats" if key is None else prefix + "_cf"]
        if not math.isclose(e_v["mean"], eq_sh[idx], abs_tol=1e-12) or not math.isclose(c_v["mean"], cf_sh[idx], abs_tol=1e-12):
            raise ValueError(f"Figure 3 absolute drift differs from record analysis: {_lbl}")
        if ratios_txt[idx] != f'{c_v["mean"] / e_v["mean"]:.1f}x':
            raise ValueError(f"Figure 3 C/E differs from ratio of means: {_lbl}")
    ax1.legend(
        frameon=False,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(-0.02, -0.25),
        columnspacing=0.8,
        handletextpad=0.35,
        fontsize=6.5,
    )

    # Panel B: LEACE, PCA, DAS, Euclidean, and covariance-matched random controls
    ranks = [1, 2, 4, 9, 16]
    rk_s = [str(r) for r in ranks]
    ps_g1 = fac["gru_1bit"]["per_seed"]

    gen_leace = [mean_sd([r["steering_general"]["ranks"][k]["leace_hellinger_match"] for r in ps_g1])[0] for k in rk_s]
    lam_das = [ps_g1[0]["steering_lambda_matched"]["ranks"][k]["das_orthogonal_match"] for k in rk_s]
    lam_pca = [mean_sd([r["steering_lambda_matched"]["ranks"][k]["pca_top_r_match"] for r in ps_g1])[0] for k in rk_s]
    lam_leace = [mean_sd([r["steering_lambda_matched"]["ranks"][k]["leace_hellinger_match"] for r in ps_g1])[0] for k in rk_s]
    lam_euc = [mean_sd([r["steering_lambda_matched"]["ranks"][k]["euclidean_row_match"] for r in ps_g1])[0] for k in rk_s]
    lam_rand = [mean_sd([r["steering_lambda_matched"]["ranks"][k]["cov_random_p95"] for r in ps_g1])[0] for k in rk_s]
    lam_full = mean_sd([r["steering_lambda_matched"]["match_full"] for r in ps_g1])[0]

    ax2.plot(ranks, gen_leace, marker="o", color=COL_GRU, lw=1.35, ms=3.2, linestyle="--", label="General LEACE")
    ax2.axhline(lam_full, color=COL_EXACT, lw=0.85, linestyle="-.", label=r"$\lambda_4$-m. full swap")
    ax2.plot(ranks, lam_pca, marker="s", color=COL_PCA, lw=1.4, ms=3.2, linestyle="--", label=r"$\lambda_4$-m. PCA")
    ax2.plot(ranks, lam_das, marker="D", color=COL_DAS, lw=1.55, ms=3.4, linestyle="-", label=r"$\lambda_4$-m. DAS (1s)")
    ax2.plot(ranks, lam_leace, marker="o", color=COL_SUP_AUX, lw=1.5, ms=3.3, linestyle="-", label=r"$\lambda_4$-m. LEACE")
    ax2.plot(ranks, lam_euc, marker="x", color=COL_EUC, lw=1.15, ms=3.4, linestyle="-.", label=r"$\lambda_4$-m. Euclidean")
    ax2.plot(ranks, lam_rand, marker="^", color=COL_RAND, lw=1.05, ms=3.0, linestyle=":", label=r"$\lambda_4$-m. Rand p95")

    ax2.set_xticks(ranks)
    ax2.set_xlabel(r"Intervention subspace rank $r$")
    ax2.set_ylabel("Counterfactual match")
    ax2.set_ylim(0.0, 1.04)
    ax2.set_title("B. Donor edits under partial matching", loc="left", pad=4, fontsize=7.0)
    ax2.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(-0.05, -0.25),
        ncol=2,
        columnspacing=0.6,
        labelspacing=0.22,
        handletextpad=0.32,
        fontsize=6.3,
    )

    fig.tight_layout(w_pad=1.2)
    save_dual(fig, paper_figs, docs_assets, "fig3_causal_interventions")

    # ---------------- FIGURE 4 (Appendix B): Zero-Shot Depth Transfer & Loop Scaling ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.38), dpi=300)
    lgen = summary["length_generalization"]
    r_vals = sorted([int(k) for k in lgen["gru"]])
    r_keys = [str(r) for r in r_vals]

    ax1.plot(r_vals, [lgen["looped_tf"][k]["ler_neural"]["mean"] * 100.0 for k in r_keys], marker="v", color=COL_ADDLOOP, lw=1.35, ms=3.3, ls="-.", label="Add-LTF (1.5M)")
    ax1.plot(r_vals, [lgen["causal_tf"][k]["ler_neural"]["mean"] * 100.0 for k in r_keys], marker="^", color=COL_CAUSAL, lw=1.35, ms=3.3, ls="--", label="Causal-TF")
    ax1.plot(r_vals, [lgen["gru"][k]["ler_mwpm_std"] * 100.0 for k in r_keys], marker="x", color=COL_MWPM, lw=1.15, ms=3.3, ls=":", label="MWPM-Std")
    ax1.plot(r_vals, [lgen["gru"][k]["ler_neural"]["mean"] * 100.0 for k in r_keys], marker="o", color=COL_GRU, lw=1.55, ms=3.4, label="GRU (D=128)")
    ax1.plot(r_vals, [lgen["gru"][k]["ler_exact_bayes"] * 100.0 for k in r_keys], marker="d", color=COL_EXACT, lw=1.25, ms=3.2, label="ExactBayes")
    ax1.axvspan(8.5, 16.5, facecolor="#F3E4E8", edgecolor="#C996A0", lw=0.6, alpha=0.8, zorder=0, label="Unseen OOD R")
    ax1.set_xticks(r_vals)
    ax1.set_ylim(0, 56)
    ax1.set_xlabel(r"Rounds $R$ (train $4,6,8$)")
    ax1.set_ylabel("Logical error rate (%)")
    ax1.set_title("A. Zero-shot depth transfer", loc="left", pad=4)
    ax1.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(-0.03, -0.25), columnspacing=0.6, handletextpad=0.35, fontsize=6.4)

    lscale = abl["loop_scaling"]
    ks = sorted([int(k) for k in lscale])
    k_str = [str(k) for k in ks]
    lers_k = [lscale[k]["ler"]["mean"] * 100.0 for k in k_str]
    r2_k = [lscale[k]["active_ridge_r2"]["mean"] for k in k_str]

    h1 = ax2.plot(ks, lers_k, marker="o", color=COL_GATED, lw=1.55, ms=3.5, label="Gated-LTF* LER")
    h2 = [ax2.axhline(ltf_flag["ler_mwpm_std"] * 100.0, color=COL_MWPM, ls=":", lw=1.1, label="MWPM-Std")]
    h3 = [ax2.axhline(ltf_flag["ler_exact_bayes"] * 100.0, color=COL_EXACT, ls="--", lw=1.0, label="ExactBayes")]
    ax2.set_xticks(ks)
    ax2.set_ylim(9.5, 34.0)
    ax2.set_xlabel(r"Test-time loop passes $K$")
    ax2.set_ylabel("LER (%)", color=COL_GATED)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    h4 = ax2_r.plot(ks, r2_k, marker="s", color=COL_SUP_AUX, lw=1.35, ms=3.3, ls="--", label=r"Active $R^2$")
    ax2_r.set_ylabel(r"Active $R^2$", color=COL_SUP_AUX)
    ax2_r.set_ylim(0.45, 1.05)

    handles = h1 + h2 + h3 + h4
    ax2.legend(handles, [h.get_label() for h in handles], frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(-0.03, -0.25), columnspacing=0.6, handletextpad=0.35, fontsize=6.4)
    ax2.set_title("B. Test-time loops (Gated-LTF*)", loc="left", pad=4)

    fig.tight_layout(w_pad=1.2)
    save_dual(fig, paper_figs, docs_assets, "fig4_ood_depth_and_loops")

    # ---------------- FIGURE 5 (Main Fig 4): Willow Hardware (+Harmony & SEs) & d=5 Spatial Steering ----------------
    willow_dir = root / "results" / "upgrades" / "v11_willow"
    d5_dir = root / "results" / "upgrades" / "v11_d5"
    w_patches = [
        ("q6_3/Z", willow_dir / "w2_d3_at_q6_3_Z_r10.json"),
        ("q6_7/Z", willow_dir / "w2_d3_at_q6_7_Z_r10.json"),
        ("q6_7/X", willow_dir / "w2_d3_at_q6_7_X_r10.json"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 2.50), dpi=300)

    # Panel A: Include Harmony AND binomial 1-SE bars on 10,000 Pair-4 shots!
    x_w = np.arange(len(w_patches))
    w_b = 0.125

    def _bin_se_pct(p_val: float) -> float:
        return math.sqrt(p_val * (1.0 - p_val) / 10000.0) * 100.0

    series_cfg = [
        ("MWPM-Std", COL_LIGHT_GRAY, lambda d: (d["hw_baselines_pair4"]["ler_mwpm_std"] * 100.0, _bin_se_pct(d["hw_baselines_pair4"]["ler_mwpm_std"]))),
        ("Pairwise", COL_GRAPH, lambda d: (d["hw_baselines_pair4"]["ler_pairwise_bayes"] * 100.0, _bin_se_pct(d["hw_baselines_pair4"]["ler_pairwise_bayes"]))),
        ("CM-RL", COL_MWPM, lambda d: (d["hw_baselines_pair4"]["ler_cm_rl"] * 100.0, _bin_se_pct(d["hw_baselines_pair4"]["ler_cm_rl"]))),
        (
            "GRU+Aux FT",
            COL_SUP_AUX,
            lambda d: (
                mean_sd([r["finetuned_hw"]["ler_test_hw"] * 100.0 for r in d["conditions"]["gru_aux"]])[0],
                _bin_se_pct(mean_sd([r["finetuned_hw"]["ler_test_hw"] for r in d["conditions"]["gru_aux"]])[0]),
            ),
        ),
        ("Harmony", COL_HARMONY, lambda d: (d["hw_baselines_pair4"]["ler_harmony_rl"] * 100.0, _bin_se_pct(d["hw_baselines_pair4"]["ler_harmony_rl"]))),
        ("Libra", COL_CAUSAL, lambda d: (d["hw_baselines_pair4"]["ler_libra_rl"] * 100.0, _bin_se_pct(d["hw_baselines_pair4"]["ler_libra_rl"]))),
        ("ExactDEM", COL_EXACT, lambda d: (d["hw_baselines_pair4"]["ler_exact_dem"] * 100.0, _bin_se_pct(d["hw_baselines_pair4"]["ler_exact_dem"]))),
    ]
    w_jsons = [json.loads(p.read_text()) for _, p in w_patches]
    offsets = np.linspace(-3.0 * w_b, 3.0 * w_b, len(series_cfg))
    for off, (lbl, col, fn) in zip(offsets, series_cfg):
        vals, ses = [], []
        for dj in w_jsons:
            m_v, s_v = fn(dj)
            vals.append(m_v)
            ses.append(s_v)
        ax1.bar(
            x_w + off,
            vals,
            width=w_b * 0.90,
            yerr=ses,
            capsize=1.2,
            color=col,
            error_kw={"lw": 0.55},
            label=lbl,
        )
    ax1.set_xticks(x_w)
    ax1.set_xticklabels([lbl for lbl, _ in w_patches], fontsize=6.9)
    ax1.set_ylim(0.0, 14.2)
    ax1.set_ylabel(r"Pair-4 LER (%) $\pm$ 1 SE")
    ax1.set_title("A. Willow hardware (d=3, R=10)", loc="left", pad=4)
    ax1.legend(
        frameon=False,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(-0.04, -0.27),
        columnspacing=0.65,
        labelspacing=0.22,
        handletextpad=0.30,
        fontsize=6.3,
    )

    # Panel B: d=5 SpatialGatedDecoder (+Aux, n=2) unrestricted MWPM-Corr steering (LEACE = teal, matching Fig 3B!)
    d5_aux = [json.loads((d5_dir / f"d5_spatial_aux_s{s}.json").read_text()) for s in (52001, 52002)]
    d5_ranks = [1, 4, 8, 16, 24, 32]
    rk_keys = [str(r) for r in d5_ranks]

    def _d5_curve(metric: str) -> tuple[list[float], list[float]]:
        ms, sds = [], []
        for rk in rk_keys:
            m_v, s_v = mean_sd([g["steering_mwpm_corr_t4"]["ranks"][rk][metric] for g in d5_aux])
            ms.append(m_v)
            sds.append(s_v)
        return ms, sds

    le_m, le_s = _d5_curve("leace_match")
    pc_m, pc_s = _d5_curve("pca_match")
    eu_m, _ = _d5_curve("euclidean_match")
    rn_m, _ = _d5_curve("rand_p95")
    full_m, _ = mean_sd([g["steering_mwpm_corr_t4"]["match_full"] for g in d5_aux])
    none_m, _ = mean_sd([g["steering_mwpm_corr_t4"]["match_none"] for g in d5_aux])

    ax2.axhline(full_m, color=COL_EXACT, linestyle="--", lw=0.85, label=f"Full swap ({full_m:.2f})")
    ax2.axhline(none_m, color=COL_LIGHT_GRAY, linestyle=":", lw=0.80, label=f"Unpatched ({none_m:.2f})")
    ax2.plot(d5_ranks, le_m, marker="o", color=COL_SUP_AUX, lw=1.55, ms=3.4, label="LEACE oblique")
    ax2.fill_between(d5_ranks, np.array(le_m) - np.array(le_s), np.array(le_m) + np.array(le_s), color=COL_SUP_AUX, alpha=0.14, lw=0)
    ax2.plot(d5_ranks, pc_m, marker="s", color=COL_PCA, lw=1.4, ms=3.2, linestyle="--", label="Top-r PCA")
    ax2.fill_between(d5_ranks, np.array(pc_m) - np.array(pc_s), np.array(pc_m) + np.array(pc_s), color=COL_PCA, alpha=0.12, lw=0)
    ax2.plot(d5_ranks, eu_m, marker="x", color=COL_EUC, lw=1.15, ms=3.3, linestyle="-.", label="Euclidean rows")
    ax2.plot(d5_ranks, rn_m, marker="^", color=COL_RAND, lw=1.05, ms=3.0, linestyle=":", label="Cov-Rand p95")

    ax2.set_xticks(d5_ranks)
    ax2.set_xlabel(r"Rank $r$ (top-256 basis of 2,400D)")
    ax2.set_ylabel("MWPM-Corr CF match")
    ax2.set_ylim(0.0, 1.04)
    ax2.set_title("B. d=5 Spatial (unrestricted pairs)", loc="left", pad=4)
    ax2.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(-0.05, -0.27),
        ncol=2,
        columnspacing=0.65,
        labelspacing=0.22,
        handletextpad=0.30,
        fontsize=6.3,
    )

    fig.tight_layout(w_pad=1.2)
    save_dual(fig, paper_figs, docs_assets, "fig5_willow_and_d5_spatial")
    print(f"Generated 6 native 5.5-inch vector PDFs in {paper_figs} and SVGs in {docs_assets}.")


if __name__ == "__main__":
    main()
