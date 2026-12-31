"""Deterministic CPU audit addendum ($0.00) resolving four reviewer diagnostics:
1. Forward, reverse-order, and Shapley 3-rung attribution on simulation (d=3, R=8, p=0.010)
   and all 9 physical Google Willow d=3, R=10 patches across X and Z bases (18 datasets, 900,000 shots).
2. Continuity-corrected asymptotic pooled two-sided McNemar tests for ExactDEM vs Google Libra,
   Harmony, and CM-RL across all 900,000 real Willow shots.
3. PyMatching 2.4.0 correlated-matching low-p diagnostic (merging Stim's 90 same-basis
   2-detector boundary splits vs full decompose_errors=True), plus Willow q6_7/Z comparison.
4. Binomial SEs and per-seed win/loss counts on the three 10,000-shot Willow Pair-4 datasets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pymatching
import stim
from scipy.stats import norm

from belief_decoders.circuits import (
    CircuitSpec,
    align_detectors_to_inputs,
    build_circuit,
    extract_layout,
)
from belief_decoders.exact_bayes import ExactDEMFilter, MechanismRecord


def _extract_dem_layout_and_four_rungs(
    dem_exact: stim.DetectorErrorModel,
    dem_decomp: stim.DetectorErrorModel,
) -> tuple[list[MechanismRecord], list[MechanismRecord], list[MechanismRecord], list[MechanismRecord]]:
    """Return (exact_mechs, split3_first_mechs, split2_first_mechs, full_decomp_mechs)."""
    exact_m: list[MechanismRecord] = []
    for inst in dem_exact.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        dets: set[int] = set()
        lf = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets.symmetric_difference_update((t.val,))
            elif t.is_logical_observable_id():
                lf ^= 1
        exact_m.append(MechanismRecord(prob=p, detectors=tuple(sorted(dets)), logical_flip=lf))

    pair_m: list[MechanismRecord] = []
    rev_m: list[MechanismRecord] = []
    decomp_m: list[MechanismRecord] = []
    for inst in dem_decomp.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        comps: list[tuple[tuple[int, ...], int]] = []
        cur_d: set[int] = set()
        cur_l = 0
        full_d: set[int] = set()
        full_l = 0
        for t in inst.targets_copy():
            if t.is_separator():
                if cur_d or cur_l:
                    comps.append((tuple(sorted(cur_d)), cur_l))
                cur_d, cur_l = set(), 0
            elif t.is_relative_detector_id():
                cur_d.symmetric_difference_update((t.val,))
                full_d.symmetric_difference_update((t.val,))
            elif t.is_logical_observable_id():
                cur_l ^= 1
                full_l ^= 1
        if cur_d or cur_l:
            comps.append((tuple(sorted(cur_d)), cur_l))

        for cd, cl in comps:
            decomp_m.append(MechanismRecord(prob=p, detectors=cd, logical_flip=cl))

        # Forward rung (PairwiseBayes): split >=3-det only, keep <=2-det intact
        if len(full_d) <= 2:
            pair_m.append(MechanismRecord(prob=p, detectors=tuple(sorted(full_d)), logical_flip=full_l))
        else:
            for cd, cl in comps:
                pair_m.append(MechanismRecord(prob=p, detectors=cd, logical_flip=cl))

        # Reverse rung (Split2Only): split 2-det carets only, keep >=3-det intact
        if len(full_d) == 2 and len(comps) > 1:
            for cd, cl in comps:
                rev_m.append(MechanismRecord(prob=p, detectors=cd, logical_flip=cl))
        else:
            rev_m.append(MechanismRecord(prob=p, detectors=tuple(sorted(full_d)), logical_flip=full_l))

    return exact_m, pair_m, rev_m, decomp_m


def _mcnemar_summary(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray) -> dict[str, float | int]:
    """Compare decoder A vs decoder B on binary ground truth y."""
    a_ok = pred_a == y
    b_ok = pred_b == y
    n10 = int(np.sum(a_ok & ~b_ok))  # A right, B wrong
    n01 = int(np.sum(~a_ok & b_ok))  # B right, A wrong
    tot = n10 + n01
    if tot == 0:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = (abs(n10 - n01) - 1.0) / math.sqrt(tot) if abs(n10 - n01) > 1 else 0.0
        z_signed = (n10 - n01) / math.sqrt(tot)
        p_val = float(2.0 * norm.sf(abs(z_stat)))
        z_stat = z_signed
    return {
        "n_a_only_correct": n10,
        "n_b_only_correct": n01,
        "net_a_minus_b": n10 - n01,
        "z_signed": float(z_stat),
        "p_two_sided": float(p_val),
    }


def _build_layout_from_dem(dem: stim.DetectorErrorModel) -> object:
    from belief_decoders.circuits import DetectorLayout

    coords = dem.get_detector_coordinates()
    num_dets = dem.num_detectors
    times = {d: round(coords[d][-1]) for d in range(num_dets)}
    spatial = {d: tuple(round(float(x), 4) for x in coords[d][:-1]) for d in range(num_dets)}
    u_t = sorted(set(times.values()))
    t_map = {tv: i for i, tv in enumerate(u_t)}
    u_s = sorted(set(spatial.values()))
    s_map = {sv: i for i, sv in enumerate(u_s)}
    per_s: list[list[tuple[int, int]]] = [[] for _ in range(len(u_t))]
    for d in range(num_dets):
        per_s[t_map[times[d]]].append((s_map[spatial[d]], d))
    s_dets, s_slots = [], []
    d2sl: dict[int, tuple[int, int]] = {}
    for ti in range(len(u_t)):
        pairs = sorted(per_s[ti], key=lambda x: x[0])
        s_slots.append(tuple(p[0] for p in pairs))
        s_dets.append(tuple(p[1] for p in pairs))
        for lb, did in enumerate(s_dets[-1]):
            d2sl[did] = (ti, lb)
    return DetectorLayout(
        num_detectors=num_dets,
        num_slices=len(u_t),
        max_spatial_slots=len(u_s),
        slice_det_ids=tuple(s_dets),
        slice_slot_indices=tuple(s_slots),
        det_to_slice_and_local=d2sl,
        spatial_coords=tuple(u_s),
    )


def _unpack_b8(raw: bytes, n_shots: int, n_bits: int) -> np.ndarray:
    n_bytes = (n_bits + 7) // 8
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_shots, n_bytes)
    return np.unpackbits(arr, axis=1, bitorder="little")[:, :n_bits]


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    out_path = root / "results" / "upgrades" / "v11_audit_addendum.json"

    # 1. Simulation reverse-order & Shapley 3-rung split (d=3, R=8, p=0.010, 30,000 shots x86_64 seed=33000)
    spec = CircuitSpec(family="surface_code:rotated_memory_z", distance=3, rounds=8, noise_p=0.010)
    circ = build_circuit(spec)
    layout = extract_layout(circ)
    dem_e = circ.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True)
    dem_d = circ.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    em, pm, rm, dm = _extract_dem_layout_and_four_rungs(dem_e, dem_d)
    f_ex = ExactDEMFilter(layout, em)
    f_pr = ExactDEMFilter(layout, pm)
    f_rv = ExactDEMFilter(layout, rm)
    f_dc = ExactDEMFilter(layout, dm)
    dets, obs = circ.compile_detector_sampler(seed=33000).sample(30000, separate_observables=True)
    y = obs[:, 0].astype(np.uint8)
    _, bm = align_detectors_to_inputs(dets.astype(np.uint8), layout)
    m_std = pymatching.Matching.from_detector_error_model(dem_d, enable_correlations=False)
    ler_std = float(np.mean(m_std.decode_batch(dets)[:, 0] != y))
    ler_ex = float(np.mean((f_ex.predict_final_posterior(bm) >= 0.5) != y))
    ler_pr = float(np.mean((f_pr.predict_final_posterior(bm) >= 0.5) != y))
    ler_rv = float(np.mean((f_rv.predict_final_posterior(bm) >= 0.5) != y))
    ler_dc = float(np.mean((f_dc.predict_final_posterior(bm) >= 0.5) != y))
    gap = ler_std - ler_ex
    s3_fwd = (ler_pr - ler_ex) / gap
    s2_fwd = (ler_dc - ler_pr) / gap
    s2_rev = (ler_rv - ler_ex) / gap
    s3_rev = (ler_dc - ler_rv) / gap
    sim_shapley = {
        "n_shots": 30000,
        "seed": 33000,
        "platform": "x86_64",
        "ler_exact": ler_ex,
        "ler_split3_first": ler_pr,
        "ler_split2_first": ler_rv,
        "ler_stim_decomp": ler_dc,
        "ler_mwpm_std": ler_std,
        "forward_ge3_share": float(s3_fwd),
        "forward_2det_share": float(s2_fwd),
        "reverse_ge3_share": float(s3_rev),
        "reverse_2det_share": float(s2_rev),
        "shapley_ge3_share": float(0.5 * (s3_fwd + s3_rev)),
        "shapley_2det_share": float(0.5 * (s2_fwd + s2_rev)),
        "matching_approx_share": float((ler_std - ler_dc) / gap),
    }
    print(f"[Sim Shapley] fwd 3+={s3_fwd*100:.1f}%, rev 3+={s3_rev*100:.1f}%, Shapley 3+={sim_shapley['shapley_ge3_share']*100:.1f}%, 2-det={sim_shapley['shapley_2det_share']*100:.1f}%", flush=True)

    # 2. All 18 physical Google Willow datasets: reverse-order/Shapley 3-rung + exact pooled McNemar tests!
    parser = argparse.ArgumentParser(description="CPU audit addendum (Shapley 3-rung, McNemar, PyMatching diag)")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ["WILLOW_DATA_ZIP"]) if "WILLOW_DATA_ZIP" in os.environ else None,
        help="Path to Zenodo 13273331 google_105Q_surface_code_d3_d5_d7.zip archive.",
    )
    args = parser.parse_args()
    if args.data_root is None or not args.data_root.exists():
        raise FileNotFoundError(
            "Pass --data-root /path/to/google_105Q_surface_code_d3_d5_d7.zip (Zenodo 13273331) or set WILLOW_DATA_ZIP."
        )
    zip_path = args.data_root
    w1_existing = json.loads((root / "results" / "upgrades" / "v11_willow" / "w1_all18_three_rung.json").read_text())["patches"]
    willow_patches_out: dict[str, dict[str, float | int]] = {}
    agg_mc = {k: {"n10": 0, "n01": 0} for k in ("libra_rl", "harmony_rl", "cm_rl", "pairwise", "mwpm_std")}

    with zipfile.ZipFile(zip_path) as zf:
        for pkey in sorted(w1_existing):
            base = f"google_105Q_surface_code_d3_d5_d7/{pkey}"
            dem_txt = zf.read(f"{base}/decoding_results/correlated_matching_decoder_with_rl_optimized_prior/error_model.dem").decode()
            dem_w = stim.DetectorErrorModel(dem_txt)
            wlay = _build_layout_from_dem(dem_w)
            n_shots = 50000
            raw_d = _unpack_b8(zf.read(f"{base}/detection_events.b8"), n_shots, dem_w.num_detectors)
            y_w = _unpack_b8(zf.read(f"{base}/obs_flips_actual.b8"), n_shots, 1)[:, 0]
            _, bm_w = align_detectors_to_inputs(raw_d, wlay)

            # Build all four rungs directly from Google's shipped RL-optimized DEM (which already has `^` separators!)
            _w_em, w_pm, w_rm, w_dm = _extract_dem_layout_and_four_rungs(dem_w, dem_w)
            # Wait: dem_w has `^` carets; for exact mechanisms merge all caret components back to undecomposed!
            exact_w: list[MechanismRecord] = []
            for inst in dem_w.flattened():
                if inst.type != "error":
                    continue
                p_v = float(inst.args_copy()[0])
                if p_v <= 0.0:
                    continue
                fd: set[int] = set()
                fl = 0
                for t in inst.targets_copy():
                    if t.is_relative_detector_id():
                        fd.symmetric_difference_update((t.val,))
                    elif t.is_logical_observable_id():
                        fl ^= 1
                exact_w.append(MechanismRecord(prob=p_v, detectors=tuple(sorted(fd)), logical_flip=fl))

            fe = ExactDEMFilter(wlay, exact_w)
            fp = ExactDEMFilter(wlay, w_pm)
            fr = ExactDEMFilter(wlay, w_rm)
            fdc = ExactDEMFilter(wlay, w_dm)
            pred_ex = (fe.predict_final_posterior(bm_w) >= 0.5).astype(np.uint8)
            pred_pr = (fp.predict_final_posterior(bm_w) >= 0.5).astype(np.uint8)
            pred_rv = (fr.predict_final_posterior(bm_w) >= 0.5).astype(np.uint8)
            pred_dc = (fdc.predict_final_posterior(bm_w) >= 0.5).astype(np.uint8)
            pred_std = pymatching.Matching.from_detector_error_model(dem_w, enable_correlations=False).decode_batch(raw_d)[:, 0].astype(np.uint8)

            pred_lib = _unpack_b8(zf.read(f"{base}/decoding_results/libra_decoder_with_rl_optimized_prior/obs_flips_predicted.b8"), n_shots, 1)[:, 0]
            pred_har = _unpack_b8(zf.read(f"{base}/decoding_results/harmony_decoder_with_rl_optimized_prior/obs_flips_predicted.b8"), n_shots, 1)[:, 0]
            pred_cm = _unpack_b8(zf.read(f"{base}/decoding_results/correlated_matching_decoder_with_rl_optimized_prior/obs_flips_predicted.b8"), n_shots, 1)[:, 0]

            le = float(np.mean(pred_ex != y_w))
            lp = float(np.mean(pred_pr != y_w))
            lr = float(np.mean(pred_rv != y_w))
            ld = float(np.mean(pred_dc != y_w))
            ls = float(np.mean(pred_std != y_w))
            gw = ls - le
            f3 = (lp - le) / gw
            f2 = (ld - lp) / gw
            r2 = (lr - le) / gw
            r3 = (ld - lr) / gw

            mc_map = {
                "libra_rl": _mcnemar_summary(pred_ex, pred_lib, y_w),
                "harmony_rl": _mcnemar_summary(pred_ex, pred_har, y_w),
                "cm_rl": _mcnemar_summary(pred_ex, pred_cm, y_w),
                "pairwise": _mcnemar_summary(pred_ex, pred_pr, y_w),
                "mwpm_std": _mcnemar_summary(pred_ex, pred_std, y_w),
            }
            for mk, mv in mc_map.items():
                agg_mc[mk]["n10"] += int(mv["n_a_only_correct"])
                agg_mc[mk]["n01"] += int(mv["n_b_only_correct"])

            willow_patches_out[pkey] = {
                "ler_exact_dem": le,
                "ler_split3_first": lp,
                "ler_split2_first": lr,
                "ler_stim_decomp": ld,
                "ler_mwpm_std": ls,
                "forward_ge3_share": float(f3),
                "forward_2det_share": float(f2),
                "reverse_ge3_share": float(r3),
                "reverse_2det_share": float(r2),
                "shapley_ge3_share": float(0.5 * (f3 + r3)),
                "shapley_2det_share": float(0.5 * (f2 + r2)),
                "matching_approx_share": float((ls - ld) / gw),
                "mcnemar_exact_vs_libra_net": int(mc_map["libra_rl"]["net_a_minus_b"]),
                "mcnemar_exact_vs_libra_z": float(mc_map["libra_rl"]["z_signed"]),
            }

    def _agg_stats(k: str) -> dict[str, float]:
        vals = [float(v[k]) for v in willow_patches_out.values()]
        return {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    pooled_mcnemar: dict[str, dict[str, float | int]] = {}
    for mk, cnts in agg_mc.items():
        n10, n01 = cnts["n10"], cnts["n01"]
        tot = n10 + n01
        z_signed = (n10 - n01) / math.sqrt(tot)
        z_cc = (abs(n10 - n01) - 1.0) / math.sqrt(tot)
        pooled_mcnemar[mk] = {
            "n_exact_only_correct": n10,
            "n_other_only_correct": n01,
            "net_exact_minus_other": n10 - n01,
            "z_signed": float(z_signed),
            "p_two_sided": float(2.0 * norm.sf(abs(z_cc))),
        }

    willow_summary = {
        "n_patches": len(willow_patches_out),
        "total_shots": len(willow_patches_out) * 50000,
        "forward_ge3_share": _agg_stats("forward_ge3_share"),
        "forward_2det_share": _agg_stats("forward_2det_share"),
        "reverse_ge3_share": _agg_stats("reverse_ge3_share"),
        "reverse_2det_share": _agg_stats("reverse_2det_share"),
        "shapley_ge3_share": _agg_stats("shapley_ge3_share"),
        "shapley_2det_share": _agg_stats("shapley_2det_share"),
        "matching_approx_share": _agg_stats("matching_approx_share"),
        "pooled_mcnemar_exact_vs": pooled_mcnemar,
        "patches": willow_patches_out,
    }
    print(
        f"[Willow 18-patch Shapley] fwd 3+={willow_summary['forward_ge3_share']['mean']*100:.1f}%, "
        f"rev 3+={willow_summary['reverse_ge3_share']['mean']*100:.1f}%, "
        f"Shapley 3+={willow_summary['shapley_ge3_share']['mean']*100:.1f}% +/- {willow_summary['shapley_ge3_share']['sd']*100:.1f}%, "
        f"2-det={willow_summary['shapley_2det_share']['mean']*100:.1f}%",
        flush=True,
    )
    print(
        f"[Willow 900K McNemar] Exact vs Libra: net=+{pooled_mcnemar['libra_rl']['net_exact_minus_other']}, "
        f"z={pooled_mcnemar['libra_rl']['z_signed']:.2f}, p={pooled_mcnemar['libra_rl']['p_two_sided']:.2e}",
        flush=True,
    )

    # 3. PyMatching 2.4.0 low-p correlated-matching reconciliation diagnostic
    pm_diag: dict[str, dict[str, float | int]] = {}
    for p_val in (0.003, 0.005, 0.010):
        c_p = build_circuit(CircuitSpec("surface_code:rotated_memory_z", 3, 8, p_val))
        dem_p = c_p.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
        coords = dem_p.get_detector_coordinates()

        def _basis(did: int, c_map=coords) -> int:
            x_c, y_c, _ = c_map[did]
            return round(x_c / 2.0 + y_c / 2.0) % 2

        lines_ns: list[str] = []
        n_same2 = 0
        for inst in dem_p.flattened():
            if inst.type != "error":
                lines_ns.append(str(inst))
                continue
            targs = inst.targets_copy()
            if not any(t.is_separator() for t in targs):
                lines_ns.append(str(inst))
                continue
            d_ids = [t.val for t in targs if t.is_relative_detector_id()]
            obs_ids = [t.val for t in targs if t.is_logical_observable_id()]
            if len(d_ids) == 2 and len({_basis(d) for d in d_ids}) == 1:
                n_same2 += 1
                p_e = inst.args_copy()[0]
                t_s = " ".join([f"D{d}" for d in d_ids] + [f"L{o}" for o in obs_ids])
                lines_ns.append(f"error({p_e:.12g}) {t_s}")
            else:
                lines_ns.append(str(inst))
        dem_ns = stim.DetectorErrorModel("\n".join(lines_ns))
        d_s, o_s = c_p.compile_detector_sampler(seed=999).sample(50000, separate_observables=True)
        y_s = o_s[:, 0].astype(np.uint8)
        l_std = float(np.mean(pymatching.Matching.from_detector_error_model(dem_p, enable_correlations=False).decode_batch(d_s)[:, 0] != y_s))
        l_cor = float(np.mean(pymatching.Matching.from_detector_error_model(dem_p, enable_correlations=True).decode_batch(d_s, enable_correlations=True)[:, 0] != y_s))
        l_ns_cor = float(np.mean(pymatching.Matching.from_detector_error_model(dem_ns, enable_correlations=True).decode_batch(d_s, enable_correlations=True)[:, 0] != y_s))
        pm_diag[f"p={p_val:.3f}"] = {
            "n_shots": 50000,
            "n_same_basis_2det_splits": n_same2,
            "ler_mwpm_std": l_std,
            "ler_mwpm_corr_default_stim": l_cor,
            "ler_mwpm_corr_merged_same_basis_2det": l_ns_cor,
        }
        print(f"[PyMatching diag d=3 p={p_val:.3f}] std={l_std:.5f}, corr_stim={l_cor:.5f}, corr_no_same2={l_ns_cor:.5f}", flush=True)

    # 4. Pair-4 10,000-shot binomial SEs on the 3 Willow neural patches
    pair4_se: dict[str, dict[str, float | int]] = {}
    for slug in ("q6_3_Z", "q6_7_Z", "q6_7_X"):
        dj = json.loads((root / "results" / "upgrades" / "v11_willow" / f"w2_d3_at_{slug}_r10.json").read_text())
        hb = dj["hw_baselines_pair4"]
        ft_lers = [float(r["finetuned_hw"]["ler_test_hw"]) for r in dj["conditions"]["gru_aux"]]
        m_ft = float(np.mean(ft_lers))
        se_ft = math.sqrt(m_ft * (1.0 - m_ft) / 10000.0)
        pair4_se[slug] = {
            "n_shots": 10000,
            "gru_aux_ft_mean": m_ft,
            "gru_aux_ft_seeds": ft_lers,
            "binomial_se_ler": se_ft,
            "binomial_se_shots": se_ft * 10000.0,
            "exact_dem_ler": float(hb["ler_exact_dem"]),
            "libra_rl_ler": float(hb["ler_libra_rl"]),
            "harmony_rl_ler": float(hb["ler_harmony_rl"]),
            "cm_rl_ler": float(hb["ler_cm_rl"]),
            "excess_mwpm_shots": round((hb["ler_mwpm_std"] - hb["ler_exact_dem"]) * 10000),
            "seeds_beating_cm_rl": int(sum(1 for v in ft_lers if v < hb["ler_cm_rl"])),
            "seeds_beating_harmony": int(sum(1 for v in ft_lers if v < hb["ler_harmony_rl"])),
            "seeds_beating_libra": int(sum(1 for v in ft_lers if v < hb["ler_libra_rl"])),
        }

    payload = {
        "wall_seconds": float(time.perf_counter() - t0),
        "sim_shapley_three_rung": sim_shapley,
        "willow_18patch_shapley_and_mcnemar": willow_summary,
        "pymatching_low_p_same_basis_2det_diagnostic": pm_diag,
        "willow_pair4_binomial_se_audit": pair4_se,
    }
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(f"\nSaved {out_path} in {payload['wall_seconds']:.1f}s (strict RFC-8259 JSON).", flush=True)


if __name__ == "__main__":
    main()
