"""v1.1 Winning 2D Spatial-Attention Gated Recurrent Decoder on Rotated d=5 Surface Codes
(surf_d5_R8_p0.0080, 25 data qubits, 24 stabilizers/round): 1-Bit vs. +Aux Supervision,
Graphlike-DEM Pairwise Reference, 32-Suffix Surrogate Probing, and Mid-Circuit Causal Steering."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import stim
import torch
import torch.nn.functional as F
from torch import nn

from belief_decoders.circuits import (
    CircuitSpec,
    DetectorLayout,
    align_detectors_to_inputs,
    build_circuit,
    extract_layout,
    sample_batch,
)
from belief_decoders.exact_bayes import MWPMBaseline
from belief_decoders.interventions import (
    compute_pca_projector,
    fit_leace_oblique_projector,
    sample_variance_matched_random_projector,
)
from belief_decoders.probes import (
    StandardizedRidgeProbe,
    fit_and_predict_mlp_probe,
    uniform_r2_summary,
)
from belief_decoders.spatial_models import (
    SpatialGatedDecoder,
    build_willow_layout_and_three_rung_mechs,
)


def _clean_nonfinite(obj: object) -> object:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _clean_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_nonfinite(v) for v in obj]
    return obj


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _extract_states_and_logits(
    model: nn.Module,
    x_np: np.ndarray,
    t_star: int,
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    lgs: list[np.ndarray] = []
    sts: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for i in range(0, len(x_np), batch_size):
            xb = torch.from_numpy(x_np[i : i + batch_size]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                lb, sb = model.forward_with_states(xb)
            lgs.append(lb.float().cpu().numpy())
            sts.append(sb[t_star].float().cpu().numpy())
    return np.concatenate(lgs), np.concatenate(sts)


def _train_spatial_d5(
    model: SpatialGatedDecoder,
    sampler_obj: stim.CompiledDetectorSampler | stim.CompiledDemSampler,
    is_dem_sampler: bool,
    layout: DetectorLayout,
    x_val: np.ndarray,
    y_val: np.ndarray,
    n_steps: int,
    batch_size: int,
    lr: float,
    aux_weight: float,
    device: torch.device,
    eval_every: int = 2000,
) -> dict[str, object]:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=n_steps, pct_start=0.08)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    m_max = layout.max_spatial_slots

    best_bce = float("inf")
    best_ler = 1.0
    best_step = 0
    best_sd: dict[str, torch.Tensor] | None = None
    curve: list[dict[str, float]] = []
    t0 = time.perf_counter()

    for step in range(1, n_steps + 1):
        model.train()
        if is_dem_sampler:
            d_raw, obs_raw, _ = sampler_obj.sample(shots=batch_size)
        else:
            d_raw, obs_raw = sampler_obj.sample(shots=batch_size, separate_observables=True)
        xb_np, _ = align_detectors_to_inputs(d_raw.astype(np.uint8), layout)
        yb_np = obs_raw[:, 0].astype(np.float32)
        xb = torch.from_numpy(xb_np).to(device, non_blocking=True)
        yb = torch.from_numpy(yb_np).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            lg, _, aux_lg = model.forward_with_states_and_aux(xb)
            loss = F.binary_cross_entropy_with_logits(lg, yb)
            if aux_weight > 0.0:
                nxt_d = xb[:, 1:, :m_max]
                nxt_m = xb[:, 1:, m_max : 2 * m_max]
                aux_raw = F.binary_cross_entropy_with_logits(aux_lg, nxt_d, reduction="none")
                loss = loss + aux_weight * (aux_raw * nxt_m).sum() / nxt_m.sum().clamp_min(1.0)

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step % eval_every == 0 or step == n_steps:
            model.eval()
            with torch.no_grad():
                vls = []
                for i in range(0, len(x_val), 1024):
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        vls.append(model(torch.from_numpy(x_val[i : i + 1024]).to(device)).float().cpu())
                vl = torch.cat(vls)
                vbce = float(F.binary_cross_entropy_with_logits(vl, torch.from_numpy(y_val.astype(np.float32))).item())
                vler = float(np.mean((vl.numpy() >= 0.0).astype(np.uint8) != y_val.astype(np.uint8)))
            elap = time.perf_counter() - t0
            curve.append({"step": step, "val_bce": vbce, "val_ler": vler, "elapsed_s": elap})
            print(f"    step={step:5d}/{n_steps} ({elap:5.1f}s): val_bce={vbce:.4f} val_ler={vler:.5f}", flush=True)
            if vbce < best_bce:
                best_bce = vbce
                best_ler = vler
                best_step = step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)
    return {
        "wall_seconds": time.perf_counter() - t0,
        "best_step": best_step,
        "best_val_bce": best_bce,
        "best_val_ler": best_ler,
        "val_curve": curve,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("results/upgrades/v11_d5"))
    ap.add_argument("--conditions", nargs="+", default=["spatial_1bit", "spatial_aux", "spatial_graphlike_ref"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[52001, 52002, 52003])
    ap.add_argument("--steps", type=int, default=6000, help="6,000 x 2,048 = 12.29M streaming shots")
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--d-tok", type=int, default=96)
    ap.add_argument("--n-blocks", type=int, default=1)
    ap.add_argument("--k-loops", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = _device()
    n_steps = 80 if args.smoke else args.steps
    batch_sz = 256 if args.smoke else args.batch_size
    n_val = 2000 if args.smoke else 20000
    n_cal = 500 if args.smoke else 6000
    n_test = 2000 if args.smoke else 30000
    n_sub = 120 if args.smoke else 4000
    t_star = 4

    sp = CircuitSpec("surface_code:rotated_memory_z", 5, 8, 0.008)
    circuit = build_circuit(sp)
    layout = extract_layout(circuit)
    mwpm = MWPMBaseline(circuit)
    dem_decomp = circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    _, _, _, _, dem_graphlike = build_willow_layout_and_three_rung_mechs(dem_decomp)

    print(f"[v1.1 d=5 Spatial] Device={dev} circuit={sp.name} stabilizers={layout.max_spatial_slots} steps={n_steps}x{batch_sz}")
    _, y_val, x_val, _ = sample_batch(circuit, layout, n_val, seed=81000)
    rd_cal, _, x_cal, _ = sample_batch(circuit, layout, n_cal, seed=82000)
    rd_test, y_test, x_test, _ = sample_batch(circuit, layout, n_test, seed=83000)
    yb_test = y_test.astype(np.uint8)
    pred_ms = mwpm.decode_std(rd_test)
    pred_mc = mwpm.decode_corr(rd_test)
    ler_ms = float(np.mean(pred_ms != yb_test))
    ler_mc = float(np.mean(pred_mc != yb_test))
    print(f"  Baselines (n={n_test}): MWPM-Std={ler_ms:.5f} | MWPM-Corr={ler_mc:.5f}", flush=True)

    # 32-suffix correlated-matching continuation surrogate target at t*=4
    pref_ids = sorted([d for sl in layout.slice_det_ids[: t_star + 1] for d in sl])
    suf_ids = sorted([d for sl in layout.slice_det_ids[t_star + 1 :] for d in sl])
    rd_pan, _, _, _ = sample_batch(circuit, layout, 256, seed=84000)
    suf_templates = rd_pan[:32, suf_ids]

    def _corr_cont(rd_sub: np.ndarray) -> np.ndarray:
        out_m = np.empty((rd_sub.shape[0], suf_templates.shape[0]), dtype=np.float32)
        work = np.zeros((rd_sub.shape[0], circuit.num_detectors), dtype=np.uint8)
        work[:, pref_ids] = rd_sub[:, pref_ids]
        for ki in range(suf_templates.shape[0]):
            work[:, suf_ids] = suf_templates[ki][None, :]
            out_m[:, ki] = mwpm.decode_corr(work).astype(np.float32)
        return out_m

    surr_cal = _corr_cont(rd_cal[:n_sub])
    surr_test = _corr_cont(rd_test[:n_sub])
    act_c = np.any(rd_cal[:n_sub][:, pref_ids] != 0, axis=1)
    act_t = np.any(rd_test[:n_sub][:, pref_ids] != 0, axis=1)

    raw_c = x_cal[:n_sub, : t_star + 1].reshape(n_sub, -1)[act_c]
    raw_t = x_test[:n_sub, : t_star + 1].reshape(n_sub, -1)[act_t]
    raw_ridge_r2 = float(uniform_r2_summary(surr_test[act_t], StandardizedRidgeProbe().fit(raw_c, surr_cal[act_c]).predict(raw_t))["mean_r2"])
    raw_mlp_r2 = float(uniform_r2_summary(surr_test[act_t], fit_and_predict_mlp_probe(raw_c, surr_cal[act_c], raw_t, seed=31))["mean_r2"])
    print(f"  Raw prefix 32-suffix surrogate R^2: Ridge={raw_ridge_r2:.4f} | MLP={raw_mlp_r2:.4f}", flush=True)

    # Build MWPM-Corr disagreement causal pairs at t*=4 on held-out n_sub test shots
    rng_p = np.random.default_rng(85001)
    perm_p = rng_p.permutation(n_sub)
    pa_all, pb_all = perm_p[: n_sub // 2], perm_p[n_sub // 2 : 2 * (n_sub // 2)]
    spliced_rd = np.zeros((len(pa_all), circuit.num_detectors), dtype=np.uint8)
    spliced_rd[:, pref_ids] = rd_test[pb_all][:, pref_ids]
    spliced_rd[:, suf_ids] = rd_test[pa_all][:, suf_ids]
    y_orig_mc = pred_mc[pa_all]
    y_cf_mc = mwpm.decode_corr(spliced_rd)
    i01 = np.where((y_orig_mc == 0) & (y_cf_mc == 1))[0]
    i10 = np.where((y_orig_mc == 1) & (y_cf_mc == 0))[0]
    kp = min(len(i01), len(i10), 20 if args.smoke else 400)
    pick_p = np.concatenate([i01[:kp], i10[:kp]])
    cf_a, cf_b, cf_y = pa_all[pick_p], pb_all[pick_p], y_cf_mc[pick_p]
    print(f"  Built {len(cf_a)} balanced MWPM-Corr mid-circuit counterfactual pairs at t*=4.", flush=True)

    # Top-32 PCA coordinates of 32-suffix MWPM-Corr continuation targets for LEACE steering on d=5
    sc_mu = surr_cal[act_c].mean(axis=0)
    _, _, vt_sc = np.linalg.svd(surr_cal[act_c] - sc_mu, full_matrices=False)
    u_cal_32 = (surr_cal[act_c] - sc_mu) @ vt_sc.T

    cond_cfg = {
        "spatial_1bit": (0.0, False),
        "spatial_aux": (0.5, False),
        "spatial_graphlike_ref": (0.0, True),
    }

    for cname in args.conditions:
        aw, is_gl = cond_cfg[cname]
        for sd in args.seeds:
            out_f = args.out_dir / f"d5_{cname}_s{sd}.json"
            if args.resume and out_f.exists():
                print(f"  [Skip] {out_f} already exists.", flush=True)
                continue
            print(f"\n--- Training {cname} seed={sd} (aux={aw}, graphlike={is_gl}) ---", flush=True)
            torch.manual_seed(sd)
            mdl = SpatialGatedDecoder(
                layout.spatial_coords,
                d_tok=args.d_tok,
                n_heads=4,
                n_blocks=args.n_blocks,
                k_loops=args.k_loops,
            )
            n_par = sum(p.numel() for p in mdl.parameters())
            print(f"  SpatialGatedDecoder params: {n_par:,} | state_dim: {mdl.state_dim}", flush=True)
            smp = dem_graphlike.compile_sampler(seed=sd + 5000) if is_gl else circuit.compile_detector_sampler(seed=sd + 5000)
            tr_info = _train_spatial_d5(
                mdl, smp, is_gl, layout, x_val, y_val, n_steps, batch_sz, args.lr, aw, dev,
                eval_every=40 if args.smoke else args.eval_every,
            )

            # Evaluate full test LER & mid-circuit probing/steering
            lg_te, h_te_all = _extract_states_and_logits(mdl, x_test, t_star, dev)
            pred_nn = (lg_te >= 0.0).astype(np.uint8)
            ler_nn = float(np.mean(pred_nn != yb_test))
            gap_std = float((ler_ms - ler_nn) / max(ler_ms - ler_mc, 1e-12))

            _, h_cal_sub = _extract_states_and_logits(mdl, x_cal[:n_sub], t_star, dev)
            h_te_sub = h_te_all[:n_sub]
            hc, ht = h_cal_sub[act_c], h_te_sub[act_t]

            # Compact projection if state_dim > 512 for fast SVD/LEACE: use top-256 PCA basis of hc or direct Ridge
            ridge_r2 = float(uniform_r2_summary(surr_test[act_t], StandardizedRidgeProbe().fit(hc, surr_cal[act_c]).predict(ht))["mean_r2"])
            mlp_r2 = float(uniform_r2_summary(surr_test[act_t], fit_and_predict_mlp_probe(hc, surr_cal[act_c], ht, seed=sd))["mean_r2"])

            # Mid-circuit t*=4 causal subspace steering on MWPM-Corr counterfactual pairs!
            sa = h_te_sub[cf_a]
            sb = h_te_sub[cf_b]
            delta = sb - sa
            xs_t = torch.from_numpy(x_test[cf_a, t_star + 1 :, :]).to(dev)
            use_amp = dev.type == "cuda"

            def _score(
                sp_arr: np.ndarray,
                m_ref: SpatialGatedDecoder = mdl,
                x_ref: torch.Tensor = xs_t,
                amp_flag: bool = use_amp,
            ) -> float:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_flag):
                    lg_p = m_ref.forward_from_state(torch.from_numpy(sp_arr.astype(np.float32)).to(dev), x_ref).float().cpu().numpy()
                return float(np.mean((lg_p >= 0.0).astype(np.uint8) == cf_y))

            m_none = _score(sa)
            m_full = _score(sb)
            # Fit LEACE & PCA inside centered top-256 calibration state subspace for exact speed & conditioning
            hc_mu = hc.mean(axis=0)
            _, _, vt_h = np.linalg.svd(hc - hc_mu, full_matrices=False)
            k_basis = min(256, vt_h.shape[0])
            b_mat = vt_h[:k_basis]  # (k_basis, D)
            hc_red = (hc - hc_mu) @ b_mat.T
            d_red = delta @ b_mat.T

            ranks_out: dict[str, dict[str, float]] = {}
            r_rng = np.random.default_rng(sd + 999)
            for r in (1, 4, 8, 16, 24, 32):
                p_pca_red = compute_pca_projector(hc_red, rank_r=r)
                m_pca = _score(sa + (d_red @ p_pca_red.T) @ b_mat)
                fit_le = fit_leace_oblique_projector(hc_red, u_cal_32[:, :r], ridge_gamma=1e-2)
                m_le = _score(sa + (d_red @ fit_le.p_obl.T) @ b_mat)
                m_eu = _score(sa + (d_red @ fit_le.p_euclid.T) @ b_mat)
                rands = [_score(sa + (d_red @ sample_variance_matched_random_projector(fit_le, r_rng).T) @ b_mat) for _ in range(20)]
                ranks_out[str(r)] = {
                    "leace_match": m_le,
                    "pca_match": m_pca,
                    "euclidean_match": m_eu,
                    "rand_p95": float(np.percentile(rands, 95)),
                }

            rec = {
                "circuit": sp.name,
                "condition": cname,
                "seed": sd,
                "n_params": n_par,
                "state_dim": mdl.state_dim,
                "steps": n_steps,
                "batch_size": batch_sz,
                "ler_mwpm_std": ler_ms,
                "ler_mwpm_corr": ler_mc,
                "ler_neural": ler_nn,
                "gap_vs_mwpm_std_toward_corr": gap_std,
                "training": tr_info,
                "probing_32suffix_mwpm_corr": {
                    "ridge_r2": ridge_r2,
                    "mlp_r2": mlp_r2,
                    "rawhist_ridge_r2": raw_ridge_r2,
                    "rawhist_mlp_r2": raw_mlp_r2,
                },
                "steering_mwpm_corr_t4": {
                    "n_pairs": len(cf_a),
                    "match_none": m_none,
                    "match_full": m_full,
                    "ranks": ranks_out,
                },
            }
            out_f.write_text(json.dumps(_clean_nonfinite(rec), indent=2, allow_nan=False))
            print(
                f"  DONE {cname} s={sd}: LER={ler_nn:.5f} (MWPM-Std={ler_ms:.5f}, MWPM-Corr={ler_mc:.5f})"
                f" | 32-suf R2={ridge_r2:.3f} (MLP {mlp_r2:.3f})"
                f" | steer none={m_none:.3f} full={m_full:.3f} r1_LEACE={ranks_out['1']['leace_match']:.3f} r16_LEACE={ranks_out['16']['leace_match']:.3f}",
                flush=True,
            )
            del mdl
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
