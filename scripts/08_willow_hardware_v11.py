"""v1.1 Real Physical Google Willow 105Q Superconducting Processor (d=3, R=10)
Exact Three-Rung Filtering, Sim-to-Real / Disjoint-Word Fine-Tuning, Belief Probing,
and Mid-Circuit Causal Interventions (Zenodo 13273331)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import pymatching
import stim
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from torch import nn

from belief_decoders.circuits import DetectorLayout, align_detectors_to_inputs
from belief_decoders.exact_bayes import ExactDEMFilter, summarize_belief_slice
from belief_decoders.interventions import (
    compute_pca_projector,
    exact_counterfactual_posterior,
    fit_leace_oblique_projector,
    sample_variance_matched_random_projector,
)
from belief_decoders.probes import (
    StandardizedRidgeProbe,
    fit_and_predict_mlp_probe,
    uniform_r2_summary,
)
from belief_decoders.spatial_models import build_willow_layout_and_three_rung_mechs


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


class WillowAuxGRU(nn.Module):
    """1-layer Markovian GRU decoder supporting both 1-bit and +Aux next-detector supervision."""

    is_markov_bottleneck = True

    def __init__(self, input_dim: int, m_max: int, d_model: int = 128) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.m_max = m_max
        self.d_model = d_model
        self.state_dim = d_model
        self.in_proj = nn.Linear(input_dim, d_model)
        self.gru_cell = nn.GRUCell(d_model, d_model)
        self.aux_head = nn.Linear(d_model, m_max)
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward_with_states_and_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        b_sz, t_len, _ = x.shape
        h = torch.zeros((b_sz, self.d_model), dtype=x.dtype, device=x.device)
        proj = F.gelu(self.in_proj(x))
        states: list[torch.Tensor] = []
        aux_list: list[torch.Tensor] = []
        for t in range(t_len):
            h = self.gru_cell(proj[:, t, :], h)
            states.append(h)
            if t < t_len - 1:
                aux_list.append(self.aux_head(h))
        return self.head(self.head_norm(h)).squeeze(-1), states, torch.stack(aux_list, dim=1)

    def forward_with_states(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        lg, st, _ = self.forward_with_states_and_aux(x)
        return lg, st

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_states_and_aux(x)[0]

    def forward_from_state(self, s_t: torch.Tensor, x_suf: torch.Tensor) -> torch.Tensor:
        h = s_t
        proj = F.gelu(self.in_proj(x_suf))
        for r in range(x_suf.shape[1]):
            h = self.gru_cell(proj[:, r, :], h)
        return self.head(self.head_norm(h)).squeeze(-1)


class WillowGatedLTF(nn.Module):
    """Width-48 per-slot GRU-gated looped spatial transformer supporting 1-bit and +Aux supervision."""

    is_markov_bottleneck = True

    def __init__(self, m_max: int, d_tok: int = 48, n_heads: int = 4, k_loops: int = 3) -> None:
        super().__init__()
        self.m_max = m_max
        self.num_tokens = m_max + 1
        self.d_tok = d_tok
        self.k_loops = k_loops
        self.state_dim = self.num_tokens * d_tok

        slot_init = torch.empty(self.num_tokens, d_tok)
        nn.init.orthogonal_(slot_init)
        self.slot_embed = nn.Parameter(slot_init.unsqueeze(0) * 0.25)
        self.slot_in_proj = nn.Linear(4, d_tok)
        self.logical_in_proj = nn.Linear(2 + m_max, d_tok)
        self.loop_step_embed = nn.Embedding(16, d_tok)
        self.n_heads = n_heads
        self.head_dim = d_tok // n_heads
        self.ln1 = nn.LayerNorm(d_tok)
        self.qkv = nn.Linear(d_tok, 3 * d_tok)
        self.out_proj = nn.Linear(d_tok, d_tok)
        self.ln2 = nn.LayerNorm(d_tok)
        self.ffn = nn.Sequential(nn.Linear(d_tok, d_tok * 3), nn.GELU(), nn.Linear(d_tok * 3, d_tok))
        self.slot_gru = nn.GRUCell(d_tok, d_tok)
        self.aux_head = nn.Linear(d_tok, 1)
        self.head_norm = nn.LayerNorm(self.state_dim)
        self.head = nn.Linear(self.state_dim, 1)

    def _step(self, prev: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        b_sz = x_t.shape[0]
        d_bits = x_t[:, : self.m_max]
        v_mask = x_t[:, self.m_max : 2 * self.m_max]
        flags = x_t[:, 2 * self.m_max :]
        slot_feats = torch.cat(
            [d_bits.unsqueeze(-1), v_mask.unsqueeze(-1), flags[:, None, :].expand(b_sz, self.m_max, 2)], dim=-1
        )
        slot_inp = F.gelu(self.slot_in_proj(slot_feats))
        log_inp = F.gelu(self.logical_in_proj(torch.cat([d_bits, flags], dim=-1))).unsqueeze(1)
        work = prev + torch.cat([slot_inp, log_inp], dim=1) + self.slot_embed
        scale = 1.0 / math.sqrt(self.head_dim)
        for k in range(self.k_loops):
            work = work + self.loop_step_embed.weight[k].view(1, 1, self.d_tok)
            u = self.ln1(work)
            qkv = self.qkv(u).reshape(b_sz, self.num_tokens, 3, self.n_heads, self.head_dim)
            q = qkv[:, :, 0].transpose(1, 2)
            k_t = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            probs = F.softmax(torch.matmul(q, k_t.transpose(-2, -1)) * scale, dim=-1)
            ao = self.out_proj(torch.matmul(probs, v).transpose(1, 2).reshape(b_sz, self.num_tokens, self.d_tok))
            work = work + ao
            work = work + self.ffn(self.ln2(work))
        nxt = self.slot_gru(work.reshape(b_sz * self.num_tokens, self.d_tok), prev.reshape(b_sz * self.num_tokens, self.d_tok))
        return nxt.reshape(b_sz, self.num_tokens, self.d_tok)

    def forward_with_states_and_aux(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        b_sz, t_len, _ = x.shape
        toks = torch.zeros((b_sz, self.num_tokens, self.d_tok), dtype=x.dtype, device=x.device)
        states: list[torch.Tensor] = []
        aux_list: list[torch.Tensor] = []
        for t in range(t_len):
            toks = self._step(toks, x[:, t, :])
            states.append(toks.reshape(b_sz, self.state_dim))
            if t < t_len - 1:
                aux_list.append(self.aux_head(toks[:, : self.m_max, :]).squeeze(-1))
        lg = self.head(self.head_norm(toks.reshape(b_sz, self.state_dim))).squeeze(-1)
        return lg, states, torch.stack(aux_list, dim=1)

    def forward_with_states(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        lg, st, _ = self.forward_with_states_and_aux(x)
        return lg, st

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_states_and_aux(x)[0]

    def forward_from_state(self, s_t: torch.Tensor, x_suf: torch.Tensor) -> torch.Tensor:
        b_sz = s_t.shape[0]
        toks = s_t.reshape(b_sz, self.num_tokens, self.d_tok)
        for r in range(x_suf.shape[1]):
            toks = self._step(toks, x_suf[:, r, :])
        return self.head(self.head_norm(toks.reshape(b_sz, self.state_dim))).squeeze(-1)


def _read_patch_files(
    data_root: Path,
    patch_rel: str,
) -> dict[str, object]:
    """Read a Willow patch from either an unpacked directory or the original zip archive."""
    if data_root.is_file() and data_root.suffix == ".zip":
        with zipfile.ZipFile(data_root) as zf:
            prefix = f"google_105Q_surface_code_d3_d5_d7/{patch_rel}"
            dem_rl = stim.DetectorErrorModel(
                zf.read(f"{prefix}/decoding_results/libra_decoder_with_rl_optimized_prior/error_model.dem").decode("utf-8")
            )
            n_det = dem_rl.num_detectors
            raw_det = np.frombuffer(zf.read(f"{prefix}/detection_events.b8"), dtype=np.uint8).reshape(-1, (n_det + 7) // 8)
            dets = np.unpackbits(raw_det, axis=1, bitorder="little")[:, :n_det]
            n_shots = dets.shape[0]
            obs = np.unpackbits(np.frombuffer(zf.read(f"{prefix}/obs_flips_actual.b8"), dtype=np.uint8), bitorder="little")[::8][:n_shots]
            preds: dict[str, np.ndarray] = {}
            for key, folder in (
                ("libra_rl", "libra_decoder_with_rl_optimized_prior"),
                ("harmony_rl", "harmony_decoder_with_rl_optimized_prior"),
                ("cm_rl", "correlated_matching_decoder_with_rl_optimized_prior"),
                ("cm_si1000", "correlated_matching_decoder_with_si1000_prior"),
            ):
                p_path = f"{prefix}/decoding_results/{folder}/obs_flips_predicted.b8"
                preds[key] = np.unpackbits(np.frombuffer(zf.read(p_path), dtype=np.uint8), bitorder="little")[::8][:n_shots]
            sweep_member = f"{prefix}/sweep_bits.b8"
            sweep_bytes = zf.read(sweep_member) if sweep_member in zf.namelist() else None
            return {"dem_rl": dem_rl, "dets": dets, "obs": obs, "google_preds": preds, "sweep_bytes": sweep_bytes}

    pdir = data_root / patch_rel
    dem_rl = stim.DetectorErrorModel(
        (pdir / "decoding_results" / "libra_decoder_with_rl_optimized_prior" / "error_model.dem").read_text()
    )
    n_det = dem_rl.num_detectors
    raw_det = np.frombuffer((pdir / "detection_events.b8").read_bytes(), dtype=np.uint8).reshape(-1, (n_det + 7) // 8)
    dets = np.unpackbits(raw_det, axis=1, bitorder="little")[:, :n_det]
    n_shots = dets.shape[0]
    obs = np.unpackbits(np.frombuffer((pdir / "obs_flips_actual.b8").read_bytes(), dtype=np.uint8), bitorder="little")[::8][:n_shots]
    preds = {}
    for key, folder in (
        ("libra_rl", "libra_decoder_with_rl_optimized_prior"),
        ("harmony_rl", "harmony_decoder_with_rl_optimized_prior"),
        ("cm_rl", "correlated_matching_decoder_with_rl_optimized_prior"),
        ("cm_si1000", "correlated_matching_decoder_with_si1000_prior"),
    ):
        p_path = pdir / "decoding_results" / folder / "obs_flips_predicted.b8"
        preds[key] = np.unpackbits(np.frombuffer(p_path.read_bytes(), dtype=np.uint8), bitorder="little")[::8][:n_shots]
    sweep_path = pdir / "sweep_bits.b8"
    sweep_bytes = sweep_path.read_bytes() if sweep_path.exists() else None
    return {"dem_rl": dem_rl, "dets": dets, "obs": obs, "google_preds": preds, "sweep_bytes": sweep_bytes}


def verify_willow_sweep_bits(
    sweep_bytes: bytes,
    n_shots: int = 50000,
    n_data_qubits: int = 9,
    block_size: int = 5000,
) -> dict[str, int]:
    """Assert that sweep_bits.b8 holds 10 distinct constant 5,000-shot blocks forming 5 bitwise-complement pairs."""
    b_per_shot = (n_data_qubits + 7) // 8
    raw = np.frombuffer(sweep_bytes, dtype=np.uint8).reshape(n_shots, b_per_shot)
    bits = np.unpackbits(raw, axis=1, bitorder="little")[:, :n_data_qubits]
    n_blocks = n_shots // block_size
    assert n_blocks == 10 and n_blocks * block_size == n_shots, f"Unexpected block structure: {n_shots}"
    words = []
    for blk in range(n_blocks):
        sl = bits[blk * block_size : (blk + 1) * block_size]
        assert np.all(sl == sl[0]), f"Non-constant preparation word inside block {blk}"
        words.append(tuple(int(v) for v in sl[0]))
    assert len(set(words)) == 10, f"Expected 10 distinct preparation words, got {len(set(words))}"
    for pair_idx in range(5):
        w0 = np.array(words[2 * pair_idx], dtype=np.int32)
        w1 = np.array(words[2 * pair_idx + 1], dtype=np.int32)
        ham = int(np.sum(w0 != w1))
        assert ham == n_data_qubits, f"Pair {pair_idx} Hamming distance {ham} != {n_data_qubits}"
    return {"n_blocks": n_blocks, "n_distinct_words": len(set(words)), "n_complement_pairs": 5}


def _extract_states_and_logits(
    model: nn.Module,
    x_np: np.ndarray,
    t_star: int,
    device: torch.device,
    batch_size: int = 2048,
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


def _train_dem_pretrain(
    model: nn.Module,
    dem_sample: stim.DetectorErrorModel,
    layout: DetectorLayout,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    n_steps: int,
    batch_size: int,
    lr: float,
    aux_weight: float,
    device: torch.device,
) -> dict[str, float]:
    """Stream synthetic shots from the calibrated hardware DEM (0 physical test shots seen)."""
    model.to(device)
    sampler = dem_sample.compile_sampler(seed=int(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=n_steps, pct_start=0.08)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    m_max = layout.max_spatial_slots

    best_bce = float("inf")
    best_step = 0
    best_sd: dict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()

    for step in range(1, n_steps + 1):
        model.train()
        d_raw, obs_raw, _ = sampler.sample(shots=batch_size)
        xb_np, _ = align_detectors_to_inputs(d_raw.astype(np.uint8), layout)
        yb_np = obs_raw[:, 0].astype(np.float32)
        xb = torch.from_numpy(xb_np).to(device)
        yb = torch.from_numpy(yb_np).to(device)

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

        if step % 500 == 0 or step == n_steps:
            model.eval()
            with torch.no_grad():
                vl_list = []
                for i in range(0, len(x_val), 2048):
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        vl_list.append(model(torch.from_numpy(x_val[i : i + 2048]).to(device)).float().cpu())
                vl = torch.cat(vl_list)
                vbce = float(F.binary_cross_entropy_with_logits(vl, torch.from_numpy(y_val.astype(np.float32))).item())
            if vbce < best_bce:
                best_bce = vbce
                best_step = step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            vler = float(np.mean((vl.numpy() >= 0.0).astype(np.uint8) != y_val.astype(np.uint8)))
            print(
                f"      pretrain step={step:4d}/{n_steps} ({time.perf_counter()-t0:5.1f}s) val_bce={vbce:.4f} val_ler={vler:.5f}",
                flush=True,
            )

    if best_sd is not None:
        model.load_state_dict(best_sd)
    return {"pretrain_wall_seconds": time.perf_counter() - t0, "pretrain_best_step": best_step, "pretrain_best_val_bce": best_bce}


def _finetune_real_hardware(
    model: nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    m_max: int,
    seed: int,
    aux_weight: float,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 3e-4,
) -> dict[str, float]:
    """Leak-free fine-tuning strictly on disjoint starting-word real Willow shots (pairs 0..2),
    early-stopped on disjoint pair 3 (never seeing held-out pair 4)."""
    rng = np.random.default_rng(int(seed) + 777)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Evaluate epoch 0 (zero-shot baseline) so fine-tuning only updates if val BCE improves!
    model.eval()
    with torch.no_grad():
        vl0 = torch.cat([model(torch.from_numpy(x_val[i : i + 2048]).to(device)).float().cpu() for i in range(0, len(x_val), 2048)])
        best_bce = float(F.binary_cross_entropy_with_logits(vl0, torch.from_numpy(y_val.astype(np.float32))).item())
    best_epoch = 0
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(x_tr))
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            xb = torch.from_numpy(x_tr[idx]).to(device)
            yb = torch.from_numpy(y_tr[idx].astype(np.float32)).to(device)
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

        model.eval()
        with torch.no_grad():
            vl = torch.cat([model(torch.from_numpy(x_val[i : i + 2048]).to(device)).float().cpu() for i in range(0, len(x_val), 2048)])
            vbce = float(F.binary_cross_entropy_with_logits(vl, torch.from_numpy(y_val.astype(np.float32))).item())
        if vbce < best_bce:
            best_bce = vbce
            best_epoch = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    return {"ft_best_epoch": best_epoch, "ft_best_val_bce": best_bce}


def _evaluate_willow_model(
    model: nn.Module,
    x_cal: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    bm_test: np.ndarray,
    b_cal: np.ndarray,
    b_test: np.ndarray,
    sum_cal: dict[str, np.ndarray],
    sum_test: dict[str, np.ndarray],
    f_cal: np.ndarray,
    f_test: np.ndarray,
    f_pr_cal: np.ndarray,
    f_pr_test: np.ndarray,
    f_perp_cal: np.ndarray,
    f_perp_test: np.ndarray,
    hell_cal: np.ndarray,
    hell_test: np.ndarray,
    act_cal: np.ndarray,
    act_test: np.ndarray,
    p_ex_test: np.ndarray,
    p_pr_test: np.ndarray,
    f_exact: ExactDEMFilter,
    t_star: int,
    seed: int,
    device: torch.device,
    run_causal: bool = True,
) -> dict[str, object]:
    """Full held-out real-Willow evaluation: LER, 512-state belief probing, and mid-circuit causal edits."""
    lg_test, h_test = _extract_states_and_logits(model, x_test, t_star, device)
    _, h_cal = _extract_states_and_logits(model, x_cal, t_star, device)
    pred_test = (lg_test >= 0.0).astype(np.uint8)
    ler = float(np.mean(pred_test != y_test))

    hc, ht = h_cal[act_cal], h_test[act_test]
    lam_pred = np.asarray(StandardizedRidgeProbe().fit(hc, sum_cal["lambda_logical"][act_cal]).predict(ht)).reshape(-1)
    lam_r2 = float(uniform_r2_summary(sum_test["lambda_logical"][act_test], lam_pred)["mean_r2"])
    f_r2 = float(uniform_r2_summary(f_test[act_test], StandardizedRidgeProbe().fit(hc, f_cal[act_cal]).predict(ht))["mean_r2"])
    f_mlp_r2 = float(uniform_r2_summary(f_test[act_test], fit_and_predict_mlp_probe(hc, f_cal[act_cal], ht, seed=seed))["mean_r2"])
    fp_r2 = float(uniform_r2_summary(f_perp_test[act_test], StandardizedRidgeProbe().fit(hc, f_perp_cal[act_cal]).predict(ht))["mean_r2"])
    eta_r2 = float(uniform_r2_summary(sum_test["logit_eta"][act_test], StandardizedRidgeProbe().fit(hc, sum_cal["logit_eta"][act_cal]).predict(ht))["mean_r2"])
    hell_r2 = float(uniform_r2_summary(hell_test[act_test], StandardizedRidgeProbe().fit(hc, hell_cal[act_cal]).predict(ht))["mean_r2"])

    # Hyperedge partial R^2 and >=3-det disagreement alignment on real Willow shots
    df_cal = f_cal - f_pr_cal
    df_test = f_test - f_pr_test
    # Regress out Pairwise f_5 from delta_f_5 on active cal shots
    base_reg = StandardizedRidgeProbe().fit(f_pr_cal[act_cal], df_cal[act_cal])
    res_cal = df_cal[act_cal] - base_reg.predict(f_pr_cal[act_cal])
    res_test = df_test[act_test] - base_reg.predict(f_pr_test[act_test])
    part_hyp_r2 = float(uniform_r2_summary(res_test, StandardizedRidgeProbe().fit(hc, res_cal).predict(ht))["mean_r2"])
    dis_mask = (p_ex_test >= 0.5) != (p_pr_test >= 0.5)
    hyp_agree = float(np.mean(pred_test[dis_mask] == (p_ex_test[dis_mask] >= 0.5))) if np.any(dis_mask) else float("nan")

    out: dict[str, object] = {
        "ler_test_hw": ler,
        "n_disagree_exact_vs_pairwise": int(np.sum(dis_mask)),
        "hyperedge_disagree_agreement": hyp_agree,
        "hyperedge_partial_r2": part_hyp_r2,
        "probing_active": {
            "lambda_ridge_r2": lam_r2,
            "f5_ridge_r2": f_r2,
            "f5_mlp_r2": f_mlp_r2,
            "f5_perp_ridge_r2": fp_r2,
            "logit_eta_ridge_r2": eta_r2,
            "hellinger16_ridge_r2": hell_r2,
        },
    }

    if not run_causal:
        return out

    # Same-suffix triads on held-out real Willow shots (caliper <= 10% on 10,000-shot pool)
    rng = np.random.default_rng(seed + 404)
    act_idx = np.where(act_test)[0]
    rng.shuffle(act_idx)
    n_a = len(act_idx)
    recs = act_idx[: n_a // 3]
    deq = act_idx[n_a // 3 : 2 * (n_a // 3)]
    dcf = act_idx[2 * (n_a // 3) :]
    p_recs = np.clip(p_ex_test[recs], 1e-6, 1.0 - 1e-6)
    y_recs = (p_recs >= 0.5).astype(np.int32)
    pref_keys = [tuple(row) for row in bm_test[:, : t_star + 1]]
    eq_used = np.zeros(len(deq), dtype=bool)
    cf_used = np.zeros(len(dcf), dtype=bool)
    triads: list[tuple[int, int, int, float, float, float]] = []

    for rpos, aid in enumerate(recs):
        if len(triads) >= 250:
            break
        if abs(p_recs[rpos] - 0.5) <= 0.06:
            continue
        av_eq = np.where(~eq_used)[0]
        av_cf = np.where(~cf_used)[0]
        if len(av_eq) < 5 or len(av_cf) < 5:
            break
        eq_c = deq[av_eq]
        fdiff = np.max(np.abs(f_test[eq_c] - f_test[aid][None, :]), axis=1)
        close = np.where(fdiff <= 0.45)[0]
        if len(close) == 0:
            continue
        close = close[np.argsort(fdiff[close])[:12]]
        pick_eq = -1
        dist_eq = 0.0
        for ci in close:
            cb = int(eq_c[ci])
            if pref_keys[cb] != pref_keys[aid]:
                pick_eq = int(av_eq[ci])
                dist_eq = float(np.linalg.norm(h_test[cb] - h_test[aid]))
                break
        if pick_eq < 0 or dist_eq < 1e-4:
            continue
        b_eq = int(deq[pick_eq])

        cf_c = dcf[av_cf]
        dists = np.linalg.norm(h_test[cf_c] - h_test[aid][None, :], axis=1)
        inc = np.where(np.abs(dists - dist_eq) <= max(0.10 * dist_eq, 0.10))[0]
        if len(inc) == 0:
            continue
        inc = inc[np.argsort(np.abs(dists[inc] - dist_eq))[:24]]
        cand_cf = cf_c[inc]
        rep_suf = np.repeat(bm_test[aid : aid + 1, t_star + 1 :], len(cand_cf), axis=0)
        p_cf = exact_counterfactual_posterior(b_test[cand_cf], rep_suf, f_exact, t_star)
        flips = np.where(((p_cf >= 0.5).astype(np.int32) != y_recs[rpos]) & (np.abs(p_cf - 0.5) > 0.08))[0]
        pick_cf = -1
        p_cf_v = 0.5
        for fl in flips:
            cc = int(cand_cf[fl])
            if pref_keys[cc] != pref_keys[aid]:
                pick_cf = int(av_cf[inc[fl]])
                p_cf_v = float(p_cf[fl])
                break
        if pick_cf < 0:
            continue
        b_cf = int(dcf[pick_cf])
        p_eq_v = float(exact_counterfactual_posterior(b_test[b_eq : b_eq + 1], bm_test[aid : aid + 1, t_star + 1 :], f_exact, t_star)[0])
        eq_used[pick_eq] = True
        cf_used[pick_cf] = True
        triads.append((int(aid), b_eq, b_cf, float(p_recs[rpos]), p_eq_v, p_cf_v))

    if len(triads) >= 10:
        a_ids = np.array([t[0] for t in triads])
        eq_ids = np.array([t[1] for t in triads])
        cf_ids = np.array([t[2] for t in triads])
        x_s = torch.from_numpy(x_test[a_ids, t_star + 1 :, :]).to(device)
        with torch.no_grad():
            l_a = model.forward_from_state(torch.from_numpy(h_test[a_ids]).to(device), x_s).float().cpu().numpy()
            l_eq = model.forward_from_state(torch.from_numpy(h_test[eq_ids]).to(device), x_s).float().cpu().numpy()
            l_cf = model.forward_from_state(torch.from_numpy(h_test[cf_ids]).to(device), x_s).float().cpu().numpy()
        s_eq = float(np.mean(np.abs(l_eq - l_a)))
        s_cf = float(np.mean(np.abs(l_cf - l_a)))
        lo_a = np.log(np.clip([t[3] for t in triads], 1e-6, 1 - 1e-6) / (1 - np.clip([t[3] for t in triads], 1e-6, 1 - 1e-6)))
        lo_eq = np.log(np.clip([t[4] for t in triads], 1e-6, 1 - 1e-6) / (1 - np.clip([t[4] for t in triads], 1e-6, 1 - 1e-6)))
        lo_cf = np.log(np.clip([t[5] for t in triads], 1e-6, 1 - 1e-6) / (1 - np.clip([t[5] for t in triads], 1e-6, 1 - 1e-6)))
        ex_eq = float(np.mean(np.abs(lo_eq - lo_a)))
        ex_cf = float(np.mean(np.abs(lo_cf - lo_a)))
        out["triads_hw"] = {
            "n_triads": len(triads),
            "neural_shift_eq": s_eq,
            "neural_shift_cf": s_cf,
            "neural_ratio": float(s_cf / max(s_eq, 1e-8)),
            "exact_ratio": float(ex_cf / max(ex_eq, 1e-8)),
        }
    else:
        out["triads_hw"] = {"n_triads": len(triads), "neural_ratio": float("nan"), "exact_ratio": float("nan")}

    # Subspace steering on real Willow disagreement pairs (general AND lambda_5-matched!)
    rng_s = np.random.default_rng(seed + 808)
    perm = rng_s.permutation(len(x_test))
    ca, cb = perm[: len(x_test) // 2], perm[len(x_test) // 2 : 2 * (len(x_test) // 2)]
    po = p_ex_test[ca]
    pcf = exact_counterfactual_posterior(b_test[cb], bm_test[ca, t_star + 1 :], f_exact, t_star)
    yo, ycf = (po >= 0.5).astype(np.int32), (pcf >= 0.5).astype(np.int32)
    conf = (np.abs(po - 0.5) > 0.05) & (np.abs(pcf - 0.5) > 0.05)
    i01 = np.where((yo == 0) & (ycf == 1) & conf)[0]
    i10 = np.where((yo == 1) & (ycf == 0) & conf)[0]
    kg = min(len(i01), len(i10), 400)
    gen_pick = np.concatenate([i01[:kg], i10[:kg]])

    # Lambda_5-matched pairs on real Willow shots
    lam_t = sum_test["lambda_logical"]
    lm_a, lm_b, lm_ycf = [], [], []
    for _dir_y in (0, 1):
        c_a = np.where((yo == _dir_y) & (np.abs(po - 0.5) > 0.05))[0]
        cnt = 0
        for idx_p in c_a:
            if cnt >= 150:
                break
            a_i = int(ca[idx_p])
            # Search donors with similar lambda_5
            cand_b = cb[np.abs(lam_t[cb] - lam_t[a_i]) <= 0.30]
            if len(cand_b) == 0:
                continue
            cand_b = cand_b[:24]
            rep_s = np.repeat(bm_test[a_i : a_i + 1, t_star + 1 :], len(cand_b), axis=0)
            pc = exact_counterfactual_posterior(b_test[cand_b], rep_s, f_exact, t_star)
            fl = np.where(((pc >= 0.5).astype(np.int32) != _dir_y) & (np.abs(pc - 0.5) > 0.06))[0]
            if len(fl) > 0:
                lm_a.append(a_i)
                lm_b.append(int(cand_b[fl[0]]))
                lm_ycf.append(1 - _dir_y)
                cnt += 1

    struct_cal = np.concatenate([sum_cal["lambda_logical"][act_cal][:, None], sum_cal["logit_eta"][act_cal]], axis=1)

    def _run_steering(pa: np.ndarray, pb: np.ndarray, pycf: np.ndarray) -> dict[str, object]:
        if len(pa) < 10:
            return {"n_pairs": len(pa)}
        sa = h_test[pa]
        sb = h_test[pb]
        delta = sb - sa
        xs_t = torch.from_numpy(x_test[pa, t_star + 1 :, :]).to(device)

        def _score(sp: np.ndarray) -> float:
            with torch.no_grad():
                lg = model.forward_from_state(torch.from_numpy(sp.astype(np.float32)).to(device), xs_t).float().cpu().numpy()
            return float(np.mean((lg >= 0.0).astype(np.int32) == pycf))

        m_none = _score(sa)
        m_full = _score(sb)
        ranks_d: dict[str, dict[str, float]] = {}
        r_rng = np.random.default_rng(seed + 909)
        for r in (1, 4, 9, 16):
            fit_h = fit_leace_oblique_projector(hc, hell_cal[act_cal, :r], ridge_gamma=1e-2)
            m_lh = _score(sa + delta @ fit_h.p_obl.T)
            m_eu = _score(sa + delta @ fit_h.p_euclid.T)
            m_pc = _score(sa + delta @ compute_pca_projector(hc, rank_r=r).T)
            rands = [_score(sa + delta @ sample_variance_matched_random_projector(fit_h, r_rng).T) for _ in range(20)]
            m_st = float("nan")
            if r <= struct_cal.shape[1]:
                fit_s = fit_leace_oblique_projector(hc, struct_cal[:, :r], ridge_gamma=1e-2)
                m_st = _score(sa + delta @ fit_s.p_obl.T)
            ranks_d[str(r)] = {
                "leace_hellinger": m_lh,
                "leace_structured": m_st,
                "pca": m_pc,
                "euclidean": m_eu,
                "rand_p95": float(np.percentile(rands, 95)),
            }
        return {"n_pairs": len(pa), "match_none": m_none, "match_full": m_full, "ranks": ranks_d}

    out["steering_general_hw"] = _run_steering(ca[gen_pick], cb[gen_pick], ycf[gen_pick])
    out["steering_lambda_matched_hw"] = _run_steering(np.array(lm_a, dtype=np.int32), np.array(lm_b, dtype=np.int32), np.array(lm_ycf, dtype=np.int32))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True, help="Unpacked Willow d3 directory or original zip file")
    ap.add_argument("--out-dir", type=Path, default=Path("results/upgrades/v11_willow"))
    ap.add_argument("--patches", nargs="+", default=["d3_at_q6_3/Z/r10", "d3_at_q6_7/Z/r10", "d3_at_q6_7/X/r10"])
    ap.add_argument("--conditions", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-w1", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = _device()
    print(f"[v1.1 Willow] Device: {dev} | data_root={args.data_root}")

    all_18 = [
        f"d3_at_{xy}/{b}/r10"
        for xy in ("q10_7", "q2_7", "q4_5", "q4_9", "q6_11", "q6_3", "q6_7", "q8_5", "q8_9")
        for b in ("Z", "X")
    ]

    # Block W1: All 18 physical Willow d=3, R=10 patches (900,000 real superconducting shots)
    w1_path = args.out_dir / "w1_all18_three_rung.json"
    if not args.skip_w1:
        w1_rows: dict[str, dict[str, float]] = {}
        t_w1 = time.perf_counter()
        target_w1 = all_18[:2] if args.smoke else all_18
        for patch_rel in target_w1:
            d = _read_patch_files(args.data_root, patch_rel)
            dem_rl = d["dem_rl"]
            dets = d["dets"]
            obs = d["obs"]
            gpreds = d["google_preds"]
            layout, m_ex, m_pw, m_dc, _ = build_willow_layout_and_three_rung_mechs(dem_rl)
            _, bm = align_detectors_to_inputs(dets, layout)
            p_ex = ExactDEMFilter(layout, m_ex).predict_final_posterior(bm)
            p_pw = ExactDEMFilter(layout, m_pw).predict_final_posterior(bm)
            p_dc = ExactDEMFilter(layout, m_dc).predict_final_posterior(bm)
            mw_std = pymatching.Matching.from_detector_error_model(dem_rl).decode_batch(dets)[:, 0]

            l_ex = float(np.mean((p_ex >= 0.5).astype(np.uint8) != obs))
            l_pw = float(np.mean((p_pw >= 0.5).astype(np.uint8) != obs))
            l_dc = float(np.mean((p_dc >= 0.5).astype(np.uint8) != obs))
            l_mw = float(np.mean(mw_std != obs))
            l_lb = float(np.mean(gpreds["libra_rl"] != obs))
            l_hm = float(np.mean(gpreds["harmony_rl"] != obs))
            l_cm = float(np.mean(gpreds["cm_rl"] != obs))
            l_si = float(np.mean(gpreds["cm_si1000"] != obs))
            denom = max(l_mw - l_ex, 1e-12)
            w1_rows[patch_rel] = {
                "n_shots": len(obs),
                "ler_exact_dem": l_ex,
                "ler_libra_rl": l_lb,
                "agr_exact_vs_libra": float(np.mean((p_ex >= 0.5).astype(np.uint8) == gpreds["libra_rl"])),
                "ler_harmony_rl": l_hm,
                "ler_cm_rl": l_cm,
                "ler_cm_si1000": l_si,
                "ler_pairwise_bayes": l_pw,
                "ler_stim_decomp_bayes": l_dc,
                "ler_mwpm_std": l_mw,
                "ge3_hyperedge_share_of_mwpm_gap": float((l_pw - l_ex) / denom),
                "two_det_split_share_of_mwpm_gap": float((l_dc - l_pw) / denom),
                "matching_approx_share_of_mwpm_gap": float((l_mw - l_dc) / denom),
            }
            print(
                f"  [W1] {patch_rel:18s}: Exact={l_ex:.5f} Libra={l_lb:.5f} Harm={l_hm:.5f}"
                f" CM_RL={l_cm:.5f} Pairwise={l_pw:.5f} MWPM={l_mw:.5f}"
                f" | >=3-det={100 * w1_rows[patch_rel]['ge3_hyperedge_share_of_mwpm_gap']:.1f}%"
            )
        w1_payload = {"wall_seconds": time.perf_counter() - t_w1, "patches": w1_rows}
        w1_path.write_text(json.dumps(_clean_nonfinite(w1_payload), indent=2, allow_nan=False))
        print(f"Saved {w1_path}")

    # Block W2: Real-hardware neural probing & causal interventions across diverse patches
    seeds = args.seeds if args.seeds is not None else ([51001] if args.smoke else [51001, 51002, 51003])
    n_steps_pre = 120 if args.smoke else args.steps
    batch_sz = 256 if args.smoke else args.batch_size
    ft_epochs = 2 if args.smoke else 12
    t_star = 5

    for patch_rel in args.patches:
        slug = patch_rel.replace("/", "_")
        out_file = args.out_dir / f"w2_{slug}.json"
        print(f"\n=== [W2] Real Willow Hardware Patch: {patch_rel} ===")
        t_p = time.perf_counter()
        d = _read_patch_files(args.data_root, patch_rel)
        dem_rl = d["dem_rl"]
        dets = d["dets"]
        obs = d["obs"]
        gpreds = d["google_preds"]
        layout, m_ex, m_pw, m_dc, dem_gl = build_willow_layout_and_three_rung_mechs(dem_rl)
        x_all, bm_all = align_detectors_to_inputs(dets, layout)

        # Leak-free complementary starting-word pair split:
        # pairs 0,1,2 -> train (0..29,999), pair 3 -> cal/val (30,000..39,999), pair 4 -> test (40,000..49,999)
        if d.get("sweep_bytes") is not None:
            sw_info = verify_willow_sweep_bits(d["sweep_bytes"], n_shots=int(dets.shape[0]), n_data_qubits=9)
            print(f"  Verified sweep_bits.b8: {sw_info}", flush=True)
        x_tr, y_tr = x_all[:30000], obs[:30000]
        x_cal, y_cal, bm_cal = x_all[30000:40000], obs[30000:40000], bm_all[30000:40000]
        x_te, y_te, bm_te = x_all[40000:50000], obs[40000:50000], bm_all[40000:50000]

        f_ex = ExactDEMFilter(layout, m_ex)
        f_pw = ExactDEMFilter(layout, m_pw)
        f_dc = ExactDEMFilter(layout, m_dc)
        mw_te = pymatching.Matching.from_detector_error_model(dem_rl).decode_batch(dets[40000:50000])[:, 0]

        p_ex_te = f_ex.predict_final_posterior(bm_te)
        p_pw_te = f_pw.predict_final_posterior(bm_te)
        p_dc_te = f_dc.predict_final_posterior(bm_te)

        # Exact mid-circuit beliefs at t* = 5 on real physical Willow hardware shots!
        b_cal = f_ex.extract_round_beliefs(bm_cal, [t_star])[t_star]
        b_te = f_ex.extract_round_beliefs(bm_te, [t_star])[t_star]
        b_pw_cal = f_pw.extract_round_beliefs(bm_cal, [t_star])[t_star]
        b_pw_te = f_pw.extract_round_beliefs(bm_te, [t_star])[t_star]

        # Build 64 active suffix templates from calibration hardware shots (pair 3)
        act_c_suf = np.where(np.any(bm_cal[:, t_star + 1 :] != 0, axis=1))[0]
        suf_templates = bm_cal[act_c_suf[:64], t_star + 1 :]
        alpha_ex = f_ex.backward_suffix_likelihoods(suf_templates, t_star=t_star)
        alpha_pw = f_pw.backward_suffix_likelihoods(suf_templates, t_star=t_star)
        sum_cal = summarize_belief_slice(b_cal, alpha_panel=alpha_ex)
        sum_te = summarize_belief_slice(b_te, alpha_panel=alpha_ex)
        for _s in (sum_cal, sum_te):
            cm = np.clip(_s["carry_marginals"].astype(np.float64), 1e-4, 1.0 - 1e-4)
            _s["logit_eta"] = np.clip(np.log(cm / (1.0 - cm)), -8.0, 8.0).astype(np.float32)
        f_cal = sum_cal["future_log_odds"]
        f_te = sum_te["future_log_odds"]
        _, f_pw_cal = ExactDEMFilter.future_panel_log_odds(b_pw_cal.astype(np.float64), alpha_pw, clip_val=8.0)
        _, f_pw_te = ExactDEMFilter.future_panel_log_odds(b_pw_te.astype(np.float64), alpha_pw, clip_val=8.0)

        act_cal = np.any(bm_cal[:, : t_star + 1] != 0, axis=1)
        act_te = np.any(bm_te[:, : t_star + 1] != 0, axis=1)

        # f_5^{perp lambda}: top-8 PCs of lambda_5-regressed residual
        lam_to_f = StandardizedRidgeProbe().fit(sum_cal["lambda_logical"][act_cal][:, None], f_cal[act_cal])
        res_c_all = f_cal - lam_to_f.predict(sum_cal["lambda_logical"][:, None])
        res_t_all = f_te - lam_to_f.predict(sum_te["lambda_logical"][:, None])
        rc_mu = res_c_all[act_cal].mean(axis=0)
        _, _, vt_fp = np.linalg.svd(res_c_all[act_cal] - rc_mu, full_matrices=False)
        fp_cal = (res_c_all - rc_mu) @ vt_fp[:8].T
        fp_te = (res_t_all - rc_mu) @ vt_fp[:8].T

        # Fit 16-dim Hellinger PCA strictly on active calibration hardware shots (pair 3)
        sb_cal = sum_cal["hellinger"]
        sb_te = sum_te["hellinger"]
        live_cols = np.var(sb_cal[act_cal], axis=0) > 1e-12
        k_hpca = min(16, int(np.sum(live_cols)), int(np.sum(act_cal)) - 1)
        pca_h = PCA(n_components=k_hpca, random_state=0).fit(sb_cal[act_cal][:, live_cols])
        hell_cal = pca_h.transform(sb_cal[:, live_cols]).astype(np.float32)
        hell_te = pca_h.transform(sb_te[:, live_cols]).astype(np.float32)

        # Analytical reference linear readouts & RawHist baselines on real Willow pair 3 -> pair 4
        raw_c = x_cal[act_cal, : t_star + 1].reshape(int(np.sum(act_cal)), -1)
        raw_t = x_te[act_te, : t_star + 1].reshape(int(np.sum(act_te)), -1)
        anal_refs = {
            "exact_hellinger_to_f5_linear_r2": float(uniform_r2_summary(f_te[act_te], StandardizedRidgeProbe().fit(sb_cal[act_cal], f_cal[act_cal]).predict(sb_te[act_te]))["mean_r2"]),
            "exact_f5_to_hellinger16_linear_r2": float(uniform_r2_summary(hell_te[act_te], StandardizedRidgeProbe().fit(f_cal[act_cal], hell_cal[act_cal]).predict(f_te[act_te]))["mean_r2"]),
            "exact_f5_to_logit_eta_linear_r2": float(uniform_r2_summary(sum_te["logit_eta"][act_te], StandardizedRidgeProbe().fit(f_cal[act_cal], sum_cal["logit_eta"][act_cal]).predict(f_te[act_te]))["mean_r2"]),
            "rawhist_to_f5_ridge_r2": float(uniform_r2_summary(f_te[act_te], StandardizedRidgeProbe().fit(raw_c, f_cal[act_cal]).predict(raw_t))["mean_r2"]),
            "rawhist_to_f5_mlp_r2": float(uniform_r2_summary(f_te[act_te], fit_and_predict_mlp_probe(raw_c, f_cal[act_cal], raw_t, seed=11))["mean_r2"]),
            "rawhist_to_logit_eta_mlp_r2": float(uniform_r2_summary(sum_te["logit_eta"][act_te], fit_and_predict_mlp_probe(raw_c, sum_cal["logit_eta"][act_cal], raw_t, seed=12))["mean_r2"]),
        }

        hw_baselines = {
            "n_test_hw": len(y_te),
            "ler_exact_dem": float(np.mean((p_ex_te >= 0.5).astype(np.uint8) != y_te)),
            "ler_libra_rl": float(np.mean(gpreds["libra_rl"][40000:50000] != y_te)),
            "ler_harmony_rl": float(np.mean(gpreds["harmony_rl"][40000:50000] != y_te)),
            "ler_cm_rl": float(np.mean(gpreds["cm_rl"][40000:50000] != y_te)),
            "ler_cm_si1000": float(np.mean(gpreds["cm_si1000"][40000:50000] != y_te)),
            "ler_pairwise_bayes": float(np.mean((p_pw_te >= 0.5).astype(np.uint8) != y_te)),
            "ler_stim_decomp_bayes": float(np.mean((p_dc_te >= 0.5).astype(np.uint8) != y_te)),
            "ler_mwpm_std": float(np.mean(mw_te != y_te)),
        }
        print(f"  [W2 held-out pair 4] Baselines: {hw_baselines}")

        conditions = [
            ("gru_1bit", "gru", 0.0, False, 3.0e-3),
            ("gru_aux", "gru", 0.5, False, 3.0e-3),
            ("gated_ltf_1bit", "gated_ltf", 0.0, False, 2.0e-3),
            ("gated_ltf_aux", "gated_ltf", 0.5, False, 2.0e-3),
            ("gru_graphlike_ref", "gru", 0.0, True, 3.0e-3),
        ]
        if args.smoke:
            conditions = [conditions[0], conditions[1], conditions[4]]
        elif args.conditions is not None:
            wanted_c = set(args.conditions)
            conditions = [c for c in conditions if c[0] in wanted_c]

        in_dim = 2 * layout.max_spatial_slots + 2
        cond_results: dict[str, list[dict[str, object]]] = {}
        if args.resume and out_file.exists():
            prev_payload = json.loads(out_file.read_text())
            cond_results = prev_payload.get("conditions", {})
            print(f"  [Resume] Loaded existing conditions from {out_file}: {list(cond_results.keys())}", flush=True)

        for cname, arch, aw, is_gl, lrv in conditions:
            cond_results.setdefault(cname, [])
            done_seeds = {int(r["seed"]) for r in cond_results[cname]}
            for sd in seeds:
                if sd in done_seeds:
                    print(f"    [Skip] {cname:18s} s={sd} already saved.", flush=True)
                    continue
                print(f"  [Start] {cname:18s} s={sd} ...", flush=True)
                torch.manual_seed(sd)
                mdl: nn.Module = (
                    WillowAuxGRU(in_dim, layout.max_spatial_slots, d_model=128)
                    if arch == "gru"
                    else WillowGatedLTF(layout.max_spatial_slots, d_tok=48, n_heads=4, k_loops=3)
                )
                n_par = sum(p.numel() for p in mdl.parameters())
                sample_dem = dem_gl if is_gl else dem_rl
                pre_info = _train_dem_pretrain(mdl, sample_dem, layout, x_cal, y_cal, sd, n_steps_pre, batch_sz, lrv, aw, dev)

                # Stage A: Zero-Shot Sim-to-Real on held-out Willow pair 4!
                zs_eval = _evaluate_willow_model(
                    mdl, x_cal, x_te, y_te, bm_te, b_cal, b_te, sum_cal, sum_te, f_cal, f_te,
                    f_pw_cal, f_pw_te, fp_cal, fp_te, hell_cal, hell_te, act_cal, act_te,
                    p_ex_te, p_pw_te, f_ex, t_star, sd, dev, run_causal=True,
                )

                # Stage B: Disjoint-Word Real-Hardware Fine-Tuning (skip for Graphlike-DEM pairwise ref!)
                ft_info: dict[str, float] = {}
                ft_eval: dict[str, object] | None = None
                if not is_gl:
                    ft_info = _finetune_real_hardware(mdl, x_tr, y_tr, x_cal, y_cal, layout.max_spatial_slots, sd, aw, dev, epochs=ft_epochs)
                    ft_eval = _evaluate_willow_model(
                        mdl, x_cal, x_te, y_te, bm_te, b_cal, b_te, sum_cal, sum_te, f_cal, f_te,
                        f_pw_cal, f_pw_te, fp_cal, fp_te, hell_cal, hell_te, act_cal, act_te,
                        p_ex_te, p_pw_te, f_ex, t_star, sd + 1000, dev, run_causal=True,
                    )

                rec = {
                    "seed": sd,
                    "n_params": n_par,
                    "pretrain": pre_info,
                    "zero_shot_hw": zs_eval,
                    "finetune": ft_info,
                    "finetuned_hw": ft_eval,
                }
                cond_results[cname].append(rec)
                ft_ler_s = f" FT_LER={ft_eval['ler_test_hw']:.4f}" if ft_eval is not None else ""
                print(
                    f"    {cname:18s} s={sd}: ZS_LER={zs_eval['ler_test_hw']:.4f}{ft_ler_s}"
                    f" f5={zs_eval['probing_active']['f5_ridge_r2']:.3f}"
                    f" eta={zs_eval['probing_active']['logit_eta_ridge_r2']:.3f}"
                    f" hyp={zs_eval['hyperedge_disagree_agreement']:.3f}"
                    f" triad={zs_eval['triads_hw']['neural_ratio']:.2f}/{zs_eval['triads_hw']['exact_ratio']:.1f}x",
                    flush=True,
                )
                patch_payload = {
                    "patch": patch_rel,
                    "t_star": t_star,
                    "wall_seconds": time.perf_counter() - t_p,
                    "hw_baselines_pair4": hw_baselines,
                    "analytical_and_raw_refs_hw": anal_refs,
                    "conditions": cond_results,
                }
                out_file.write_text(json.dumps(_clean_nonfinite(patch_payload), indent=2, allow_nan=False))
                del mdl
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        print(f"Saved {out_file}", flush=True)


if __name__ == "__main__":
    main()
