"""Gate-4C Main-Track Upgrade Suite (un-anchored Opus 5.5 Max + Carbon High syntheses).

Preserves 100% of locked results/kill_test/ and results/main/ untouched and writes new
main-track experiments and exact analytical ceilings to results/upgrades/:
  U1. Exact-Oracle representation ceilings, f_t variance spectrum, lambda-orthogonalized
      spatial-interaction residual f_t^{perp}, 3-rung hyperedge split (ExactBayes vs.
      PairwiseBayes [only >=3-det split] vs. StimDecompBayes), uncorrupted repetition MWPM
      (decompose_errors=False), 2-layer MLP prefix-hash controls, and 2,000-rep hierarchical
      (seed x shot) bootstrap CIs.
  U2. Controlled Supervision x Architecture factorial (6,000 steps x batch 1,024 = 6.144M shots):
        {GRU (D=128, 102.9K), Gated Looped-TF (d_tok=48, 41.0K), Additive Looped-TF (d_tok=48, 27.0K)}
        x {Delayed 1-Bit Logical BCE Only, + Auxiliary Next-Detector BCE (0.5)}
      plus two reference decoders (Pairwise-DEM-Trained GRU & exploratory MWPM-Imitating GRU), probing
      both Linear Ridge and 2-Layer MLP across lambda_4, f_4, f_4^{perp}, logit(eta_4), and
      joint Hellinger PCs sqrt(b_4), plus partial R^2(Delta f_4 | f_4^{Pairwise}).
  U3. De-confounded Causal Steering:
      (a) Exact-same-suffix Triad swaps (A, B_eq, B_cf) with <= max(8%, 0.08) distance caliper
          and ExactBayes reference log-odds shift ratio on each model's own triads.
      (b) General vs. lambda_4-Matched (|lambda_A - lambda_B| <= 0.25) carry-over
          counterfactual disagreement steering across ranks r in {1, 2, 4, 9, 16}, comparing
          1D-lambda LEACE, joint LEACE, Distributed Alignment Search (DAS, Geiger et al. 2024),
          unsupervised Top-r PCA, Naive Euclidean ridge rows, and Cov-Matched Random (p95, 20 draws).
  U4. Beyond d=3 Uniform Depolarizing Noise:
      (a) SI1000-inspired asymmetric noise (p=0.003) on d=3, R=8
          (50:1 measurement-to-idle noise ratio) with exact 512-state Bayes filtering.
      (b) 7,000-step d=5, R=8 repetition code against uncorrupted native-graph MWPM.
      (c) Rotated d=5, R=8, p=0.008 surface code (25 data qubits, 24 stabilizers/round),
          testing 7,000-step GRU (D=192) and Aux-Gated Looped-TF against MWPM-Std and MWPM-Corr
          and probing/steering mid-circuit states against correlated-matching suffix log-odds.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import time
from pathlib import Path

import numpy as np
import pymatching
import stim
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn

from belief_decoders.circuits import (
    CircuitSpec,
    DetectorLayout,
    align_detectors_to_inputs,
    build_circuit,
    extract_layout,
    sample_batch,
)
from belief_decoders.exact_bayes import (
    ExactDEMFilter,
    MechanismRecord,
    MWPMBaseline,
    summarize_belief_slice,
)
from belief_decoders.interventions import (
    compute_pca_projector,
    exact_counterfactual_posterior,
    fit_leace_oblique_projector,
    sample_variance_matched_random_projector,
)
from belief_decoders.probes import (
    StandardizedRidgeProbe,
    compute_strata_masks,
    fit_hellinger_pca,
    prefix_hash_control_targets,
    uniform_r2_summary,
)
from belief_decoders.train import select_fast_device

# ---------------------------------------------------------------------------
# 1. Circuit & Exact 3-Rung DEM Builders (Exact vs Pairwise-Only vs StimDecomp)
# ---------------------------------------------------------------------------


def build_si1000_inspired_surface_circuit(distance: int, rounds: int, p: float) -> stim.Circuit:
    """Asymmetric superconducting circuit noise (meas=5p, reset=2p, 2Q/Clifford=p, idle=0.1p)."""
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=0.1 * p,
        before_measure_flip_probability=5.0 * p,
        after_reset_flip_probability=2.0 * p,
    )


def parse_three_rung_mechanisms(
    circuit: stim.Circuit,
) -> tuple[list[MechanismRecord], list[MechanismRecord], list[MechanismRecord], stim.DetectorErrorModel]:
    """Return:
    - exact_mechs: undecomposed DEM mechanisms
    - pairwise_mechs: keeps all <=2-detector mechanisms intact and splits ONLY >=3-detector hyperedges
    - stim_decomp_mechs: splits all `^` components in Stim's decompose_errors=True (including 2-det boundary splits)
    - pure_pairwise_dem: Stim DetectorErrorModel of independent pairwise_mechs for fast C++ sampling
    """
    dem_exact = circuit.detector_error_model(
        decompose_errors=False,
        approximate_disjoint_errors=True,
    ).flattened()
    exact_mechs: list[MechanismRecord] = []
    for inst in dem_exact:
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        dets: set[int] = set()
        l_flip = 0
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets.symmetric_difference_update((t.val,))
            elif t.is_logical_observable_id():
                l_flip ^= 1
        exact_mechs.append(MechanismRecord(prob=p, detectors=tuple(sorted(dets)), logical_flip=l_flip))

    dem_decomp = circuit.detector_error_model(
        decompose_errors=True,
        approximate_disjoint_errors=True,
    ).flattened()
    pairwise_mechs: list[MechanismRecord] = []
    stim_decomp_mechs: list[MechanismRecord] = []
    pure_pairwise_lines: list[str] = []

    for inst in dem_decomp:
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
                cur_d = set()
                cur_l = 0
            elif t.is_relative_detector_id():
                cur_d.symmetric_difference_update((t.val,))
                full_d.symmetric_difference_update((t.val,))
            elif t.is_logical_observable_id():
                cur_l ^= 1
                full_l ^= 1
        if cur_d or cur_l:
            comps.append((tuple(sorted(cur_d)), cur_l))

        for cd, cl in comps:
            stim_decomp_mechs.append(MechanismRecord(prob=p, detectors=cd, logical_flip=cl))

        if len(full_d) <= 2:
            rec = MechanismRecord(prob=p, detectors=tuple(sorted(full_d)), logical_flip=full_l)
            pairwise_mechs.append(rec)
            toks = [f"D{d}" for d in rec.detectors] + (["L0"] if rec.logical_flip else [])
            if toks:
                pure_pairwise_lines.append(f"error({p:.12g}) {' '.join(toks)}")
        else:
            for cd, cl in comps:
                pairwise_mechs.append(MechanismRecord(prob=p, detectors=cd, logical_flip=cl))
                toks = [f"D{d}" for d in cd] + (["L0"] if cl else [])
                if toks:
                    pure_pairwise_lines.append(f"error({p:.12g}) {' '.join(toks)}")

    # Ensure all detector indices exist in pure_pairwise_dem
    for d_id in range(circuit.num_detectors):
        pure_pairwise_lines.append(f"detector D{d_id}")
    pure_pairwise_lines.append("logical_observable L0")
    pure_pairwise_dem = stim.DetectorErrorModel("\n".join(pure_pairwise_lines))
    return exact_mechs, pairwise_mechs, stim_decomp_mechs, pure_pairwise_dem


def decode_uncorrupted_mwpm(circuit: stim.Circuit, raw_dets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use native undecomposed DEM when already graphlike (max_dets <= 2), avoiding boundary split corruption."""
    dem_raw = circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True).flattened()
    max_d = 0
    for inst in dem_raw:
        if inst.type == "error":
            nd = sum(1 for t in inst.targets_copy() if t.is_relative_detector_id())
            max_d = max(max_d, nd)
    if max_d <= 2:
        m_std = pymatching.Matching.from_detector_error_model(dem_raw, enable_correlations=False)
        m_cor = pymatching.Matching.from_detector_error_model(dem_raw, enable_correlations=True)
    else:
        dem_g = circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
        m_std = pymatching.Matching.from_detector_error_model(dem_g, enable_correlations=False)
        m_cor = pymatching.Matching.from_detector_error_model(dem_g, enable_correlations=True)
    return (
        m_std.decode_batch(raw_dets)[:, 0].astype(np.uint8),
        m_cor.decode_batch(raw_dets, enable_correlations=True)[:, 0].astype(np.uint8),
    )


# ---------------------------------------------------------------------------
# 2. Controlled Factorial Models + Fast Device MLP Probe + DAS Subspace Fit
# ---------------------------------------------------------------------------


class SharedBlock(nn.Module):
    def __init__(self, d_tok: int, n_heads: int, mlp_ratio: int = 3) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_tok)
        self.attn = nn.MultiheadAttention(d_tok, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_tok)
        self.ffn = nn.Sequential(
            nn.Linear(d_tok, d_tok * mlp_ratio),
            nn.GELU(),
            nn.Linear(d_tok * mlp_ratio, d_tok),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        normed = self.ln1(tokens)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        tokens = tokens + attn_out
        return tokens + self.ffn(self.ln2(tokens))


class AuxGRUDecoder(nn.Module):
    """1-layer GRU with optional AlphaQubit-style auxiliary next-slice detector prediction head."""

    arch_name = "gru_ctrl"
    is_markov_bottleneck = True

    def __init__(self, input_dim: int, m_max: int, d_model: int = 128) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.m_max = m_max
        self.d_model = d_model
        self.state_dim = d_model
        self.in_proj = nn.Linear(input_dim, d_model)
        self.gru_cell = nn.GRUCell(d_model, d_model)
        self.aux_next_det = nn.Linear(d_model, m_max)
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward_with_states_and_aux(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        b_sz, t_len, _ = x.shape
        h = torch.zeros((b_sz, self.d_model), dtype=x.dtype, device=x.device)
        states: list[torch.Tensor] = []
        proj = F.gelu(self.in_proj(x))
        for t in range(t_len):
            h = self.gru_cell(proj[:, t, :], h)
            states.append(h)
        stacked = torch.stack(states, dim=1)  # (B, T, D)
        aux_logits = self.aux_next_det(stacked[:, :-1, :])  # (B, T-1, m_max) predicting slice t+1
        logits = self.head(self.head_norm(h)).squeeze(-1)
        return logits, states, aux_logits

    def forward_with_states(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        logits, states, _ = self.forward_with_states_and_aux(x)
        return logits, states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_with_states_and_aux(x)
        return logits

    def forward_from_state(self, state_t_star: torch.Tensor, x_suffix: torch.Tensor) -> torch.Tensor:
        h = state_t_star
        proj = F.gelu(self.in_proj(x_suffix))
        for r in range(x_suffix.shape[1]):
            h = self.gru_cell(proj[:, r, :], h)
        return self.head(self.head_norm(h)).squeeze(-1)


class ControlledLoopedTransformer(nn.Module):
    """Strictly controlled single-factor Looped Transformer:
    Identical orthogonal slot embeddings, identical syndrome+logical projections, identical K=3
    shared Pre-LN spatial attention block, identical full-slot readout, and optional auxiliary
    next-slice stabilizer head. `gating_mode` toggles ONLY the inter-round state update:
      - 'gru': multiplicative per-slot GRUCell(work, prev_tokens)
      - 'additive': AlphaQubit-style 0.7071 * (prev_tokens + work) without multiplicative reset gate
    """

    arch_name = "ctrl_looped_tf"
    is_markov_bottleneck = True

    def __init__(
        self,
        m_max: int,
        d_tok: int = 48,
        n_heads: int = 4,
        k_loops: int = 3,
        gating_mode: str = "gru",
    ) -> None:
        super().__init__()
        if gating_mode not in ("gru", "additive"):
            raise ValueError(f"Unknown gating_mode: {gating_mode}")
        self.m_max = m_max
        self.num_tokens = m_max + 1
        self.d_tok = d_tok
        self.k_loops = k_loops
        self.gating_mode = gating_mode
        self.state_dim = self.num_tokens * d_tok

        slot_init = torch.empty(self.num_tokens, d_tok)
        nn.init.orthogonal_(slot_init)
        self.slot_embed = nn.Parameter(slot_init.unsqueeze(0) * 0.25)

        self.slot_in_proj = nn.Linear(4, d_tok)
        self.logical_in_proj = nn.Linear(2 + m_max, d_tok)
        self.loop_step_embed = nn.Embedding(16, d_tok)
        self.shared_block = SharedBlock(d_tok=d_tok, n_heads=n_heads, mlp_ratio=3)

        if gating_mode == "gru":
            self.slot_gru: nn.GRUCell | None = nn.GRUCell(d_tok, d_tok)
            self.add_norm: nn.LayerNorm | None = None
        else:
            self.slot_gru = None
            self.add_norm = nn.LayerNorm(d_tok)

        self.aux_next_det = nn.Linear(d_tok, 1)
        self.head_norm = nn.LayerNorm(self.state_dim)
        self.head = nn.Linear(self.state_dim, 1)

    def _step_slice(self, prev_tokens: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        b_sz = x_t.shape[0]
        d_bits = x_t[:, : self.m_max]
        v_mask = x_t[:, self.m_max : 2 * self.m_max]
        flags = x_t[:, 2 * self.m_max :]

        flags_exp = flags[:, None, :].expand(b_sz, self.m_max, 2)
        slot_feats = torch.cat([d_bits.unsqueeze(-1), v_mask.unsqueeze(-1), flags_exp], dim=-1)
        slot_inp = F.gelu(self.slot_in_proj(slot_feats))
        log_inp = F.gelu(self.logical_in_proj(torch.cat([d_bits, flags], dim=-1))).unsqueeze(1)
        inp = torch.cat([slot_inp, log_inp], dim=1) + self.slot_embed

        work = prev_tokens + inp
        for k in range(self.k_loops):
            step_emb = self.loop_step_embed.weight[min(k, 15)].view(1, 1, self.d_tok)
            work = self.shared_block(work + step_emb)

        if self.slot_gru is not None:
            nxt = self.slot_gru(
                work.reshape(b_sz * self.num_tokens, self.d_tok),
                prev_tokens.reshape(b_sz * self.num_tokens, self.d_tok),
            ).reshape(b_sz, self.num_tokens, self.d_tok)
        else:
            assert self.add_norm is not None
            nxt = self.add_norm(0.70710678 * (prev_tokens + work))
        return nxt

    def _readout(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(self.head_norm(tokens.reshape(tokens.shape[0], self.state_dim))).squeeze(-1)

    def forward_with_states_and_aux(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        b_sz, t_len, _ = x.shape
        tokens = torch.zeros((b_sz, self.num_tokens, self.d_tok), dtype=x.dtype, device=x.device)
        states: list[torch.Tensor] = []
        spatial_seq: list[torch.Tensor] = []
        for t in range(t_len):
            tokens = self._step_slice(tokens, x[:, t, :])
            states.append(tokens.reshape(b_sz, self.state_dim))
            if t < t_len - 1:
                spatial_seq.append(tokens[:, : self.m_max, :])
        aux_logits = self.aux_next_det(torch.stack(spatial_seq, dim=1)).squeeze(-1)  # (B, T-1, m_max)
        return self._readout(tokens), states, aux_logits

    def forward_with_states(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        logits, states, _ = self.forward_with_states_and_aux(x)
        return logits, states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_with_states_and_aux(x)
        return logits

    def forward_from_state(self, state_t_star: torch.Tensor, x_suffix: torch.Tensor) -> torch.Tensor:
        b_sz = state_t_star.shape[0]
        tokens = state_t_star.reshape(b_sz, self.num_tokens, self.d_tok)
        for r in range(x_suffix.shape[1]):
            tokens = self._step_slice(tokens, x_suffix[:, r, :])
        return self._readout(tokens)


def train_controlled_decoder(
    model: nn.Module,
    circuit: stim.Circuit,
    layout: DetectorLayout,
    val_x: np.ndarray,
    val_y: np.ndarray,
    train_seed: int,
    num_steps: int = 6000,
    batch_size: int = 1024,
    lr: float = 1.5e-3,
    aux_next_det_weight: float = 0.0,
    sample_mode: str = "exact_circuit",  # "exact_circuit" | "graphlike_dem" | "imitate_mwpm"
    graphlike_dem: stim.DetectorErrorModel | None = None,
    mwpm_teacher: MWPMBaseline | None = None,
    eval_every: int = 500,
) -> dict[str, object]:
    """Train decoder to convergence with optional AlphaQubit auxiliary next-stabilizer loss or reference teacher."""
    torch.manual_seed(int(train_seed))
    np.random.seed(int(train_seed) % (2**31 - 1))
    device = select_fast_device(model, val_x)
    model.to(device)

    m_max = layout.max_spatial_slots
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=num_steps,
        pct_start=0.08,
        anneal_strategy="cos",
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val_bce = float("inf")
    best_val_ler = 1.0
    best_step = 0
    val_curve: list[dict[str, float]] = []
    t0 = time.perf_counter()

    dem_sampler = None
    if sample_mode == "graphlike_dem":
        assert graphlike_dem is not None
        dem_sampler = graphlike_dem.compile_sampler(seed=int(train_seed) * 97 + 13)

    for step in range(1, num_steps + 1):
        model.train()
        step_seed = int(train_seed) * 100_000 + step
        if sample_mode == "graphlike_dem":
            assert dem_sampler is not None
            raw_d, raw_obs, _ = dem_sampler.sample(shots=batch_size)
            raw_u8 = raw_d.astype(np.uint8)
            yb = raw_obs[:, 0].astype(np.float32)
            xb, _ = align_detectors_to_inputs(raw_u8, layout)
        else:
            raw_u8, yb, xb, _ = sample_batch(circuit, layout, batch_size, seed=step_seed)
            if sample_mode == "imitate_mwpm":
                assert mwpm_teacher is not None
                yb = mwpm_teacher.decode_std(raw_u8).astype(np.float32)

        xt = torch.from_numpy(xb).to(device)
        yt = torch.from_numpy(yb).to(device)

        optimizer.zero_grad(set_to_none=True)
        logits, _, aux_logits = model.forward_with_states_and_aux(xt)
        loss = F.binary_cross_entropy_with_logits(logits, yt)

        if aux_next_det_weight > 0.0:
            next_d = xt[:, 1:, :m_max]
            next_valid = xt[:, 1:, m_max : 2 * m_max]
            aux_bce = F.binary_cross_entropy_with_logits(aux_logits, next_d, reduction="none")
            aux_loss = (aux_bce * next_valid).sum() / torch.clamp(next_valid.sum(), min=1.0)
            loss = loss + aux_next_det_weight * aux_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % eval_every == 0 or step == num_steps:
            model.eval()
            val_logits_list = []
            with torch.no_grad():
                for s in range(0, val_x.shape[0], 2048):
                    val_logits_list.append(model(torch.from_numpy(val_x[s : s + 2048]).to(device)).cpu().numpy())
            vl = np.concatenate(val_logits_list).astype(np.float64)
            vp = 1.0 / (1.0 + np.exp(-np.clip(vl, -30.0, 30.0)))
            eps = 1e-12
            vbce = float(-np.mean(val_y * np.log(vp + eps) + (1.0 - val_y) * np.log(1.0 - vp + eps)))
            vler = float(np.mean((vl >= 0.0).astype(np.float32) != val_y))
            val_curve.append({"step": step, "val_bce": vbce, "val_ler": vler})
            if vbce < best_val_bce:
                best_val_bce = vbce
                best_val_ler = vler
                best_step = step
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    # Measure late-stage convergence plateau: improvement from 75% step to 100% step
    q75_idx = max(0, int(0.75 * len(val_curve)) - 1)
    late_bce_drop = float(val_curve[q75_idx]["val_bce"] - best_val_bce) if val_curve else 0.0
    return {
        "best_val_bce": best_val_bce,
        "best_val_ler": best_val_ler,
        "best_step": best_step,
        "total_steps": num_steps,
        "shots_seen": num_steps * batch_size,
        "late_quarter_bce_drop": late_bce_drop,
        "wall_seconds": time.perf_counter() - t0,
        "device_used": str(device),
        "val_curve": val_curve,
    }


def fast_device_mlp_probe(
    x_cal: np.ndarray,
    y_cal: np.ndarray,
    x_test: np.ndarray,
    device: torch.device,
    seed: int = 0,
    hidden_dim: int = 256,
    max_epochs: int = 28,
    batch_size: int = 1024,
) -> np.ndarray:
    """Fast GPU/MPS-accelerated 2-layer MLP probe with early stopping."""
    torch.manual_seed(int(seed))
    yc = y_cal.astype(np.float32)
    is_1d = yc.ndim == 1
    if is_1d:
        yc = yc[:, None]

    scaler = StandardScaler()
    xc = scaler.fit_transform(x_cal.astype(np.float64)).astype(np.float32)
    xt = scaler.transform(x_test.astype(np.float64)).astype(np.float32)

    ym = np.mean(yc, axis=0, keepdims=True)
    ys = np.maximum(np.std(yc, axis=0, keepdims=True), 1e-5)
    ycn = (yc - ym) / ys

    n = xc.shape[0]
    ntr = int(0.85 * n)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    tr_i, va_i = perm[:ntr], perm[ntr:]

    net = nn.Sequential(
        nn.Linear(xc.shape[1], hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, yc.shape[1]),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2.5e-3, weight_decay=1e-3)

    x_tr = torch.from_numpy(xc[tr_i]).to(device)
    y_tr = torch.from_numpy(ycn[tr_i]).to(device)
    x_va = torch.from_numpy(xc[va_i]).to(device)
    y_va = torch.from_numpy(ycn[va_i]).to(device)

    best_va = float("inf")
    best_w = copy.deepcopy(net.state_dict())
    stale = 0
    for _ in range(max_epochs):
        net.train()
        order = torch.randperm(ntr, device=device)
        for s in range(0, ntr, batch_size):
            b = order[s : s + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(net(x_tr[b]), y_tr[b])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            va = float(F.mse_loss(net(x_va), y_va).item())
        if va < best_va - 1e-5:
            best_va = va
            best_w = copy.deepcopy(net.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= 5:
                break

    net.load_state_dict(best_w)
    net.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, xt.shape[0], 4096):
            preds.append(net(torch.from_numpy(xt[s : s + 4096]).to(device)).cpu().numpy())
    out = np.concatenate(preds, axis=0) * ys + ym
    return out[:, 0] if is_1d else out


class OrthogonalDASProjector(nn.Module):
    """Distributed Alignment Search (Geiger et al., 2024) orthogonal rank-r causal subspace."""

    def __init__(self, d_dim: int, rank: int) -> None:
        super().__init__()
        self.d_dim = d_dim
        self.rank = rank
        raw = torch.empty(d_dim, d_dim)
        nn.init.orthogonal_(raw)
        self.raw_mat = nn.Parameter(raw)

    def projector(self) -> torch.Tensor:
        q, _ = torch.linalg.qr(self.raw_mat)
        qr = q[:, : self.rank]
        return qr @ qr.T


def fit_das_projector(
    model: nn.Module,
    sa_cal: np.ndarray,
    sb_cal: np.ndarray,
    xsuf_cal: np.ndarray,
    pcf_cal: np.ndarray,
    rank: int,
    device: torch.device,
    steps: int = 120,
    batch_size: int = 256,
    seed: int = 0,
) -> np.ndarray:
    """Train rank-r DAS orthogonal subspace on held-out calibration counterfactual pairs."""
    torch.manual_seed(int(seed))
    d_dim = sa_cal.shape[1]
    das = OrthogonalDASProjector(d_dim, rank).to(device)
    opt = torch.optim.Adam(das.parameters(), lr=1.5e-2)

    sa_t = torch.from_numpy(sa_cal.astype(np.float32)).to(device)
    sb_t = torch.from_numpy(sb_cal.astype(np.float32)).to(device)
    xs_t = torch.from_numpy(xsuf_cal.astype(np.float32)).to(device)
    tg_t = torch.from_numpy(pcf_cal.astype(np.float32)).to(device)
    n = sa_t.shape[0]

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    for _ in range(steps):
        idx = torch.randint(0, n, (min(batch_size, n),), device=device)
        opt.zero_grad(set_to_none=True)
        proj = das.projector()
        s_patch = sa_t[idx] + (sb_t[idx] - sa_t[idx]) @ proj
        logits = model.forward_from_state(s_patch, xs_t[idx])
        loss = F.binary_cross_entropy_with_logits(logits, tg_t[idx])
        loss.backward()
        opt.step()

    for p in model.parameters():
        p.requires_grad_(True)

    with torch.no_grad():
        return das.projector().detach().cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# 3. De-Confounded Causal Pairs: Exact-Same-Suffix Triads & Lambda-Matched Pairs
# ---------------------------------------------------------------------------


def run_same_suffix_triad_test(
    model: nn.Module,
    x_pool: np.ndarray,
    bitmasks_pool: np.ndarray,
    states_pool: np.ndarray,
    belief_pool: np.ndarray,
    f_pool: np.ndarray,
    dem_filter: ExactDEMFilter,
    t_star: int,
    device: torch.device,
    max_triads: int = 400,
    seed: int = 7701,
) -> dict[str, float]:
    """Pair each recipient A simultaneously with BOTH one belief-equivalent donor B_eq AND
    one belief-contrast donor B_cf on the EXACT SAME suffix d_{t*+1:R}^{(A)}, matched within
    <= 8% Euclidean state distance ||s_A - s_{B_eq}||_2 vs ||s_A - s_{B_cf}||_2, and report
    BOTH the neural logit shift ratio AND the ExactBayes log-odds shift ratio on the same triads!
    """
    rng = np.random.default_rng(int(seed))
    active = np.where(np.any(bitmasks_pool[:, : t_star + 1] != 0, axis=1))[0]
    rng.shuffle(active)

    n_act = len(active)
    rec_ids = active[: n_act // 3]
    don_eq_pool = active[n_act // 3 : 2 * (n_act // 3)]
    don_cf_pool = active[2 * (n_act // 3) :]

    prefix_keys = [tuple(row) for row in bitmasks_pool[:, : t_star + 1]]
    p_rec = np.clip(dem_filter.predict_final_posterior(bitmasks_pool[rec_ids]), 1e-6, 1.0 - 1e-6)
    y_rec = (p_rec >= 0.5).astype(np.int32)

    eq_sub = don_eq_pool[: min(2200, len(don_eq_pool))]
    cf_sub = don_cf_pool[: min(2200, len(don_cf_pool))]
    eq_used = np.zeros(len(eq_sub), dtype=bool)
    cf_used = np.zeros(len(cf_sub), dtype=bool)

    triads: list[tuple[int, int, int, float, float, float, float, int, int]] = []
    for r_pos, a_id in enumerate(rec_ids):
        if len(triads) >= max_triads:
            break
        if abs(p_rec[r_pos] - 0.5) <= 0.06:
            continue
        av_eq = np.where(~eq_used)[0]
        av_cf = np.where(~cf_used)[0]
        if len(av_eq) < 5 or len(av_cf) < 5:
            break

        eq_cands = eq_sub[av_eq]
        f_diff = np.max(np.abs(f_pool[eq_cands] - f_pool[a_id][None, :]), axis=1)
        close_eq = np.where(f_diff <= 0.35)[0]
        if len(close_eq) == 0:
            continue
        close_eq = close_eq[np.argsort(f_diff[close_eq])[:12]]
        chosen_eq_local = -1
        dist_eq = 0.0
        for ce in close_eq:
            cand_b = int(eq_cands[ce])
            if prefix_keys[cand_b] != prefix_keys[a_id]:
                chosen_eq_local = int(av_eq[ce])
                dist_eq = float(np.linalg.norm(states_pool[cand_b] - states_pool[a_id]))
                break
        if chosen_eq_local < 0 or dist_eq < 1e-4:
            continue
        b_eq = int(eq_sub[chosen_eq_local])

        # Now find a contrast donor B_cf for the EXACT SAME recipient A within <= 8% state distance!
        cf_cands = cf_sub[av_cf]
        dists_cf = np.linalg.norm(states_pool[cf_cands] - states_pool[a_id][None, :], axis=1)
        in_cal = np.where(np.abs(dists_cf - dist_eq) <= max(0.08 * dist_eq, 0.08))[0]
        if len(in_cal) == 0:
            continue
        in_cal = in_cal[np.argsort(np.abs(dists_cf[in_cal] - dist_eq))[:24]]
        cand_cf_ids = cf_cands[in_cal]
        rep_suf = np.repeat(bitmasks_pool[a_id : a_id + 1, t_star + 1 :], len(cand_cf_ids), axis=0)
        p_cf_vals = exact_counterfactual_posterior(belief_pool[cand_cf_ids], rep_suf, dem_filter, t_star)
        flips = np.where(((p_cf_vals >= 0.5).astype(np.int32) != y_rec[r_pos]) & (np.abs(p_cf_vals - 0.5) > 0.08))[0]
        chosen_cf_local = -1
        p_cf_pick = 0.5
        dist_cf = 0.0
        for fl in flips:
            cand_c = int(cand_cf_ids[fl])
            if prefix_keys[cand_c] != prefix_keys[a_id]:
                chosen_cf_local = int(av_cf[in_cal[fl]])
                p_cf_pick = float(p_cf_vals[fl])
                dist_cf = float(dists_cf[in_cal[fl]])
                break
        if chosen_cf_local < 0:
            continue

        b_cf = int(cf_sub[chosen_cf_local])
        p_eq_val = float(
            exact_counterfactual_posterior(
                belief_pool[b_eq : b_eq + 1],
                bitmasks_pool[a_id : a_id + 1, t_star + 1 :],
                dem_filter,
                t_star,
            )[0]
        )
        eq_used[chosen_eq_local] = True
        cf_used[chosen_cf_local] = True
        triads.append(
            (
                int(a_id),
                b_eq,
                b_cf,
                dist_eq,
                dist_cf,
                float(p_rec[r_pos]),
                p_eq_val,
                int(p_cf_pick >= 0.5),
                int(y_rec[r_pos]),
            )
        )
        # Store p_cf_pick separately below

    if len(triads) < 25:
        return {"n_triads": len(triads), "neural_ratio": float("nan"), "bayes_ratio": float("nan")}

    a_arr = np.array([t[0] for t in triads], dtype=np.int32)
    beq_arr = np.array([t[1] for t in triads], dtype=np.int32)
    bcf_arr = np.array([t[2] for t in triads], dtype=np.int32)

    p_orig_b = np.clip(dem_filter.predict_final_posterior(bitmasks_pool[a_arr]), 1e-4, 1.0 - 1e-4)
    p_eq_b = np.clip(
        exact_counterfactual_posterior(belief_pool[beq_arr], bitmasks_pool[a_arr, t_star + 1 :], dem_filter, t_star),
        1e-4,
        1.0 - 1e-4,
    )
    p_cf_b = np.clip(
        exact_counterfactual_posterior(belief_pool[bcf_arr], bitmasks_pool[a_arr, t_star + 1 :], dem_filter, t_star),
        1e-4,
        1.0 - 1e-4,
    )
    lo_orig = np.log(p_orig_b / (1.0 - p_orig_b))
    lo_eq = np.log(p_eq_b / (1.0 - p_eq_b))
    lo_cf = np.log(p_cf_b / (1.0 - p_cf_b))
    bayes_eq_shift = float(np.mean(np.abs(lo_eq - lo_orig)))
    bayes_cf_shift = float(np.mean(np.abs(lo_cf - lo_orig)))

    with torch.no_grad():
        xsuf = torch.from_numpy(x_pool[a_arr, t_star + 1 :, :]).to(device)
        la = model.forward_from_state(torch.from_numpy(states_pool[a_arr]).to(device), xsuf).cpu().numpy()
        leq = model.forward_from_state(torch.from_numpy(states_pool[beq_arr]).to(device), xsuf).cpu().numpy()
        lcf = model.forward_from_state(torch.from_numpy(states_pool[bcf_arr]).to(device), xsuf).cpu().numpy()

    n_eq_shift = float(np.mean(np.abs(leq - la)))
    n_cf_shift = float(np.mean(np.abs(lcf - la)))
    eq_agree = float(np.mean(((leq >= 0.0) == (p_eq_b >= 0.5)).astype(np.float64)))
    cf_agree = float(np.mean(((lcf >= 0.0) == (p_cf_b >= 0.5)).astype(np.float64)))

    return {
        "n_triads": len(triads),
        "mean_dist_eq": float(np.mean([t[3] for t in triads])),
        "mean_dist_cf": float(np.mean([t[4] for t in triads])),
        "neural_shift_eq": n_eq_shift,
        "neural_shift_cf": n_cf_shift,
        "neural_shift_ratio": float(n_cf_shift / max(n_eq_shift, 1e-8)),
        "exact_bayes_shift_eq_nats": bayes_eq_shift,
        "exact_bayes_shift_cf_nats": bayes_cf_shift,
        "exact_bayes_shift_ratio": float(bayes_cf_shift / max(bayes_eq_shift, 1e-8)),
        "neural_eq_agreement": eq_agree,
        "neural_cf_agreement": cf_agree,
    }


def build_lambda_matched_boundary_pairs(
    bitmasks_pool: np.ndarray,
    belief_pool: np.ndarray,
    lambda_pool: np.ndarray,
    dem_filter: ExactDEMFilter,
    t_star: int,
    lambda_tol: float = 0.25,
    max_pairs_per_dir: int = 400,
    seed: int = 8801,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct disjoint 50/50 balanced counterfactual disagreement pairs (A, B) where
    recipient A and donor B have NEARLY IDENTICAL mid-circuit scalar logical log-odds
    (|lambda_A - lambda_B| <= lambda_tol), so the counterfactual flip y_orig != y_cf arises
    PURELY from differing 8-stabilizer spatial carry-over beliefs pi_{t* -> t*+1}!
    """
    rng = np.random.default_rng(int(seed))
    active = np.where(np.any(bitmasks_pool[:, : t_star + 1] != 0, axis=1))[0]
    rng.shuffle(active)
    half = len(active) // 2
    rec_pool = active[:half]
    don_pool = active[half : 2 * half]

    p_rec = dem_filter.predict_final_posterior(bitmasks_pool[rec_pool])
    y_rec = (p_rec >= 0.5).astype(np.int32)

    don_sub = don_pool[: min(4500, len(don_pool))]
    don_used = np.zeros(len(don_sub), dtype=bool)
    lam_don = lambda_pool[don_sub]

    pairs_01: list[tuple[int, int, float]] = []
    pairs_10: list[tuple[int, int, float]] = []

    for r_i, a_id in enumerate(rec_pool):
        if len(pairs_01) >= max_pairs_per_dir and len(pairs_10) >= max_pairs_per_dir:
            break
        ya = int(y_rec[r_i])
        if ya == 0 and len(pairs_01) >= max_pairs_per_dir:
            continue
        if ya == 1 and len(pairs_10) >= max_pairs_per_dir:
            continue
        if abs(p_rec[r_i] - 0.5) <= 0.05:
            continue

        avail = np.where((~don_used) & (np.abs(lam_don - lambda_pool[a_id]) <= lambda_tol))[0]
        if len(avail) == 0:
            continue
        pick = avail[np.argsort(np.abs(lam_don[avail] - lambda_pool[a_id]))[:32]]
        cand_ids = don_sub[pick]
        rep_suf = np.repeat(bitmasks_pool[a_id : a_id + 1, t_star + 1 :], len(cand_ids), axis=0)
        p_cf = exact_counterfactual_posterior(belief_pool[cand_ids], rep_suf, dem_filter, t_star)
        flips = np.where(((p_cf >= 0.5).astype(np.int32) != ya) & (np.abs(p_cf - 0.5) > 0.05))[0]
        if len(flips) > 0:
            fl = int(flips[0])
            don_used[pick[fl]] = True
            b_id = int(cand_ids[fl])
            if ya == 0:
                pairs_01.append((int(a_id), b_id, float(p_cf[fl])))
            else:
                pairs_10.append((int(a_id), b_id, float(p_cf[fl])))

    k = min(len(pairs_01), len(pairs_10))
    merged = pairs_01[:k] + pairs_10[:k]
    a_ids = np.array([m[0] for m in merged], dtype=np.int32)
    b_ids = np.array([m[1] for m in merged], dtype=np.int32)
    y_orig = np.array([0] * k + [1] * k, dtype=np.int32)
    y_cf = 1 - y_orig
    p_cf_arr = np.array([m[2] for m in merged], dtype=np.float32)
    return a_ids, b_ids, y_orig, y_cf, p_cf_arr


def evaluate_deconfounded_steering(
    model: nn.Module,
    h_cal: np.ndarray,
    lam_cal: np.ndarray,
    carry_lo_cal: np.ndarray,
    hell_pca_cal: np.ndarray,
    x_cal: np.ndarray,
    bitmasks_cal: np.ndarray,
    belief_cal: np.ndarray,
    x_pool: np.ndarray,
    states_pool: np.ndarray,
    a_ids: np.ndarray,
    b_ids: np.ndarray,
    y_cf: np.ndarray,
    dem_filter: ExactDEMFilter,
    t_star: int,
    device: torch.device,
    ranks: tuple[int, ...] = (1, 2, 4, 9, 16),
    fit_das: bool = True,
    seed: int = 9901,
) -> dict[str, object]:
    """Compare 1D-lambda LEACE, boundary-log-odds LEACE ([lambda, logit(eta)]), Hellinger LEACE,
    DAS (Geiger et al. 2024), Top-r PCA, Naive Euclidean, and Cov-Matched Random (p95).
    """
    rng = np.random.default_rng(int(seed))
    sa = states_pool[a_ids].astype(np.float64)
    sb = states_pool[b_ids].astype(np.float64)
    xsuf = torch.from_numpy(x_pool[a_ids, t_star + 1 :, :]).to(device)

    @torch.no_grad()
    def _score(s_mat: np.ndarray) -> float:
        logits = model.forward_from_state(torch.from_numpy(s_mat.astype(np.float32)).to(device), xsuf).cpu().numpy()
        return float(np.mean((logits >= 0.0).astype(np.int32) == y_cf))

    m_none = _score(sa)
    m_full = _score(sb)
    denom = max(m_full - m_none, 1e-6)
    delta = sb - sa

    # 1D-lambda LEACE control (pure 1-bit logical parity accumulator direction!)
    fit_lam1 = fit_leace_oblique_projector(h_cal, lam_cal[:, None], ridge_gamma=1e-2)
    m_lam1 = _score(sa + delta @ fit_lam1.p_obl.T)

    # Combined [lambda_t, logit(eta_t)] structured boundary coordinate bank (9 dims on d=3 surface code)
    struct_bank = np.concatenate([lam_cal[:, None], carry_lo_cal], axis=1)

    # Build calibration counterfactual pairs strictly from calibration split for DAS training
    das_cal_ready = False
    sa_c = sb_c = xs_c = pcf_c = np.empty((0,))
    if fit_das:
        perm_c = rng.permutation(h_cal.shape[0])
        hc_half = len(perm_c) // 2
        ca, cb = perm_c[:hc_half], perm_c[hc_half : 2 * hc_half]
        po_c = dem_filter.predict_final_posterior(bitmasks_cal[ca])
        pc_c = exact_counterfactual_posterior(belief_cal[cb], bitmasks_cal[ca, t_star + 1 :], dem_filter, t_star)
        dis_c = np.where(((po_c >= 0.5) != (pc_c >= 0.5)) & (np.abs(pc_c - 0.5) > 0.05))[0]
        if len(dis_c) >= 64:
            dis_c = dis_c[: min(1200, len(dis_c))]
            sa_c = h_cal[ca[dis_c]]
            sb_c = h_cal[cb[dis_c]]
            xs_c = x_cal[ca[dis_c], t_star + 1 :, :]
            pcf_c = pc_c[dis_c]
            das_cal_ready = True

    rank_out: dict[str, dict[str, float]] = {}
    for r in ranks:
        if r > min(hell_pca_cal.shape[1], h_cal.shape[1]):
            continue
        fit_hell = fit_leace_oblique_projector(h_cal, hell_pca_cal[:, :r], ridge_gamma=1e-2)
        m_hell = _score(sa + delta @ fit_hell.p_obl.T)
        m_euc = _score(sa + delta @ fit_hell.p_euclid.T)
        m_pca = _score(sa + delta @ compute_pca_projector(h_cal, rank_r=r).T)

        if r <= struct_bank.shape[1]:
            fit_str = fit_leace_oblique_projector(h_cal, struct_bank[:, :r], ridge_gamma=1e-2)
            m_str = _score(sa + delta @ fit_str.p_obl.T)
        else:
            m_str = float("nan")

        if das_cal_ready:
            p_das = fit_das_projector(model, sa_c, sb_c, xs_c, pcf_c, rank=r, device=device, steps=110, seed=seed + r)
            m_das = _score(sa + delta @ p_das.T)
        else:
            m_das = float("nan")

        rand_scores = np.empty(20, dtype=np.float64)
        for d_i in range(20):
            pr = sample_variance_matched_random_projector(fit_hell, rng)
            rand_scores[d_i] = _score(sa + delta @ pr.T)

        rank_out[str(r)] = {
            "leace_hellinger_match": m_hell,
            "leace_hellinger_recovery": float((m_hell - m_none) / denom),
            "leace_structured_boundary_match": m_str,
            "das_orthogonal_match": m_das,
            "pca_top_r_match": m_pca,
            "euclidean_row_match": m_euc,
            "cov_random_p95": float(np.quantile(rand_scores, 0.95)),
        }

    return {
        "n_pairs": len(a_ids),
        "match_none": m_none,
        "match_full": m_full,
        "leace_1d_lambda_only_match": m_lam1,
        "leace_1d_lambda_only_recovery": float((m_lam1 - m_none) / denom),
        "ranks": rank_out,
    }


# ---------------------------------------------------------------------------
# 4. Partial R^2 & Hierarchical Bootstrap Utilities
# ---------------------------------------------------------------------------


def extract_logits_and_slice_state(
    mdl: nn.Module,
    x_arr: np.ndarray,
    t_star: int,
    dev_m: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    lg_l, st_l = [], []
    with torch.no_grad():
        for st_i in range(0, x_arr.shape[0], 2048):
            lg_b, states_b = mdl.forward_with_states(torch.from_numpy(x_arr[st_i : st_i + 2048]).to(dev_m))
            lg_l.append(lg_b.cpu().numpy())
            st_l.append(states_b[t_star].cpu().numpy())
    return np.concatenate(lg_l), np.concatenate(st_l, axis=0)


def probe_ridge_and_mlp(
    h_cal: np.ndarray,
    h_test: np.ndarray,
    act_c: np.ndarray,
    act_t: np.ndarray,
    y_c: np.ndarray,
    y_t: np.ndarray,
    dev_m: torch.device,
    p_seed: int,
) -> dict[str, float]:
    r_pred = StandardizedRidgeProbe().fit(h_cal[act_c], y_c[act_c]).predict(h_test[act_t])
    m_pred = fast_device_mlp_probe(h_cal[act_c], y_c[act_c], h_test[act_t], dev_m, seed=p_seed)
    return {
        "ridge_r2": float(uniform_r2_summary(y_t[act_t], r_pred)["mean_r2"]),
        "mlp_r2": float(uniform_r2_summary(y_t[act_t], m_pred)["mean_r2"]),
    }


def partial_r2_given_control(x_feat_cal: np.ndarray, x_feat_test: np.ndarray, y_cal: np.ndarray, y_test: np.ndarray, z_ctrl_cal: np.ndarray, z_ctrl_test: np.ndarray, mask_cal: np.ndarray, mask_test: np.ndarray) -> float:
    """Out-of-sample partial R^2 of predicting y from x_feat after residualizing y against z_ctrl."""
    base = StandardizedRidgeProbe().fit(z_ctrl_cal[mask_cal], y_cal[mask_cal])
    res_cal = y_cal - base.predict(z_ctrl_cal)
    res_test = y_test - base.predict(z_ctrl_test)
    probe = StandardizedRidgeProbe().fit(x_feat_cal[mask_cal], res_cal[mask_cal])
    pred_res = probe.predict(x_feat_test[mask_test])
    return float(uniform_r2_summary(res_test[mask_test], pred_res)["mean_r2"])


def hierarchical_seed_shot_bootstrap_gap(
    per_seed_err_neural: list[np.ndarray],
    err_mwpm: np.ndarray,
    err_exact: np.ndarray,
    n_boot: int = 2000,
    seed: int = 4242,
) -> dict[str, float]:
    """2,000-replicate two-level (seed x shot) hierarchical bootstrap for LER and Gap Captured."""
    rng = np.random.default_rng(int(seed))
    n_seeds = len(per_seed_err_neural)
    n_shots = len(err_mwpm)
    stack_n = np.stack(per_seed_err_neural, axis=0)  # (S, N)

    point_ler = float(np.mean(stack_n))
    point_ms = float(np.mean(err_mwpm))
    point_ex = float(np.mean(err_exact))
    point_gap = float((point_ms - point_ler) / max(point_ms - point_ex, 1e-9))

    boot_lers = np.empty(n_boot, dtype=np.float64)
    boot_gaps = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng.integers(0, n_seeds, size=n_seeds)
        sh_idx = rng.integers(0, n_shots, size=n_shots)
        ln = float(np.mean(stack_n[s_idx][:, sh_idx]))
        lms = float(np.mean(err_mwpm[sh_idx]))
        lex = float(np.mean(err_exact[sh_idx]))
        boot_lers[b] = ln
        boot_gaps[b] = (lms - ln) / max(lms - lex, 1e-9)

    return {
        "ler_mean": point_ler,
        "ler_ci95_low": float(np.quantile(boot_lers, 0.025)),
        "ler_ci95_high": float(np.quantile(boot_lers, 0.975)),
        "gap_mean": point_gap,
        "gap_ci95_low": float(np.quantile(boot_gaps, 0.025)),
        "gap_ci95_high": float(np.quantile(boot_gaps, 0.975)),
    }


# ---------------------------------------------------------------------------
# 5. Main Execution Orchestrator (Checkpointed Per Sub-Block)
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="4-second local smoke test of all U1-U4 code paths")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    up_dir = root / "results" / "upgrades"
    runs_dir = up_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    n_val = 200 if args.smoke else 20_000
    n_cal = 240 if args.smoke else 20_000
    n_test = 300 if args.smoke else 30_000
    n_pool = 600 if args.smoke else 50_000
    n_steps_gru = 24 if args.smoke else 6_000
    n_steps_tf = 24 if args.smoke else 6_000
    n_steps_d5 = 24 if args.smoke else 7_000
    batch_sz = 128 if args.smoke else 1_024
    seeds = [41001] if args.smoke else [41001, 41002, 41003]

    t_global = time.perf_counter()

    # ==================== U1: Exact Ceilings, 3-Rung Split, Repetition MWPM Fix ====================
    print("[U1] Computing exact representation ceilings, 3-rung hyperedge split, and native repetition MWPM...")
    spec_flag = CircuitSpec("surface_code:rotated_memory_z", 3, 8, 0.01)
    circ_flag = build_circuit(spec_flag)
    lay_flag = extract_layout(circ_flag)
    t_star = 4

    exact_m, pair_m, stim_m, pure_pair_dem = parse_three_rung_mechanisms(circ_flag)
    f_exact = ExactDEMFilter(lay_flag, exact_m)
    f_pair = ExactDEMFilter(lay_flag, pair_m)
    f_stim = ExactDEMFilter(lay_flag, stim_m)
    mwpm_flag = MWPMBaseline(circ_flag)

    raw_val, y_val, x_val, _ = sample_batch(circ_flag, lay_flag, n_val, seed=31000)
    y_val_mwpm = mwpm_flag.decode_std(raw_val).astype(np.float32)
    _raw_cal, _y_cal, x_cal, bm_cal = sample_batch(circ_flag, lay_flag, n_cal, seed=32000)
    raw_test, y_test, x_test, bm_test = sample_batch(circ_flag, lay_flag, n_test, seed=33000)
    _, _, x_pool, bm_pool = sample_batch(circ_flag, lay_flag, n_pool, seed=34000)

    # Fixed 64-future suffix panel (identical seed convention to Main Study)
    _, _, _, bm_panel_src = sample_batch(circ_flag, lay_flag, 512, seed=35000)
    act_suf = np.where(np.any(bm_panel_src[:, t_star + 1 :] != 0, axis=1))[0][:64]
    suf_panel = bm_panel_src[act_suf, t_star + 1 :]
    alpha_ex = f_exact.backward_suffix_likelihoods(suf_panel, t_star)
    alpha_pr = f_pair.backward_suffix_likelihoods(suf_panel, t_star)
    alpha_st = f_stim.backward_suffix_likelihoods(suf_panel, t_star)

    # 3-rung LERs on flagship 30,000 test shots
    p_ex_test = f_exact.predict_final_posterior(bm_test)
    p_pr_test = f_pair.predict_final_posterior(bm_test)
    p_st_test = f_stim.predict_final_posterior(bm_test)
    pred_ms = mwpm_flag.decode_std(raw_test)
    pred_mc = mwpm_flag.decode_corr(raw_test)
    yb_test = y_test.astype(np.uint8)

    ler_ex = float(np.mean((p_ex_test >= 0.5).astype(np.uint8) != yb_test))
    ler_pr = float(np.mean((p_pr_test >= 0.5).astype(np.uint8) != yb_test))
    ler_st = float(np.mean((p_st_test >= 0.5).astype(np.uint8) != yb_test))
    ler_ms = float(np.mean(pred_ms != yb_test))
    ler_mc = float(np.mean(pred_mc != yb_test))
    mwpm_gap = max(ler_ms - ler_ex, 1e-12)

    three_rung_split = {
        "ler_exact_bayes": ler_ex,
        "ler_pairwise_bayes_ge3_only": ler_pr,
        "ler_stim_decomp_bayes": ler_st,
        "ler_mwpm_std": ler_ms,
        "ler_mwpm_corr": ler_mc,
        "true_ge3_hyperedge_share_of_mwpm_gap": float((ler_pr - ler_ex) / mwpm_gap),
        "stim_2det_boundary_split_share_of_mwpm_gap": float((ler_st - ler_pr) / mwpm_gap),
        "matching_approx_residual_share_of_mwpm_gap": float((ler_ms - ler_st) / mwpm_gap),
        "combined_stim_decomp_share_of_mwpm_gap": float((ler_st - ler_ex) / mwpm_gap),
        "n_disagree_exact_vs_pairwise": int(np.sum((p_ex_test >= 0.5) != (p_pr_test >= 0.5))),
        "n_disagree_exact_vs_stim_decomp": int(np.sum((p_ex_test >= 0.5) != (p_st_test >= 0.5))),
    }

    # Beliefs & targets at t*=4
    b_cal = f_exact.extract_round_beliefs(bm_cal, [t_star])[t_star]
    b_test = f_exact.extract_round_beliefs(bm_test, [t_star])[t_star]
    b_pool = f_exact.extract_round_beliefs(bm_pool, [t_star])[t_star]

    b_pr_cal = f_pair.extract_round_beliefs(bm_cal, [t_star])[t_star]
    b_pr_test = f_pair.extract_round_beliefs(bm_test, [t_star])[t_star]

    sum_cal = summarize_belief_slice(b_cal, alpha_ex)
    sum_test = summarize_belief_slice(b_test, alpha_ex)
    sum_pool = summarize_belief_slice(b_pool, alpha_ex)
    _, f_pr_cal = ExactDEMFilter.future_panel_log_odds(b_pr_cal, alpha_pr)
    _, f_pr_test = ExactDEMFilter.future_panel_log_odds(b_pr_test, alpha_pr)
    _, f_st_cal = ExactDEMFilter.future_panel_log_odds(
        f_stim.extract_round_beliefs(bm_cal, [t_star])[t_star], alpha_st
    )
    _, f_st_test = ExactDEMFilter.future_panel_log_odds(
        f_stim.extract_round_beliefs(bm_test, [t_star])[t_star], alpha_st
    )

    f_cal = sum_cal["future_log_odds"]
    f_test = sum_test["future_log_odds"]
    lam_cal = sum_cal["lambda_logical"]
    lam_test = sum_test["lambda_logical"]
    eta_cal = np.clip(sum_cal["carry_marginals"], 1e-6, 1.0 - 1e-6)
    eta_test = np.clip(sum_test["carry_marginals"], 1e-6, 1.0 - 1e-6)
    eta_lo_cal = np.clip(np.log(eta_cal / (1.0 - eta_cal)), -8.0, 8.0)
    eta_lo_test = np.clip(np.log(eta_test / (1.0 - eta_test)), -8.0, 8.0)
    hell_pca_cal, hell_pca_test, _hell_var_exp = fit_hellinger_pca(sum_cal["hellinger"], sum_test["hellinger"], 32)
    hell16_cal = hell_pca_cal[:, :16]
    hell16_test = hell_pca_test[:, :16]

    strata_cal = compute_strata_masks(bm_cal, sum_cal["entropy_bits"], t_star)
    strata_test = compute_strata_masks(bm_test, sum_test["entropy_bits"], t_star)
    act_c = strata_cal["active"]
    act_t = strata_test["active"]

    # f_4 PCA spectrum & 1D-lambda orthogonalized spatial-interaction residual f_4^{perp}
    pca_f = PCA(n_components=min(16, f_cal.shape[1])).fit(f_cal[act_c])
    f_var_ratios = pca_f.explained_variance_ratio_
    lam_to_f = StandardizedRidgeProbe().fit(lam_cal[act_c, None], f_cal[act_c])
    f_from_lam_r2 = float(uniform_r2_summary(f_test[act_t], lam_to_f.predict(lam_test[act_t, None]))["mean_r2"])
    f_res_cal = f_cal - lam_to_f.predict(lam_cal[:, None])
    f_res_test = f_test - lam_to_f.predict(lam_test[:, None])
    pca_fres = PCA(n_components=8, random_state=0).fit(f_res_cal[act_c])
    fperp_cal = pca_fres.transform(f_res_cal).astype(np.float32)
    fperp_test = pca_fres.transform(f_res_test).astype(np.float32)

    # Exact-Oracle linear representation ceilings on Active shots
    bflat_cal = b_cal.reshape(n_cal, -1)
    bflat_test = b_test.reshape(n_test, -1)
    hflat_cal = sum_cal["hellinger"]
    hflat_test = sum_test["hellinger"]
    fast_dev = torch.device("mps") if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else torch.device("cpu")

    ceilings = {
        "f4_pc1_variance_share": float(f_var_ratios[0]),
        "f4_top2_variance_share": float(np.sum(f_var_ratios[:2])),
        "f4_top4_variance_share": float(np.sum(f_var_ratios[:4])),
        "f4_from_1d_lambda_linear_r2": f_from_lam_r2,
        "f4_perp_top8_share_of_non_lambda_variance": float(np.sum(pca_fres.explained_variance_ratio_)),
        "exact_hellinger_to_f4_linear_r2": float(
            uniform_r2_summary(
                f_test[act_t],
                StandardizedRidgeProbe().fit(hflat_cal[act_c], f_cal[act_c]).predict(hflat_test[act_t]),
            )["mean_r2"]
        ),
        "exact_prob_to_f4_linear_r2": float(
            uniform_r2_summary(
                f_test[act_t],
                StandardizedRidgeProbe().fit(bflat_cal[act_c], f_cal[act_c]).predict(bflat_test[act_t]),
            )["mean_r2"]
        ),
        "exact_f4_to_hellinger16_linear_r2": float(
            uniform_r2_summary(
                hell16_test[act_t],
                StandardizedRidgeProbe().fit(f_cal[act_c], hell16_cal[act_c]).predict(f_test[act_t]),
            )["mean_r2"]
        ),
        "exact_f4_to_logit_eta_linear_r2": float(
            uniform_r2_summary(
                eta_lo_test[act_t],
                StandardizedRidgeProbe().fit(f_cal[act_c], eta_lo_cal[act_c]).predict(f_test[act_t]),
            )["mean_r2"]
        ),
        "exact_f4_to_hellinger16_mlp_r2": float(
            uniform_r2_summary(
                hell16_test[act_t],
                fast_device_mlp_probe(f_cal[act_c], hell16_cal[act_c], f_test[act_t], fast_dev, seed=11),
            )["mean_r2"]
        ),
        "rawhist_to_f4_perp_ridge_r2": float(
            uniform_r2_summary(
                fperp_test[act_t],
                StandardizedRidgeProbe()
                .fit(x_cal[act_c, : t_star + 1].reshape(int(np.sum(act_c)), -1), fperp_cal[act_c])
                .predict(x_test[act_t, : t_star + 1].reshape(int(np.sum(act_t)), -1)),
            )["mean_r2"]
        ),
        "rawhist_to_f4_perp_mlp_r2": float(
            uniform_r2_summary(
                fperp_test[act_t],
                fast_device_mlp_probe(
                    x_cal[act_c, : t_star + 1].reshape(int(np.sum(act_c)), -1),
                    fperp_cal[act_c],
                    x_test[act_t, : t_star + 1].reshape(int(np.sum(act_t)), -1),
                    fast_dev,
                    seed=12,
                ),
            )["mean_r2"]
        ),
        "rawhist_to_logit_eta_mlp_r2": float(
            uniform_r2_summary(
                eta_lo_test[act_t],
                fast_device_mlp_probe(
                    x_cal[act_c, : t_star + 1].reshape(int(np.sum(act_c)), -1),
                    eta_lo_cal[act_c],
                    x_test[act_t, : t_star + 1].reshape(int(np.sum(act_t)), -1),
                    fast_dev,
                    seed=13,
                ),
            )["mean_r2"]
        ),
        "rawhist_to_hellinger16_mlp_r2": float(
            uniform_r2_summary(
                hell16_test[act_t],
                fast_device_mlp_probe(
                    x_cal[act_c, : t_star + 1].reshape(int(np.sum(act_c)), -1),
                    hell16_cal[act_c],
                    x_test[act_t, : t_star + 1].reshape(int(np.sum(act_t)), -1),
                    fast_dev,
                    seed=14,
                ),
            )["mean_r2"]
        ),
    }

    # Uncorrupted native-graph MWPM on all 6 repetition-code cells
    rep_native_mwpm: dict[str, dict[str, float]] = {}
    for d_rep in (3, 5):
        for p_rep in (0.01, 0.02, 0.05):
            sp_r = CircuitSpec("repetition_code:memory", d_rep, 8, p_rep)
            cr = build_circuit(sp_r)
            lr_lay = extract_layout(cr)
            rd_r, yr_r, _, bm_r = sample_batch(cr, lr_lay, n_test, seed=33000 + d_rep * 100 + round(p_rep * 1000))
            f_rep = ExactDEMFilter.from_circuit(cr, lr_lay, decompose_errors=False)
            pr_ex = f_rep.predict_final_posterior(bm_r)
            nat_std, nat_cor = decode_uncorrupted_mwpm(cr, rd_r)
            old_decomp_std = MWPMBaseline(cr).decode_std(rd_r)
            yb_r = yr_r.astype(np.uint8)
            rep_native_mwpm[sp_r.name] = {
                "positive_label_rate": float(np.mean(yb_r)),
                "ler_exact_bayes": float(np.mean((pr_ex >= 0.5).astype(np.uint8) != yb_r)),
                "ler_mwpm_native_uncorrupted": float(np.mean(nat_std != yb_r)),
                "ler_mwpm_corr_native": float(np.mean(nat_cor != yb_r)),
                "ler_mwpm_stim_decomposed_corrupted": float(np.mean(old_decomp_std != yb_r)),
            }

    # Precompute general and lambda_4-matched causal pair sets on the 50,000-shot donor pool
    rng_p = np.random.default_rng(71001)
    perm_p = rng_p.permutation(n_pool)
    ca_g, cb_g = perm_p[: n_pool // 2], perm_p[n_pool // 2 : 2 * (n_pool // 2)]
    po_g = f_exact.predict_final_posterior(bm_pool[ca_g])
    pcf_g = exact_counterfactual_posterior(b_pool[cb_g], bm_pool[ca_g, t_star + 1 :], f_exact, t_star)
    yo_g, ycf_g = (po_g >= 0.5).astype(np.int32), (pcf_g >= 0.5).astype(np.int32)
    conf_g = (np.abs(po_g - 0.5) > 0.05) & (np.abs(pcf_g - 0.5) > 0.05)
    i01_g = np.where((yo_g == 0) & (ycf_g == 1) & conf_g)[0]
    i10_g = np.where((yo_g == 1) & (ycf_g == 0) & conf_g)[0]
    kg = min(len(i01_g), len(i10_g), 40 if args.smoke else 750)
    pick_g = np.concatenate([i01_g[:kg], i10_g[:kg]])
    gen_a, gen_b, gen_ycf = ca_g[pick_g], cb_g[pick_g], ycf_g[pick_g]

    lam_a, lam_b, _, lam_ycf, _ = build_lambda_matched_boundary_pairs(
        bm_pool,
        b_pool,
        sum_pool["lambda_logical"],
        f_exact,
        t_star,
        lambda_tol=0.25,
        max_pairs_per_dir=30 if args.smoke else 350,
        seed=72002,
    )
    print(f"  -> Built {len(gen_a)} general pairs and {len(lam_a)} lambda_4-matched boundary pairs.")

    # Prefix-hash control targets (evaluated with BOTH Ridge and 2-layer MLP!)
    hash_cal = prefix_hash_control_targets(bm_cal[:, : t_star + 1], f_cal, seed=17)
    hash_test = prefix_hash_control_targets(bm_test[:, : t_star + 1], f_cal, seed=17)

    # ==================== U2 & U3: Controlled Factorial + Reference Decoders + Causal Steering ====================
    conditions = [
        ("gru_1bit", "gru", 0.0, "exact_circuit", 2.5e-3),
        ("gru_aux", "gru", 0.5, "exact_circuit", 2.5e-3),
        ("gated_ltf_1bit", "gated_ltf", 0.0, "exact_circuit", 1.5e-3),
        ("gated_ltf_aux", "gated_ltf", 0.5, "exact_circuit", 1.5e-3),
        ("additive_ltf_1bit", "additive_ltf", 0.0, "exact_circuit", 1.5e-3),
        ("additive_ltf_aux", "additive_ltf", 0.5, "exact_circuit", 1.5e-3),
        ("gru_graphlike_ref", "gru", 0.0, "graphlike_dem", 2.5e-3),
        ("gru_mwpm_imitator_ref", "gru", 0.0, "imitate_mwpm", 2.5e-3),
    ]

    in_dim_flag = 2 * lay_flag.max_spatial_slots + 2
    delta_f_pr_cal = f_cal - f_pr_cal
    delta_f_pr_test = f_test - f_pr_test
    f_cal - f_st_cal
    f_test - f_st_test
    dis_pr_mask = (p_ex_test >= 0.5) != (p_pr_test >= 0.5)
    dis_st_mask = (p_ex_test >= 0.5) != (p_st_test >= 0.5)

    factorial_summary: dict[str, object] = {}

    for cond_name, arch_kind, aux_w, smode, lr_val in conditions:
        cond_runs: list[dict[str, object]] = []
        per_seed_err_vecs: list[np.ndarray] = []

        for s_idx, tr_seed in enumerate(seeds):
            run_file = runs_dir / f"u2_{cond_name}_s{tr_seed}.json"
            if run_file.exists() and not args.smoke:
                saved = json.loads(run_file.read_text())
                cond_runs.append(saved["metrics"])
                per_seed_err_vecs.append(np.array(saved["err_vec"], dtype=np.uint8))
                print(f"  [cached] {cond_name} seed={tr_seed}")
                continue

            print(f"  [train] {cond_name} seed={tr_seed} ...")
            torch.manual_seed(tr_seed)
            if arch_kind == "gru":
                mdl: nn.Module = AuxGRUDecoder(in_dim_flag, lay_flag.max_spatial_slots, d_model=128)
                steps_cur = n_steps_gru
            elif arch_kind == "gated_ltf":
                mdl = ControlledLoopedTransformer(lay_flag.max_spatial_slots, d_tok=48, n_heads=4, k_loops=3, gating_mode="gru")
                steps_cur = n_steps_tf
            else:
                mdl = ControlledLoopedTransformer(lay_flag.max_spatial_slots, d_tok=48, n_heads=4, k_loops=3, gating_mode="additive")
                steps_cur = n_steps_tf

            n_params = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
            val_y_cur = y_val_mwpm if smode == "imitate_mwpm" else y_val
            tr_info = train_controlled_decoder(
                mdl,
                circ_flag,
                lay_flag,
                x_val,
                val_y_cur,
                train_seed=tr_seed,
                num_steps=steps_cur,
                batch_size=batch_sz,
                lr=lr_val,
                aux_next_det_weight=aux_w,
                sample_mode=smode,
                graphlike_dem=pure_pair_dem,
                mwpm_teacher=mwpm_flag,
                eval_every=max(steps_cur // 12, 1),
            )
            dev_m = torch.device(str(tr_info["device_used"]))

            _, h_cal = extract_logits_and_slice_state(mdl, x_cal, t_star, dev_m)
            test_logits, h_test = extract_logits_and_slice_state(mdl, x_test, t_star, dev_m)
            _, h_pool = extract_logits_and_slice_state(mdl, x_pool, t_star, dev_m)

            preds_test = (test_logits >= 0.0).astype(np.uint8)
            err_vec = (preds_test != yb_test).astype(np.uint8)
            per_seed_err_vecs.append(err_vec)
            ler_cur = float(np.mean(err_vec))

            probes_out = {
                "lambda_1d": probe_ridge_and_mlp(h_cal, h_test, act_c, act_t, lam_cal, lam_test, dev_m, tr_seed + 1),
                "f4_64future": probe_ridge_and_mlp(h_cal, h_test, act_c, act_t, f_cal, f_test, dev_m, tr_seed + 2),
                "f4_perp_spatial_interaction": probe_ridge_and_mlp(h_cal, h_test, act_c, act_t, fperp_cal, fperp_test, dev_m, tr_seed + 3),
                "logit_eta_boundary": probe_ridge_and_mlp(h_cal, h_test, act_c, act_t, eta_lo_cal, eta_lo_test, dev_m, tr_seed + 4),
                "hellinger_pca16_joint": probe_ridge_and_mlp(h_cal, h_test, act_c, act_t, hell16_cal, hell16_test, dev_m, tr_seed + 5),
                "pure_memory_f4_ridge_r2": float(
                    uniform_r2_summary(
                        f_test[strata_test["pure_memory"]],
                        StandardizedRidgeProbe().fit(h_cal[act_c], f_cal[act_c]).predict(h_test[strata_test["pure_memory"]]),
                    )["mean_r2"]
                ),
                "hash_selectivity_ctrl": probe_ridge_and_mlp(h_cal, h_test, act_c, act_t, hash_cal, hash_test, dev_m, tr_seed + 6),
            }

            # Hyperedge metrics: raw R^2 AND partial R^2 controlling for PairwiseBayes / StimDecompBayes f_4
            hyper_out = {
                "sides_with_exact_vs_pairwise": float(np.mean(preds_test[dis_pr_mask] == (p_ex_test[dis_pr_mask] >= 0.5))),
                "sides_with_exact_vs_stim_decomp": float(np.mean(preds_test[dis_st_mask] == (p_ex_test[dis_st_mask] >= 0.5))),
                "delta_f_pairwise_raw_ridge_r2": float(
                    uniform_r2_summary(
                        delta_f_pr_test[act_t],
                        StandardizedRidgeProbe().fit(h_cal[act_c], delta_f_pr_cal[act_c]).predict(h_test[act_t]),
                    )["mean_r2"]
                ),
                "delta_f_pairwise_partial_r2": partial_r2_given_control(
                    h_cal, h_test, f_cal, f_test, f_pr_cal, f_pr_test, act_c, act_t
                ),
                "delta_f_stim_partial_r2": partial_r2_given_control(
                    h_cal, h_test, f_cal, f_test, f_st_cal, f_st_test, act_c, act_t
                ),
            }

            # Causal U3: Triad exact-same-suffix swap + General vs Lambda-Matched Subspace Steering (with DAS on seed 0)
            run_das_here = (s_idx == 0) and (cond_name in ("gru_1bit", "gru_aux", "gated_ltf_1bit", "gated_ltf_aux"))
            triad_res = run_same_suffix_triad_test(
                mdl,
                x_pool,
                bm_pool,
                h_pool,
                b_pool,
                sum_pool["future_log_odds"],
                f_exact,
                t_star,
                dev_m,
                max_triads=30 if args.smoke else 350,
                seed=tr_seed + 100,
            )
            steer_general = evaluate_deconfounded_steering(
                mdl,
                h_cal,
                lam_cal,
                eta_lo_cal,
                hell_pca_cal,
                x_cal,
                bm_cal,
                b_cal,
                x_pool,
                h_pool,
                gen_a,
                gen_b,
                gen_ycf,
                f_exact,
                t_star,
                dev_m,
                ranks=(1, 2, 4, 9, 16),
                fit_das=run_das_here,
                seed=tr_seed + 200,
            )
            steer_lambda_matched = evaluate_deconfounded_steering(
                mdl,
                h_cal,
                lam_cal,
                eta_lo_cal,
                hell_pca_cal,
                x_cal,
                bm_cal,
                b_cal,
                x_pool,
                h_pool,
                lam_a,
                lam_b,
                lam_ycf,
                f_exact,
                t_star,
                dev_m,
                ranks=(1, 2, 4, 9, 16),
                fit_das=run_das_here,
                seed=tr_seed + 300,
            )

            run_metrics = {
                "condition": cond_name,
                "seed": tr_seed,
                "n_params": n_params,
                "aux_weight": aux_w,
                "sample_mode": smode,
                "training": tr_info,
                "ler_test": ler_cur,
                "gap_captured_vs_mwpm_std": float((ler_ms - ler_cur) / mwpm_gap),
                "probing_active": probes_out,
                "hyperedges": hyper_out,
                "triad_equivalence": triad_res,
                "steering_general": steer_general,
                "steering_lambda_matched": steer_lambda_matched,
            }
            if not args.smoke:
                run_file.write_text(json.dumps({"metrics": run_metrics, "err_vec": err_vec.tolist()}))
            cond_runs.append(run_metrics)

            del mdl
            gc.collect()
            if hasattr(torch, "mps") and torch.backends.mps.is_available():
                torch.mps.empty_cache()

        boot_ci = hierarchical_seed_shot_bootstrap_gap(
            per_seed_err_vecs,
            (pred_ms != yb_test).astype(np.uint8),
            ((p_ex_test >= 0.5).astype(np.uint8) != yb_test).astype(np.uint8),
            n_boot=200 if args.smoke else 2000,
            seed=5500,
        )
        factorial_summary[cond_name] = {
            "n_seeds": len(cond_runs),
            "n_params": cond_runs[0]["n_params"],
            "bootstrap_ler_and_gap": boot_ci,
            "per_seed": cond_runs,
        }

    # ==================== U4: Beyond d=3 Uniform Depolarizing Noise ====================
    print("[U4-A] Running asymmetric superconducting SI1000-style circuit noise on d=3, R=8 (p=0.003)...")
    circ_si = build_si1000_inspired_surface_circuit(3, 8, 0.003)
    lay_si = extract_layout(circ_si)
    ex_m_si, pr_m_si, _st_m_si, _ = parse_three_rung_mechanisms(circ_si)
    f_ex_si = ExactDEMFilter(lay_si, ex_m_si)
    f_pr_si = ExactDEMFilter(lay_si, pr_m_si)
    mwpm_si = MWPMBaseline(circ_si)

    _, yv_si, xv_si, _ = sample_batch(circ_si, lay_si, n_val, seed=61000)
    _, _yc_si, xc_si, bmc_si = sample_batch(circ_si, lay_si, n_cal, seed=62000)
    rdt_si, yt_si, xt_si, bmt_si = sample_batch(circ_si, lay_si, n_test, seed=63000)
    _, _, xp_si, bmp_si = sample_batch(circ_si, lay_si, n_pool, seed=64000)

    _, _, _, bmp_pan_si = sample_batch(circ_si, lay_si, 512, seed=65000)
    suf_si = bmp_pan_si[np.where(np.any(bmp_pan_si[:, 5:] != 0, axis=1))[0][:64], 5:]
    alp_si = f_ex_si.backward_suffix_likelihoods(suf_si, 4)

    pex_si = f_ex_si.predict_final_posterior(bmt_si)
    ppr_si = f_pr_si.predict_final_posterior(bmt_si)
    ms_si = mwpm_si.decode_std(rdt_si)
    mc_si = mwpm_si.decode_corr(rdt_si)
    ybt_si = yt_si.astype(np.uint8)
    ler_ex_si = float(np.mean((pex_si >= 0.5).astype(np.uint8) != ybt_si))
    ler_pr_si = float(np.mean((ppr_si >= 0.5).astype(np.uint8) != ybt_si))
    ler_ms_si = float(np.mean(ms_si != ybt_si))
    ler_mc_si = float(np.mean(mc_si != ybt_si))

    bc_si = f_ex_si.extract_round_beliefs(bmc_si, [4])[4]
    bt_si = f_ex_si.extract_round_beliefs(bmt_si, [4])[4]
    bp_si = f_ex_si.extract_round_beliefs(bmp_si, [4])[4]
    sc_si = summarize_belief_slice(bc_si, alp_si)
    st_si = summarize_belief_slice(bt_si, alp_si)
    sp_si = summarize_belief_slice(bp_si, alp_si)
    act_c_si = compute_strata_masks(bmc_si, sc_si["entropy_bits"], 4)["active"]
    act_t_si = compute_strata_masks(bmt_si, st_si["entropy_bits"], 4)["active"]
    hpca_c_si, _hpca_t_si, _ = fit_hellinger_pca(sc_si["hellinger"], st_si["hellinger"], 16)
    etalo_c_si = np.clip(np.log(np.clip(sc_si["carry_marginals"], 1e-6, 1 - 1e-6) / (1 - np.clip(sc_si["carry_marginals"], 1e-6, 1 - 1e-6))), -8, 8)
    lam_a_si, lam_b_si, _, lam_ycf_si, _ = build_lambda_matched_boundary_pairs(
        bmp_si, bp_si, sp_si["lambda_logical"], f_ex_si, 4, lambda_tol=0.25, max_pairs_per_dir=25 if args.smoke else 300, seed=66001
    )

    si_runs = []
    for tr_seed in seeds:
        mdl_si = AuxGRUDecoder(2 * lay_si.max_spatial_slots + 2, lay_si.max_spatial_slots, d_model=128)
        tr_si = train_controlled_decoder(mdl_si, circ_si, lay_si, xv_si, yv_si, tr_seed + 500, n_steps_gru, batch_sz, 2.5e-3, 0.0)
        dev_si = torch.device(str(tr_si["device_used"]))
        with torch.no_grad():
            hc_si = np.concatenate([mdl_si.forward_with_states(torch.from_numpy(xc_si[i : i + 2048]).to(dev_si))[1][4].cpu().numpy() for i in range(0, len(xc_si), 2048)])
            lt_chunks, ht_chunks = [], []
            for i in range(0, len(xt_si), 2048):
                lb, sb = mdl_si.forward_with_states(torch.from_numpy(xt_si[i : i + 2048]).to(dev_si))
                lt_chunks.append(lb.cpu().numpy())
                ht_chunks.append(sb[4].cpu().numpy())
            lt_si = np.concatenate(lt_chunks)
            ht_si = np.concatenate(ht_chunks)
            hp_si = np.concatenate([mdl_si.forward_with_states(torch.from_numpy(xp_si[i : i + 2048]).to(dev_si))[1][4].cpu().numpy() for i in range(0, len(xp_si), 2048)])
        ler_g_si = float(np.mean((lt_si >= 0.0).astype(np.uint8) != ybt_si))
        f4_r2_si = float(uniform_r2_summary(st_si["future_log_odds"][act_t_si], StandardizedRidgeProbe().fit(hc_si[act_c_si], sc_si["future_log_odds"][act_c_si]).predict(ht_si[act_t_si]))["mean_r2"])
        st_lam_si = evaluate_deconfounded_steering(
            mdl_si, hc_si, sc_si["lambda_logical"], etalo_c_si, hpca_c_si, xc_si, bmc_si, bc_si, xp_si, hp_si, lam_a_si, lam_b_si, lam_ycf_si, f_ex_si, 4, dev_si, ranks=(1, 4, 9, 16), fit_das=False, seed=tr_seed
        )
        si_runs.append({"seed": tr_seed, "ler": ler_g_si, "gap_captured": float((ler_ms_si - ler_g_si) / max(ler_ms_si - ler_ex_si, 1e-12)), "active_f4_ridge_r2": f4_r2_si, "steering_lambda_matched": st_lam_si})

    si1000_summary = {
        "ler_exact_bayes": ler_ex_si,
        "ler_pairwise_bayes": ler_pr_si,
        "ler_mwpm_std": ler_ms_si,
        "ler_mwpm_corr": ler_mc_si,
        "gru_runs": si_runs,
    }

    print("[U4-B] Running converged d=5, R=8, p=0.010 repetition code against uncorrupted MWPM...")
    sp_rep5 = CircuitSpec("repetition_code:memory", 5, 8, 0.01)
    c_rep5 = build_circuit(sp_rep5)
    l_rep5 = extract_layout(c_rep5)
    _, yv_r5, xv_r5, _ = sample_batch(c_rep5, l_rep5, n_val, seed=71000)
    rd_r5, yt_r5, xt_r5, bmt_r5 = sample_batch(c_rep5, l_rep5, n_test, seed=33510)
    f_r5 = ExactDEMFilter.from_circuit(c_rep5, l_rep5, decompose_errors=False)
    pex_r5 = f_r5.predict_final_posterior(bmt_r5)
    nat_ms_r5, _ = decode_uncorrupted_mwpm(c_rep5, rd_r5)
    ybt_r5 = yt_r5.astype(np.uint8)
    rep5_lers = []
    for tr_seed in seeds:
        m_r5 = AuxGRUDecoder(2 * l_rep5.max_spatial_slots + 2, l_rep5.max_spatial_slots, d_model=128)
        tr_r5 = train_controlled_decoder(m_r5, c_rep5, l_rep5, xv_r5, yv_r5, tr_seed + 900, n_steps_d5, batch_sz, 2.0e-3, 0.5)
        dv_r5 = torch.device(str(tr_r5["device_used"]))
        with torch.no_grad():
            lg_r5 = np.concatenate([m_r5(torch.from_numpy(xt_r5[i : i + 2048]).to(dv_r5)).cpu().numpy() for i in range(0, len(xt_r5), 2048)])
        rep5_lers.append(float(np.mean((lg_r5 >= 0.0).astype(np.uint8) != ybt_r5)))
    rep5_converged = {
        "ler_exact_bayes": float(np.mean((pex_r5 >= 0.5).astype(np.uint8) != ybt_r5)),
        "ler_mwpm_native": float(np.mean(nat_ms_r5 != ybt_r5)),
        "gru_aux_converged_lers": rep5_lers,
        "gru_aux_converged_mean": float(np.mean(rep5_lers)),
    }

    print("[U4-C] Running rotated d=5, R=8, p=0.008 surface code bridge (25 data qubits, 24 stabilizers/round)...")
    sp_d5 = CircuitSpec("surface_code:rotated_memory_z", 5, 8, 0.008)
    c_d5 = build_circuit(sp_d5)
    l_d5 = extract_layout(c_d5)
    mwpm_d5 = MWPMBaseline(c_d5)
    _, yv_d5, xv_d5, _ = sample_batch(c_d5, l_d5, n_val, seed=81000)
    rdc_d5, _, xc_d5, _ = sample_batch(c_d5, l_d5, n_cal, seed=82000)
    rdt_d5, yt_d5, xt_d5, _ = sample_batch(c_d5, l_d5, n_test, seed=83000)
    ybt_d5 = yt_d5.astype(np.uint8)
    ms_d5 = mwpm_d5.decode_std(rdt_d5)
    mc_d5 = mwpm_d5.decode_corr(rdt_d5)
    ler_ms_d5 = float(np.mean(ms_d5 != ybt_d5))
    ler_mc_d5 = float(np.mean(mc_d5 != ybt_d5))

    # Build 32-suffix correlated-matching continuation surrogate target at mid-circuit t*=4 on d=5!
    # At t*=4, slice_det_ids[0..4] belong to prefix (slices <= 4), and slice_det_ids[5..8] belong to suffix!
    prefix_det_ids_d5 = sorted([d for sl in l_d5.slice_det_ids[:5] for d in sl])
    suffix_det_ids_d5 = sorted([d for sl in l_d5.slice_det_ids[5:] for d in sl])
    rd_pan_d5, _, _, _ = sample_batch(c_d5, l_d5, 256, seed=84000)
    suf_templates_d5 = rd_pan_d5[:32, suffix_det_ids_d5]  # (32, N_suf_dets)

    # Evaluate correlated PyMatching continuation predictions across the 32 suffixes for 4,000 cal & 4,000 test shots
    n_sub_d5 = 80 if args.smoke else 4_000
    def _corr_continuation_rate(rd_sub: np.ndarray) -> np.ndarray:
        out_mat = np.empty((rd_sub.shape[0], suf_templates_d5.shape[0]), dtype=np.float32)
        work = np.zeros((rd_sub.shape[0], c_d5.num_detectors), dtype=np.uint8)
        work[:, prefix_det_ids_d5] = rd_sub[:, prefix_det_ids_d5]
        for k_i in range(suf_templates_d5.shape[0]):
            work[:, suffix_det_ids_d5] = suf_templates_d5[k_i][None, :]
            out_mat[:, k_i] = mwpm_d5.decode_corr(work).astype(np.float32)
        return out_mat

    surr_cal_d5 = _corr_continuation_rate(rdc_d5[:n_sub_d5])
    surr_test_d5 = _corr_continuation_rate(rdt_d5[:n_sub_d5])
    act_c_d5 = np.any(rdc_d5[:n_sub_d5][:, prefix_det_ids_d5] != 0, axis=1)
    act_t_d5 = np.any(rdt_d5[:n_sub_d5][:, prefix_det_ids_d5] != 0, axis=1)

    d5_models_out: dict[str, list[dict[str, float]]] = {"gru_d192_1bit": [], "gru_d192_aux": [], "gated_ltf_aux": []}
    for m_tag in ("gru_d192_1bit", "gru_d192_aux", "gated_ltf_aux"):
        for tr_seed in seeds:
            if m_tag == "gru_d192_1bit":
                m5: nn.Module = AuxGRUDecoder(2 * l_d5.max_spatial_slots + 2, l_d5.max_spatial_slots, d_model=192)
                aw, lrv = 0.0, 2.0e-3
            elif m_tag == "gru_d192_aux":
                m5 = AuxGRUDecoder(2 * l_d5.max_spatial_slots + 2, l_d5.max_spatial_slots, d_model=192)
                aw, lrv = 0.5, 2.0e-3
            else:
                m5 = ControlledLoopedTransformer(l_d5.max_spatial_slots, d_tok=48, n_heads=4, k_loops=3, gating_mode="gru")
                aw, lrv = 0.5, 1.5e-3

            tr5 = train_controlled_decoder(m5, c_d5, l_d5, xv_d5, yv_d5, tr_seed + 1500, n_steps_d5, batch_sz, lrv, aw)
            dv5 = torch.device(str(tr5["device_used"]))
            with torch.no_grad():
                hc5 = m5.forward_with_states(torch.from_numpy(xc_d5[:n_sub_d5]).to(dv5))[1][4].cpu().numpy()
                lt5_l, ht5_sub_l = [], []
                for i in range(0, len(xt_d5), 2048):
                    lb5, sb5 = m5.forward_with_states(torch.from_numpy(xt_d5[i : i + 2048]).to(dv5))
                    lt5_l.append(lb5.cpu().numpy())
                    if i < n_sub_d5:
                        ht5_sub_l.append(sb5[4].cpu().numpy())
                lt5 = np.concatenate(lt5_l)
                ht5 = np.concatenate(ht5_sub_l)[:n_sub_d5]

            ler5 = float(np.mean((lt5 >= 0.0).astype(np.uint8) != ybt_d5))
            raw_c5 = xc_d5[:n_sub_d5, :5].reshape(n_sub_d5, -1)
            raw_t5 = xt_d5[:n_sub_d5, :5].reshape(n_sub_d5, -1)
            r2_ridge_5 = float(uniform_r2_summary(surr_test_d5[act_t_d5], StandardizedRidgeProbe().fit(hc5[act_c_d5], surr_cal_d5[act_c_d5]).predict(ht5[act_t_d5]))["mean_r2"])
            r2_raw_5 = float(uniform_r2_summary(surr_test_d5[act_t_d5], StandardizedRidgeProbe().fit(raw_c5[act_c_d5], surr_cal_d5[act_c_d5]).predict(raw_t5[act_t_d5]))["mean_r2"])
            d5_models_out[m_tag].append({
                "seed": tr_seed,
                "n_params": sum(p.numel() for p in m5.parameters()),
                "ler_test": ler5,
                "surrogate_32suffix_ridge_r2": r2_ridge_5,
                "surrogate_32suffix_rawhist_ridge_r2": r2_raw_5,
            })

    d5_surface_summary = {
        "circuit": sp_d5.name,
        "num_spatial_stabilizers": l_d5.max_spatial_slots,
        "ler_mwpm_std": ler_ms_d5,
        "ler_mwpm_corr": ler_mc_d5,
        "models": d5_models_out,
    }

    payload = {
        "smoke_mode": bool(args.smoke),
        "total_wall_seconds": time.perf_counter() - t_global,
        "u1_three_rung_hyperedge_split": three_rung_split,
        "u1_exact_representation_ceilings": ceilings,
        "u1_repetition_native_uncorrupted_mwpm": rep_native_mwpm,
        "u2_u3_controlled_factorial_and_deconfounded_steering": factorial_summary,
        "u4a_si1000_asymmetric_superconducting_noise": si1000_summary,
        "u4b_rep_d5_converged": rep5_converged,
        "u4c_surface_d5_bridge": d5_surface_summary,
    }

    def _clean_nonfinite(obj: object) -> object:
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        if isinstance(obj, dict):
            return {k: _clean_nonfinite(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean_nonfinite(v) for v in obj]
        return obj

    out_name = "smoke_check.json" if args.smoke else "main_track_upgrades.json"
    out_path = up_dir / out_name
    out_path.write_text(json.dumps(_clean_nonfinite(payload), indent=2, allow_nan=False) + "\n")
    print(f"Saved complete upgrade suite to {out_path} in {payload['total_wall_seconds']:.1f}s.")


if __name__ == "__main__":
    main()
