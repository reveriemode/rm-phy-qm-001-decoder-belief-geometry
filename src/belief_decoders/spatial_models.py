"""2D coordinate-aware AlphaQubit-style spatial gated recurrent decoder and
Google Willow hardware DEM three-rung parser (v1.1 2027 upgrade module)."""

from __future__ import annotations

import math

import numpy as np
import stim
import torch
import torch.nn.functional as F
from torch import nn

from .circuits import DetectorLayout
from .exact_bayes import MechanismRecord


def build_willow_layout_and_three_rung_mechs(
    dem_rl: stim.DetectorErrorModel,
) -> tuple[
    DetectorLayout,
    list[MechanismRecord],
    list[MechanismRecord],
    list[MechanismRecord],
    stim.DetectorErrorModel,
]:
    """Parse a Google Willow hardware DEM (`coords = [x, y, t, ...]`) into:
    - DetectorLayout (`t = round(c[2])`, `spatial = (c[0], c[1])`),
    - Exact undecomposed mechanisms (`^` components merged via XOR),
    - Pairwise mechanisms (`>= 3`-detector hyperedges split on `^`, `<= 2`-detector edges intact),
    - Fully decomposed mechanisms (all `^` components split independently),
    - Graphlike-only Stim DEM (`dem_graphlike`, independent `^` components for pairwise reference training).
    """
    flat = dem_rl.flattened()
    coords = flat.get_detector_coordinates()
    n_det = flat.num_detectors
    if len(coords) != n_det:
        raise ValueError(f"Coordinate count {len(coords)} != num_detectors {n_det}")

    times: dict[int, int] = {}
    spatial: dict[int, tuple[float, ...]] = {}
    for det_id, c in coords.items():
        t_val = round(c[2]) if len(c) >= 3 else round(c[-1])
        sp_val = (round(float(c[0]), 4), round(float(c[1]), 4)) if len(c) >= 3 else tuple(round(float(x), 4) for x in c[:-1])
        times[det_id] = t_val
        spatial[det_id] = sp_val

    u_t = sorted(set(times.values()))
    t_map = {tv: idx for idx, tv in enumerate(u_t)}
    u_s = sorted(set(spatial.values()))
    s_map = {sv: idx for idx, sv in enumerate(u_s)}

    per_slice: list[list[tuple[int, int]]] = [[] for _ in range(len(u_t))]
    for det_id in range(n_det):
        per_slice[t_map[times[det_id]]].append((s_map[spatial[det_id]], det_id))

    s_dets: list[tuple[int, ...]] = []
    s_slots: list[tuple[int, ...]] = []
    d2sl: dict[int, tuple[int, int]] = {}
    for ti, pairs in enumerate(per_slice):
        ps = sorted(pairs, key=lambda x: x[0])
        slots = tuple(p[0] for p in ps)
        if len(set(slots)) != len(slots):
            raise ValueError(f"Duplicate spatial slot in slice {ti}: {slots}")
        dets = tuple(p[1] for p in ps)
        s_slots.append(slots)
        s_dets.append(dets)
        for lb, did in enumerate(dets):
            d2sl[did] = (ti, lb)

    layout = DetectorLayout(
        num_detectors=n_det,
        num_slices=len(u_t),
        max_spatial_slots=len(u_s),
        slice_det_ids=tuple(s_dets),
        slice_slot_indices=tuple(s_slots),
        det_to_slice_and_local=d2sl,
        spatial_coords=tuple(u_s),
    )

    mechs_exact: list[MechanismRecord] = []
    mechs_pairwise: list[MechanismRecord] = []
    mechs_decomp: list[MechanismRecord] = []
    graphlike_lines: list[str] = []

    for inst in flat:
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        targets = inst.targets_copy()

        # Full XOR mechanism across `^` separators
        ds_full: set[int] = set()
        lf_full = 0
        for t in targets:
            if t.is_relative_detector_id():
                ds_full ^= {t.val}
            elif t.is_logical_observable_id():
                lf_full ^= 1
        if ds_full or lf_full:
            mechs_exact.append(MechanismRecord(p, tuple(sorted(ds_full)), lf_full))

        # Split on `^` separators
        comps: list[tuple[tuple[int, ...], int]] = []
        cds: set[int] = set()
        clf = 0
        for t in targets:
            if t.is_separator():
                if cds or clf:
                    comps.append((tuple(sorted(cds)), clf))
                cds, clf = set(), 0
            elif t.is_relative_detector_id():
                cds ^= {t.val}
            elif t.is_logical_observable_id():
                clf ^= 1
        if cds or clf:
            comps.append((tuple(sorted(cds)), clf))

        for cd, cl in comps:
            mechs_decomp.append(MechanismRecord(p, cd, cl))
            toks = [f"D{d}" for d in cd] + (["L0"] if cl else [])
            if toks:
                graphlike_lines.append(f"error({p:.15g}) {' '.join(toks)}")

        if len(ds_full) >= 3:
            for cd, cl in comps:
                mechs_pairwise.append(MechanismRecord(p, cd, cl))
        elif ds_full or lf_full:
            mechs_pairwise.append(MechanismRecord(p, tuple(sorted(ds_full)), lf_full))

    # Preserve detector declarations so dem_graphlike has identical num_detectors & coordinates
    for det_id in range(n_det):
        c_str = ", ".join(f"{float(v):.6g}" for v in coords[det_id])
        graphlike_lines.append(f"detector({c_str}) D{det_id}")
    dem_graphlike = stim.DetectorErrorModel("\n".join(graphlike_lines))

    return layout, mechs_exact, mechs_pairwise, mechs_decomp, dem_graphlike


class SpatialBiasedTransformerBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention block with 2D pairwise spatial attention bias."""

    def __init__(self, d_tok: int, n_heads: int, mlp_ratio: int = 3) -> None:
        super().__init__()
        self.d_tok = d_tok
        self.n_heads = n_heads
        self.head_dim = d_tok // n_heads
        self.ln1 = nn.LayerNorm(d_tok)
        self.qkv = nn.Linear(d_tok, 3 * d_tok)
        self.out_proj = nn.Linear(d_tok, d_tok)
        self.ln2 = nn.LayerNorm(d_tok)
        self.ffn = nn.Sequential(
            nn.Linear(d_tok, d_tok * mlp_ratio),
            nn.GELU(),
            nn.Linear(d_tok * mlp_ratio, d_tok),
        )

    def forward(self, tokens: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        """tokens: (B, M, D), attn_bias: (1, H, M, M)."""
        b_sz, m_len, d_m = tokens.shape
        u = self.ln1(tokens)
        qkv = self.qkv(u).reshape(b_sz, m_len, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # (B, H, M, dh)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale + attn_bias
        probs = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v).transpose(1, 2).reshape(b_sz, m_len, d_m)
        tokens = tokens + self.out_proj(attn_out)
        tokens = tokens + self.ffn(self.ln2(tokens))
        return tokens


class SpatialGatedDecoder(nn.Module):
    """2D Coordinate-Aware AlphaQubit-Style Spatial Gated Recurrent Transformer.

    Maintains M = m_max + 1 Markovian recurrent tokens (m_max spatial stabilizers +
    1 global logical token), injects 2D stabilizer coordinates and pairwise relative
    (dx, dy, |dx|, |dy|, dist) attention biases across every spatial message-passing pass,
    and updates persistent per-slot state through a multiplicative GRUCell.
    Supports both 1-bit logical BCE and optional auxiliary next-detector supervision.
    """

    arch_name = "spatial_gated_tf"
    is_markov_bottleneck = True

    def __init__(
        self,
        spatial_coords: tuple[tuple[float, ...], ...],
        d_tok: int = 96,
        n_heads: int = 4,
        n_blocks: int = 2,
        k_loops: int = 2,
        mlp_ratio: int = 3,
    ) -> None:
        super().__init__()
        self.m_max = len(spatial_coords)
        self.num_tokens = self.m_max + 1
        self.d_tok = d_tok
        self.n_heads = n_heads
        self.n_blocks = n_blocks
        self.k_loops = k_loops
        self.state_dim = self.num_tokens * d_tok

        # Normalize 2D stabilizer coordinates to [-1, 1] and precompute pairwise relative features
        xy = np.array([[c[0], c[1] if len(c) > 1 else 0.0] for c in spatial_coords], dtype=np.float32)
        xy_mean = xy.mean(axis=0, keepdims=True)
        xy_scale = np.maximum(np.max(np.abs(xy - xy_mean)), 1.0)
        xy_norm = (xy - xy_mean) / xy_scale  # (m_max, 2)
        # Global logical token sits at origin (0, 0) with is_global flag = 1
        coords_full = np.zeros((self.num_tokens, 3), dtype=np.float32)
        coords_full[: self.m_max, :2] = xy_norm
        coords_full[self.m_max, 2] = 1.0
        self.register_buffer("token_coords", torch.from_numpy(coords_full))

        pair_feats = np.zeros((self.num_tokens, self.num_tokens, 7), dtype=np.float32)
        for i in range(self.num_tokens):
            for j in range(self.num_tokens):
                if i < self.m_max and j < self.m_max:
                    dx = xy_norm[i, 0] - xy_norm[j, 0]
                    dy = xy_norm[i, 1] - xy_norm[j, 1]
                    dist = math.hypot(dx, dy)
                    manh = abs(dx) + abs(dy)
                    pair_feats[i, j] = [dx, dy, abs(dx), abs(dy), dist, manh, 0.0]
                else:
                    pair_feats[i, j] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.register_buffer("pair_feats", torch.from_numpy(pair_feats))

        slot_init = torch.empty(self.num_tokens, d_tok)
        nn.init.orthogonal_(slot_init)
        self.slot_embed = nn.Parameter(slot_init.unsqueeze(0) * 0.25)
        self.coord_proj = nn.Linear(3, d_tok)
        self.pair_bias_mlp = nn.Sequential(
            nn.Linear(7, 32),
            nn.GELU(),
            nn.Linear(32, n_heads),
        )

        # Per-slot input: [detector_bit, valid_mask, is_init, is_final] -> 4 dims
        self.slot_in_proj = nn.Linear(4, d_tok)
        self.logical_in_proj = nn.Linear(2 + self.m_max, d_tok)
        self.loop_step_embed = nn.Embedding(16, d_tok)
        self.blocks = nn.ModuleList(
            [SpatialBiasedTransformerBlock(d_tok=d_tok, n_heads=n_heads, mlp_ratio=mlp_ratio) for _ in range(n_blocks)]
        )
        self.slot_gru = nn.GRUCell(d_tok, d_tok)
        self.aux_head = nn.Linear(d_tok, 1)
        self.head_norm = nn.LayerNorm(d_tok * 2)
        self.spatial_pool_weights = nn.Linear(d_tok, 1)
        self.head = nn.Linear(d_tok * 2, 1)

    def _compute_attn_bias(self) -> torch.Tensor:
        # (M, M, H) -> (1, H, M, M)
        return self.pair_bias_mlp(self.pair_feats).permute(2, 0, 1).unsqueeze(0)

    def _step_slice(
        self,
        prev_tokens: torch.Tensor,
        x_t: torch.Tensor,
        attn_bias: torch.Tensor,
        slot_static: torch.Tensor,
        k_loops: int | None = None,
    ) -> torch.Tensor:
        loops = self.k_loops if k_loops is None else k_loops
        b_sz = x_t.shape[0]
        d_bits = x_t[:, : self.m_max]
        v_mask = x_t[:, self.m_max : 2 * self.m_max]
        flags = x_t[:, 2 * self.m_max :]

        flags_exp = flags[:, None, :].expand(b_sz, self.m_max, 2)
        slot_feats = torch.cat([d_bits.unsqueeze(-1), v_mask.unsqueeze(-1), flags_exp], dim=-1)
        slot_inp = F.gelu(self.slot_in_proj(slot_feats))
        log_inp = F.gelu(self.logical_in_proj(torch.cat([d_bits, flags], dim=-1))).unsqueeze(1)
        inp = torch.cat([slot_inp, log_inp], dim=1) + slot_static

        work = prev_tokens + inp
        for k in range(loops):
            step_emb = self.loop_step_embed.weight[min(k, 15)].view(1, 1, self.d_tok)
            work = work + step_emb
            for blk in self.blocks:
                work = blk(work, attn_bias)

        next_flat = self.slot_gru(
            work.reshape(b_sz * self.num_tokens, self.d_tok),
            prev_tokens.reshape(b_sz * self.num_tokens, self.d_tok),
        )
        return next_flat.reshape(b_sz, self.num_tokens, self.d_tok)

    def _readout(self, tokens: torch.Tensor) -> torch.Tensor:
        spatial = tokens[:, :-1, :]  # (B, m_max, D)
        logical = tokens[:, -1, :]  # (B, D)
        w = F.softmax(self.spatial_pool_weights(spatial), dim=1)
        pooled = torch.sum(w * spatial, dim=1)
        return self.head(self.head_norm(torch.cat([logical, pooled], dim=-1))).squeeze(-1)

    def forward_with_states_and_aux(
        self,
        x: torch.Tensor,
        k_loops: int | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        b_sz, t_len, _ = x.shape
        tokens = torch.zeros((b_sz, self.num_tokens, self.d_tok), dtype=x.dtype, device=x.device)
        attn_bias = self._compute_attn_bias()
        slot_static = self.slot_embed + self.coord_proj(self.token_coords).unsqueeze(0)
        states: list[torch.Tensor] = []
        aux_logits: list[torch.Tensor] = []
        for t in range(t_len):
            tokens = self._step_slice(tokens, x[:, t, :], attn_bias, slot_static, k_loops=k_loops)
            states.append(tokens.reshape(b_sz, self.state_dim))
            if t < t_len - 1:
                aux_logits.append(self.aux_head(tokens[:, : self.m_max, :]).squeeze(-1))
        return self._readout(tokens), states, torch.stack(aux_logits, dim=1)

    def forward_with_states(
        self,
        x: torch.Tensor,
        k_loops: int | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        logits, states, _ = self.forward_with_states_and_aux(x, k_loops=k_loops)
        return logits, states

    def forward(self, x: torch.Tensor, k_loops: int | None = None) -> torch.Tensor:
        logits, _, _ = self.forward_with_states_and_aux(x, k_loops=k_loops)
        return logits

    def forward_from_state(
        self,
        state_t_star: torch.Tensor,
        x_suffix: torch.Tensor,
        k_loops: int | None = None,
    ) -> torch.Tensor:
        b_sz = state_t_star.shape[0]
        tokens = state_t_star.reshape(b_sz, self.num_tokens, self.d_tok)
        attn_bias = self._compute_attn_bias()
        slot_static = self.slot_embed + self.coord_proj(self.token_coords).unsqueeze(0)
        for r in range(x_suffix.shape[1]):
            tokens = self._step_slice(tokens, x_suffix[:, r, :], attn_bias, slot_static, k_loops=k_loops)
        return self._readout(tokens)
