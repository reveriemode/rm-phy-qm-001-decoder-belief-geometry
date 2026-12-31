"""Neural QEC decoder architectures with explicit Markovian and KV-prefix intervention hooks."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class GRUDecoder(nn.Module):
    """1-layer Markovian GRU syndrome decoder."""

    arch_name = "gru"
    is_markov_bottleneck = True

    def __init__(self, input_dim: int, d_model: int = 128) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.state_dim = d_model
        self.in_proj = nn.Linear(input_dim, d_model)
        self.gru_cell = nn.GRUCell(d_model, d_model)
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward_with_states(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """x: (B, T, input_dim) -> (logits (B,), states list of length T each (B, D))."""
        b_sz, t_len, _ = x.shape
        h = torch.zeros((b_sz, self.d_model), dtype=x.dtype, device=x.device)
        states: list[torch.Tensor] = []
        proj = F.gelu(self.in_proj(x))
        for t in range(t_len):
            h = self.gru_cell(proj[:, t, :], h)
            states.append(h)
        logits = self.head(self.head_norm(h)).squeeze(-1)
        return logits, states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_states(x)
        return logits

    def forward_from_state(self, state_t_star: torch.Tensor, x_suffix: torch.Tensor) -> torch.Tensor:
        """Resume decoding from Markov state s_{t*} on x_suffix (B, R - t*, input_dim)."""
        h = state_t_star
        proj = F.gelu(self.in_proj(x_suffix))
        for r in range(x_suffix.shape[1]):
            h = self.gru_cell(proj[:, r, :], h)
        return self.head(self.head_norm(h)).squeeze(-1)


class SharedTransformerBlock(nn.Module):
    """Pre-LN Transformer block used iteratively inside StatePassingLoopedTransformer."""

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
        tokens = tokens + self.ffn(self.ln2(tokens))
        return tokens


class StatePassingLoopedTransformer(nn.Module):
    """Markovian Recurrent-Depth Looped Transformer (AlphaQubit-style spatial+logical state tokens).
    At each slice t, maintains M = m_max + 1 tokens of width d_tok (state_dim = M * d_tok),
    injects slice observations per spatial slot, and iterates ONE weight-tied Transformer block
    K times with zero attention to past slices < t.
    """

    arch_name = "looped_tf"
    is_markov_bottleneck = True

    def __init__(
        self,
        m_max: int,
        d_tok: int = 24,
        n_heads: int = 4,
        k_loops: int = 3,
    ) -> None:
        super().__init__()
        self.m_max = m_max
        self.num_tokens = m_max + 1  # m_max spatial stabilizer slots + 1 logical summary slot
        self.d_tok = d_tok
        self.k_loops = k_loops
        self.state_dim = self.num_tokens * d_tok

        self.init_state = nn.Parameter(torch.zeros(1, self.num_tokens, d_tok))
        self.slot_embed = nn.Parameter(torch.randn(1, self.num_tokens, d_tok) * 0.02)
        # Per-slot input features: [detector_bit, valid_mask, is_init, is_final] -> 4 dims
        self.slot_in_proj = nn.Linear(4, d_tok)
        self.logical_in_proj = nn.Linear(2, d_tok)
        self.input_gate = nn.Linear(2 * d_tok, d_tok)
        self.loop_step_embed = nn.Embedding(16, d_tok)
        self.shared_block = SharedTransformerBlock(d_tok=d_tok, n_heads=n_heads, mlp_ratio=3)
        self.state_norm = nn.LayerNorm(d_tok)
        self.head = nn.Linear(d_tok * 2, 1)

    def _inject_slice(self, prev_tokens: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        """x_t: (B, 2 * m_max + 2) -> updated initial tokens (B, M, d_tok)."""
        b_sz = x_t.shape[0]
        d_bits = x_t[:, : self.m_max]  # (B, m_max)
        v_mask = x_t[:, self.m_max : 2 * self.m_max]  # (B, m_max)
        flags = x_t[:, 2 * self.m_max :]  # (B, 2) [is_init, is_final]

        flags_exp = flags[:, None, :].expand(b_sz, self.m_max, 2)
        slot_feats = torch.cat([d_bits.unsqueeze(-1), v_mask.unsqueeze(-1), flags_exp], dim=-1)
        slot_inp = self.slot_in_proj(slot_feats)  # (B, m_max, d_tok)
        log_inp = self.logical_in_proj(flags).unsqueeze(1)  # (B, 1, d_tok)
        inp = torch.cat([slot_inp, log_inp], dim=1) + self.slot_embed

        gate = torch.sigmoid(self.input_gate(torch.cat([prev_tokens, inp], dim=-1)))
        return prev_tokens + gate * inp

    def _step_slice(
        self,
        prev_tokens: torch.Tensor,
        x_t: torch.Tensor,
        k_loops: int | None = None,
    ) -> torch.Tensor:
        loops = self.k_loops if k_loops is None else k_loops
        tokens = self._inject_slice(prev_tokens, x_t)
        for k in range(loops):
            step_emb = self.loop_step_embed.weight[min(k, 15)].view(1, 1, self.d_tok)
            tokens = self.shared_block(tokens + step_emb)
        return self.state_norm(tokens)

    def _readout(self, tokens: torch.Tensor) -> torch.Tensor:
        logical_tok = tokens[:, -1, :]
        mean_spatial = tokens[:, :-1, :].mean(dim=1)
        return self.head(torch.cat([logical_tok, mean_spatial], dim=-1)).squeeze(-1)

    def forward_with_states(
        self,
        x: torch.Tensor,
        k_loops: int | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        b_sz, t_len, _ = x.shape
        tokens = self.init_state.expand(b_sz, self.num_tokens, self.d_tok)
        states: list[torch.Tensor] = []
        for t in range(t_len):
            tokens = self._step_slice(tokens, x[:, t, :], k_loops=k_loops)
            states.append(tokens.reshape(b_sz, self.state_dim))
        return self._readout(tokens), states

    def forward(self, x: torch.Tensor, k_loops: int | None = None) -> torch.Tensor:
        logits, _ = self.forward_with_states(x, k_loops=k_loops)
        return logits

    def forward_from_state(
        self,
        state_t_star: torch.Tensor,
        x_suffix: torch.Tensor,
        k_loops: int | None = None,
    ) -> torch.Tensor:
        b_sz = state_t_star.shape[0]
        tokens = state_t_star.reshape(b_sz, self.num_tokens, self.d_tok)
        for r in range(x_suffix.shape[1]):
            tokens = self._step_slice(tokens, x_suffix[:, r, :], k_loops=k_loops)
        return self._readout(tokens)


def apply_rope(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotary positional embeddings on q, k of shape (B, H, T, head_dim)."""
    t_len = q.shape[2]
    d_h = q.shape[3]
    half = d_h // 2
    positions = torch.arange(t_len, device=q.device, dtype=q.dtype)[:, None]
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, device=q.device, dtype=q.dtype)[None, :] / max(half, 1)
    )
    angles = positions * freqs  # (T, half)
    cos = torch.cos(angles)[None, None, :, :]
    sin = torch.sin(angles)[None, None, :, :]

    def _rot(v: torch.Tensor) -> torch.Tensor:
        v1, v2 = v[..., :half], v[..., half : 2 * half]
        return torch.cat([v1 * cos - v2 * sin, v1 * sin + v2 * cos], dim=-1)

    return _rot(q), _rot(k)


class RoPECausalLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Linear(d_model * 3, d_model),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b_sz, t_len, d_m = h.shape
        u = self.ln1(h)
        qkv = self.qkv(u).reshape(b_sz, t_len, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q, k = apply_rope(q, k)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_merged = attn.transpose(1, 2).reshape(b_sz, t_len, d_m)
        h = h + self.out_proj(attn_merged)
        h = h + self.ffn(self.ln2(h))
        return h


class UntiedCausalTransformer(nn.Module):
    """Untied Causal Transformer with RoPE over time slices 0..R (distributed KV-history contrast)."""

    arch_name = "causal_tf"
    is_markov_bottleneck = False

    def __init__(self, input_dim: int, d_model: int = 128, n_layers: int = 3, n_heads: int = 4) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.n_layers = n_layers
        self.state_dim = d_model
        self.in_proj = nn.Linear(input_dim, d_model)
        self.layers = nn.ModuleList([RoPECausalLayer(d_model, n_heads) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward_all_layers(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return logits (B,) and per-layer hidden tensors [h^{(0)}, ..., h^{(L)}] each (B, T, D)."""
        h = F.gelu(self.in_proj(x))
        layer_acts = [h]
        for layer in self.layers:
            h = layer(h)
            layer_acts.append(h)
        logits = self.head(self.final_norm(h[:, -1, :])).squeeze(-1)
        return logits, layer_acts

    def forward_with_states(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        logits, layer_acts = self.forward_all_layers(x)
        top = layer_acts[-1]
        states = [top[:, t, :] for t in range(top.shape[1])]
        return logits, states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_all_layers(x)
        return logits

    def forward_with_intervention(
        self,
        x_recipient: torch.Tensor,
        donor_layer_acts: list[torch.Tensor],
        t_star: int,
        mode: str = "single_token_all_layers",
    ) -> torch.Tensor:
        """Contrast single-token patching at t* (KV bypass!) vs full-prefix KV/activation swap (0..t*)."""
        h = F.gelu(self.in_proj(x_recipient))
        if mode == "full_prefix_all_layers":
            h = torch.cat([donor_layer_acts[0][:, : t_star + 1, :], h[:, t_star + 1 :, :]], dim=1)
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if mode == "full_prefix_all_layers":
                h = torch.cat([donor_layer_acts[idx + 1][:, : t_star + 1, :], h[:, t_star + 1 :, :]], dim=1)
            elif mode == "single_token_all_layers":
                h = h.clone()
                h[:, t_star, :] = donor_layer_acts[idx + 1][:, t_star, :]
        return self.head(self.final_norm(h[:, -1, :])).squeeze(-1)

    def forward_patch_at_layer(
        self,
        x_recipient: torch.Tensor,
        t_star: int,
        patched_vec: torch.Tensor,
        layer_idx: int = 1,
    ) -> torch.Tensor:
        """Overwrite ONLY token t* at intermediate layer `layer_idx` (default layer 1 before final layer 2),
        leaving tokens 0..t*-1 intact so final layer can still attend directly around token t*!
        """
        h = F.gelu(self.in_proj(x_recipient))
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if idx == layer_idx:
                h = h.clone()
                h[:, t_star, :] = patched_vec
        return self.head(self.final_norm(h[:, -1, :])).squeeze(-1)


class GatedLoopedTransformer(nn.Module):
    """AlphaQubit-inspired Gated Recurrent-Depth Looped Transformer (post-hoc mechanistic ablation).
    Tests whether replacing purely additive inter-round accumulation with a multiplicative per-slot
    GRU reset/update gate after K weight-tied spatial self-attention loops unlocks F_2 parity tracking
    and exact linear belief geometry under delayed 1-bit supervision.
    """

    arch_name = "gated_looped_tf"
    is_markov_bottleneck = True

    def __init__(
        self,
        m_max: int,
        d_tok: int = 32,
        n_heads: int = 4,
        k_loops: int = 3,
    ) -> None:
        super().__init__()
        self.m_max = m_max
        self.num_tokens = m_max + 1
        self.d_tok = d_tok
        self.k_loops = k_loops
        self.state_dim = self.num_tokens * d_tok

        # Orthogonal distinct slot embeddings so spatial attention distinguishes stabilizers from step 1
        slot_init = torch.empty(self.num_tokens, d_tok)
        nn.init.orthogonal_(slot_init)
        self.slot_embed = nn.Parameter(slot_init.unsqueeze(0) * 0.25)

        self.slot_in_proj = nn.Linear(4, d_tok)
        self.logical_in_proj = nn.Linear(2 + m_max, d_tok)
        self.loop_step_embed = nn.Embedding(16, d_tok)
        self.shared_block = SharedTransformerBlock(d_tok=d_tok, n_heads=n_heads, mlp_ratio=3)
        # Multiplicative per-slot reset & update gate across rounds (enables parity sign flips)
        self.slot_gru = nn.GRUCell(d_tok, d_tok)
        self.head_norm = nn.LayerNorm(self.state_dim)
        self.head = nn.Linear(self.state_dim, 1)

    def _step_slice(
        self,
        prev_tokens: torch.Tensor,
        x_t: torch.Tensor,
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
        inp = torch.cat([slot_inp, log_inp], dim=1) + self.slot_embed

        # Run K weight-tied spatial Transformer message-passing loops conditioning on (prev_tokens + inp)
        work = prev_tokens + inp
        for k in range(loops):
            step_emb = self.loop_step_embed.weight[min(k, 15)].view(1, 1, self.d_tok)
            work = self.shared_block(work + step_emb)

        # Multiplicative per-slot GRU state update across rounds
        next_flat = self.slot_gru(
            work.reshape(b_sz * self.num_tokens, self.d_tok),
            prev_tokens.reshape(b_sz * self.num_tokens, self.d_tok),
        )
        return next_flat.reshape(b_sz, self.num_tokens, self.d_tok)

    def _readout(self, tokens: torch.Tensor) -> torch.Tensor:
        flat = tokens.reshape(tokens.shape[0], self.state_dim)
        return self.head(self.head_norm(flat)).squeeze(-1)

    def forward_with_states(
        self,
        x: torch.Tensor,
        k_loops: int | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        b_sz, t_len, _ = x.shape
        tokens = torch.zeros((b_sz, self.num_tokens, self.d_tok), dtype=x.dtype, device=x.device)
        states: list[torch.Tensor] = []
        for t in range(t_len):
            tokens = self._step_slice(tokens, x[:, t, :], k_loops=k_loops)
            states.append(tokens.reshape(b_sz, self.state_dim))
        return self._readout(tokens), states

    def forward(self, x: torch.Tensor, k_loops: int | None = None) -> torch.Tensor:
        logits, _ = self.forward_with_states(x, k_loops=k_loops)
        return logits

    def forward_from_state(
        self,
        state_t_star: torch.Tensor,
        x_suffix: torch.Tensor,
        k_loops: int | None = None,
    ) -> torch.Tensor:
        b_sz = state_t_star.shape[0]
        tokens = state_t_star.reshape(b_sz, self.num_tokens, self.d_tok)
        for r in range(x_suffix.shape[1]):
            tokens = self._step_slice(tokens, x_suffix[:, r, :], k_loops=k_loops)
        return self._readout(tokens)


def build_decoder(arch: str, input_dim: int, m_max: int, d_model: int = 128, k_loops: int = 3) -> nn.Module:
    if arch == "gru":
        return GRUDecoder(input_dim=input_dim, d_model=d_model)
    if arch == "looped_tf":
        d_tok = max(16, (d_model // 4) // 4 * 4 + 8)  # 24 when d_model=128 -> state_dim=216
        if d_model == 128:
            d_tok = 24
        return StatePassingLoopedTransformer(m_max=m_max, d_tok=d_tok, n_heads=4, k_loops=k_loops)
    if arch == "gated_looped_tf":
        return GatedLoopedTransformer(m_max=m_max, d_tok=32, n_heads=4, k_loops=k_loops)
    if arch == "causal_tf":
        return UntiedCausalTransformer(input_dim=input_dim, d_model=d_model, n_layers=3, n_heads=4)
    raise ValueError(f"Unknown architecture: {arch}")
