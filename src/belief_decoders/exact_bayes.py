"""Exact Markovian DetectorErrorModel Bayesian filters (Direct XOR & FWHT) and PyMatching baselines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pymatching
import stim

from .circuits import DetectorLayout


def fwht_1d(arr: np.ndarray) -> np.ndarray:
    """In-place style 1D Fast Walsh-Hadamard Transform over length 2^k."""
    out = arr.astype(np.float64, copy=True)
    n = out.shape[0]
    h = 1
    while h < n:
        out = out.reshape(-1, 2, h)
        x = out[:, 0, :].copy()
        y = out[:, 1, :].copy()
        out[:, 0, :] = x + y
        out[:, 1, :] = x - y
        out = out.reshape(n)
        h <<= 1
    return out


@dataclass(frozen=True)
class MechanismRecord:
    prob: float
    detectors: tuple[int, ...]
    logical_flip: int


def parse_dem_mechanisms(
    circuit: stim.Circuit,
    decompose_errors: bool = False,
) -> tuple[stim.DetectorErrorModel, list[MechanismRecord]]:
    """Extract all atomic independent fault mechanisms from a flattened Stim DEM.
    Note: When decompose_errors=True, Stim separates hyperedges into `^`-delimited
    graphlike components inside a single error instruction whose XOR equals the full
    fault! To obtain the true Graphlike-Bayes approximation (independent decomposed
    graphlike edges matching MWPM's graph assumption), we split on target_separator `^`
    when decompose_errors=True, and keep the full joint mechanism when decompose_errors=False!
    """
    dem = circuit.detector_error_model(
        decompose_errors=decompose_errors,
        approximate_disjoint_errors=True,
    ).flattened()
    records: list[MechanismRecord] = []
    for inst in dem:
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        targets = inst.targets_copy()
        if not decompose_errors:
            det_set: set[int] = set()
            l_flip = 0
            for t in targets:
                if t.is_relative_detector_id():
                    if t.val in det_set:
                        det_set.remove(t.val)
                    else:
                        det_set.add(t.val)
                elif t.is_logical_observable_id():
                    l_flip ^= 1
            records.append(MechanismRecord(prob=p, detectors=tuple(sorted(det_set)), logical_flip=l_flip))
        else:
            # Split `^`-separated graphlike components into independent mechanisms of probability p
            comp_dets: set[int] = set()
            comp_l = 0
            for t in targets:
                if t.is_separator():
                    if comp_dets or comp_l:
                        records.append(
                            MechanismRecord(prob=p, detectors=tuple(sorted(comp_dets)), logical_flip=comp_l)
                        )
                    comp_dets = set()
                    comp_l = 0
                elif t.is_relative_detector_id():
                    if t.val in comp_dets:
                        comp_dets.remove(t.val)
                    else:
                        comp_dets.add(t.val)
                elif t.is_logical_observable_id():
                    comp_l ^= 1
            if comp_dets or comp_l:
                records.append(
                    MechanismRecord(prob=p, detectors=tuple(sorted(comp_dets)), logical_flip=comp_l)
                )
    return dem, records


class ExactDEMFilter:
    """Exact online Bayesian belief filter and backward likelihood filter over a Stim DEM."""

    def __init__(
        self,
        layout: DetectorLayout,
        mechanisms: list[MechanismRecord],
        method: str = "direct_xor",
    ) -> None:
        self.layout = layout
        self.mechanisms = mechanisms
        self.num_slices = layout.num_slices
        self.slice_widths = [len(d) for d in layout.slice_det_ids]

        # Partition mechanisms by earliest slice t_min (0-detector mechanisms go to slice 0)
        per_slice_mechs: list[list[MechanismRecord]] = [[] for _ in range(self.num_slices)]
        for m in mechanisms:
            if not m.detectors:
                per_slice_mechs[0].append(m)
                continue
            slices = [layout.det_to_slice_and_local[d][0] for d in m.detectors]
            t_min, t_max = min(slices), max(slices)
            if t_max - t_min > 1:
                raise ValueError(f"Markov assumption violated: span {t_max - t_min} > 1 for {m}")
            per_slice_mechs[t_min].append(m)

        self.kernels: list[np.ndarray] = []
        for t in range(self.num_slices):
            m_curr = self.slice_widths[t]
            m_next = self.slice_widths[t + 1] if t + 1 < self.num_slices else 0
            if method == "direct_xor":
                j_t = self._build_kernel_direct_xor(t, m_curr, m_next, per_slice_mechs[t])
            elif method == "fwht":
                j_t = self._build_kernel_fwht(t, m_curr, m_next, per_slice_mechs[t])
            else:
                raise ValueError(f"Unknown method: {method}")
            self.kernels.append(j_t)

    @classmethod
    def from_circuit(
        cls,
        circuit: stim.Circuit,
        layout: DetectorLayout,
        decompose_errors: bool = False,
        method: str = "direct_xor",
    ) -> ExactDEMFilter:
        _, mechs = parse_dem_mechanisms(circuit, decompose_errors=decompose_errors)
        return cls(layout=layout, mechanisms=mechs, method=method)

    def _mech_bitmask(self, t: int, m_curr: int, m_next: int, mech: MechanismRecord) -> int:
        mask = (mech.logical_flip & 1) << (m_curr + m_next)
        for d_id in mech.detectors:
            r, loc = self.layout.det_to_slice_and_local[d_id]
            if r == t:
                mask ^= 1 << loc
            elif r == t + 1:
                mask ^= 1 << (m_curr + loc)
            else:
                raise ValueError(f"Unexpected slice {r} for mechanism anchored at {t}")
        return mask

    def _build_kernel_direct_xor(
        self,
        t: int,
        m_curr: int,
        m_next: int,
        mechs: list[MechanismRecord],
    ) -> np.ndarray:
        """Exact non-negative sequential Bernoulli XOR convolution."""
        nbits = m_curr + m_next + 1
        size = 1 << nbits
        dist = np.zeros(size, dtype=np.float64)
        dist[0] = 1.0
        idx = np.arange(size, dtype=np.int32)
        for mech in mechs:
            mask = self._mech_bitmask(t, m_curr, m_next, mech)
            if mask == 0:
                continue
            p = mech.prob
            dist = (1.0 - p) * dist + p * dist[idx ^ mask]
        # Reshape [logical (2), next (2^m_next), curr (2^m_curr)] -> [curr, next, logical]
        return dist.reshape(2, 1 << m_next, 1 << m_curr).transpose(2, 1, 0).copy()

    def _build_kernel_fwht(
        self,
        t: int,
        m_curr: int,
        m_next: int,
        mechs: list[MechanismRecord],
    ) -> np.ndarray:
        """Fast Walsh-Hadamard spectral convolution (for cross-check unit tests)."""
        nbits = m_curr + m_next + 1
        size = 1 << nbits
        spectrum = np.ones(size, dtype=np.float64)
        idx = np.arange(size, dtype=np.uint32)
        for mech in mechs:
            mask = np.uint32(self._mech_bitmask(t, m_curr, m_next, mech))
            if mask == 0:
                continue
            odd = (np.bitwise_count(idx & mask) & 1).astype(np.float64)
            spectrum *= 1.0 - 2.0 * mech.prob * odd
        dist = fwht_1d(spectrum) / float(size)
        return dist.reshape(2, 1 << m_next, 1 << m_curr).transpose(2, 1, 0).copy()

    def step_forward(self, belief: np.ndarray, obs_t: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Advance belief b_{t-1} (B, 2^m_t, 2) by one slice t given obs_t (B,) int32.
        Returns normalized b_t (B, 2^m_{t+1}, 2) and slice likelihood Z_t (B,).
        """
        j_t = self.kernels[t]  # (C, N_next, 2)
        c_dim = j_t.shape[0]
        batch = belief.shape[0]
        xor_idx = obs_t[:, None] ^ np.arange(c_dim, dtype=np.int32)[None, :]
        b_shift = belief[np.arange(batch)[:, None], xor_idx, :]  # (B, C, 2)

        b_next = np.empty((batch, j_t.shape[1], 2), dtype=np.float64)
        b_next[:, :, 0] = b_shift[:, :, 0] @ j_t[:, :, 0] + b_shift[:, :, 1] @ j_t[:, :, 1]
        b_next[:, :, 1] = b_shift[:, :, 0] @ j_t[:, :, 1] + b_shift[:, :, 1] @ j_t[:, :, 0]

        z_t = np.sum(b_next, axis=(1, 2))
        if np.any(z_t <= 1e-300):
            raise RuntimeError(f"Zero-probability syndrome encountered at slice {t}")
        b_next /= z_t[:, None, None]
        return b_next, z_t

    def backward_suffix_likelihoods(
        self,
        suffix_bitmasks: np.ndarray,
        t_star: int,
    ) -> np.ndarray:
        """Given M suffix observations for slices t_star+1 .. R of shape (M, R - t_star),
        compute exact backward likelihood tensor alpha of shape (M, 2^{m_{t_star+1}}, 2),
        where alpha[k, pi, delta_L] = P(d_{t_star+1:R}^{(k)}, L_{>t_star} = delta_L | pi_{t_star->t_star+1} = pi).
        """
        m_panel = suffix_bitmasks.shape[0]
        alpha = np.zeros((m_panel, 1, 2), dtype=np.float64)
        alpha[:, 0, 0] = 1.0  # At end of slice R (m_{R+1} = 0), delta_L = 0 initially

        for r in range(self.num_slices - 1, t_star, -1):
            j_r = self.kernels[r]  # (2^m_r, 2^m_{r+1}, 2)
            c_dim = j_r.shape[0]
            obs_r = suffix_bitmasks[:, r - (t_star + 1)]  # (M,)

            # Contract j_r over next-state pi_{r+1}:
            # msg[delta_curr, k, l_total] = sum_{pi_next} j_r[delta_curr, pi_next, 0]*alpha[k, pi_next, l_total]
            #                             + j_r[delta_curr, pi_next, 1]*alpha[k, pi_next, l_total^1]
            # alpha[:, :, 0] is (M, N_next), j_r[:, :, 0] is (C, N_next) -> alpha @ j_r.T gives (M, C)!
            msg0 = alpha[:, :, 0] @ j_r[:, :, 0].T + alpha[:, :, 1] @ j_r[:, :, 1].T  # (M, C)
            msg1 = alpha[:, :, 1] @ j_r[:, :, 0].T + alpha[:, :, 0] @ j_r[:, :, 1].T  # (M, C)

            # Since delta_curr = obs_r ^ pi_r:
            xor_idx = obs_r[:, None] ^ np.arange(c_dim, dtype=np.int32)[None, :]
            row_idx = np.arange(m_panel)[:, None]
            alpha_prev = np.empty((m_panel, c_dim, 2), dtype=np.float64)
            alpha_prev[:, :, 0] = msg0[row_idx, xor_idx]
            alpha_prev[:, :, 1] = msg1[row_idx, xor_idx]
            alpha = alpha_prev

        return alpha

    @staticmethod
    def future_panel_log_odds(
        belief_t: np.ndarray,
        alpha_panel: np.ndarray,
        clip_val: float = 8.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Given belief_t (N, S_pi, 2) and backward suffix likelihoods alpha_panel (M, S_pi, 2),
        compute gauge-invariant conditional probabilities P(L=1 | b_t, suffix_k) (N, M)
        and clipped log-odds f_t (N, M).
        """
        p1 = belief_t[:, :, 0] @ alpha_panel[:, :, 1].T + belief_t[:, :, 1] @ alpha_panel[:, :, 0].T
        p0 = belief_t[:, :, 0] @ alpha_panel[:, :, 0].T + belief_t[:, :, 1] @ alpha_panel[:, :, 1].T
        denom = np.maximum(p0 + p1, 1e-300)
        probs = np.clip(p1 / denom, 1e-12, 1.0 - 1e-12)
        log_odds = np.clip(np.log(probs / (1.0 - probs)), -clip_val, clip_val)
        return probs.astype(np.float32), log_odds.astype(np.float32)

    def predict_final_posterior(
        self,
        slice_bitmasks: np.ndarray,
        chunk_size: int = 2048,
    ) -> np.ndarray:
        """Stream shots in chunks and return exact P(L=1 | d_{0:R}) of shape (N,) float64."""
        n_shots = slice_bitmasks.shape[0]
        out = np.empty(n_shots, dtype=np.float64)
        m0 = 1 << self.slice_widths[0]
        for start in range(0, n_shots, chunk_size):
            end = min(start + chunk_size, n_shots)
            b = np.zeros((end - start, m0, 2), dtype=np.float64)
            b[:, 0, 0] = 1.0
            for t in range(self.num_slices):
                b, _ = self.step_forward(b, slice_bitmasks[start:end, t], t)
            out[start:end] = b[:, 0, 1]
        return out

    def extract_round_beliefs(
        self,
        slice_bitmasks: np.ndarray,
        target_slices: list[int],
        chunk_size: int = 2048,
    ) -> dict[int, np.ndarray]:
        """Return exact belief tensors b_t (N, 2^{m_{t+1}}, 2) float32 for requested slices."""
        wanted = set(target_slices)
        max_t = max(wanted)
        n_shots = slice_bitmasks.shape[0]
        results: dict[int, np.ndarray] = {}
        for t in wanted:
            m_next = 1 << (self.slice_widths[t + 1] if t + 1 < self.num_slices else 0)
            results[t] = np.empty((n_shots, m_next, 2), dtype=np.float32)

        m0 = 1 << self.slice_widths[0]
        for start in range(0, n_shots, chunk_size):
            end = min(start + chunk_size, n_shots)
            b = np.zeros((end - start, m0, 2), dtype=np.float64)
            b[:, 0, 0] = 1.0
            for t in range(max_t + 1):
                b, _ = self.step_forward(b, slice_bitmasks[start:end, t], t)
                if t in wanted:
                    results[t][start:end] = b.astype(np.float32)
        return results


def summarize_belief_slice(
    belief_t: np.ndarray,
    alpha_panel: np.ndarray | None = None,
    log_odds_clip: float = 6.0,
) -> dict[str, np.ndarray]:
    """Compute compact belief targets from b_t of shape (N, 2^{m_{t+1}}, 2):
    - p_logical: (N,) P(ell_t = 1 | d_{0:t})
    - lambda_logical: (N,) clamped log-odds in [-log_odds_clip, +log_odds_clip]
    - entropy_bits: (N,) Shannon entropy H(b_t) in bits
    - hellinger: (N, 2 * 2^{m_{t+1}}) sqrt(b_t) over simplex
    - carry_marginals: (N, m_{t+1}) marginal probabilities q_{t, j}
    - future_probs / future_log_odds: (N, M) if alpha_panel provided
    """
    b64 = np.maximum(belief_t.astype(np.float64), 0.0)
    b64 /= np.maximum(np.sum(b64, axis=(1, 2), keepdims=True), 1e-300)

    p_log = np.clip(np.sum(b64[:, :, 1], axis=1), 1e-12, 1.0 - 1e-12)
    lam_log = np.clip(np.log(p_log / (1.0 - p_log)), -log_odds_clip, log_odds_clip)

    flat = b64.reshape(b64.shape[0], -1)
    safe_flat = np.where(flat > 1e-300, flat, 1.0)
    entropy = -np.sum(np.where(flat > 1e-300, flat * np.log2(safe_flat), 0.0), axis=1)
    hellinger = np.sqrt(flat).astype(np.float32)

    n_states_pi = b64.shape[1]
    m_bits = round(np.log2(n_states_pi)) if n_states_pi > 1 else 0
    pi_marginal_dist = np.sum(b64, axis=2)  # (N, 2^m_bits)
    carry_q = np.zeros((b64.shape[0], m_bits), dtype=np.float32)
    if m_bits > 0:
        state_idx = np.arange(n_states_pi, dtype=np.int32)
        for bit in range(m_bits):
            mask = ((state_idx >> bit) & 1).astype(np.float64)
            carry_q[:, bit] = (pi_marginal_dist @ mask).astype(np.float32)

    out: dict[str, np.ndarray] = {
        "p_logical": p_log.astype(np.float32),
        "lambda_logical": lam_log.astype(np.float32),
        "entropy_bits": entropy.astype(np.float32),
        "hellinger": hellinger,
        "carry_marginals": carry_q,
    }
    if alpha_panel is not None:
        f_probs, f_lo = ExactDEMFilter.future_panel_log_odds(b64, alpha_panel, clip_val=8.0)
        out["future_probs"] = f_probs
        out["future_log_odds"] = f_lo
    return out


class MWPMBaseline:
    """Standard and two-pass Correlated Minimum-Weight Perfect Matching via PyMatching v2.3+."""

    def __init__(self, circuit: stim.Circuit) -> None:
        dem_graph = circuit.detector_error_model(
            decompose_errors=True,
            approximate_disjoint_errors=True,
        )
        self.matcher_std = pymatching.Matching.from_detector_error_model(
            dem_graph,
            enable_correlations=False,
        )
        self.matcher_corr = pymatching.Matching.from_detector_error_model(
            dem_graph,
            enable_correlations=True,
        )

    def decode_std(self, raw_dets: np.ndarray) -> np.ndarray:
        preds = self.matcher_std.decode_batch(raw_dets)
        return preds[:, 0].astype(np.uint8)

    def decode_corr(self, raw_dets: np.ndarray) -> np.ndarray:
        preds = self.matcher_corr.decode_batch(raw_dets, enable_correlations=True)
        return preds[:, 0].astype(np.uint8)
