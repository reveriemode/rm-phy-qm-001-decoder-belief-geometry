"""Unit test suite for K0 mathematical exactness, splice equivalence, and LEACE geometry."""

from __future__ import annotations

import numpy as np
import torch

from belief_decoders.circuits import CircuitSpec, build_circuit, extract_layout, sample_batch
from belief_decoders.exact_bayes import ExactDEMFilter, MechanismRecord, parse_dem_mechanisms
from belief_decoders.interventions import fit_leace_oblique_projector
from belief_decoders.models import GatedLoopedTransformer, GRUDecoder, StatePassingLoopedTransformer
from belief_decoders.spatial_models import (
    SpatialGatedDecoder,
    build_willow_layout_and_three_rung_mechs,
)


def _brute_force_joint_distribution(
    num_detectors: int,
    mechs: list[MechanismRecord],
) -> np.ndarray:
    """Exact 2^M enumeration over all mechanism combinations."""
    joint = np.zeros((1 << num_detectors, 2), dtype=np.float64)
    m_len = len(mechs)
    for state in range(1 << m_len):
        prob = 1.0
        dmask = 0
        lbit = 0
        for i, m in enumerate(mechs):
            if (state >> i) & 1:
                prob *= m.prob
                for d in m.detectors:
                    dmask ^= 1 << d
                lbit ^= m.logical_flip
            else:
                prob *= 1.0 - m.prob
        joint[dmask, lbit] += prob
    return joint


def test_50_boundary_subsets_against_brute_force() -> None:
    """K0.1: Across 50 random subsets spanning initial, bulk, and final slices on rep_d3,
    verify BOTH direct_xor and fwht match 2^M exact brute force to < 1e-12 with zero negative probabilities.
    """
    spec = CircuitSpec("repetition_code:memory", distance=3, rounds=3, noise_p=0.05)
    circuit = build_circuit(spec)
    layout = extract_layout(circuit)
    _, all_mechs = parse_dem_mechanisms(circuit, decompose_errors=False)

    # Group mechanisms by earliest slice to force coverage of initial, bulk, and final slices
    by_slice: dict[int, list[MechanismRecord]] = {t: [] for t in range(layout.num_slices)}
    for m in all_mechs:
        t_min = min(layout.det_to_slice_and_local[d][0] for d in m.detectors) if m.detectors else 0
        by_slice[t_min].append(m)

    rng = np.random.default_rng(20261230)
    n_det = layout.num_detectors

    for _ in range(50):
        subset: list[MechanismRecord] = []
        for t in range(layout.num_slices):
            pool = by_slice[t]
            if pool:
                picks = rng.choice(len(pool), size=min(3, len(pool)), replace=False)
                for idx in picks:
                    subset.append(pool[int(idx)])
        subset = subset[:12]

        joint_bf = _brute_force_joint_distribution(n_det, subset)
        filt_xor = ExactDEMFilter(layout=layout, mechanisms=subset, method="direct_xor")
        filt_fwht = ExactDEMFilter(layout=layout, mechanisms=subset, method="fwht")

        for k in filt_xor.kernels:
            assert np.all(k >= 0.0), "Direct XOR kernel produced negative entry!"

        # Check across all 2^n_det observable detector patterns
        slice_masks = np.zeros((1 << n_det, layout.num_slices), dtype=np.int32)
        for dmask in range(1 << n_det):
            for t in range(layout.num_slices):
                obs = 0
                for loc, d_id in enumerate(layout.slice_det_ids[t]):
                    if (dmask >> d_id) & 1:
                        obs |= 1 << loc
                slice_masks[dmask, t] = obs

        # Unnormalized joint trace check
        b_xor = np.zeros((1 << n_det, 1 << len(layout.slice_det_ids[0]), 2), dtype=np.float64)
        b_fwht = np.zeros_like(b_xor)
        b_xor[:, 0, 0] = 1.0
        b_fwht[:, 0, 0] = 1.0
        z_xor_total = np.ones(1 << n_det, dtype=np.float64)
        z_fwht_total = np.ones(1 << n_det, dtype=np.float64)

        for t in range(layout.num_slices):
            j_x = filt_xor.kernels[t]
            j_f = filt_fwht.kernels[t]
            c_dim = j_x.shape[0]
            obs_t = slice_masks[:, t]
            xor_idx = obs_t[:, None] ^ np.arange(c_dim, dtype=np.int32)[None, :]
            rows = np.arange(1 << n_det)[:, None]

            bs_x = b_xor[rows, xor_idx, :]
            bn_x = np.empty((1 << n_det, j_x.shape[1], 2), dtype=np.float64)
            bn_x[:, :, 0] = bs_x[:, :, 0] @ j_x[:, :, 0] + bs_x[:, :, 1] @ j_x[:, :, 1]
            bn_x[:, :, 1] = bs_x[:, :, 0] @ j_x[:, :, 1] + bs_x[:, :, 1] @ j_x[:, :, 0]
            b_xor = bn_x

            bs_f = b_fwht[rows, xor_idx, :]
            bn_f = np.empty((1 << n_det, j_f.shape[1], 2), dtype=np.float64)
            bn_f[:, :, 0] = bs_f[:, :, 0] @ j_f[:, :, 0] + bs_f[:, :, 1] @ j_f[:, :, 1]
            bn_f[:, :, 1] = bs_f[:, :, 0] @ j_f[:, :, 1] + bs_f[:, :, 1] @ j_f[:, :, 0]
            b_fwht = bn_f
            _ = (z_xor_total, z_fwht_total)

        err_xor = float(np.max(np.abs(b_xor[:, 0, :] - joint_bf)))
        err_fwht = float(np.max(np.abs(b_fwht[:, 0, :] - joint_bf)))
        assert err_xor < 1e-12, f"Direct XOR brute-force mismatch: {err_xor}"
        assert err_fwht < 1e-12, f"FWHT brute-force mismatch: {err_fwht}"


def test_forward_backward_duality_on_surface_code() -> None:
    """Verify backward_suffix_likelihoods contracted with mid-circuit b_{t*} equals full forward posterior to < 1e-12."""
    spec = CircuitSpec("surface_code:rotated_memory_z", distance=3, rounds=6, noise_p=0.01)
    circuit = build_circuit(spec)
    layout = extract_layout(circuit)
    filt = ExactDEMFilter.from_circuit(circuit, layout, decompose_errors=False)

    _, _, _, bitmasks = sample_batch(circuit, layout, 64, seed=42)
    p_full = filt.predict_final_posterior(bitmasks)

    t_star = 3
    b_mid = filt.extract_round_beliefs(bitmasks, [t_star])[t_star].astype(np.float64)
    # Recompute b_mid in float64 directly for 1e-12 precision test
    b64 = np.zeros((64, 1 << len(layout.slice_det_ids[0]), 2), dtype=np.float64)
    b64[:, 0, 0] = 1.0
    for t in range(t_star + 1):
        b64, _ = filt.step_forward(b64, bitmasks[:, t], t)
    _ = b_mid

    alpha = filt.backward_suffix_likelihoods(bitmasks[:, t_star + 1 :], t_star=t_star)
    # Diagonal elements (each shot paired with its own suffix)
    p1 = np.sum(b64[:, :, 0] * alpha[:, :, 1] + b64[:, :, 1] * alpha[:, :, 0], axis=1)
    p0 = np.sum(b64[:, :, 0] * alpha[:, :, 0] + b64[:, :, 1] * alpha[:, :, 1], axis=1)
    p_dual = p1 / (p0 + p1)
    assert float(np.max(np.abs(p_full - p_dual))) < 1e-12


def test_markov_splice_equivalence_gru_and_looped_tf() -> None:
    """K0.3: Full-state patch at t* must reproduce logits of spliced [prefix_B, suffix_A] run to < 1e-5."""
    torch.manual_seed(99)
    b_sz, t_len, m_max = 16, 7, 8
    in_dim = 2 * m_max + 2
    t_star = 3

    x_a = torch.randn(b_sz, t_len, in_dim)
    x_b = torch.randn(b_sz, t_len, in_dim)
    x_spliced = torch.cat([x_b[:, : t_star + 1, :], x_a[:, t_star + 1 :, :]], dim=1)

    for model in [
        GRUDecoder(input_dim=in_dim, d_model=64),
        StatePassingLoopedTransformer(m_max=m_max, d_tok=16, n_heads=4, k_loops=3),
        GatedLoopedTransformer(m_max=m_max, d_tok=16, n_heads=4, k_loops=3),
    ]:
        model.eval()
        with torch.no_grad():
            _, states_b = model.forward_with_states(x_b)
            logits_patched = model.forward_from_state(states_b[t_star], x_a[:, t_star + 1 :, :])
            logits_spliced = model(x_spliced)
        max_diff = float(torch.max(torch.abs(logits_patched - logits_spliced)).item())
        assert max_diff < 1e-5, f"{model.arch_name} splice leak: {max_diff}"


def test_leace_oblique_projector_properties() -> None:
    """Verify idempotence P_obl^2 = P_obl, exact readout swap W_dec P_obl = W_dec, and zero collateral damage."""
    rng = np.random.default_rng(7)
    n, d, r = 1000, 32, 5
    # Create anisotropic correlated hidden states
    a_mix = rng.standard_normal((d, d))
    h = rng.standard_normal((n, d)) @ a_mix
    u = h[:, :r] @ rng.standard_normal((r, r)) + 0.05 * rng.standard_normal((n, r))

    fit = fit_leace_oblique_projector(h, u, ridge_gamma=1e-2)
    p = fit.p_obl
    assert float(np.max(np.abs(p @ p - p))) < 1e-9, "P_obl is not idempotent!"
    assert float(np.max(np.abs(fit.w_dec @ p - fit.w_dec))) < 1e-9, "W_dec P_obl != W_dec!"

    # Any vector v orthogonal to Sigma_hu must satisfy v^T P_obl = 0 (zero collateral damage!)
    hc = h - np.mean(h, axis=0)
    uc = u - np.mean(u, axis=0)
    sigma_hu = (hc.T @ uc) / float(n)
    _, _, vt = np.linalg.svd(sigma_hu.T, full_matrices=True)
    null_basis = vt[r:, :]  # (d - r, d) orthogonal to col(Sigma_hu)
    collateral = float(np.max(np.abs(null_basis @ p)))
    assert collateral < 1e-9, f"LEACE collateral damage nonzero: {collateral}"


def test_spatial_gated_decoder_markov_splice() -> None:
    """Verify 2D coordinate-aware SpatialGatedDecoder satisfies strict Markov splice equivalence (< 1e-5)."""
    torch.manual_seed(123)
    spec = CircuitSpec("surface_code:rotated_memory_z", distance=5, rounds=4, noise_p=0.008)
    circuit = build_circuit(spec)
    layout = extract_layout(circuit)
    model = SpatialGatedDecoder(layout.spatial_coords, d_tok=32, n_heads=4, n_blocks=2, k_loops=2)
    model.eval()
    in_dim = 2 * layout.max_spatial_slots + 2
    x_a = torch.randn(8, layout.num_slices, in_dim)
    x_b = torch.randn(8, layout.num_slices, in_dim)
    t_star = 2
    x_spliced = torch.cat([x_b[:, : t_star + 1, :], x_a[:, t_star + 1 :, :]], dim=1)
    with torch.no_grad():
        _, states_b = model.forward_with_states(x_b)
        logits_patched = model.forward_from_state(states_b[t_star], x_a[:, t_star + 1 :, :])
        logits_spliced = model(x_spliced)
    max_diff = float(torch.max(torch.abs(logits_patched - logits_spliced)).item())
    assert max_diff < 1e-5, f"SpatialGatedDecoder splice leak: {max_diff}"


def test_willow_three_rung_dem_parser() -> None:
    """Verify Willow 6-coordinate DEM parsing splits >=3-detector hyperedges separately from 2-detector splits."""
    import stim

    dem_str = """
    error(0.01) D0 D1
    error(0.02) D0 ^ D2 L0
    error(0.03) D0 D1 ^ D2 D3 L0
    detector(4, 8, 0, 4, 8, 0) D0
    detector(6, 6, 0, 6, 6, 0) D1
    detector(4, 8, 1, 4, 8, 0) D2
    detector(6, 6, 1, 6, 6, 0) D3
    """
    dem = stim.DetectorErrorModel(dem_str)
    layout, m_ex, m_pw, m_dc, dem_gl = build_willow_layout_and_three_rung_mechs(dem)
    assert layout.num_slices == 2
    assert layout.max_spatial_slots == 2
    # Exact: 3 joint mechanisms; Pairwise: 2-det stays intact + 4-det splits into 2 -> 4; Decomp: 2-det & 4-det both split -> 5
    assert len(m_ex) == 3
    assert len(m_pw) == 4
    assert len(m_dc) == 5
    assert dem_gl.num_detectors == 4


def test_markov_splice_equivalence_stage2_and_willow_models() -> None:
    """Verify Stage-2 and Willow recurrent classes satisfy strict Markov splice equivalence (< 1e-5)."""
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]

    def _load_mod(name: str, rel: str):
        spec = importlib.util.spec_from_file_location(name, root / rel)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    mod06 = _load_mod("stage2_upgrades_test", "scripts/06_main_track_upgrades.py")
    mod08 = _load_mod("willow_v11_test", "scripts/08_willow_hardware_v11.py")

    torch.manual_seed(2026)
    b_sz, t_len, m_max = 12, 9, 8
    in_dim = 2 * m_max + 2
    t_star = 4
    x_a = torch.randn(b_sz, t_len, in_dim)
    x_b = torch.randn(b_sz, t_len, in_dim)
    x_spliced = torch.cat([x_b[:, : t_star + 1, :], x_a[:, t_star + 1 :, :]], dim=1)

    for label, model in [
        ("AuxGRUDecoder", mod06.AuxGRUDecoder(input_dim=in_dim, m_max=m_max, d_model=64)),
        (
            "ControlledLoopedTransformer(gru)",
            mod06.ControlledLoopedTransformer(m_max=m_max, d_tok=24, n_heads=4, k_loops=3, gating_mode="gru"),
        ),
        (
            "ControlledLoopedTransformer(additive)",
            mod06.ControlledLoopedTransformer(m_max=m_max, d_tok=24, n_heads=4, k_loops=3, gating_mode="additive"),
        ),
        ("WillowAuxGRU", mod08.WillowAuxGRU(input_dim=in_dim, m_max=m_max, d_model=64)),
        ("WillowGatedLTF", mod08.WillowGatedLTF(m_max=m_max, d_tok=24, n_heads=4, k_loops=3)),
    ]:
        model.eval()
        with torch.no_grad():
            _, states_b = model.forward_with_states(x_b)
            logits_patched = model.forward_from_state(states_b[t_star], x_a[:, t_star + 1 :, :])
            logits_spliced = model(x_spliced)
        max_diff = float(torch.max(torch.abs(logits_patched - logits_spliced)).item())
        assert max_diff < 1e-5, f"{label} splice leak: {max_diff}"
