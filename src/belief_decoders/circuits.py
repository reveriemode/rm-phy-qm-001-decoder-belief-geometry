"""Stim circuit generation, canonical spatial stabilizer alignment, and streaming samplers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import stim


@dataclass(frozen=True)
class CircuitSpec:
    family: str  # "surface_code:rotated_memory_z" or "repetition_code:memory"
    distance: int
    rounds: int
    noise_p: float

    @property
    def name(self) -> str:
        short = "surf" if "surface_code" in self.family else "rep"
        return f"{short}_d{self.distance}_R{self.rounds}_p{self.noise_p:.4f}"


@dataclass(frozen=True)
class DetectorLayout:
    num_detectors: int
    num_slices: int  # R + 1
    max_spatial_slots: int  # m_max
    slice_det_ids: tuple[tuple[int, ...], ...]  # per slice t: detector IDs sorted by canonical slot
    slice_slot_indices: tuple[tuple[int, ...], ...]  # per slice t: canonical spatial slot in 0..m_max-1
    det_to_slice_and_local: dict[int, tuple[int, int]]  # det_id -> (slice_t, local_bit_idx 0..m_t-1)
    spatial_coords: tuple[tuple[float, ...], ...]


def build_circuit(spec: CircuitSpec) -> stim.Circuit:
    return stim.Circuit.generated(
        spec.family,
        distance=spec.distance,
        rounds=spec.rounds,
        after_clifford_depolarization=spec.noise_p,
        before_round_data_depolarization=spec.noise_p,
        before_measure_flip_probability=spec.noise_p,
        after_reset_flip_probability=spec.noise_p,
    )


def extract_layout(circuit: stim.Circuit) -> DetectorLayout:
    dem = circuit.detector_error_model(decompose_errors=False).flattened()
    coords = dem.get_detector_coordinates()
    if len(coords) != circuit.num_detectors:
        raise ValueError(f"Coordinate count {len(coords)} != num_detectors {circuit.num_detectors}")

    times: dict[int, int] = {}
    spatial: dict[int, tuple[float, ...]] = {}
    for det_id, c in coords.items():
        times[det_id] = round(c[-1])
        spatial[det_id] = tuple(round(float(x), 4) for x in c[:-1])

    unique_times = sorted(set(times.values()))
    t_map = {t_val: idx for idx, t_val in enumerate(unique_times)}
    unique_spatial = sorted(set(spatial.values()))
    s_map = {sp: idx for idx, sp in enumerate(unique_spatial)}

    num_slices = len(unique_times)
    per_slice: list[list[tuple[int, int]]] = [[] for _ in range(num_slices)]
    for det_id in range(circuit.num_detectors):
        t_idx = t_map[times[det_id]]
        s_idx = s_map[spatial[det_id]]
        per_slice[t_idx].append((s_idx, det_id))

    slice_det_ids: list[tuple[int, ...]] = []
    slice_slot_indices: list[tuple[int, ...]] = []
    det_to_slice_and_local: dict[int, tuple[int, int]] = {}

    for t_idx in range(num_slices):
        pairs = sorted(per_slice[t_idx], key=lambda item: item[0])
        slots = tuple(p[0] for p in pairs)
        if len(set(slots)) != len(slots):
            raise ValueError(f"Duplicate spatial slot in slice {t_idx}: {slots}")
        dets = tuple(p[1] for p in pairs)
        slice_det_ids.append(dets)
        slice_slot_indices.append(slots)
        for local_bit, d_id in enumerate(dets):
            det_to_slice_and_local[d_id] = (t_idx, local_bit)

    return DetectorLayout(
        num_detectors=circuit.num_detectors,
        num_slices=num_slices,
        max_spatial_slots=len(unique_spatial),
        slice_det_ids=tuple(slice_det_ids),
        slice_slot_indices=tuple(slice_slot_indices),
        det_to_slice_and_local=det_to_slice_and_local,
        spatial_coords=tuple(unique_spatial),
    )


def align_detectors_to_inputs(
    raw_dets: np.ndarray,
    layout: DetectorLayout,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw detector array (N, N_det) uint8 into:
    - x_seq: (N, T, 2 * m_max + 2) float32 canonical model inputs
      [d_aligned (m_max), valid_mask (m_max), is_init (1), is_final (1)]
    - slice_bitmasks: (N, T) int32 bitmasks in 0 .. 2^{m_t} - 1 for exact DEM filtering.
    """
    n_shots = raw_dets.shape[0]
    t_len = layout.num_slices
    m_max = layout.max_spatial_slots
    feat_dim = 2 * m_max + 2

    x_seq = np.zeros((n_shots, t_len, feat_dim), dtype=np.float32)
    slice_bitmasks = np.zeros((n_shots, t_len), dtype=np.int32)

    for t_idx in range(t_len):
        dets = layout.slice_det_ids[t_idx]
        slots = layout.slice_slot_indices[t_idx]
        if dets:
            d_slice = raw_dets[:, dets]  # (N, m_t)
            for local_bit, slot_idx in enumerate(slots):
                x_seq[:, t_idx, slot_idx] = d_slice[:, local_bit].astype(np.float32)
                x_seq[:, t_idx, m_max + slot_idx] = 1.0
            powers = (1 << np.arange(len(dets), dtype=np.int32))[None, :]
            slice_bitmasks[:, t_idx] = np.sum(d_slice.astype(np.int32) * powers, axis=1)
        if t_idx == 0:
            x_seq[:, t_idx, 2 * m_max] = 1.0
        if t_idx == t_len - 1:
            x_seq[:, t_idx, 2 * m_max + 1] = 1.0

    return x_seq, slice_bitmasks


def sample_batch(
    circuit: stim.Circuit,
    layout: DetectorLayout,
    num_shots: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically sample a batch from Stim with explicit uint64 seed."""
    sampler = circuit.compile_detector_sampler(seed=int(seed))
    raw_dets, obs = sampler.sample(shots=int(num_shots), separate_observables=True)
    raw_dets_u8 = raw_dets.astype(np.uint8)
    labels_f32 = obs[:, 0].astype(np.float32)
    x_seq, slice_bitmasks = align_detectors_to_inputs(raw_dets_u8, layout)
    return raw_dets_u8, labels_f32, x_seq, slice_bitmasks
