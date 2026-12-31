"""Step-0 ($0) mathematical sanity and Bayes-optimality check (Gate K0)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from belief_decoders.circuits import CircuitSpec, build_circuit, extract_layout, sample_batch
from belief_decoders.exact_bayes import ExactDEMFilter, MWPMBaseline


def main() -> None:
    spec = CircuitSpec("surface_code:rotated_memory_z", distance=3, rounds=6, noise_p=0.01)
    circuit = build_circuit(spec)
    layout = extract_layout(circuit)

    filt_exact = ExactDEMFilter.from_circuit(circuit, layout, decompose_errors=False, method="direct_xor")
    filt_fwht = ExactDEMFilter.from_circuit(circuit, layout, decompose_errors=False, method="fwht")
    filt_graph = ExactDEMFilter.from_circuit(circuit, layout, decompose_errors=True, method="direct_xor")

    kernel_diffs = [float(np.max(np.abs(a - b))) for a, b in zip(filt_exact.kernels, filt_fwht.kernels)]
    max_kernel_diff = max(kernel_diffs)
    assert max_kernel_diff < 1e-12, f"Direct XOR vs FWHT kernel mismatch: {max_kernel_diff}"

    n_shots = 30_000
    raw_dets, labels, _, bitmasks = sample_batch(circuit, layout, n_shots, seed=11000)

    p_exact = filt_exact.predict_final_posterior(bitmasks)
    p_graph = filt_graph.predict_final_posterior(bitmasks)
    mwpm = MWPMBaseline(circuit)
    pred_mwpm_std = mwpm.decode_std(raw_dets)
    pred_mwpm_corr = mwpm.decode_corr(raw_dets)

    y_true = labels.astype(np.uint8)
    pred_exact = (p_exact >= 0.5).astype(np.uint8)
    pred_graph = (p_graph >= 0.5).astype(np.uint8)

    ler_exact = float(np.mean(pred_exact != y_true))
    ler_graph = float(np.mean(pred_graph != y_true))
    ler_mwpm_std = float(np.mean(pred_mwpm_std != y_true))
    ler_mwpm_corr = float(np.mean(pred_mwpm_corr != y_true))
    expected_bayes_risk = float(np.mean(np.minimum(p_exact, 1.0 - p_exact)))

    # Calibration z-score between empirical ExactBayes LER and mean predicted Bayes risk
    se_cal = float(np.sqrt(expected_bayes_risk * (1.0 - expected_bayes_risk) / n_shots))
    z_cal = abs(ler_exact - expected_bayes_risk) / max(se_cal, 1e-12)
    assert z_cal < 3.0, f"ExactBayes calibration drift z={z_cal:.3f}"

    # Paired McNemar test: ExactBayes vs MWPM-Std
    exact_err = pred_exact != y_true
    mwpm_err = pred_mwpm_std != y_true
    n_exact_better = int(np.sum((~exact_err) & mwpm_err))
    n_mwpm_better = int(np.sum(exact_err & (~mwpm_err)))
    mcnemar_p = float(binomtest(n_exact_better, n_exact_better + n_mwpm_better, 0.5, alternative="greater").pvalue)
    assert ler_exact < ler_graph <= ler_mwpm_std + 0.002, (
        f"Unexpected ordering: exact={ler_exact}, graph={ler_graph}, mwpm={ler_mwpm_std}"
    )
    assert mcnemar_p < 1e-6, f"ExactBayes did not significantly beat MWPM-Std: p={mcnemar_p}"

    report = {
        "circuit": spec.name,
        "n_shots": n_shots,
        "max_xor_vs_fwht_kernel_diff": max_kernel_diff,
        "expected_bayes_risk": expected_bayes_risk,
        "ler_exact_bayes": ler_exact,
        "ler_graphlike_bayes": ler_graph,
        "ler_mwpm_corr": ler_mwpm_corr,
        "ler_mwpm_std": ler_mwpm_std,
        "hyperedge_share_of_mwpm_gap": float((ler_graph - ler_exact) / max(ler_mwpm_std - ler_exact, 1e-9)),
        "calibration_z_score": z_cal,
        "mcnemar_exact_vs_mwpm_std_p": mcnemar_p,
        "n_exact_only_correct": n_exact_better,
        "n_mwpm_only_correct": n_mwpm_better,
    }

    out_dir = Path(__file__).resolve().parents[1] / "results" / "kill_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sanity_k0.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
