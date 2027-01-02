"""Post-hoc mechanistic ablation (D-05): Gated vs. Additive Looped Transformer on flagship surf_d3 (R=8, p=0.010).
Leaves all 90 pre-specified Stage-1 runs in results/main/runs/ untouched and writes results/main/ablation_gated_looped.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from belief_decoders.circuits import CircuitSpec


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/main_study.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / args.config).read_text())
    run_main = _load_mod(root / "scripts" / "02_run_main.py", "run_main_mod")
    analyze_mod = _load_mod(root / "scripts" / "03_analyze.py", "analyze_mod")

    ba = cfg["block_a_surface_flagship"]
    sz = cfg["sample_sizes"]
    tr_cfg = dict(cfg["training"])
    tr_cfg["lr"] = 0.0015  # standard gated-transformer learning rate
    tr_cfg["num_steps"] = 3000
    ds_seeds = cfg["dataset_seeds"]

    spec = CircuitSpec(ba["family"], int(ba["distance"]), int(ba["rounds"]), 0.010)
    # Match exact flagship dataset cache (cell_offset = 100 + 2*10 = 120)
    cache = run_main.build_shared_cell_cache(
        spec=spec,
        t_star=int(ba["t_star"]),
        sz=sz,
        ds_seeds=ds_seeds,
        cell_offset=120,
        need_all_slices=True,
    )

    seeds = [29001, 29002, 29003, 29004, 29005]
    records = []
    for sd in seeds:
        run_id = f"ablation_gated_looped_tf_s{sd}"
        print(f"Running {run_id}...")
        rec = run_main.run_standard_cell_seed(
            run_id=run_id,
            block_name="ablation_gated_looped",
            cache=cache,
            arch="gated_looped_tf",
            seed=sd,
            d_model=128,
            tr_cfg=tr_cfg,
            sz=sz,
            t_star=int(ba["t_star"]),
            is_flagship=True,
            eval_loop_counts=ba["eval_loop_counts_on_flagship"],
        )
        records.append(rec)
        run_main.release_accelerator_cache()

    msd = analyze_mod.mean_sd_ci
    ler_ex = float(records[0]["decoding"]["ler_exact_bayes"])
    ler_ms = float(records[0]["decoding"]["ler_mwpm_std"])
    lers = [float(r["decoding"]["ler_neural"]) for r in records]

    loop_agg = {}
    for kv in [str(x) for x in ba["eval_loop_counts_on_flagship"]]:
        loop_agg[kv] = {
            "ler": msd([float(r["loop_scaling"][kv]["ler"]) for r in records]),
            "active_ridge_r2": msd([float(r["loop_scaling"][kv]["active_ridge_r2"]) for r in records]),
        }

    agg = {
        "description": "Post-hoc mechanistic ablation (D-05): Multiplicative GRU-gated Looped Transformer vs pre-registered Additive Looped Transformer on surf_d3_R8_p0.0100",
        "n_params": records[0]["n_params"],
        "n_seeds": len(records),
        "ler_exact_bayes": ler_ex,
        "ler_mwpm_std": ler_ms,
        "ler_neural": msd(lers),
        "gap_captured_vs_mwpm_std": msd([(ler_ms - v) / (ler_ms - ler_ex) for v in lers]),
        "output_kl_to_exact": msd([float(r["decoding"]["output_kl_to_exact"]) for r in records]),
        "active_ridge_r2": msd([float(r["rq1_probing"]["active"]["ridge_trained_r2"]) for r in records]),
        "active_mlp_r2": msd([float(r["rq1_probing"]["active"]["mlp_trained_r2"]) for r in records]),
        "pure_memory_ridge_r2": msd([float(r["rq1_probing"]["pure_memory"]["ridge_trained_r2"]) for r in records]),
        "hyperedge_sides_with_exact": msd([float(r["rq4_hyperedges"]["neural_sides_with_exact"]) for r in records]),
        "hyperedge_residual_r2": msd([float(r["rq4_hyperedges"]["hyperedge_residual_r2_trained"]) for r in records]),
        "belief_equivalence_shift_ratio": msd(
            [float(r["rq3_causal"]["belief_equivalence"]["contrast_to_matched_shift_ratio"]) for r in records]
        ),
        "rank1_leace_match": msd(
            [float(r["rq3_causal"]["subspace_sweep"]["ranks"]["1"]["leace_oblique_match"]) for r in records]
        ),
        "rank16_leace_match": msd(
            [float(r["rq3_causal"]["subspace_sweep"]["ranks"]["16"]["leace_oblique_match"]) for r in records]
        ),
        "loop_scaling": loop_agg,
        "per_seed_runs": records,
    }

    out_path = root / "results" / "main" / "ablation_gated_looped.json"
    out_path.write_text(json.dumps(agg, indent=2) + "\n")
    print(json.dumps({k: v for k, v in agg.items() if k != "per_seed_runs"}, indent=2))


if __name__ == "__main__":
    main()
