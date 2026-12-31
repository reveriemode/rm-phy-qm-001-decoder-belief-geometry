# Codebase Architecture

Engineering reference for `belief_decoders` (`RM-PHY-QM-001`). For paper prose, see [`paper/main.pdf`](../paper/main.pdf). For a zero-background conceptual guide, visit [reveriemode.org/research/quantum/001-decoder-belief-geometry/course](https://reveriemode.org/research/quantum/001-decoder-belief-geometry/course/).

---

## 1. Package Map (`src/belief_decoders/`)

| Module | Responsibility | Key Entry Points |
| :--- | :--- | :--- |
| `circuits.py` | Builds rotated surface-code and repetition-code `Stim` circuits, detector slice layouts, aligned input tensors, and batched sampling. | `CircuitSpec`, `DetectorLayout`, `build_circuit`, `extract_layout`, `align_detectors_to_inputs`, `sample_batch` |
| `exact_bayes.py` | Exact forward-backward Markov trellis filter over carry-over boundary states (`512` at `d=3`), Fast Walsh-Hadamard convolution, continuation log-odds $f_t$, and `PyMatching` wrappers. | `ExactDEMFilter`, `MechanismRecord`, `parse_dem_mechanisms`, `fwht_1d`, `summarize_belief_slice`, `MWPMBaseline` |
| `models.py` | `d = 3` and repetition-code neural decoders: `GRUDecoder`, `UntiedCausalTransformer`, `StatePassingLoopedTransformer`, and `GatedLoopedTransformer`. | `build_decoder`, `GRUDecoder`, `StatePassingLoopedTransformer`, `GatedLoopedTransformer`, `UntiedCausalTransformer` |
| `spatial_models.py` | Exploratory 2D coordinate-aware `SpatialGatedDecoder` for `d = 5` surface codes (`157.7K` params, per-detector spatial attention + `GRUCell` slots) and Willow 3-rung DEM builders. | `SpatialGatedDecoder`, `SpatialBiasedTransformerBlock`, `build_willow_layout_and_three_rung_mechs` |
| `probes.py` | Linear ridge and 2-layer MLP probes across full, active, ambiguous, and pure-memory strata, logistic KL probes, Hellinger PCA, and prefix-hash selectivity controls. | `StandardizedRidgeProbe`, `TwoLayerMLPProbe`, `fit_and_predict_mlp_probe`, `fit_logistic_kl_probe`, `fit_hellinger_pca`, `compute_strata_masks` |
| `interventions.py` | Mid-circuit Markov state splicing, belief-equivalence same-suffix triads, oblique `LEACE` erasure, `Top-r PCA`, covariance-matched random controls, and rank sweeps. | `fit_leace_oblique_projector`, `sample_variance_matched_random_projector`, `compute_pca_projector`, `run_belief_equivalence_test`, `run_subspace_rank_sweep` |
| `train.py` | Streaming `Stim` PyTorch trainer and batched state/logit extraction with deterministic device selection and seeding. | `select_fast_device`, `TrainResult`, `train_streaming_decoder`, `predict_logits_and_states` |

---

## 2. Exact 512-State Trellis Convention (`d = 3`)

Every rotated `d = 3` surface-code DEM studied here (both `Stim` and Google Willow RL-calibrated DEMs) has a strict maximum temporal span of 1 slice:

```text
max_{e in E} [ max_{d in D(e)} t(d) - min_{d in D(e)} t(d) ] == 1
```

Grouping mechanisms by their earliest detector slice produces slice transition kernels $J_t \in [0, 1]^{2^{m_t} \times 2^{m_{t+1}} \times 2}$. At bulk slices ($m_{t+1} = 8$ detectors on `d = 3`), the carry-over state packs an 8-bit carry-over mask $\pi_{t \to t+1} \in \{0, \dots, 255\}$ and 1 cumulative logical parity bit $\ell_t \in \{0, 1\}$ into `512` states.

### Gauge-Invariant Continuation Target ($f_t$)

Individual carry-over bitstrings depend on an arbitrary fault-decomposition gauge, whereas future continuation log-odds depend only on observable future detector patterns:

- At midpoint $t^* = 4$ (`R = 8` simulated) or $t^* = 5$ (`R = 10` Willow), `ExactDEMFilter.future_panel_log_odds` (using `backward_suffix_likelihoods`) contracts exact beliefs against `64` deterministic suffix templates (`32` templates at `d = 5` using `MWPM-Corr` pseudo-targets) to yield $f_{t^*} \in \mathbb{R}^{64}$.
- Scalar logical marginals are $\lambda_t = \mathrm{logit}\,P(\ell_t = 1 \mid d_{0:t})$, carry-over boundary marginals are $\mathrm{logit}(\eta_t) \in \mathbb{R}^8$, and joint simplex coordinates are the top-16 PCA components of $\sqrt{b_t} \in \mathbb{R}^{512}$ via `fit_hellinger_pca`.

---

## 3. Markov Splice Contract

Every recurrent model class across `models.py`, `spatial_models.py`, `scripts/06_main_track_upgrades.py`, and `scripts/08_willow_hardware_v11.py` exposes an explicit mid-circuit state interface (`forward_with_states` and `forward_from_state`) satisfying:

```text
max | logit(full_forward(d_{0:R})) - logit(forward_from_state(s_{t*}, d_{t*+1:R})) | < 1e-5
```

This invariant is enforced automatically across all Stage-1, Stage-2, Willow, and `d = 5` recurrent architectures in [`tests/test_core.py`](../tests/test_core.py) (`test_markov_splice_equivalence_stage2_and_willow_models`).

---

## 4. Result JSON Layout (`results/`)

- `results/kill_test/`: Frozen `R = 6` feasibility pilot (`sanity_k0.json`, `metrics.json`, `report.md`).
- `results/main/`: Stage-1 90-run breadth study (`runs/*.json`, `analysis_summary.json`, `interactive_showcase.json`) and 5-seed post-hoc `Gated-LTF*` ablation (`ablation_gated_looped.json`).
- `results/upgrades/main_track_upgrades.json`: Stage-2 `6.14M`-shot factorial, exact-feature references, `DAS` steering, `SI1000`-inspired noise, and compact `d = 5` comparison (strict RFC-8259 JSON, zero `NaN`/`Infinity`).
- `results/upgrades/v11_willow/`: All-18 Willow dataset 3-rung exact audit (`w1_all18_three_rung.json`) and 3-dataset disjoint-word neural runs (`w2_*.json`).
- `results/upgrades/v11_d5/`: Exploratory 2D `SpatialGated` `d = 5` runs (`d5_spatial_*.json`).
- `results/upgrades/v11_audit_addendum.json`: Order-invariant Shapley splits, pooled 900K Willow McNemar tests, and `PyMatching 2.4.0` low-`p` boundary-merge diagnostics.
