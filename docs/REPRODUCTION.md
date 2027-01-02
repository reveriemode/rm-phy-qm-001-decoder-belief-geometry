# Reproduction Guide

This guide covers `RM-PHY-QM-001` (*Exact DEM Attribution and Partial Belief Geometry in Quantum Error-Correction Decoders*). The verified scope covers exact DEM fault attribution, probe-versus-causality controls, and conditional responses to constructed mid-circuit donor states. It does not claim native Bayesian computation during ordinary neural rollouts.

## Evidence boundaries

The January 2, 2027 saved-record audit (`scripts/11_analyze_saved_records.py`) analyzes locked JSON outputs from the study runs without downloading the external Willow archive, retraining neural models, or running new hardware jobs.

The repository does not archive binary neural checkpoints, optimizer states, per-shot neural predictions, or natural-trajectory hidden-state tensors. Saved per-dataset summaries establish internal arithmetic and paired-table consistency rather than independent raw-bitstream hardware reproduction. Neural run identities are recorded via condition, dataset, seed, best pretraining step, and best fine-tuning epoch.

The Willow exact-filter audit uses Google's shipped RL-calibrated `error_model.dem`. Comparisons across those 18 datasets (9 physical patches) describe performance under that shipped DEM rather than transfer to new chips or unfitted priors. Neural Willow experiments cover three datasets across two physical locations (`q6_3/Z` and two preparation-basis datasets at `q6_7`), which are not three independent physical patch replications.

## 1. Environment and saved-record verification

Requires Python 3.10 or newer, [`uv`](https://docs.astral.sh/uv/), and Tectonic for PDF compilation. Install the pinned environment and run the full verification suite:

```bash
uv sync --frozen --extra dev
uv run pytest -vv -rs
uv run ruff check src scripts tests
uv run python scripts/11_analyze_saved_records.py
uv run python scripts/07_verify_paper_tables.py
uv run python scripts/00_sanity.py
```

Version resolution is locked in `uv.lock`. `results/revision_saved_record_analysis.json` records local Python and library versions, checked-out source hashes, lockfile SHA-256, and the verification git commit.

`pytest` (`15` unit tests) covers exact filtering against brute-force enumeration, forward-backward contraction, Fast Walsh-Hadamard convolution, LEACE nullspace constraints, Willow DEM parsing, recurrent Markov-splice equivalence, integer paired-table reconstruction, nine-patch cluster interval arithmetic, and posterior state counting without requiring GPU retraining or the external Willow archive.

`scripts/07_verify_paper_tables.py` preserves all `956` original positional round-half-up assertions across Tables 1 to 10, the Abstract, Conclusion, Appendices, and Addendum, plus `320` saved-record, generated-table, attribution, and hygiene assertions (`1,276` total checks).

`scripts/11_analyze_saved_records.py` performs deterministic saved-record checks and renders the three generated Appendix tables:

- Reconstructs all 18 paired contingency tables between `ExactDEM` and `Libra` from saved agreement and marginal error rates (`841,387` both-correct, `52,454` both-wrong, `3,407` ExactDEM-only-correct, `2,752` Libra-only-correct across `6,159` discordant shots, net `655` errors avoided, continuity-corrected McNemar `z = (b - a - 1) / sqrt(a + b) = 8.33`, `p = 7.85e-17`).
- Groups complementary `X` and `Z` datasets by each of the 9 physical Willow locations (`100,000` shots per location) to compute the unweighted location-cluster mean (`72.78` net errors avoided per `100,000` shots, 8-df Student-`t` 95% interval `[42.07, 103.49]`, and centered exhaustive two-sided sign-flip `p = 2/512 = 0.00390625` under symmetric location exchangeability).
- Computes descriptive one-sided exact Wilcoxon sign-rank tests across the 18 complementary datasets (`Libra` `p = 1.91e-5 < 0.0025`, noting these are two preparation bases per physical patch rather than 18 independent patches).
- Verifies forward-order, reverse-order, and two-order Shapley three-rung identities without clamping (including `q6_3/Z`'s `-10.3%` reverse-order sensitivity).
- Separates the ratio of unrounded seed-mean drifts (`RoM`) from the arithmetic mean of per-seed ratios (`MoR`) alongside raw weak and contrast shifts in nats across Stage 1 (`n = 5`), Stage 2 (`n = 3`), and the three Willow neural datasets (`n = 3`).
- Verifies Stage-1 counterfactual disagreement counts (`5.917%` per-seed mean weak disagreement, `100%` imposed exact-decision change across `2,842` selected contrast pairs, and `585` post-edit disagreements = `20.584%` pooled or `20.601%` mean across seed fractions, which are output disagreements rather than directed neural sign-flip frequencies).

## 2. Original experiment scripts

Most neural runs executed on Apple M4 Pro (`mps`) or free Google Colab (`Tesla T4`, `$0` spend). Logged wall times from the saved run outputs:

| Script | Scope | Seeds | Logged setting |
| :--- | :--- | :--- | :--- |
| `00_sanity.py` | Exact Bayes vs. PyMatching calibration, 30K shots | `11001` | Apple M4 Pro CPU, ~2s |
| `01_kill_test.py` | Pre-specified `R=6` feasibility pilot | `11001..11011` | Apple M4 Pro MPS, 19.6s |
| `02_run_main.py` | Stage-1 breadth study, 90 runs | `21001..28003` | Apple M4 Pro MPS, 65.0 min |
| `03_analyze.py` | Stage-1 aggregate statistics and Holm families | none | CPU, 0.6s |
| `05_ablation_gated_looped.py` | Five-seed post-hoc `Gated-LTF*` diagnostic | `29001..29005` | Apple M4 Pro MPS, 10.1 min |
| `06_main_track_upgrades.py` | Exploratory Stage-2 factorial, exact refs, DAS, SI1000, compact `d=5` | `31001..41003` | Apple M4 Pro MPS, 75.6 min completion pass |
| `08_willow_hardware_v11.py` | All 18 exact Willow datasets plus 3-dataset neural study | `51001..51003` | Colab Tesla T4: 12.7 min exact + 45.9 min neural |
| `09_d5_spatial_v11.py` | Exploratory 2D spatial `d=5` suite | `52001..52002` | Colab Tesla T4, 133.1 min |
| `10_audit_addendum.py` | Two-order Shapley attribution, pooled McNemar, low-`p` diagnostic | `33000`, `61001` | Linux CPU, 16.0 min |
| `11_analyze_saved_records.py` | Saved-record cluster/drift analysis and table generation | none | Local CPU, no model run |
| `04_make_figures.py` | Six PDF vector figures and SVG assets | none | Local CPU |

Key metric definitions retained across scripts and tables:

- Gap closure is `(MWPM-Std LER - neural LER) / (MWPM-Std LER - ExactBayes LER)`, measuring the fraction of the matching-to-exact LER gap closed rather than a share of total logical error.
- Willow DEM-pretrained conditional drift for `GRU+Aux` (`weak / contrast / RoM` over `n = 3`) is `0.940 / 4.822 / 5.131x` at `q6_3/Z`, `0.909 / 4.137 / 4.553x` at `q6_7/Z`, and `0.881 / 4.270 / 4.847x` at `q6_7/X` (fine-tuned values and `MoR` appear in generated Appendix Table 12).
- Exploratory `d = 5` surface-code runs use `n = 2` seeds for `SpatialGated (+Aux)` (`0.0697 +- 0.0003` vs. `0.0790` `MWPM-Std` and `0.0626` `MWPM-Corr`), `n = 1` for `SpatialGated (1-Bit)` (`0.0706`), and retain the collapsed `Graphlike` run (`0.3859`).
- On `d = 5, p = 0.010` repetition codes, Stage-1 `1.3M`-shot `1-bit GRU` scores `0.0052 +- 0.0012` LER (vs. `0.0023` `ExactBayes` and `0.0022` `MWPM`) and Stage-2 `7.17M`-shot `GRU (+Aux)` reaches `0.0028 +- 0.0001` LER (vs. `0.0025` `ExactBayes` and native `MWPM`).

## 3. Willow archive instructions (external data)

The public hardware archive is Zenodo record `13273331` (`google_105Q_surface_code_d3_d5_d7.zip`, `5,716,907,033` bytes, MD5 `21fa6ad35b395d838ebcdbc92e364a12`). After downloading that archive separately, run:

```bash
md5sum /path/to/google_105Q_surface_code_d3_d5_d7.zip
# Expected: 21fa6ad35b395d838ebcdbc92e364a12

uv run python scripts/08_willow_hardware_v11.py \
  --data-root /path/to/google_105Q_surface_code_d3_d5_d7.zip

uv run python scripts/10_audit_addendum.py \
  --data-root /path/to/google_105Q_surface_code_d3_d5_d7.zip
```

Each 50,000-shot Willow dataset contains 10 contiguous 5,000-shot blocks forming five bitwise-complementary preparation-word pairs (`verify_willow_sweep_bits` in `scripts/08_willow_hardware_v11.py`). Neural fine-tuning uses pairs `0..2` (30,000 shots), checkpoint selection and probe calibration use pair `3` (10,000 shots), and final evaluation uses held-out pair `4` (10,000 shots).

## 4. Rebuild figures and PDF

Run `scripts/11_analyze_saved_records.py` before regenerating figures and compiling the manuscript:

```bash
uv run python scripts/11_analyze_saved_records.py
uv run python scripts/04_make_figures.py --config configs/main_study.json
uv run python scripts/07_verify_paper_tables.py
cd paper && tectonic --keep-logs main.tex && tectonic --keep-logs main.tex
```

## 5. Open mechanistic and hardware tests not run here

- Multi-fold Willow cross-validation saving per-shot neural predictions across all 18 datasets, cross-chip transfer, and unfitted-prior DEM calibration.
- Natural-trajectory rollout-manifold fitting, local rollout recovery after subspace edits, per-checkpoint gradient localization, and complete 512-state posterior equivalence construction.
