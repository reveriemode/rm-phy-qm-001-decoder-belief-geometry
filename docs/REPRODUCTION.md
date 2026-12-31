# Reproduction Guide

Complete deterministic pipeline for `RM-PHY-QM-001`. Every reported table cell and inline figure is verified programmatically against the saved JSON files in `results/`.

---

## 1. Environment Setup & Fast Verification (`< 10s`)

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run pytest -v
uv run ruff check src scripts tests
uv run python scripts/07_verify_paper_tables.py
uv run python scripts/00_sanity.py
```

- `pytest` runs `7` tests checking brute-force exact filtering (`< 1e-12`), forward-backward duality, Fast Walsh-Hadamard equivalence, `LEACE` nullspace constraints, Willow DEM parsing, and Markov splice equivalence (`< 1e-5`) across all recurrent models.
- `07_verify_paper_tables.py` executes `956` strict exact-equality round-half-up assertions linking `paper/main.tex` Tables 1 to 10, Abstract, Conclusion, and Appendix A directly to `results/`.

---

## 2. Full Experiment Pipeline (`scripts/00` to `10`)

| Script | Scope | Seed Namespace | Reference Hardware & Logged Time |
| :--- | :--- | :--- | :--- |
| `00_sanity.py` | Exact Bayes vs. `PyMatching` calibration (`30K` shots) | `11001` | CPU / Apple M4 Pro (`~2s`) |
| `01_kill_test.py` | Frozen `R = 6` feasibility pilot (`configs/kill_test.json`) | `11001..11011` | Apple M4 Pro `mps` (`19.6s`) |
| `02_run_main.py` | Stage-1 90-run breadth study (`configs/main_study.json`) | `21001..28003` | Apple M4 Pro `mps` (`65.0 min`) |
| `03_analyze.py` | Aggregates Stage-1 runs and Holm families into `analysis_summary.json` | n/a | CPU (`0.6s`) |
| `05_ablation_gated_looped.py` | 5-seed post-hoc `Gated-LTF*` diagnostic (`d_tok=24`) | `29001..29005` | Apple M4 Pro `mps` (`10.1 min`) |
| `06_main_track_upgrades.py` | Stage-2 `6.14M`-shot factorial, exact refs, `DAS`, `SI1000`, compact `d=5` | `31001..41003` | Apple M4 Pro `mps` (`75.6 min` completion pass) |
| `08_willow_hardware_v11.py` | All 9 physical Willow `d=3` patches (`18` datasets, `900K` shots) + 3-dataset neural study | `51001..51003` | Free Google Colab Tesla T4 (`12.7 min` exact + `45.9 min` neural) |
| `09_d5_spatial_v11.py` | Exploratory 2D `SpatialGated` `d=5, R=8, p=0.008` suite (`4` runs) | `52001..52002` | Free Google Colab Tesla T4 (`133.1 min` total) |
| `10_audit_addendum.py` | Order-invariant Shapley splits, pooled 900K McNemar, `PyMatching` low-`p` diagnostic | `33000`, `61001` | Linux CPU (`16.0 min`) |
| `04_make_figures.py` | Generates all 6 native `5.5 in` PDFs (`paper/figures/`) and SVG assets (`assets/`) | n/a | CPU (`~2s`) |
| `07_verify_paper_tables.py` | Exact positional verifier across Tables 1 to 10 + Abstract/Conclusion (`956` checks) | n/a | CPU (`< 1s`) |

---

## 3. Running Google Willow Hardware Experiments

Download the public Google Willow surface-code dataset from Zenodo (`13273331`, `google_105Q_surface_code_d3_d5_d7.zip`, `5,716,907,033` bytes):

```bash
# Verify archive integrity before running
md5sum /path/to/google_105Q_surface_code_d3_d5_d7.zip
# Expected: 21fa6ad35b395d838ebcdbc92e364a12

# Run exact 18-dataset 3-rung audit + 3-dataset disjoint-word neural study (verifies sweep_bits.b8)
uv run python scripts/08_willow_hardware_v11.py \
  --data-root /path/to/google_105Q_surface_code_d3_d5_d7.zip

# Run CPU Shapley 3-rung, pooled McNemar, and PyMatching low-p diagnostic addendum
uv run python scripts/10_audit_addendum.py \
  --data-root /path/to/google_105Q_surface_code_d3_d5_d7.zip
```

Each `50,000`-shot Willow dataset contains `10` contiguous `5,000`-shot blocks organized as `5` bitwise-complement preparation word pairs (verified directly from `sweep_bits.b8`). Neural runs train on Pairs `0..2` (`30,000` shots), select checkpoints and calibrate probes on Pair `3` (`10,000` shots), and evaluate strictly on held-out Pair `4` (`10,000` shots).

---

## 4. Rebuilding Figures and the LaTeX Manuscript

```bash
# Regenerate all 6 vector PDF figures and README SVGs
uv run python scripts/04_make_figures.py --config configs/main_study.json

# Compile paper/main.pdf (requires tectonic)
cd paper && tectonic main.tex
```
