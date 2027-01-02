<p align="center">
  <img src="assets/poster-1600x900.png" alt="Reverie Mode RM-PHY-QM-001: Exact DEM Attribution and Partial Belief Geometry in Quantum Error-Correction Decoders" width="100%" />
</p>

<p align="center">
  <strong>Reverie Mode &middot; Tier 2: Open Tool &amp; Benchmark &middot; <code>RM-PHY-QM-001</code></strong><br />
  <a href="https://reveriemode.org/research/quantum/001-decoder-belief-geometry"><strong>Research Page</strong></a> &middot;
  <a href="https://reveriemode.org/research/quantum/001-decoder-belief-geometry/course"><strong>Interactive Course</strong></a> &middot;
  <a href="paper/main.pdf"><strong>Paper (PDF)</strong></a> &middot;
  <a href="docs/ARCHITECTURE.md"><strong>Code Docs</strong></a> &middot;
  <a href="docs/REPRODUCTION.md"><strong>Reproduction</strong></a> &middot;
  <a href="ERRATA.md"><strong>Revision Log</strong></a> &middot;
  <a href="#citation"><strong>BibTeX</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Release%20Tier-Tier%202%3A%20Open%20Tool%20%26%20Benchmark-6E1423.svg" alt="Tier 2: Open Tool and Benchmark" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-1C1113.svg" alt="License: MIT" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-1C1113.svg" alt="Python 3.10+" /></a>
  <a href="https://reveriemode.org"><img src="https://img.shields.io/badge/Reverie%20Mode-reveriemode.org-100306.svg" alt="Reverie Mode" /></a>
</p>

---

## Overview

> **Verification & Scope (`Tier 2: Open Tool & Benchmark`)**
> - **Verified in this repository:** Exact 512-state DEM filter unit tests, 9-patch Willow saved-record cluster arithmetic (`900,000` shots on one chip), and `1,276` table-to-JSON assertions (`uv run pytest -q && uv run python scripts/07_verify_paper_tables.py`).
> - **Not peer-reviewed or externally replicated:** Released as a Reverie Mode Tier 2 open testbed (`ExactBayes` filter, reference targets, weak-model controls, and conditional intervention operators), without raw model checkpoints or external hardware replication.
> - **Where this stops holding:** Exact trellis tracking stops at `d = 3` (`512` states vs. `33.6M` at `d = 5`), posterior probes measure `16` principal components of $\sqrt{b_4}$ rather than all `512` coordinates, Willow results come from `9` patches on one chip (`n = 3` neural seeds on `2` locations), and donor swaps are off-manifold sensitivity checks rather than proof of native Bayesian computation.

Neural quantum error-correction (QEC) decoders routinely outperform standard minimum-weight perfect matching (`MWPM-Std`), leaving open how fault correlations drive matching's excess error and what posterior structure recurrent hidden states actually represent. On distance-3 rotated surface codes, every circuit-level fault spans at most two consecutive measurement slices, letting us run exact 512-state forward-backward Bayesian trellis filters across both `Stim` simulations and all 9 physical `d = 3` patches (`18` `X`/`Z` datasets, `900,000` shots) on one Google Willow processor.

**Short answer: 3+-sensor faults drive extra matching errors, and neural decoders track future flip odds rather than full state tables.** Standard matching software assumes each hardware fault trips at most two sensors, so faults tripping three or more explain `61.8%` of its extra errors in simulation (`50.7%`, `42.1%` to `59.4%` across `9` patches on one Willow chip). Inside recurrent decoders, hidden states linearly track `64` future flip log-odds (`R² = 0.887`) far more directly than `16` summary directions of the Hellinger posterior (`0.556`, without reconstructing all `512` states). High linear probe `R²` alone can mislead (a weak model closing `2.1%` of the error gap still scores `0.893`), and mid-circuit donor-state swaps test artificial combinations rather than proving native Bayesian computation during ordinary rollouts.

> **New to quantum error correction?** Read the visual overview and zero-background 12-lesson interactive course on [reveriemode.org/research/quantum/001-decoder-belief-geometry](https://reveriemode.org/research/quantum/001-decoder-belief-geometry).

---

## Key Findings

1. **Three-rung multi-detector fault attribution (`61.8%` simulation, `50.7%` on Willow).** Order-invariant Shapley attribution assigns `61.8%` of `MWPM-Std`'s excess logical error rate (LER) in simulation (`26.8%` two-detector splits, `11.5%` matching approximation) and `50.7% ± 11.2%` across `9` physical locations on one Willow chip (`95%` location CI `[42.1%, 59.4%]`, `59.0%` forward, `± 18.5%` across `18` datasets) to faults touching three or more detectors. Under Google's shipped RL-calibrated DEM (`900,000` shots), `ExactDEM` averages `0.0613` LER, beating `Libra` (`0.0621`) on `9/9` physical patches (`16/18` datasets, net `655` errors avoided across `6,159` discordant shots, `72.8` per `100,000` shots with 95% cluster-`t` `[42.1, 103.5]`, sign-flip `p = 0.0039`, pooled McNemar `z = 8.33`, `p = 7.85e-17`) and beating `Harmony` (`0.0631`) and `CM-RL` (`0.0648`) on all `18/18`.
2. **1-bit training linearizes 64 continuation odds, while auxiliary loss linearizes boundary marginals.** At `6.14M` streaming shots (`d = 3, R = 8, p = 0.010`, `n = 3` seeds), a 1-bit `GRU` (`102.9K` params) closes `68.1%` of `MWPM-Std`'s gap (`0.1214` LER vs. `0.1299` `PairwiseBayes`) and linearly tracks 64-future log-odds $f_4$ at `R² = 0.887` while fitting top-16 principal components of Hellinger posterior $\sqrt{b_4}$ at `0.556` (matching the `0.569` exact-feature $f_4$ reference). Adding next-detector supervision (`+Aux`) yields a paired 3-seed `d = 3` LER mean of `0.1215` (vs. `0.1214`) while raising linear carry-over marginal $\mathrm{logit}(\eta_4)$ `R²` from `0.784` to `0.905`.
3. **High linear probe `R²` does not verify multi-detector filtering, and donor edits are conditional tests.** Pairwise-trained `Graphlike GRU` (`0.1338` LER) still scores `R² = 0.851` on $f_4$, and weak `Add-LTF (1-Bit)` (`2.1%` gap closed) scores `0.893`. Separating multi-detector filtering from pairwise baselines requires `>= 3`-detector disagreement match (`67.5%` `GRU` vs. `28.0%` `Graphlike GRU`), same-suffix donor drift (`0.537 / 2.783` nats, `5.18x` RoM and `5.19x` MoR vs. `0.848 / 2.047` nats, `2.42x` RoM and `2.41x` MoR), and parity-matched subspace steering (`LEACE`, `PCA`, `DAS`), without claiming native posterior routing on natural trajectories.
4. **Two-location Willow neural study and exploratory scaling at `d = 5`.** On held-out pair `4` (`10,000` shots/dataset, `n = 3` seeds) across `q6_3/Z` and two preparation words at `q6_7` (two physical locations), fine-tuned `GRU (+Aux)` closes `85.8%` to `95.3%` of matching's gap, lowering mean LER by `16` to `35` errors below `CM-RL` while trailing `ExactDEM` on all three datasets and `Harmony` and `Libra` on three-dataset mean LER (unpaired LER contrasts). At `d = 5, R = 8, p = 0.008`, our `157.7K`-param 2D `SpatialGated` decoder (`n = 2` `+Aux` seeds) beats uncorrelated `MWPM-Std` (`0.0697` vs. `0.0790`) while trailing `MWPM-Corr` (`0.0626`).

---

## Results at a Glance

<p align="center">
  <img src="assets/fig5_willow_and_d5_spatial.svg" alt="Willow 3-dataset hardware gap closure and d=5 spatial steering" width="96%" />
</p>

Selected Stage-2 `d = 3, R = 8, p = 0.010` results (`6.14M` training shots, `30,000` test shots, `n = 3` seeds). Full Tables 1 to 13 appear in [`paper/main.pdf`](paper/main.pdf) and [`results/`](results/).

| Decoder | Params | Test LER ($\downarrow$) | Gap Closed | $f_4$ $R^2$ | $\ge 3$-Det Agr. |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ExactBayes` (undecomposed DEM) | n/a | `0.1136` | `100.0%` | `0.974` ($\sqrt{b_4}$) | `100.0%` |
| `PairwiseBayes` ($\ge 3$-det split) | n/a | `0.1299` | `33.7%` | n/a | `0.0%` |
| `MWPM-Std` (`PyMatching 2.4.0`) | n/a | `0.1382` | `0.0%` | n/a | n/a |
| **`GRU` (`D=128`, 1-Bit Logical)** | `102.9K` | **`0.1214 ± 0.0002`** | **`68.1%`** | `0.887` | `67.5%` |
| **`GRU` (`D=128`, +Aux Next-Det)** | `102.9K` | **`0.1215 ± 0.0004`** | **`67.7%`** | `0.895` | **`68.0%`** |
| `Gated-LTF` (`d_tok=48`, +Aux) | `41.0K` | `0.1242 ± 0.0006` | `57.0%` | **`0.934`** | `59.9%` |
| `Add-LTF` (`d_tok=48`, 1-Bit) | `27.0K` | `0.1377 ± 0.0050` | `2.1%` | `0.893` | `52.2%` |
| `Graphlike GRU` (Pairwise Ref.) | `102.9K` | `0.1338 ± 0.0003` | `17.9%` | `0.851` | `28.0%` |

---

## Quickstart

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install pinned environment
uv sync --extra dev

# 2. Run 15 unit tests (exact filter, Markov splice, paired-record math) plus lint
uv run pytest -q
uv run ruff check src scripts tests

# 3. Run saved-record cluster/drift analysis and verify all 13 tables (1,276 assertions)
uv run python scripts/11_analyze_saved_records.py
uv run python scripts/07_verify_paper_tables.py

# 4. Run the exact Bayesian vs. PyMatching sanity check (~2s)
uv run python scripts/00_sanity.py
```

For full experiment details, evidence boundaries, Willow hardware commands (`Zenodo 13273331`), figure generation, and LaTeX builds, see [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md). For module layout, tensor conventions, and result JSON schemas, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Repository Structure

```text
├── assets/                   # README brand poster and vector SVG figures
├── docs/                     # Codebase documentation (ARCHITECTURE.md, REPRODUCTION.md)
├── paper/                    # LaTeX source (main.tex, generated_*.tex, references.bib, main.pdf)
├── src/belief_decoders/      # Core package (exact filters, models, probes, LEACE/DAS, record checks)
├── scripts/                  # Deterministic experiment, saved-record analysis, and figure scripts
├── configs/                  # Pre-specified experiment grids (kill_test.json, main_study.json)
├── results/                  # Locked JSON metrics (kill_test/, main/, upgrades/)
├── tests/                    # Exact filter, Markov-splice, and paired-record unit tests
└── ERRATA.md                 # Transparent post-release revision and scope log
```

---

## Citation

```bibtex
@misc{khan2027beliefs,
  title         = {Exact DEM Attribution and Partial Belief Geometry in Quantum Error-Correction Decoders},
  author        = {Khan, Mohammed Sameer},
  year          = {2027},
  howpublished  = {Reverie Mode Tier 2 Open Tool and Benchmark RM-PHY-QM-001},
  url           = {https://reveriemode.org/research/quantum/001-decoder-belief-geometry}
}
```

## License

MIT License. See [`LICENSE`](LICENSE).
