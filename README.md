<p align="center">
  <img src="assets/poster-1600x900.png" alt="Reverie Mode RM-PHY-QM-001: Do Neural Decoders Hold Beliefs?" width="100%" />
</p>

<p align="center">
  <strong>Reverie Mode Technical Report <code>RM-PHY-QM-001</code></strong><br />
  <a href="https://reveriemode.org/research/quantum/001-decoder-belief-geometry"><strong>Research Page</strong></a> &middot;
  <a href="https://reveriemode.org/research/quantum/001-decoder-belief-geometry/course/"><strong>Interactive Course</strong></a> &middot;
  <a href="paper/main.pdf"><strong>Paper (PDF)</strong></a> &middot;
  <a href="docs/ARCHITECTURE.md"><strong>Code Docs</strong></a> &middot;
  <a href="docs/REPRODUCTION.md"><strong>Reproduction</strong></a> &middot;
  <a href="#citation"><strong>BibTeX</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-6E1423.svg" alt="License: MIT" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-1C1113.svg" alt="Python 3.10+" /></a>
  <a href="https://reveriemode.org"><img src="https://img.shields.io/badge/Reverie%20Mode-reveriemode.org-100306.svg" alt="Reverie Mode" /></a>
</p>

---

## Overview

Neural quantum error-correction (QEC) decoders routinely outperform standard minimum-weight perfect matching (`MWPM-Std`), yet it has remained open whether their hidden states internally represent exact Bayesian posteriors. On distance-3 rotated surface codes, every circuit-level fault spans at most two consecutive measurement slices, which lets us compute the exact 512-state forward-backward Bayesian posterior across both `Stim` simulations and all 9 physical `d = 3` patches (`18` `X`/`Z` datasets, `900,000` shots) of Google's Willow processor.

**Short answer: partly.** Recurrent decoders linearly track decision-relevant future continuation log-odds rather than the full 512-state posterior simplex, and linear probe $R^2$ alone does not separate working multi-detector decoders from pairwise or near-failing baselines.

> **New to quantum error correction?** Read the visual overview and zero-background 12-lesson interactive course on [reveriemode.org/research/quantum/001-decoder-belief-geometry](https://reveriemode.org/research/quantum/001-decoder-belief-geometry).

---

## Key Findings

1. **Multi-detector faults drive most of matching's excess error.** Order-invariant Shapley attribution assigns `61.8%` of `MWPM-Std`'s excess logical error rate (LER) in simulation and `50.7% ± 11.2%` per physical Willow patch (`59.0%` forward, `± 18.5%` across `18` datasets) to faults touching three or more detectors. On Willow (`900,000` shots), `ExactDEM` averages `0.0613` LER, beating Google's shipped `Libra` (`0.0621`) on `9/9` physical patches (`16/18` datasets, continuity-corrected McNemar `z = 8.33`, `p = 7.85e-17`) and beating `Harmony` (`0.0631`) and `CM-RL` (`0.0648`) on all `18/18`.
2. **1-bit training linearizes continuation odds, while auxiliary loss linearizes boundary marginals.** At `6.14M` streaming shots (`d = 3, R = 8, p = 0.010`), a 1-bit `GRU` (`102.9K` params) closes `68.1%` of `MWPM-Std`'s gap (`0.1214` LER vs. `0.1299` `PairwiseBayes`) and linearly tracks 64-future log-odds $f_4$ at `R² = 0.887` while leaving the 512-state simplex $\sqrt{b_4}$ curved (`0.556`, matching the `0.569` exact-feature $f_4$ reference). Adding next-detector supervision (`+Aux`) leaves `d = 3` LER unchanged (`0.1215`) yet raises linear carry-over marginal $\mathrm{logit}(\eta_4)$ `R²` from `0.784` to `0.905`.
3. **High linear probe `R²` does not verify multi-detector filtering.** Pairwise-trained `Graphlike GRU` (`0.1338` LER) still scores `R² = 0.851` on $f_4$, and weak `Add-LTF (1-Bit)` (`2.1%` gap closed) scores `0.893`, even higher than the winning 1-bit `GRU`. Separating real hyperedge filtering requires `>= 3`-detector disagreement agreement (`67.5%` `GRU` vs. `28.0%` `Graphlike GRU`), same-suffix triads (`5.19x` vs. `2.41x`), and parity-matched subspace steering (`LEACE`, `PCA`, `DAS`).
4. **Hardware replication on Willow and exploratory scaling at `d = 5`.** On held-out complementary word pairs (verified from `sweep_bits.b8` in `scripts/08_willow_hardware_v11.py`) of three Willow datasets across two patches (`10,000` shots each, `± 21` to `30`-shot binomial SE), fine-tuned `GRU (+Aux)` closes `85.8%` to `95.3%` of matching's gap, placing point LER below `CM-RL` and within SE of `Harmony`/`Libra` (trailing `ExactDEM`, the stronger of `Harmony`/`Libra`, and Google's larger `AlphaQubit`/`AlphaQubit 2`). At `d = 5, R = 8, p = 0.008`, our `157.7K`-param 2D `SpatialGated` decoder beats uncorrelated `MWPM-Std` (`0.0697` vs. `0.0790`) while still trailing `MWPM-Corr` (`0.0626`), and naive Euclidean ridge rows stay near or just above random baselines across both `d = 3` parity-matched swaps and `d = 5`.

---

## Results at a Glance

<p align="center">
  <img src="assets/fig5_willow_and_d5_spatial.svg" alt="Willow 3-dataset hardware gap closure and d=5 spatial steering" width="96%" />
</p>

Selected Stage-2 `d = 3, R = 8, p = 0.010` results (`6.14M` training shots, `30,000` test shots, `n = 3` seeds). Full Tables 1 to 10 appear in [`paper/main.pdf`](paper/main.pdf) and [`results/`](results/).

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

# 2. Run 7 mathematical and Markov-splice unit tests plus lint
uv run pytest -q
uv run ruff check src scripts tests

# 3. Verify every formatted cell of Tables 1 to 10, Abstract, and Conclusion (956 assertions)
uv run python scripts/07_verify_paper_tables.py

# 4. Run the exact Bayesian vs. PyMatching sanity check (~2s)
uv run python scripts/00_sanity.py
```

For full end-to-end training, Willow hardware commands (`Zenodo 13273331`), figure generation, and LaTeX builds, see [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md). For module layout, tensor conventions, and result JSON schemas, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Repository Structure

```text
├── assets/                   # README brand poster and headline figure SVG
├── docs/                     # Codebase documentation (ARCHITECTURE.md, REPRODUCTION.md)
├── paper/                    # LaTeX source (main.tex, references.bib, figures/*.pdf, main.pdf)
├── src/belief_decoders/      # Core package (exact filters, models, probes, LEACE/DAS, training)
├── scripts/                  # Deterministic experiment, analysis, and figure scripts (00..10)
├── configs/                  # Pre-specified experiment grids (kill_test.json, main_study.json)
├── results/                  # Locked JSON metrics (kill_test/, main/, upgrades/)
└── tests/                    # Exact filter, duality, and Markov-splice unit tests
```

---

## Citation

```bibtex
@misc{khan2027beliefs,
  title         = {Do Neural Decoders Hold Beliefs? Exact Posteriors and Steering in QEC Decoders},
  author        = {Khan, Mohammed Sameer},
  year          = {2027},
  howpublished  = {Reverie Mode Technical Report RM-PHY-QM-001},
  url           = {https://reveriemode.org/research/quantum/001-decoder-belief-geometry}
}
```

## License

MIT License. See [`LICENSE`](LICENSE).
