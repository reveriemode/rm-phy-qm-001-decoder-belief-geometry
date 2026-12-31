# Gate-3 Pre-Registered Kill Test Report: `KILL`

- **Circuit:** `surf_d3_R6_p0.0100` (`t* = 3`, streaming `1,280,000` shots, seed namespace `11001..11011`)
- **Execution Device & Wall Time:** `mps`, `19.6s` total (`$0.00` spend)

## Gate Summary

| Gate | Result | Measured Value | Pre-Registered Bar |
| :--- | :---: | :--- | :--- |
| **K0 Validity** | `PASS` | Splice err `0.00e+00`, Full-swap match `0.949` | `< 1e-5` and `>= 0.80` |
| **K1 Decoder** | `PASS` | `LER_GRU = 0.1022` vs `MWPM = 0.1046` (95% upper ratio `1.011`) | Upper 95% ratio `<= 1.05` |
| **K2 Belief (`RQ1`)** | `FAIL` | `R2_Ridge = 0.872` (`+0.551` vs Init, `+-0.014` vs RawHist-MLP) | `>= 0.75`, `+0.25` Init, `+0.08` RawHist-MLP |
| **K3a Causal Use (`RQ3`)** | `PASS` | Contrast/Matched shift `13.10x` (95% CI `12.00x..14.41x`), CF match `0.894` | `>= 2.5x` (CI low `>= 2.0x`), CF match `>= 0.75` |
| **K3b Subspace (`r=16`)** | `PASS` | LEACE `0.919` vs Var-Rand p95 `0.156`, Shuffled `0.104`, Euclidean `0.281` | `> Var-Rand p95` and `+0.10` vs Shuffled |
