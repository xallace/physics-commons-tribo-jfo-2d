# TRIBO-JFO-2D Baseline & Record Comparison

All entries evaluated deterministically by `python3 -I check.py` (pure Python + NumPy, `N = 128`, Exact-Face-`h` conservative Elrod–Adams / JFO solver).

## `TRIBO-JFO-LIFT` (Maximize Net Hydrodynamic Load Capacity $W_{\mathrm{net}}$)

| Texture | File | Modes | `score_pinned` ($W_{\mathrm{net}}$) | $F$ | $\mu_{\mathrm{eff}}$ | Cavitation | $N=256$ diff | `res_inf` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Flat parallel ($h \equiv 1$) | `baseline/flat_lift.json` | 1 | **`0.000000`** | `1.00000` | $\infty$ | `0.0%` | — | `0.0e+00` |
| Circular dimple ($K=6$ proj.) | `baseline/dimple_k6_lift.json` | 35 | **`0.053320`** | `0.64911` | `12.1738` | `40.2%` | — | `9.8e-10` |
| 1D bidirectional cosine | `baseline/cos1d_lift.json` | 2 | **`0.298741`** | `0.57760` | `1.9334` | `47.9%` | — | `1.7e-09` |
| Bidirectional lens ($K=6$ proj.) | `baseline/lens_k6_lift.json` | 35 | **`0.330463`** | `0.62198` | `1.8822` | `35.4%` | — | `1.9e-09` |
| Optimized $K=2$ (6 modes) | `baseline/trig_k2_lift.json` | 6 | **`0.345426`** | `0.67767` | `1.9618` | `40.7%` | — | `1.2e-08` |
| **Record `TRIBO-JFO-LIFT` ($K=6$, 35 modes)** | `record/record_lift.json` | 35 | **`0.533936`** | `0.74970` | `1.4041` | `24.6%` | `0.005%` | `1.0e-08` |

## `TRIBO-JFO-FRIC` (Minimize Effective Hydrodynamic Friction $\mu_{\mathrm{eff}} = F / W_{\mathrm{net}}$)

| Texture | File | Modes | `score_pinned` ($\mu_{\mathrm{eff}}$) | $W_{\mathrm{net}}$ | $F$ | Cavitation | $N=256$ diff | `res_inf` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Circular dimple ($K=6$ proj.) | `baseline/dimple_k6_fric.json` | 35 | **`12.173755`** | `0.05332` | `0.64911` | `40.2%` | — | `9.8e-10` |
| 1D bidirectional cosine | `baseline/cos1d_fric.json` | 2 | **`1.933440`** | `0.29874` | `0.57760` | `47.9%` | — | `1.7e-09` |
| Bidirectional lens ($K=6$ proj.) | `baseline/lens_k6_fric.json` | 35 | **`1.882153`** | `0.33046` | `0.62198` | `35.4%` | — | `1.9e-09` |
| Optimized $K=2$ (6 modes) | `baseline/trig_k2_fric.json` | 6 | **`1.936542`** | `0.31041` | `0.60112` | `46.7%` | — | `1.9e-09` |
| **Record `TRIBO-JFO-FRIC` ($K=6$, 35 modes)** | `record/record_fric.json` | 35 | **`1.224753`** | `0.50124` | `0.61389` | `43.2%` | `0.098%` | `4.0e-09` |
