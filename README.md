# TRIBO-JFO-2D: Optimal Bidirectional 2D Hydrodynamic Bearing Surface Texture under Mass-Conserving JFO Cavitation

Companion verification package for the OpenRSI Physics Commons open problem proposal **`TRIBO-JFO-2D`**.

## Problem Overview

Consider a parallel sliding hydrodynamic bearing strip or mechanical face seal on the periodic-in-sliding domain $\Omega = \mathbb{T}^1 \times [0, 1]$ ($x \in [0, 1)$ periodic, ambient supply pressure $p = p_a = 0.2$ on both lateral edges $y = 0, 1$) governed by the dimensionless mass-conserving **Elrod–Adams / Jakobsson–Floberg–Olsson (JFO)** cavitation complementarity PDE:

$$\nabla \cdot \big(h^3 \nabla p\big) = \Lambda\,\frac{\partial (h \theta)}{\partial x}, \qquad p \ge 0,\quad 0 \le \theta \le 1,\quad p(1 - \theta) = 0,$$

with bearing number $\Lambda = 120.0$, ambient pressure $p_a = 0.2$, and admissible recess bounds $h(x, y) \in [1.0, 2.5]$ ($\delta = 1.5$).

To ensure identical load support under **bidirectional sliding** ($+U$ and $-U$, as in reciprocating piston rings, reversing journal bearings, and bidirectional face seals), $h(x, y)$ is restricted to exact $x$- and $y$-symmetric band-limited Fourier-cosine polynomials of isotropic degree $K = 6$ (35 modes):

$$h(x, y) = \sum_{\substack{m, n \ge 0 \\ m^2 + n^2 \le 36}} c_{m,n} \cos(2\pi m x)\cos(2\pi n y), \qquad 1.0 \le h(x, y) \le 2.5 \;\;\forall (x, y) \in \Omega.$$

**Why bidirectional JFO cavitation is fundamentally nonlinear and open:**
- Under the *linear* Reynolds equation (without cavitation), exact $x$-reversal symmetry forces $p(1-x, y) - p_a = -(p(x, y) - p_a)$, so net hydrodynamic lift $W_{\mathrm{net}} = \iint_\Omega (p - p_a)\,dx\,dy$ is **identically zero** for every admissible texture.
- Unlike unidirectional bearings (where infinitely fine herringbone grooves converge to the Muijderman narrow-groove limit), bidirectional herringbone grooves collapse into suction pumps upon flow reversal; 100% of the lift arises from nonlinear cavitation-rectified 2D inward pumping.

### Instances

1. **`TRIBO-JFO-LIFT`:** Maximize net hydrodynamic load-carrying capacity
   $$W_{\mathrm{net}}(h) = \iint_\Omega \big(p(x, y) - p_a\big)\,dx\,dy.$$
2. **`TRIBO-JFO-FRIC`:** Minimize effective hydrodynamic friction coefficient (for $W_{\mathrm{net}} > 0$)
   $$\mu_{\mathrm{eff}}(h) = \frac{F(h)}{W_{\mathrm{net}}(h)}, \qquad F(h) = \iint_\Omega \left(\frac{\theta}{h} + \frac{3}{\Lambda}\,h\theta\,\frac{\partial p}{\partial x}\right)dx\,dy = \iint_\Omega \left(\frac{\theta}{h} + \frac{3}{\Lambda^2}\,h^3|\nabla p|^2\right)dx\,dy.$$

## Verified Baselines, Records & Analytical Bounds

Every certificate below is verified deterministically by `python3 -I check.py` (pure Python 3 stdlib + NumPy, zero SciPy dependency, `N = 128`, exact complementarity `compl_inf = 0.0`, exact energy identity `energy_rel_err <= 2e-15`):

| Instance | Texture | File | Modes | `score_pinned` | $W_{\mathrm{net}}$ | $F$ | $\mu_{\mathrm{eff}}$ | Cavitation | $N=256$ diff |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `TRIBO-JFO-LIFT` | Flat parallel ($h\equiv 1$) | `baseline/flat_lift.json` | 1 | `0.000000` | `0.000000` | `1.00000` | $\infty$ | `0.0%` | — |
| `TRIBO-JFO-LIFT` | Circular dimple ($K=6$ proj.) | `baseline/dimple_k6_lift.json` | 35 | `0.053320` | `0.053321` | `0.64911` | `12.1738` | `40.2%` | — |
| `TRIBO-JFO-LIFT` | 1D bidirectional cosine | `baseline/cos1d_lift.json` | 2 | `0.298741` | `0.298742` | `0.57760` | `1.9334` | `47.9%` | — |
| `TRIBO-JFO-LIFT` | Bidirectional lens ($K=6$ proj.) | `baseline/lens_k6_lift.json` | 35 | `0.330463` | `0.330463` | `0.62198` | `1.8822` | `35.4%` | — |
| `TRIBO-JFO-LIFT` | Adjoint-opt $K=2$ | `baseline/trig_k2_lift.json` | 6 | `0.345426` | `0.345426` | `0.67767` | `1.9618` | `40.7%` | — |
| **`TRIBO-JFO-LIFT`** | **Record ($K=6$, 35 modes)** | **`record/record_lift.json`** | **35** | **`0.533936`** | **`0.533937`** | `0.74970` | `1.4041` | `24.6%` | **`0.0050%`** |
| `TRIBO-JFO-FRIC` | Circular dimple ($K=6$ proj.) | `baseline/dimple_k6_fric.json` | 35 | `12.173755` | `0.053321` | `0.64911` | `12.1738` | `40.2%` | — |
| `TRIBO-JFO-FRIC` | 1D bidirectional cosine | `baseline/cos1d_fric.json` | 2 | `1.933440` | `0.298742` | `0.57760` | `1.9334` | `47.9%` | — |
| `TRIBO-JFO-FRIC` | Bidirectional lens ($K=6$ proj.) | `baseline/lens_k6_fric.json` | 35 | `1.882153` | `0.330463` | `0.62198` | `1.8822` | `35.4%` | — |
| **`TRIBO-JFO-FRIC`** | **Record ($K=6$, 35 modes)** | **`record/record_fric.json`** | **35** | **`1.224753`** | `0.501235` | **`0.61389`** | **`1.2248`** | `43.2%` | **`0.0978%`** |

- **Pinned 0.1% acceptance cutoffs (`check.py`):**
  - `TRIBO-JFO-LIFT`: `score_pinned >= 0.534470`
  - `TRIBO-JFO-FRIC`: `score_pinned <= 1.223528`
- **Rigorous exact-rational continuum bounds (`search/verify_bounds.py`, `record/bounds_summary.json`):**
  - For every weak solution of the smooth $K = 6$ bidirectional class (and, more generally, every weak solution satisfying the physical streamline mass lower bound $h\theta \ge 1$ a.e. for doubly symmetric measurable textures $h \in L^\infty(\Omega)$, $1.0 \le h \le 2.5$, $h(1-x, y) = h(x, y)$, $h(x, 1-y) = h(x, y)$ a.e.):
    $$W_{\mathrm{net}} \le 1.828146 \;\;(\text{exact }\tfrac{182814531}{100000000}), \qquad \mu_{\mathrm{eff}} > 0.187229 \;\;(\text{exact }\tfrac{187229}{1000000}, \text{ for } W_{\mathrm{net}} > 0).$$
  - **Contribution (b) 10% improvement targets:** $W_{\mathrm{net}} \le 1.645$ (`TRIBO-JFO-LIFT`) and $\mu_{\mathrm{eff}} \ge 0.206$ (`TRIBO-JFO-FRIC`).

## Quick Start

```bash
# 1. Self-test the pure-NumPy verifier (zero SciPy dependency)
python3 -I check.py --selftest

# 2. Verify the pinned record certificates (with N=256 grid refinement check)
python3 -I check.py record/record_lift.json --refine
python3 -I check.py record/record_fric.json --refine

# 3. Independently audit the exact-rational continuum bounds (zero floating-point trust)
python3 -I search/verify_bounds.py --audit

# 4. Run the full 11-test verification & anti-gaming suite
python3 -I tests/test_check.py

# 5. Replay all 11 baselines & records
python3 -I compare.py
```

## Repository Contents

- `check.py` — Self-contained deterministic verifier (Python 3 stdlib + NumPy only; Exact-Face-`h` conservative Elrod–Adams / JFO Schur-FFT-RBGS BiCGSTAB active-set Newton solver + certified zero-slack Chebyshev–Bernstein branch-and-bound global `[1.0, 2.5]` thickness check with exact-`Fraction` conversion and refutation witnesses).
- `tests/test_check.py` — 11 independent tests (flat exact solution, linear-Reynolds zero-lift theorem, velocity-reversal symmetry, exact energy/conservation identity, streamline mass monotonicity, `128` vs `256` grid convergence, adversarial sub-grid 1D/2D and $10^{-14}$ certified box violation rejection, strict schema rejection, bit-identical CLI replay, pure-`Fraction` continuum bounds audit, and discrete dual-adjoint identity checks).
- `baseline/` — Classical and low-bandwidth baseline certificates (`flat`, `dimple_k6`, `cos1d`, `lens_k6`, `trig_k2`).
- `record/` — Pinned `K=6` record certificates (`record_lift.json`, `record_fric.json`), verified verdicts (`verdict_lift.json`, `verdict_fric.json`), and exact-rational continuum bound witnesses (`bounds_summary.json`).
- `search/optimize_tribo.py` — Reproducible exact-adjoint multi-start L-BFGS-B optimizer (uses SciPy sparse LU for search speed).
- `search/verify_bounds.py` — Exact-rational (`fractions.Fraction`) dual-adjoint & joint Legendre continuum bound certifier via degree-6 Bernstein positivity (pure Python + NumPy; `--audit` verifies saved certificate in exact $\mathbb{Q}$).
- `compare.py`, `comparison.json`, `comparison.md` — Full deterministic benchmark comparison.
- `log.md` — Derivation notes, numerical discretization analysis, and optimization log.
- `LICENSE` — Apache-2.0 (code) and CC BY 4.0 (documentation and JSON data artifacts).
