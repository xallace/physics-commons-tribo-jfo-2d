# Development & Derivation Log — TRIBO-JFO-2D

## 1. Formulation & Physical Mechanism

We consider an incompressible isothermal Newtonian lubricant film on the periodic-in-sliding domain $\Omega = \mathbb{T}^1 \times [0, 1]$ with ambient supply pressure $p = p_a = 0.2$ on the lateral boundaries $y \in \{0, 1\}$ and cavitation pressure $p_{\mathrm{cav}} = 0$.

Nondimensionalizing $x, y$ by period $L$, film thickness $h$ by $h_{\min}$, and pressure $p$ by $p_{\mathrm{ref}}$, with bearing number $\Lambda = 6\eta U L / (p_{\mathrm{ref}} h_{\min}^2) = 120.0$, the mass-conserving Elrod–Adams / JFO complementarity PDE reads:
$$\nabla \cdot (h^3 \nabla p) = \Lambda\,\frac{\partial (h \theta)}{\partial x}, \qquad p \ge 0,\quad 0 \le \theta \le 1,\quad p(1 - \theta) = 0.$$

### Exact Zero-Lift Theorem Without Cavitation
For any bidirectional texture satisfying $h(1 - x, y) = h(x, y)$:
- If $p_a$ is large enough that $p > 0$ everywhere ($\theta \equiv 1$), then $\tilde{p}(x, y) = 2 p_a - p(1 - x, y)$ satisfies the same linear elliptic PDE and boundary conditions, so by uniqueness $p(1 - x, y) - p_a = -(p(x, y) - p_a)$ and $W_{\mathrm{net}} = \iint (p - p_a)\,dx\,dy \equiv 0$.
- Verified numerically in `tests/test_check.py` (`test_02_linear_reynolds_zero_lift_theorem`, $|W_{\mathrm{net}}| < 10^{-11}$ at $p_a = 50$).

### Exact Energy Dissipation & Friction Identity
Testing the weak PDE against $\phi = p - p_a \in H^1_0(\Omega)$ and using Stampacchia's theorem ($\nabla p = 0$ a.e. on $\{p = 0\}$) gives:
$$\iint_\Omega h^3 |\nabla p|^2\,dx\,dy = \Lambda \iint_{\{p > 0\}} h\,\partial_x p\,dx\,dy = \Lambda \iint_\Omega h\theta\,\partial_x p\,dx\,dy.$$
Substituting into the dimensionless runner shear force $F = \iint (\theta/h + \frac{3}{\Lambda} h\theta\,\partial_x p)\,dx\,dy$ yields the exact positive-definite dissipation identity:
$$F(h) = \iint_\Omega \frac{\theta}{h}\,dx\,dy + \frac{3}{\Lambda^2}\iint_\Omega h^3 |\nabla p|^2\,dx\,dy.$$

### Rigorous Analytical Continuum Bounds (`search/verify_bounds.py`)
1. **Load-capacity upper bound ($W_{\mathrm{net}}$):** Adding any $x$-independent gauge $c(y)$ (since $\int_0^1 c(y)\,\partial_x p\,dx = 0$) and completing the square in $p_x$:
   $$\iint_\Omega h^3 p_y^2\,dx\,dy \le \frac{\Lambda^2}{4}\iint_{\{p>0\}} \frac{(h - c(y))^2}{h^3}\,dx\,dy.$$
   Combining $W_{\mathrm{net}} = \iint (\frac{1}{2} - y) p_y\,dx\,dy$ with pointwise Young's inequality (weight $\alpha(y) > 0$) and analytically maximizing the cubic rational function in $u = 1/h \in [1/2.5, 1]$ on 200 subintervals of $[0, 1/2]$ (replacing $(\frac{1}{2}-y)^2$ by its exact interval maximum $(0.5 - y_k)^2$, zero quadrature error) certifies:
   $$W_{\mathrm{net}} \le 2.861723 \qquad \forall\text{ measurable } h(x, y) \in [1.0, 2.5].$$
2. **Friction-coefficient lower bound ($\mu_{\mathrm{eff}} = F / W_{\mathrm{net}}$):** In the cavitated region $\{p = 0\}$, Poiseuille flux from $\{p > 0\}$ is strictly nonnegative into $\{p = 0\}$, so $\partial_x(h\theta) \ge 0$ starting from $\theta = 1, h \ge 1$ at rupture, giving $h\theta \ge 1 \implies \theta/h \ge 1/H_{\max}^2$. Together with $\iint h^3 |\nabla p|^2 \ge 12 W_{\mathrm{net}}^2$ and monotonicity of $W \mapsto 1/(H_{\max}^2 W) + (36/\Lambda^2) W$ on $(0, \Lambda/(6 H_{\max})) = (0, 8.0)$:
   $$\mu_{\mathrm{eff}}(h) \ge \frac{1}{2.5^2 \cdot 2.861723} + \frac{36}{120^2}\cdot 2.861723 = 0.063065.$$

## 2. Discretization Engineering: Why Exact-Face-`h` Matters

An initial prototype using cell-centered $h_{i,j}$ inside the 1st-order upwind Couette flux $\Lambda h_{i,j}\theta_{i,j}$ showed `3%–11%` $O(\Delta x)$ drift between $N=64, 128, 256$ even for smooth textures because $h$ itself was smeared by first-order upwinding inside the full-film zone.

Evaluating $h$ analytically at cell faces $h_{i+1/2, j}$ and upwinding only the scalar saturation $\theta_{i,j}$:
$$F_x(i+\tfrac{1}{2}, j) = \Lambda\,h(x_{i+1/2}, y_j)\,\theta_{i,j} - \frac{h(x_{i+1/2}, y_j)^3}{\Delta x}\big(p_{i+1,j} - p_{i,j}\big)$$
restores exact 2nd-order $O(\Delta x^2)$ accuracy throughout the full-film region while preserving monotone M-matrix mass conservation across the cavitation front. Result:
- `record_lift.json`: `W_net(128) = 0.533937` vs `W_net(256) = 0.533910` (**`0.0050%`** difference!), `energy_rel_err = 1.11e-16`.
- `record_fric.json`: `mu_eff(128) = 1.224753` vs `mu_eff(256) = 1.225951` (**`0.0978%`** difference!), `energy_rel_err = 2.00e-15`.

To keep `check.py` completely free of SciPy dependencies (running under `python3 -I` with NumPy only), we implemented an Inexact Active-Set Semismooth Newton solver with a pure-NumPy Schur-complement upwind sweep + spectral FFT/DST + 2-sweep Red-Black Gauss–Seidel preconditioner inside BiCGSTAB (`~2 s` per $128\times 128$ evaluation, matching sparse LU to `1e-9` residual).

## 3. Frequency Scaling & Multi-Modal Non-Convexity Log

1. **Bidirectional frequency scaling** (`Lambda=120, p_a=0.2, delta=1.5`): tiling a bidirectional lens or inverted-X pocket at spatial frequency $k = 1, 2, 4, 8$ decreases lift monotonically (`0.588 -> 0.465 -> 0.372 -> 0.316`), confirming that unlike unidirectional herringbone grooves, bidirectional JFO cavitation does not trivialize via high-frequency homogenization.
2. **Exact-adjoint multi-start search (`search/optimize_tribo.py`):**
   - Finite-difference verification of the discrete adjoint gradient: `4.40e-08` (`lift`) and `3.31e-08` (`fric`).
   - **`TRIBO-JFO-LIFT` ($K=6$, 11 starts):** `rand_2` stalled in a low basin (`0.3306`); `cos1d`, `dimple`, `lens`, `bow_tie`, `rect`, `k2_lift`, `rand_0/1/3` converged to a middle basin (`0.510–0.5195`); `inv_x` entered a higher distinct topological basin, polishing on $N=128$ to **`0.533936`** (`cav = 24.6%`, `mu_eff = 1.4041`).
   - **`TRIBO-JFO-FRIC` ($K=6$, 10 starts):** Starting from `best_lift` gave `mu = 1.2836`, whereas `rand_0` and `lens` converged to a distinct low-friction basin that expands the cavitated low-shear zone to `43.2%`, polishing on $N=128$ to **`1.224753`** (`W_net = 0.501235`, `F = 0.613889`).
