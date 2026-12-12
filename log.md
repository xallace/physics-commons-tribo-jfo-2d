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

### Rigorous Exact-Rational Continuum Bounds (`search/verify_bounds.py`, Revision 1)

*(Revision 1 replaces the Revision 0 bound $W_{\mathrm{net}} \le 2.861723$ / $\mu_{\mathrm{eff}} \ge 0.063065$, which had an invalid $y$-dependent Young weight $\alpha(y)$ applied to a global integral inequality and was looser than the smooth $K = 6$ bounds $W_{\mathrm{net}} < 16/7$ and $\mu_{\mathrm{eff}} > 53/700$.)*

**Exact scope.** The bounds below hold for:
- **Smooth $K = 6$ bidirectional class** (and any Lipschitz $h \in W^{1,\infty}(\Omega)$ with $1 \le h \le 2.5$, $h(1-x, y) = h(x, y)$, and $h(x, 1-y) = h(x, y)$): **every** weak solution $(p, \theta)$ of the Elrod–Adams / JFO complementarity PDE ($p - p_a \in H^1_0(\Omega)$, $p \ge 0$, $0 \le \theta \le 1$, $p(1-\theta) = 0$ a.e.), with **no** uniqueness assumption on $(p, \theta)$.
- **Doubly symmetric measurable extension:** all measurable $h \in L^\infty(\Omega)$ with $1 \le h \le 2.5$, $h(1-x, y) = h(x, y)$, and $h(x, 1-y) = h(x, y)$ a.e., over weak solutions $(p, \theta)$ satisfying the physical streamline mass lower bound $h\theta \ge 1$ a.e.

1. **Lemma 1 (Automatic streamline mass bound $h\theta \ge 1$ for Lipschitz textures):**
   - Testing the weak PDE against $x$-independent $\psi(y) \in H^1_0(0, 1)$ yields $\int_0^1 h^3 p_y\,dx = J_p$ (constant in $y$). Setting $F(y) := \int_0^1 h(x, y)^3 p(x, y)\,dx \in H^1(0, 1) \hookrightarrow C([0, 1])$, we have $F'(y) = J_p + \int_0^1 (3 h_y/h)(h^3 p)\,dx$, so $|F'(y) - J_p| \le M F(y)$ with $M = 3\|\partial_y h/h\|_\infty$. By Gronwall from $y=0$ (if $J_p \ge 0$) or from $y=1$ (if $J_p \le 0$), $F(y) \ge \min(e^{-M y}, e^{-M(1-y)}) p_a > 0$ for all $y \in [0, 1]$. Thus no horizontal streamline $\mathbb{T}^1 \times \{y\}$ can be completely cavitated.
   - Testing the weak PDE against $\varphi(1 - \min(p/\varepsilon, 1)) \in H^1_0(\Omega)$ for $\varphi \in C^\infty_c(\Omega), \varphi \ge 0$, using Stampacchia's theorem ($\nabla p = 0$ a.e. on $\{p = 0\}$) and letting $\varepsilon \to 0^+$, yields $\partial_x(h\theta) \ge \mathbf{1}_{\{p > 0\}} h_x$ in $\mathcal{D}'(\Omega)$. Since $h\theta = h \ge 1$ on $\{p > 0\}$ and every horizontal slice meets $\{p > 0\}$ on a positive-measure set, $h(x, y)\theta(x, y) \ge 1$ a.e. in $\Omega$.

2. **Part A — Dual-adjoint load-capacity upper bound ($W_{\mathrm{net}}$):**
   Let $u \in H^1_0(\Omega)$ be the unique weak solution (by Lax–Milgram, unconditionally unique for every measurable $h \in [1, 2.5]$) of $-\nabla \cdot (h^3 \nabla u) = 1$. By $x$- and $y$-symmetry of $h$, $u$ is $x$-even ($u_x$ is $x$-odd) and $y$-even ($u_y$ is $y$-odd). Testing the $u$-equation with $p - p_a$ and the JFO equation with $u$ gives:
   $$W_{\mathrm{net}} = \iint_\Omega (p - p_a)\,dx\,dy = \iint_\Omega h^3 \nabla u \cdot \nabla p\,dx\,dy = \Lambda \iint_\Omega h\theta\,u_x\,dx\,dy.$$
   Since $\frac{1+h}{2}$ is $x$-even and $1 \le h\theta \le h$ a.e., $\iint \frac{1+h}{2} u_x = 0$ and $|h\theta - \frac{1+h}{2}| \le \frac{h-1}{2}$ a.e. Testing $-\nabla\cdot(h^3\nabla u) = 1$ against $x$-independent $\psi(y)$ and using $y$-symmetry gives $\int_0^1 h^3 u_y\,dx = \frac{1}{2} - y$. Expanding $\iint h^3(u_y - \frac{1/2 - y}{2 h^3} - b(y)(\frac{1}{2} - y))^2 \ge 0$ against $\iint h^3(u_x^2 + u_y^2) = \iint (\frac{1}{2}-y) u_y$ yields, for any $b \in L^\infty(0, 1)$,
   $$\iint_\Omega h^3 u_x^2\,dx\,dy \le \frac{1}{4}\iint_\Omega \left(\tfrac{1}{2} - y\right)^2 \frac{(1 - 2 b(y) h^3)^2}{h^3}\,dx\,dy.$$
   Applying pointwise Young's inequality with a **global constant** $\alpha > 0$ ($\alpha = 192$) and partitioning $[0, 1/2]$ into 200 subintervals $[y_k, y_{k+1}]$ (bounding $(\frac{1}{2}-y)^2 \le (\frac{1}{2}-y_k)^2$ rigorously and certifying each degree-6 polynomial on $[1, 5/2]$ via exact `fractions.Fraction` Bernstein positivity):
   $$W_{\mathrm{net}} \le \frac{182814531}{100000000} \approx 1.828145 < 1.828146.$$

3. **Part B — Joint direct friction-coefficient lower bound ($\mu_{\mathrm{eff}} = F/W_{\mathrm{net}}$ for $W_{\mathrm{net}} > 0$):**
   From $F \ge \iint \frac{1}{h^2} + \frac{3}{\Lambda^2}\iint h^3 p_y^2$ and $\iint (\frac{1}{2}-y) h^3 p_y = J_p \int_0^1 (\frac{1}{2}-y)\,dy = 0$ (which holds for **any** constant $\beta_p \in \mathbb{R}$ without assuming uniqueness or $y$-symmetry of $p$), pointwise Young's inequality with global constants $\gamma = 75$ and $\beta_p = \frac{1}{10}$ gives:
   $$\iint_\Omega h^3 p_y^2\,dx\,dy \ge 2\gamma W_{\mathrm{net}} - \gamma^2 \iint_\Omega \left(\tfrac{1}{2} - y\right)^2 \frac{(1 - \beta_p h^3)^2}{h^3}\,dx\,dy.$$
   Combining with Part A (global constant $\alpha_\mu = 300$) to bound $F - \mu_0 W_{\mathrm{net}}$ from below and certifying each degree-6 polynomial on $[1, 5/2]$ over 200 subintervals in exact `fractions.Fraction` Bernstein arithmetic yields $F - \frac{187229}{1000000} W_{\mathrm{net}} \ge 1.208 \times 10^{-3} > 0$, hence:
   $$\mu_{\mathrm{eff}}(h) > \frac{187229}{1000000} = 0.187229 \qquad (\text{for every } W_{\mathrm{net}} > 0).$$

### Certified Global Thickness Check (`check.py`, Revision 1)

Under $u = \cos(2\pi x) \in [-1, 1]$, $v = \cos(2\pi y) \in [-1, 1]$, every $K = 6$ texture is an exact bivariate polynomial $P(u, v) = \sum c_{m,n} T_m(u) T_n(v)$ of bidegree $(6, 6)$. Revision 1 replaces the Revision 0 heuristic `257 x 257` grid + Nelder–Mead check (which missed narrow sub-grid dips such as $h = 1 + (1-t^2)((t-1/160)^2 - 1/40000)$) with a **certified zero-slack Chebyshev–Bernstein branch-and-bound verifier**:
1. Exact rational Chebyshev-to-Bernstein conversion in `fractions.Fraction` (depth-0 exact fast path certifies `flat` and `cos1d` with zero subdivisions and zero rounding error).
2. Vectorized outward-rounded De Casteljau subdivision tracking a rigorous floating-point error radius `rad` per box (`|B_exact - B_mid| <= rad`).
3. Fail-closed acceptance: `bounds_ok = True` ONLY when every sub-box covering $[-1, 1]^2$ is pruned with `min(B_mid) - rad >= 1.0` and `max(B_mid) + rad <= 2.5` (zero tolerance slack). Violating corners are refuted in exact `fractions.Fraction` arithmetic (`h = 1 + (1-t^2)((t-1/160)^2 - 1/40000)` is refuted in `< 2 ms`). All 11 baseline & record certificates certify in `0.4–12 ms`.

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
