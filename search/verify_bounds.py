#!/usr/bin/env python3
"""
Exact-Rational Variational Continuum Bound Certifier for TRIBO-JFO-2D.

Proves and independently certifies in EXACT rational arithmetic (fractions.Fraction,
ZERO quadrature error, ZERO floating-point rounding error) rigorous continuum bounds
for the Elrod–Adams / JFO complementarity PDE on Omega = T^1 x (0, 1):

    div(h^3 grad p) = Lambda * d_x(h * theta),
    p - p_a in H^1_0(Omega),  p >= 0,  0 <= theta <= 1,  p * (1 - theta) = 0  a.e.,

with Lambda = 120, p_a = 1/5, and 1 <= h(x, y) <= 5/2 = 2.5.

Scope of the theorem:
  - Smooth K = 6 bidirectional Fourier-cosine class (and any h in W^{1,inf}(Omega)
    satisfying 1 <= h <= 5/2, x-reversal symmetry h(1-x, y) = h(x, y), and
    centerline symmetry h(x, 1-y) = h(x, y)): holds for EVERY weak solution (p, theta),
    because h * theta >= 1 a.e. follows automatically from the weak PDE (Gronwall on
    F(y) = int_0^1 h^3 p dx rules out completely cavitated horizontal streamlines, and
    testing with phi * (1 - min(p/eps, 1)) gives d_x(h * theta) >= 1_{p>0} h_x).
  - Doubly symmetric measurable extension (h in L^inf(Omega), 1 <= h <= 5/2,
    h(1-x, y) = h(x, y) and h(x, 1-y) = h(x, y) a.e.): holds for every weak solution
    (p, theta) satisfying the physical streamline mass lower bound h * theta >= 1 a.e.

Neither bound assumes uniqueness or y-symmetry of the nonlinear solution (p, theta):
  - Part A (W_net upper bound) uses the linear adjoint potential u in H^1_0(Omega)
    solving -div(h^3 grad u) = 1 (unconditionally unique by Lax–Milgram, hence x-even
    and y-even), giving W_net = Lambda * int (h*theta - (1+h)/2) u_x dx dy,
    int_0^1 h^3 u_y dx = 1/2 - y, and for any b in L^inf(0, 1) and GLOBAL CONSTANT
    alpha > 0:
      W_net <= int_Omega [ (Lambda^2 / (8*alpha)) * (h-1)^2 / h^3
                           + (alpha / 8) * (1/2 - y)^2 * (1 - 2*b(y)*h^3)^2 / h^3 ] dx dy.
  - Part B (mu_eff = F / W_net lower bound for W_net > 0) combines the exact
    dissipation identity F = int(theta/h) + (3/Lambda^2) int h^3 |grad p|^2 with
    theta/h >= 1/h^2, the exact constant-flux identity int_0^1 h^3 p_y dx = J_p
    (so int (1/2-y) h^3 p_y = 0 for ANY constant beta without assuming p-uniqueness),
    pointwise Young's inequality with GLOBAL CONSTANTS (gamma >= 0, beta), and Part A
    with GLOBAL CONSTANT alpha_mu > 0 to certify F - mu_0 * W_net >= 0.

Every piecewise-constant interval bound on [y_k, y_{k+1}] subset [0, 1/2] replaces
(1/2 - y)^2 by its exact interval maximum (1/2 - y_k)^2 and certifies non-negativity
of the resulting degree-6 univariate polynomial on h in [1, 5/2] via exact rational
Bernstein positivity (with exact rational De Casteljau subdivision where needed).

Dependencies: Python 3 stdlib + NumPy ONLY (runs under `python3 -I`).
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LAMBDA_FRAC = Fraction(120, 1)
H_MIN_FRAC = Fraction(1, 1)
H_MAX_FRAC = Fraction(5, 2)
LAMBDA = float(LAMBDA_FRAC)
H_MIN = float(H_MIN_FRAC)
H_MAX = float(H_MAX_FRAC)


def _power_to_bernstein_exact(coeffs_h: List[Fraction], a: Fraction, b: Fraction) -> List[Fraction]:
    """
    Convert polynomial sum_{k=0}^d coeffs_h[k] * h^k on h in [a, b]
    into exact rational Bernstein coefficients B_0, ..., B_d on s = (h - a)/(b - a) in [0, 1].
    """
    d = len(coeffs_h) - 1
    L = b - a
    # Expand h^k = (a + L*s)^k = sum_{r=0}^k C(k, r) * a^(k-r) * L^r * s^r
    p_s = [Fraction(0)] * (d + 1)
    for k, ck in enumerate(coeffs_h):
        if ck == 0:
            continue
        for r in range(k + 1):
            p_s[r] += ck * math.comb(k, r) * (a ** (k - r)) * (L ** r)
    # Convert s^r to degree-d Bernstein basis: s^r = sum_{j=r}^d (C(j, r) / C(d, r)) * B_{d, j}(s)
    bern = [Fraction(0)] * (d + 1)
    for r, pr in enumerate(p_s):
        if pr == 0:
            continue
        denom = math.comb(d, r)
        for j in range(r, d + 1):
            bern[j] += pr * Fraction(math.comb(j, r), denom)
    return bern


def _de_casteljau_split_exact(bern: List[Fraction]) -> Tuple[List[Fraction], List[Fraction]]:
    """Exact rational midpoint De Casteljau split of a 1D Bernstein control polygon."""
    d = len(bern) - 1
    cur = list(bern)
    left = [cur[0]]
    right = [cur[d]]
    half = Fraction(1, 2)
    for _ in range(d):
        cur = [(cur[i] + cur[i + 1]) * half for i in range(len(cur) - 1)]
        left.append(cur[0])
        right.append(cur[-1])
    right.reverse()
    return left, right


def certify_poly_nonneg_exact(
    coeffs_h: List[Fraction],
    a: Fraction = H_MIN_FRAC,
    b: Fraction = H_MAX_FRAC,
    max_splits: int = 200,
) -> bool:
    """
    100% rigorous EXACT rational proof that sum_{k=0}^d coeffs_h[k] * h^k >= 0
    for ALL real h in [a, b], using Bernstein convex-hull positivity + adaptive
    exact rational De Casteljau bisection.
    """
    b0 = _power_to_bernstein_exact(coeffs_h, a, b)
    stack = [b0]
    splits = 0
    while stack:
        cur = stack.pop()
        if min(cur) >= 0:
            continue
        # Endpoint values are exact polynomial values: if either endpoint < 0, immediately false
        if cur[0] < 0 or cur[-1] < 0:
            return False
        if splits >= max_splits:
            return False
        splits += 1
        left, right = _de_casteljau_split_exact(cur)
        stack.append(right)
        stack.append(left)
    return True


def _poly_W_interval(M_k: Fraction, alpha: Fraction, d2_k: Fraction, b_k: Fraction) -> List[Fraction]:
    """
    Degree-6 polynomial in h:
      P_k(h) = M_k * h^3 - (Lambda^2 / (8*alpha)) * (h - 1)^2 - (alpha / 8) * d2_k * (1 - 2*b_k*h^3)^2.
    Non-negativity on [1, 5/2] certifies:
      (Lambda^2 / (8*alpha)) * (h-1)^2 / h^3 + (alpha / 8) * d2_k * (1 - 2*b_k*h^3)^2 / h^3 <= M_k.
    """
    A = (LAMBDA_FRAC * LAMBDA_FRAC) / (8 * alpha)
    D = (alpha * d2_k) / 8
    beta = 2 * b_k
    # -A*(h^2 - 2h + 1) - D*(1 - 2*beta*h^3 + beta^2*h^6) + M_k*h^3
    return [
        -A - D,                    # h^0
        2 * A,                     # h^1
        -A,                        # h^2
        M_k + 2 * D * beta,        # h^3
        Fraction(0),               # h^4
        Fraction(0),               # h^5
        -D * beta * beta,          # h^6
    ]


def _poly_mu_interval(
    m_k: Fraction,
    c_mu: Fraction,
    gamma: Fraction,
    alpha_mu: Fraction,
    beta_p: Fraction,
    d2_k: Fraction,
    b_k: Fraction,
) -> List[Fraction]:
    """
    Degree-6 polynomial in h:
      Q_k(h) = h - c_mu*(Lambda^2/(8*alpha_mu))*(h-1)^2
               - d2_k * [ (3*gamma^2/Lambda^2)*(1 - beta_p*h^3)^2
                          + c_mu*(alpha_mu/8)*(1 - 2*b_k*h^3)^2 ]
               - m_k * h^3.
    Non-negativity on [1, 5/2] certifies that the integrand of (F - mu_0 * W_net) is >= m_k.
    """
    A = c_mu * (LAMBDA_FRAC * LAMBDA_FRAC) / (8 * alpha_mu)
    Dp = d2_k * (3 * gamma * gamma) / (LAMBDA_FRAC * LAMBDA_FRAC)
    Du = d2_k * (c_mu * alpha_mu) / 8
    beta_u = 2 * b_k
    return [
        -A - Dp - Du,                                            # h^0
        Fraction(1) + 2 * A,                                     # h^1
        -A,                                                      # h^2
        2 * Dp * beta_p + 2 * Du * beta_u - m_k,                 # h^3
        Fraction(0),                                             # h^4
        Fraction(0),                                             # h^5
        -(Dp * beta_p * beta_p + Du * beta_u * beta_u),          # h^6
    ]


def _round_up_frac(val: float, denom: int = 10_000_000) -> Fraction:
    return Fraction(math.ceil(val * denom), denom)


def _round_down_frac(val: float, denom: int = 10_000_000) -> Fraction:
    return Fraction(math.floor(val * denom), denom)


def _round_nearest_frac(val: float, denom: int = 10_000) -> Fraction:
    return Fraction(round(val * denom), denom)


def search_and_certify_W_bound(n_intervals: int = 200) -> Dict[str, Any]:
    """Search optimal rational (alpha, {b_k, M_k}) and certify W_net <= W_UB in exact Q."""
    hs = np.linspace(H_MIN, H_MAX, 121)
    f_c = ((hs - 1.0) ** 2) / (hs ** 3)
    bs = np.linspace(0.0, 0.35, 141)
    f_2b = ((1.0 - 2.0 * bs[:, None] * (hs[None, :] ** 3)) ** 2) / (hs[None, :] ** 3)

    dy_f = 0.5 / n_intervals
    d2_arr = (0.5 - np.arange(n_intervals) * dy_f) ** 2

    # 1. Find near-optimal integer alpha (coarse step 4, then +/- 4 step 1)
    def score_alpha(a_int: int) -> float:
        a = float(a_int)
        t1 = (LAMBDA * LAMBDA / (8.0 * a)) * f_c[None, :]
        tot = 0.0
        for d2 in d2_arr[::4]:
            vals = t1 + (a / 8.0) * d2 * f_2b
            tot += float(np.min(np.max(vals, axis=1)))
        return tot

    best_a_coarse = min(range(172, 213, 4), key=score_alpha)
    best_alpha_int = min(range(best_a_coarse - 4, best_a_coarse + 5), key=score_alpha)

    alpha_frac = Fraction(best_alpha_int, 1)
    alpha_f = float(alpha_frac)
    dy_frac = Fraction(1, 2 * n_intervals)

    # 2. For each interval, pick clean rational b_k (denom 10^4) and certify tight rational M_k
    hs_fine = np.linspace(H_MIN, H_MAX, 401)
    f_c_fine = ((hs_fine - 1.0) ** 2) / (hs_fine ** 3)
    h3_fine = hs_fine ** 3
    witnesses: List[Dict[str, str]] = []
    total_ub_frac = Fraction(0)
    t1 = (LAMBDA * LAMBDA / (8.0 * alpha_f)) * f_c[None, :]
    for k in range(n_intervals):
        y_lo = Fraction(k, 2 * n_intervals)
        d2_k = (Fraction(1, 2) - y_lo) ** 2
        d2_f = float(d2_k)
        vals = t1 + (alpha_f / 8.0) * d2_f * f_2b
        row_max = np.max(vals, axis=1)
        idx = int(np.argmin(row_max))
        # Fine local scan around bs[idx]
        b_lo = max(0.0, float(bs[idx]) - 0.005)
        b_hi = min(0.4, float(bs[idx]) + 0.005)
        bs_loc = np.linspace(b_lo, b_hi, 41)
        f_loc = ((1.0 - 2.0 * bs_loc[:, None] * h3_fine[None, :]) ** 2) / h3_fine[None, :]
        v_loc = (LAMBDA * LAMBDA / (8.0 * alpha_f)) * f_c_fine[None, :] + (alpha_f / 8.0) * d2_f * f_loc
        b_best = float(bs_loc[int(np.argmin(np.max(v_loc, axis=1)))])
        b_k = _round_nearest_frac(b_best, denom=10_000)

        g_vals = (LAMBDA * LAMBDA / (8.0 * alpha_f)) * f_c_fine + (alpha_f / 8.0) * d2_f * (
            ((1.0 - 2.0 * float(b_k) * h3_fine) ** 2) / h3_fine
        )
        m_num = float(np.max(g_vals))
        bump = Fraction(1, 1_000_000)
        M_k = _round_up_frac(m_num, denom=1_000_000) + bump
        while not certify_poly_nonneg_exact(_poly_W_interval(M_k, alpha_frac, d2_k, b_k)):
            bump *= 2
            M_k = _round_up_frac(m_num, denom=1_000_000) + bump

        total_ub_frac += 2 * dy_frac * M_k
        witnesses.append({
            "k": str(k),
            "y_lo": str(y_lo),
            "y_hi": str(y_lo + dy_frac),
            "b": str(b_k),
            "M": str(M_k),
        })

    return {
        "n_half_intervals": n_intervals,
        "alpha": str(alpha_frac),
        "W_net_upper_bound_exact": str(total_ub_frac),
        "W_net_upper_bound_float": float(total_ub_frac),
        "witnesses": witnesses,
    }


def search_and_certify_mu_bound(n_intervals: int = 200) -> Dict[str, Any]:
    """
    Search clean rational (gamma, alpha_mu, beta_p, mu_0, {b_k, m_k}) and certify
    mu_eff >= mu_0 (for all W_net > 0) in exact Q using CONSTANT beta_p (zero p-uniqueness needed).
    """
    hs = np.linspace(H_MIN, H_MAX, 121)
    f_c = ((hs - 1.0) ** 2) / (hs ** 3)
    inv_h2 = 1.0 / (hs ** 2)
    bs = np.linspace(0.0, 0.35, 141)
    f_2b = ((1.0 - 2.0 * bs[:, None] * (hs[None, :] ** 3)) ** 2) / (hs[None, :] ** 3)

    dy_f = 0.5 / n_intervals
    d2_arr = (0.5 - np.arange(n_intervals) * dy_f) ** 2

    # Clean near-optimal rational constants (gamma=75, alpha_mu=300, beta_p=1/10)
    gamma_frac = Fraction(75, 1)
    alpha_mu_frac = Fraction(300, 1)
    beta_p_frac = Fraction(1, 10)
    dy_frac = Fraction(1, 2 * n_intervals)

    g_f = float(gamma_frac)
    a_f = float(alpha_mu_frac)
    bp_f = float(beta_p_frac)
    f_bp = ((1.0 - bp_f * (hs ** 3)) ** 2) / (hs ** 3)

    lo, hi = 0.0, 0.35
    for _ in range(20):
        mid = 0.5 * (lo + hi)
        base_h = inv_h2 - (mid * LAMBDA * LAMBDA / (8.0 * a_f)) * f_c
        tot = 0.0
        for d2 in d2_arr[::2]:
            row = base_h - (3.0 * g_f * g_f / (LAMBDA * LAMBDA)) * d2 * f_bp
            vals = row[None, :] - (mid * a_f / 8.0) * d2 * f_2b
            tot += float(np.max(np.min(vals, axis=1)))
        if tot >= 0.0:
            lo = mid
        else:
            hi = mid

    mu_num = (6.0 * g_f / (LAMBDA * LAMBDA)) + lo
    mu_0_frac = Fraction(math.floor((mu_num - 5e-5) * 1_000_000), 1_000_000)

    hs_fine = np.linspace(H_MIN, H_MAX, 401)
    f_c_fine = ((hs_fine - 1.0) ** 2) / (hs_fine ** 3)
    inv_h2_fine = 1.0 / (hs_fine ** 2)
    h3_fine = hs_fine ** 3
    f_bp_fine = ((1.0 - bp_f * h3_fine) ** 2) / h3_fine

    while True:
        c_mu_frac = mu_0_frac - (6 * gamma_frac) / (LAMBDA_FRAC * LAMBDA_FRAC)
        assert c_mu_frac > 0
        c_mu_f = float(c_mu_frac)
        base_h = inv_h2 - (c_mu_f * LAMBDA * LAMBDA / (8.0 * a_f)) * f_c
        base_h_fine = inv_h2_fine - (c_mu_f * LAMBDA * LAMBDA / (8.0 * a_f)) * f_c_fine

        witnesses: List[Dict[str, str]] = []
        total_margin_frac = Fraction(0)
        for k in range(n_intervals):
            y_lo = Fraction(k, 2 * n_intervals)
            d2_k = (Fraction(1, 2) - y_lo) ** 2
            d2_f = float(d2_k)
            row = base_h - (3.0 * g_f * g_f / (LAMBDA * LAMBDA)) * d2_f * f_bp
            vals = row[None, :] - (c_mu_f * a_f / 8.0) * d2_f * f_2b
            idx = int(np.argmax(np.min(vals, axis=1)))

            b_lo = max(0.0, float(bs[idx]) - 0.005)
            b_hi = min(0.4, float(bs[idx]) + 0.005)
            bs_loc = np.linspace(b_lo, b_hi, 41)
            f_loc = ((1.0 - 2.0 * bs_loc[:, None] * h3_fine[None, :]) ** 2) / h3_fine[None, :]
            row_fine = base_h_fine - (3.0 * g_f * g_f / (LAMBDA * LAMBDA)) * d2_f * f_bp_fine
            v_loc = row_fine[None, :] - (c_mu_f * a_f / 8.0) * d2_f * f_loc
            b_best = float(bs_loc[int(np.argmax(np.min(v_loc, axis=1)))])
            b_k = _round_nearest_frac(b_best, denom=10_000)

            q_vals = row_fine - (c_mu_f * a_f / 8.0) * d2_f * (
                ((1.0 - 2.0 * float(b_k) * h3_fine) ** 2) / h3_fine
            )
            m_num = float(np.min(q_vals))
            bump = Fraction(1, 1_000_000)
            m_k = _round_down_frac(m_num, denom=1_000_000) - bump
            while not certify_poly_nonneg_exact(
                _poly_mu_interval(m_k, c_mu_frac, gamma_frac, alpha_mu_frac, beta_p_frac, d2_k, b_k)
            ):
                bump *= 2
                m_k = _round_down_frac(m_num, denom=1_000_000) - bump

            total_margin_frac += 2 * dy_frac * m_k
            witnesses.append({
                "k": str(k),
                "y_lo": str(y_lo),
                "y_hi": str(y_lo + dy_frac),
                "b": str(b_k),
                "m": str(m_k),
            })

        if total_margin_frac > 0:
            break
        mu_0_frac -= Fraction(1, 10_000)

    return {
        "n_half_intervals": n_intervals,
        "gamma": str(gamma_frac),
        "alpha_mu": str(alpha_mu_frac),
        "beta_p": str(beta_p_frac),
        "mu_eff_lower_bound_exact": str(mu_0_frac),
        "mu_eff_lower_bound_float": float(mu_0_frac),
        "certified_integral_margin_exact": str(total_margin_frac),
        "certified_integral_margin_float": float(total_margin_frac),
        "witnesses": witnesses,
    }


def verify_exact_rational_certificate(summary: Dict[str, Any]) -> None:
    """
    Independent pure-Fraction audit of the saved certificate (ZERO floating-point trust!).
    Re-verifies every subinterval Bernstein proof and exact rational sum from scratch.
    """
    # 1. Audit W_net upper bound
    w_sec = summary["W_net_bound"]
    n_w = int(w_sec["n_half_intervals"])
    alpha = Fraction(w_sec["alpha"])
    assert alpha > 0
    dy = Fraction(1, 2 * n_w)
    assert len(w_sec["witnesses"]) == n_w

    total_ub = Fraction(0)
    for k, entry in enumerate(w_sec["witnesses"]):
        y_lo = Fraction(entry["y_lo"])
        y_hi = Fraction(entry["y_hi"])
        assert y_lo == Fraction(k, 2 * n_w) and y_hi == y_lo + dy
        d2_k = (Fraction(1, 2) - y_lo) ** 2
        b_k = Fraction(entry["b"])
        M_k = Fraction(entry["M"])
        poly = _poly_W_interval(M_k, alpha, d2_k, b_k)
        assert certify_poly_nonneg_exact(poly), f"W_net Bernstein certification failed at interval k={k}"
        total_ub += 2 * dy * M_k
    assert total_ub == Fraction(w_sec["W_net_upper_bound_exact"])

    # 2. Audit mu_eff lower bound
    m_sec = summary["mu_eff_bound"]
    n_m = int(m_sec["n_half_intervals"])
    gamma = Fraction(m_sec["gamma"])
    alpha_mu = Fraction(m_sec["alpha_mu"])
    beta_p = Fraction(m_sec["beta_p"])
    mu_0 = Fraction(m_sec["mu_eff_lower_bound_exact"])
    c_mu = mu_0 - (6 * gamma) / (LAMBDA_FRAC * LAMBDA_FRAC)
    assert gamma >= 0 and alpha_mu > 0 and c_mu > 0
    dy_m = Fraction(1, 2 * n_m)
    assert len(m_sec["witnesses"]) == n_m

    total_margin = Fraction(0)
    for k, entry in enumerate(m_sec["witnesses"]):
        y_lo = Fraction(entry["y_lo"])
        y_hi = Fraction(entry["y_hi"])
        assert y_lo == Fraction(k, 2 * n_m) and y_hi == y_lo + dy_m
        d2_k = (Fraction(1, 2) - y_lo) ** 2
        b_k = Fraction(entry["b"])
        m_k = Fraction(entry["m"])
        poly = _poly_mu_interval(m_k, c_mu, gamma, alpha_mu, beta_p, d2_k, b_k)
        assert certify_poly_nonneg_exact(poly), f"mu_eff Bernstein certification failed at interval k={k}"
        total_margin += 2 * dy_m * m_k
    assert total_margin == Fraction(m_sec["certified_integral_margin_exact"])
    assert total_margin > 0, "Certified integral margin must be strictly positive"


def certify_bounds(n_intervals: int = 200) -> Dict[str, Any]:
    w_cert = search_and_certify_W_bound(n_intervals=n_intervals)
    mu_cert = search_and_certify_mu_bound(n_intervals=n_intervals)

    summary: Dict[str, Any] = {
        "schema": "tribo-jfo-continuum-bounds-v2",
        "Lambda": str(LAMBDA_FRAC),
        "H_min": str(H_MIN_FRAC),
        "H_max": str(H_MAX_FRAC),
        "scope": {
            "primary_class": (
                "Smooth K=6 bidirectional Fourier-cosine class (and any Lipschitz h in W^{1,inf}(Omega) "
                "with 1 <= h <= 2.5, h(1-x, y) = h(x, y), h(x, 1-y) = h(x, y)); covers EVERY weak "
                "solution (p, theta) of the Elrod-Adams / JFO complementarity PDE (h*theta >= 1 a.e. "
                "holds automatically)."
            ),
            "measurable_extension": (
                "Doubly symmetric measurable textures h in L^inf(Omega) with 1 <= h <= 2.5, "
                "h(1-x, y) = h(x, y), and h(x, 1-y) = h(x, y) a.e., over all weak solutions "
                "(p, theta) satisfying the physical streamline mass lower bound h*theta >= 1 a.e."
            ),
            "nonlinear_uniqueness_assumed": False,
        },
        "W_net_upper_bound_rigorous": w_cert["W_net_upper_bound_float"],
        "W_net_upper_bound_exact": w_cert["W_net_upper_bound_exact"],
        "mu_eff_lower_bound_rigorous": mu_cert["mu_eff_lower_bound_float"],
        "mu_eff_lower_bound_exact": mu_cert["mu_eff_lower_bound_exact"],
        "W_net_bound": w_cert,
        "mu_eff_bound": mu_cert,
    }
    # Independent pure-Fraction audit before returning!
    verify_exact_rational_certificate(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Exact-rational continuum bound certifier for TRIBO-JFO-2D")
    parser.add_argument("--audit", action="store_true", help="Only audit existing record/bounds_summary.json in exact Q")
    args = parser.parse_args()

    out_path = ROOT / "record" / "bounds_summary.json"
    if not args.audit:
        summary = certify_bounds(n_intervals=200)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes((json.dumps(summary, indent=2) + "\n").encode("utf-8"))

    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    verify_exact_rational_certificate(loaded)
    print(f"EXACT-RATIONAL CERTIFIED W_net  <= {loaded['W_net_upper_bound_rigorous']:.6f}  (exact Q: {loaded['W_net_upper_bound_exact']})")
    print(f"EXACT-RATIONAL CERTIFIED mu_eff >  {loaded['mu_eff_lower_bound_rigorous']:.6f}  (exact Q: {loaded['mu_eff_lower_bound_exact']}, margin={loaded['mu_eff_bound']['certified_integral_margin_float']:.3e})")
    print(f"Independent pure-Fraction Bernstein audit: PASS ({out_path})")


if __name__ == "__main__":
    main()
