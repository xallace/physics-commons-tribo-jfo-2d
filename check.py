#!/usr/bin/env python3
"""
Deterministic Verifier for OpenRSI Physics Commons Proposal:
  TRIBO-JFO-2D — Optimal Bidirectional 2D Hydrodynamic Bearing Surface Texture
  under Mass-Conserving Elrod–Adams / Jakobsson–Floberg–Olsson (JFO) Cavitation.

Domain:
  Omega = T^1 x [0, 1]  (periodic in sliding direction x in [0, 1),
                         ambient supply pressure p = p_a at lateral edges y = 0, 1).

Governing PDE (dimensionless):
  div(h^3 grad p) = Lambda * d_x(h * theta),
  p >= 0,   0 <= theta <= 1,   p * (1 - theta) = 0,
  p(x, 0) = p(x, 1) = p_a,     periodic in x.

Fixed operating parameters:
  Lambda = 120.0   (bearing number 6 * eta * U * L / (p_ref * h_min^2))
  p_a    = 0.2     (ambient pressure above cavitation p_cav = 0)
  h_min  = 1.0,  h_max = 2.5  (maximum recess depth delta = 1.5)
  K      = 6       (isotropic Fourier-cosine bandwidth m^2 + n^2 <= 36; 35 modes)

Admissible texture class (exact bidirectional x- and y-reflection symmetry):
  h(x, y) = sum_{m>=0, n>=0, m^2+n^2<=K^2} c_{m,n} cos(2*pi*m*x) cos(2*pi*n*y)
  subject to 1.0 <= h(x, y) <= 2.5 everywhere on Omega.

Instances:
  - TRIBO-JFO-LIFT : maximize net hydrodynamic load capacity
        W_net = int_Omega (p - p_a) dx dy
  - TRIBO-JFO-FRIC : minimize effective hydrodynamic friction coefficient
        mu_eff = F / W_net   (for W_net > 0),
        where F = int_Omega [ theta / h + (3 / Lambda) * h * theta * dp/dx ] dx dy
                = int_Omega [ theta / h + (3 / Lambda^2) * h^3 |grad p|^2 ] dx dy.

Dependencies: Python 3 stdlib + NumPy ONLY (zero SciPy dependency; runs under `python3 -I`).
Usage:
  python3 -I check.py --selftest
  python3 -I check.py <submission.json> [--refine]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

SCHEMA_VERSION = "tribo-jfo-v1"
LAMBDA_PARAM = 120.0
P_AMBIENT = 0.2
H_MIN_ALLOWED = 1.0
H_MAX_ALLOWED = 2.5
H_MIN_EXACT = Fraction(1, 1)
H_MAX_EXACT = Fraction(5, 2)
K_BAND = 6
CERT_MAX_DEPTH = 28
CERT_MAX_BOXES = 40000

N_PINNED = 128
N_REFINE = 256
RES_TOL = 1e-6
COMPL_TOL = 1e-11
ENERGY_REL_TOL = 1e-7

# Pinned benchmark records and 0.1% acceptance cutoffs
INSTANCE_CONFIG: Dict[str, Dict[str, Any]] = {
    "TRIBO-JFO-LIFT": {
        "sense": "maximize",
        "metric": "W_net",
        "record_score": 0.533936,
        "record_cutoff": 0.534470,
        "refinement_band": 1e-3,
    },
    "TRIBO-JFO-FRIC": {
        "sense": "minimize",
        "metric": "mu_eff",
        "record_score": 1.224753,
        "record_cutoff": 1.223528,
        "refinement_band": 1e-3,
    },
}

VALID_MODES: List[Tuple[int, int]] = [
    (m, n)
    for m in range(K_BAND + 1)
    for n in range(K_BAND + 1)
    if m * m + n * n <= K_BAND * K_BAND
]
VALID_MODE_SET = set(VALID_MODES)


def round_floor_6(val: float) -> float:
    return float(Decimal(f"{val:.15f}").quantize(Decimal("0.000001"), rounding=ROUND_FLOOR))


def round_ceil_6(val: float) -> float:
    return float(Decimal(f"{val:.15f}").quantize(Decimal("0.000001"), rounding=ROUND_CEILING))


def validate_submission(data: Any) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """Validate JSON schema strictly and return (instance, m_arr, n_arr, c_arr)."""
    if not isinstance(data, dict):
        raise ValueError("Submission root must be a JSON object.")

    allowed_top = {"schema_version", "instance", "K", "modes", "notes"}
    extra_top = set(data.keys()) - allowed_top
    if extra_top:
        raise ValueError(f"Unexpected top-level keys: {sorted(extra_top)}")

    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION!r}.")

    instance = data.get("instance")
    if not isinstance(instance, str) or instance not in INSTANCE_CONFIG:
        raise ValueError(f"Unknown instance {instance!r}; expected one of {sorted(INSTANCE_CONFIG)}.")

    K_val = data.get("K")
    if isinstance(K_val, bool) or not isinstance(K_val, int) or K_val != K_BAND:
        raise ValueError(f"K must be integer {K_BAND}.")

    modes = data.get("modes")
    if not isinstance(modes, list) or len(modes) == 0:
        raise ValueError("modes must be a non-empty list.")
    if len(modes) > len(VALID_MODES):
        raise ValueError(f"At most {len(VALID_MODES)} modes allowed for K={K_BAND}.")

    seen = set()
    m_list: List[int] = []
    n_list: List[int] = []
    c_list: List[float] = []

    for idx, entry in enumerate(modes):
        if not isinstance(entry, dict):
            raise ValueError(f"modes[{idx}] must be an object.")
        if set(entry.keys()) != {"m", "n", "c"}:
            raise ValueError(f"modes[{idx}] must contain exactly keys 'm', 'n', 'c'.")
        m = entry["m"]
        n = entry["n"]
        c = entry["c"]
        if isinstance(m, bool) or not isinstance(m, int) or isinstance(n, bool) or not isinstance(n, int):
            raise ValueError(f"modes[{idx}] 'm' and 'n' must be integers.")
        if (m, n) not in VALID_MODE_SET:
            raise ValueError(f"modes[{idx}] has invalid mode ({m}, {n}) outside m,n>=0, m^2+n^2<={K_BAND**2}.")
        if (m, n) in seen:
            raise ValueError(f"Duplicate mode ({m}, {n}) at modes[{idx}].")
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not math.isfinite(float(c)):
            raise ValueError(f"modes[{idx}] 'c' must be a finite number.")
        seen.add((m, n))
        m_list.append(m)
        n_list.append(n)
        c_list.append(float(c))

    return (
        instance,
        np.asarray(m_list, dtype=np.int64),
        np.asarray(n_list, dtype=np.int64),
        np.asarray(c_list, dtype=np.float64),
    )


def eval_h_grid(
    m_arr: np.ndarray, n_arr: np.ndarray, c_arr: np.ndarray, x_1d: np.ndarray, y_1d: np.ndarray
) -> np.ndarray:
    """Fast separable evaluation of h(x_i, y_j) on a rectilinear grid."""
    cx = np.cos(2.0 * np.pi * np.outer(x_1d, m_arr))
    cy = np.cos(2.0 * np.pi * np.outer(y_1d, n_arr))
    return (cx * c_arr[None, :]) @ cy.T


def eval_h_scalar(m_arr: np.ndarray, n_arr: np.ndarray, c_arr: np.ndarray, x: float, y: float) -> float:
    return float(np.dot(c_arr, np.cos(2.0 * np.pi * m_arr * x) * np.cos(2.0 * np.pi * n_arr * y)))


def _nelder_mead_2d(fn, x0: float, y0: float, step: float, max_iter: int = 80) -> Tuple[float, float, float]:
    """Deterministic pure-NumPy 2D Nelder–Mead minimizer on [0, 0.5]^2."""
    def clamp(pt: np.ndarray) -> np.ndarray:
        return np.clip(pt, 0.0, 0.5)

    p0 = clamp(np.array([x0, y0], dtype=np.float64))
    p1 = clamp(np.array([x0 + (step if x0 + step <= 0.5 else -step), y0], dtype=np.float64))
    p2 = clamp(np.array([x0, y0 + (step if y0 + step <= 0.5 else -step)], dtype=np.float64))
    simplex = [p0, p1, p2]
    vals = [fn(p[0], p[1]) for p in simplex]

    for _ in range(max_iter):
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]
        vals = [vals[i] for i in order]
        if max(vals) - vals[0] < 1e-13 and np.linalg.norm(simplex[2] - simplex[0]) < 1e-10:
            break
        centroid = 0.5 * (simplex[0] + simplex[1])
        xr = clamp(centroid + (centroid - simplex[2]))
        fr = fn(xr[0], xr[1])
        if vals[0] <= fr < vals[1]:
            simplex[2], vals[2] = xr, fr
        elif fr < vals[0]:
            xe = clamp(centroid + 2.0 * (xr - centroid))
            fe = fn(xe[0], xe[1])
            if fe < fr:
                simplex[2], vals[2] = xe, fe
            else:
                simplex[2], vals[2] = xr, fr
        else:
            xc = clamp(centroid + 0.5 * (simplex[2] - centroid))
            fc = fn(xc[0], xc[1])
            if fc < vals[2]:
                simplex[2], vals[2] = xc, fc
            else:
                simplex[1] = clamp(0.5 * (simplex[0] + simplex[1]))
                simplex[2] = clamp(0.5 * (simplex[0] + simplex[2]))
                vals[1] = fn(simplex[1][0], simplex[1][1])
                vals[2] = fn(simplex[2][0], simplex[2][1])

    return float(simplex[0][0]), float(simplex[0][1]), float(vals[0])


def _build_cheb_to_bernstein_exact(deg: int = K_BAND) -> List[List[Fraction]]:
    """
    Build exact (deg+1) x (deg+1) rational matrix M such that
      T_m(2*s - 1) = sum_{j=0}^deg M[m][j] * B_{deg, j}(s)   for s in [0, 1].
    """
    T_u = [[Fraction(0)] * (deg + 1) for _ in range(deg + 1)]
    T_u[0][0] = Fraction(1)
    T_u[1][1] = Fraction(1)
    for m in range(2, deg + 1):
        for k in range(deg + 1):
            if k >= 1:
                T_u[m][k] += 2 * T_u[m - 1][k - 1]
            T_u[m][k] -= T_u[m - 2][k]

    P_s = [[Fraction(0)] * (deg + 1) for _ in range(deg + 1)]
    for m in range(deg + 1):
        for k in range(deg + 1):
            if T_u[m][k] == 0:
                continue
            for r in range(k + 1):
                coeff = math.comb(k, r) * (2 ** r) * ((-1) ** (k - r))
                P_s[m][r] += T_u[m][k] * coeff

    M = [[Fraction(0)] * (deg + 1) for _ in range(deg + 1)]
    for m in range(deg + 1):
        for r in range(deg + 1):
            if P_s[m][r] == 0:
                continue
            denom = math.comb(deg, r)
            for j in range(r, deg + 1):
                M[m][j] += P_s[m][r] * Fraction(math.comb(j, r), denom)
    return M


CHEB_TO_BERN_EXACT: List[List[Fraction]] = _build_cheb_to_bernstein_exact(K_BAND)


def _eval_poly_uv_exact(
    m_arr: np.ndarray, n_arr: np.ndarray, c_fracs: List[Fraction], u: Fraction, v: Fraction
) -> Fraction:
    """Exact rational evaluation of P(u, v) = sum c_{m,n} T_m(u) T_n(v)."""
    Tu = [Fraction(1), u]
    Tv = [Fraction(1), v]
    for _ in range(2, K_BAND + 1):
        Tu.append(2 * u * Tu[-1] - Tu[-2])
        Tv.append(2 * v * Tv[-1] - Tv[-2])
    total = Fraction(0)
    for m, n, cf in zip(m_arr, n_arr, c_fracs):
        total += cf * Tu[int(m)] * Tv[int(n)]
    return total


def _de_casteljau_split_1d(B: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized midpoint De Casteljau subdivision along a degree-K Bernstein axis."""
    X = np.moveaxis(B, axis, -1)
    d = X.shape[-1] - 1
    left = np.empty_like(X)
    right = np.empty_like(X)
    cur = X.copy()
    left[..., 0] = cur[..., 0]
    right[..., d] = cur[..., d]
    for r in range(1, d + 1):
        cur = 0.5 * (cur[..., :-1] + cur[..., 1:])
        left[..., r] = cur[..., 0]
        right[..., d - r] = cur[..., -1]
    return np.moveaxis(left, -1, axis), np.moveaxis(right, -1, axis)


def _uv_to_xy(u: float, v: float) -> List[float]:
    return [
        math.acos(max(-1.0, min(1.0, u))) / (2.0 * math.pi),
        math.acos(max(-1.0, min(1.0, v))) / (2.0 * math.pi),
    ]


def verify_continuous_bounds(
    m_arr: np.ndarray, n_arr: np.ndarray, c_arr: np.ndarray
) -> Dict[str, Any]:
    """
    Certified global thickness check for 1.0 <= h(x, y) <= 2.5 on Omega = T^1 x [0, 1]
    with ZERO tolerance slack.

    Under u = cos(2*pi*x) in [-1, 1], v = cos(2*pi*y) in [-1, 1],
      h(x, y) = P(u, v) = sum c_{m,n} T_m(u) T_n(v)
    is an exact bivariate polynomial of bidegree (K, K) = (6, 6).
      1. Convert exact IEEE-754 rational coefficients c_{m,n} into the exact rational
         Bernstein control net B0 on (s, t) = ((u+1)/2, (v+1)/2) in [0, 1]^2.
      2. Depth-0 exact rational fast path: if min(B0) >= 1 and max(B0) <= 5/2 in
         exact Fraction arithmetic, certify immediately with 0 subdivisions.
      3. Otherwise run vectorized outward-rounded De Casteljau Bernstein branch-and-bound:
         every active box carries a rigorous scalar error radius `rad` bounding the
         exact rational Bernstein net (`|B_exact - B_mid| <= rad`).
         - A box is pruned ONLY when `min(B_mid) - rad >= 1.0` AND `max(B_mid) + rad <= 2.5`.
         - If any exact dyadic box corner violates [1.0, 2.5] in exact Fraction arithmetic,
           immediately refute with an exact witness coordinate and value.
         - Fail-closed: `bounds_ok` is True ONLY if the entire domain [-1, 1]^2 is pruned.
    """
    deg = K_BAND
    n_ctrl = deg + 1
    c_fracs = [Fraction(float(c)) for c in c_arr]

    C = [[Fraction(0)] * n_ctrl for _ in range(n_ctrl)]
    for m, n, cf in zip(m_arr, n_arr, c_fracs):
        C[int(m)][int(n)] += cf

    is_1d_u = all(int(n) == 0 for n in n_arr)
    is_1d_v = all(int(m) == 0 for m in m_arr)

    if is_1d_u:
        B0_exact = [sum(CHEB_TO_BERN_EXACT[m][i] * C[m][0] for m in range(n_ctrl)) for i in range(n_ctrl)]
        b0_min_f, b0_max_f = min(B0_exact), max(B0_exact)
        if b0_min_f >= H_MIN_EXACT and b0_max_f <= H_MAX_EXACT:
            # Find tight sample endpoints in exact Fraction arithmetic
            u_vals = [Fraction(-1), Fraction(1)]
            e_vals = [_eval_poly_uv_exact(m_arr, n_arr, c_fracs, u, Fraction(1)) for u in u_vals]
            lo_i = 0 if e_vals[0] <= e_vals[1] else 1
            hi_i = 0 if e_vals[0] >= e_vals[1] else 1
            return {
                "bounds_ok": True,
                "status": "certified_exact_depth0",
                "method": "exact_chebyshev_bernstein_branch_and_bound",
                "cert_h_min_lo": float(b0_min_f),
                "cert_h_max_hi": float(b0_max_f),
                "h_min": float(e_vals[lo_i]),
                "h_min_xy": _uv_to_xy(float(u_vals[lo_i]), 1.0),
                "h_max": float(e_vals[hi_i]),
                "h_max_xy": _uv_to_xy(float(u_vals[hi_i]), 1.0),
                "max_depth_used": 0,
                "boxes_processed": 1,
            }
        B_mid = np.array([[float(x) for x in B0_exact]], dtype=np.float64)
        rad0 = max(abs(Fraction(float(x)) - x) for x in B0_exact)
        rad = np.array([float(rad0) * 1.01 + 1e-300], dtype=np.float64)
        boxes = np.array([[0.0, 1.0]], dtype=np.float64)
        is_1d = True
        dim_axis = "u"
    elif is_1d_v:
        B0_exact = [sum(CHEB_TO_BERN_EXACT[n][j] * C[0][n] for n in range(n_ctrl)) for j in range(n_ctrl)]
        b0_min_f, b0_max_f = min(B0_exact), max(B0_exact)
        if b0_min_f >= H_MIN_EXACT and b0_max_f <= H_MAX_EXACT:
            v_vals = [Fraction(-1), Fraction(1)]
            e_vals = [_eval_poly_uv_exact(m_arr, n_arr, c_fracs, Fraction(1), v) for v in v_vals]
            lo_i = 0 if e_vals[0] <= e_vals[1] else 1
            hi_i = 0 if e_vals[0] >= e_vals[1] else 1
            return {
                "bounds_ok": True,
                "status": "certified_exact_depth0",
                "method": "exact_chebyshev_bernstein_branch_and_bound",
                "cert_h_min_lo": float(b0_min_f),
                "cert_h_max_hi": float(b0_max_f),
                "h_min": float(e_vals[lo_i]),
                "h_min_xy": _uv_to_xy(1.0, float(v_vals[lo_i])),
                "h_max": float(e_vals[hi_i]),
                "h_max_xy": _uv_to_xy(1.0, float(v_vals[hi_i])),
                "max_depth_used": 0,
                "boxes_processed": 1,
            }
        B_mid = np.array([[float(x) for x in B0_exact]], dtype=np.float64)
        rad0 = max(abs(Fraction(float(x)) - x) for x in B0_exact)
        rad = np.array([float(rad0) * 1.01 + 1e-300], dtype=np.float64)
        boxes = np.array([[0.0, 1.0]], dtype=np.float64)
        is_1d = True
        dim_axis = "v"
    else:
        T = [[sum(CHEB_TO_BERN_EXACT[m][i] * C[m][n] for m in range(n_ctrl)) for n in range(n_ctrl)] for i in range(n_ctrl)]
        B0 = [[sum(T[i][n] * CHEB_TO_BERN_EXACT[n][j] for n in range(n_ctrl)) for j in range(n_ctrl)] for i in range(n_ctrl)]
        flat_B0 = [B0[i][j] for i in range(n_ctrl) for j in range(n_ctrl)]
        b0_min_f, b0_max_f = min(flat_B0), max(flat_B0)
        if b0_min_f >= H_MIN_EXACT and b0_max_f <= H_MAX_EXACT:
            corners_uv = [(Fraction(-1), Fraction(-1)), (Fraction(-1), Fraction(1)), (Fraction(1), Fraction(-1)), (Fraction(1), Fraction(1))]
            e_vals = [_eval_poly_uv_exact(m_arr, n_arr, c_fracs, u, v) for u, v in corners_uv]
            lo_i = min(range(4), key=lambda i: e_vals[i])
            hi_i = max(range(4), key=lambda i: e_vals[i])
            return {
                "bounds_ok": True,
                "status": "certified_exact_depth0",
                "method": "exact_chebyshev_bernstein_branch_and_bound",
                "cert_h_min_lo": float(b0_min_f),
                "cert_h_max_hi": float(b0_max_f),
                "h_min": float(e_vals[lo_i]),
                "h_min_xy": _uv_to_xy(float(corners_uv[lo_i][0]), float(corners_uv[lo_i][1])),
                "h_max": float(e_vals[hi_i]),
                "h_max_xy": _uv_to_xy(float(corners_uv[hi_i][0]), float(corners_uv[hi_i][1])),
                "max_depth_used": 0,
                "boxes_processed": 1,
            }
        B_mid = np.array([[[float(B0[i][j]) for j in range(n_ctrl)] for i in range(n_ctrl)]], dtype=np.float64)
        rad0 = max(abs(Fraction(float(x)) - x) for x in flat_B0)
        rad = np.array([float(rad0) * 1.01 + 1e-300], dtype=np.float64)
        boxes = np.array([[0.0, 1.0, 0.0, 1.0]], dtype=np.float64)
        is_1d = False
        dim_axis = "uv"

    if not np.all(np.isfinite(B_mid)) or not np.all(np.isfinite(rad)):
        return {
            "bounds_ok": False,
            "status": "non_finite_bernstein",
            "method": "exact_chebyshev_bernstein_branch_and_bound",
            "h_min": float("nan"),
            "h_max": float("nan"),
        }

    # Strict IEEE-754 float64 rounding envelope per De Casteljau averaging level:
    # fl(0.5*(a+b)) has error <= 2^-53 * max(|a|,|b|) + 2^-1074; EPS_STEP = 2.5e-16 > 2 * 2^-53.
    EPS_STEP = 2.5e-16
    RAD_INFLATE = 1.0 + 1e-12

    cert_lo_global = float("inf")
    cert_hi_global = float("-inf")
    best_min_val = float("inf")
    best_min_uv = (1.0, 1.0)
    best_max_val = float("-inf")
    best_max_uv = (1.0, 1.0)
    total_processed = 0

    for depth in range(CERT_MAX_DEPTH + 1):
        n_cur = B_mid.shape[0]
        total_processed += n_cur

        if is_1d:
            b_min = np.min(B_mid, axis=1) - rad
            b_max = np.max(B_mid, axis=1) + rad
            c0 = B_mid[:, 0]
            c1 = B_mid[:, deg]
            viol_lo = ((c0 + rad) < H_MIN_ALLOWED) | ((c1 + rad) < H_MIN_ALLOWED)
            viol_hi = ((c0 - rad) > H_MAX_ALLOWED) | ((c1 - rad) > H_MAX_ALLOWED)

            i0 = int(np.argmin(c0))
            i1 = int(np.argmin(c1))
            for val, s_pt in ((float(c0[i0]), float(boxes[i0, 0])), (float(c1[i1]), float(boxes[i1, 1]))):
                if val < best_min_val:
                    best_min_val = val
                    u_pt = 2.0 * s_pt - 1.0
                    best_min_uv = (u_pt, 1.0) if dim_axis == "u" else (1.0, u_pt)
            j0 = int(np.argmax(c0))
            j1 = int(np.argmax(c1))
            for val, s_pt in ((float(c0[j0]), float(boxes[j0, 0])), (float(c1[j1]), float(boxes[j1, 1]))):
                if val > best_max_val:
                    best_max_val = val
                    u_pt = 2.0 * s_pt - 1.0
                    best_max_uv = (u_pt, 1.0) if dim_axis == "u" else (1.0, u_pt)
        else:
            b_min = np.min(B_mid, axis=(1, 2)) - rad
            b_max = np.max(B_mid, axis=(1, 2)) + rad
            corners = np.stack([B_mid[:, 0, 0], B_mid[:, 0, deg], B_mid[:, deg, 0], B_mid[:, deg, deg]], axis=1)
            c_min = np.min(corners, axis=1)
            c_max = np.max(corners, axis=1)
            viol_lo = (c_min + rad) < H_MIN_ALLOWED
            viol_hi = (c_max - rad) > H_MAX_ALLOWED

            i_min = int(np.argmin(c_min))
            if float(c_min[i_min]) < best_min_val:
                best_min_val = float(c_min[i_min])
                k = int(np.argmin(corners[i_min]))
                s_pt = float(boxes[i_min, 0 if k < 2 else 1])
                t_pt = float(boxes[i_min, 2 if (k % 2 == 0) else 3])
                best_min_uv = (2.0 * s_pt - 1.0, 2.0 * t_pt - 1.0)
            i_max = int(np.argmax(c_max))
            if float(c_max[i_max]) > best_max_val:
                best_max_val = float(c_max[i_max])
                k = int(np.argmax(corners[i_max]))
                s_pt = float(boxes[i_max, 0 if k < 2 else 1])
                t_pt = float(boxes[i_max, 2 if (k % 2 == 0) else 3])
                best_max_uv = (2.0 * s_pt - 1.0, 2.0 * t_pt - 1.0)

        # Exact-Fraction refutation check on any violating dyadic corner
        if np.any(viol_lo):
            idx_v = int(np.where(viol_lo)[0][0])
            if is_1d:
                s_pt = float(boxes[idx_v, 0] if c0[idx_v] <= c1[idx_v] else boxes[idx_v, 1])
                uv = (2.0 * s_pt - 1.0, 1.0) if dim_axis == "u" else (1.0, 2.0 * s_pt - 1.0)
            else:
                k = int(np.argmin(corners[idx_v]))
                s_pt = float(boxes[idx_v, 0 if k < 2 else 1])
                t_pt = float(boxes[idx_v, 2 if (k % 2 == 0) else 3])
                uv = (2.0 * s_pt - 1.0, 2.0 * t_pt - 1.0)
            exact_v = _eval_poly_uv_exact(m_arr, n_arr, c_fracs, Fraction(uv[0]), Fraction(uv[1]))
            if exact_v < H_MIN_EXACT:
                return {
                    "bounds_ok": False,
                    "status": "refuted_lower",
                    "method": "exact_chebyshev_bernstein_branch_and_bound",
                    "h_min": float(exact_v),
                    "h_min_xy": _uv_to_xy(uv[0], uv[1]),
                    "h_max": best_max_val,
                    "h_max_xy": _uv_to_xy(best_max_uv[0], best_max_uv[1]),
                    "witness_uv": [uv[0], uv[1]],
                    "witness_exact": str(exact_v),
                    "max_depth_used": depth,
                    "boxes_processed": total_processed,
                }

        if np.any(viol_hi):
            idx_v = int(np.where(viol_hi)[0][0])
            if is_1d:
                s_pt = float(boxes[idx_v, 0] if c0[idx_v] >= c1[idx_v] else boxes[idx_v, 1])
                uv = (2.0 * s_pt - 1.0, 1.0) if dim_axis == "u" else (1.0, 2.0 * s_pt - 1.0)
            else:
                k = int(np.argmax(corners[idx_v]))
                s_pt = float(boxes[idx_v, 0 if k < 2 else 1])
                t_pt = float(boxes[idx_v, 2 if (k % 2 == 0) else 3])
                uv = (2.0 * s_pt - 1.0, 2.0 * t_pt - 1.0)
            exact_v = _eval_poly_uv_exact(m_arr, n_arr, c_fracs, Fraction(uv[0]), Fraction(uv[1]))
            if exact_v > H_MAX_EXACT:
                return {
                    "bounds_ok": False,
                    "status": "refuted_upper",
                    "method": "exact_chebyshev_bernstein_branch_and_bound",
                    "h_min": best_min_val,
                    "h_min_xy": _uv_to_xy(best_min_uv[0], best_min_uv[1]),
                    "h_max": float(exact_v),
                    "h_max_xy": _uv_to_xy(uv[0], uv[1]),
                    "witness_uv": [uv[0], uv[1]],
                    "witness_exact": str(exact_v),
                    "max_depth_used": depth,
                    "boxes_processed": total_processed,
                }

        # Prune boxes rigorously enclosed in [1.0, 2.5] with ZERO tolerance slack
        safe = (b_min >= H_MIN_ALLOWED) & (b_max <= H_MAX_ALLOWED)
        if np.any(safe):
            cert_lo_global = min(cert_lo_global, float(np.min(b_min[safe])))
            cert_hi_global = max(cert_hi_global, float(np.max(b_max[safe])))

        keep = ~safe
        if not np.any(keep):
            # Local polish of reported witness coordinates (strictly inside certified [cert_lo, cert_hi])
            min_xy_init = _uv_to_xy(best_min_uv[0], best_min_uv[1])
            max_xy_init = _uv_to_xy(best_max_uv[0], best_max_uv[1])
            rx, ry, rv = _nelder_mead_2d(
                lambda x, y: eval_h_scalar(m_arr, n_arr, c_arr, x, y), min_xy_init[0], min_xy_init[1], 1e-3
            )
            if rv < best_min_val:
                best_min_val, min_xy_final = max(rv, cert_lo_global), [rx, ry]
            else:
                min_xy_final = min_xy_init
            rx2, ry2, rv2 = _nelder_mead_2d(
                lambda x, y: -eval_h_scalar(m_arr, n_arr, c_arr, x, y), max_xy_init[0], max_xy_init[1], 1e-3
            )
            if -rv2 > best_max_val:
                best_max_val, max_xy_final = min(-rv2, cert_hi_global), [rx2, ry2]
            else:
                max_xy_final = max_xy_init
            assert cert_lo_global >= H_MIN_ALLOWED and cert_hi_global <= H_MAX_ALLOWED
            return {
                "bounds_ok": True,
                "status": "certified",
                "method": "exact_chebyshev_bernstein_branch_and_bound",
                "cert_h_min_lo": cert_lo_global,
                "cert_h_max_hi": cert_hi_global,
                "h_min": best_min_val,
                "h_min_xy": min_xy_final,
                "h_max": best_max_val,
                "h_max_xy": max_xy_final,
                "max_depth_used": depth,
                "boxes_processed": total_processed,
            }

        B_mid = B_mid[keep]
        rad = rad[keep]
        boxes = boxes[keep]

        if depth == CERT_MAX_DEPTH or B_mid.shape[0] > CERT_MAX_BOXES:
            return {
                "bounds_ok": False,
                "status": "uncertified_budget_exhausted",
                "method": "exact_chebyshev_bernstein_branch_and_bound",
                "cert_h_min_lo": min(cert_lo_global, float(np.min(b_min[keep]))),
                "cert_h_max_hi": max(cert_hi_global, float(np.max(b_max[keep]))),
                "h_min": best_min_val,
                "h_min_xy": _uv_to_xy(best_min_uv[0], best_min_uv[1]),
                "h_max": best_max_val,
                "h_max_xy": _uv_to_xy(best_max_uv[0], best_max_uv[1]),
                "max_depth_used": depth,
                "boxes_processed": total_processed,
                "remaining_boxes": int(B_mid.shape[0]),
            }

        if is_1d:
            max_abs = np.max(np.abs(B_mid), axis=1)
            B_L, B_R = _de_casteljau_split_1d(B_mid, axis=1)
            rad_new = (rad + float(deg) * EPS_STEP * max_abs + 1e-299) * RAD_INFLATE
            s_mid = 0.5 * (boxes[:, 0] + boxes[:, 1])
            boxes_L = np.stack([boxes[:, 0], s_mid], axis=1)
            boxes_R = np.stack([s_mid, boxes[:, 1]], axis=1)
            B_mid = np.concatenate([B_L, B_R], axis=0)
            rad = np.concatenate([rad_new, rad_new], axis=0)
            boxes = np.concatenate([boxes_L, boxes_R], axis=0)
        else:
            max_abs = np.max(np.abs(B_mid), axis=(1, 2))
            B_L, B_R = _de_casteljau_split_1d(B_mid, axis=1)
            B_LL, B_LU = _de_casteljau_split_1d(B_L, axis=2)
            B_RL, B_RU = _de_casteljau_split_1d(B_R, axis=2)
            rad_new = (rad + float(2 * deg) * EPS_STEP * max_abs + 1e-298) * RAD_INFLATE
            s_mid = 0.5 * (boxes[:, 0] + boxes[:, 1])
            t_mid = 0.5 * (boxes[:, 2] + boxes[:, 3])
            b_LL = np.stack([boxes[:, 0], s_mid, boxes[:, 2], t_mid], axis=1)
            b_LU = np.stack([boxes[:, 0], s_mid, t_mid, boxes[:, 3]], axis=1)
            b_RL = np.stack([s_mid, boxes[:, 1], boxes[:, 2], t_mid], axis=1)
            b_RU = np.stack([s_mid, boxes[:, 1], t_mid, boxes[:, 3]], axis=1)
            B_mid = np.concatenate([B_LL, B_LU, B_RL, B_RU], axis=0)
            rad = np.concatenate([rad_new, rad_new, rad_new, rad_new], axis=0)
            boxes = np.concatenate([b_LL, b_LU, b_RL, b_RU], axis=0)

    return {
        "bounds_ok": False,
        "status": "uncertified_budget_exhausted",
        "method": "exact_chebyshev_bernstein_branch_and_bound",
        "h_min": best_min_val,
        "h_max": best_max_val,
    }


def solve_jfo_exact_face(
    m_arr: np.ndarray,
    n_arr: np.ndarray,
    c_arr: np.ndarray,
    N: int,
    Lambda: float = LAMBDA_PARAM,
    p_a: float = P_AMBIENT,
    max_newton: int = 50,
) -> Dict[str, Any]:
    """
    Pure-NumPy conservative Exact-Face-h finite-volume solver for the 2D
    Elrod–Adams / JFO free-boundary complementarity problem on Omega = [0,1)_per x [0,1].

    Uses Inexact Active-Set Semismooth Newton with a Schur-complement upwind +
    FFT/DST + Red-Black Gauss–Seidel preconditioned BiCGSTAB linear solver.
    Zero SciPy dependency; exact discrete conservation, complementarity, and
    energy dissipation are verified independently after convergence.
    """
    dx = 1.0 / N
    dy = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    yc = (np.arange(N) + 0.5) * dy
    xe = ((np.arange(N) + 1.0) * dx) % 1.0
    yn = (np.arange(N) + 1.0) * dy
    y0 = np.array([0.0], dtype=np.float64)

    h_c = eval_h_grid(m_arr, n_arr, c_arr, xc, yc)
    h_E = eval_h_grid(m_arr, n_arr, c_arr, xe, yc)
    h_W = np.roll(h_E, 1, axis=0)
    h_N = eval_h_grid(m_arr, n_arr, c_arr, xc, yn)
    h_S = np.empty_like(h_N)
    h_S[:, 1:] = h_N[:, :-1]
    h_S[:, 0] = eval_h_grid(m_arr, n_arr, c_arr, xc, y0)[:, 0]

    cE = (h_E ** 3) / (dx * dx)
    cW = (h_W ** 3) / (dx * dx)
    cN = (h_N ** 3) / (dy * dy)
    cS = (h_S ** 3) / (dy * dy)
    cN[:, -1] *= 2.0
    cS[:, 0] *= 2.0
    diag_p = cE + cW + cN + cS
    inv_diag_p = 1.0 / diag_p

    lam_abs = abs(Lambda)
    forward = Lambda >= 0.0

    rhs = -(Lambda / dx) * (h_E - h_W)
    rhs[:, 0] += cS[:, 0] * p_a
    rhs[:, -1] += cN[:, -1] * p_a

    # Precompute spectral Laplacian inverse (periodic in x, half-cell Dirichlet in y)
    kx = np.fft.rfftfreq(N, d=dx)
    lam_x = (2.0 / dx * np.sin(np.pi * kx * dx)) ** 2
    ky_idx = np.arange(1, N + 1)
    S_y = np.sin(np.pi * np.outer(yc, ky_idx)) * math.sqrt(2.0 / N)
    lam_y = (2.0 / dy * np.sin(0.5 * np.pi * ky_idx * dy)) ** 2
    h3_mean = float(np.mean(h_c ** 3))
    inv_eig = 1.0 / (h3_mean * (lam_x[:, None] + lam_y[None, :]))
    h3_ratio = h3_mean / (h_c ** 3)

    ii, jj = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    red = ((ii + jj) & 1) == 0
    black = ~red

    def apply_M(u: np.ndarray, active: np.ndarray) -> np.ndarray:
        p = np.where(active, u, 0.0)
        r = np.where(~active, u, 0.0)
        out = diag_p * p - cE * np.roll(p, -1, axis=0) - cW * np.roll(p, 1, axis=0)
        out[:, :-1] -= cN[:, :-1] * p[:, 1:]
        out[:, 1:] -= cS[:, 1:] * p[:, :-1]
        if forward:
            out += -(lam_abs / dx) * (h_E * r - h_W * np.roll(r, 1, axis=0))
        else:
            out += (lam_abs / dx) * (h_E * np.roll(r, -1, axis=0) - h_W * r)
        return out

    def rb_gs_active(v_act: np.ndarray, p_init: np.ndarray, active: np.ndarray, sweeps: int = 2) -> np.ndarray:
        p = p_init.copy()
        for _ in range(sweeps):
            for mask in (red, black):
                m = active & mask
                nb = cE * np.roll(p, -1, axis=0) + cW * np.roll(p, 1, axis=0)
                nb[:, :-1] += cN[:, :-1] * p[:, 1:]
                nb[:, 1:] += cS[:, 1:] * p[:, :-1]
                p = np.where(m, (v_act + nb) * inv_diag_p, p)
        return p

    def apply_precond(v: np.ndarray, active: np.ndarray) -> np.ndarray:
        inact = ~active
        r_pre = np.zeros_like(v)
        if np.any(inact) and lam_abs > 0.0:
            inv_c = -(dx / lam_abs)
            cur = np.zeros(N, dtype=np.float64)
            if forward:
                for _ in range(2):
                    for i in range(N):
                        m = inact[i]
                        cur = np.where(m, (h_W[i] * cur + inv_c * v[i]) / h_E[i], 0.0)
                        r_pre[i] = cur
            else:
                for _ in range(2):
                    for i in range(N - 1, -1, -1):
                        m = inact[i]
                        cur = np.where(m, (h_E[i] * cur + inv_c * v[i]) / h_W[i], 0.0)
                        r_pre[i] = cur

        if forward:
            v_act = np.where(active, v - (lam_abs / dx) * h_W * np.roll(r_pre, 1, axis=0), 0.0)
        else:
            v_act = np.where(active, v - (lam_abs / dx) * h_E * np.roll(r_pre, -1, axis=0), 0.0)

        vt = np.fft.rfft((v_act * h3_ratio) @ S_y, axis=0)
        p_pre = np.where(active, np.fft.irfft(vt * inv_eig, n=N, axis=0) @ S_y.T, 0.0)
        p_pre = rb_gs_active(v_act, p_pre, active, sweeps=2)
        return np.where(active, p_pre, r_pre)

    def bicgstab(rhs_b: np.ndarray, active: np.ndarray, x0: np.ndarray, tol: float, max_it: int) -> Tuple[np.ndarray, int]:
        x = x0.copy()
        r_vec = rhs_b - apply_M(x, active)
        r_hat = r_vec.copy()
        bnorm = max(float(np.linalg.norm(rhs_b)), 1.0)
        if float(np.linalg.norm(r_vec)) / bnorm < tol:
            return x, 0
        rho = alpha = omega = 1.0
        v_vec = np.zeros_like(x)
        p_vec = np.zeros_like(x)
        for k in range(max_it):
            rho_new = float(np.sum(r_hat * r_vec))
            if abs(rho_new) < 1e-30:
                break
            beta = (rho_new / rho) * (alpha / omega)
            p_vec = r_vec + beta * (p_vec - omega * v_vec)
            y_vec = apply_precond(p_vec, active)
            v_vec = apply_M(y_vec, active)
            denom = float(np.sum(r_hat * v_vec))
            if abs(denom) < 1e-30:
                break
            alpha = rho_new / denom
            s_vec = r_vec - alpha * v_vec
            if float(np.linalg.norm(s_vec)) / bnorm < tol:
                x = x + alpha * y_vec
                return x, k + 1
            z_vec = apply_precond(s_vec, active)
            t_vec = apply_M(z_vec, active)
            tt = float(np.sum(t_vec * t_vec))
            omega = float(np.sum(t_vec * s_vec)) / tt if tt > 1e-30 else 0.0
            x = x + alpha * y_vec + omega * z_vec
            r_vec = s_vec - omega * t_vec
            if float(np.linalg.norm(r_vec)) / bnorm < tol:
                return x, k + 1
            rho = rho_new
        return x, max_it

    active = np.ones((N, N), dtype=bool)
    u = np.full((N, N), p_a, dtype=np.float64)
    prev_states = set()
    converged = False
    total_krylov = 0
    p = np.full((N, N), p_a, dtype=np.float64)
    r = np.zeros((N, N), dtype=np.float64)

    for it in range(max_newton):
        u, kit = bicgstab(rhs, active, u, tol=1e-4, max_it=45)
        total_krylov += kit
        p = np.where(active, u, 0.0)
        r = np.where(~active, u, 0.0)
        new_active = np.where(active, p >= -1e-11, r < -1e-11)

        if np.array_equal(new_active, active):
            # Polish converged active set to tight residual
            u, kit2 = bicgstab(rhs, active, u, tol=1e-14, max_it=120)
            total_krylov += kit2
            p = np.where(active, u, 0.0)
            r = np.where(~active, u, 0.0)
            new_active2 = np.where(active, p >= -1e-12, r < -1e-12)
            if np.array_equal(new_active2, active):
                converged = True
                break
            active = new_active2
            continue

        state_key = new_active.tobytes()
        if state_key in prev_states:
            # Polish before breaking any 2-cycle
            u, kit2 = bicgstab(rhs, active, u, tol=1e-13, max_it=100)
            total_krylov += kit2
            p = np.where(active, u, 0.0)
            r = np.where(~active, u, 0.0)
            viol_p = np.where(active, -p, -1.0)
            viol_r = np.where(~active, -r, -1.0)
            max_vp = float(np.max(viol_p))
            max_vr = float(np.max(viol_r))
            if max_vp >= max_vr and max_vp > 1e-12:
                active[np.unravel_index(int(np.argmax(viol_p)), active.shape)] = False
            elif max_vr > 1e-12:
                active[np.unravel_index(int(np.argmax(viol_r)), active.shape)] = True
            else:
                converged = True
                break
        else:
            prev_states.add(state_key)
            active = new_active

    theta = 1.0 - r

    # Independent conservative flux residual verification
    dp_E = (np.roll(p, -1, axis=0) - p) / dx
    if forward:
        flux_E = Lambda * h_E * theta - (h_E ** 3) * dp_E
    else:
        flux_E = Lambda * h_E * np.roll(theta, -1, axis=0) - (h_E ** 3) * dp_E
    flux_W = np.roll(flux_E, 1, axis=0)

    dp_N = np.empty_like(p)
    dp_N[:, :-1] = (p[:, 1:] - p[:, :-1]) / dy
    dp_N[:, -1] = (p_a - p[:, -1]) / (0.5 * dy)
    dp_S = np.empty_like(p)
    dp_S[:, 1:] = dp_N[:, :-1]
    dp_S[:, 0] = (p[:, 0] - p_a) / (0.5 * dy)

    flux_N = -(h_N ** 3) * dp_N
    flux_S = -(h_S ** 3) * dp_S
    res = (flux_E - flux_W) / dx + (flux_N - flux_S) / dy

    # Exact discrete energy dissipation identity:
    #   LHS = int h^3 |grad p|^2 dx dy,   RHS = Lambda * int h_E * theta_upw * dp_E dx dy
    lhs = float(
        np.mean((h_E ** 3) * (dp_E ** 2))
        + np.mean((h_N[:, :-1] ** 3) * (dp_N[:, :-1] ** 2)) * (N - 1) / N
        + 0.5 * np.mean((h_N[:, -1] ** 3) * (dp_N[:, -1] ** 2)) / N
        + 0.5 * np.mean((h_S[:, 0] ** 3) * (dp_S[:, 0] ** 2)) / N
    )
    if forward:
        rhs_energy = float(Lambda * np.mean(h_E * theta * dp_E))
    else:
        rhs_energy = float(Lambda * np.mean(h_E * np.roll(theta, -1, axis=0) * dp_E))

    energy_rel_err = abs(lhs - rhs_energy) / max(abs(lhs), 1e-12) if lhs > 1e-12 else abs(lhs - rhs_energy)

    W_net = float(np.mean(p - p_a))
    F_couette = float(np.mean(theta / h_c))
    F_poiseuille = float((3.0 / (Lambda * Lambda)) * lhs)
    F_total = F_couette + F_poiseuille
    mu_eff = float(F_total / W_net) if W_net > 0.0 else float("inf")

    res_inf = float(np.max(np.abs(res)))
    min_p = float(np.min(p))
    min_theta = float(np.min(theta))
    max_theta = float(np.max(theta))
    compl_inf = float(np.max(np.abs(p * (1.0 - theta))))
    cav_frac = float(np.mean(theta < 1.0 - 1e-9))

    pde_ok = (
        converged
        and res_inf <= RES_TOL
        and min_p >= -1e-11
        and min_theta >= -1e-11
        and max_theta <= 1.0 + 1e-11
        and compl_inf <= COMPL_TOL
        and energy_rel_err <= ENERGY_REL_TOL
    )

    return {
        "N": N,
        "converged": converged,
        "newton_iters": it + 1,
        "krylov_iters": total_krylov,
        "pde_ok": bool(pde_ok),
        "W_net": W_net,
        "F": F_total,
        "F_couette": F_couette,
        "F_poiseuille": F_poiseuille,
        "mu_eff": mu_eff,
        "cav_frac": cav_frac,
        "p_max": float(np.max(p)),
        "res_inf": res_inf,
        "compl_inf": compl_inf,
        "min_p": min_p,
        "min_theta": min_theta,
        "max_theta": max_theta,
        "energy_lhs": lhs,
        "energy_rhs": rhs_energy,
        "energy_rel_err": energy_rel_err,
    }


def check_submission(data: Any, sha256_hex: str = "", force_refine: bool = False) -> Dict[str, Any]:
    instance, m_arr, n_arr, c_arr = validate_submission(data)
    cfg = INSTANCE_CONFIG[instance]
    bounds = verify_continuous_bounds(m_arr, n_arr, c_arr)

    if not bounds["bounds_ok"]:
        status = bounds.get("status", "failed")
        if status == "uncertified_budget_exhausted":
            reason = (
                f"Global film-thickness box [{H_MIN_ALLOWED}, {H_MAX_ALLOWED}] could not be certified "
                f"within subdivision budget (certified enclosure [{bounds.get('cert_h_min_lo', float('nan')):.12f}, "
                f"{bounds.get('cert_h_max_hi', float('nan')):.12f}]; shrink slightly into the interior if touching tangentially)."
            )
        else:
            reason = (
                f"Certified global film-thickness box violated ({status}): "
                f"h_min={bounds['h_min']:.12f} (must be >= {H_MIN_ALLOWED}), "
                f"h_max={bounds['h_max']:.12f} (must be <= {H_MAX_ALLOWED})."
            )
        return {
            "schema_version": SCHEMA_VERSION,
            "instance": instance,
            "valid": False,
            "reason": reason,
            "sha256": sha256_hex,
            "n_modes": int(len(c_arr)),
            "bounds": bounds,
        }

    sol = solve_jfo_exact_face(m_arr, n_arr, c_arr, N=N_PINNED)
    if not sol["pde_ok"]:
        return {
            "schema_version": SCHEMA_VERSION,
            "instance": instance,
            "valid": False,
            "reason": f"JFO complementarity solver failed certification (res={sol['res_inf']:.2e}, compl={sol['compl_inf']:.2e}).",
            "sha256": sha256_hex,
            "n_modes": int(len(c_arr)),
            "bounds": bounds,
            "solve_128": sol,
        }

    if instance == "TRIBO-JFO-LIFT":
        raw_score = sol["W_net"]
        score_pinned = round_floor_6(raw_score)
        beats_record = score_pinned >= cfg["record_cutoff"]
        near_cutoff = score_pinned >= cfg["record_cutoff"] - cfg["refinement_band"]
    else:
        if sol["W_net"] <= 0.0:
            return {
                "schema_version": SCHEMA_VERSION,
                "instance": instance,
                "valid": False,
                "reason": f"Non-positive net load capacity W_net={sol['W_net']:.6f}; mu_eff = F/W_net undefined.",
                "sha256": sha256_hex,
                "n_modes": int(len(c_arr)),
                "bounds": bounds,
                "solve_128": sol,
            }
        raw_score = sol["mu_eff"]
        score_pinned = round_ceil_6(raw_score)
        beats_record = score_pinned <= cfg["record_cutoff"]
        near_cutoff = score_pinned <= cfg["record_cutoff"] + cfg["refinement_band"]

    verdict: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "instance": instance,
        "valid": True,
        "sha256": sha256_hex,
        "n_modes": int(len(c_arr)),
        "K": K_BAND,
        "N_pinned": N_PINNED,
        "metric": cfg["metric"],
        "sense": cfg["sense"],
        "score_raw": raw_score,
        "score_pinned": score_pinned,
        "record_score": cfg["record_score"],
        "record_cutoff": cfg["record_cutoff"],
        "beats_record_cutoff": bool(beats_record),
        "W_net": sol["W_net"],
        "F": sol["F"],
        "mu_eff": sol["mu_eff"],
        "cav_frac": sol["cav_frac"],
        "p_max": sol["p_max"],
        "res_inf": sol["res_inf"],
        "compl_inf": sol["compl_inf"],
        "energy_rel_err": sol["energy_rel_err"],
        "newton_iters": sol["newton_iters"],
        "bounds": bounds,
    }

    if force_refine or near_cutoff:
        sol256 = solve_jfo_exact_face(m_arr, n_arr, c_arr, N=N_REFINE)
        ref_val = sol256["W_net"] if instance == "TRIBO-JFO-LIFT" else sol256["mu_eff"]
        rel_diff = abs(ref_val - raw_score) / max(abs(ref_val), 1e-12)
        verdict["refine_256"] = {
            "N": N_REFINE,
            "pde_ok": sol256["pde_ok"],
            "W_net": sol256["W_net"],
            "F": sol256["F"],
            "mu_eff": sol256["mu_eff"],
            "cav_frac": sol256["cav_frac"],
            "res_inf": sol256["res_inf"],
            "compl_inf": sol256["compl_inf"],
            "energy_rel_err": sol256["energy_rel_err"],
            "grid_rel_diff_128_vs_256": rel_diff,
        }
        verdict["refinement_note"] = (
            f"Score is near or beats record_cutoff; automatic N={N_REFINE} check gives "
            f"{cfg['metric']}={ref_val:.6f} (relative grid difference {rel_diff * 100:.4f}% vs N={N_PINNED}). "
            f"Independent higher-resolution verification is recommended for borderline record claims."
        )

    return verdict


def run_selftest() -> Dict[str, Any]:
    # 1. Flat surface: W_net == 0, F == 1.0
    flat = {"schema_version": SCHEMA_VERSION, "instance": "TRIBO-JFO-LIFT", "K": K_BAND,
            "modes": [{"m": 0, "n": 0, "c": 1.0}]}
    v_flat = check_submission(flat)
    assert v_flat["valid"] and abs(v_flat["W_net"]) < 1e-11 and abs(v_flat["F"] - 1.0) < 1e-11

    # 2. Pure 1D cosine h(x) = 1.75 + 0.75 cos(2*pi*x): exact bidirectional symmetry & cavitation
    cos1d = {"schema_version": SCHEMA_VERSION, "instance": "TRIBO-JFO-LIFT", "K": K_BAND,
             "modes": [{"m": 0, "n": 0, "c": 1.75}, {"m": 1, "n": 0, "c": 0.75}]}
    v_cos = check_submission(cos1d)
    assert v_cos["valid"] and v_cos["W_net"] > 0.25 and v_cos["energy_rel_err"] < 1e-8
    s_rev = solve_jfo_exact_face(
        np.array([0, 1]), np.array([0, 0]), np.array([1.75, 0.75]), N=N_PINNED, Lambda=-LAMBDA_PARAM
    )
    assert abs(s_rev["W_net"] - v_cos["W_net"]) < 1e-10 and abs(s_rev["F"] - v_cos["F"]) < 1e-10

    # 3. Continuous box violation must be rejected (including narrow sub-grid dip!)
    bad_box = {"schema_version": SCHEMA_VERSION, "instance": "TRIBO-JFO-LIFT", "K": K_BAND,
               "modes": [{"m": 0, "n": 0, "c": 1.75}, {"m": 1, "n": 0, "c": 0.80}]}
    v_bad = check_submission(bad_box)
    assert not v_bad["valid"]

    # 4. Narrow sub-grid dip: h = 1 + (1 - t^2)((t - 1/160)^2 - 1/40000), t = cos(2*pi*x)
    #    Exact min at t = 1/160 is 0.9999750009765625 < 1.0, invisible to a 257-pt grid scan!
    a0 = 1.0 + 9.0 / 640000.0
    a1 = -1.0 / 80.0
    a2 = 1.0 - 9.0 / 640000.0
    a3 = 1.0 / 80.0
    a4 = -1.0
    narrow_dip = {
        "schema_version": SCHEMA_VERSION,
        "instance": "TRIBO-JFO-LIFT",
        "K": K_BAND,
        "modes": [
            {"m": 0, "n": 0, "c": a0 + 0.5 * a2 + 0.375 * a4},
            {"m": 1, "n": 0, "c": a1 + 0.75 * a3},
            {"m": 2, "n": 0, "c": 0.5 * a2 + 0.5 * a4},
            {"m": 3, "n": 0, "c": 0.25 * a3},
            {"m": 4, "n": 0, "c": 0.125 * a4},
        ],
    }
    v_dip = check_submission(narrow_dip)
    assert not v_dip["valid"] and v_dip["bounds"]["status"] == "refuted_lower" and v_dip["bounds"]["h_min"] < 1.0

    return {
        "selftest": "PASS",
        "flat_W_net": v_flat["W_net"],
        "cos1d_W_net": round_floor_6(v_cos["W_net"]),
        "cos1d_mu_eff": round_ceil_6(v_cos["mu_eff"]),
        "cos1d_res_inf": v_cos["res_inf"],
        "cos1d_energy_rel_err": v_cos["energy_rel_err"],
        "reversal_diff": abs(s_rev["W_net"] - v_cos["W_net"]),
        "narrow_dip_refuted_h_min": v_dip["bounds"]["h_min"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="TRIBO-JFO-2D deterministic verifier (pure Python + NumPy)")
    parser.add_argument("submission", nargs="?", help="Path to submission JSON file")
    parser.add_argument("--selftest", action="store_true", help="Run built-in self-test")
    parser.add_argument("--refine", action="store_true", help="Also run N=256 grid refinement check")
    args = parser.parse_args()

    if args.selftest:
        out = run_selftest()
        print(json.dumps(out, indent=2))
        return 0

    if not args.submission:
        parser.error("Provide a submission JSON path or --selftest.")

    path = Path(args.submission)
    raw_bytes = path.read_bytes()
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))
    verdict = check_submission(data, sha256_hex=sha256_hex, force_refine=args.refine)
    print(json.dumps(verdict, indent=2))
    return 0 if verdict.get("valid") else 2


if __name__ == "__main__":
    sys.exit(main())
