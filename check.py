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
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

SCHEMA_VERSION = "tribo-jfo-v1"
LAMBDA_PARAM = 120.0
P_AMBIENT = 0.2
H_MIN_ALLOWED = 1.0
H_MAX_ALLOWED = 2.5
K_BAND = 6
BOX_TOL = 1e-9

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


def verify_continuous_bounds(
    m_arr: np.ndarray, n_arr: np.ndarray, c_arr: np.ndarray
) -> Dict[str, Any]:
    """
    Certify 1.0 <= h(x, y) <= 2.5 continuously on Omega = T^1 x [0, 1]
    (by exact 4-fold symmetry, extrema occur on [0, 0.5]^2):
      1. Dense 257 x 257 grid scan on [0, 0.5]^2.
      2. Deterministic 2D Nelder–Mead local refinement from top 8 separated
         minima and top 8 separated maxima.
    """
    n_scan = 257
    grid = np.linspace(0.0, 0.5, n_scan)
    H = eval_h_grid(m_arr, n_arr, c_arr, grid, grid)
    step = 0.5 / (n_scan - 1)

    def pick_seeds(arr: np.ndarray, find_max: bool, k: int = 8) -> List[Tuple[float, float]]:
        flat = arr.ravel()
        order = np.argsort(-flat if find_max else flat)
        seeds: List[Tuple[float, float]] = []
        min_sep2 = (0.04) ** 2
        for idx in order:
            i, j = divmod(int(idx), n_scan)
            x, y = float(grid[i]), float(grid[j])
            if all((x - sx) ** 2 + (y - sy) ** 2 >= min_sep2 for sx, sy in seeds):
                seeds.append((x, y))
                if len(seeds) >= k:
                    break
        return seeds

    min_val = float(np.min(H))
    min_ij = np.unravel_index(int(np.argmin(H)), H.shape)
    min_xy = (float(grid[min_ij[0]]), float(grid[min_ij[1]]))
    for sx, sy in pick_seeds(H, find_max=False):
        rx, ry, rv = _nelder_mead_2d(lambda x, y: eval_h_scalar(m_arr, n_arr, c_arr, x, y), sx, sy, step)
        if rv < min_val:
            min_val, min_xy = rv, (rx, ry)

    max_val = float(np.max(H))
    max_ij = np.unravel_index(int(np.argmax(H)), H.shape)
    max_xy = (float(grid[max_ij[0]]), float(grid[max_ij[1]]))
    for sx, sy in pick_seeds(H, find_max=True):
        rx, ry, rv = _nelder_mead_2d(lambda x, y: -eval_h_scalar(m_arr, n_arr, c_arr, x, y), sx, sy, step)
        if -rv > max_val:
            max_val, max_xy = -rv, (rx, ry)

    ok = (min_val >= H_MIN_ALLOWED - BOX_TOL) and (max_val <= H_MAX_ALLOWED + BOX_TOL)
    return {
        "bounds_ok": bool(ok),
        "h_min": min_val,
        "h_min_xy": [min_xy[0], min_xy[1]],
        "h_max": max_val,
        "h_max_xy": [max_xy[0], max_xy[1]],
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
        return {
            "schema_version": SCHEMA_VERSION,
            "instance": instance,
            "valid": False,
            "reason": (
                f"Continuous film-thickness box violated: "
                f"h_min={bounds['h_min']:.9f} (must be >= {H_MIN_ALLOWED}), "
                f"h_max={bounds['h_max']:.9f} (must be <= {H_MAX_ALLOWED})."
            ),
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

    # 3. Continuous box violation must be rejected
    bad_box = {"schema_version": SCHEMA_VERSION, "instance": "TRIBO-JFO-LIFT", "K": K_BAND,
               "modes": [{"m": 0, "n": 0, "c": 1.75}, {"m": 1, "n": 0, "c": 0.80}]}
    v_bad = check_submission(bad_box)
    assert not v_bad["valid"]

    return {
        "selftest": "PASS",
        "flat_W_net": v_flat["W_net"],
        "cos1d_W_net": round_floor_6(v_cos["W_net"]),
        "cos1d_mu_eff": round_ceil_6(v_cos["mu_eff"]),
        "cos1d_res_inf": v_cos["res_inf"],
        "cos1d_energy_rel_err": v_cos["energy_rel_err"],
        "reversal_diff": abs(s_rev["W_net"] - v_cos["W_net"]),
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
