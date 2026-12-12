#!/usr/bin/env python3
"""
Reproducible Baseline & Exact-Adjoint Multi-Start Optimizer for TRIBO-JFO-2D.

Generates:
  - baseline/flat_lift.json
  - baseline/cos1d_lift.json, baseline/cos1d_fric.json
  - baseline/dimple_k6_lift.json, baseline/dimple_k6_fric.json
  - baseline/lens_k6_lift.json, baseline/lens_k6_fric.json
  - baseline/trig_k2_lift.json, baseline/trig_k2_fric.json
  - record/record_lift.json  (K=6, 35 modes, maximizing W_net)
  - record/record_fric.json  (K=6, 35 modes, minimizing mu_eff = F / W_net)

Uses exact discrete adjoint of the Exact-Face-h conservative JFO system
(identical equations to check.py; SciPy sparse LU used here for search speed).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import check  # noqa: E402

LAMBDA = check.LAMBDA_PARAM
P_A = check.P_AMBIENT
H_MIN = check.H_MIN_ALLOWED
H_MAX = check.H_MAX_ALLOWED
DELTA = H_MAX - H_MIN
K_BAND = check.K_BAND
MODES = check.VALID_MODES
M_ARR = np.array([m for m, _ in MODES], dtype=np.int64)
N_ARR = np.array([n for _, n in MODES], dtype=np.int64)
N_MODES = len(MODES)


def precompute_grid_bases(N: int) -> Dict[str, np.ndarray]:
    dx = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    yc = (np.arange(N) + 0.5) * dx
    xe = ((np.arange(N) + 1.0) * dx) % 1.0
    yn = (np.arange(N) + 1.0) * dx
    y0 = np.array([0.0], dtype=np.float64)

    def make_B(x1: np.ndarray, y1: np.ndarray) -> np.ndarray:
        cx = np.cos(2.0 * np.pi * np.outer(x1, M_ARR))  # (Nx, M)
        cy = np.cos(2.0 * np.pi * np.outer(y1, N_ARR))  # (Ny, M)
        return np.einsum("im,jm->mij", cx, cy)

    B_c = make_B(xc, yc)
    B_E = make_B(xe, yc)
    B_N = make_B(xc, yn)
    B_S0 = make_B(xc, y0)[:, :, 0]  # (M, N)
    return {"N": N, "dx": dx, "B_c": B_c, "B_E": B_E, "B_N": B_N, "B_S0": B_S0}


def solve_jfo_sparse_and_adjoint(c_arr: np.ndarray, grid: Dict[str, np.ndarray], objective: str = "lift") -> Tuple[float, np.ndarray, Dict[str, float]]:
    """
    Solve Exact-Face-h JFO via sparse LU and compute exact discrete adjoint
    gradient d(obj)/dc for objective in {"lift", "fric"}.
    """
    N = int(grid["N"])
    dx = float(grid["dx"])
    dy = dx
    n_cells = N * N

    h_c = np.tensordot(c_arr, grid["B_c"], axes=([0], [0]))
    h_E = np.tensordot(c_arr, grid["B_E"], axes=([0], [0]))
    h_W = np.roll(h_E, 1, axis=0)
    h_N = np.tensordot(c_arr, grid["B_N"], axes=([0], [0]))
    h_S = np.empty_like(h_N)
    h_S[:, 1:] = h_N[:, :-1]
    h_S[:, 0] = c_arr @ grid["B_S0"]

    cE = (h_E ** 3) / (dx * dx)
    cW = (h_W ** 3) / (dx * dx)
    cN = (h_N ** 3) / (dy * dy)
    cS = (h_S ** 3) / (dy * dy)
    cN[:, -1] *= 2.0
    cS[:, 0] *= 2.0

    rhs_base = -(LAMBDA / dx) * (h_E - h_W)
    rhs_base[:, 0] += cS[:, 0] * P_A
    rhs_base[:, -1] += cN[:, -1] * P_A
    rhs_flat = rhs_base.ravel()

    idx = np.arange(n_cells, dtype=np.int64).reshape(N, N)
    rows_diag = idx.ravel()
    rows_E = idx.ravel(); cols_E = np.roll(idx, -1, axis=0).ravel()
    rows_W = idx.ravel(); cols_W = np.roll(idx, 1, axis=0).ravel()
    rows_N = idx[:, :-1].ravel(); cols_N = idx[:, 1:].ravel()
    rows_S = idx[:, 1:].ravel(); cols_S = idx[:, :-1].ravel()
    rows = np.concatenate([rows_diag, rows_E, rows_W, rows_N, rows_S])
    cols = np.concatenate([rows_diag, cols_E, cols_W, cols_N, cols_S])

    hE_f = h_E.ravel()
    hW_f = h_W.ravel()
    diag_p = (cE + cW + cN + cS).ravel()
    cE_f = cE.ravel()
    cW_f = cW.ravel()
    cN_int = cN[:, :-1].ravel()
    cS_int = cS[:, 1:].ravel()

    active = np.ones((N, N), dtype=bool)
    prev_states = set()
    M = None
    p = np.full((N, N), P_A)
    r = np.zeros((N, N))

    for _ in range(50):
        act_f = active.ravel()
        act_E = np.roll(active, -1, axis=0).ravel()
        act_W = np.roll(active, 1, axis=0).ravel()
        act_N = active[:, 1:].ravel()
        act_S = active[:, :-1].ravel()

        val_diag = np.where(act_f, diag_p, -(LAMBDA / dx) * hE_f)
        val_E = np.where(act_E, -cE_f, 0.0)
        val_W = np.where(act_W, -cW_f, (LAMBDA / dx) * hW_f)
        val_N = np.where(act_N, -cN_int, 0.0)
        val_S = np.where(act_S, -cS_int, 0.0)

        vals = np.concatenate([val_diag, val_E, val_W, val_N, val_S])
        M = sp.csc_matrix((vals, (rows, cols)), shape=(n_cells, n_cells))
        u = spla.spsolve(M, rhs_flat)

        p = np.where(act_f, u, 0.0).reshape(N, N)
        r = np.where(~act_f, u, 0.0).reshape(N, N)
        new_active = np.where(active, p >= -1e-13, r < -1e-13)
        if np.array_equal(new_active, active):
            break
        key = new_active.tobytes()
        if key in prev_states:
            viol_p = np.where(active, -p, -1.0)
            viol_r = np.where(~active, -r, -1.0)
            if np.max(viol_p) >= np.max(viol_r) and np.max(viol_p) > 1e-12:
                active[np.unravel_index(int(np.argmax(viol_p)), active.shape)] = False
            elif np.max(viol_r) > 1e-12:
                active[np.unravel_index(int(np.argmax(viol_r)), active.shape)] = True
            else:
                break
        else:
            prev_states.add(key)
            active = new_active

    theta = 1.0 - r
    dp_E = (np.roll(p, -1, axis=0) - p) / dx
    dp_N = np.empty_like(p)
    dp_N[:, :-1] = (p[:, 1:] - p[:, :-1]) / dy
    dp_N[:, -1] = (P_A - p[:, -1]) / (0.5 * dy)
    dp_S0 = (p[:, 0] - P_A) / (0.5 * dy)

    lhs = float(
        np.mean((h_E ** 3) * (dp_E ** 2))
        + np.mean((h_N[:, :-1] ** 3) * (dp_N[:, :-1] ** 2)) * (N - 1) / N
        + 0.5 * np.mean((h_N[:, -1] ** 3) * (dp_N[:, -1] ** 2)) / N
        + 0.5 * np.mean((h_S[:, 0] ** 3) * (dp_S0 ** 2)) / N
    )
    W_net = float(np.mean(p - P_A))
    F_couette = float(np.mean(theta / h_c))
    F_pois = float((3.0 / (LAMBDA * LAMBDA)) * lhs)
    F_tot = F_couette + F_pois

    # Build exact partial derivatives dJ/du and explicit dJ/dh (for J = W_net or J = -mu_eff)
    # Note: F_pois = (3/Lambda) * mean(h_E * theta * dp_E) = (3/Lambda^2) * lhs!
    # Using F = mean(theta / h_c) + (3/Lambda) * mean(h_E * theta * dp_E) makes explicit derivatives trivial!
    inv_N2 = 1.0 / n_cells
    dW_dp = np.full((N, N), inv_N2)
    dW_dr = np.zeros((N, N))

    if objective == "lift":
        # Maximize W_net
        dJ_dp = dW_dp
        dJ_dr = dW_dr
        dJ_dhc_exp = np.zeros((N, N))
        dJ_dhE_exp = np.zeros((N, N))
        val = W_net
    else:
        # Maximize -mu_eff = -F / W_net  (when W_net > 0.02; else maximize W_net to escape)
        if W_net < 0.02:
            dJ_dp = dW_dp
            dJ_dr = dW_dr
            dJ_dhc_exp = np.zeros((N, N))
            dJ_dhE_exp = np.zeros((N, N))
            val = -100.0 + W_net
        else:
            # F = mean((1-r)/h_c) + (3/Lambda)*mean(h_E*(1-r)*(p_E - p)/dx)
            dF_dr = -inv_N2 / h_c - (3.0 / LAMBDA) * inv_N2 * h_E * dp_E
            # Contribution of p_{i,j} to (3/Lambda)*inv_N2 * sum h_E * theta * (p_{i+1}-p_i)/dx:
            #   cell i appears as -h_E[i]*theta[i]/dx and as +h_W[i]*theta[i-1]/dx!
            dF_dp = (3.0 / (LAMBDA * dx)) * inv_N2 * (h_W * np.roll(theta, 1, axis=0) - h_E * theta)
            dF_dhc = -inv_N2 * theta / (h_c ** 2)
            dF_dhE = (3.0 / LAMBDA) * inv_N2 * theta * dp_E

            # d(-F/W)/d(.) = -(1/W) dF/d(.) + (F/W^2) dW/d(.)
            c_F = -1.0 / W_net
            c_W = F_tot / (W_net * W_net)
            dJ_dp = c_F * dF_dp + c_W * dW_dp
            dJ_dr = c_F * dF_dr + c_W * dW_dr
            dJ_dhc_exp = c_F * dF_dhc
            dJ_dhE_exp = c_F * dF_dhE
            val = -F_tot / W_net

    dJ_du = np.where(active.ravel(), dJ_dp.ravel(), dJ_dr.ravel())
    lam = spla.spsolve(M.T.tocsc(), dJ_du).reshape(N, N)

    # Exact total derivative dJ/dh_faces from R = M u - rhs = 0 => dJ/dh = dJ/dh_exp - lam^T (dR/dh):
    # 1. East faces h_E[i,j] appear in R_{i,j} and R_{i+1,j}:
    #    Couette term in lam^T R: (Lambda/dx) * sum h_E[i,j] * theta[i,j] * (lam[i,j] - lam[i+1,j])
    #    Diffusion term in lam^T R: (1/dx^2) * sum h_E[i,j]^3 * (p[i,j] - p[i+1,j]) * (lam[i,j] - lam[i+1,j])
    dl_E = lam - np.roll(lam, -1, axis=0)
    dp_E_diff = p - np.roll(p, -1, axis=0)
    dJ_dhE = dJ_dhE_exp - (LAMBDA / dx) * theta * dl_E - (3.0 * (h_E ** 2) / (dx * dx)) * dp_E_diff * dl_E

    # 2. Interior North faces h_N[:, :-1] and top boundary h_N[:, -1]:
    dJ_dhN = np.zeros_like(h_N)
    dJ_dhN[:, :-1] = -(3.0 * (h_N[:, :-1] ** 2) / (dy * dy)) * (p[:, :-1] - p[:, 1:]) * (lam[:, :-1] - lam[:, 1:])
    dJ_dhN[:, -1] = -(3.0 * (h_N[:, -1] ** 2) * 2.0 / (dy * dy)) * (p[:, -1] - P_A) * lam[:, -1]

    # 3. Bottom boundary face h_S[:, 0]:
    dJ_dhS0 = -(3.0 * (h_S[:, 0] ** 2) * 2.0 / (dy * dy)) * (p[:, 0] - P_A) * lam[:, 0]

    # Project onto Fourier-cosine mode coefficients c_arr
    grad_c = (
        np.tensordot(grid["B_c"], dJ_dhc_exp, axes=([1, 2], [0, 1]))
        + np.tensordot(grid["B_E"], dJ_dhE, axes=([1, 2], [0, 1]))
        + np.tensordot(grid["B_N"], dJ_dhN, axes=([1, 2], [0, 1]))
        + grid["B_S0"] @ dJ_dhS0
    )

    info = {"W_net": W_net, "F": F_tot, "mu_eff": F_tot / W_net if W_net > 0 else float("inf")}
    return val, grad_c, info


def box_project_continuous(c_arr: np.ndarray, margin: float = 2e-6) -> np.ndarray:
    """Affinely map c_arr so continuous min/max on [0, 0.5]^2 is certified strictly inside [1+margin, 2.5-margin]."""
    g = np.linspace(0.0, 0.5, 129)
    H = check.eval_h_grid(M_ARR, N_ARR, c_arr, g, g)
    hmin, hmax = float(np.min(H)), float(np.max(H))
    span = hmax - hmin
    if span < 1e-12:
        out = np.zeros_like(c_arr)
        out[0] = 1.0
        return out
    target_min = H_MIN + margin
    target_max = H_MAX - margin
    scale = (target_max - target_min) / span
    out = c_arr * scale
    out[0] = target_min + (c_arr[0] - hmin) * scale
    for _ in range(12):
        b2 = check.verify_continuous_bounds(M_ARR, N_ARR, out)
        if b2["bounds_ok"]:
            return out
        # Shrink slightly toward box midpoint 1.75 until certified by Chebyshev-Bernstein B&B
        shrink = 1.0 - max(margin, 2e-5)
        c0 = out[0]
        out = out * shrink
        out[0] = 1.75 + (c0 - 1.75) * shrink
        margin *= 2.0
    raise RuntimeError("Failed to project texture into certified [1.0, 2.5] box.")


def project_pattern_to_k6(fn_xy) -> np.ndarray:
    """Least-squares projection of a 2D symmetric pattern onto the 35 orthogonal K<=6 cosine modes."""
    N_p = 128
    xs = (np.arange(N_p) + 0.5) / N_p
    ys = (np.arange(N_p) + 0.5) / N_p
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    H = fn_xy(X, Y)
    c = np.zeros(N_MODES, dtype=np.float64)
    for k, (m, n) in enumerate(MODES):
        phi = np.cos(2.0 * np.pi * m * X) * np.cos(2.0 * np.pi * n * Y)
        norm2 = float(np.mean(phi * phi))
        c[k] = float(np.mean(H * phi)) / norm2
    return box_project_continuous(c)


def save_submission(path: Path, instance: str, c_arr: np.ndarray, notes: str) -> None:
    modes_json = [
        {"m": int(m), "n": int(n), "c": float(c)}
        for m, n, c in zip(M_ARR, N_ARR, c_arr)
        if abs(c) > 1e-15 or (m == 0 and n == 0)
    ]
    payload = {
        "schema_version": check.SCHEMA_VERSION,
        "instance": instance,
        "K": K_BAND,
        "modes": modes_json,
        "notes": notes,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def optimize_instance(
    objective: str,
    seeds: List[Tuple[str, np.ndarray]],
    grid64: Dict[str, np.ndarray],
    grid128: Dict[str, np.ndarray],
    B_box: np.ndarray,
    active_mask: np.ndarray | None = None,
    n_polish: int = 2,
) -> Tuple[np.ndarray, List[Tuple[str, float]]]:
    """
    Exact-adjoint L-BFGS-B optimization with smooth exact log-sum-exp box barrier
    (1 <= h <= 2.5 on a 65x65 quarter grid) followed by exact continuous projection
    and N=128 polish on top distinct basins!
    """
    if active_mask is None:
        active_mask = np.ones(N_MODES, dtype=bool)
    idx_act = np.where(active_mask)[0]

    def run_stage(c_init: np.ndarray, grid: Dict[str, np.ndarray], pen_w: float, beta_box: float, maxiter: int) -> np.ndarray:
        x0 = c_init[idx_act].copy()

        def fg(x_sub: np.ndarray) -> Tuple[float, np.ndarray]:
            c_full = np.zeros(N_MODES, dtype=np.float64)
            c_full[idx_act] = x_sub
            h_q = np.tensordot(c_full, B_box, axes=([0], [0]))
            hmin_q = float(np.min(h_q))
            v_lo = H_MIN + 5e-4 - h_q
            v_hi = h_q - (H_MAX - 5e-4)

            def sp_val_grad(v):
                bv = beta_box * v
                spv = (np.maximum(bv, 0.0) + np.log1p(np.exp(-np.abs(bv)))) / beta_box
                sig = 1.0 / (1.0 + np.exp(-np.clip(bv, -40.0, 40.0)))
                return spv, sig

            sp_lo, sig_lo = sp_val_grad(v_lo)
            sp_hi, sig_hi = sp_val_grad(v_hi)
            pen = pen_w * float(np.mean(sp_lo ** 2 + sp_hi ** 2))
            dpen_dh = pen_w * (2.0 / h_q.size) * (-sp_lo * sig_lo + sp_hi * sig_hi)
            dpen_dc = np.tensordot(B_box, dpen_dh, axes=([1, 2], [0, 1]))

            if hmin_q <= 0.15:
                return 1e4 + pen, dpen_dc[idx_act]

            val, grad_c, _ = solve_jfo_sparse_and_adjoint(c_full, grid, objective=objective)
            return float(-val + pen), (-grad_c + dpen_dc)[idx_act]

        res = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter, "ftol": 1e-10})
        c_out = np.zeros(N_MODES, dtype=np.float64)
        c_out[idx_act] = res.x
        return box_project_continuous(c_out, margin=5e-6)

    candidates: List[Tuple[str, float, np.ndarray]] = []
    for name, c0 in seeds:
        t0 = time.perf_counter()
        c1 = run_stage(c0, grid64, pen_w=300.0, beta_box=50.0, maxiter=55)
        c2 = run_stage(c1, grid64, pen_w=2500.0, beta_box=150.0, maxiter=45)
        val128, _, info128 = solve_jfo_sparse_and_adjoint(c2, grid128, objective=objective)
        print(f"  [{objective}] seed={name:16s} ({time.perf_counter()-t0:4.1f}s) -> W128={info128['W_net']:.6f}, mu128={info128['mu_eff']:.6f}", flush=True)
        candidates.append((name, val128, c2))

    # Deduplicate and polish top n_polish distinct seeds directly on 128x128!
    candidates.sort(key=lambda t: -t[1])
    distinct: List[Tuple[str, float, np.ndarray]] = []
    for cand in candidates:
        if all(np.linalg.norm(cand[2] - d[2]) > 0.05 for d in distinct):
            distinct.append(cand)
        if len(distinct) >= n_polish:
            break

    best_c = candidates[0][2]
    best_val = candidates[0][1]
    print(f"  [{objective}] Polishing top {len(distinct)} distinct candidate(s) directly on N=128...", flush=True)
    for rank, (name, _, c_cand) in enumerate(distinct):
        t0 = time.perf_counter()
        c_pol = run_stage(c_cand, grid128, pen_w=3500.0, beta_box=180.0, maxiter=35)
        c_pol = run_stage(c_pol, grid128, pen_w=12000.0, beta_box=300.0, maxiter=25)
        val_p, _, info_p = solve_jfo_sparse_and_adjoint(c_pol, grid128, objective=objective)
        print(f"    polish #{rank} ({name}, {time.perf_counter()-t0:4.1f}s) -> W128={info_p['W_net']:.6f}, mu128={info_p['mu_eff']:.6f}", flush=True)
        if val_p > best_val:
            best_val = val_p
            best_c = c_pol

    summary = [(name, float(v)) for name, v, _ in candidates]
    return best_c, summary


def main() -> None:
    print("Precomputing grid bases...", flush=True)
    grid64 = precompute_grid_bases(64)
    grid128 = precompute_grid_bases(128)
    xq = np.linspace(0.0, 0.5, 65)
    Xq, Yq = np.meshgrid(xq, xq, indexing="ij")
    B_box = np.array([np.cos(2.0 * np.pi * m * Xq) * np.cos(2.0 * np.pi * n * Yq) for m, n in MODES])

    # 1. Verify adjoint gradient vs finite difference on N=32 for BOTH objectives!
    grid32 = precompute_grid_bases(32)
    rng = np.random.default_rng(2026)
    c_chk = np.zeros(N_MODES)
    c_chk[MODES.index((0, 0))] = 1.75
    c_chk[MODES.index((1, 0))] = 0.35
    c_chk[MODES.index((1, 1))] = 0.25
    c_chk[MODES.index((2, 1))] = -0.10
    c_chk[MODES.index((0, 1))] = 0.08
    c_chk = box_project_continuous(c_chk, margin=0.05)
    test_idxs = [MODES.index(mn) for mn in [(0, 0), (1, 0), (1, 1), (2, 1), (0, 1)]]
    for obj_name in ("lift", "fric"):
        v0, g_adj, _ = solve_jfo_sparse_and_adjoint(c_chk, grid32, objective=obj_name)
        eps = 1e-6
        errs = []
        for idx_k in test_idxs:
            cp = c_chk.copy(); cp[idx_k] += eps
            cm = c_chk.copy(); cm[idx_k] -= eps
            vp = solve_jfo_sparse_and_adjoint(cp, grid32, objective=obj_name)[0]
            vm = solve_jfo_sparse_and_adjoint(cm, grid32, objective=obj_name)[0]
            g_fd = (vp - vm) / (2.0 * eps)
            errs.append(abs(g_adj[idx_k] - g_fd) / max(abs(g_fd), 1e-12))
        print(f"Adjoint check ({obj_name}): max rel err = {max(errs):.2e}", flush=True)
        assert max(errs) < 1e-4

    # 2. Deterministic classical baselines
    c_flat = np.zeros(N_MODES); c_flat[0] = 1.0
    c_cos1d = np.zeros(N_MODES); c_cos1d[0] = 1.75; c_cos1d[MODES.index((1, 0))] = 0.75
    c_dimple = project_pattern_to_k6(lambda X, Y: 1.0 + DELTA * (((X - 0.5) ** 2 + (Y - 0.5) ** 2) < 0.35 ** 2))
    c_lens = project_pattern_to_k6(lambda X, Y: 1.0 + DELTA * (np.abs(X - 0.5) < (0.38 - 0.55 * np.abs(Y - 0.5))))
    c_invx = project_pattern_to_k6(lambda X, Y: 1.0 + DELTA * (np.abs(np.abs(X - 0.5) + 0.65 * np.abs(Y - 0.5) - 0.35) < 0.14))
    c_bow = project_pattern_to_k6(lambda X, Y: 1.0 + DELTA * (np.abs(X - 0.5) < (0.12 + 0.55 * np.abs(Y - 0.5))))
    c_rect = project_pattern_to_k6(lambda X, Y: 1.0 + DELTA * ((np.abs(X - 0.5) < 0.30) & (np.abs(Y - 0.5) < 0.40)))

    save_submission(ROOT / "baseline" / "flat_lift.json", "TRIBO-JFO-LIFT", c_flat, "Flat parallel surface h=1 (zero hydrodynamic lift).")
    save_submission(ROOT / "baseline" / "cos1d_lift.json", "TRIBO-JFO-LIFT", c_cos1d, "1D bidirectional cosine h(x) = 1.75 + 0.75 cos(2 pi x).")
    save_submission(ROOT / "baseline" / "cos1d_fric.json", "TRIBO-JFO-FRIC", c_cos1d, "1D bidirectional cosine h(x) = 1.75 + 0.75 cos(2 pi x).")
    save_submission(ROOT / "baseline" / "dimple_k6_lift.json", "TRIBO-JFO-LIFT", c_dimple, "K=6 Fourier projection of a centered circular dimple (r=0.35).")
    save_submission(ROOT / "baseline" / "dimple_k6_fric.json", "TRIBO-JFO-FRIC", c_dimple, "K=6 Fourier projection of a centered circular dimple (r=0.35).")
    save_submission(ROOT / "baseline" / "lens_k6_lift.json", "TRIBO-JFO-LIFT", c_lens, "K=6 Fourier projection of a bidirectional inward-pumping lens pocket.")
    save_submission(ROOT / "baseline" / "lens_k6_fric.json", "TRIBO-JFO-FRIC", c_lens, "K=6 Fourier projection of a bidirectional inward-pumping lens pocket.")

    # 3. Low-bandwidth K=2 optimized baselines (5 modes)
    mask_k2 = np.array([m * m + n * n <= 4 for m, n in MODES], dtype=bool)
    k2_seeds = [
        ("k2_cos1d", c_cos1d * mask_k2),
        ("k2_lens", box_project_continuous(c_lens * mask_k2)),
        ("k2_rand", box_project_continuous(rng.normal(0.0, 0.5, size=N_MODES) * mask_k2)),
    ]
    print("\n--- Optimizing K=2 baselines (5 modes) ---", flush=True)
    c_k2_lift, _ = optimize_instance("lift", k2_seeds, grid64, grid128, B_box, active_mask=mask_k2, n_polish=1)
    c_k2_fric, _ = optimize_instance("fric", k2_seeds, grid64, grid128, B_box, active_mask=mask_k2, n_polish=1)
    save_submission(ROOT / "baseline" / "trig_k2_lift.json", "TRIBO-JFO-LIFT", c_k2_lift, "Adjoint-optimized low-bandwidth K=2 (5-mode) bidirectional texture.")
    save_submission(ROOT / "baseline" / "trig_k2_fric.json", "TRIBO-JFO-FRIC", c_k2_fric, "Adjoint-optimized low-bandwidth K=2 (5-mode) bidirectional texture.")

    # 4. Full K=6 (35 modes) multi-start exact-adjoint record search!
    seeds_k6: List[Tuple[str, np.ndarray]] = [
        ("cos1d", c_cos1d),
        ("dimple", c_dimple),
        ("lens", c_lens),
        ("inv_x", c_invx),
        ("bow_tie", c_bow),
        ("rect", c_rect),
        ("k2_lift", c_k2_lift),
    ]
    for r_idx in range(4):
        c_r = rng.normal(0.0, 1.0, size=N_MODES) / (1.0 + 0.35 * (M_ARR ** 2 + N_ARR ** 2))
        c_r[0] = 0.0
        seeds_k6.append((f"rand_{r_idx}", box_project_continuous(c_r)))

    print("\n--- Optimizing TRIBO-JFO-LIFT (K=6, 35 modes, 11 starts) ---", flush=True)
    best_lift_c, lift_summary = optimize_instance("lift", seeds_k6, grid64, grid128, B_box, n_polish=2)
    save_submission(
        ROOT / "record" / "record_lift.json",
        "TRIBO-JFO-LIFT",
        best_lift_c,
        "Adjoint-optimized K=6 (35-mode) bidirectional texture maximizing W_net.",
    )

    print("\n--- Optimizing TRIBO-JFO-FRIC (K=6, 35 modes, 12 starts) ---", flush=True)
    seeds_fric = [("best_lift", best_lift_c), ("k2_fric", c_k2_fric)] + seeds_k6[:8]
    best_fric_c, fric_summary = optimize_instance("fric", seeds_fric, grid64, grid128, B_box, n_polish=2)
    save_submission(
        ROOT / "record" / "record_fric.json",
        "TRIBO-JFO-FRIC",
        best_fric_c,
        "Adjoint-optimized K=6 (35-mode) bidirectional texture minimizing mu_eff = F / W_net.",
    )

    print("\nDONE! Verifying records via pure-NumPy check.py (--refine)...", flush=True)
    for fname in ["record/record_lift.json", "record/record_fric.json"]:
        p = ROOT / fname
        data = json.loads(p.read_text(encoding="utf-8"))
        v = check.check_submission(data, force_refine=True)
        print(f"  {fname}: valid={v['valid']} | score_pinned={v['score_pinned']:.6f} | "
              f"W128={v['W_net']:.6f} | mu128={v['mu_eff']:.6f} | "
              f"grid_diff_256={v['refine_256']['grid_rel_diff_128_vs_256']*100:.4f}% | "
              f"res={v['res_inf']:.2e} | E_err={v['energy_rel_err']:.2e}", flush=True)


if __name__ == "__main__":
    main()
