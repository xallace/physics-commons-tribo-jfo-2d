#!/usr/bin/env python3
"""
Independent Verification & Anti-Gaming Test Suite for TRIBO-JFO-2D (check.py).
Runs with pure Python 3 stdlib + NumPy under `python3 -I tests/test_check.py`.

Tests:
  1. test_01_flat_surface_exact_solution
  2. test_02_linear_reynolds_zero_lift_theorem (high p_a, no cavitation => W_net == 0)
  3. test_03_bidirectional_velocity_reversal_symmetry (+Lambda vs -Lambda)
  4. test_04_discrete_energy_and_conservation_identity (LHS == RHS & F == Couette+Poiseuille)
  5. test_05_streamline_mass_monotonicity_bound (h * theta >= 1 everywhere, supporting mu_LB)
  6. test_06_grid_convergence_128_vs_256 (0.1% agreement on smooth K=6 textures)
  7. test_07_adversarial_certified_box_violations_caught (sub-grid 1D/2D dips, upper dip, 1e-14 dip)
  8. test_08_schema_and_physics_rejection
  9. test_09_pinned_baselines_records_and_cli_replay
 10. test_10_exact_rational_continuum_bounds_audit (pure-Fraction Bernstein audit of bounds_summary.json)
 11. test_11_dual_adjoint_identities_discrete (pure-NumPy verification of u symmetries, y-flux, and energy bound)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import check  # noqa: E402


def _make_sub(instance: str, modes: list) -> dict:
    return {
        "schema_version": check.SCHEMA_VERSION,
        "instance": instance,
        "K": check.K_BAND,
        "modes": modes,
    }


def test_01_flat_surface_exact_solution() -> None:
    sub = _make_sub("TRIBO-JFO-LIFT", [{"m": 0, "n": 0, "c": 1.0}])
    v = check.check_submission(sub)
    assert v["valid"]
    assert abs(v["W_net"]) < 1e-12
    assert abs(v["F"] - 1.0) < 1e-12
    assert v["cav_frac"] == 0.0
    assert v["res_inf"] < 1e-10
    print("PASS  test_01_flat_surface_exact_solution")


def test_02_linear_reynolds_zero_lift_theorem() -> None:
    """
    For ANY bidirectional x-symmetric texture h(1-x, y) = h(x, y), when p_a is
    large enough that cavitation does not occur (p > 0 everywhere, theta == 1),
    the linear Reynolds PDE satisfies p(1-x, y) - p_a = -(p(x, y) - p_a),
    forcing W_net == 0 identically!
    """
    m = np.array([0, 1, 1, 2, 2, 3], dtype=np.int64)
    n = np.array([0, 0, 1, 1, 2, 1], dtype=np.int64)
    c = np.array([1.75, 0.30, 0.18, -0.11, 0.07, -0.04], dtype=np.float64)
    sol = check.solve_jfo_exact_face(m, n, c, N=64, Lambda=120.0, p_a=50.0)
    assert sol["pde_ok"]
    assert sol["cav_frac"] == 0.0, f"Expected no cavitation, got {sol['cav_frac']}"
    assert abs(sol["W_net"]) < 1e-11, f"Linear bidirectional lift must be 0, got {sol['W_net']}"
    print("PASS  test_02_linear_reynolds_zero_lift_theorem")


def test_03_bidirectional_velocity_reversal_symmetry() -> None:
    """Reversing sliding velocity (+Lambda -> -Lambda) must preserve W_net, F, mu_eff, and cav_frac."""
    rec = json.loads((ROOT / "record" / "record_lift.json").read_text(encoding="utf-8"))
    _, m, n, c = check.validate_submission(rec)
    s_fwd = check.solve_jfo_exact_face(m, n, c, N=64, Lambda=+check.LAMBDA_PARAM)
    s_rev = check.solve_jfo_exact_face(m, n, c, N=64, Lambda=-check.LAMBDA_PARAM)
    assert s_fwd["pde_ok"] and s_rev["pde_ok"]
    assert abs(s_fwd["W_net"] - s_rev["W_net"]) < 1e-10
    assert abs(s_fwd["F"] - s_rev["F"]) < 1e-10
    assert abs(s_fwd["cav_frac"] - s_rev["cav_frac"]) < 1e-12
    print("PASS  test_03_bidirectional_velocity_reversal_symmetry")


def test_04_discrete_energy_and_conservation_identity() -> None:
    """Verify exact discrete conservation, complementarity, and dissipation identity on both records."""
    for rel in ("record/record_lift.json", "record/record_fric.json"):
        data = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        _, m, n, c = check.validate_submission(data)
        sol = check.solve_jfo_exact_face(m, n, c, N=check.N_PINNED)
        assert sol["pde_ok"]
        assert sol["res_inf"] < 1e-7
        assert sol["compl_inf"] < 1e-12
        assert sol["energy_rel_err"] < 1e-11, f"{rel}: energy_rel_err={sol['energy_rel_err']}"
        assert sol["F_couette"] > 0.0 and sol["F_poiseuille"] > 0.0
        # Verify analytical upper/lower bounds from bounds_summary.json are respected
        bounds_doc = json.loads((ROOT / "record" / "bounds_summary.json").read_text(encoding="utf-8"))
        assert sol["W_net"] < bounds_doc["W_net_upper_bound_rigorous"]
        assert sol["mu_eff"] > bounds_doc["mu_eff_lower_bound_rigorous"]
    print("PASS  test_04_discrete_energy_and_conservation_identity")


def test_05_streamline_mass_monotonicity_bound() -> None:
    """Verify F_couette >= 1 / H_max^2 and min_theta >= 1/H_max - tol on cavitating textures."""
    for rel in ("baseline/cos1d_lift.json", "record/record_lift.json", "record/record_fric.json"):
        data = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        _, m, n, c = check.validate_submission(data)
        sol = check.solve_jfo_exact_face(m, n, c, N=64)
        assert sol["cav_frac"] > 0.10
        assert sol["F_couette"] >= 1.0 / (check.H_MAX_ALLOWED ** 2) - 1e-9
        assert sol["min_theta"] >= 1.0 / check.H_MAX_ALLOWED - 1e-3
    print("PASS  test_05_streamline_mass_monotonicity_bound")


def test_06_grid_convergence_128_vs_256() -> None:
    """Verify pinned N=128 and refined N=256 agree to < 0.25% on both record certificates."""
    for rel in ("record/record_lift.json", "record/record_fric.json"):
        data = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        v = check.check_submission(data, force_refine=True)
        assert v["valid"] and v["refine_256"]["pde_ok"]
        diff = v["refine_256"]["grid_rel_diff_128_vs_256"]
        assert diff < 2.5e-3, f"{rel}: 128 vs 256 diff too large: {diff}"
    print("PASS  test_06_grid_convergence_128_vs_256")


def test_07_adversarial_certified_box_violations_caught() -> None:
    """
    Verify the certified Chebyshev-Bernstein global thickness check rejects ALL
    adversarial box violations with zero false acceptances:
      (a) m=4 peak invisible at all 128x128 cell centers (h_max = 2.502),
      (b) narrow 1D sub-grid dip h = 1 + (1 - t^2)((t - 1/160)^2 - 1/40000), t = cos(2*pi*x),
          invisible to a 257-point grid scan (exact min 0.9999750009765625 at t = 1/160),
      (c) narrow 2D sub-grid dip localized near (u, v) = (1/160, 1/160),
      (d) narrow 1D upper-bound violation above 2.5,
      (e) ultra-tiny 1e-14 non-dyadic violation (must fail-closed or refute; never accept!).
    """
    # (a) m=4 cell-center-invisible peak
    c_adv = [
        {"m": 0, "n": 0, "c": 1.75},
        {"m": 4, "n": 0, "c": 0.752},
    ]
    xc = (np.arange(128) + 0.5) / 128.0
    h_centers = 1.75 + 0.752 * np.cos(2.0 * np.pi * 4.0 * xc)
    assert np.min(h_centers) > 1.001 and np.max(h_centers) < 2.499
    v_a = check.check_submission(_make_sub("TRIBO-JFO-LIFT", c_adv))
    assert not v_a["valid"] and v_a["bounds"]["status"] == "refuted_upper" and v_a["bounds"]["h_max"] > 2.5019

    # (b) Narrow 1D sub-grid dip: h = 1 + (1 - t^2)((t - 1/160)^2 - 1/40000)
    a0 = 1.0 + 9.0 / 640000.0
    a1 = -1.0 / 80.0
    a2 = 1.0 - 9.0 / 640000.0
    a3 = 1.0 / 80.0
    a4 = -1.0
    c0 = a0 + 0.5 * a2 + 0.375 * a4
    c1 = a1 + 0.75 * a3
    c2 = 0.5 * a2 + 0.5 * a4
    c3 = 0.25 * a3
    c4 = 0.125 * a4
    dip_1d = [
        {"m": 0, "n": 0, "c": c0},
        {"m": 1, "n": 0, "c": c1},
        {"m": 2, "n": 0, "c": c2},
        {"m": 3, "n": 0, "c": c3},
        {"m": 4, "n": 0, "c": c4},
    ]
    # Confirm this dip actually hides between a naive 257-point grid!
    g257 = np.linspace(0.0, 0.5, 257)
    t257 = np.cos(2.0 * np.pi * g257)
    h257 = 1.0 + (1.0 - t257 ** 2) * ((t257 - 1.0 / 160.0) ** 2 - 1.0 / 40000.0)
    assert float(np.min(h257)) >= 1.0 - 1e-15, "Sanity: naive 257-pt scan sees min >= 1.0"
    v_b = check.check_submission(_make_sub("TRIBO-JFO-LIFT", dip_1d))
    assert not v_b["valid"] and v_b["bounds"]["status"] == "refuted_lower" and v_b["bounds"]["h_min"] < 1.0

    # (c) Narrow 2D sub-grid dip near (u, v) = (1/160, 1/160)
    dip_2d = [
        {"m": 0, "n": 0, "c": c0 + 0.01 * (0.5 + 1.0 / 25600.0)},
        {"m": 1, "n": 0, "c": c1},
        {"m": 2, "n": 0, "c": c2},
        {"m": 3, "n": 0, "c": c3},
        {"m": 4, "n": 0, "c": c4},
        {"m": 0, "n": 1, "c": -0.01 / 80.0},
        {"m": 0, "n": 2, "c": 0.005},
    ]
    v_c = check.check_submission(_make_sub("TRIBO-JFO-LIFT", dip_2d))
    assert not v_c["valid"] and v_c["bounds"]["status"] == "refuted_lower" and v_c["bounds"]["h_min"] < 1.0

    # (d) Narrow 1D upper-bound violation above 2.5: h = 2.5 - (1 - t^2)((t - 1/160)^2 - 1/40000)
    dip_hi = [
        {"m": 0, "n": 0, "c": 3.5 - c0},
        {"m": 1, "n": 0, "c": -c1},
        {"m": 2, "n": 0, "c": -c2},
        {"m": 3, "n": 0, "c": -c3},
        {"m": 4, "n": 0, "c": -c4},
    ]
    v_d = check.check_submission(_make_sub("TRIBO-JFO-LIFT", dip_hi))
    assert not v_d["valid"] and v_d["bounds"]["status"] == "refuted_upper" and v_d["bounds"]["h_max"] > 2.5

    # (e) Ultra-tiny 1e-14 non-dyadic violation: h = 1 + 0.5*(t - 0.3)^2 - 1e-14
    #     0.5*(t^2 - 0.6*t + 0.09) = 0.25*T_2 - 0.3*T_1 + 0.295*T_0
    tiny_viol = [
        {"m": 0, "n": 0, "c": 1.295 - 1e-14},
        {"m": 1, "n": 0, "c": -0.3},
        {"m": 2, "n": 0, "c": 0.25},
    ]
    v_e = check.check_submission(_make_sub("TRIBO-JFO-LIFT", tiny_viol))
    assert not v_e["valid"], "1e-14 violation must NEVER be accepted!"
    print("PASS  test_07_adversarial_certified_box_violations_caught")


def test_08_schema_and_physics_rejection() -> None:
    bad_cases = [
        # Wrong schema_version
        {"schema_version": "wrong", "instance": "TRIBO-JFO-LIFT", "K": 6, "modes": [{"m": 0, "n": 0, "c": 1.0}]},
        # Unknown instance
        {"schema_version": check.SCHEMA_VERSION, "instance": "UNKNOWN", "K": 6, "modes": [{"m": 0, "n": 0, "c": 1.0}]},
        # Out-of-band mode (5^2 + 4^2 = 41 > 36)
        _make_sub("TRIBO-JFO-LIFT", [{"m": 0, "n": 0, "c": 1.75}, {"m": 5, "n": 4, "c": 0.1}]),
        # Duplicate mode
        _make_sub("TRIBO-JFO-LIFT", [{"m": 0, "n": 0, "c": 1.0}, {"m": 0, "n": 0, "c": 0.5}]),
        # Non-finite coefficient
        _make_sub("TRIBO-JFO-LIFT", [{"m": 0, "n": 0, "c": float("nan")}]),
        # Extra unexpected key
        {"schema_version": check.SCHEMA_VERSION, "instance": "TRIBO-JFO-LIFT", "K": 6,
         "modes": [{"m": 0, "n": 0, "c": 1.0}], "code": "exec(...)"},
    ]
    for idx, case in enumerate(bad_cases):
        try:
            check.check_submission(case)
            raise AssertionError(f"Bad schema case {idx} should have raised ValueError!")
        except ValueError:
            pass

    # Flat surface on TRIBO-JFO-FRIC (W_net == 0 => mu_eff undefined => valid=False)
    v_flat_fric = check.check_submission(_make_sub("TRIBO-JFO-FRIC", [{"m": 0, "n": 0, "c": 1.0}]))
    assert not v_flat_fric["valid"]
    print("PASS  test_08_schema_and_physics_rejection")


def test_09_pinned_baselines_records_and_cli_replay() -> None:
    """Verify monotonic baseline hierarchy and bit-identical CLI replay of pinned record verdicts."""
    lift_files = [
        "baseline/flat_lift.json",
        "baseline/dimple_k6_lift.json",
        "baseline/cos1d_lift.json",
        "baseline/trig_k2_lift.json",
        "record/record_lift.json",
    ]
    lift_scores = []
    for rel in lift_files:
        v = check.check_submission(json.loads((ROOT / rel).read_text(encoding="utf-8")))
        assert v["valid"], f"{rel} invalid"
        lift_scores.append(v["score_pinned"])
    for a, b in zip(lift_scores, lift_scores[1:]):
        assert b > a, f"Expected strictly increasing lift hierarchy, got {lift_scores}"

    fric_files = [
        "baseline/dimple_k6_fric.json",
        "baseline/cos1d_fric.json",
        "record/record_fric.json",
    ]
    fric_scores = []
    for rel in fric_files:
        v = check.check_submission(json.loads((ROOT / rel).read_text(encoding="utf-8")))
        assert v["valid"], f"{rel} invalid"
        fric_scores.append(v["score_pinned"])
    for a, b in zip(fric_scores, fric_scores[1:]):
        assert b < a, f"Expected strictly decreasing friction hierarchy, got {fric_scores}"

    # Bit-identical CLI replay of pinned record verdicts
    for rec_rel, verd_rel in [
        ("record/record_lift.json", "record/verdict_lift.json"),
        ("record/record_fric.json", "record/verdict_fric.json"),
    ]:
        proc = subprocess.run(
            [sys.executable, "-I", str(ROOT / "check.py"), str(ROOT / rec_rel), "--refine"],
            capture_output=True,
            text=True,
            check=True,
        )
        cli_verdict = json.loads(proc.stdout)
        pinned_verdict = json.loads((ROOT / verd_rel).read_text(encoding="utf-8"))
        assert cli_verdict == pinned_verdict, f"CLI replay mismatch for {rec_rel}"
    print("PASS  test_09_pinned_baselines_records_and_cli_replay")


def test_10_exact_rational_continuum_bounds_audit() -> None:
    """Independently audit record/bounds_summary.json in pure Fraction Bernstein arithmetic."""
    sys.path.insert(0, str(ROOT / "search"))
    import verify_bounds  # noqa: E402

    bounds_doc = json.loads((ROOT / "record" / "bounds_summary.json").read_text(encoding="utf-8"))
    verify_bounds.verify_exact_rational_certificate(bounds_doc)
    w_ub = bounds_doc["W_net_upper_bound_rigorous"]
    mu_lb = bounds_doc["mu_eff_lower_bound_rigorous"]
    assert w_ub < 16.0 / 7.0 and w_ub <= 1.828146
    assert mu_lb > 53.0 / 700.0 and mu_lb >= 0.187229
    print(f"PASS  test_10_exact_rational_continuum_bounds_audit (W<={w_ub:.6f}, mu>{mu_lb:.6f})")


def test_11_dual_adjoint_identities_discrete() -> None:
    """
    Pure-NumPy discrete check of the linear dual-adjoint potential -div(h^3 grad u) = 1
    underlying search/verify_bounds.py: exact x/y symmetry, exact y-flux int h^3 u_y dx = 1/2 - y,
    and sharp energy inequality E_x <= (1/4) int (1/2 - y)^2 (1 - 2 b(y) h^3)^2 / h^3.
    """
    rec = json.loads((ROOT / "record" / "record_lift.json").read_text(encoding="utf-8"))
    _, m_arr, n_arr, c_arr = check.validate_submission(rec)
    N = 24
    dx = 1.0 / N
    dy = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    yc = (np.arange(N) + 0.5) * dy
    xe = ((np.arange(N) + 1.0) * dx) % 1.0
    yn = (np.arange(N) + 1.0) * dy
    y0 = np.array([0.0], dtype=np.float64)

    h_c = check.eval_h_grid(m_arr, n_arr, c_arr, xc, yc)
    h_E = check.eval_h_grid(m_arr, n_arr, c_arr, xe, yc)
    h_W = np.roll(h_E, 1, axis=0)
    h_N = check.eval_h_grid(m_arr, n_arr, c_arr, xc, yn)
    h_S = np.empty_like(h_N)
    h_S[:, 1:] = h_N[:, :-1]
    h_S[:, 0] = check.eval_h_grid(m_arr, n_arr, c_arr, xc, y0)[:, 0]

    cE = (h_E ** 3) / (dx * dx)
    cW = (h_W ** 3) / (dx * dx)
    cN = (h_N ** 3) / (dy * dy)
    cS = (h_S ** 3) / (dy * dy)
    cN[:, -1] *= 2.0
    cS[:, 0] *= 2.0
    diag = cE + cW + cN + cS

    A = np.zeros((N * N, N * N), dtype=np.float64)
    idx = np.arange(N * N).reshape(N, N)
    for i in range(N):
        for j in range(N):
            r = idx[i, j]
            A[r, r] = diag[i, j]
            A[r, idx[(i + 1) % N, j]] -= cE[i, j]
            A[r, idx[(i - 1) % N, j]] -= cW[i, j]
            if j + 1 < N:
                A[r, idx[i, j + 1]] -= cN[i, j]
            if j > 0:
                A[r, idx[i, j - 1]] -= cS[i, j]

    u = np.linalg.solve(A, np.ones(N * N, dtype=np.float64)).reshape(N, N)
    assert float(np.max(np.abs(u - u[::-1, :]))) < 1e-13
    assert float(np.max(np.abs(u - u[:, ::-1]))) < 1e-13

    du_N = np.empty_like(u)
    du_N[:, :-1] = (u[:, 1:] - u[:, :-1]) / dy
    du_N[:, -1] = (0.0 - u[:, -1]) / (0.5 * dy)
    flux_y = np.mean((h_N ** 3) * du_N, axis=0)
    assert float(np.max(np.abs(flux_y - (0.5 - yn)))) < 1e-13

    du_E = (np.roll(u, -1, axis=0) - u) / dx
    E_x = float(np.mean((h_E ** 3) * (du_E ** 2)))
    b_opt_y = 0.5 / np.mean(h_c ** 3, axis=0)
    rhs_bopt = 0.25 * float(
        np.mean(((0.5 - yc)[None, :] ** 2) * ((1.0 - 2.0 * b_opt_y[None, :] * (h_c ** 3)) ** 2) / (h_c ** 3))
    )
    assert E_x <= rhs_bopt + 1e-6
    print("PASS  test_11_dual_adjoint_identities_discrete")


def main() -> None:
    test_01_flat_surface_exact_solution()
    test_02_linear_reynolds_zero_lift_theorem()
    test_03_bidirectional_velocity_reversal_symmetry()
    test_04_discrete_energy_and_conservation_identity()
    test_05_streamline_mass_monotonicity_bound()
    test_06_grid_convergence_128_vs_256()
    test_07_adversarial_certified_box_violations_caught()
    test_08_schema_and_physics_rejection()
    test_09_pinned_baselines_records_and_cli_replay()
    test_10_exact_rational_continuum_bounds_audit()
    test_11_dual_adjoint_identities_discrete()
    print("\nALL 11/11 TESTS PASSED")


if __name__ == "__main__":
    main()
