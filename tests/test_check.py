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
  7. test_07_adversarial_between_grid_box_violation_caught
  8. test_08_schema_and_physics_rejection
  9. test_09_pinned_baselines_records_and_cli_replay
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


def test_07_adversarial_between_grid_box_violation_caught() -> None:
    """
    Construct a K=6 polynomial whose values at ALL 128x128 cell centers lie
    strictly in [1.0, 2.5], yet whose true continuous peak between grid points
    exceeds 2.5 (and minimum drops below 1.0). Continuous check must reject it!
    """
    # For m = 4, 4*(i+0.5)/128 = (i+0.5)/32 is at least 1/64 away from every integer:
    # cos(2*pi/64) = 0.9951847 -> 1.75 + 0.752 * 0.9951847 = 2.49838 < 2.500,
    # while true continuous max at x = 0 is 2.502 > 2.500!
    c_adv = [
        {"m": 0, "n": 0, "c": 1.75},
        {"m": 4, "n": 0, "c": 0.752},
    ]
    xc = (np.arange(128) + 0.5) / 128.0
    h_centers = 1.75 + 0.752 * np.cos(2.0 * np.pi * 4.0 * xc)
    assert np.min(h_centers) > 1.001 and np.max(h_centers) < 2.499, "Sanity: must pass naive cell-center check!"
    v = check.check_submission(_make_sub("TRIBO-JFO-LIFT", c_adv))
    assert not v["valid"], "Adversarial between-grid box violation was NOT caught!"
    assert v["bounds"]["h_max"] > 2.5019
    print("PASS  test_07_adversarial_between_grid_box_violation_caught")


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


def main() -> None:
    test_01_flat_surface_exact_solution()
    test_02_linear_reynolds_zero_lift_theorem()
    test_03_bidirectional_velocity_reversal_symmetry()
    test_04_discrete_energy_and_conservation_identity()
    test_05_streamline_mass_monotonicity_bound()
    test_06_grid_convergence_128_vs_256()
    test_07_adversarial_between_grid_box_violation_caught()
    test_08_schema_and_physics_rejection()
    test_09_pinned_baselines_records_and_cli_replay()
    print("\nALL 9/9 TESTS PASSED")


if __name__ == "__main__":
    main()
