#!/usr/bin/env python3
"""
Replay and compare all baseline and record certificates through check.py,
writing clean BOM-free UTF-8 comparison.json, comparison.md, and record verdicts.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import check  # noqa: E402

ENTRIES = [
    ("Flat parallel ($h \\equiv 1$)", "baseline/flat_lift.json", False),
    ("Circular dimple ($K=6$ proj.)", "baseline/dimple_k6_lift.json", False),
    ("1D bidirectional cosine", "baseline/cos1d_lift.json", False),
    ("Bidirectional lens ($K=6$ proj.)", "baseline/lens_k6_lift.json", False),
    ("Optimized $K=2$ (6 modes)", "baseline/trig_k2_lift.json", False),
    ("**Record `TRIBO-JFO-LIFT` ($K=6$, 35 modes)**", "record/record_lift.json", True),
    ("Circular dimple ($K=6$ proj.)", "baseline/dimple_k6_fric.json", False),
    ("1D bidirectional cosine", "baseline/cos1d_fric.json", False),
    ("Bidirectional lens ($K=6$ proj.)", "baseline/lens_k6_fric.json", False),
    ("Optimized $K=2$ (6 modes)", "baseline/trig_k2_fric.json", False),
    ("**Record `TRIBO-JFO-FRIC` ($K=6$, 35 modes)**", "record/record_fric.json", True),
]


def main() -> None:
    rows = []
    for label, rel_path, do_refine in ENTRIES:
        p = ROOT / rel_path
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw.decode("utf-8"))
        v = check.check_submission(data, sha256_hex=sha, force_refine=do_refine)
        assert v["valid"], f"Invalid certificate: {rel_path}: {v}"
        rows.append({"label": label, "path": rel_path, "verdict": v})
        if rel_path == "record/record_lift.json":
            (ROOT / "record" / "verdict_lift.json").write_bytes((json.dumps(v, indent=2) + "\n").encode("utf-8"))
        elif rel_path == "record/record_fric.json":
            (ROOT / "record" / "verdict_fric.json").write_bytes((json.dumps(v, indent=2) + "\n").encode("utf-8"))
        print(f"{rel_path:30s} | {v['instance']:14s} | score={v['score_pinned']:.6f} | W={v['W_net']:.6f} | F={v['F']:.6f} | mu={v['mu_eff']:.6f} | cav={v['cav_frac']*100:4.1f}%", flush=True)

    (ROOT / "comparison.json").write_bytes((json.dumps(rows, indent=2) + "\n").encode("utf-8"))

    lines = [
        "# TRIBO-JFO-2D Baseline & Record Comparison",
        "",
        "All entries evaluated deterministically by `python3 -I check.py` (pure Python + NumPy, `N = 128`, Exact-Face-`h` conservative Elrod–Adams / JFO solver).",
        "",
        "## `TRIBO-JFO-LIFT` (Maximize Net Hydrodynamic Load Capacity $W_{\\mathrm{net}}$)",
        "",
        "| Texture | File | Modes | `score_pinned` ($W_{\\mathrm{net}}$) | $F$ | $\\mu_{\\mathrm{eff}}$ | Cavitation | $N=256$ diff | `res_inf` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        v = r["verdict"]
        if v["instance"] != "TRIBO-JFO-LIFT":
            continue
        diff_str = f"`{v['refine_256']['grid_rel_diff_128_vs_256']*100:.3f}%`" if "refine_256" in v else "—"
        mu_str = f"`{v['mu_eff']:.4f}`" if v["W_net"] > 1e-9 else "$\\infty$"
        lines.append(
            f"| {r['label']} | `{r['path']}` | {v['n_modes']} | **`{v['score_pinned']:.6f}`** | `{v['F']:.5f}` | {mu_str} | `{v['cav_frac']*100:.1f}%` | {diff_str} | `{v['res_inf']:.1e}` |"
        )

    lines += [
        "",
        "## `TRIBO-JFO-FRIC` (Minimize Effective Hydrodynamic Friction $\\mu_{\\mathrm{eff}} = F / W_{\\mathrm{net}}$)",
        "",
        "| Texture | File | Modes | `score_pinned` ($\\mu_{\\mathrm{eff}}$) | $W_{\\mathrm{net}}$ | $F$ | Cavitation | $N=256$ diff | `res_inf` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        v = r["verdict"]
        if v["instance"] != "TRIBO-JFO-FRIC":
            continue
        diff_str = f"`{v['refine_256']['grid_rel_diff_128_vs_256']*100:.3f}%`" if "refine_256" in v else "—"
        lines.append(
            f"| {r['label']} | `{r['path']}` | {v['n_modes']} | **`{v['score_pinned']:.6f}`** | `{v['W_net']:.5f}` | `{v['F']:.5f}` | `{v['cav_frac']*100:.1f}%` | {diff_str} | `{v['res_inf']:.1e}` |"
        )

    (ROOT / "comparison.md").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print("Wrote comparison.json, comparison.md, record/verdict_lift.json, record/verdict_fric.json")


if __name__ == "__main__":
    main()
