"""Stage ``calibrate select``: the two-stage choice of omega.

1. Keep the grid points whose coverage at the reporting level (90%) is the
   highest, together with those indistinguishable from it: coverage within
   ``select.tol`` of the maximum (default 0.02, i.e. 3 of 150
   configurations). The variant "inside the bootstrap interval of the
   maximum" is reported as well.
2. Among them, choose the omega with the smallest mean tumor-volume error.
"""

from __future__ import annotations

from ..io import read_json, write_json
from ..paths import calibration_dir


def select_omega(coverage: dict, volume: dict, level: float, tol: float) -> dict:
    alpha = f"{1 - level:g}"
    cov = {g["omega"]: g["coverage"][alpha] for g in coverage["grid"]}
    vol = {v["omega"]: v["mean"] for v in volume["omegas"].values()}
    omegas = sorted(set(cov) & set(vol))
    if not omegas:
        raise ValueError("no omega has both coverage and volume error")
    best = max(omegas, key=lambda w: cov[w]["coverage"])
    c_max = cov[best]["coverage"]
    lo_max = cov[best]["coverage_ci95"][0]
    plateaus = {
        "tol": [w for w in omegas if cov[w]["coverage"] >= c_max - tol - 1e-12],
        "ci": [w for w in omegas if cov[w]["coverage"] >= lo_max],
    }
    choice = {k: min(p, key=lambda w: vol[w]) for k, p in plateaus.items()}
    return {
        "level": level,
        "max_coverage": c_max,
        "max_coverage_omega": best,
        "tol": tol,
        "plateau": plateaus["tol"],
        "omega": choice["tol"],
        "plateau_ci_variant": plateaus["ci"],
        "omega_ci_variant": choice["ci"],
        "table": [
            {
                "omega": w,
                "coverage": cov[w]["coverage"],
                "coverage_ci95": cov[w]["coverage_ci95"],
                "volume_error": vol[w],
            }
            for w in omegas
        ],
    }


def run_select(cfg) -> dict:
    d = calibration_dir(cfg)
    sel = select_omega(
        read_json(d / "coverage.json"),
        read_json(d / "volume_error.json"),
        cfg.calibration.level,
        cfg.calibration.select.tol,
    )
    sel["configured_omega"] = cfg.inversion.tempering
    sel["agrees_with_config"] = abs(sel["omega"] - cfg.inversion.tempering) < 1e-12
    write_json(d / "selection.json", sel)
    lines = [
        f"# Calibration of omega ({cfg.case})",
        "",
        f"Reporting level: {cfg.calibration.level:.0%}. Configurations: coverage on the frozen set.",
        "",
        "| omega | coverage | 95% CI | volume error |",
        "|---|---|---|---|",
    ]
    for r in sel["table"]:
        mark = "**" if r["omega"] == sel["omega"] else ""
        lo, hi = r["coverage_ci95"]
        lines.append(
            f"| {mark}{r['omega']:g}{mark} | {r['coverage']:.3f} | {lo:.3f} – {hi:.3f} | {r['volume_error']:.4f} |"
        )
    lines += [
        "",
        f"Plateau (coverage within {sel['tol']} of the maximum {sel['max_coverage']:.3f}): "
        f"{', '.join(f'{w:g}' for w in sel['plateau'])}.",
        f"Selected omega: **{sel['omega']:g}** (configured: {cfg.inversion.tempering:g}).",
        f"Variant with the bootstrap interval of the maximum: plateau "
        f"{', '.join(f'{w:g}' for w in sel['plateau_ci_variant'])}, omega {sel['omega_ci_variant']:g}.",
    ]
    (d / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[-3:]))
    return sel
