"""NUTS health diagnostics of the Case A/B posteriors.

Writes ``figures/hmc_diagnostics/`` with ``diagnostics_summary.json`` and
``diagnostics_report.md`` (R-hat, bulk/tail ESS, divergences and a
traffic-light verdict per case; the numbers quoted in the paper), the ArviZ
summary tables and trace/rank plots of the parameters.
"""

from __future__ import annotations

import warnings
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np

from ..io import write_json
from ..paths import figures_dir, target_dir

RHAT_OK = 1.01
RHAT_WARN = 1.05
ESS_GOOD = 400
ESS_OK = 100
DIV_FRAC_WARN = 0.01


def _n_div(idata):
    if not hasattr(idata, "sample_stats") or "diverging" not in idata.sample_stats:
        return 0, None
    d = np.asarray(idata.sample_stats["diverging"].values, dtype=bool)
    return int(d.sum()), d.sum(axis=1).astype(int)


def summarize_case(idata, var_names=("inp_parameters", "s0")) -> dict:
    import arviz as az

    n_chain = int(idata.posterior.sizes["chain"])
    n_draw = int(idata.posterior.sizes["draw"])
    n_div, per_chain = _n_div(idata)
    out = {
        "n_chain": n_chain,
        "n_draw": n_draw,
        "n_total": n_chain * n_draw,
        "n_divergences": n_div,
        "divergences_per_chain": per_chain.tolist() if per_chain is not None else None,
        "divergence_frac": float(n_div / max(n_chain * n_draw, 1)),
        "variables": {},
    }
    for v in var_names:
        if v not in idata.posterior:
            continue
        eb = np.asarray(
            az.ess(idata, var_names=[v], method="bulk")[v].values, dtype=float
        ).ravel()
        et = np.asarray(
            az.ess(idata, var_names=[v], method="tail")[v].values, dtype=float
        ).ravel()
        entry = {
            "ess_bulk": eb.tolist(),
            "ess_tail": et.tolist(),
            "ess_bulk_min": float(np.nanmin(eb)),
            "ess_tail_min": float(np.nanmin(et)),
            "r_hat": None,
            "r_hat_max": None,
        }
        if n_chain > 1:
            rv = np.asarray(
                az.rhat(idata, var_names=[v])[v].values, dtype=float
            ).ravel()
            entry["r_hat"], entry["r_hat_max"] = rv.tolist(), float(np.nanmax(rv))
        out["variables"][v] = entry
    return out


def verdict(summary: dict) -> dict:
    """Traffic-light rules on the physical parameters."""
    inp = summary["variables"].get("inp_parameters", {})
    rh = inp.get("r_hat_max")
    eb = float(inp.get("ess_bulk_min", float("nan")))
    et = float(inp.get("ess_tail_min", float("nan")))
    df = float(summary["divergence_frac"])
    flags, hard, soft = [], False, False
    if summary["n_chain"] < 2:
        flags.append("single_chain_no_rhat")
        soft = True
    elif rh is not None and rh >= RHAT_WARN:
        flags.append(f"rhat_fail({rh:.4f}>={RHAT_WARN})")
        hard = True
    elif rh is not None and rh >= RHAT_OK:
        flags.append(f"rhat_warn({rh:.4f}>={RHAT_OK})")
        soft = True
    for name, val in (("ess_bulk", eb), ("ess_tail", et)):
        if val < ESS_OK:
            flags.append(f"{name}_fail({val:.1f}<{ESS_OK})")
            hard = True
        elif val < ESS_GOOD:
            flags.append(f"{name}_warn({val:.1f}<{ESS_GOOD})")
            soft = True
    if df >= DIV_FRAC_WARN:
        flags.append(f"divergences({summary['n_divergences']}, {100 * df:.2f}%)")
        if eb < ESS_OK or et < ESS_OK:
            hard = True
        else:
            soft = True
    return {
        "status": "unhealthy" if hard else ("warning" if soft else "healthy"),
        "flags": flags,
    }


def _plots(idata, tag, out, labels):
    """Trace and rank plots; skipped (with a message) for chains with (almost) no spread."""
    try:
        return _plot_traces(idata, tag, out, labels)
    except ValueError as exc:  # e.g. KDE bins of a chain that barely moved
        plt.close("all")
        print(f"hmc diagnostics: {tag}: trace plots skipped ({exc})")
        return []


def _plot_traces(idata, tag, out, labels):
    import arviz as az

    paths = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        axes = np.atleast_2d(
            az.plot_trace(
                idata,
                var_names=["inp_parameters"],
                compact=False,
                legend=True,
                figsize=(10, 2.4 * len(labels)),
            )
        )
        for i, lab in enumerate(labels):
            axes[i, 0].set_title(lab)
            axes[i, 1].set_title(f"{lab} trace")
        fig = plt.gcf()
        fig.suptitle(f"{tag}: parameter traces", y=1.02)
        fig.savefig(out / f"{tag}_traces_inp.pdf", bbox_inches="tight")
        plt.close(fig)
        paths.append(out / f"{tag}_traces_inp.pdf")
        if int(idata.posterior.sizes["chain"]) > 1:
            az.plot_rank(
                idata, var_names=["inp_parameters"], figsize=(8, 3.2 * len(labels))
            )
            fig = plt.gcf()
            fig.suptitle(f"{tag}: rank plots", y=1.02)
            fig.savefig(out / f"{tag}_rank_inp.pdf", bbox_inches="tight")
            plt.close(fig)
            paths.append(out / f"{tag}_rank_inp.pdf")
    return paths


def _report(cases, omega) -> str:
    lines = [
        "# HMC diagnostics",
        "",
        f"Tempering omega: {omega:g}",
        "",
        "## Thresholds",
        "",
        f"- R-hat ok < {RHAT_OK}, warn < {RHAT_WARN}",
        f"- ESS bulk/tail: good > {ESS_GOOD}, acceptable > {ESS_OK}",
        f"- Divergence fraction warn >= {100 * DIV_FRAC_WARN:.1f}% of draws",
        "",
        "## Cases",
        "",
    ]
    for tag, payload in cases.items():
        s, v = payload["summary"], payload["verdict"]
        inp = s["variables"]["inp_parameters"]
        per_chain = (
            f" per-chain={s['divergences_per_chain']}"
            if s["divergences_per_chain"] is not None
            else ""
        )
        lines += [
            f"### {tag}",
            "",
            f"- Shape: {s['n_chain']} chains x {s['n_draw']} draws",
            f"- Divergences: **{s['n_divergences']}** ({100 * s['divergence_frac']:.3f}%){per_chain}",
            f"- ESS bulk (min): **{inp['ess_bulk_min']:.1f}** {inp['ess_bulk']}",
            f"- ESS tail (min): **{inp['ess_tail_min']:.1f}** {inp['ess_tail']}",
            (
                f"- R-hat max: **{inp['r_hat_max']:.4f}** {inp['r_hat']}"
                if inp["r_hat_max"] is not None
                else "- R-hat: n/a (need >= 2 chains)"
            ),
            f"- Verdict: **{v['status']}**"
            + (f" ({', '.join(v['flags'])})" if v["flags"] else ""),
            "",
        ]
        if "s0" in s["variables"]:
            s0 = s["variables"]["s0"]
            lines += [
                f"- s0 ESS bulk min: {s0['ess_bulk_min']:.1f}",
                f"- s0 ESS tail min: {s0['ess_tail_min']:.1f}",
            ]
            if s0["r_hat_max"] is not None:
                lines.append(f"- s0 R-hat max: {s0['r_hat_max']:.4f}")
            lines.append("")
    return "\n".join(lines) + "\n"


def render(cfg, omega=None, plots=True):
    import arviz as az

    omega = cfg.inversion.tempering if omega is None else omega
    out = figures_dir(cfg) / "hmc_diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    labels = list(cfg.problem.params)
    cases, paths = {}, []
    for tag in ("caseA", "caseB"):
        idata = az.from_netcdf(target_dir(cfg, tag, omega) / "nuts" / "posterior.nc")
        summary = summarize_case(idata)
        cases[tag] = {"summary": summary, "verdict": verdict(summary)}
        az.summary(idata, var_names=["inp_parameters"], kind="all", round_to=4).to_csv(
            out / f"{tag}_az_summary.csv"
        )
        paths.append(out / f"{tag}_az_summary.csv")
        if plots:
            paths += _plots(idata, tag, out, labels)
    write_json(
        out / "diagnostics_summary.json",
        {
            "case": cfg.case,
            "tempering": omega,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "thresholds": {
                "rhat_ok": RHAT_OK,
                "rhat_warn": RHAT_WARN,
                "ess_good": ESS_GOOD,
                "ess_ok": ESS_OK,
                "div_frac_warn": DIV_FRAC_WARN,
            },
            "cases": cases,
        },
    )
    (out / "diagnostics_report.md").write_text(_report(cases, omega))
    return paths + [out / "diagnostics_summary.json", out / "diagnostics_report.md"]
