"""Stage ``calibrate coverage``: empirical coverage of the Laplace credible regions.

For each configuration, ``z^2 = (z_true - z_MAP)^T Sigma_tt^{-1} (z_true -
z_MAP)`` with ``Sigma_tt`` the parameter block of the Laplace covariance in the
logit chart; the 100(1-alpha)% region covers the truth when ``z^2`` is below
the chi^2_d quantile. Coverage is evaluated on the configurations fitted at
every omega of the grid; confidence intervals come from a bootstrap over test
samples (all configurations of a resampled sample are kept together).
Following Syring & Martin (2019), coverage(omega) = 1 - alpha is also solved by
monotone interpolation in log omega.
"""

from __future__ import annotations

import math

import numpy as np

from ..data.processed import load_split
from ..io import write_json
from ..paths import calibration_dir
from .design import load_configs
from .fits import configs_path, fits_dir

VAR_PRIOR_NORM = 1.0 / 3.0  # variance of Uniform(-1, 1)


def to_unconstrained(x, eps=1e-6):
    x = np.clip(np.asarray(x, dtype=float), -1.0 + eps, 1.0 - eps)
    return np.log((x + 1.0) / (1.0 - x))


def param_block_schur(Sigma, n_latent):
    """Marginal covariance of the parameter block (via the precision Schur complement)."""
    Sigma = np.asarray(Sigma, dtype=float)
    S_tt = Sigma[n_latent:, n_latent:].copy()
    try:
        H = np.linalg.inv(Sigma)
        H_ss, H_st = H[:n_latent, :n_latent], H[:n_latent, n_latent:]
        H_ts, H_tt = H[n_latent:, :n_latent], H[n_latent:, n_latent:]
        S_schur = np.linalg.inv(H_tt - H_ts @ np.linalg.solve(H_ss, H_st))
        if np.allclose(S_schur, S_tt, rtol=1e-5, atol=1e-8):
            return S_schur
    except np.linalg.LinAlgError:
        pass
    return S_tt


def contraction_norm(inp_norm):
    x = np.asarray(inp_norm, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2:
        return np.full(x.shape[-1] if x.ndim else 0, np.nan)
    return 1.0 - np.var(x, axis=0, ddof=1) / VAR_PRIOR_NORM


def mahalanobis_z2(true_unc, mean_unc, Sigma_tt):
    delta = (
        np.asarray(true_unc, dtype=float).ravel()
        - np.asarray(mean_unc, dtype=float).ravel()
    )
    return float(delta @ np.linalg.solve(Sigma_tt, delta))


def chi2_threshold(d, alpha):
    if d == 2:
        return -2.0 * math.log(alpha)
    from scipy.stats import chi2

    return float(chi2.ppf(1.0 - alpha, d))


def coverage_from_z2(z2, d, alpha):
    z2 = np.asarray(z2, dtype=float)
    return (
        float("nan") if z2.size == 0 else float(np.mean(z2 <= chi2_threshold(d, alpha)))
    )


def _group_by_sample(sample_ids, z2):
    sample_ids, z2 = np.asarray(sample_ids, dtype=int), np.asarray(z2, dtype=float)
    return {int(s): z2[sample_ids == s] for s in np.unique(sample_ids)}


def bootstrap_coverage_by_sample(sample_ids, z2, d, alpha, n_boot=2000, seed=0):
    by_sample = _group_by_sample(sample_ids, z2)
    unique = np.array(sorted(by_sample), dtype=int)
    if unique.size == 0:
        return float("nan"), float("nan"), float("nan")
    point = coverage_from_z2(z2, d, alpha)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.choice(unique, size=unique.size, replace=True)
        boots[b] = coverage_from_z2(
            np.concatenate([by_sample[int(s)] for s in chosen]), d, alpha
        )
    lo, hi = (float(v) for v in np.percentile(boots, [2.5, 97.5]))
    return float(point), lo, hi


def bootstrap_omega_by_sample(
    sample_ids, z2, omega_0, target_median=0.6931471805599453, n_boot=2000, seed=0
):
    """Median-matching omega (alpha = 0.5 for d = 2) with a sample bootstrap."""
    by_sample = _group_by_sample(sample_ids, z2)
    unique = np.array(sorted(by_sample), dtype=int)

    def omega_of(z):
        med = float(np.median(np.asarray(z) / 2.0))
        return omega_0 * target_median / med if med > 0 else float("nan")

    point = omega_of(z2)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.choice(unique, size=unique.size, replace=True)
        boots[b] = omega_of(np.concatenate([by_sample[int(s)] for s in chosen]))
    lo, hi = (float(v) for v in np.percentile(boots, [2.5, 97.5]))
    return float(point), lo, hi


def solve_omega_from_curve(omegas, coverages, target):
    om, cov = np.asarray(omegas, dtype=float), np.asarray(coverages, dtype=float)
    ok = np.isfinite(om) & np.isfinite(cov)
    om, cov = om[ok], cov[ok]
    if om.size == 0:
        return {"omega_hat": float("nan"), "status": "no_data", "bracket": None}
    order = np.argsort(om)
    om, cov = om[order], cov[order]
    if om.size == 1:
        return {"omega_hat": float("nan"), "status": "single_point", "bracket": None}
    for i in range(om.size - 1):
        c0, c1 = cov[i], cov[i + 1]
        if (c0 >= target >= c1) and c0 != c1:
            l0, l1 = math.log(om[i]), math.log(om[i + 1])
            frac = (target - c0) / (c1 - c0)
            return {
                "omega_hat": float(math.exp(l0 + frac * (l1 - l0))),
                "status": "interpolated",
                "bracket": [float(om[i]), float(om[i + 1])],
            }
    if float(np.min(cov)) > target:
        return {"omega_hat": float(om[-1]), "status": "above_grid", "bracket": None}
    return {"omega_hat": float(om[0]), "status": "below_grid", "bracket": None}


def bootstrap_omega_from_coverage(per_omega, d, alpha, n_boot=2000, seed=0):
    if not per_omega:
        return float("nan"), float("nan"), float("nan")
    omegas = sorted(per_omega)
    grouped = {w: _group_by_sample(*per_omega[w]) for w in omegas}
    unique = np.array(
        sorted(set().union(*(set(g) for g in grouped.values()))), dtype=int
    )
    target = 1.0 - alpha
    point = solve_omega_from_curve(
        omegas, [coverage_from_z2(per_omega[w][1], d, alpha) for w in omegas], target
    )["omega_hat"]
    if unique.size == 0:
        return float(point), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        chosen = rng.choice(unique, size=unique.size, replace=True)
        covs = []
        for w in omegas:
            g = grouped[w]
            parts = [g[int(s)] for s in chosen if int(s) in g]
            covs.append(
                coverage_from_z2(
                    np.concatenate(parts) if parts else np.empty(0), d, alpha
                )
            )
        boots[b] = solve_omega_from_curve(omegas, covs, target)["omega_hat"]
    finite = boots[np.isfinite(boots)]
    if finite.size == 0:
        return float(point), float("nan"), float("nan")
    lo, hi = (float(v) for v in np.percentile(finite, [2.5, 97.5]))
    return float(point), lo, hi


def true_unconstrained(cfg):
    """{test sample: logit of the true normalized parameters}."""
    ds = load_split(cfg, "test", grid=cfg.infer_grid, times=slice(0, 1))
    return {
        s: to_unconstrained(np.asarray(ds["inp_parameters"][s]).ravel())
        for s in range(ds["num_samples"])
    }


def collect_z2(cfg, omega, configs, truth, n_latent):
    rows = {}
    for c in configs:
        path = fits_dir(cfg, omega) / c.key / "laplace.npz"
        if not path.exists():
            continue
        with np.load(path) as z:
            S, mean, inp_norm = (
                z["Sigma_laplace"],
                z["laplace_mean"],
                z["laplace_inp_norm"],
            )
        try:
            S_tt = param_block_schur(S, n_latent)
        except Exception:
            continue
        eig = np.linalg.eigvalsh(S_tt)
        if eig.min() <= 0 or not np.isfinite(eig).all():
            continue
        cmin = cfg.calibration.contraction_min
        cvec = contraction_norm(inp_norm)
        if cmin is not None and not (
            np.all(np.isfinite(cvec)) and float(np.min(cvec)) > cmin
        ):
            continue
        try:
            z2 = mahalanobis_z2(truth[c.sample], mean[n_latent:], S_tt)
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(z2):
            rows[c.key] = {
                "sample": c.sample,
                "n_obs": c.n_obs,
                "z2": z2,
                "contraction_min": float(np.min(cvec)),
            }
    return rows


def run_coverage(cfg, anchor=1.0):
    """Coverage curve over the omega grid on the configurations fitted at every omega."""
    cal = cfg.calibration
    configs = load_configs(configs_path(cfg))
    truth = true_unconstrained(cfg)
    n_latent, d = cfg.ldnet.latent_dim, len(cfg.problem.params)
    per = {w: collect_z2(cfg, w, configs, truth, n_latent) for w in cal.omega_grid}
    per = {w: r for w, r in per.items() if r}
    if not per:
        raise FileNotFoundError("no calibration fits found; run `calibrate fit` first")
    anchor_w = min(per, key=lambda w: abs(w - anchor))
    support = set(per[anchor_w])
    for r in per.values():
        support &= set(r)
    grid, per_omega = [], {}
    for w in sorted(per):
        keys = sorted(support)
        sids = np.array([per[w][k]["sample"] for k in keys], dtype=int)
        z2 = np.array([per[w][k]["z2"] for k in keys])
        per_omega[w] = (sids, z2)
        cov = {}
        for a in cal.alphas:
            c, lo, hi = bootstrap_coverage_by_sample(
                sids, z2, d, a, cal.n_boot, cal.boot_seed
            )
            cov[f"{a:g}"] = {
                "alpha": a,
                "nominal": 1 - a,
                "q_alpha": chi2_threshold(d, a),
                "coverage": c,
                "coverage_ci95": [lo, hi],
                "n_fits": int(z2.size),
                "n_samples": int(np.unique(sids).size),
            }
        grid.append(
            {
                "omega": w,
                "coverage": cov,
                "median_z2_over_2": float(np.median(z2) / 2.0),
                "n_fitted": len(per[w]),
            }
        )
    roots = {}
    for a in cal.alphas:
        covs = [g["coverage"][f"{a:g}"]["coverage"] for g in grid]
        sol = solve_omega_from_curve([g["omega"] for g in grid], covs, 1 - a)
        _, lo, hi = bootstrap_omega_from_coverage(
            per_omega, d, a, cal.n_boot, cal.boot_seed
        )
        roots[f"{a:g}"] = {**sol, "omega_hat_ci95": [lo, hi]}
    payload = {
        "grid": grid,
        "roots": roots,
        "level": cal.level,
        "n_configs": len(configs),
        "support": {"anchor_omega": anchor_w, "n_common": len(support)},
        "d": d,
    }
    write_json(calibration_dir(cfg) / "coverage.json", payload)
    return payload
