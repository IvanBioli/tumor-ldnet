"""Figure helpers: densities integrate to one, diagnostics rules, 3D renderers."""

import numpy as np
import pytest
from conftest import CONFIGS

from tumor_ldnet.config import load_config
from tumor_ldnet.figures import comparison3d, hmc_diagnostics, marginals
from tumor_ldnet.figures import render3d as r3
from tumor_ldnet.figures import uncertainty3d as u3


@pytest.mark.parametrize("lognorm,lo,hi", [(False, -2.0, 3.0), (True, 1e-6, 0.1)])
def test_laplace_marginal_is_a_density(lognorm, lo, hi):
    if lognorm:
        x = np.logspace(np.log10(lo), np.log10(hi), 200001)
    else:
        x = np.linspace(lo, hi, 200001)
    y = marginals.laplace_marginal(x, mu=0.3, sigma=0.7, lo=lo, hi=hi, lognorm=lognorm)
    assert np.trapezoid(y, x) == pytest.approx(1.0, rel=1e-4)


def test_laplace_joint_density_is_a_density():
    rho = np.linspace(0.0, 2.0, 801)
    A = np.logspace(-3, -1, 801)
    cov = np.array([[0.4, 0.1], [0.1, 0.3]])
    Z = marginals.laplace_joint_density(
        rho, A, np.array([0.2, -0.1]), cov, 0.0, 2.0, 1e-3, 0.1, lognorm=(False, True)
    )
    mass = np.trapezoid(np.trapezoid(Z, rho, axis=1), A)
    assert mass == pytest.approx(1.0, rel=1e-3)


def test_bounded_kde_mass():
    rng = np.random.default_rng(0)
    s = rng.uniform(0.0, 1.0, 4000)
    x = np.linspace(0.0, 1.0, 4001)
    y = marginals.bounded_kde(s, x, 0.0, 1.0)
    assert np.trapezoid(y, x) == pytest.approx(1.0, rel=2e-2)
    assert y[10] > 0.5  # boundary-corrected: no drop towards zero near the edge


def test_joint_inset_stays_off_the_posterior():
    xlim, ylim = (0.51, 1.02), (0.32, 0.67)
    src = ((0.74, 0.79), (0.49, 0.52))
    rect = marginals._inset_rect(xlim, ylim, src[0], src[1], (False, False))
    y0 = 1.0 - marginals.ZOOM_MARGIN - marginals.ZOOM_SIZE[1]
    assert rect[:2] == (marginals.ZOOM_MARGIN, pytest.approx(y0))
    sx = [marginals._axis_fraction(v, xlim, False) for v in src[0]]
    sy = [marginals._axis_fraction(v, ylim, False) for v in src[1]]
    window = (min(sx), min(sy), max(sx) - min(sx), max(sy) - min(sy))
    assert not marginals._rects_overlap(rect, window)


def test_hpd_levels_order():
    x = np.linspace(-4, 4, 401)
    X, Y = np.meshgrid(x, x)
    Z = np.exp(-0.5 * (X**2 + Y**2)) / (2 * np.pi)
    lv = marginals._hpd_levels(Z, marginals._grid_cell_areas(x, x))
    assert len(lv) == 2 and lv[0] < lv[1]
    # 50% HPD of a standard 2D normal: radius sqrt(2 ln 2)
    assert lv[1] == pytest.approx(np.exp(-np.log(2.0)) / (2 * np.pi), rel=2e-2)


def _summary(n_chain=4, rhat=1.001, ess=5000.0, div=0):
    return {
        "n_chain": n_chain,
        "divergence_frac": div / (n_chain * 1000),
        "n_divergences": div,
        "variables": {
            "inp_parameters": {
                "r_hat_max": rhat,
                "ess_bulk_min": ess,
                "ess_tail_min": ess,
            }
        },
    }


def test_verdict_rules():
    assert hmc_diagnostics.verdict(_summary())["status"] == "healthy"
    assert hmc_diagnostics.verdict(_summary(rhat=1.02))["status"] == "warning"
    assert hmc_diagnostics.verdict(_summary(rhat=1.06))["status"] == "unhealthy"
    assert hmc_diagnostics.verdict(_summary(ess=50.0))["status"] == "unhealthy"
    assert hmc_diagnostics.verdict(_summary(div=100))["status"] == "warning"
    assert (
        hmc_diagnostics.verdict(_summary(n_chain=1, rhat=None))["status"] == "warning"
    )


def test_densities_of_degenerate_samples_are_empty():
    x = np.linspace(0.0, 1.0, 11)
    assert not marginals.bounded_kde(np.full(20, 0.5), x, 0.0, 1.0).any()
    rho, A = np.linspace(0.1, 0.9, 7), np.linspace(0.1, 0.9, 5)
    flat = np.column_stack([np.full(20, 0.5), np.linspace(0.2, 0.8, 20)])
    assert not marginals.hmc_joint_kde(flat, 0.0, 1.0, 0.0, 1.0, rho, A).any()


# --------------------------------------------------------------------------- #
# 3D renderers and figure data on synthetic volumes
# --------------------------------------------------------------------------- #

N3 = 16
ORIGIN, SPACING = r3.grid_geometry((-50.0, 50.0), N3)


def _ball(radius, n=N3, centre=(4.0, -3.0, 2.0), width=3.0):
    """Smooth ball ``1 / (1 + exp((|x - c| - radius) / width))``, float32 values."""
    c = r3.grid_coords(n, *r3.grid_geometry((-50.0, 50.0), n))
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    d = np.sqrt((X - centre[0]) ** 2 + (Y - centre[1]) ** 2 + (Z - centre[2]) ** 2)
    return (1.0 / (1.0 + np.exp((d - radius) / width))).astype(np.float32)


def _ensemble(n_draws, radius, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([_ball(radius + rng.normal(0.0, 2.0)) for _ in range(n_draws)])


@pytest.fixture(params=["pyvista", "mpl"])
def backend(request, monkeypatch):
    """Run a test with PyVista (if it renders off screen here) and with the fallback."""
    if request.param == "mpl":
        monkeypatch.setattr(r3, "_PV", False)
    elif r3.pyvista() is None:
        pytest.skip("PyVista cannot render off screen here")
    return request.param


def _inked(img):
    return float((np.asarray(img).min(axis=2) < 200).mean())


def test_volume_geometry():
    vol = _ball(15.0).astype(float)
    centre = r3.centroid_physical(vol, 0.5, ORIGIN, SPACING)
    assert np.allclose(centre, (4.0, -3.0, 2.0), atol=SPACING[0])
    lo, hi = r3.tumor_bounds([vol], 0.5, 0.0, ORIGIN, SPACING)
    assert np.all(lo <= centre - 10.0) and np.all(hi >= centre + 10.0)
    assert np.array_equal(r3.volume_from_flat(vol.ravel(), N3), vol)
    ens = np.stack([np.zeros_like(vol), vol])
    assert np.array_equal(r3.occupancy_volume(ens, 0.5), 0.5 * (vol > 0.5))
    fine = _ball(15.0, n=48)
    h = r3.grid_geometry((-50.0, 50.0), 48)[1][0]
    assert u3.equivalent_radius(fine, 0.5, h**3) == pytest.approx(15.0, rel=0.05)


def test_ensemble_summary_matches_the_full_ensemble():
    """Chunked occupancy, profile band and fine occupancy equal the one-shot ones."""
    n_draws, level = 9, 0.1
    fom = [_ball(14.0).astype(float), _ball(18.0).astype(float)]
    ens = np.stack([_ensemble(n_draws, 14.0, 1), _ensemble(n_draws, 18.0, 2)], axis=1)
    s = u3.EnsembleSummary(fom, level, ORIGIN, SPACING, n_draws)
    for c0 in range(0, n_draws, 4):
        s.add(ens[c0 : c0 + 4].reshape(-1, 2, N3**3))
    band = s.profile_band()
    for j in range(2):
        assert np.array_equal(s.occupancy()[j], r3.occupancy_volume(ens[:, j], level))
        op = s.radial[j]["op"]
        prof = (op @ ens[:, j].reshape(n_draws, -1).astype(np.float32).T).T
        assert np.array_equal(band[:, j], np.percentile(prof, [5.0, 95.0], axis=0))
    occ = s.occupancy()[-1]
    sl, _, _ = r3.cutaway_crop(fom[-1], fom[-1], occ, level, 0.05)
    fine = r3.upsample_occupancy(occ, sl, 2, level, s.last_draws())
    assert np.array_equal(fine, r3.upsample_occupancy(occ, sl, 2, level, ens[:, -1]))
    d = u3.case_panels(fom, fom, s, level, ORIGIN, SPACING)
    assert d["fom_slice"].shape == (2, N3, N3) and d["prof_hi"].shape == (2, 60)
    assert np.array_equal(d["r_true"], d["r_map"])
    assert np.all(d["lo"] < d["hi"])


def test_render_cutaway(backend):
    fom, rom = _ball(18.0), _ball(19.0)
    ens = _ensemble(12, 18.0)
    occ = r3.occupancy_volume(ens, 0.1)
    kw = dict(origin=ORIGIN, spacing=SPACING, window_size=(320, 260), trim=False)
    img = r3.render_cutaway(fom, rom, occ, ensemble=ens, **kw)
    assert img.shape == (260, 320, 3) and img.dtype == np.uint8
    assert _inked(img) > 0.05
    if backend == "pyvista":  # MAP interface (red) on the cut faces
        assert np.all(np.abs(img.astype(int) - (214, 39, 40)) < 60, axis=2).any()
    assert _inked(r3.render_cutaway(fom, rom, None, **kw)) > 0.05


def _content_span(img):
    ink = np.any(np.asarray(img) < 250, axis=2)
    ys, xs = np.where(ink)
    return float(xs.max() - xs.min()), float(ys.max() - ys.min())


def _close(img, rgb, tol):
    delta = np.abs(np.asarray(img).astype(int) - np.asarray(rgb, dtype=int))
    return np.all(delta <= tol, axis=2)


def test_cutaway_color_and_size_are_shared(backend):
    import matplotlib.pyplot as plt

    n = 24
    origin, spacing = r3.grid_geometry((-50.0, 50.0), n)
    centre = np.array([4.0, -3.0, 2.0])
    half = 40.0
    kw = dict(
        cut_centre=centre,
        view_centre=centre,
        view_half=half,
        window_size=(160, 160),
        origin=origin,
        spacing=spacing,
        upsample=1,
        shell_color="#A6CEE3",
    )
    high = (_ball(16.0, n=n) > 0.5).astype(float)
    low = np.where(_ball(16.0, n=n) > 0.5, 0.25, 0.0)
    img_high = r3.render_field_cutaway(high, clim=(0.0, 1.0), **kw)
    img_low = r3.render_field_cutaway(low, clim=(0.0, 1.0), **kw)
    black = np.array(plt.cm.Greys(1.0)[:3]) * 255.0
    gray = np.array(plt.cm.Greys(0.25)[:3]) * 255.0
    assert _close(img_high, black, 40).any()
    assert _close(img_low, gray, 40).any()
    assert _close(img_low, black, 25).mean() < 0.01
    narrow = np.where(_ball(16.0, n=n) > 0.1, 0.95, 0.0)
    img_narrow = r3.render_field_cutaway(narrow, clim=(0.0, 1.0), **kw)
    assert _close(img_narrow, black, 40).any()
    small = r3.render_field_cutaway(_ball(8.0, n=n), **kw)
    large = r3.render_field_cutaway(_ball(16.0, n=n), **kw)
    sw, sh = _content_span(small)
    lw, lh = _content_span(large)
    assert lw > 1.4 * sw and lh > 1.4 * sh


def test_render_field_cutaway(backend):
    fom, rom = _ball(18.0).astype(float), _ball(19.0).astype(float)
    centre, half = comparison3d.shared_view(fom, 0.1, ORIGIN, SPACING)
    for kw in (
        {},
        dict(scalars=np.abs(fom - rom), cmap="Reds", clim=(1e-4, 0.3), log_scale=True),
    ):
        img = r3.render_field_cutaway(
            fom,
            cut_centre=centre,
            view_half=half,
            window_size=(200, 200),
            origin=ORIGIN,
            spacing=SPACING,
            **kw,
        )
        assert img.shape == (200, 200, 3) and _inked(img) > 0.05


def test_dashed_lines_keep_the_duty_cycle():
    pv = r3.pyvista()
    if pv is None:
        pytest.skip("PyVista cannot render off screen here")
    a = np.linspace(0.0, 2.0 * np.pi, 401)
    circle = pv.lines_from_points(
        np.column_stack([10 * np.cos(a), 10 * np.sin(a), np.zeros_like(a)])
    )
    dashed = r3._dashed_lines(circle, period=2.0 * np.pi * 10.0 / 20.0)
    seg = np.asarray(dashed.points).reshape(-1, 2, 3)
    length = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1).sum()
    assert length == pytest.approx(0.62 * 2.0 * np.pi * 10.0, rel=0.02)


def test_trim_white_keeps_the_aspect_ratio():
    img = np.full((100, 200, 3), 255, np.uint8)
    img[40:50, 90:100] = 0
    out = r3._trim_white(img, pad=2)
    assert out.shape[0] < 100 and (out < 250).any()
    assert out.shape[0] / out.shape[1] == pytest.approx(0.5, abs=0.02)


def test_slice_times_follow_the_paper_rule(env_paths):
    from tumor_ldnet.figures import data

    for overrides in ([], ["figures.slice_idx=[]"]):
        cfg = load_config(CONFIGS / "fkpp3d.yaml", overrides=overrides)
        assert data.slice_time_indices(cfg).tolist() == [40, 56, 72, 89]


def test_3d_figures_from_synthetic_figure_data(env_paths, monkeypatch):
    """Figure-data writers and the 3D renderers on synthetic volumes (no model)."""
    from tumor_ldnet.figures import data, registry
    from tumor_ldnet.paths import figure_data_dir, figures_dir

    monkeypatch.setenv("TUMOR_LDNET_USETEX", "0")
    monkeypatch.setattr(r3, "_PV", False)  # the matplotlib fallback is enough here
    cfg = load_config(CONFIGS / "smoke" / "fkpp3d.yaml", overrides=[f"data.grid={N3}"])
    figure_data_dir(cfg).mkdir(parents=True)
    n_t, dt = cfg.data.n_times, 180.0 / (cfg.data.n_times - 1)
    rng = np.random.default_rng(0)
    fom = np.stack([[_ball(8.0 + t).ravel() for t in range(n_t)] for _ in range(3)])
    rom = fom + 0.01 * rng.standard_normal(fom.shape)
    nrmse = np.array([0.2, 0.1, 0.3])
    for tag, i in data._best_worst(nrmse):
        data._save_comparison_volume(cfg, tag, i, fom[i], rom[i], nrmse[i], dt)
    best = np.load(figure_data_dir(cfg) / "comparison_best_cutaway.npz")
    assert int(best["sample"]) == 1 and best["fom"].shape == (5, N3, N3, N3)
    assert best["times_days"].tolist() == [0, 45, 90, 135, 180]
    assert best["t_idx"].tolist() == [0, 6, 11, 16, 22]

    t_abs = data.slice_time_indices(cfg)
    for tag, spread in (("caseA", 1.0), ("caseB", 2.5)):
        radii = 14.0 + 2.0 * np.arange(len(t_abs))
        fom_v = [_ball(r).astype(float) for r in radii]
        s = u3.EnsembleSummary(fom_v, 0.1, ORIGIN, SPACING, 6)
        for _ in range(6):
            draw = [_ball(r + rng.normal(0.0, spread)).ravel() for r in radii]
            s.add(np.stack(draw)[None])
        rom_v = [_ball(r + 0.5).astype(float) for r in radii]
        data._save_uncertainty_3d(cfg, tag, t_abs, dt, [4, 8, 11], fom_v, rom_v, s)

    report = registry.render_figures(cfg, only=["comparison-cutaway", "uncertainty-3d"])
    assert all("written" in r for r in report.values())
    for name in (
        "comparison_best_cutaway.pdf",
        "comparison_worst_cutaway.pdf",
        "caseA_uncertainty_slices.pdf",
        "caseB_uncertainty_slices.pdf",
        "case_AB_cutaway.pdf",
        "uncertainty_slices.json",
        "comparison_cutaway.json",
    ):
        assert (figures_dir(cfg) / name).exists(), name
