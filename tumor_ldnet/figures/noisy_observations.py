"""Shared figure: clean FOM snapshot vs one noisy observation.

Two test simulations per case (FKPP 2D, phase-field, FKPP 3D mid-plane
slice), columns the clean field and ``sigma = 0.1``. The phase-field samples
are branched tumours; the FKPP samples are chosen so the 2D discs and the 3D
ellipses do not look like the same picture. The noise is the inversion's:
i.i.d. Gaussian with standard deviation sigma on the normalized field in
[-1, 1], seed ``noise_seed_offset + sample``; the field is then shown in its
physical range [0, 1].

The sample is read from the full FOM when the raw files are present, else
from the processed test split, else from ``<runs>/demo/sample.npz``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..data import add_observation_noise, denormalize_output, problem_dicts
from ..paths import demo_dir, shared_dir
from . import style
from .style import LABEL_PT, LINEWIDTH_IN, TICK_PT, TITLE_PT

NOISE_LEVELS = (0.1,)
# Test-split indices. Phase-field 43 and 2 are branched at the displayed
# time (a four-lobe cross and a smaller star). FKPP 2D 15 is a diffuse disc
# and 10 a compact one; FKPP 3D 10 and 39 are ellipses of opposite orientation.
SAMPLES = {
    "fkpp2d": (15, 10),
    "phasefield2d": (43, 2),
    "fkpp3d": (10, 39),
}
TIME_INDEX = {"fkpp2d": 70, "phasefield2d": 70, "fkpp3d": 70}
THRESHOLD = 0.1  # detectability threshold: sets the crop around the tumor
VIEW_PAD = 1.0  # crop half-width = (1 + VIEW_PAD) * tumor half-extent
DISPLAY_MIN = 256  # cubic upsample below this, so a coarse FOM is not a mosaic
LABELS = {
    "fkpp2d": "FKPP 2D",
    "phasefield2d": "Phase-field",
    "fkpp3d": r"FKPP 3D\\(mid-plane)",
}


def case_sample(cfg) -> dict:
    """The Case A test sample (processed split if present, else the demo file)."""
    from ..data.processed import load_sample, load_split, processed_dir

    sample = cfg.inversion.cases.sample
    if (processed_dir(cfg, cfg.infer_grid) / "metadata.json").exists():
        return load_split(cfg, "test", grid=cfg.infer_grid, samples=[sample])
    path = demo_dir(cfg) / "sample.npz"
    if not path.exists():
        raise FileNotFoundError(f"{cfg.case}: neither processed data nor {path}")
    return load_sample(path)


def _grid_image(points, values):
    """Regular-grid image from scattered grid points (2D, or 3D)."""
    axes = [np.unique(points[:, i]) for i in range(points.shape[1])]
    idx = [np.searchsorted(a, points[:, i]) for i, a in enumerate(axes)]
    img = np.full([a.size for a in axes], np.nan)
    img[tuple(idx)] = values
    return axes, img  # img indexed [ix, iy(, iz)]


def _full_fom(cfg, sample):
    """Physical full-resolution field ``(n_times, N)`` and normalized nodes, or None."""
    from ..metrics.tumor_volume import FOMMesh

    try:
        return FOMMesh(cfg).load("test", sample)
    except (FileNotFoundError, OSError, ValueError):
        return None


def case_fields(cfg, sample, t_idx):
    """Physical points, {sigma: field at ``t_idx``}, day, length scale.

    The field is the full FOM when the raw files are present. Noise is i.i.d.
    Gaussian of standard deviation ``sigma`` on the field normalized to
    ``[-1, 1]``, with seed ``noise_seed_offset + sample``.
    """
    from ..data.normalization import analyze_normalization, normalize_forward
    from ..data.processed import load_split, processed_dir

    dicts = problem_dicts(cfg.problem)
    sample = int(sample)
    t_idx = int(t_idx)
    seed = cfg.inversion.noise_seed_offset + sample
    full = _full_fom(cfg, sample)
    if full is not None:
        values, pts = full
        shaped = np.asarray(values, dtype=float)[None, :, :, None]
        norm = analyze_normalization(*dicts)
        normed = np.asarray(
            normalize_forward(
                shaped, norm["out_fields_min"], norm["out_fields_max"], axis=3
            )
        )
        out = {0.0: shaped[0, t_idx, :, 0]}
        for sigma in NOISE_LEVELS:
            rng = np.random.RandomState(seed)
            noisy = normed + rng.normal(0.0, sigma, normed.shape)
            out[sigma] = np.asarray(denormalize_output(noisy, *dicts))[0, t_idx, :, 0]
    else:
        if (processed_dir(cfg, cfg.infer_grid) / "metadata.json").exists():
            ds = load_split(cfg, "test", grid=cfg.infer_grid, samples=[sample])
        else:
            ds = case_sample(cfg)
        fields = {0.0: ds}
        for sigma in NOISE_LEVELS:
            fields[sigma] = add_observation_noise(ds, sigma, seed)
        out = {
            s: np.asarray(denormalize_output(np.asarray(f["out_fields"]), *dicts))[
                0, t_idx, :, 0
            ]
            for s, f in fields.items()
        }
        pts = np.asarray(ds["points_full"])[0, 0]
    lo, hi = (
        np.full(cfg.problem.spatial_dim, v, dtype=float) for v in cfg.problem.domain
    )
    if pts.min() >= -1.0 - 1e-9 and pts.max() <= 1.0 + 1e-9:
        pts = lo + (pts + 1.0) * (hi - lo) / 2.0  # physical coordinates
    dt = (
        cfg.data.dt
        if cfg.data.dt is not None
        else cfg.problem.time_constant / (cfg.data.n_times - 1)
    )
    return pts, out, t_idx * dt, cfg.figures.length_to_mm


def _panels(pts, fields):
    axes, clean = _grid_image(pts, fields[0.0])
    if clean.ndim == 3:  # mid-plane slice through the tumor centroid (third axis)
        kz = int(round(np.mean(np.nonzero(clean > THRESHOLD)[2])))
        imgs = {s: _grid_image(pts, v)[1][:, :, kz] for s, v in fields.items()}
        axes = axes[:2]
    else:
        imgs = {s: _grid_image(pts, v)[1] for s, v in fields.items()}
    ix, iy = np.nonzero(imgs[0.0] > THRESHOLD)
    cx, cy = axes[0][ix].mean(), axes[1][iy].mean()
    half = 0.5 * max(np.ptp(axes[0][ix]), np.ptp(axes[1][iy]))
    half = max(half, 2.0 * (axes[0][1] - axes[0][0])) * (1.0 + VIEW_PAD)
    axes, imgs = _upsample_display(axes, imgs)
    return axes, imgs, (cx - half, cx + half, cy - half, cy + half)


def _upsample_display(axes, imgs):
    """Cubic refinement when the FOM is coarser than ``DISPLAY_MIN`` on a side."""
    n = min(imgs[0.0].shape)
    if n >= DISPLAY_MIN:
        return axes, imgs
    from scipy.ndimage import zoom

    factor = int(np.ceil(DISPLAY_MIN / n))
    fine_axes = [np.linspace(a[0], a[-1], a.size * factor) for a in axes]
    fine = {}
    for sigma, img in imgs.items():
        filled = np.nan_to_num(img, nan=0.0)
        fine[sigma] = zoom(filled, factor, order=3)
    return fine_axes, fine


def _rows(cfgs):
    """``(cfg, sample, time index)`` in figure order: two simulations per case."""
    rows = []
    for cfg in cfgs:
        samples = SAMPLES.get(cfg.case, (cfg.inversion.cases.sample,))
        t_idx = TIME_INDEX.get(cfg.case, int(cfg.inversion.cases.A[0]))
        rows.extend((cfg, int(sample), t_idx) for sample in samples)
    return rows


def render(cfgs, out_dir=None) -> list[Path]:
    """``noisy_observations.pdf`` over the cases ``cfgs`` (two rows each)."""
    out_dir = Path(out_dir) if out_dir is not None else shared_dir(cfgs[0]) / "figures"
    rows = _rows(cfgs)
    n_cols = 1 + len(NOISE_LEVELS)
    rc = {**style.rcparams(), "savefig.bbox": None, "savefig.pad_inches": 0.0}
    with plt.rc_context(rc):
        fig, axs = plt.subplots(
            len(rows),
            n_cols,
            figsize=(LINEWIDTH_IN, 1.02 * len(rows) + 0.28),
            layout="constrained",
            squeeze=False,
        )
        im = None
        for r, (cfg, sample, t_idx) in enumerate(rows):
            pts, fields, day, to_mm = case_fields(cfg, sample, t_idx)
            axes, imgs, box = _panels(pts, fields)
            for c, sigma in enumerate((0.0, *NOISE_LEVELS)):
                ax = axs[r, c]
                im = ax.pcolormesh(
                    axes[0] * to_mm,
                    axes[1] * to_mm,
                    imgs[sigma].T,
                    cmap="Greys",
                    vmin=0.0,
                    vmax=1.0,
                    shading="nearest",
                    rasterized=True,
                )
                ax.set_xlim(box[0] * to_mm, box[1] * to_mm)
                ax.set_ylim(box[2] * to_mm, box[3] * to_mm)
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color("0.7")
                    spine.set_linewidth(0.8)
                if r == 0:
                    ax.set_title(
                        "Clean FOM" if sigma == 0.0 else rf"$\sigma = {sigma:g}$",
                        fontsize=TITLE_PT,
                        pad=4,
                    )
            label = LABELS.get(cfg.case, cfg.case)
            if style.usetex():
                ylabel = rf"\shortstack{{{label}\\$t = {day:.0f}\,\mathrm{{d}}$}}"
            else:
                ylabel = f"{label.replace(chr(92) * 2, ' ')}\n$t = {day:.0f}\\,\\mathrm{{d}}$"
            axs[r, 0].set_ylabel(ylabel, fontsize=LABEL_PT)
        cbar = fig.colorbar(im, ax=axs[:, -1].tolist(), fraction=0.05, pad=0.02)
        cbar.set_label(r"$y$", fontsize=LABEL_PT)
        cbar.ax.tick_params(labelsize=TICK_PT)
        path = style.save(fig, out_dir / "noisy_observations.pdf")
        plt.close(fig)
    return [path]
