"""Paper figure -> renderer and inputs.

Each entry names the files a renderer writes under ``figures/``, the
``figure-data`` steps (or run outputs) it reads and the dimensions it
applies to. ``tumor-ldnet figures`` renders every entry whose inputs exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..paths import figure_data_dir, target_dir


@dataclass(frozen=True)
class FigureSpec:
    name: str
    outputs: tuple[str, ...]
    render: Callable
    inputs: Callable  # cfg -> list[Path]
    dims: tuple[int, ...] = (2,)


def _data(*names):
    return lambda cfg: [figure_data_dir(cfg) / n for n in names]


def _case_runs(*files):
    return lambda cfg: [
        target_dir(cfg, t) / f for t in ("caseA", "caseB") for f in files
    ]


def _aggregate(name):
    def render(cfg):
        from . import aggregate

        return getattr(aggregate, name)(cfg)

    return render


def _module(mod):
    def render(cfg):
        import importlib

        return importlib.import_module(f"{__package__}.{mod}").render(cfg)

    return render


FIGURES = [
    FigureSpec(
        "comparison",
        ("comparison_best.pdf", "comparison_worst.pdf"),
        _aggregate("comparison_best_worst"),
        _data("comparison_best.npz", "comparison_worst.npz"),
    ),
    FigureSpec(
        "boxplot-forward",
        ("boxplot_mean.pdf",),
        _aggregate("boxplot_forward"),
        _data("forward_metrics_train.csv", "forward_metrics_test.csv"),
        dims=(2, 3),
    ),
    FigureSpec(
        "boxplot-inversion",
        ("boxplot_inversion_final.pdf",),
        _aggregate("boxplot_inversion"),
        _data("inversion_metrics.csv"),
        dims=(2, 3),
    ),
    FigureSpec(
        "encoder-corner",
        ("encoder_error_cornerplot_noise0.10.pdf",),
        _aggregate("encoder_corner"),
        _data("encoder_errors.npz"),
    ),
    FigureSpec(
        "marginals",
        ("case_grid.pdf", "case_joint_grid.pdf"),
        _module("marginals"),
        _case_runs("laplace.npz", "nuts/posterior.nc"),
        dims=(2, 3),
    ),
    FigureSpec(
        "forward-volume",
        ("case_AB_forward_cellularity.pdf",),
        _module("forward_volume"),
        _data("caseA_forward_volume.npz", "caseB_forward_volume.npz"),
        dims=(2, 3),
    ),
    FigureSpec(
        "uncertainty",
        ("caseA_uncertainty_propagation.pdf", "caseB_uncertainty_propagation.pdf"),
        _module("uncertainty2d"),
        _data("caseA_uncertainty.npz", "caseB_uncertainty.npz"),
    ),
    FigureSpec(
        "hmc-diagnostics",
        ("hmc_diagnostics/diagnostics_report.md",),
        _module("hmc_diagnostics"),
        _case_runs("nuts/posterior.nc"),
        dims=(2, 3),
    ),
    # 3D: cut-away and slice views (render3d needs the optional PyVista for the
    # paper look; without it a matplotlib rendering is used).
    FigureSpec(
        "comparison-cutaway",
        ("comparison_best_cutaway.pdf", "comparison_worst_cutaway.pdf"),
        _module("comparison3d"),
        _data("comparison_best_cutaway.npz", "comparison_worst_cutaway.npz"),
        dims=(3,),
    ),
    FigureSpec(
        "uncertainty-3d",
        (
            "caseA_uncertainty_slices.pdf",
            "caseB_uncertainty_slices.pdf",
            "case_AB_cutaway.pdf",
        ),
        _module("uncertainty3d"),
        _data(
            "caseA_uncertainty_slices.npz",
            "caseB_uncertainty_slices.npz",
            "caseA_cutaway.npz",
            "caseB_cutaway.npz",
        ),
        dims=(3,),
    ),
    FigureSpec(
        "encoder-corner",
        ("encoder_error_cornerplot_noise0.10.pdf",),
        _aggregate("encoder_corner"),
        _data("encoder_errors.npz"),
        dims=(3,),
    ),
]


def figures_for(cfg) -> list[FigureSpec]:
    return [f for f in FIGURES if cfg.problem.spatial_dim in f.dims]


def missing_inputs(cfg, spec: FigureSpec) -> list[Path]:
    return [p for p in spec.inputs(cfg) if not Path(p).exists()]


def _rel(cfg, path) -> str:
    """Path relative to the run directory (no local paths in the run metadata)."""
    try:
        return Path(path).relative_to(cfg.runs_dir).as_posix()
    except ValueError:
        return Path(path).name


def render_figures(cfg, only=None) -> dict:
    """Render the requested figures (all by default); returns {name: paths or missing inputs}."""
    from . import style

    style.apply()
    specs = figures_for(cfg)
    if only:
        unknown = set(only) - {f.name for f in specs}
        if unknown:
            raise SystemExit(f"unknown figure(s) for this case: {sorted(unknown)}")
        specs = [f for f in specs if f.name in only]
    report = {}
    for spec in specs:
        missing = missing_inputs(cfg, spec)
        if missing:
            report[spec.name] = {"skipped": [_rel(cfg, p) for p in missing]}
            print(
                f"figures: {spec.name} skipped (missing {len(missing)} input(s), e.g. {missing[0]})",
                flush=True,
            )
            continue
        print(f"figures: {spec.name}", flush=True)
        report[spec.name] = {"written": [_rel(cfg, p) for p in spec.render(cfg)]}
    return report
