"""Pipeline stages exposed on the command line (see ``tumor_ldnet.cli``)."""

from __future__ import annotations

from .cli import stage
from .io import RunMeta


@stage("prepare-data", "raw FOM .h5 files -> processed datasets")
def prepare_data_stage(cfg, args):
    from .data.prepare import prepare_data
    from .data.processed import processed_dir

    meta = RunMeta("prepare-data", cfg)
    splits = args.splits or ("train", "valid", "test")
    prepare_data(cfg, splits=splits, limit=args.limit)
    meta.write(processed_dir(cfg).parent, splits=list(splits))


def _prepare_args(p):
    p.add_argument(
        "--splits", nargs="+", choices=["train", "valid", "test"], default=None
    )
    p.add_argument(
        "--limit", type=int, default=None, help="only the first N simulations per split"
    )


prepare_data_stage.add_args = _prepare_args


def _limit_arg(p):
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="use only the first N samples of each split (testing)",
    )


@stage("train-ldnet", "train the LDNet on the processed training split")
def train_ldnet_stage(cfg, args):
    from .training.stages import train_ldnet

    train_ldnet(cfg, limit=args.limit)


train_ldnet_stage.add_args = _limit_arg


@stage(
    "postprocess-ldnet",
    "test NRMSE, error-model fit (validation) and latent trajectories",
)
def postprocess_ldnet_stage(cfg, args):
    from .training.stages import postprocess_ldnet

    postprocess_ldnet(cfg, limit=args.limit)


postprocess_ldnet_stage.add_args = _limit_arg


@stage("train-encoder", "train the encoder and compute its error statistics")
def train_encoder_stage(cfg, args):
    from .training.stages import train_encoder

    train_encoder(cfg, limit=args.limit)


train_encoder_stage.add_args = _limit_arg


def _target_args(choices):
    def add(p):
        p.add_argument("--target", required=True, choices=choices)
        p.add_argument(
            "--omega",
            type=float,
            default=None,
            help="tempering (default: inversion.tempering)",
        )
        p.add_argument(
            "--samples",
            type=int,
            nargs="+",
            default=None,
            help="test samples (aggregate only)",
        )

    return add


@stage("map", "MAP estimates (aggregate test set or case study)")
def map_stage(cfg, args):
    from .inference.stages import run_map

    run_map(cfg, args.target, omega=args.omega, samples=args.samples)


map_stage.add_args = _target_args(["aggregate", "caseA", "caseB", "demo"])


@stage("laplace", "Laplace approximation at the MAP of a case study")
def laplace_stage(cfg, args):
    from .inference.stages import run_laplace

    run_laplace(cfg, args.target, omega=args.omega)


laplace_stage.add_args = _target_args(["caseA", "caseB", "demo"])


@stage("nuts", "NUTS posterior sampling for a case study")
def nuts_stage(cfg, args):
    from .inference.stages import run_nuts_stage

    run_nuts_stage(cfg, args.target, omega=args.omega)


nuts_stage.add_args = _target_args(["caseA", "caseB"])


@stage("calibrate", "omega calibration: design, fit, coverage, volume-error, select")
def calibrate_stage(cfg, args):
    from .calibration import coverage, fits, select, volume_error

    meta = RunMeta("calibrate", cfg, step=args.step, omega=args.omega)
    if args.step == "design":
        fits.write_design(cfg)
    elif args.step == "fit":
        if args.omega is None:
            raise SystemExit("calibrate fit needs --omega")
        i, n = (int(x) for x in args.shard.split("/"))
        fits.run_fits(cfg, args.omega, shard=(i, n))
    elif args.step == "coverage":
        coverage.run_coverage(cfg)
    elif args.step == "volume-error":
        volume_error.run_volume_error(
            cfg, omegas=None if args.omega is None else [args.omega]
        )
    elif args.step == "select":
        select.run_select(cfg)
    from .paths import calibration_dir

    meta.write(calibration_dir(cfg), filename=f"run_meta_{args.step}.json")


def _calibrate_args(p):
    p.add_argument(
        "step", choices=["design", "fit", "coverage", "volume-error", "select"]
    )
    p.add_argument("--omega", type=float, default=None)
    p.add_argument(
        "--shard",
        default="0/1",
        help="i/n: process every n-th configuration starting at i",
    )


calibrate_stage.add_args = _calibrate_args


@stage("figure-data", "compute the data the figures show (metrics, propagated draws)")
def figure_data_stage(cfg, args):
    from .figures.data import run_figure_data
    from .paths import figure_data_dir

    meta = RunMeta("figure-data", cfg, only=args.only)
    run_figure_data(cfg, only=args.only, limit=args.limit)
    meta.write(figure_data_dir(cfg))


def _figure_data_args(p):
    p.add_argument(
        "--only",
        nargs="+",
        choices=["forward", "inversion", "encoder", "forward_volume", "uncertainty"],
        default=None,
    )
    _limit_arg(p)


figure_data_stage.add_args = _figure_data_args


@stage("figures", "render the paper figures from figure data and case results")
def figures_stage(cfg, args):
    from .figures.registry import render_figures
    from .paths import figures_dir

    meta = RunMeta("figures", cfg, only=args.only)
    report = render_figures(cfg, only=args.only)
    meta.write(figures_dir(cfg), filename="run_meta_figures.json", figures=report)
    if args.only and any("skipped" in r for r in report.values()):
        raise SystemExit(
            "some requested figures could not be rendered (missing inputs)"
        )


def _figures_args(p):
    p.add_argument("--only", nargs="+", default=None, help="figure names (see README)")


figures_stage.add_args = _figures_args


@stage(
    "bundle",
    "minimal per-case bundle: models, inference results, figure data, demo sample",
)
def bundle_stage(cfg, args):
    from .archive import build_bundle

    build_bundle(cfg, args.out, omega=args.omega)


def _bundle_args(p):
    p.add_argument(
        "--out", required=True, help="output directory (the bundle goes in OUT/<case>)"
    )
    p.add_argument(
        "--omega",
        type=float,
        default=None,
        help="tempering (default: inversion.tempering)",
    )


bundle_stage.add_args = _bundle_args


def _case_configs(cfg, args):
    """The ``-c`` configuration followed by the ``--cases`` ones (same overlays and overrides)."""
    from .config import load_config

    return [cfg] + [
        load_config(p, overlays=args.overlay, overrides=args.overrides)
        for p in args.cases
    ]


def _cases_args(p):
    p.add_argument(
        "--cases",
        nargs="*",
        default=[],
        metavar="CONFIG",
        help="configurations of the other cases, in table/figure order after -c",
    )


@stage("tables", "LaTeX tables of the accuracy boxplot statistics over the cases")
def tables_stage(cfg, args):
    from .figures.tables import write_tables
    from .paths import shared_dir

    cfgs = _case_configs(cfg, args)
    out = shared_dir(cfg) / "tables"
    write_tables(cfgs, out)
    RunMeta("tables", cfg, cases=[c.case for c in cfgs]).write(
        out, filename="run_meta_tables.json"
    )


tables_stage.add_args = _cases_args


@stage("shared-figures", "figures over the cases (noisy observations)")
def shared_figures_stage(cfg, args):
    from .figures import noisy_observations, style
    from .paths import shared_dir

    style.apply()
    cfgs = _case_configs(cfg, args)
    out = shared_dir(cfg) / "figures"
    noisy_observations.render(cfgs, out)
    RunMeta("shared-figures", cfg, cases=[c.case for c in cfgs]).write(
        out, filename="run_meta_shared.json"
    )


shared_figures_stage.add_args = _cases_args
