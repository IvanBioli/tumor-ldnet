"""Command-line interface: ``tumor-ldnet <stage> -c configs/<case>.yaml``.

Every stage reads one case configuration (plus optional overlays and
``--set key=value`` overrides) and writes into ``paths.runs`` /
``paths.data``. Run ``tumor-ldnet <stage> --help`` for the options of a stage.
"""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import dump_config, load_config

STAGES: dict[str, tuple[str, callable]] = {}


def stage(name: str, help: str):
    """Register a stage: ``fn(cfg, args)`` plus an optional ``add_args``."""

    def deco(fn):
        STAGES[name] = (help, fn)
        return fn

    return deco


def _add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", required=True, help="case configuration (YAML)")
    p.add_argument(
        "--overlay",
        action="append",
        default=[],
        help="YAML file merged over the configuration (repeatable), e.g. paths",
    )
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override one setting, e.g. --set inversion.tempering=0.2",
    )


def load(args):
    from . import set_precision

    cfg = load_config(args.config, overlays=args.overlay, overrides=args.overrides)
    set_precision(cfg.precision)
    return cfg


@stage("show-config", "print the resolved configuration")
def _show_config(cfg, args):
    import yaml

    print(yaml.safe_dump(cfg.to_dict(), sort_keys=False), end="")
    print(f"# config hash: {cfg.hash()}")


def build_parser() -> argparse.ArgumentParser:
    from . import stages  # noqa: F401  (registers the pipeline stages)

    parser = argparse.ArgumentParser(
        prog="tumor-ldnet",
        description="LDNet surrogate, encoder, inversion and calibration pipeline.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="stage", metavar="<stage>")
    for name, (help_, fn) in STAGES.items():
        p = sub.add_parser(name, help=help_, description=help_)
        _add_config_args(p)
        add = getattr(fn, "add_args", None)
        if add is not None:
            add(p)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.stage is None:
        parser.print_help()
        return 1
    _, fn = STAGES[args.stage]
    cfg = load(args)
    fn(cfg, args)
    return 0


__all__ = ["main", "stage", "dump_config"]

if __name__ == "__main__":
    sys.exit(main())
