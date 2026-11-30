"""Output-directory conventions under ``paths.runs`` (see README)."""

from __future__ import annotations

from pathlib import Path


def ldnet_dir(cfg) -> Path:
    return cfg.runs_dir / "ldnet"


def encoder_dir(cfg) -> Path:
    return cfg.runs_dir / "encoder"


def omega_tag(omega: float) -> str:
    return f"omega{omega:g}"


def omega_dir(cfg, omega: float | None = None) -> Path:
    return cfg.runs_dir / omega_tag(cfg.inversion.tempering if omega is None else omega)


def target_dir(cfg, target: str, omega: float | None = None) -> Path:
    """``aggregate`` -> omega<w>/map/aggregate; ``caseA``/``caseB``/``demo`` -> omega<w>/<target>."""
    if target == "aggregate":
        return omega_dir(cfg, omega) / "map" / "aggregate"
    return omega_dir(cfg, omega) / target


def demo_dir(cfg) -> Path:
    """One test sample shipped with the released results (``demo`` target)."""
    return cfg.runs_dir / "demo"


def calibration_dir(cfg) -> Path:
    return cfg.runs_dir / "calibration"


def figure_data_dir(cfg) -> Path:
    return cfg.runs_dir / "figure_data"


def figures_dir(cfg) -> Path:
    return cfg.runs_dir / "figures"


def shared_dir(cfg) -> Path:
    return cfg.runs_dir.parent / "shared"
