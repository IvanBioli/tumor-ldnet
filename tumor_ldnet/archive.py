"""Released results: the minimal per-case bundle, and conversion of the
original artefacts to the run layout.

``build_bundle`` copies what the figures and the demo inversion need from a
run directory into ``<out>/<case>/`` (same layout, so pointing
``TUMOR_LDNET_RUNS`` at ``<out>`` is enough):

    ldnet/, encoder/                trained models and error statistics
    omega<w>/map/aggregate/, omega<w>/case{A,B}/   inference results at the selected omega
    calibration/{design,coverage,volume_error,selection}.json, report.md
    figure_data/                    everything the figures show
    demo/sample.npz                 one test sample (the case-study sample)
    config.yaml, SHA256SUMS


The paper results were produced by the original scripts, which wrote
pickles (LDNet and encoder parameters, error statistics, MAP tables,
Laplace results) and ArviZ NetCDF traces. ``convert_legacy`` rewrites them
into the layout of ``paths.runs`` (see README), so that ``figure-data``,
``figures`` and the inference stages can read them:

    ldnet/{params.npz, ldnet.json, errorstats.json}
    encoder/{params.npz, standardization.npz, encoder.json, error_stats.npz}
    omega<w>/map/aggregate/map_results.csv
    omega<w>/case{A,B}/{map_results.csv, laplace.npz, laplace.json, nuts/posterior.nc}

The pickles are trusted inputs (they were written by the original code).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .io import RunMeta, load_pickle, write_json
from .paths import (
    calibration_dir,
    demo_dir,
    encoder_dir,
    figure_data_dir,
    ldnet_dir,
    target_dir,
)

BUNDLE_LDNET = ("params.npz", "ldnet.json", "errorstats.json", "train_log.csv")
BUNDLE_CALIBRATION = (
    "design.json",
    "coverage.json",
    "volume_error.json",
    "selection.json",
    "report.md",
)


def _map_table(pkl, obs, omega) -> pd.DataFrame:
    df = load_pickle(pkl)
    df = df.drop(
        columns=[
            c for c in ("inversion_type", "num_time_points", "loss_exact") if c in df
        ]
    )
    df["obs_time_idxs"] = "-".join(str(int(t)) for t in obs)
    df["tempering"] = float(omega)
    return df


def convert_legacy(cfg, legacy: dict, omega: float | None = None) -> dict:
    """Write the legacy artefacts listed in ``legacy`` into ``cfg.runs_dir``.

    Keys of ``legacy`` (paths; any may be missing): ``ldnet_params``,
    ``ldnet_config``, ``errorstats``, ``encoder_params``, ``aggregate``
    (``inversion_results.pkl`` of the aggregate MAPs) and, for ``caseA`` /
    ``caseB``, a dict with ``map`` (``inversion_results.pkl``), ``laplace``
    (``laplace_results.pkl``) and ``nuts`` (``mcmc_results.nc``).
    Returns {item: written path}.
    """
    from . import set_precision
    from .models import LDNet
    from .models.encoder import EncoderModel

    set_precision(cfg.precision)
    omega = cfg.inversion.tempering if omega is None else omega
    written = {}
    if "ldnet_params" in legacy:
        # same time step as the training path (3D has no data.dt)
        dt = (
            cfg.data.dt
            if cfg.data.dt is not None
            else cfg.problem.time_constant / (cfg.data.n_times - 1)
        )
        model = LDNet.from_legacy(
            legacy["ldnet_params"], legacy["ldnet_config"], dt, cfg.precision
        )
        ldnet_dir(cfg).mkdir(parents=True, exist_ok=True)
        model.save(ldnet_dir(cfg))
        written["ldnet"] = ldnet_dir(cfg)
    if "errorstats" in legacy:
        stats = load_pickle(legacy["errorstats"])
        payload = {
            "iid_interface_model": stats["iid_interface_model"],
            "source": "converted",
        }
        payload.update({k: v for k, v in stats.items() if k.startswith("nrmse_")})
        write_json(ldnet_dir(cfg) / "errorstats.json", payload)
        written["errorstats"] = ldnet_dir(cfg) / "errorstats.json"
    if "encoder_params" in legacy:
        enc = EncoderModel.from_legacy(
            cfg.encoder.arch,
            cfg.ldnet.latent_dim,
            cfg.infer_grid,
            legacy["encoder_params"],
        )
        encoder_dir(cfg).mkdir(parents=True, exist_ok=True)
        enc.save(encoder_dir(cfg))
        written["encoder"] = encoder_dir(cfg)
    if "aggregate" in legacy:
        out = target_dir(cfg, "aggregate", omega)
        out.mkdir(parents=True, exist_ok=True)
        _map_table(legacy["aggregate"], cfg.inversion.aggregate.obs_idx, omega).to_csv(
            out / "map_results.csv", index=False
        )
        written["aggregate"] = out / "map_results.csv"
    for tag, obs in (
        ("caseA", cfg.inversion.cases.A),
        ("caseB", cfg.inversion.cases.B),
    ):
        files = legacy.get(tag)
        if not files:
            continue
        out = target_dir(cfg, tag, omega)
        (out / "nuts").mkdir(parents=True, exist_ok=True)
        if "map" in files:
            _map_table(files["map"], obs, omega).to_csv(
                out / "map_results.csv", index=False
            )
        if "laplace" in files:
            lap = load_pickle(files["laplace"])
            np.savez(
                out / "laplace.npz",
                **{
                    k: np.asarray(v)
                    for k, v in lap.items()
                    if isinstance(v, np.ndarray)
                },
            )
            write_json(
                out / "laplace.json",
                {
                    k: (list(v) if isinstance(v, (list, tuple)) else v)
                    for k, v in lap.items()
                    if not isinstance(v, np.ndarray)
                },
            )
        if "nuts" in files:
            shutil.copyfile(files["nuts"], out / "nuts" / "posterior.nc")
        written[tag] = out
    return written


def legacy_layout(ldnet_root, entries: dict) -> dict:
    """Paths of the original artefacts from the directory names of one case.

    ``entries``: ``ldnet_params``, ``ldnet_config``, ``errorstats``,
    ``encoder_dir``, ``inversion_dir``, ``aggregate``, ``cases``,
    ``mcmc_leaf`` (names relative to ``ldnet_root`` and to each other, as the
    original scripts laid them out).
    """
    root = Path(ldnet_root)
    enc = root / entries["encoder_dir"]
    inv = enc / entries["inversion_dir"]
    out = {
        "ldnet_params": root / entries["ldnet_params"],
        "ldnet_config": root / entries["ldnet_config"],
        "errorstats": root / entries["errorstats"],
        "encoder_params": enc / "encoder_params.pkl",
    }
    if entries.get("aggregate"):
        out["aggregate"] = inv / entries["aggregate"] / "inversion_results.pkl"
    if entries.get("cases"):
        for tag in ("caseA", "caseB"):
            case = inv / entries["cases"] / tag
            out[tag] = {
                "map": case / "inversion_results.pkl",
                "laplace": case / entries["mcmc_leaf"] / "laplace_results.pkl",
                "nuts": case / entries["mcmc_leaf"] / "mcmc_results.nc",
            }
    return out


def _sha256(path, chunk=1 << 20) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)


def bundle_items(src, dst, omega: float) -> tuple[list, list]:
    """``(required, optional)`` lists of ``(source, destination)`` paths of a
    bundle; ``src`` and ``dst`` need ``runs_dir`` (and ``inversion``)."""
    required = [
        (encoder_dir(src), encoder_dir(dst)),
        (target_dir(src, "caseA", omega), target_dir(dst, "caseA", omega)),
        (target_dir(src, "caseB", omega), target_dir(dst, "caseB", omega)),
        (target_dir(src, "aggregate", omega), target_dir(dst, "aggregate", omega)),
        (figure_data_dir(src), figure_data_dir(dst)),
    ]
    required += [(ldnet_dir(src) / f, ldnet_dir(dst) / f) for f in BUNDLE_LDNET[:3]]
    optional = [(ldnet_dir(src) / BUNDLE_LDNET[3], ldnet_dir(dst) / BUNDLE_LDNET[3])]
    optional += [
        (calibration_dir(src) / f, calibration_dir(dst) / f) for f in BUNDLE_CALIBRATION
    ]
    return required, optional


def build_bundle(cfg, out, omega: float | None = None) -> Path:
    """Minimal per-case bundle of the results in ``cfg.runs_dir`` under ``out/<case>``.

    Needs the processed test split for the demo sample. Missing optional
    items (e.g. calibration when it was not run) are reported, not fatal;
    the models, the case results and the figure data are required.
    """
    from .data.processed import load_split, save_sample

    omega = cfg.inversion.tempering if omega is None else omega
    out = Path(out)
    root = out / cfg.case
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty")

    class _Target:  # the bundle as a run directory, for the path helpers
        runs_dir = root
        inversion = cfg.inversion

    dst = _Target()
    required, optional = bundle_items(cfg, dst, omega)
    missing = [str(s) for s, _ in required if not s.exists()]
    if missing:
        raise FileNotFoundError("bundle: missing results:\n  " + "\n  ".join(missing))
    for src, d in required:
        _copy(src, d)
    for src, d in optional:
        if src.exists():
            _copy(src, d)
        else:
            print(f"bundle: skipping {src} (not found)")
    sample = cfg.inversion.cases.sample
    ds = load_split(cfg, "test", grid=cfg.infer_grid, samples=[sample])
    save_sample(
        demo_dir(dst) / "sample.npz",
        ds,
        {"split": "test", "sample_idx": sample, "grid": cfg.infer_grid},
    )
    import yaml

    from .config import Paths

    d = {
        "case": cfg.case,
        "precision": cfg.precision,
        "paths": {"data": Paths.data, "runs": Paths.runs},
    }
    d.update({k: v for k, v in cfg.to_dict(paths=False).items() if k not in d})
    with open(root / "config.yaml", "w") as f:
        yaml.safe_dump(d, f, sort_keys=False)
    RunMeta("bundle", cfg, omega=omega, source="run directory").write(
        root, filename="run_meta_bundle.json"
    )
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    with open(root / "SHA256SUMS", "w") as f:
        for path in files:
            f.write(f"{_sha256(path)}  {path.relative_to(root).as_posix()}\n")
    print(f"bundle: {len(files)} files in {root}")
    return root


def verify_bundle(root) -> list[str]:
    """Paths whose checksum does not match ``SHA256SUMS`` (empty if all match)."""
    root = Path(root)
    bad = []
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, rel = line.split("  ", 1)
        if not (root / rel).exists() or _sha256(root / rel) != digest:
            bad.append(rel)
    return bad
