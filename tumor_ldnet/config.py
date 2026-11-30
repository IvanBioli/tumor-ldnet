"""Experiment configuration: YAML files validated into dataclasses.

A configuration describes one test case end to end (data, LDNet, encoder,
inversion, calibration, figures). It is loaded with :func:`load_config`,
which

1. reads the YAML file,
2. merges optional overlay files (e.g. machine-specific ``paths``),
3. applies ``--set section.key=value`` overrides (values parsed as YAML),
4. validates the result against the dataclasses below (unknown keys and
   wrong types are errors), and
5. expands ``${ENV_VAR}`` and ``{case}`` in the ``paths`` section.

Every stage writes the resolved configuration next to its outputs, so a run
can always be traced back to the exact settings it used.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import yaml

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #


@dataclass
class Paths:
    data: str = "${TUMOR_LDNET_DATA}/{case}"
    runs: str = "${TUMOR_LDNET_RUNS}/{case}"
    fom: Optional[str] = None  # raw FOM files (default: <data>/fom)


@dataclass
class Range:
    min: float
    max: float
    log: bool = False


@dataclass
class OutputField:
    name: str
    min: float = 0.0
    max: float = 1.0


@dataclass
class Problem:
    family: str  # raw FOM format: "fkpp" or "phasefield"
    spatial_dim: int
    domain: list[float]  # [min, max] of every space axis (physical units)
    time_constant: float  # t_base used to normalize time
    params: dict[str, Range]  # physical parameters inferred (ordered)
    init_params: dict[str, Range]  # initial-condition descriptors (ordered)
    output: OutputField


@dataclass
class Split:
    train: list[int]  # [first, last) file index in the sorted raw file list
    valid: list[int]
    test: list[int]


@dataclass
class Data:
    raw_glob: str  # file pattern of the raw FOM files under <data>/fom
    split: Split
    source_n: int  # nodes per axis of the raw FOM grid
    grid: int  # nodes per axis of the LDNet training grid
    infer_grid: Optional[int] = None  # grid of encoder/inversion (default: grid)
    n_times: int = 90
    time_stride: int = 1  # stride on the raw snapshots (fkpp2d, phasefield2d)
    dt: Optional[float] = None  # LDNet time step [same units as time_constant]
    raw_time_max: Optional[float] = None  # time span assumed for raw snapshots
    interpolate_time: bool = False  # linear interpolation to n_times (fkpp3d)
    axis_order: str = "xyz"  # "legacy_zyx": 3D raw arrays are [iz, iy, ix]
    batch_size: int = 5  # samples per forward/gradient chunk


@dataclass
class DynNet:
    hidden: int
    layers: int


@dataclass
class RecNet:
    hidden: int
    layers: int
    tanh_output: bool = True
    tanh_scale: float = 1.0
    fourier_freqs: int = 0
    fourier_include_input: bool = True


@dataclass
class Loss:
    kind: str = "mse"  # "mse" or "interface"
    fg_beta: float = 0.5
    delta: float = 0.3
    gamma: float = 1.0


@dataclass
class Phase:
    kind: str  # "adam", "bfgs" or "ssbroyden"
    iters: int
    lr: Optional[float] = None  # adam only
    lr_end: Optional[float] = None  # adam only; cosine decay to lr_end
    solver_rtol: float = 0.0  # quasi-Newton convergence tolerances (0: off)
    solver_atol: float = 0.0
    jit_step: bool = False  # jit the optimistix step (the paper runs did not)
    patience: int = 0  # quasi-Newton: stop if no rel. improvement over window
    rel_tol: float = 1e-6
    max_seconds_per_iter: Optional[float] = None


@dataclass
class LDNetTrain:
    phases: list[Phase]
    loss: Loss = field(default_factory=Loss)
    keep: str = "last"
    batch_size: int = 5
    rec_time_chunk: Optional[int] = None  # memory only
    rec_remat: bool = False  # memory only
    log_every: int = 10
    save_every: int = 100


@dataclass
class LDNet:
    latent_dim: int
    dyn: DynNet
    rec: RecNet
    train: LDNetTrain


@dataclass
class ErrorModel:
    kind: str = "iid_interface"
    fit_split: str = "valid"


@dataclass
class EncoderArch:
    kind: str  # "conv2d" or "conv3d"
    widths: list[int]
    n_cells: list[int]
    strides: list[int]
    initial_channels: int
    mlp_hidden: int
    mlp_layers: int
    num_pos_maps: int = 0  # 3D soft-argmax heatmaps
    dropout: float = 0.0
    groupnorm: bool = False
    gn_groups: int = 8


@dataclass
class TimeSamples:
    n: int
    first: int
    last: int  # snapshots linspace(first, last, n) rounded down (as the original)


@dataclass
class EncoderTrain:
    epochs: int
    batch_size: int
    weight_latent: float = 10.0
    weight_rec: float = 0.1
    lr_init: float = 1e-4
    lr_peak: float = 1e-3
    lr_end: float = 1e-4
    weight_decay: float = 1e-4
    warmup: str = "per_noise_copy"  # 2D: steps_per_epoch * len(noise copies)
    seed: int = 0  # per-step noise-level draws (numpy RandomState)
    shuffle_seed: int = 42  # jax PRNG for shuffling / noise


@dataclass
class EncoderSynthetic:
    steps_per_epoch: int
    fom_frac: float = 0.0
    init_pad: float = 0.1
    range_source: str = "test"  # split whose init-parameter range is sampled


@dataclass
class EncoderErrorStats:
    noise_levels: list[float]
    snapshots: str = "all"  # "all" or "window" (= time_samples first..last)


@dataclass
class Encoder:
    arch: EncoderArch
    time_samples: TimeSamples
    noise_stds: list[float]
    train: EncoderTrain
    error_stats: EncoderErrorStats
    param_dtype: str = "float32"
    synthetic: Optional[EncoderSynthetic] = None


@dataclass
class MapCfg:
    method: str
    maxiter: int
    options: dict[str, Any] = field(
        default_factory=dict
    )  # SciPy options, types as written
    init_seed: int = 0
    n_starts: int = 1
    n_retries: int = 0
    edge_tol: float = 0.02
    s0_base_max: float = 3.0
    time_chunk_size: Optional[int] = None


@dataclass
class Aggregate:
    obs_idx: list[int]
    samples: Optional[list[int]] = None  # default: all test samples


@dataclass
class Cases:
    sample: int
    noise: float
    A: list[int]
    B: list[int]


@dataclass
class Nuts:
    chains: int = 4
    warmup: int = 5000
    samples: int = 5000
    max_tree_depth: int = 7
    step_size: Optional[float] = 0.05
    target_accept: float = 0.8
    # "block": separate dense masses for the latent state and (rho, A).
    # "full": one dense mass over all 12 parameters, so a thin rho–A ridge
    # can be whitened together with the latent state.
    dense_mass: str = "block"
    chain_method: str = "sequential"
    time_chunk_size: Optional[int] = None


@dataclass
class Laplace:
    n_samples: int = 5000
    seed: int = 0


@dataclass
class Inversion:
    noise_levels: list[float]
    tempering: float
    map: MapCfg
    aggregate: Aggregate
    cases: Cases
    nuts: Nuts = field(default_factory=Nuts)
    laplace: Laplace = field(default_factory=Laplace)
    noise_seed_offset: int = 42
    encoder_stats_lookup: str = "exact"  # or "nearest"
    remat: bool = False  # gradient checkpointing of the roll-out (memory only)


@dataclass
class Design:
    n_obs: list[int]
    first_window: list[int]
    last_window: list[int]
    draws: int = 2
    draws_keep: int = 1
    seed: int = 20260731
    n_samples: int = 50


@dataclass
class VolumeError:
    qoi: str = "tumor_volume"
    window: str = "extrapolation"
    configs: str = "all"
    point: str = "map"


@dataclass
class Select:
    rule: str = "plateau_then_min_volume"
    tol: float = 0.02


@dataclass
class Calibration:
    omega_grid: list[float]
    design: Design
    noise: float = 0.1
    level: float = 0.9
    alphas: list[float] = field(default_factory=lambda: [0.5, 0.2, 0.1, 0.05])
    n_boot: int = 2000
    boot_seed: int = 0
    contraction_min: Optional[float] = None
    volume_error: VolumeError = field(default_factory=VolumeError)
    select: Select = field(default_factory=Select)


@dataclass
class Metrics:
    threshold: float = 0.1
    volume_grid: str = "fom"  # "fom": exact on the FOM mesh; "grid": sampling grid


@dataclass
class Figures:
    n_propagate: int = 500
    batch_size: int = 5  # samples per forward pass (accuracy figures)
    propagate_chunk: int = 8  # posterior draws per forward pass
    time_chunk_size: Optional[int] = None  # memory only
    interface_level: float = 0.1
    zoom_insets: bool = False
    band_insets: Optional[bool] = None  # 2D uncertainty insets (default: zoom_insets)
    length_to_mm: float = 1.0
    slice_idx: list[int] = field(default_factory=list)
    forward_view: str = "slices"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Config:
    case: str
    precision: str
    problem: Problem
    data: Data
    ldnet: LDNet
    encoder: Encoder
    inversion: Inversion
    calibration: Calibration
    paths: Paths = field(default_factory=Paths)
    error_model: ErrorModel = field(default_factory=ErrorModel)
    metrics: Metrics = field(default_factory=Metrics)
    figures: Figures = field(default_factory=Figures)
    source: Optional[str] = None  # path of the YAML file (set by load_config)

    # Convenience -----------------------------------------------------------
    @property
    def data_dir(self) -> Path:
        return Path(self.paths.data)

    @property
    def fom_dir(self) -> Path:
        return Path(self.paths.fom) if self.paths.fom else self.data_dir / "fom"

    @property
    def runs_dir(self) -> Path:
        return Path(self.paths.runs)

    @property
    def infer_grid(self) -> int:
        return self.data.infer_grid or self.data.grid

    def to_dict(self, paths: bool = True) -> dict:
        """The configuration as a dict; ``paths=False`` leaves out the local
        directories (they do not affect results and must not be published)."""
        d = dataclasses.asdict(self)
        d.pop("source", None)
        if not paths:
            d.pop("paths", None)
        return d

    def hash(self) -> str:
        """Hash of everything but the paths: equal for the same settings anywhere."""
        blob = json.dumps(
            self.to_dict(paths=False), sort_keys=True, default=str
        ).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


class ConfigError(ValueError):
    pass


def _deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def apply_override(raw: dict, assignment: str) -> dict:
    """Apply ``a.b.c=value`` (value parsed as YAML) to a nested dict."""
    if "=" not in assignment:
        raise ConfigError(f"override {assignment!r} is not of the form key=value")
    key, value = assignment.split("=", 1)
    parts = key.strip().split(".")
    node = raw
    for p in parts[:-1]:
        if not isinstance(node.get(p), dict):
            node[p] = {} if node.get(p) is None else node[p]
            if not isinstance(node[p], dict):
                raise ConfigError(f"override {key!r}: {p!r} is not a section")
        node = node[p]
    node[parts[-1]] = yaml.safe_load(value)
    return raw


def _is_optional(tp) -> tuple[bool, Any]:
    origin = typing.get_origin(tp)
    if origin in (Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if len(args) == 1 and len(typing.get_args(tp)) == 2:
            return True, args[0]
    return False, tp


def _convert(value, tp, where: str):
    optional, inner = _is_optional(tp)
    if value is None:
        if optional or tp is Any:
            return None
        raise ConfigError(f"{where}: required value is missing (null)")
    tp = inner
    if tp is Any:
        return value
    if dataclasses.is_dataclass(tp):
        return _build(tp, value, where)
    origin = typing.get_origin(tp)
    if origin is list:
        (item,) = typing.get_args(tp)
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        return [_convert(v, item, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        kt, vt = typing.get_args(tp)
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {value!r}")
        return {str(k): _convert(v, vt, f"{where}.{k}") for k, v in value.items()}
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        return int(value)
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected true/false, got {value!r}")
        return value
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}")
        return value
    raise ConfigError(f"{where}: unsupported type {tp}")


def _build(cls, raw, where: str):
    if cls is Phase and isinstance(raw, dict) and len(raw) == 1 and "kind" not in raw:
        # Compact form: {adam: {iters: 200, lr: 1e-3}}
        ((kind, body),) = raw.items()
        raw = {"kind": kind, **(body or {})}
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected a mapping, got {raw!r}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(raw) - names
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}")
    kwargs = {}
    for f in dataclasses.fields(cls):
        sub = f"{where}.{f.name}" if where else f.name
        if f.name in raw:
            kwargs[f.name] = _convert(raw[f.name], hints[f.name], sub)
        elif (
            f.default is dataclasses.MISSING
            and f.default_factory is dataclasses.MISSING
        ):
            raise ConfigError(f"{sub}: required key is missing")
    return cls(**kwargs)


def _expand(path: str, case: str) -> str:
    out = os.path.expandvars(path.replace("{case}", case))
    if "$" in out:
        raise ConfigError(
            f"paths: unresolved environment variable in {path!r}. Set it (e.g. "
            "TUMOR_LDNET_DATA / TUMOR_LDNET_RUNS) or give the path explicitly."
        )
    return os.path.expanduser(out)


def load_raw(path, overlays=(), overrides=()) -> dict:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    for ov in overlays:
        with open(ov) as f:
            raw = _deep_merge(raw, yaml.safe_load(f) or {})
    for assignment in overrides:
        raw = apply_override(raw, assignment)
    return raw


def from_dict(
    raw: dict, resolve_paths: bool = True, source: Optional[str] = None
) -> Config:
    cfg = _build(Config, raw, "")
    if cfg.precision not in ("float32", "float64"):
        raise ConfigError(
            f"precision: expected float32 or float64, got {cfg.precision!r}"
        )
    if len(cfg.problem.init_params) > cfg.ldnet.latent_dim:
        raise ConfigError(
            f"ldnet.latent_dim ({cfg.ldnet.latent_dim}) must be at least the number of "
            f"problem.init_params ({len(cfg.problem.init_params)}): they set the first latent states"
        )
    if resolve_paths:
        cfg.paths = Paths(
            data=_expand(cfg.paths.data, cfg.case),
            runs=_expand(cfg.paths.runs, cfg.case),
            fom=_expand(cfg.paths.fom, cfg.case) if cfg.paths.fom else None,
        )
    cfg.source = source
    return cfg


def load_config(path, overlays=(), overrides=(), resolve_paths: bool = True) -> Config:
    """Load, merge, override, validate and resolve a configuration file."""
    raw = load_raw(path, overlays, overrides)
    return from_dict(raw, resolve_paths=resolve_paths, source=str(path))


def dump_config(cfg: Config, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
