"""Stage ``calibrate volume-error``: tumor-volume error of the MAP per omega.

For every configuration of the design cloud and every omega, the MAP is
rolled out from the first observation and compared with the clean FOM on the
extrapolation window (times after the last observation); the score of a
configuration is the mean of ``e_TV`` over those times, and the score of
omega is the mean over all configurations.
"""

from __future__ import annotations

import numpy as np

from ..data.normalization import problem_dicts
from ..data.processed import load_split
from ..io import read_json, write_json
from ..metrics.inversion import unseen_metrics
from ..metrics.tumor_volume import VolumeEvaluator
from ..paths import calibration_dir
from ..training.stages import load_ldnet
from .design import load_configs
from .fits import configs_path, fits_dir


def run_volume_error(cfg, omegas=None):
    configs = load_configs(configs_path(cfg))
    ldnet = load_ldnet(cfg)
    dicts = problem_dicts(cfg.problem)
    ve = VolumeEvaluator(cfg)
    thr = cfg.metrics.threshold
    cache = {}
    result = {}
    for w in omegas or cfg.calibration.omega_grid:
        scores = {}
        for c in configs:
            path = fits_dir(cfg, w) / c.key / "map.json"
            if not path.exists():
                continue
            if c.sample not in cache:
                cache[c.sample] = load_split(
                    cfg, "test", grid=cfg.infer_grid, samples=[c.sample]
                )
            m = unseen_metrics(
                ldnet,
                cache[c.sample],
                c.sample,
                read_json(path),
                list(c.obs),
                dicts,
                thr,
                ve,
                cfg.inversion.map.time_chunk_size,
            )
            if m is not None:
                scores[c.key] = float(np.mean(m["etv"]))
        if scores:
            vals = np.array(list(scores.values()))
            result[f"{w:g}"] = {
                "omega": w,
                "mean": float(vals.mean()),
                "median": float(np.median(vals)),
                "n_configs": int(vals.size),
                "per_config": scores,
            }
            print(
                f"omega {w:g}: mean e_TV {vals.mean():.4f} over {vals.size} configurations"
            )
    write_json(
        calibration_dir(cfg) / "volume_error.json",
        {
            "qoi": cfg.calibration.volume_error.qoi,
            "window": "extrapolation",
            "point": "map",
            "volume_grid": cfg.metrics.volume_grid,
            "omegas": result,
        },
    )
    return result
