"""Min-max normalization of coordinates, times, parameters and fields.

Everything the networks see lives in [-1, 1] (time in [0, 1]): coordinates,
physical parameters (optionally on a log scale), initial-condition
descriptors and output fields. The normalization is defined by the
``problem`` section of a configuration and stored with every processed
dataset (``metadata.json``) so that a mismatch is detected at load time.

Adapted from the LDNets reference implementation (Regazzoni et al., 2024),
MIT License, Copyright (c) 2023 Francesco Regazzoni.
"""

from __future__ import annotations

import numpy as np


def normalize_forward(v, v_min, v_max, axis=None):
    """Map [v_min, v_max] to [-1, 1]."""
    v_min, v_max = _reshape_min_max(len(v.shape), v_min, v_max, axis)
    return (2.0 * v - v_min - v_max) / (v_max - v_min)


def normalize_backward(v, v_min, v_max, axis=None):
    """Map [-1, 1] back to [v_min, v_max]."""
    v_min, v_max = _reshape_min_max(len(v.shape), v_min, v_max, axis)
    return 0.5 * (v_min + v_max + (v_max - v_min) * v)


def normalize_forward_log(v, v_min, v_max, axis=None):
    """Map [v_min, v_max] to [-1, 1] on a (natural) log scale."""
    log_v = np.log(v)
    log_min = np.log(v_min)
    log_max = np.log(v_max)
    log_min, log_max = _reshape_min_max(len(log_v.shape), log_min, log_max, axis)
    return (2.0 * log_v - log_min - log_max) / (log_max - log_min)


def _reshape_min_max(ndim, v_min, v_max, axis=None):
    if axis is not None:
        shape_min = [1] * ndim
        shape_max = [1] * ndim
        shape_min[axis] = len(v_min)
        shape_max[axis] = len(v_max)
        v_min = np.reshape(v_min, shape_min)
        v_max = np.reshape(v_max, shape_max)
    return v_min, v_max


# --------------------------------------------------------------------------- #
# Problem description in the (legacy) dictionary form
# --------------------------------------------------------------------------- #


def problem_dicts(problem) -> tuple[dict, dict]:
    """``(PROBLEM, NORMALIZATION)`` dictionaries from a ``config.Problem``.

    This is the format of the original LDNet configuration files; it is
    stored in dataset and checkpoint metadata.
    """
    dim = int(problem.spatial_dim)
    prob = {
        "space": {"dimension": dim},
        "inp_parameters": [{"name": n} for n in problem.params],
        "init_parameters": [{"name": n} for n in problem.init_params],
        "inp_signals": [],
        "output_fields": [{"name": problem.output.name}],
    }
    norm = {
        "space": {"min": [problem.domain[0]] * dim, "max": [problem.domain[1]] * dim},
        "time": {"time_constant": problem.time_constant},
        "inp_parameters": {
            n: (
                {"min": r.min, "max": r.max, "lognorm": True}
                if r.log
                else {"min": r.min, "max": r.max}
            )
            for n, r in problem.params.items()
        },
        "init_parameters": {
            n: {"min": r.min, "max": r.max} for n, r in problem.init_params.items()
        },
        "output_fields": {
            problem.output.name: {"min": problem.output.min, "max": problem.output.max}
        },
    }
    return prob, norm


def analyze_normalization(problem: dict, normalization: dict) -> dict:
    """Arrays of bounds and log flags from the dictionary form."""
    norm = {
        "dt_base": normalization["time"]["time_constant"],
        "x_min": np.array(normalization["space"]["min"]),
        "x_max": np.array(normalization["space"]["max"]),
    }
    for kind in ("inp_parameters", "init_parameters"):
        if problem.get(kind):
            names = [v["name"] for v in problem[kind]]
            spec = normalization[kind]
            norm[f"{kind}_min"] = np.array([spec[n]["min"] for n in names])
            norm[f"{kind}_max"] = np.array([spec[n]["max"] for n in names])
            norm[f"{kind}_lognorm"] = np.array(
                [spec[n].get("lognorm", False) for n in names]
            )
    names = [v["name"] for v in problem["output_fields"]]
    norm["out_fields_min"] = np.array(
        [normalization["output_fields"][n]["min"] for n in names]
    )
    norm["out_fields_max"] = np.array(
        [normalization["output_fields"][n]["max"] for n in names]
    )
    return norm


def _normalize_params(values, vmin, vmax, lognorm):
    if np.any(lognorm):
        out = values.copy()
        for i, use_log in enumerate(lognorm):
            f = normalize_forward_log if use_log else normalize_forward
            out[:, i] = f(values[:, i], vmin[i], vmax[i], axis=None)
        return out
    return normalize_forward(values, vmin, vmax, axis=1)


def normalize_dataset(dataset: dict, problem: dict, normalization: dict) -> None:
    """Normalize a raw dataset dict in place (times, points, parameters, fields)."""
    norm = analyze_normalization(problem, normalization)
    dataset["times"] = dataset["times"] / norm["dt_base"]
    dataset["points"] = normalize_forward(
        dataset["points"], norm["x_min"], norm["x_max"], axis=1
    )
    ns, nt = dataset["num_samples"], dataset["num_times"]
    dataset["points_full"] = np.broadcast_to(
        dataset["points"][None, None, :, :], [ns, nt, *dataset["points"].shape]
    )
    if dataset.get("inp_parameters") is not None:
        dataset["inp_parameters"] = _normalize_params(
            dataset["inp_parameters"],
            norm["inp_parameters_min"],
            norm["inp_parameters_max"],
            norm["inp_parameters_lognorm"],
        )
    if dataset.get("init_parameters") is not None:
        dataset["init_parameters"] = _normalize_params(
            dataset["init_parameters"],
            norm["init_parameters_min"],
            norm["init_parameters_max"],
            norm["init_parameters_lognorm"],
        )
    dataset["out_fields"] = normalize_forward(
        dataset["out_fields"], norm["out_fields_min"], norm["out_fields_max"], axis=3
    )


def denormalize_output(out_fields, problem: dict, normalization: dict):
    """Fields from [-1, 1] back to physical values."""
    norm = analyze_normalization(problem, normalization)
    return normalize_backward(
        out_fields, norm["out_fields_min"], norm["out_fields_max"], axis=3
    )


def denormalize_params(
    params_normalized, problem: dict, normalization: dict, param_type="inp_parameters"
):
    """Parameters from [-1, 1] to physical values (log10 scale where log).

    This is the convention of the inversion results and figures.
    """
    params_normalized = np.asarray(params_normalized)
    out = np.zeros_like(params_normalized)
    for i, info in enumerate(problem[param_type]):
        spec = normalization[param_type][info["name"]]
        p_min, p_max = spec["min"], spec["max"]
        if spec.get("lognorm", False):
            log_min, log_max = np.log10(p_min), np.log10(p_max)
            log_v = 0.5 * (
                log_min + log_max + (log_max - log_min) * params_normalized[..., i]
            )
            out[..., i] = 10**log_v
        else:
            out[..., i] = (params_normalized[..., i] + 1) / 2 * (p_max - p_min) + p_min
    return out


def normalize_params(
    params_physical, problem: dict, normalization: dict, param_type="inp_parameters"
):
    """Parameters from physical values to [-1, 1] (natural log where log)."""
    params_physical = np.asarray(params_physical)
    out = np.zeros_like(params_physical)
    for i, info in enumerate(problem[param_type]):
        spec = normalization[param_type][info["name"]]
        p_min, p_max = spec["min"], spec["max"]
        if spec.get("lognorm", False):
            log_min, log_max = np.log(p_min), np.log(p_max)
            out[..., i] = (
                2 * (np.log(params_physical[..., i]) - log_min) / (log_max - log_min)
                - 1
            )
        else:
            out[..., i] = 2 * (params_physical[..., i] - p_min) / (p_max - p_min) - 1
    return out
