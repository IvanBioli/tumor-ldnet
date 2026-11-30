"""Dataset dictionaries: processing, slicing and observation noise.

A dataset is a dict with

* ``points`` (n_points, d) and ``times`` (n_times,), shared by all samples,
* ``out_fields`` (n_samples, n_times, n_points, 1),
* ``inp_parameters`` (n_samples, n_params) and ``init_parameters``
  (n_samples, n_init) or ``None``,
* ``points_full`` (n_samples, n_times, n_points, d), a broadcast view of
  ``points``,
* ``num_points``, ``num_times``, ``num_samples``.
"""

from __future__ import annotations

import numpy as np
from scipy import interpolate

from .normalization import normalize_dataset


def process_dataset(
    dataset,
    problem: dict,
    normalization: dict,
    dt=None,
    idx_points_subsample=None,
    interpolate_time=False,
    dtype=np.float64,
):
    """Resample time, subsample points and normalize a raw dataset in place.

    With ``dt`` the snapshots at ``times[0], times[0] + dt, ...`` are kept
    (they must exist unless ``interpolate_time``).
    """
    if dt is not None:
        times = np.arange(
            dataset["times"][0], dataset["times"][-1] + dt * 1e-10, step=dt
        )
        if interpolate_time:
            dataset["out_fields"] = interpolate.interp1d(
                dataset["times"], dataset["out_fields"], axis=1
            )(times)
        else:
            time_idxs = np.searchsorted(dataset["times"], times)
            if not np.isclose(dataset["times"][time_idxs], times).all():
                raise ValueError(
                    "Time resampling: the requested times are not snapshots of the data. "
                    "Check the time range and dt."
                )
            dataset["out_fields"] = dataset["out_fields"][:, time_idxs, :, :]
        dataset["times"] = times

    num_samples = dataset["out_fields"].shape[0]
    num_times = dataset["times"].shape[0]
    num_x = dataset["points"].shape[1]
    if idx_points_subsample is not None:
        dataset["out_fields"] = dataset["out_fields"][:, :, idx_points_subsample, :]
        points = dataset["points"][idx_points_subsample, :]
    else:
        points = dataset["points"]
    dataset["points_full"] = np.broadcast_to(
        points[None, None, :, :], [num_samples, num_times, points.shape[0], num_x]
    )
    dataset["num_points"] = dataset["points_full"].shape[2]
    dataset["num_times"] = num_times
    dataset["num_samples"] = num_samples

    normalize_dataset(dataset, problem, normalization)

    if dataset.get("inp_parameters") is not None:
        dataset["inp_parameters"] = np.array(dataset["inp_parameters"], dtype=dtype)
    if dataset.get("init_parameters") is not None:
        dataset["init_parameters"] = np.array(dataset["init_parameters"], dtype=dtype)
    dataset["out_fields"] = np.array(dataset["out_fields"], dtype=dtype)
    return dataset


def ensure_points_full(dataset: dict) -> dict:
    """Add ``points_full`` as a broadcast view of ``points`` if missing."""
    if dataset.get("points_full") is None:
        pts = np.asarray(dataset["points"])
        ns, nt = int(dataset["num_samples"]), int(dataset["num_times"])
        dataset["points_full"] = np.broadcast_to(pts[None, None], [ns, nt, *pts.shape])
    return dataset


def slice_sample(dataset: dict, idxs) -> dict:
    """Sub-dataset with the samples ``idxs`` (an int or a sequence)."""
    idxs = np.atleast_1d(idxs)

    def take(key):
        v = dataset.get(key)
        return v[idxs] if v is not None else None

    return {
        "points": dataset["points"],
        "times": dataset["times"],
        "out_fields": dataset["out_fields"][idxs],
        "inp_parameters": take("inp_parameters"),
        "init_parameters": take("init_parameters"),
        "points_full": (
            dataset["points_full"][idxs] if "points_full" in dataset else None
        ),
        "num_points": dataset["num_points"],
        "num_times": dataset["num_times"],
        "num_samples": len(idxs),
    }


def add_observation_noise(dataset: dict, sigma: float, seed: int) -> dict:
    """Copy of ``dataset`` with i.i.d. N(0, sigma^2) noise added to the fields.

    The noise has standard deviation ``sigma`` in the units of the
    (normalized, [-1, 1]) fields and is drawn in float64 from
    ``numpy.random.RandomState(seed)``, so the same seed always gives the
    same observations. Observation noise of test sample ``i`` uses
    ``seed = noise_seed_offset + i``.
    """
    rng = np.random.RandomState(seed)
    noisy = dict(dataset)
    fields = dataset["out_fields"]
    noisy["out_fields"] = fields + rng.normal(0, sigma, fields.shape)
    return noisy
