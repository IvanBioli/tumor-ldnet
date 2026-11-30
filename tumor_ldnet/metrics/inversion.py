"""Accuracy of an inversion on the unseen (extrapolation) window.

From a MAP result (``s0`` and the physical parameters), the LDNet is rolled
out from the first observation over the remaining horizon and compared with
the clean FOM trajectory at the times after the last observation: Dice and
CCC of the tumor regions, and the relative tumor-volume error ``e_TV``
(on the FOM mesh or the sampling grid, see ``tumor_volume``). The per-sample
scores are the means over the unseen times.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from ..data.normalization import denormalize_output, normalize_params
from ..inference.problem import window
from .fields import ccc, dice_from_binary, threshold_mask
from .tumor_volume import GridVolume, volume_rel_error, with_points


def map_parameters(row, problem_dicts, n_latent):
    """``(inp_parameters (1, d), s0 (1, n_latent))`` of a MAP result row.

    The normalized parameters are recomputed from the stored physical
    values, as the original figure and calibration code did.
    """
    prob, norm = problem_dicts
    names = [p["name"] for p in prob["inp_parameters"]]
    phys = np.array([[float(row[f"{n}_inverted"]) for n in names]])
    inp = jnp.array(normalize_params(phys, prob, norm))
    s0 = jnp.array([float(row[f"s0_dim{i}"]) for i in range(n_latent)]).reshape(
        1, n_latent
    )
    return inp, s0


def final_metrics(
    ldnet,
    clean_sample,
    sample_idx,
    row,
    start,
    problem_dicts,
    threshold,
    volume_eval=None,
    time_chunk_size=None,
):
    """Dice, CCC and e_TV at the final time for one MAP result (rolled out from ``start``)."""
    prob, norm = problem_dicts
    start = int(start)
    inp, s0 = map_parameters(row, problem_dicts, ldnet.spec.latent_dim)
    sample_inv = window(clean_sample, start)
    sample_inv["inp_parameters"] = inp
    out = np.array(
        denormalize_output(
            ldnet.forward(sample_inv, s0=s0, time_chunk_size=time_chunk_size),
            prob,
            norm,
        )
    )
    truth = np.array(denormalize_output(clean_sample["out_fields"], prob, norm))
    f, r = truth[0, -1, :, 0], out[0, -1, :, 0]
    dice = dice_from_binary(threshold_mask(r, threshold), threshold_mask(f, threshold))
    t_last = np.array([out.shape[1] - 1])
    points = np.asarray(clean_sample["points_full"])[0, 0]
    if volume_eval is None or not volume_eval.uses_fom_mesh:
        grid = GridVolume(points)
        etv = volume_rel_error(
            grid.volume(truth[0, start + t_last, :, 0], threshold),
            grid.volume(out[0, t_last, :, 0], threshold),
        )
    else:
        ref = volume_eval.reference("test", sample_idx, points, truth[0, :, :, 0])
        pred = ldnet.forward(
            with_points(sample_inv, ref["points"]),
            s0=s0,
            time_chunk_size=time_chunk_size,
        )
        pred = np.asarray(denormalize_output(pred, prob, norm))[0, :, :, 0]
        etv = volume_rel_error(
            ref["volume"][start + t_last], volume_eval.volumes(ref, pred[t_last])
        )
    return {
        "dice_final": dice,
        "ccc_final": ccc(f, r),
        "volume_rel_error_final": float(np.asarray(etv)[0]),
    }


def unseen_metrics(
    ldnet,
    clean_sample,
    sample_idx,
    row,
    obs,
    problem_dicts,
    threshold,
    volume_eval=None,
    time_chunk_size=None,
):
    """Dice, CCC and e_TV per unseen time for one MAP result.

    ``clean_sample``: the clean test trajectory (one sample); ``obs``: absolute
    observation indices of the inversion. Returns ``None`` when nothing is
    left after the last observation.
    """
    prob, norm = problem_dicts
    start, last = int(obs[0]), int(obs[-1])
    inp, s0 = map_parameters(row, problem_dicts, ldnet.spec.latent_dim)
    sample_inv = window(clean_sample, start)
    sample_inv["inp_parameters"] = inp
    out = np.array(
        denormalize_output(
            ldnet.forward(sample_inv, s0=s0, time_chunk_size=time_chunk_size),
            prob,
            norm,
        )
    )
    truth = np.array(denormalize_output(clean_sample["out_fields"], prob, norm))
    truth_from = truth[:, start:]
    u0 = last + 1 - start
    n_t = truth_from.shape[1]
    if u0 >= n_t:
        return None
    clean_u, rec_u = truth_from[0, u0:, :, 0], out[0, u0:, :, 0]
    dice = np.array(
        [
            dice_from_binary(
                threshold_mask(rec_u[t], threshold),
                threshold_mask(clean_u[t], threshold),
            )
            for t in range(clean_u.shape[0])
        ]
    )
    cc = np.array([ccc(clean_u[t], rec_u[t]) for t in range(clean_u.shape[0])])
    t_rel = np.arange(u0, n_t)
    points = np.asarray(clean_sample["points_full"])[0, 0]
    if volume_eval is None or not volume_eval.uses_fom_mesh:
        grid = GridVolume(points)
        etv = volume_rel_error(
            grid.volume(truth[0, start + t_rel, :, 0], threshold),
            grid.volume(out[0, t_rel, :, 0], threshold),
        )
    else:
        ref = volume_eval.reference("test", sample_idx, points, truth[0, :, :, 0])
        pred = ldnet.forward(
            with_points(sample_inv, ref["points"]),
            s0=s0,
            time_chunk_size=time_chunk_size,
        )
        pred = np.asarray(denormalize_output(pred, prob, norm))[0, :, :, 0]
        if volume_eval.touches_box(ref, pred[t_rel]):
            print(
                f"    WARNING: sample {sample_idx} prediction reaches the crop box boundary"
            )
        etv = volume_rel_error(
            ref["volume"][start + t_rel], volume_eval.volumes(ref, pred[t_rel])
        )
    return {"dice": dice, "ccc": cc, "etv": np.asarray(etv)}
