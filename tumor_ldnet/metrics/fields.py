"""Pointwise comparison metrics between a reference and a predicted field.

* Tumor region: ``{y > threshold}`` (physical field, ``threshold = 0.1``).
* Dice score of the two regions, ``2 |A n B| / (|A| + |B|)``.
* Lin's concordance correlation coefficient (CCC).
* NRMSE: time mean of the per-time RMSE, divided by the reference range.
"""

from __future__ import annotations

import numpy as np

from .tumor_volume import GridVolume, volume_rel_error


def threshold_mask(field, threshold):
    return (np.asarray(field) > threshold).astype(np.float64)


def dice_from_binary(mask_pred, mask_ref, eps=1e-13):
    intersection = np.sum(mask_pred * mask_ref)
    return float(
        (2.0 * intersection + eps) / (np.sum(mask_pred) + np.sum(mask_ref) + eps)
    )


def dice(pred, ref, threshold, eps=1e-13):
    return dice_from_binary(
        threshold_mask(pred, threshold), threshold_mask(ref, threshold), eps
    )


def ccc(x, y, eps=1e-13):
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel()
    mean_x, mean_y = np.mean(x), np.mean(y)
    var_x, var_y = np.var(x), np.var(y)
    covar = np.mean((x - mean_x) * (y - mean_y))
    return float((2.0 * covar + eps) / (var_x + var_y + (mean_x - mean_y) ** 2 + eps))


def nrmse_per_sample(fom, rom):
    """(n_samples,) time-mean of the per-time RMSE over each sample's range.

    ``fom``, ``rom``: physical fields (n_samples, n_times, n_points).
    """
    rng = fom.max(axis=(1, 2)) - fom.min(axis=(1, 2))
    return (np.sqrt(np.mean((rom - fom) ** 2, axis=2)) / rng[:, None]).mean(axis=1)


def overlap_metrics(fom_fields, rom_fields, threshold, points):
    """Dice, CCC and tumor-volume error per (sample, time).

    ``fom_fields``, ``rom_fields``: physical (n_samples, n_times, n_points, 1);
    ``points``: grid nodes (n_points, d). The volume is computed on that grid.
    """
    n_s, n_t = fom_fields.shape[:2]
    dice_all = np.zeros((n_s, n_t))
    ccc_all = np.zeros((n_s, n_t))
    for s in range(n_s):
        for t in range(n_t):
            f, r = fom_fields[s, t, :, 0], rom_fields[s, t, :, 0]
            dice_all[s, t] = dice_from_binary(
                threshold_mask(r, threshold), threshold_mask(f, threshold)
            )
            ccc_all[s, t] = ccc(f, r)
    grid = GridVolume(points)
    etv = volume_rel_error(
        grid.volume(fom_fields[..., 0], threshold),
        grid.volume(rom_fields[..., 0], threshold),
    )
    return dice_all, ccc_all, etv
