"""LDNet error model fitted on validation residuals.

For each snapshot ``k`` the residual ``e = y_FOM - y_LDNet`` is regressed
on ``[1 - y^2, 1 + y, 1 - y]`` (interface, tumor, healthy regions; ``y`` the
normalized FOM field), giving realized coefficients ``(mu_i, eps_t, eps_h)_k``.
Their means and standard deviations over all snapshots define the region
terms; the interface standard deviation comes from a non-negative least
squares fit of the squared regression residuals on ``(1 - y^2)^2``.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def fit_iid_interface_model(phi, e) -> dict:
    """``phi``, ``e``: (n_samples, n_times, n_points, 1) normalized arrays."""
    phi = np.asarray(phi)
    e = np.asarray(e)
    n_sims, t_steps, n_nodes = phi.shape[:-1]
    K = n_sims * t_steps
    phi_matrix = phi.reshape(K, n_nodes).T
    e_matrix = e.reshape(K, n_nodes).T
    eps0, eps1, mu_alpha = np.zeros(K), np.zeros(K), np.zeros(K)
    sq_res, z_feat = [], []
    for k in range(K):
        p, r = phi_matrix[:, k], e_matrix[:, k]
        X = np.column_stack((1 - p**2, 1 + p, 1 - p))
        coeffs, _, _, _ = np.linalg.lstsq(X, r, rcond=None)
        mu_alpha[k], eps1[k], eps0[k] = coeffs[0], coeffs[1], coeffs[2]
        sq_res.append((r - X @ coeffs) ** 2)
        z_feat.append((1 - p**2) ** 2)
    stats = {
        "region0": {"mean": np.mean(eps0), "std": np.std(eps0)},
        "region1": {"mean": np.mean(eps1), "std": np.std(eps1)},
        "interface": {"mean": np.mean(mu_alpha)},
    }
    variance, _ = nnls(np.concatenate(z_feat).reshape(-1, 1), np.concatenate(sq_res))
    stats["interface"]["std"] = np.sqrt(variance[0])
    return stats
