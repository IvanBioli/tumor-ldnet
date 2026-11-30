"""Small synthetic raw FOM files for unit tests."""

import h5py
import numpy as np


def write_fkpp2d_sims(directory, n_sims=4, n=9, n_times=7, seed=0):
    """Tiny 2D FKPP-format files sim_0000.h5 ... (u_trajectory, params)."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    g = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(g, g)
    for i in range(n_sims):
        D, k = 10 ** rng.uniform(-5, -2), 10 ** rng.uniform(-2.5, -1.5)
        x0, y0 = rng.uniform(-0.3, 0.3, size=2)
        t = np.linspace(0, 1, n_times)[:, None, None]
        u = 1.0 / (1.0 + np.exp(-(0.2 + t - ((X - x0) ** 2 + (Y - y0) ** 2)) * 10))
        params = np.array([D, k, 1.0, 5.0, 5.0, x0 * 50, y0 * 50])
        with h5py.File(directory / f"sim_{i:04d}.h5", "w") as h5:
            h5["u_trajectory"] = u
            h5["params"] = params
    return directory
