"""Design cloud of observation schedules for the omega calibration.

For each test sample and each number of observations ``n_obs``, ``draws``
schedules are drawn: a first observation index in ``first_window``, a last
one in ``last_window`` (``numpy.random.default_rng(seed)``), and ``n_obs``
evenly spaced indices between them. Only the draws with index below
``draws_keep`` are used, which keeps the random stream of the full cloud.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ObsConfig:
    sample: int
    n_obs: int
    draw: int
    obs: tuple[int, ...]
    first: int
    last: int

    @property
    def key(self) -> str:
        return f"s{self.sample}_n{self.n_obs}_d{self.draw}_obs{'-'.join(str(t) for t in self.obs)}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["obs"] = list(self.obs)
        return d


def evenly_spaced_obs(first: int, last: int, n_obs: int) -> tuple[int, ...]:
    xs = np.linspace(first, last, n_obs)
    return tuple(sorted({int(round(float(x))) for x in xs}))


def generate_configs(
    n_samples, seed, n_obs_list, first_window, last_window, n_draws=2
) -> list[ObsConfig]:
    f_lo, f_hi = first_window
    l_lo, l_hi = last_window
    rng = np.random.default_rng(seed)
    configs = []
    for sample in range(n_samples):
        for n_obs in n_obs_list:
            for draw in range(n_draws):
                for _attempt in range(100):
                    first = int(rng.integers(f_lo, f_hi + 1))
                    last = int(rng.integers(l_lo, l_hi + 1))
                    if last <= first:
                        continue
                    obs = evenly_spaced_obs(first, last, n_obs)
                    if len(obs) >= 2:
                        break
                else:
                    raise RuntimeError(
                        f"failed to draw a schedule for sample={sample} n_obs={n_obs}"
                    )
                configs.append(
                    ObsConfig(
                        sample,
                        int(n_obs),
                        int(draw),
                        tuple(int(t) for t in obs),
                        first,
                        last,
                    )
                )
    return configs


def design_configs(cfg) -> list[ObsConfig]:
    d = cfg.calibration.design
    configs = generate_configs(
        d.n_samples, d.seed, d.n_obs, d.first_window, d.last_window, n_draws=d.draws
    )
    return [c for c in configs if c.draw < d.draws_keep]


def save_configs(path, configs, cfg) -> None:
    d = cfg.calibration.design
    payload = {
        "case": cfg.case,
        "seed": d.seed,
        "first_window": list(d.first_window),
        "last_window": list(d.last_window),
        "n_obs": list(d.n_obs),
        "draws": d.draws,
        "draws_keep": d.draws_keep,
        "n_configs": len(configs),
        "configs": [c.to_dict() for c in configs],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2) + "\n")


def load_configs(path) -> list[ObsConfig]:
    payload = json.loads(Path(path).read_text())
    return [
        ObsConfig(
            int(c["sample"]),
            int(c["n_obs"]),
            int(c["draw"]),
            tuple(int(t) for t in c["obs"]),
            int(c["first"]),
            int(c["last"]),
        )
        for c in payload["configs"]
    ]
