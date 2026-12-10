from __future__ import annotations

import logging

from ConfigSpace.configuration_space import Configuration
from ConfigSpace.hyperparameters import Constant
from scipy.stats.qmc import LatinHypercube

from smac.initial_design.abstract_initial_design import AbstractInitialDesign
from smac.utils.configspace import transform_continuous_designs

__copyright__ = "Copyright 2026, Leibniz University Hanover, Institute of AI"
__license__ = "3-clause BSD"

logger = logging.getLogger(__name__)


class LatinHypercubeInitialDesign(AbstractInitialDesign):
    """Latin Hypercube initial design. See
    https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.LatinHypercube.html for further information.
    """

    def _select_configurations(self) -> list[Configuration]:
        params = list(self._configspace.values())

        constants = 0
        for p in params:
            if isinstance(p, Constant):
                constants += 1

        dim = len(params) - constants
        rng_seed = self._rng.randint(0, 1000000)

        configs: list[Configuration] = []
        batch_size = max(16, self._n_configs)
        max_attempts = self._n_configs * 200
        attempts = 0

        while len(configs) < self._n_configs and attempts < max_attempts:
            lhd = LatinHypercube(d=dim, seed=rng_seed + attempts).random(n=batch_size)
            candidates = transform_continuous_designs(
                design=lhd, origin="Initial Design: Latin Hypercube", configspace=self._configspace
            )
            for cfg in candidates:
                if cfg not in configs:
                    configs.append(cfg)
                if len(configs) >= self._n_configs:
                    break
            attempts += batch_size

        if len(configs) < self._n_configs:
            logger.warning(
                f"LatinHypercubeInitialDesign: only {len(configs)} of {self._n_configs} configurations "
                f"could be found after {attempts} attempts. The configuration space may contain forbidden "
                "clauses that make it nearly or fully unsatisfiable."
            )

        return configs[: self._n_configs]
