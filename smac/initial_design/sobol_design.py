from __future__ import annotations

from typing import Any

import logging
import warnings

from ConfigSpace.configuration_space import Configuration
from ConfigSpace.hyperparameters import Constant
from scipy.stats.qmc import Sobol

from smac.initial_design.abstract_initial_design import AbstractInitialDesign
from smac.utils.configspace import transform_continuous_designs

__copyright__ = "Copyright 2026, Leibniz University Hanover, Institute of AI"
__license__ = "3-clause BSD"

logger = logging.getLogger(__name__)


class SobolInitialDesign(AbstractInitialDesign):
    """Sobol sequence design with a scrambled Sobol sequence. See
    https://scipy.github.io/devdocs/reference/generated/scipy.stats.qmc.Sobol.html for further information.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        if len(list(self._configspace.values())) > 21201:
            raise ValueError(
                "The default initial design Sobol sequence can only handle up to 21201 dimensions. "
                "Please use a different initial design, such as the Latin Hypercube design."
            )

    def _select_configurations(self) -> list[Configuration]:
        params = list(self._configspace.values())

        constants = 0
        for p in params:
            if isinstance(p, Constant):
                constants += 1

        dim = len(params) - constants
        sobol_gen = Sobol(d=dim, scramble=True, seed=self._rng.randint(low=0, high=10000000))

        configs: list[Configuration] = []
        batch_size = max(16, self._n_configs)
        max_attempts = self._n_configs * 200

        attempts = 0
        while len(configs) < self._n_configs and attempts < max_attempts:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sobol = sobol_gen.random(batch_size)

            candidates = transform_continuous_designs(
                design=sobol, origin="Initial Design: Sobol", configspace=self._configspace
            )
            for cfg in candidates:
                if cfg not in configs:
                    configs.append(cfg)
                if len(configs) >= self._n_configs:
                    break
            attempts += batch_size

        if len(configs) < self._n_configs:
            logger.warning(
                f"SobolInitialDesign: only {len(configs)} of {self._n_configs} configurations could be found "
                f"after {attempts} attempts. The configuration space may contain forbidden clauses that "
                "make it nearly or fully unsatisfiable. Consider using RandomInitialDesign as a fallback."
            )

        return configs[: self._n_configs]
