from pathlib import Path

import numpy as np
from ConfigSpace import Configuration, ConfigurationSpace

from smac import HyperparameterOptimizationFacade, Scenario


def test_supplied_surrogate_can_predict_after_optimization(tmp_path: Path) -> None:
    """The supplied surrogate contains a fit after model-based optimization."""

    def target_function(configuration: Configuration, seed: int = 0) -> float:
        return float(configuration["x"] ** 2)

    space = ConfigurationSpace(seed=0, space={"x": (0.0, 5.0)})
    scenario = Scenario(space, deterministic=True, n_trials=12, output_directory=tmp_path)
    model = HyperparameterOptimizationFacade.get_model(scenario)
    facade = HyperparameterOptimizationFacade(scenario, target_function, model=model, logging_level=False)
    incumbent = facade.optimize()

    assert facade.get_model(scenario) is not model
    mean, variance = model.predict_marginalized(incumbent.get_array().reshape(1, -1))
    assert mean.shape == variance.shape == (1, 1)
    assert np.isfinite(mean).all() and np.isfinite(variance).all()
    assert (variance >= 0).all()
