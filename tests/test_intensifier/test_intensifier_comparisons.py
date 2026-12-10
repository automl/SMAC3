"""End-to-end tests of when the Intensifier compares challengers with the incumbent."""

from collections import defaultdict

import pytest
from ConfigSpace import ConfigurationSpace, Float

from smac import RandomFacade, Scenario
from smac.intensifier import Intensifier

N_INSTANCES = 5


def _run(cost_fn, n_trials, tmp_path, **intensifier_kwargs):
    cs = ConfigurationSpace(seed=0)
    cs.add([Float("x", (0.0, 1.0)), Float("y", (0.0, 1.0))])
    scenario = Scenario(
        cs,
        n_trials=n_trials,
        deterministic=True,
        seed=0,
        instances=[str(i) for i in range(N_INSTANCES)],
        output_directory=tmp_path,
    )
    runs = defaultdict(int)

    def target(config, instance: str, seed: int = 0) -> float:
        runs[config] += 1
        return cost_fn(config)

    intensifier = Intensifier(scenario, max_config_calls=N_INSTANCES, seed=0, **intensifier_kwargs)
    smac = RandomFacade(scenario, target, intensifier=intensifier, overwrite=True, logging_level=40)
    smac.optimize()

    # Challengers that were rejected without ever having been an incumbent
    former_incumbents = {config_id for item in smac.intensifier.trajectory for config_id in item.config_ids}
    rejected = [
        config
        for config in smac.intensifier.get_rejected_configs()
        if config in runs and smac.runhistory.get_config_id(config) not in former_incumbents
    ]
    return smac, runs, rejected


def _quadratic(config):
    # The same cost on every instance: a challenger that is worse on one instance is worse on all of them
    return (config["x"] - 0.3) ** 2 + (config["y"] - 0.6) ** 2


@pytest.mark.parametrize("min_config_calls", [1, 2, 4])
def test_challenger_is_rejected_after_first_round(min_config_calls, tmp_path):
    """A challenger is compared with the incumbent as soon as its first ``min_config_calls`` trials have finished."""
    _, runs, rejected = _run(_quadratic, 150, tmp_path, min_config_calls=min_config_calls)
    assert len(rejected) > 10
    assert {runs[config] for config in rejected} == {min_config_calls}


@pytest.mark.parametrize("min_config_calls", [1, N_INSTANCES])
def test_ties_are_resolved_in_favour_of_the_incumbent(min_config_calls, tmp_path):
    """A challenger with the same cost as the incumbent does not replace it.

    This differs from Procedure 2 in Hutter et al. (LION 2011), where a challenger that is not worse replaces the
    incumbent.

    With ``min_config_calls=1`` this is decided in the intermediate comparison, with ``min_config_calls=N_INSTANCES``
    in the comparison on all instances of the incumbent.
    """
    smac, runs, rejected = _run(lambda config: 1.0, 100, tmp_path, min_config_calls=min_config_calls)
    assert len(rejected) > 10
    assert {runs[config] for config in rejected} == {min_config_calls}
    assert len(smac.intensifier.trajectory) == 1
    (incumbent,) = smac.intensifier.get_incumbents()
    assert runs[incumbent] == N_INSTANCES
