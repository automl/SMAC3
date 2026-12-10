from ConfigSpace import (
    CategoricalHyperparameter,
    ConfigurationSpace,
    ForbiddenEqualsClause,
    UniformFloatHyperparameter,
)

from smac.initial_design.latin_hypercube_design import LatinHypercubeInitialDesign

__copyright__ = "Copyright 2026, Leibniz University Hanover, Institute of AI"
__license__ = "3-clause BSD"


def test_latin_hypercube_design(make_scenario, configspace_large):
    scenario = make_scenario(configspace_large)

    initial_design = LatinHypercubeInitialDesign(
        scenario=scenario,
        n_configs=54,
        max_ratio=1,
    )

    configs = initial_design.select_configurations()
    assert len(configs) == 54


def test_lhd_with_forbidden_clauses(make_scenario):
    """Regression for issue #1399: LHD must resample when forbidden clauses filter samples."""
    cs = ConfigurationSpace(seed=0)
    choices = [str(i) for i in range(10)]
    cs.add(
        [
            CategoricalHyperparameter("c", choices, default_value=choices[-1]),
            UniformFloatHyperparameter("x", 0.0, 1.0),
        ]
    )
    for value in choices[:-1]:
        cs.add(ForbiddenEqualsClause(cs["c"], value))

    scenario = make_scenario(cs)
    design = LatinHypercubeInitialDesign(scenario=scenario, n_configs=5, max_ratio=1)
    configs = design.select_configurations()

    assert len(configs) == 5
    assert all(cfg["c"] == "9" for cfg in configs)
