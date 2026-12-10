"""
Regression tests for issue #1399.

Cross-cutting tests that apply to both SobolInitialDesign and
LatinHypercubeInitialDesign. Per-class smoke tests live in
test_sobol_design.py and test_latin_hypercube_design.py.
"""

import logging

import pytest
from ConfigSpace import (
    CategoricalHyperparameter,
    ConfigurationSpace,
    ForbiddenAndConjunction,
    ForbiddenEqualsClause,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

from smac.initial_design.latin_hypercube_design import LatinHypercubeInitialDesign
from smac.initial_design.sobol_design import SobolInitialDesign

__copyright__ = "Copyright 2026, Leibniz University Hanover, Institute of AI"
__license__ = "3-clause BSD"

DESIGNS = [SobolInitialDesign, LatinHypercubeInitialDesign]
DESIGN_IDS = ["sobol", "lhd"]


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def cs_mostly_forbidden():
    """9 of 10 categorical values forbidden; only '9' is valid."""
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
    return cs


@pytest.fixture
def cs_tiny_valid_region():
    """
    Only 2 unique valid configurations: c='b' with x_int in {0, 1}.
    Used to trigger the budget-exhaustion warning path.
    """
    cs = ConfigurationSpace(seed=0)
    c = CategoricalHyperparameter("c", ["a", "b"], default_value="b")
    xi = UniformIntegerHyperparameter("x_int", 0, 1)
    cs.add([c, xi])
    cs.add(ForbiddenEqualsClause(c, "a"))
    return cs


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("design_cls", DESIGNS, ids=DESIGN_IDS)
def test_correct_count_returned(make_scenario, cs_mostly_forbidden, design_cls):
    """
    Core regression for issue #1399.
    With 9/10 values forbidden the design must still return exactly n_configs
    by resampling — before the fix this returned [].
    """
    design = design_cls(
        scenario=make_scenario(cs_mostly_forbidden),
        n_configs=5,
        max_ratio=1,
    )
    configs = design.select_configurations()
    assert len(configs) == 5


@pytest.mark.parametrize("design_cls", DESIGNS, ids=DESIGN_IDS)
def test_no_forbidden_values_in_output(make_scenario, cs_mostly_forbidden, design_cls):
    """All returned configurations must satisfy the forbidden clauses."""
    design = design_cls(
        scenario=make_scenario(cs_mostly_forbidden),
        n_configs=5,
        max_ratio=1,
    )
    configs = design.select_configurations()
    for cfg in configs:
        assert cfg["c"] == "9", f"Forbidden value returned: {cfg}"


@pytest.mark.parametrize("design_cls", DESIGNS, ids=DESIGN_IDS)
def test_conjunction_forbidden_clauses(make_scenario, design_cls):
    """ForbiddenAndConjunction constraints are respected and enough configs returned."""
    cs = ConfigurationSpace(seed=0)
    c = CategoricalHyperparameter("c", ["a", "b"], default_value="a")
    xi = UniformIntegerHyperparameter("x_int", 0, 9)
    cs.add([c, xi])
    for v in range(8):
        cs.add(
            ForbiddenAndConjunction(
                ForbiddenEqualsClause(c, "b"),
                ForbiddenEqualsClause(xi, v),
            )
        )

    design = design_cls(scenario=make_scenario(cs), n_configs=5, max_ratio=1)
    configs = design.select_configurations()
    assert len(configs) == 5
    for cfg in configs:
        if cfg["c"] == "b":
            assert cfg["x_int"] in (8, 9), f"Conjunction violated: {cfg}"


@pytest.mark.parametrize("design_cls", DESIGNS, ids=DESIGN_IDS)
def test_warning_when_space_nearly_exhausted(make_scenario, cs_tiny_valid_region, design_cls, caplog):
    """
    When the valid region has fewer unique configs than requested,
    a warning must be logged — not a silent short return.
    """
    with caplog.at_level(logging.WARNING):
        design = design_cls(
            scenario=make_scenario(cs_tiny_valid_region),
            n_configs=10,
            max_ratio=1,
        )
        configs = design.select_configurations()

    assert len(configs) < 10
    assert any(
        "only" in r.message.lower() or "unsatisfiable" in r.message.lower()
        for r in caplog.records
        if r.levelno == logging.WARNING
    ), "No warning emitted when budget was exhausted"
