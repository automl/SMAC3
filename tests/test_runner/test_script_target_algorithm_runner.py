import sys
from pathlib import Path

import numpy as np
import pytest
from ConfigSpace import ConfigurationSpace

from smac.runhistory import StatusType
from smac.runner.target_function_script_runner import TargetFunctionScriptRunner


@pytest.fixture
def configspace():
    return ConfigurationSpace({"x0": (0, 1000)}, seed=0)


def _script_fixture(name):
    if sys.platform == "win32":
        executable = Path(sys.executable).name
        return f"{executable} tests/test_runner/files/python.py --case={name}"
    extension = ".py" if name == "python" else ".sh"
    return f"tests/test_runner/files/{name}{extension}"


def test_success(configspace, make_scenario):
    script = _script_fixture("success")
    scenario = make_scenario(configspace, use_instances=True)
    runner = TargetFunctionScriptRunner(script, scenario, required_arguments=["seed", "instance"])

    config = configspace.get_default_configuration()
    status, cost, runtime, cpu_time, additional_info = runner.run(config, instance=scenario.instances[0], seed=0)

    assert status == StatusType.SUCCESS
    assert cost == config["x0"]
    assert additional_info == {"additional_info": "blub"}


def test_success_multi_objective(configspace, make_scenario):
    script = _script_fixture("success_multi_objective")
    scenario = make_scenario(configspace, use_instances=True, use_multi_objective=True)
    runner = TargetFunctionScriptRunner(script, scenario, required_arguments=["seed", "instance"])

    config = configspace.get_default_configuration()
    status, cost, runtime, cpu_time, additional_info = runner.run(config, instance=scenario.instances[0], seed=0)

    assert status == StatusType.SUCCESS
    assert cost == [config["x0"], config["x0"]]
    assert additional_info == {}


def test_exit(configspace, make_scenario):
    script = _script_fixture("exit")
    scenario = make_scenario(configspace, use_instances=True)
    runner = TargetFunctionScriptRunner(script, scenario, required_arguments=["seed", "instance"])

    config = configspace.get_default_configuration()
    status, cost, runtime, cpu_time, additional_info = runner.run(config, instance=scenario.instances[0], seed=0)

    assert status == StatusType.CRASHED
    assert "error" in additional_info


def test_crashed(configspace, make_scenario):
    script = _script_fixture("crashed")
    scenario = make_scenario(configspace, use_instances=True)
    runner = TargetFunctionScriptRunner(script, scenario, required_arguments=["seed", "instance"])

    config = configspace.get_default_configuration()
    status, cost, runtime, cpu_time, additional_info = runner.run(config, instance=scenario.instances[0], seed=0)

    assert status == StatusType.CRASHED
    assert cost == np.inf


def test_python(configspace, make_scenario):
    script = _script_fixture("python")
    scenario = make_scenario(configspace, use_instances=True)
    runner = TargetFunctionScriptRunner(script, scenario, required_arguments=["seed", "instance"])

    config = configspace.get_default_configuration()
    status, cost, runtime, cpu_time, additional_info = runner.run(config, instance=scenario.instances[0], seed=0)

    assert status == StatusType.SUCCESS
    assert cost == config["x0"]
