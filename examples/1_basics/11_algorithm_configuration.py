"""Algorithm Configuration on Multiple Instances

Choose one batch size for three inference workloads with different input
lengths. The cost function simulates latency; it does not run a model or
measure real hardware. This example needs neither a dataset nor an external
solver. Run the file with Python from the repository root:

`python examples/1_basics/11_algorithm_configuration.py`

Each trial evaluates one configuration on one instance, so the trial
budget counts configuration-instance pairs. In a real application, replace
the cost function with a measurement on the named workload and adjust
the per-trial time limit to match it.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from ConfigSpace import Configuration, ConfigurationSpace, Integer

from smac import AlgorithmConfigurationFacade, Scenario

__copyright__ = "Copyright 2026, Leibniz University Hanover, Institute of AI"
__license__ = "3-clause BSD"

WORKLOAD_TOKENS = {"short": 64, "medium": 256, "long": 1024}


def simulated_latency(config: Configuration, instance: str, seed: int = 0) -> float:
    """Return the toy latency in milliseconds for one workload."""
    batch_size = config["batch_size"]
    return WORKLOAD_TOKENS[instance] / batch_size + 3.0 * batch_size


if __name__ == "__main__":
    configspace = ConfigurationSpace(seed=0)
    configspace.add(Integer("batch_size", (1, 64), default=1))
    with TemporaryDirectory() as output_dir:
        scenario = Scenario(
            configspace,
            deterministic=True,
            instances=list(WORKLOAD_TOKENS),
            instance_features={name: [length] for name, length in WORKLOAD_TOKENS.items()},
            n_trials=15,
            trial_walltime_limit=10,
            output_directory=Path(output_dir),
            seed=0,
        )
        smac = AlgorithmConfigurationFacade(scenario, simulated_latency)
        incumbent = smac.optimize()
        default_cost = smac.validate(configspace.get_default_configuration())
        incumbent_cost = smac.validate(incumbent)
        print(f"Default mean simulated latency: {default_cost:.1f} ms")
        print(f"Incumbent mean simulated latency: {incumbent_cost:.1f} ms")
