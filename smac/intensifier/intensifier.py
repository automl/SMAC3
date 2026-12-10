from __future__ import annotations

from typing import Any, Iterator, Union

import warnings
from collections import defaultdict

import numpy as np
from ConfigSpace import Configuration

from smac.intensifier.abstract_intensifier import AbstractIntensifier
from smac.main.exceptions import ConfigurationSpaceExhaustedException
from smac.runhistory import TrialInfo
from smac.runhistory.dataclasses import InstanceSeedBudgetKey, InstanceSeedKey, TrialKey
from smac.scenario import Scenario
from smac.utils.configspace import get_config_hash
from smac.utils.cost_transformer import CostTransformer
from smac.utils.logging import get_logger

__copyright__ = "Copyright 2026, Leibniz University Hanover, Institute of AI"
__license__ = "3-clause BSD"

logger = get_logger(__name__)


class Intensifier(AbstractIntensifier):
    """Implementation of an intensifier supporting multi-fidelity, multi-objective, and multi-processing.
    Races challengers against current incumbents.

    The behaviour of this intensifier is as follows:

    - First, adds configs from the runhistory to the queue with N=1 (they will be ignored if they are already
      evaluated).
    - While loop:

      - If queue is empty: Intensifies exactly one more instance of one incumbent and samples a new configuration
        afterwards.
      - If queue is not empty: Configs in the queue are evaluated on N=(N*2) instances if they might be better
        than the incumbents. If not, they are removed from the queue and rejected forever.

    A challenger is run only on instance-seed pairs the incumbents have already been run on. It starts with
    ``min_config_calls`` trials, and the number of trials is doubled in every round. After each round (i.e., once
    all N trials have finished), the challenger is compared with the incumbent on the trials both have run and is
    rejected if it is not better. As soon as the challenger has been run on all trials of the incumbents, it is
    compared on all of them and becomes an incumbent if it is not dominated.

    Ties are resolved in favour of the incumbent, both in the intermediate comparisons and in the comparison on all
    trials of the incumbent:

    - Single objective: a challenger whose (average) cost equals the incumbent's cost is rejected. Thus, a challenger
      only becomes the incumbent if it is strictly better. This differs from the intensification procedure of the
      original SMAC (Procedure 2 in Hutter, Hoos and Leyton-Brown, "Sequential Model-Based Optimization for General
      Algorithm Configuration", LION 2011): there, a challenger is rejected only if its empirical cost is strictly
      higher than the incumbent's on the instances both have been run on, and a challenger that has been run as often
      as the incumbent and is still not worse replaces it.
    - Multiple objectives: a challenger is rejected if it is weakly dominated by an incumbent, i.e., if it is not
      strictly better in at least one objective. This includes challengers with exactly the same costs as an incumbent.
      A challenger that is strictly better in at least one objective (than every incumbent) is added to the incumbents,
      and incumbents it weakly dominates are removed. In the intermediate comparisons, the challenger is compared with
      only one randomly chosen incumbent. The paper above only covers the single-objective case.

    Parameters
    ----------
    scenario : Scenario
        The scenario defining the optimization problem.
    max_config_calls : int, defaults to 3
        Maximum number of configuration evaluations. Basically, how many instance-seed keys should be maxed evaluated
        for a configuration.
    max_incumbents : int, defaults to 10
        How many incumbents to keep track of in the case of multi-objective.
    retries : int, defaults to 16
        How many more iterations should be done in case no new trial is found.
    min_config_calls : int, defaults to 1
        Number of trials a challenger is run on in its first round. Because challengers are compared with the
        incumbents only after a round has finished, this is also the minimum number of trials before a challenger can
        be rejected. With the default of 1, a challenger can already be rejected after its first trial, as in the
        original SMAC. Larger values make the intensification more robust against noisy costs, at the price of
        spending more trials on poor challengers.
    seed : int, defaults to None
        Internal seed used for random events, like shuffle seeds.
    """

    def __init__(
        self,
        scenario: Scenario,
        max_config_calls: int = 3,
        max_incumbents: int = 10,
        retries: int = 16,
        min_config_calls: int = 1,
        seed: int | None = None,
    ):
        super().__init__(scenario=scenario, max_config_calls=max_config_calls, max_incumbents=max_incumbents, seed=seed)
        self._retries = retries
        self._min_config_calls = min_config_calls

        if max_config_calls < min_config_calls:
            raise ValueError("min_config_calls must be smaller or equal than max_config_calls")

    def reset(self) -> None:
        """Resets the internal variables of the intensifier including the queue."""
        super().reset()

        # Queue to keep track of the challengers
        # (config, N=how many trials should be sampled)
        self._queue: list[tuple[Configuration, int]] = []

    @property
    def uses_seeds(self) -> bool:  # noqa: D102
        return True

    @property
    def uses_budgets(self) -> bool:  # noqa: D102
        return False

    @property
    def uses_cutoffs(self) -> bool:
        """If the intensifier needs to make use of cutoffs."""
        return self._scenario.runtime_cutoff is not None or self._scenario.adaptive_capping

    @property
    def uses_instances(self) -> bool:  # noqa: D102
        if self._scenario.instances is None:
            return False
        return True

    def get_state(self) -> dict[str, Any]:  # noqa: D102
        return {
            "queue": [
                (self.runhistory.get_config_id(config), n)
                for config, n in self._queue
                if self.runhistory.has_config(config)
            ],
        }

    def set_state(self, state: dict[str, Any]) -> None:  # noqa: D102
        self._queue = [(self.runhistory.get_config(id), n) for id, n in state["queue"]]

    def __iter__(self) -> Iterator[TrialInfo]:
        """This iter method holds the logic for the intensification loop.
        Some facts about the loop:

        - Adds existing configurations from the runhistory to the queue (that means it supports user-inputs).
        - Everytime an incumbent (with the lowest amount of trials) is intensified, a new challenger is added to the
          queue.
        - If all incumbents are evaluated on the same trials, a new trial is added to one of the incumbents.
        - Only challengers which are not rejected/running/incumbent are intensified by N*2.
        - If the intensifier cannot find any new trials for n _retries, exit

        Returns
        -------
        trials : Iterator[TrialInfo]
            Iterator over the trials.
        """
        self.__post_init__()

        rh = self.runhistory
        assert self._max_config_calls is not None

        is_keys = self.get_instance_seed_keys_of_interest()
        if len(is_keys) < self._min_config_calls:
            logger.debug(
                f"There are less instance, seed pairs of interest than the requested minimum trails per "
                f"configuration. Changing min_config_calls from {self._min_config_calls} to {len(is_keys)}"
            )
            self._min_config_calls = len(is_keys)

        # What if there are already trials in the runhistory? Should we queue them up?
        # Because they are part of the runhistory, they might be selected as incumbents. However, they are not
        # intensified because they are not part of the queue. We could add them here to incorporate them in the
        # intensification process.
        # Idea: Add all configs to queue (if it is an incumbent it is removed automatically later on)
        # N=1 is enough here as it will increase automatically in the iterations if the configuration is worthy
        # Note: The incumbents are updated once the runhistory is set (see abstract intensifier)
        # Note 2: If the queue was restored, we don't want to go in here (queue is restored)
        if len(self._queue) == 0:
            for config in rh.get_configs():
                hash = get_config_hash(config)
                self._queue.append((config, self._min_config_calls))
                logger.info(f"Added config {hash} from runhistory to the intensifier queue.")

        fails = -1
        while True:
            fails += 1

            # Some criteria to stop the intensification if nothing can be intensified anymore
            if fails > self._retries:
                logger.error("Intensifier could not find any new trials.")
                return

            # Some configs from the runhistory
            running_configs = rh.get_running_configs()
            rejected_configs = self.get_rejected_configs()

            # Now we get the incumbents sorted by number of trials
            # Also, incorporate ``get_incumbent_instance_seed_budget_keys`` here because challengers are only allowed to
            # sample from the incumbent's instances
            incumbents = self.get_incumbents(sort_by="num_trials")
            incumbent_isb_keys = self.get_incumbent_instance_seed_budget_keys()  # Intersection

            # Check if configs in queue are still running
            all_configs_running = True
            for config, _ in self._queue:
                if config not in running_configs:
                    all_configs_running = False
                    break

            if len(self._queue) == 0 or all_configs_running:  # Incumbents
                if len(self._queue) == 0:
                    logger.debug("Queue is empty:")
                else:
                    logger.debug("All configs in the queue are running:")

                if len(incumbents) == 0:
                    logger.debug("--- No incumbent to intensify.")

                for incumbent in incumbents:
                    # Instances of this particular incumbent
                    individual_incumbent_isb_keys = rh.get_instance_seed_budget_keys(incumbent)
                    incumbent_hash = get_config_hash(incumbent)

                    # We don't want to intensify an incumbent which is either still running or rejected
                    if incumbent in running_configs:
                        logger.debug(
                            f"--- Skipping intensifying incumbent {incumbent_hash} because it has trials pending."
                        )
                        continue

                    if incumbent in rejected_configs:
                        # This should actually not happen because if a config is rejected the incumbent should
                        # have changed
                        # However, we just keep it here as sanity check
                        logger.debug(f"--- Skipping intensifying incumbent {incumbent_hash} because it was rejected.")
                        continue

                    # If incumbent was evaluated on all incumbent instance intersections but was not evaluated on
                    # the differences, we have to add it here
                    incumbent_isb_key_differences = self.get_incumbent_instance_seed_budget_key_differences()

                    # We set shuffle to false because we first want to evaluate the incumbent instances, then the
                    # differences (to make the instance-seed keys for the incumbents equal again)
                    trials = self._get_next_trials(
                        incumbent,
                        from_keys=incumbent_isb_keys + incumbent_isb_key_differences,
                        shuffle=False,
                    )

                    # If we don't receive any trials, then we try it randomly with any other because we want to
                    # intensify for sure
                    if len(trials) == 0:
                        logger.debug(
                            f"--- Incumbent {incumbent_hash} was already evaluated on all incumbent instances "
                            "and incumbent instance differences so far. Looking for new instances..."
                        )
                        trials = self._get_next_trials(incumbent)
                        logger.debug(f"--- Randomly found {len(trials)} new trials.")

                    if len(trials) > 0:
                        fails = -1
                        logger.debug(
                            f"--- Yielding trial {len(individual_incumbent_isb_keys) + 1} of "
                            f"{self._max_config_calls} from incumbent {incumbent_hash}..."
                        )
                        yield trials[0]
                        logger.debug(f"--- Finished yielding for config {incumbent_hash}.")

                        # We break here because we only want to intensify one more trial of one incumbent
                        # intensify until the incumbents are all of equal size (N+1 of biggest incumbent)
                        break
                    else:
                        # assert len(incumbent_isb_keys) == self._max_config_calls
                        logger.debug(
                            f"--- Skipped intensifying incumbent {incumbent_hash} because no new trials have "
                            "been found. Evaluated "
                            f"{len(individual_incumbent_isb_keys)}/{self._max_config_calls} trials."
                        )

                # For each intensification of the incumbent, we also want to intensify the next configuration
                # We simply add it to the queue and intensify it in the next iteration
                try:
                    config = next(self.config_generator)
                    config_hash = get_config_hash(config)
                    self._queue.append((config, self._min_config_calls))
                    logger.debug(f"--- Added a new config {config_hash} to the queue.")

                    # If we added a new config, then we did something in this iteration
                    fails = -1
                except StopIteration:
                    # We stop if we don't find any configuration anymore
                    logger.warning(
                        "If you assume your configspace was not yet exhausted, try to "
                        "increase the number of retries in the config selector."
                    )
                    return
                except ConfigurationSpaceExhaustedException:
                    logger.info(
                        "Configuration space exhausted. No further challenger configurations "
                        "can be generated. Finishing optimization"
                    )
                    return
            else:
                logger.debug("Start finding a new challenger in the queue:")
                for i, (config, N) in enumerate(self._queue.copy()):
                    config_hash = get_config_hash(config)

                    # If the config is still running, we ignore it and head to the next config
                    if config in running_configs:
                        logger.debug(f"--- Config {config_hash} is still running. Skipping this config in the queue...")
                        continue

                    # We want to get rid of configs in the queue which are rejected
                    if config in rejected_configs:
                        logger.debug(f"--- Config {config_hash} was removed from the queue because it was rejected.")
                        self._queue.remove((config, N))
                        continue

                    # We don't want to intensify an incumbent here
                    if config in incumbents:
                        logger.debug(f"--- Config {config_hash} was removed from the queue because it is an incumbent.")
                        self._queue.remove((config, N))
                        continue

                    logger.debug(f"--- Config {config_hash} origin ({config.origin})")

                    # And then we yield as many trials as we specified N
                    # However, only the same instances as the incumbents are used
                    isk_keys: list[InstanceSeedBudgetKey] | None = None
                    if len(incumbent_isb_keys) > 0:
                        isk_keys = incumbent_isb_keys

                    # TODO: What to do if there are no incumbent instances? (Use-case: call multiple asks)

                    trials = self._get_next_trials(config, N=N, from_keys=isk_keys)
                    if len(trials) == 0:
                        # We remove the config and do not add it back to the queue.
                        self._queue.remove((config, N))
                        logger.debug(
                            f"--- No trails to evaluate for config {config_hash}. "
                            f"Removed config {config_hash} with N={N} from queue."
                        )
                    else:
                        logger.debug(f"--- Yielding {len(trials)} trials to evaluate config {config_hash}...")
                        for trial in trials:
                            # We need to check if the configuration has been rejected!
                            if config in self.get_rejected_configs():
                                logger.debug(f"--- {config_hash} was rejected so we do not run any more trials")
                                break
                            fails = -1
                            yield trial

                        logger.debug(f"--- Finished yielding for config {config_hash}.")

                        # Now we have to remove the config
                        self._queue.remove((config, N))
                        logger.debug(f"--- Removed config {config_hash} with N={N} from queue.")

                        # Finally, we add the same config to the queue with a higher N
                        # If the config was rejected by the runhistory, then it's been removed in the next iteration
                        if N < self._max_config_calls and config not in self.get_rejected_configs():
                            new_pair = (config, N * 2)
                            if new_pair not in self._queue:
                                logger.debug(
                                    f"--- Doubled trials of config {config_hash} to N={N*2} and added it to the queue "
                                    "again."
                                )
                                self._queue.append((config, N * 2))

                                # Also reset fails here
                                fails = -1
                            else:
                                logger.debug(f"--- Config {config_hash} with N={N*2} is already in the queue.")

                    # If we are at this point, it really is important to break because otherwise, we would intensify
                    # all configs in the queue in one iteration
                    break

    def _check_for_intermediate_comparison(self, config: Configuration) -> bool:
        """Checks if the configuration should be evaluated against the incumbent while it
        did not run on all the trails the incumbents did. By default this triggers when all N trials of the current
        round have completed. The earliest comparison therefore happens after ``min_config_calls`` trials.

        Parameters
        ----------
        config: Configuration

        Returns
        -------
        A boolean which decides if the current configuration should be compared against the incumbent.
        """
        config_isb_keys = self.get_instance_seed_budget_keys(config)
        config_hash = get_config_hash(config)

        if (
            self.uses_cutoffs and len(config_isb_keys) > 0
        ):  # if we are in a runtime setting we definitely want to do intermediate comparisons
            return True

        # Find N in _queue
        N = None
        for c, cn in self._queue:
            if config == c:
                N = cn
                break

        if N is None:
            logger.debug(f"This should not happen, but config {config_hash} is not in the queue.")
            return False

        return len(config_isb_keys) == N

    def _get_next_trials(
        self,
        config: Configuration,
        *,
        N: int | None = None,
        from_keys: list[InstanceSeedBudgetKey] | None = None,
        shuffle: bool = True,
    ) -> list[TrialInfo]:
        """Returns the next trials of the configuration based on ``get_trials_of_interest``. If N is specified,
        maximum N trials are returned but not necessarily all of them (depending on evaluated already or still running).

        Parameters
        ----------
        N : int | None, defaults to None
            The maximum number of trials to return. If None, all trials (``max_config_calls``) are returned.
            Running and evaluated trials are counted in.
        from_keys : list[InstanceSeedBudgetKey], defaults to None
            Only instances from the list are considered for the trials.
        shuffle : bool, defaults to True
            Shuffles the trials in groups. First, all instances are shuffled, then all seeds.
        """
        rh = self.runhistory
        is_keys = self.get_instance_seed_keys_of_interest()

        # Create trials from the instance seed pairs
        # trials: list[TrialInfo] = []
        # for is_key in is_keys:
        #    trials.append(TrialInfo(config=config, instance=is_key.instance, seed=is_key.seed))

        # Keep ``from_keys`` trials only
        if from_keys is not None:
            valid_is_keys = [key.get_instance_seed_key() for key in from_keys]
            for is_key in is_keys.copy():
                if is_key not in valid_is_keys:
                    is_keys.remove(is_key)

        # Counter is important to actually subtract the number of trials that are already evaluated/running
        # Otherwise, evaluated/running trials are not considered
        # Example: max_config_calls=16, N=8, 2 trials are running, 2 trials are evaluated, 4 trials are pending
        # Without a counter, we would return 8 trials because there are still so many trials left open
        # With counter, we would return only 4 trials because 4 trials are already evaluated/running
        counter = 0

        # Now we actually have to check whether the trials have been evaluated already
        evaluated_isb_keys = rh.get_instance_seed_budget_keys(config, highest_observed_budget_only=False)
        for isb_key in evaluated_isb_keys:
            is_key = isb_key.get_instance_seed_key()
            if is_key in is_keys:
                counter += 1
                is_keys.remove(is_key)

        # It's also important to remove running trials from the selection (we don't want to queue them again)
        running_trials = rh.get_running_trials(config)
        for trial in running_trials:
            is_key = trial.get_instance_seed_key()
            if is_key in is_keys:
                counter += 1
                is_keys.remove(is_key)

        if shuffle:
            is_keys = self._reorder_instance_seed_keys(is_keys)

        # Return only N trials
        if N is not None:
            N = N - counter
            if len(is_keys) > N:
                is_keys = is_keys[:N]

        # Now we convert to trials
        trials: list[TrialInfo] = []
        for is_key in is_keys:
            trials.append(TrialInfo(config=config, instance=is_key.instance, seed=is_key.seed))

        if self.uses_cutoffs and bool(trials):
            # We need to adapt the budget to the runtime cutoff
            cutoffs = [self._get_adaptivecapping_budget(t.config, on_keys=is_keys) for t in trials]

            # convert existing trials to new trials with adapted budget
            trials = [
                TrialInfo(config=t.config, instance=t.instance, seed=t.seed, additional_info={"cutoff": b})
                for b, t in zip(cutoffs, trials)
            ]

        return trials

    def _get_adaptivecapping_budget(
        self,
        challenger: Configuration,
        on_keys: list[InstanceSeedKey],
    ) -> float:
        """Adaptive capping: Compute cutoff based on cost so far used for incumbent and reduce
        cutoff for next run of challenger accordingly.

        Warning:
        For concurrent runs, the budget will be determined for a challenger x instance
        combination at the moment the challenger is considered for the instance, ignorant of
        the runtime cost of the currently running instances of the same configuration.

        !Only applicable if the objective is runtime (Unchecked)

        !Only applicable in single-objective scenarios (Checked)

        Parameters
        ----------
        challenger : Configuration
            Configuration which challenges incumbent

        inc_sum_cost: float
            Sum of runtimes of all incumbent runs

        Returns
        -------
        cutoff: float
            Adapted cutoff
        """
        # cost used by challenger for going over all its runs
        # should be subset of runs of incumbent (not checked for efficiency
        # reasons)

        incumbents = self.get_incumbents(sort_by="num_trials")
        if len(incumbents) == 0:
            return float(self._scenario.runtime_cutoff) if self._scenario.runtime_cutoff is not None else float("inf")

        if len(incumbents) > 1:
            warnings.warn(
                "Adaptive capping is not supported for scenarios with multiple simultaneous incumbents, e.g., "
                "multi-objective scenarios"
            )
            raise NotImplementedError("Adaptive capping is not supported for scenarios with multiple incumbents")

        raw_costs = self.runhistory.get_costs(incumbents[0])
        inc_sum_cost_unchecked = CostTransformer.sum(raw_costs)
        if isinstance(inc_sum_cost_unchecked, list):
            raise TypeError(
                "Incumbent sum cost should be a single value and not a list, as adaptive capping is not "
                "supported for scenarios with multiple objectives."
            )
        else:
            inc_sum_cost: float = inc_sum_cost_unchecked

        # original logic for get_runs_for_config:
        # https://github.com/automl/SMAC3/blob/f1d2aa2ea3b6ad4075550af69e3300f19411a5ea/smac/runhistory/runhistory.py#L772
        if incumbents[0] == challenger:
            # initially when the queue is empty, the incumbent is intensified, then the cutoff
            # must be the runtime minus the already spent budget on the incumbent across
            # instances.
            if self._scenario.runtime_cutoff is not None:
                cutoff = self._scenario.runtime_cutoff - inc_sum_cost
            else:
                cutoff = float("inf")
            if cutoff < 0:
                warnings.warn(f"Proposed cutoff for the incumbent is negative: {cutoff}. " f"Setting cutoff to 0.")
                cutoff = 0
        else:
            # get all runs of the challenger
            chall_inst_seeds = self.runhistory.get_instance_seed_budget_keys(challenger)

            # filtered incumbent cost; i.e. only the runtime of the subset of those instance the
            # challenger will be racing on (before moving to the next subset of instances 2**N).
            inc_id = self.runhistory.get_config_id(incumbents[0])
            inc_isb = self.runhistory.get_instance_seed_budget_keys(incumbents[0])

            combined_list: list[Union[InstanceSeedKey, InstanceSeedBudgetKey]] = [*on_keys, *chall_inst_seeds]
            current_inc_isb = [
                key for key in inc_isb if any(k.instance == key.instance and k.seed == key.seed for k in combined_list)
            ]

            # Instance grouped costs over seeds
            instance_costs = defaultdict(list)
            for key in current_inc_isb:
                k = TrialKey(config_id=inc_id, instance=key.instance, seed=key.seed, budget=key.budget)
                instance_costs[key.instance].append(self.runhistory._data[k].cost)

            if any(len(costs) > 1 for costs in instance_costs.values()):
                warnings.warn(
                    "The incumbent has been seen on multiple seeds per instance. "
                    "For adaptive capping, the cost will be calculated by the average cost "
                    "over seeds. Should the challenger be evaluated on multiple seeds, "
                    "we would need to imagine it hadn't for calculating the used budget so far!"
                    "This is not supported yet."
                )
            # Calculate mean cost for each instance across seeds and sum them up to determine the total incumbent cost
            inc_sum_cost = 0
            for costs in instance_costs.values():
                if not isinstance(costs[0], list):
                    average_instance_cost = np.array(costs).mean()
                    inc_sum_cost += average_instance_cost
                else:
                    raise TypeError()

            # compute the already used runtime for the challenger across instances
            raw_costs = self.runhistory.get_costs(challenger, chall_inst_seeds)
            chal_sum_cost = CostTransformer.sum(raw_costs)
            assert type(chal_sum_cost) == float

            if self._scenario.runtime_cutoff is not None:
                if self._scenario.adaptive_capping_slackfactor is not None:
                    cutoff = min(
                        self._scenario.runtime_cutoff,
                        inc_sum_cost * self._scenario.adaptive_capping_slackfactor - chal_sum_cost,
                    )
                else:
                    cutoff = min(self._scenario.runtime_cutoff, inc_sum_cost - chal_sum_cost)
            else:
                cutoff = inc_sum_cost - chal_sum_cost

        return cutoff
