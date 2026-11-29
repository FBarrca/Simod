"""Budgeted search over Simod's discovery settings."""

from itertools import product
from math import inf, isfinite, prod

import numpy as np
from cimba.optimize import DifferentialEvolution

STATUS_OK = "ok"
STATUS_FAIL = "fail"


class MiningSpace:
    """Lists select categories, tuples bound continuous parameters, and scalars are fixed."""

    def __init__(self, settings):
        self.fixed = {}
        self.dimensions = {}
        for key, value in settings.items():
            if isinstance(value, (list, tuple)):
                if not value:
                    raise ValueError(f"Empty search domain for {key}")
                if isinstance(value, list):
                    value = list(dict.fromkeys(value))
                if len(value) > 1 and value[0] != value[-1]:
                    self.dimensions[key] = value
                    continue
                value = value[0]
            self.fixed[key] = value
        self.integrality = [isinstance(domain, list) for domain in self.dimensions.values()]
        self.bounds = [(0, len(d) - 1) if isinstance(d, list) else d for d in self.dimensions.values()]

    def decode(self, vector):
        params = self.fixed.copy()
        for (key, domain), coordinate in zip(self.dimensions.items(), vector):
            params[key] = domain[round(coordinate)] if isinstance(domain, list) else float(coordinate)
        return params


def search(settings, evaluate, budget, *, rng=None):
    """Return actual trial records with their parameters and the best successful trial."""
    if budget < 1:
        raise ValueError("Mining needs at least one iteration")
    space = MiningSpace(settings)
    trials = []
    scores = {}

    def score(params):
        key = tuple(params.items())
        if key not in scores and len(trials) < budget:
            result = evaluate(params)
            trials.append(dict(result, params=params))
            loss = result["loss"]
            scores[key] = loss if result["status"] == STATUS_OK and isfinite(loss) else inf
        return scores.get(key, inf)

    domains = list(space.dimensions.values())
    if all(space.integrality) and prod(map(len, domains)) <= budget:
        for values in product(*domains):
            score(space.fixed | dict(zip(space.dimensions, values)))
    else:
        # The objective discovers a fresh BPMN model per candidate. Use Cimba's
        # vectorized DE driver with Simod's discovery and log-distance objective.
        popsize = max(1, min(15, budget // (4 * len(domains))))
        optimizer = DifferentialEvolution(popsize=popsize, maxiter=budget)
        options = optimizer.resolved(len(domains), replications=1, workers=1)
        optimizer.search(
            space,
            lambda vectors: np.array([score(space.decode(vector)) for vector in vectors]),
            np.random.default_rng(rng),
            settings=options,
            callback=lambda intermediate_result: len(trials) >= budget,
        )

    successful = [trial for trial in trials if trial["status"] == STATUS_OK and isfinite(trial["loss"])]
    if not successful:
        raise RuntimeError("All mining candidates failed. See the iteration output for details.")
    return trials, min(successful, key=lambda trial: trial["loss"])
