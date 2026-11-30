"""Benchmark continuous F1 optimization and independently verify the sampled candidates."""
import hashlib
import json
import random
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
from pix_framework.discovery.case_arrival import discover_case_arrival_model
from pix_framework.discovery.resource_calendar_and_performance.calendar_discovery_parameters import CalendarDiscoveryParameters
from pix_framework.discovery.resource_model import discover_resource_model
from pix_framework.io.event_log import PROSIMOS_LOG_IDS as IDS

from simod.control_flow import optimizer as control
from simod.data_attributes.discovery import discover_data_attributes
from simod.event_log.event_log import EventLog
from simod.settings.control_flow_settings import ControlFlowSettings
from simod.simulation.parameters.BPS_model import BPSModel

ASSETS = Path(__file__).resolve().parents[1] / "tests/assets/branch_rules"


def run():
    random.seed(42)
    np.random.seed(42)
    ids = replace(IDS, enabled_time="enable_time")
    log = EventLog.from_path(ASSETS / "xor_5.csv.gz", ids)
    train = log.train_partition
    globals_, cases, events = discover_data_attributes(train, ids)
    model = BPSModel(process_model=ASSETS / "xor.bpmn", case_attributes=cases, global_attributes=globals_,
                     event_attributes=events, case_arrival_model=discover_case_arrival_model(train, ids),
                     resource_model=discover_resource_model(train, ids, CalendarDiscoveryParameters()))
    settings = ControlFlowSettings.from_dict(dict(discover_branch_rules=True, f_score=[.5, 1.],
                                                  num_iterations=10, num_evaluations_per_iteration=1,
                                                  optimization_metric="two_gram_distance"))
    def signature(trial):
        folder = trial["output_dir"]
        parameters = json.loads((folder / (log.process_name + ".json")).read_text())
        return (parameters.get("branch_rules"), trial["loss"],
                hashlib.sha256((folder / "simulated_log_0.csv").read_bytes()).hexdigest())

    with TemporaryDirectory(dir=".") as root:
        base = Path(root)
        warmup = control.ControlFlowOptimizer(log, model, settings, base)
        warmup._hyperopt_iteration(dict(f_score=.7, gateway_probabilities_method="discovery"))

        optimizer = control.ControlFlowOptimizer(log, model, settings, base)
        start = perf_counter()
        with patch.object(control, "simulate_and_evaluate", wraps=control.simulate_and_evaluate) as simulations:
            winner = optimizer.run()
        optimized_seconds = perf_counter() - start
        actual_runs = sum(call.kwargs["num_simulations"] for call in simulations.call_args_list)

        reference = control.ControlFlowOptimizer(log, model, settings, base)
        simulate = control.simulate_and_evaluate

        def independent(**kwargs):
            kwargs["seeds"] = [settings.threshold_seed]
            return simulate(**kwargs)

        start = perf_counter()
        with patch.object(reference, "_sweeping_f_score", return_value=False), patch.object(
            control, "simulate_and_evaluate", side_effect=independent
        ) as references:
            reference_trials = [reference._hyperopt_iteration(t["params"]) for t in optimizer.trials]
        reference_seconds = perf_counter() - start
        for trial, expected in zip(optimizer.trials, reference_trials, strict=True):
            assert trial["status"] == expected["status"] == "ok"
            assert signature(trial) == signature(expected)
        best_index = min(range(len(reference_trials)), key=lambda i: reference_trials[i]["loss"])
        assert winner.f_score == optimizer.trials[best_index]["params"]["f_score"]
        print(json.dumps(dict(candidates=len(optimizer.trials), simulations=actual_runs, fits=len(optimizer._rule_fits),
                              independent_simulations=references.call_count, independent_seconds=reference_seconds,
                              optimized_seconds=optimized_seconds, best_cutoff=winner.f_score,
                              best_loss=reference_trials[best_index]["loss"])), flush=True)


if __name__ == "__main__":
    run()
