"""Benchmark Cimba optimization on the LoanApp fixture against independent candidate evaluations."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import yaml
from pix_framework.discovery.case_arrival import discover_case_arrival_model
from pix_framework.discovery.resource_model import discover_resource_model
from pix_framework.discovery.resource_calendar_and_performance.calendar_discovery_parameters import CalendarDiscoveryParameters
from pix_framework.discovery.gateway_probabilities import compute_gateway_probabilities, GatewayProbabilitiesDiscoveryMethod
from pix_framework.io.bpm_graph import BPMNGraph
from pix_framework.io.event_log import DEFAULT_XES_IDS as IDS

from simod.case_arrival import optimizer as arrival
from simod.resource_model.optimizer import ResourceModelOptimizer
from simod.settings.resource_model_settings import ResourceModelSettings
from simod.event_log.event_log import EventLog
from simod.settings.case_arrival_settings import CaseArrivalSettings
from simod.simulation.parameters.BPS_model import BPSModel

ASSETS = Path(__file__).resolve().parents[1] / "tests/assets"


def run(stage):
    log = EventLog.from_path(ASSETS / "LoanApp_simplified.csv.gz", IDS)
    train = log.train_partition
    model = BPSModel(process_model=ASSETS / "LoanApp_simplified.bpmn",
                     resource_model=discover_resource_model(train, IDS, CalendarDiscoveryParameters()))
    model.gateway_probabilities = compute_gateway_probabilities(
        train, IDS, BPMNGraph.from_bpmn_path(model.process_model), GatewayProbabilitiesDiscoveryMethod.DISCOVERY
    )
    if stage == "resources":
        model.case_arrival_model = discover_case_arrival_model(train, IDS)
        benchmark_resources(log, model)
        return
    settings = CaseArrivalSettings()
    with TemporaryDirectory(dir=".") as root, patch("simod.simulation.prosimos.cpu_count", 1):
        base = Path(root)
        warm = arrival.CaseArrivalOptimizer(log, model, settings, base)
        warm._hyperopt_iteration({"outlier_threshold": 20.0})
        opt = arrival.CaseArrivalOptimizer(log, model, settings, base)
        start = perf_counter()
        with patch.object(arrival, "simulate_and_evaluate", wraps=arrival.simulate_and_evaluate) as calls:
            np.random.seed(42)
            winner = opt.run()
        seconds = perf_counter() - start
        reference = arrival.CaseArrivalOptimizer(log, model, settings, base)
        def refit(params):
            np.random.seed(42)
            return discover_case_arrival_model(train, IDS, outlier_threshold=params.outlier_threshold)
        start = perf_counter()
        with patch.object(reference, "_discover_case_arrival_model", side_effect=refit):
            for trial in opt.trials:
                reference._evaluations.clear()
                other = reference._hyperopt_iteration(trial["params"])
                assert other["status"] == trial["status"] == "ok" and other["loss"] == trial["loss"]
                for file in [*trial["output_dir"].glob("simulated_log_*.csv"),
                             trial["output_dir"] / (log.process_name + ".json")]:
                    assert file.read_bytes() == (other["output_dir"] / file.name).read_bytes()
        print(json.dumps(dict(candidates=len(opt.trials), fits=len(opt._distributions),
                              simulations=sum(c.kwargs["num_simulations"] for c in calls.call_args_list),
                              independent_simulations=len(opt.trials)*settings.num_evaluations_per_iteration,
                              optimized_seconds=seconds, independent_seconds=perf_counter()-start,
                              winner=winner.outlier_threshold)), flush=True)


def benchmark_resources(log, model):
    config = ASSETS.parents[1] / "resources/config/configuration_example.yml"
    settings = ResourceModelSettings.from_dict(yaml.safe_load(config.read_text())["resource_model"])
    with TemporaryDirectory(dir=".") as root, patch("simod.simulation.prosimos.cpu_count", 1):
        base = Path(root)
        warm = ResourceModelOptimizer(log, model, settings, base)
        warm._hyperopt_iteration(dict(granularity=60, confidence=.6, support=.1, participation=.4))
        np.random.seed(42)
        start = perf_counter()
        opt = ResourceModelOptimizer(log, model, settings, base)
        opt.run()
        optimized = perf_counter() - start
        np.random.seed(42)
        start = perf_counter()
        ref = ResourceModelOptimizer(log, model, settings, base)
        def refit(params):
            return discover_resource_model(log.train_partition, IDS, params)
        with patch.object(ref, "_discover_resource_model", side_effect=refit), patch(
            "simod.simulation.prosimos._validation_hours", return_value=None
        ):
            for trial in opt.trials:
                other = ref._hyperopt_iteration(trial["params"])
                assert other["status"] == trial["status"] == "ok"
                assert np.isclose(other["loss"], trial["loss"], atol=1e-12, rtol=0)
                for path in [*trial["output_dir"].glob("simulated_log_*.csv"),
                             trial["output_dir"] / (log.process_name + ".json")]:
                    assert path.read_bytes() == (other["output_dir"] / path.name).read_bytes()
        print(json.dumps(dict(candidates=len(opt.trials), simulations=len(opt.trials)*settings.num_evaluations_per_iteration,
                              optimized_seconds=optimized, independent_seconds=perf_counter()-start)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["arrivals", "resources"])
    run(parser.parse_args().stage)
