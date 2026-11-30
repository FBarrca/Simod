"""Compare ten F1 cutoffs through the control-flow optimizer with paired simulation seeds."""
import hashlib
import json
import random
from contextlib import nullcontext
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
CUTOFFS = [.5, .6, .7, .8, .85, .9, .93, .95, .98, 1.]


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
    simulate = control.simulate_and_evaluate

    def seeded(**kwargs):
        random.seed(4217)
        np.random.seed(4217)
        return simulate(**kwargs)

    with TemporaryDirectory(dir=".") as root:
        reference = None
        for mode, cutoffs in [("warmup", [.5]), ("reference", CUTOFFS), ("sweep", CUTOFFS)]:
            base = Path(root) / mode
            base.mkdir()
            opt = control.ControlFlowOptimizer(log, model, settings, base)
            outputs = []
            start = perf_counter()
            strategy = nullcontext() if mode == "sweep" else patch.object(opt, "_sweeping_f_score", return_value=False)
            with strategy, patch.object(
                control, "simulate_and_evaluate", side_effect=seeded
            ) as simulations, patch.object(control, "discover_branch_rules", wraps=control.discover_branch_rules) as fits:
                for cutoff in cutoffs:
                    result = opt._hyperopt_iteration(dict(f_score=cutoff, gateway_probabilities_method="discovery"))
                    assert result["status"] == "ok"
                    folder = result["output_dir"]
                    params = json.loads((folder / (log.process_name + ".json")).read_text())
                    outputs.append((params.get("branch_rules"), result["loss"],
                                    hashlib.sha256((folder / "simulated_log_0.csv").read_bytes()).hexdigest()))
            elapsed = perf_counter() - start
            best = min(range(len(outputs)), key=lambda i: outputs[i][1])
            print(f"RESULT {mode}: {elapsed:.3f}s, fits={fits.call_count + len(opt._rule_fits)}, "
                  f"simulations={simulations.call_count}, best={cutoffs[best]}, loss={outputs[best][1]}", flush=True)
            if mode == "reference":
                reference = outputs
            elif mode == "sweep":
                assert outputs == reference, "Rules, scores or seeded event logs differed"


if __name__ == "__main__":
    run()
