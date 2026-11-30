import multiprocessing
import random
import shutil
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor as Pool
from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from pix_framework.io.event_log import PROSIMOS_LOG_IDS, EventLogIDs, read_csv_log
from prosimos.simulation_engine import run_simulation
from prosimos.warning_logger import warning_logger

from simod.cli_formatter import print_message, print_notice, print_warning
from simod.metrics import compute_metric, ngram_counts, ngram_distance
from ..settings.common_settings import Metric

cpu_count = multiprocessing.cpu_count()
_worker_pool = ContextVar("simulation_worker_pool", default=None)


@contextmanager
def mining_workers():
    """Reuse compiled workers across candidates and stages for the duration of a mining run."""
    with ExitStack() as stack:
        token = _worker_pool.set((stack, {}))
        try:
            yield
        finally:
            _worker_pool.reset(token)


@contextmanager
def simulation_workers(repetitions):
    count = min(repetitions, cpu_count)
    if count < 1:
        raise ValueError("At least one simulation is required")
    if count == 1:
        yield None
        return
    with mining_workers() if _worker_pool.get() is None else nullcontext():
        stack, pools = _worker_pool.get()
        if count not in pools:
            # Release the previous stage's workers before changing pool size.
            stack.close()
            pools.clear()
            pools[count] = stack.enter_context(Pool(count, mp_context=multiprocessing.get_context("spawn")))
        yield pools[count]


def _map_repetitions(fn, args):
    with simulation_workers(len(args)) as pool:
        return list(map(fn, args) if pool is None else pool.map(fn, args))


@dataclass
class ProsimosSettings:
    """
    Configuration settings for running a Prosimos simulation.

    Attributes
    ----------
    bpmn_path : :class:`pathlib.Path`
        Path to the BPMN process model.
    parameters_path : :class:`pathlib.Path`
        Path to the Prosimos simulation parameters JSON file.
    output_log_path : :class:`pathlib.Path`
        Path to store the generated simulation log.
    num_simulation_cases : int
        Number of cases to simulate.
    simulation_start : :class:`pandas.Timestamp`
        Start timestamp for the simulation.
    """

    bpmn_path: Path
    parameters_path: Path
    output_log_path: Path
    num_simulation_cases: int
    simulation_start: pd.Timestamp
    capture_hours: bool = False
    seed: int | None = None


def simulate(settings: ProsimosSettings):
    if settings.seed is None:
        return _simulate(settings)
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        random.seed(settings.seed)
        np.random.seed(settings.seed % 2**32)
        return _simulate(settings)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _simulate(settings: ProsimosSettings):
    """
    Runs a Prosimos simulation with the provided settings.

    Parameters
    ----------
    settings : :class:`ProsimosSettings`
        Configuration settings containing paths and parameters for the simulation.

    Notes
    -----
    - The function prints the simulation settings and invokes `run_simulation()`.
    - The labels of the start event, end event, and event timers are**not** recorded to the output log.
    - The simulation generates a process log stored in `settings.output_log_path`.
    """
    print_message(f"Simulation settings: {settings}")

    histogram = None

    def observe_times(epoch, offsets):
        nonlocal histogram
        start_us = pd.Timestamp(epoch).as_unit("us").asm8.view("i8")
        histogram = np.unique((start_us + offsets) // 3_600_000_000, return_counts=True)

    warning_logger.clear_warnings()
    run_simulation(
        bpmn_path=settings.bpmn_path.__str__(),
        json_path=settings.parameters_path.__str__(),
        total_cases=settings.num_simulation_cases,
        stat_out_path=None,  # No statistics
        log_out_path=settings.output_log_path.__str__(),
        starting_at=settings.simulation_start.isoformat(),
        log_time_observer=observe_times if settings.capture_hours else None,
        is_event_added_to_log=False,  # Don't add Events (start/end/timers) to output log
    )
    return histogram


def copy_simulation_outputs(source_dir, output_dir):
    for source in [*source_dir.glob("simulated_log_*.csv"), source_dir / "simulation_warnings.txt"]:
        if source.exists():
            shutil.copyfile(source, output_dir / source.name)


def simulate_and_evaluate(
    process_model_path: Path,
    parameters_path: Path,
    output_dir: Path,
    simulation_cases: int,
    simulation_start_time: pd.Timestamp,
    validation_log: pd.DataFrame,
    validation_log_ids: EventLogIDs,
    metrics: List[Metric],
    num_simulations: int = 1,
    *,
    seeds: Sequence[int] | None = None,
    validation_summary=None,
) -> List[dict]:
    """
    Simulates a process model using Prosimos multiple times and evaluates the results.

    This function runs the simulation `num_simulations` times in parallel,
    compares the generated logs with a validation log, and evaluates them using provided metrics.

    Parameters
    ----------
    process_model_path : :class:`pathlib.Path`
        Path to the BPMN process model.
    parameters_path : :class:`pathlib.Path`
        Path to the Prosimos simulation parameters JSON file.
    output_dir : :class:`pathlib.Path`
        Directory where simulated logs will be stored.
    simulation_cases : int
        Number of cases to simulate per run.
    simulation_start_time : :class:`pandas.Timestamp`
        Start timestamp for the simulation.
    validation_log : :class:`pandas.DataFrame`
        The actual event log to compare against.
    validation_log_ids : :class:`EventLogIDs`
        Column mappings for identifying events in the validation log.
    metrics : List[:class:`~simod.settings.common_settings.Metric`]
        A list of metrics used to evaluate the simulated logs.
    num_simulations : int, optional
        Number of parallel simulation runs (default is 1).

    Returns
    -------
    List[dict]
        A list of evaluation results, one for each simulated log.

    Notes
    -----
    - Uses multiprocessing to speed up simulation when `num_simulations > 1`.
    - Simulated logs are automatically compared with `validation_log`.
    """

    with simulation_workers(num_simulations):
        jobs = _simulation_jobs(
            process_model_path, num_simulations, output_dir, parameters_path, simulation_cases, simulation_start_time
        )
        if validation_summary is None:
            validation_summary = prepare_validation_summary(metrics, validation_log, validation_log_ids)
        timed = metrics in ([Metric.ABSOLUTE_EMD], [Metric.CIRCADIAN_EMD])
        reference = validation_summary if timed else None
        if seeds is not None:
            for job, seed in zip(jobs, seeds, strict=True):
                job.seed = seed
        for job in jobs:
            job.capture_hours = reference is not None
        histograms = _map_repetitions(simulate, jobs)
        if reference is not None and all(hist is not None for hist in histograms):
            if metrics == [Metric.CIRCADIAN_EMD]:
                return [{"run_num": index, "metric": Metric.CIRCADIAN_EMD,
                         "distance": _circadian_distance(reference, _weekly_counts(*hist))}
                        for index, hist in enumerate(histograms)]
            hours, counts = reference
            return [
                {"run_num": index, "metric": Metric.ABSOLUTE_EMD,
                 "distance": wasserstein_distance(hours, sim_hours, counts, sim_counts)}
                for index, (sim_hours, sim_counts) in enumerate(histograms)
            ]
        return evaluate_logs(metrics, [job.output_log_path for job in jobs], validation_log, validation_log_ids,
                             validation_summary=validation_summary)


def prepare_validation_summary(metrics, log, ids):
    if metrics in ([Metric.TWO_GRAM_DISTANCE], [Metric.THREE_GRAM_DISTANCE]):
        if not log[ids.activity].isna().any() and not isinstance(log[ids.case].dtype, pd.CategoricalDtype):
            return ngram_counts(log, ids, 2 if metrics == [Metric.TWO_GRAM_DISTANCE] else 3)
    if metrics in ([Metric.CIRCADIAN_EMD], [Metric.ABSOLUTE_EMD]):
        histogram = _validation_hours(log, ids)
        if histogram is not None and metrics == [Metric.CIRCADIAN_EMD]:
            return _weekly_counts(*histogram)
        return histogram
    return None


def _weekly_counts(hours, counts):
    # The Unix epoch started on Thursday; Monday is weekday zero.
    return np.bincount((hours + 72) % 168, weights=counts, minlength=168).reshape(7, 24)


def _circadian_distance(reference, simulated):
    distances = []
    for observed, generated in zip(reference, simulated):
        if observed.any() and generated.any():
            # Wasserstein distance on a unit-spaced hour axis is the L1 distance between CDFs.
            distances.append(np.abs(np.cumsum(observed / observed.sum() - generated / generated.sum())[:-1]).sum())
        else:
            distances.append(23.0 if observed.any() or generated.any() else 0.0)
    return float(np.mean(distances))


def _validation_hours(log, ids):
    times = pd.concat([log[ids.start_time], log[ids.end_time]], ignore_index=True)
    # The reference metric floors its origin in local time. Simod reads logs in UTC.
    if not isinstance(times.dtype, pd.DatetimeTZDtype) or str(times.dt.tz) != "UTC":
        return None
    if times.empty or times.isna().any():
        return None
    return np.unique(times.dt.as_unit("us").array.asi8 // 3_600_000_000, return_counts=True)


def simulate_in_parallel(
    process_model_path: Path,
    num_simulations: int,
    output_dir: Path,
    parameters_path: Path,
    simulation_cases: int,
    simulation_start_time: pd.Timestamp,
) -> List[Path]:
    """
    Simulates a process model using Prosimos num_simulations times in parallel.

    :param process_model_path: Path to the BPMN model.
    :param num_simulations: Number of simulations to run in parallel. Default: 1. Each simulation produces a log.
    :param output_dir: Path to the output directory for simulated logs.
    :param parameters_path: Path to the Prosimos parameters.
    :param simulation_cases: Number of cases to simulate.
    :param simulation_start_time: Start time of the simulation.
    :return: Paths to the simulated logs.
    """
    jobs = _simulation_jobs(
        process_model_path, num_simulations, output_dir, parameters_path, simulation_cases, simulation_start_time
    )
    _map_repetitions(simulate, jobs)
    return [job.output_log_path for job in jobs]


def _simulation_jobs(process_model_path, num_simulations, output_dir, parameters_path, simulation_cases,
                     simulation_start_time):
    w_count = min(num_simulations, cpu_count)

    simulation_arguments = [
        ProsimosSettings(
            bpmn_path=process_model_path,
            parameters_path=parameters_path,
            output_log_path=output_dir / f"simulated_log_{rep}.csv",
            num_simulation_cases=simulation_cases,
            simulation_start=simulation_start_time,
        )
        for rep in range(num_simulations)
    ]

    print_notice(f"Simulating {len(simulation_arguments)} times with {w_count} workers")

    return simulation_arguments


def evaluate_logs(
    metrics: List[Metric],
    simulation_log_paths: List[Path],
    validation_log: pd.DataFrame,
    validation_log_ids: EventLogIDs,
    *,
    validation_summary=None,
) -> List[dict]:
    """
    Calculates the evaluation metrics for the simulated logs comparing it with the validation log.
    """
    w_count = min(len(simulation_log_paths), cpu_count)

    arguments = [
        (path, index, validation_log, validation_log_ids, metrics, validation_summary) for index, path in enumerate(simulation_log_paths)
    ]
    print_notice(f"Evaluating {len(arguments)} simulated logs with {w_count} workers")
    return [measurement for run in _map_repetitions(_evaluate_log, arguments) for measurement in run]


def _evaluate_log(arguments: Tuple) -> List[dict]:
    path, index, validation_log, validation_log_ids, metrics, validation_summary = arguments
    simulated_log = read_csv_log(path, log_ids=PROSIMOS_LOG_IDS)
    simulated_log["role"] = simulated_log["resource"]
    simulated_log["source"] = "simulation"
    simulated_log["run_num"] = index
    if len(simulated_log) > 0:
        rep = simulated_log.iloc[0].run_num
    else:
        print_warning("Error with the simulation! Trying to evaluate an empty simulated log.")
        rep = -1

    measurements = []
    for metric in metrics:
        if (validation_summary is not None and metric in (Metric.TWO_GRAM_DISTANCE, Metric.THREE_GRAM_DISTANCE)
                and not simulated_log[PROSIMOS_LOG_IDS.activity].isna().any()
                and not isinstance(simulated_log[PROSIMOS_LOG_IDS.case].dtype, pd.CategoricalDtype)):
            n = 2 if metric == Metric.TWO_GRAM_DISTANCE else 3
            value = ngram_distance(validation_summary, ngram_counts(simulated_log, PROSIMOS_LOG_IDS, n))
        else:
            value = compute_metric(metric, validation_log, validation_log_ids, simulated_log, PROSIMOS_LOG_IDS)
        measurements.append({"run_num": rep, "metric": metric, "distance": value})

    return measurements
