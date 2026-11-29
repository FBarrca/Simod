from pathlib import Path

import pytest
from pix_framework.io.event_log import EventLogIDs, read_csv_log
from simod.settings.common_settings import Metric
from simod.simulation.prosimos import evaluate_logs


@pytest.mark.parametrize("parallel", [True, False])
def test_evaluate_logs(parallel, monkeypatch):
    monkeypatch.setattr("simod.simulation.prosimos.cpu_count", 2 if parallel else 1)
    metrics = [
        Metric.CIRCADIAN_EMD,
        Metric.ABSOLUTE_EMD,
        Metric.CYCLE_TIME_EMD,
        Metric.TWO_GRAM_DISTANCE,
    ]

    assets_dir = Path(__file__).parent / "assets"

    log_paths = list(assets_dir.glob("*.csv"))

    log_ids = EventLogIDs(
        case="case_id",
        activity="activity",
        resource="resource",
        start_time="start_time",
        end_time="end_time",
        enabled_time="enabled_time",
        enabling_activity="enabling_activity",
        available_time="available_time",
        estimated_start_time="estimated_start_time",
    )

    validation_log = read_csv_log(assets_dir / "validation_log.csv", log_ids)

    results = evaluate_logs(
        metrics=metrics,
        simulation_log_paths=log_paths,
        validation_log=validation_log,
        validation_log_ids=log_ids,
    )

    assert [(row["run_num"], row["metric"]) for row in results] == [
        (index, metric) for index in range(len(log_paths)) for metric in metrics
    ]
    for row in results:
        if log_paths[row["run_num"]].name == "validation_log.csv":
            assert row["distance"] == pytest.approx(0)


def test_workers_reused_across_stages_and_released_on_resize(monkeypatch):
    from unittest.mock import MagicMock
    from simod.simulation import prosimos

    small, large = MagicMock(), MagicMock()
    factory = MagicMock(side_effect=[small, large])
    monkeypatch.setattr(prosimos, "Pool", factory)
    monkeypatch.setattr(prosimos, "cpu_count", 4)
    with prosimos.mining_workers():
        with prosimos.simulation_workers(2) as first:
            pass
        with prosimos.simulation_workers(1) as serial:
            assert serial is None
        with prosimos.simulation_workers(2) as second:
            assert first is second
        with prosimos.simulation_workers(3) as third:
            assert third is not first
            small.__exit__.assert_called_once()
            large.__exit__.assert_not_called()
    large.__exit__.assert_called_once()
    assert factory.call_count == 2
    assert prosimos._worker_pool.get() is None
