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


@pytest.mark.parametrize("captures", [True, False])
@pytest.mark.parametrize("metric", [Metric.ABSOLUTE_EMD, Metric.CIRCADIAN_EMD])
def test_hour_scores_from_observer_and_csv_match(tmp_path, monkeypatch, captures, metric):
    import numpy as np
    import pandas as pd
    from pix_framework.io.event_log import PROSIMOS_LOG_IDS as ids
    from simod.simulation import prosimos

    epoch = pd.Timestamp("2024-01-01T01:30:00+01:30")
    offsets = np.array([[0, 3_599_999_999], [3_600_000_000, 7_200_000_000]])
    log = pd.DataFrame({
        ids.case: [0, 1], ids.activity: ["A", "B"], ids.resource: ["R", "R"],
        ids.start_time: epoch + pd.to_timedelta(offsets[:, 0], unit="us"),
        ids.end_time: epoch + pd.to_timedelta(offsets[:, 1], unit="us"),
    })

    def simulate(**kwargs):
        log.to_csv(kwargs["log_out_path"], index=False)
        if captures:
            kwargs["log_time_observer"](epoch, offsets)

    monkeypatch.setattr(prosimos, "run_simulation", simulate)
    if captures:
        monkeypatch.setattr(prosimos, "read_csv_log", lambda *a, **kw: pytest.fail("unexpected CSV reread"))
    validation = log.copy()
    for column in [ids.start_time, ids.end_time]:
        validation[column] = validation[column].dt.tz_convert("UTC") - pd.Timedelta(hours=3)
    score = prosimos.simulate_and_evaluate(
        tmp_path / "model", tmp_path / "params", tmp_path, 2, epoch, validation, ids, [metric]
    )[0]
    from simod.metrics import compute_metric
    expected = compute_metric(metric, validation, ids, log.assign(**{
        ids.start_time: log[ids.start_time].dt.tz_convert("UTC"), ids.end_time: log[ids.end_time].dt.tz_convert("UTC")
    }), ids)
    assert score["distance"] == pytest.approx(expected)


def test_seeded_replications_are_reproducible_and_isolated(monkeypatch):
    import random
    from types import SimpleNamespace

    import numpy as np
    from simod.simulation import prosimos

    def draw(settings):
        return random.random(), np.random.random()

    monkeypatch.setattr(prosimos, "_simulate", draw)
    before = random.getstate(), np.random.get_state()
    first = prosimos.simulate(SimpleNamespace(seed=31))
    assert first == prosimos.simulate(SimpleNamespace(seed=31))
    assert first != prosimos.simulate(SimpleNamespace(seed=32))
    assert random.getstate() == before[0]
    after = np.random.get_state()
    assert np.array_equal(after[1], before[1][1])
    assert after[2:] == before[1][2:]
