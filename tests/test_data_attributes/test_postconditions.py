import json

import pandas as pd
import pytest
from pix_framework.io.event_log import PROSIMOS_LOG_IDS as IDS
from simod.data_attributes.postconditions import discover_activity_postconditions


def row(case, task, start, end, state):
    day = pd.Timestamp("2025-01-01", tz="UTC") + pd.Timedelta(days=case)
    return {IDS.case: case, IDS.activity: task, IDS.start_time: day + pd.Timedelta(minutes=start),
            IDS.end_time: day + pd.Timedelta(minutes=end), "flag": state}


@pytest.mark.parametrize("off,on", [(False, True), (0, 1), ("pending", "approved")])
def test_changes_include_unchanged_opportunities_and_later_cases(off, on):
    events = []
    for case in range(20):
        events.extend([row(case, "Open", 0, 1, off), row(case, "Review", 1, 2, on if case % 2 else off)])
    report = discover_activity_postconditions(pd.DataFrame(events).sample(frac=1, random_state=3), IDS)
    result, = json.loads(json.dumps(report, allow_nan=False))["transitions"]
    assert (result["activity"], result["before"], result["after"]) == ("Review", off, on)
    assert result["all"] == dict(opportunities=20, changes_to_target=10, unchanged=10, supporting_cases=10, rate=.5)
    assert result["validation"]["supporting_cases"] == 3
    assert result["repeated_in_later_cases"]


def test_missing_overlapping_and_tied_snapshots_are_not_writes():
    events = [
        row(0, "Open", 0, 1, "off"), row(0, "Missing", 1, 2, None), row(0, "Finish", 2, 3, "on"),
        row(1, "Open", 0, 1, "off"), row(1, "Long", 1, 8, "on"), row(1, "Short", 3, 5, "on"),
        row(2, "Open", 0, 1, "off"), row(2, "Tied", 2, 3, "on"), row(2, "Tied", 2, 3, "off"),
        row(2, "Finish", 4, 5, "on"), row(3, "First", 2, 3, "on"),
    ]
    report = discover_activity_postconditions(pd.DataFrame(events), IDS)
    assert report["transitions"] == []
    assert report["paired_snapshots"]["flag"] == 0


def test_nullable_flag_records_sets_and_clears_without_bridging_missing_data():
    events = [row(0, name, i, i + 1, state) for i, (name, state) in enumerate([
        ("Open", False), ("Set", True), ("Clear", False), ("Unknown", None), ("Later", True),
    ])]
    report = discover_activity_postconditions(pd.DataFrame(events), IDS)
    transitions = json.loads(json.dumps(report))["transitions"]
    assert {(r["activity"], r["before"], r["after"]) for r in transitions} == {
        ("Set", False, True), ("Clear", True, False)
    }
    assert not any(r["repeated_in_later_cases"] for r in transitions)


def test_estimated_start_times_do_not_supply_postcondition_evidence(tmp_path):
    from simod.event_log.event_log import EventLog

    events = [row(case, task, i, i + 1, state) for case in range(12)
              for i, (task, state) in enumerate([("Open", False), ("Review", True)])]
    raw = pd.DataFrame(events)
    raw[IDS.start_time] = pd.NaT
    path = tmp_path / "completion_only.csv"
    raw.to_csv(path, index=False)
    log = EventLog.from_path(path, IDS, need_test_partition=True)
    assert IDS.start_time in log.train_validation_partition
    recorded = log.recorded_model_log()
    assert set(recorded[IDS.case]).isdisjoint(log.test_partition[IDS.case])
    assert discover_activity_postconditions(recorded, IDS)["transitions"] == []
