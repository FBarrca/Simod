import pandas as pd
import pytest
from pix_framework.enhancement.concurrency_oracle import OverlappingConcurrencyOracle
from pix_framework.enhancement.start_time_estimator.config import Configuration, ConcurrencyThresholds
from pix_framework.io.event_log import DEFAULT_XES_IDS

from simod.event_log.preprocessor import Preprocessor


@pytest.mark.parametrize("threshold", [0, 0.5, 0.75, 1])
def test_enabled_times_match_pix(threshold):
    ids = DEFAULT_XES_IDS
    log = pd.DataFrame({
        ids.case: [1, 1, 1, 1, 1, 2, 2, 3],
        ids.activity: ["A", "B", "A", "C", "B", "A", "B", "C"],
        ids.start_time: pd.to_datetime([0, 1, 4, 4, 7, 0, 3, 1], unit="s", utc=True),
        ids.end_time: pd.to_datetime([3, 4, 7, 7, 9, 3, 6, 4], unit="s", utc=True),
    })
    result = Preprocessor(log, ids).run(enable_time_concurrency_threshold=threshold)
    oracle = OverlappingConcurrencyOracle(result, Configuration(
        log_ids=ids, concurrency_thresholds=ConcurrencyThresholds(df=threshold), consider_start_times=True
    ))
    for _, trace in result.groupby(ids.case):
        _, expected, _ = oracle._get_enabling_info_of_trace(trace, ids)
        assert trace[ids.enabled_time].tolist() == expected


def test_submicrosecond_and_instantaneous_events_defer_to_oracle():
    ids = DEFAULT_XES_IDS
    for duration in [0, 1]:
        log = pd.DataFrame({
            ids.case: [1], ids.activity: ["A"],
            ids.start_time: pd.to_datetime([0], utc=True),
            ids.end_time: pd.to_datetime([duration], utc=True),
        })
        assert not Preprocessor(log, ids)._add_enabled_times_for_short_traces(0.75)
