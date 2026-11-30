import numpy as np
import pandas as pd
import pytest
from extraneous_activity_delays.delay_discoverer import _get_first_and_last_available

from simod.extraneous_delays.availability import _delay


@pytest.mark.parametrize("extrapolate", [False, True])
def test_indexed_gaps_match_reference(extrapolate):
    rng = np.random.default_rng(18)
    for _ in range(100):
        begin = 0
        end = int(rng.integers(0, 16)) * 1001
        starts = rng.integers(-10, 18, size=9) * 1001
        ends = starts + rng.integers(0, 8, size=9) * 1001
        inside = ((begin < ends) & (ends <= end)) | ((begin <= starts) & (starts < end))
        starts, ends = starts[inside], ends[inside]
        gap = int(rng.integers(0, 10)) * 1001
        first, last = _get_first_and_last_available(
            pd.Timestamp(begin), pd.Timestamp(end), list(map(pd.Timestamp, starts)), list(map(pd.Timestamp, ends)),
            pd.Timedelta(gap), extrapolate,
        )
        assert _delay(begin, end, starts, ends, gap, extrapolate) == (last - first).total_seconds()
