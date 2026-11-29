from copy import deepcopy

import numpy as np
from pix_framework.discovery.resource_calendar_and_performance.calendar_discovery_parameters import (
    CalendarDiscoveryParameters, CalendarType,
)
from pix_framework.discovery.resource_model import discover_resource_model
from pix_framework.discovery.resource_profiles import discover_pool_resource_profiles
from pix_framework.io.event_log import DEFAULT_XES_IDS, read_csv_log

from simod.resource_model.pooled_calendars import PooledCalendarDiscovery


def test_repeated_thresholds_match_pix(entry_point):
    ids = DEFAULT_XES_IDS
    log = read_csv_log(entry_point / "LoanApp_simplified.csv.gz", ids)
    pools = discover_pool_resource_profiles(log, ids)
    discovery = PooledCalendarDiscovery(log, ids, pools)
    state = np.random.get_state()
    try:
        for confidence, participation in [(0.6, 0.4), (0.8, 0.4), (0.6, 1.0), (0.6, 0.4)]:
            params = CalendarDiscoveryParameters(CalendarType.DIFFERENTIATED_BY_POOL, 60, confidence, 0.2, participation)
            np.random.seed(43)
            expected = discover_resource_model(log, ids, params, provided_profiles=deepcopy(pools))
            np.random.seed(43)
            assert discovery.fit(params, deepcopy(pools)).to_dict() == expected.to_dict()
    finally:
        np.random.set_state(state)
