"""Indexed resource interval queries for eclipse-aware timer discovery."""
import numpy as np
import pandas as pd
from extraneous_activity_delays.config import DiscoveryMethod, TimerPlacement
from pix_framework.statistics.distribution import get_best_fitting_distribution


def can_index_delays(log, config):
    ids = config.log_ids
    columns = [ids.enabled_time, ids.start_time, ids.end_time]
    return (
        config.discovery_method == DiscoveryMethod.COMPLEX
        and config.timer_placement == TimerPlacement.BEFORE
        and not config.working_schedules
        and all(c in log and isinstance(log[c].dtype, pd.DatetimeTZDtype) for c in columns)
        and not log[columns].isna().any().any()
        and (log[ids.enabled_time] <= log[ids.start_time]).all()
        and (log[ids.start_time] <= log[ids.end_time]).all()
    )


def _delay(begin, end, starts, ends, gap, extrapolate):
    # Instantaneous markers split gaps even for zero-duration activities.
    points = [(begin, -1), (begin, 1), (end, -1), (end, 1)]
    points.extend((int(t), -1) for t in starts)
    points.extend((int(t), 1) for t in ends)
    points.sort()
    available = []
    active = 0
    for (left, change), (right, _) in zip(points, points[1:]):
        active -= change
        if active == 0 and right - left >= gap:
            available.append((left, right))
    first, last = (available[0][0], available[-1][1]) if available else (points[-1][0], points[-1][0])
    if extrapolate and (first != end or last != end):
        first -= (first - begin) // 2
        delta = end - last
        last += (1 if delta >= 0 else -1) * (abs(delta) // 2)
    return (last - first) // 1000 / 1_000_000


def indexed_timers(log, config):
    ids = config.log_ids
    delays = np.full(len(log), np.nan)
    gap = pd.Timedelta(config.time_gap).value
    for rows in log.groupby(ids.resource, observed=True).indices.values():
        enabled, starts, ends = (log[c].array.as_unit("ns").asi8[rows] for c in
                                 (ids.enabled_time, ids.start_time, ids.end_time))
        by_start, by_end = starts.argsort(), ends.argsort()
        ordered_starts, ordered_ends = starts[by_start], ends[by_end]
        # Select exactly the upstream half-open windows on start or end times.
        sl = ordered_starts.searchsorted(enabled)
        sr = ordered_starts.searchsorted(starts)
        el = ordered_ends.searchsorted(enabled, side="right")
        er = ordered_ends.searchsorted(starts, side="right")
        for i, row in enumerate(rows):
            begin, end = int(enabled[i]), int(starts[i])
            if sl[i] == sr[i] and el[i] == er[i]:
                delays[row] = (end - begin) // 1000 / 1_000_000 if end - begin >= gap else 0
            else:
                selected = np.union1d(by_start[sl[i]:sr[i]], by_end[el[i]:er[i]])
                delays[row] = _delay(begin, end, starts[selected], ends[selected], gap,
                                     config.extrapolate_complex_delays_estimation)
    timers = {}
    for activity, rows in log.groupby(ids.activity, observed=True).indices.items():
        values = delays[rows]
        values = values[~np.isnan(values)].tolist()
        if config.should_consider_timer(values):
            timers[activity] = get_best_fitting_distribution(values)
    return timers
