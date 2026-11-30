"""Build decision-time observations with complete cases kept in arrival order."""

from collections import defaultdict
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
from pix_framework.io.bpm_graph import BPMNNodeType


def gateway_observations(graph, log, ids, allowed_attributes=None, *, case_windows=None):
    graph = deepcopy(graph)  # PIX replay mutates flow dates, token bookkeeping and gateway state.
    structural = set(ids.to_dict().values()) | {"index", "level_0", "enable_time", "enabled_time"}
    columns = [c for c in log if c not in structural and (allowed_attributes is None or c in allowed_attributes)]
    observations = defaultdict(list)
    if log.empty:
        return observations
    clocks = [ids.start_time, ids.end_time]
    if ids.enabled_time in log and ids.enabled_time not in clocks:
        clocks.append(ids.enabled_time)
    frame = log[[ids.case, ids.activity, *clocks, *columns]].copy()
    for column in clocks:
        frame[column] = pd.to_datetime(frame[column], utc=True, format="mixed").dt.as_unit("ns")
    groups = frame.groupby(ids.case, sort=False)
    arrivals = groups[ids.start_time].min()
    cases = arrivals.sort_values(kind="stable").index
    if len(cases) > 25_000:
        cases = cases[np.linspace(0, len(cases) - 1, 25_000, dtype=int)]
    tasks = {e.name for e in graph.element_info.values() if e.type == BPMNNodeType.TASK}
    if case_windows is not None:
        completions = groups[ids.end_time].max()
        case_windows.update((case, (arrivals[case], completions[case])) for case in cases)
    ordered = frame[frame[ids.activity].isin(tasks)].sort_values([ids.end_time, ids.start_time], kind="stable")
    positions = ordered.groupby(ids.case, sort=False).indices
    starts, ends = ordered[ids.start_time].array, ordered[ids.end_time].array
    boundaries = starts.asi8
    if ids.enabled_time in ordered:
        enabled = ordered[ids.enabled_time]
        boundaries = np.where(enabled.notna(), np.minimum(boundaries, enabled.array.asi8), boundaries)
    missing = starts.isna() | ends.isna()
    activities = ordered[ids.activity].to_numpy()
    attributes = ordered[columns].to_dict("records") if columns else [{}] * len(ordered)
    for case in cases:
        rows = positions.get(case)
        if rows is None or missing[rows].any():
            continue
        next_start = np.minimum.accumulate(boundaries[rows][::-1])[::-1]
        events, state, cursor = [], {}, 0
        for i, row in enumerate(rows):
            boundary = next_start[i + 1] if i + 1 < len(rows) else ends.asi8[row]
            while cursor <= i and ends.asi8[rows[cursor]] <= boundary:
                state.update({k: v for k, v in attributes[rows[cursor]].items() if pd.notna(v)})
                cursor += 1
            events.append(SimpleNamespace(started_at=starts[row], completed_at=ends[row], attributes=state.copy()))
        graph.gateway_states = {}
        graph.current_attributes = {}
        correct, _, _ = graph.replay_trace(activities[rows].tolist(), {}, True, events)
        if correct:
            for gateway, info in graph.gateway_states.items():
                for snapshot, decision in zip(info["attributes"], info["decisions"]):
                    observations[gateway].append((case, snapshot, tuple(decision)))
    return observations
