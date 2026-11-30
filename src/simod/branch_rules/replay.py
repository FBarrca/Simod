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
    cases = groups[ids.start_time].min().sort_values(kind="stable").index
    if len(cases) > 25_000:
        cases = cases[np.linspace(0, len(cases) - 1, 25_000, dtype=int)]
    tasks = {e.name for e in graph.element_info.values() if e.type == BPMNNodeType.TASK}
    for case in cases:
        trace = groups.get_group(case).sort_values([ids.end_time, ids.start_time], kind="stable")
        if case_windows is not None:
            case_windows[case] = (trace[ids.start_time].min(), trace[ids.end_time].max())
        trace = trace[trace[ids.activity].isin(tasks)]
        if trace.empty or trace[[ids.start_time, ids.end_time]].isna().any().any():
            continue
        starts, ends = trace[ids.start_time].array, trace[ids.end_time].array
        # Only expose previous completions available before every remaining task starts.
        # This also protects gateway replay when overlapping tasks finish out of start order.
        boundary_times = starts.asi8
        if ids.enabled_time in trace:
            enabled = trace[ids.enabled_time]
            boundary_times = np.where(enabled.notna(), np.minimum(boundary_times, enabled.array.asi8), boundary_times)
        next_start = np.minimum.accumulate(boundary_times[::-1])[::-1]
        values = trace[columns].to_dict("records") if columns else [{}] * len(trace)
        events, state, cursor = [], {}, 0
        for i in range(len(trace)):
            boundary = next_start[i + 1] if i + 1 < len(trace) else ends.asi8[i]
            while cursor <= i and ends.asi8[cursor] <= boundary:
                state.update({k: v for k, v in values[cursor].items() if pd.notna(v)})
                cursor += 1
            events.append(SimpleNamespace(started_at=starts[i], completed_at=ends[i], attributes=state.copy()))
        graph.gateway_states = {}
        graph.current_attributes = {}
        correct, _, _ = graph.replay_trace(trace[ids.activity].tolist(), {}, True, events)
        if correct:
            for gateway, info in graph.gateway_states.items():
                for attributes, decision in zip(info["attributes"], info["decisions"]):
                    observations[gateway].append((case, attributes, tuple(decision)))
    return observations
