"""Observed activity postconditions from case-local completion snapshots."""
import re

import numpy as np
import pandas as pd


def _state_columns(log, ids):
    structural = set(ids.to_dict().values()) | {"index", "enabled_time", "enable_time"}
    columns = []
    for name in log.columns:
        words = re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower()
        if name in structural or re.search(r"(^|[^a-z])(id|uuid|guid|identifier)([^a-z]|$)|^level_\d+$", words):
            continue
        values = log[name].dropna().infer_objects()
        if pd.api.types.is_numeric_dtype(values):
            if values.nunique() == 2 and np.isfinite(values).all():
                columns.append(name)
        elif (2 <= values.nunique() <= 16 and values.map(lambda value: isinstance(value, str)).all()):
            columns.append(name)
    return columns


def _transitions(frame, eligible, ids, column, periods):
    before = frame[column].astype(object).groupby(frame[ids.case], sort=False).shift()
    observed = eligible & before.notna() & frame[column].notna()
    pairs = pd.DataFrame({
        "case": frame.loc[observed, ids.case], "activity": frame.loc[observed, ids.activity],
        "before": before[observed], "after": frame.loc[observed, column],
        "period": periods[observed],
    })
    results = []
    for (activity, old), visits in pairs.groupby(["activity", "before"], observed=True):
        changes = visits[visits.after != old]
        for new, hits in changes.groupby("after", observed=True):
            record = {"activity": activity, "attribute": column, "before": old, "after": new}
            record = {k: v.item() if isinstance(v, np.generic) else v for k, v in record.items()}
            for label in ("all", "training", "validation"):
                at_risk = visits if label == "all" else visits[visits.period == label]
                matches = hits if label == "all" else hits[hits.period == label]
                record[label] = {
                    "opportunities": len(at_risk), "changes_to_target": len(matches),
                    "unchanged": int((at_risk.after == old).sum()), "supporting_cases": matches.case.nunique(),
                    "rate": len(matches) / len(at_risk) if len(at_risk) else None,
                }
            record["repeated_in_later_cases"] = all(
                record[label]["supporting_cases"] >= 3 for label in ("training", "validation")
            )
            results.append(record)
    return results, int(observed.sum())


def discover_activity_postconditions(log, ids):
    """Compare adjacent, unambiguous snapshots. A missing observation breaks the chain."""
    columns = _state_columns(log, ids)
    report = {"events": len(log), "eligible_events": 0, "paired_snapshots": {}, "transitions": []}
    if not columns:
        report["reason"] = "no eligible state columns"
        return report
    if ids.start_time not in log or ids.end_time not in log:
        report["reason"] = "missing activity timestamps"
        return report
    frame = log[[ids.case, ids.activity, ids.start_time, ids.end_time, *columns]].copy()
    for clock in (ids.start_time, ids.end_time):
        frame[clock] = pd.to_datetime(frame[clock], utc=True, format="mixed", errors="coerce")
    invalid = frame[ids.start_time].isna() | frame[ids.end_time].isna() | (frame[ids.start_time] > frame[ids.end_time])
    frame = frame[frame[ids.case].notna() & ~frame[ids.case].isin(frame.loc[invalid, ids.case])]
    if frame.empty:
        report["reason"] = "no cases with complete valid activity times"
        return report
    frame = frame.sort_values(ids.end_time, kind="stable").reset_index(drop=True)
    groups = frame.groupby(ids.case, sort=False)
    prior = groups[ids.end_time].shift()
    tied = frame.duplicated([ids.case, ids.end_time], keep=False)
    prior_tied = tied.groupby(frame[ids.case]).shift(fill_value=False)
    # A later completion can belong to a task that already started before this one ended.
    suffix_start = frame[ids.start_time][::-1].groupby(frame[ids.case], sort=False).cummin()[::-1]
    future_start = suffix_start.groupby(frame[ids.case]).shift(-1)
    eligible = (
        (prior <= frame[ids.start_time]) & ~tied & ~prior_tied & frame[ids.activity].notna()
        & (future_start.isna() | (future_start >= frame[ids.end_time]))
    )
    report["eligible_events"] = int(eligible.sum())
    starts = groups[ids.start_time].min().sort_values()
    cutoff = starts.iloc[int(.7 * len(starts))]
    ends = groups[ids.end_time].max()
    periods = pd.Series("overlap", index=frame.index)
    periods[frame[ids.case].isin(ends.index[ends < cutoff])] = "training"
    periods[frame[ids.case].isin(starts.index[starts >= cutoff])] = "validation"
    report["validation_start"] = cutoff.isoformat()
    for column in columns:
        transitions, paired = _transitions(frame, eligible, ids, column, periods)
        report["paired_snapshots"][column] = paired
        report["transitions"].extend(transitions)
    return report
