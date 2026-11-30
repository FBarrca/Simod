"""Temporal, complete-policy benchmark on the bundled BPIC15 municipality 1 log."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import optuna
import pandas as pd
from pix_framework.discovery.gateway_conditions.gateway_conditions import discover_gateway_conditions
from pix_framework.io.bpm_graph import BPMNGraph, BPMNNodeType, ElementInfo
from pix_framework.io.event_log import PROSIMOS_LOG_IDS as IDS
from prosimos.branch_condition_parser import BranchConditionParser

from simod.branch_rules.discovery import discover_branch_rules
from simod.branch_rules.replay import gateway_observations

BASE = Path(__file__).resolve().parents[1]
FLOWS = ["Flow_main", "Flow_other"]


def make_graph():
    graph = BPMNGraph()
    for name, kind in [
        ("start", "START_EVENT"), ("snapshot", "TASK"), ("choice", "EXCLUSIVE_GATEWAY"),
        ("main", "TASK"), ("other", "TASK"), ("merge", "EXCLUSIVE_GATEWAY"), ("end", "END_EVENT"),
    ]:
        graph.add_bpmn_element(name, ElementInfo(BPMNNodeType[kind], name, name))
    for source, dest in [
        ("start", "snapshot"), ("snapshot", "choice"), ("choice", "main"), ("choice", "other"),
        ("main", "merge"), ("other", "merge"), ("merge", "end"),
    ]:
        graph.add_flow_arc("Flow_" + (dest if dest != "merge" else source + "_merge"), source, dest)
    graph.encode_or_join_predecessors()
    return graph


def project():
    data = pd.read_csv(BASE / "tests/assets/bpic15/BPIC15_1.csv.gz")
    # Use the calendar day as recorded in the source, preserving its timezone offset.
    data["day"] = pd.to_datetime(data["time:timestamp"].str[:10], utc=True)
    rows, windows = [], {}
    for case, group in data.groupby("case:concept:name"):
        days = sorted(group.day.unique())
        if len(days) < 2:
            continue
        first = group[group.day == days[0]]
        following = group[group.day == days[1]]
        activities = first["concept:name"]
        features = dict(first_events=len(first), first_activities=activities.nunique(),
                        first_resources=first["org:resource"].nunique(),
                        first_nonmain=int((~activities.str.startswith("01_HOOFD_")).sum()))
        outcome = "main" if following["concept:name"].str.startswith("01_HOOFD_").all() else "other"
        windows[case] = (days[0], days[-1])
        for activity, day in [("snapshot", days[0]), (outcome, days[1])]:
            rows.append({IDS.case: str(case), IDS.activity: activity, IDS.resource: "record",
                         IDS.start_time: day, IDS.end_time: day, **features})
    frame = pd.DataFrame(rows)
    cases = pd.DataFrame.from_dict(windows, orient="index", columns=["first", "last"])
    cases.index = cases.index.astype(str)
    return frame, cases, data["case:concept:name"].nunique()


def score(rows, rules, weights):
    parsed = BranchConditionParser(rules).parse()
    tests = [parsed.get_branch_condition_by_id(f) for f in FLOWS]
    matches, correct = Counter(), Counter()
    squared, fallback, restricted, total_other, expected_other = 0., 0, 0, 0, 0.
    for _, attrs, taken in rows:
        assert len(taken) == 1 and taken[0] in FLOWS
        matched = [i for i, test in enumerate(tests) if test and test.is_true(attrs)]
        allowed = [i for i, test in enumerate(tests) if test is None or i in matched]
        for i in matched:
            matches[FLOWS[i]] += 1
            correct[FLOWS[i]] += FLOWS[i] == taken[0]
        # No BPMN default arc. Empty eligibility uses unconditional weights.
        if not matched:
            fallback += 1
        if not allowed:
            allowed = [0, 1]
        restricted += len(allowed) == 1
        probability = weights[1] if len(allowed) == 2 else float(allowed == [1])
        other = taken[0] == FLOWS[1]
        squared += (probability - other) ** 2
        expected_other += probability
        total_other += other
    return dict(n=len(rows), actual_other=total_other, expected_other=expected_other,
                brier=squared/len(rows), no_match=fallback, deterministic=restricted,
                rules=[dict(**r, matches=matches[r["id"]], correct=correct[r["id"]]) for r in rules])


def run():
    graph = make_graph()
    frame, cases, source_cases = project()
    starts = cases["first"].sort_values()
    boundaries = [starts.iloc[int(len(starts)*q)] for q in (.4, .6, .8)]
    results = []
    for i, begin in enumerate(boundaries):
        training = cases.index[cases["last"] < begin]
        end = boundaries[i+1] if i+1 < len(boundaries) else starts.max() + pd.Timedelta(days=1)
        testing = cases.index[(cases["first"] >= begin) & (cases["first"] < end)]
        train = frame[frame[IDS.case].isin(training)].reset_index(drop=True)
        test = frame[frame[IDS.case].isin(testing)]
        counts = train[IDS.activity].value_counts()
        weights = [counts[name]/len(training) for name in ("main", "other")]
        rows = gateway_observations(graph, test, IDS)["choice"]
        assert len(rows) == len(testing) == len({r[0] for r in rows})
        outcomes = test[test[IDS.activity] != "snapshot"].set_index(IDS.case)[IDS.activity]
        assert all(taken == ("Flow_" + outcomes[case],) for case, _, taken in rows)
        assert all(set(attrs) == {"first_events", "first_activities", "first_resources", "first_nonmain"}
                   for _, attrs, _ in rows)
        create_study = optuna.create_study
        with patch.object(optuna, "create_study", side_effect=lambda **kw: create_study(
                sampler=optuna.samplers.TPESampler(seed=42), **kw)):
            legacy = discover_gateway_conditions(deepcopy(graph), train, IDS)
        diagnostics = []
        hybrid = [r.to_dict() for r in discover_branch_rules(graph, train, IDS, diagnostics=diagnostics)]
        policies = {name: score(rows, rules, weights)
                    for name, rules in [("probabilities", []), ("PIX", legacy), ("hybrid", hybrid)]}
        results.append(dict(begin=str(begin.date()), end_exclusive=str(end.date()), training=len(training),
                            training_p_other=weights[1], hybrid_diagnostics=diagnostics, policies=policies))
    return dict(source_cases=source_cases, eligible_cases=len(cases), windows=results)


if __name__ == "__main__":
    out = Path(__file__).with_name("permit_routing_results.json")
    out.write_text(json.dumps(run(), indent=2, default=int) + "\n")
