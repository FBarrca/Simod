from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
from pix_framework.io.bpm_graph import BPMNGraph
from pix_framework.io.event_log import PROSIMOS_LOG_IDS as IDS
from prosimos.branch_condition_parser import BranchConditionParser
from sklearn.metrics import f1_score

from simod.branch_rules.discovery import discover_branch_rules
from simod.branch_rules.replay import gateway_observations
from simod.branch_rules.sparse import fit_gateway


@pytest.mark.parametrize("fixture", ["xor_1", "xor_3", "xor_5", "xor_6", "xor_7", "or_2", "or_7", "or_8"])
def test_exported_rules_predict_later_cases(entry_point, fixture):
    assets = entry_point / "branch_rules"
    graph = BPMNGraph.from_bpmn_path(assets / f"{fixture.split('_')[0]}.bpmn")
    log = pd.read_csv(assets / f"{fixture}.csv.gz")
    cases = pd.to_datetime(log[IDS.start_time], utc=True, format="mixed").groupby(log[IDS.case]).min().sort_values()
    train = log[IDS.case].isin(cases.index[: int(0.8 * len(cases))])
    diagnostics = []
    rules = discover_branch_rules(graph, log[train], IDS, diagnostics=diagnostics)
    exported = {f: m for g in diagnostics for f, m in g.get("flows", {}).items() if "when_any" in m}
    assert set(exported) == {r.id for r in rules}
    assert all(m["target"] for m in exported.values())
    # A full XOR gateway can abstain on the overlapping numeric ranges.
    assert len(rules) >= (5 if fixture == "xor_5" else 10)
    if fixture == "or_8":
        assert all(r.rules == [[]] for r in rules)
    lookup = BranchConditionParser([r.to_dict() for r in rules]).parse()
    scores = []
    for gateway, rows in gateway_observations(graph, log[~train], IDS).items():
        for flow in graph.element_info[gateway].outgoing_flows:
            rule = lookup.get_branch_condition_by_id(flow)
            if rule:
                scores.append(f1_score([flow in row[2] for row in rows], [rule.is_true(row[1]) for row in rows]))
    assert np.mean(scores) > 0.9


def test_replay_ignores_future_outcomes_and_identifiers(entry_point):
    assets = entry_point / "branch_rules"
    graph = BPMNGraph.from_bpmn_path(assets / "xor.bpmn")
    log = pd.read_csv(assets / "xor_1.csv.gz")
    # The attribute exists only on the outcome activity after the first decision.
    log["later_label"] = log[IDS.activity].where(log[IDS.activity].str.fullmatch("A[1-5]"))
    rows = next(iter(gateway_observations(graph, log, IDS).values()))
    assert all("later_label" not in attributes for _, attributes, _ in rows)
    assert all(IDS.case not in attributes for _, attributes, _ in rows)
    assert not graph.gateway_states


def test_repeated_visits_drift_noise_and_sparse_interaction():
    rng = np.random.default_rng(42)
    rows = []
    for case in range(600):
        a, b = rng.integers(0, 2, size=2)
        flow = "yes" if a != b else "no"
        rows.append((case, {"a": a, "b": b, "customer_id": case}, (flow,)))
    flows = ["yes", "no"]
    audit = []
    rules = fit_gateway(rows, flows, True, 0.8, diagnostics=audit)
    assert len(rules) == 2
    assert audit[0]["validation_cases"] == 180
    assert {a.attribute for r in rules for clause in r.rules for a in clause} == {"a", "b"}
    assert fit_gateway(rows[:12] * 100, flows, True, 0.8) == []
    drift = deepcopy(rows)
    for i in range(420, len(rows)):
        case, attrs, outcome = rows[i]
        drift[i] = case, attrs, ("no" if outcome == ("yes",) else "yes",)
    assert fit_gateway(drift, flows, True, 0.8) == []
    random_routes = [(case, attrs, (rng.choice(flows),)) for case, attrs, _ in rows]
    assert fit_gateway(random_routes, flows, True, 0.7) == []
    assert fit_gateway([(case, attrs, ("yes",)) for case, attrs, _ in rows], flows, True, 0.7) == []


def test_cases_still_open_at_validation_boundary_are_purged():
    rows = [(i, {"x": i % 2}, ("left" if i % 2 else "right",)) for i in range(100)]
    windows = {i: (i, i + (50 if i == 30 else 0)) for i in range(100)}
    report = []
    assert len(fit_gateway(rows, ["left", "right"], True, 0.7, case_windows=windows, diagnostics=report)) == 2
    assert report[0]["training_cases"] == 69
    assert report[0]["purged_cases"] == 1


@pytest.mark.parametrize("fixture", ["xor_5", "or_2", "or_8"])
def test_sweep_matches_independent_cutoffs(entry_point, fixture):
    from simod.branch_rules.discovery import fit_branch_rule_sweep

    assets = entry_point / "branch_rules"
    graph = BPMNGraph.from_bpmn_path(assets / f"{fixture.split('_')[0]}.bpmn")
    log = pd.read_csv(assets / f"{fixture}.csv.gz")
    candidates = fit_branch_rule_sweep(graph, log, IDS)
    for cutoff in (0.7, 1.0):
        assert [rule for rule, limit in candidates if cutoff <= limit] == discover_branch_rules(
            graph, log, IDS, f_score=cutoff
        )
