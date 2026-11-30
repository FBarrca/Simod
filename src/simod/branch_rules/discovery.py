import pandas as pd
from typing import List

from simod.branch_rules.types import BranchRules

from pix_framework.io.event_log import EventLogIDs
from pix_framework.discovery.gateway_probabilities import GatewayProbabilities


def discover_branch_rules(
    bpmn_graph, log: pd.DataFrame, log_ids: EventLogIDs, f_score=0.7, *, allowed_attributes=None, diagnostics=None
) -> list[BranchRules]:
    from pix_framework.io.bpm_graph import BPMNNodeType
    from .replay import gateway_observations
    from .sparse import fit_gateway

    rules = []
    case_windows = {}
    observations = gateway_observations(bpmn_graph, log, log_ids, allowed_attributes, case_windows=case_windows)
    for gateway, node in bpmn_graph.element_info.items():
        if node.type not in (BPMNNodeType.EXCLUSIVE_GATEWAY, BPMNNodeType.INCLUSIVE_GATEWAY) or not node.is_split():
            continue
        rows = observations.get(gateway, [])
        if not rows:
            if diagnostics is not None:
                diagnostics.append(
                    {"gateway": gateway, "status": "probability_fallback", "reason": "no replayable decisions"}
                )
            continue
        learned = fit_gateway(
            rows,
            node.outgoing_flows,
            node.type == BPMNNodeType.EXCLUSIVE_GATEWAY,
            0.7 if f_score is None else f_score,
            gateway=gateway,
            diagnostics=diagnostics,
            case_windows=case_windows,
        )
        rules.extend(learned)
        if diagnostics is not None:
            info = diagnostics[-1]
            info["gateway_name"] = node.name
            for flow, evidence in info["flows"].items():
                target = bpmn_graph.flow_arcs[flow][1]
                evidence["target"] = bpmn_graph.element_info[target].name or target
            for rule in learned:
                # Each list item is an alternative, and comparisons within it must all hold.
                info["flows"][rule.id]["when_any"] = [
                    " AND ".join(
                        f"{atom.attribute} {atom.comparison} "
                        + (repr(atom.value) if atom.comparison in ("=", "!=") else atom.value)
                        for atom in clause
                    )
                    or "always"
                    for clause in rule.rules
                ]
    return rules


def fit_branch_rule_sweep(bpmn_graph, log, log_ids, *, allowed_attributes=None):
    """Fit once and attach the greatest acceptable cutoff to each executable rule."""
    diagnostics = []
    rules = discover_branch_rules(
        bpmn_graph, log, log_ids, f_score=0.0, allowed_attributes=allowed_attributes, diagnostics=diagnostics
    )
    limits = {}
    for gateway in diagnostics:
        flows = gateway.get("exported_flows", [])
        if not flows:
            continue
        scores = {}
        for flow in flows:
            evidence = gateway["flows"][flow]
            scores[flow] = float("inf") if evidence.get("pattern") == "always observed" else evidence["f1"]
        # XOR rules are accepted as a complete partition. OR branches qualify independently.
        if gateway["type"] == "XOR":
            scores = dict.fromkeys(flows, min(scores.values()))
        limits.update(scores)
    return [(rule, limits[rule.id]) for rule in rules]


def map_branch_rules_to_flows(gateway_probabilities: List[GatewayProbabilities], branch_rules: List[BranchRules]):
    condition_lookup = {rule.id: rule for rule in branch_rules}

    for gateway in gateway_probabilities:
        for path in gateway.outgoing_paths:
            if path.path_id in condition_lookup:
                path.condition_id = condition_lookup[path.path_id].id

    return gateway_probabilities
