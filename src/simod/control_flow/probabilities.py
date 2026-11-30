"""Replay each distinct activity sequence once when counting gateway traversals."""
from collections import Counter

from pix_framework.discovery.gateway_probabilities import (
    GatewayProbabilitiesDiscoveryMethod, _translate_to_prosimos_format,
    compute_gateway_probabilities as pix_probabilities,
)


def compute_gateway_probabilities(event_log, log_ids, bpmn_graph, discovery_method):
    if discovery_method != GatewayProbabilitiesDiscoveryMethod.DISCOVERY:
        return pix_probabilities(event_log, log_ids, bpmn_graph, discovery_method)
    ordered = event_log.sort_values([log_ids.start_time, log_ids.end_time], kind="stable")
    traces = Counter(ordered.groupby(log_ids.case, observed=True)[log_ids.activity].agg(tuple))
    frequencies = Counter()
    for trace, count in traces.items():
        local = {}
        bpmn_graph.gateway_states = {}
        bpmn_graph.replay_trace(list(trace), local)
        for flow, visits in local.items():
            frequencies[flow] += count * visits
    return _translate_to_prosimos_format(bpmn_graph.discover_gateway_probabilities(frequencies))
