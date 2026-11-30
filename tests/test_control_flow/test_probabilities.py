import pandas as pd
import pytest
from pix_framework.discovery.gateway_probabilities import (
    GatewayProbabilitiesDiscoveryMethod, compute_gateway_probabilities as reference,
)
from pix_framework.io.bpm_graph import BPMNGraph
from pix_framework.io.event_log import PROSIMOS_LOG_IDS

from simod.control_flow.probabilities import compute_gateway_probabilities


@pytest.mark.parametrize("fixture", ["xor_1", "or_2"])
def test_repeated_trace_counts_match_reference(entry_point, fixture):
    assets = entry_point / "branch_rules"
    graph = assets / f"{fixture.split('_')[0]}.bpmn"
    log = pd.read_csv(assets / f"{fixture}.csv.gz")
    args = (log, PROSIMOS_LOG_IDS)
    method = GatewayProbabilitiesDiscoveryMethod.DISCOVERY
    assert compute_gateway_probabilities(*args, BPMNGraph.from_bpmn_path(graph), method) == reference(
        *args, BPMNGraph.from_bpmn_path(graph), method
    )
