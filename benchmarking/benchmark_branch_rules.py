"""Compare exported gateway rules on later cases from the repository's branch-rule logs.

Run from the Simod checkout, for example:
    python benchmarking/benchmark_branch_rules.py xor_1 xor_5 or_2 drift noise
"""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from pix_framework.discovery.gateway_conditions.gateway_conditions import discover_gateway_conditions
from pix_framework.io.bpm_graph import BPMNGraph
from pix_framework.io.event_log import PROSIMOS_LOG_IDS as IDS
from prosimos.branch_condition_parser import BranchConditionParser
from sklearn.metrics import f1_score

from simod.branch_rules.discovery import discover_branch_rules
from simod.branch_rules.replay import gateway_observations


def benchmark(name, assets):
    source = "xor_1" if name in {"noise", "drift"} else name
    graph = BPMNGraph.from_bpmn_path(assets / f"{source.split('_')[0]}.bpmn")
    log = pd.read_csv(assets / f"{source}.csv.gz")
    if name == "noise":
        log = log.drop(columns=["g1", "g2", "g3"])
        rng = np.random.default_rng(42)
        cases = log[IDS.case].unique()
        for i in range(12):
            log[f"noise_{i}"] = log[IDS.case].map(dict(zip(cases, rng.normal(size=len(cases)))))
    times = pd.to_datetime(log[IDS.start_time], utc=True, format="mixed")
    cases = times.groupby(log[IDS.case]).min().sort_values(kind="stable").index
    if name == "drift":
        # At a known point the association between recorded categories and routes changes.
        changed = log[IDS.case].isin(cases[int(0.64 * len(cases)) :])
        for feature in ["g1", "g2", "g3"]:
            values = sorted(log[feature].dropna().unique())
            log.loc[changed, feature] = log.loc[changed, feature].map(dict(zip(values, values[1:] + values[:1])))
    fitting = log[IDS.case].isin(cases[: int(0.8 * len(cases))])
    observations = gateway_observations(graph, log[~fitting], IDS)
    for method in ["PIX", "sparse"]:
        if method == "PIX":
            rules = discover_gateway_conditions(deepcopy(graph), log[fitting], IDS)
        else:
            rules = [r.to_dict() for r in discover_branch_rules(graph, log[fitting], IDS)]
        parser = BranchConditionParser(rules).parse()
        scores, alternatives = [], 0
        for gateway, rows in observations.items():
            for flow in graph.element_info[gateway].outgoing_flows:
                alternatives += 1
                rule = parser.get_branch_condition_by_id(flow)
                if rule is not None:
                    scores.append(
                        f1_score([flow in r[2] for r in rows], [rule.is_true(r[1]) for r in rows], zero_division=0)
                    )
        terms = sum(len(clause) for rule in rules for clause in rule["rules"])
        score = f"{np.mean(scores):.3f}" if scores else "n/a"
        print(
            f"{name} {method}: {len(scores)}/{alternatives} flows, macro F1 on exported rules {score}, "
            f"{terms} comparisons",
            flush=True,
        )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("logs", nargs="+")
    assets = Path(__file__).resolve().parents[1] / "tests/assets/branch_rules"
    for name in args.parse_args().logs:
        benchmark(name, assets)
