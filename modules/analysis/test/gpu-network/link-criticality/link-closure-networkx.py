# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Verify the exact-cost fixtures with fresh NetworkX MultiDiGraph Dijkstra runs."""

from copy import deepcopy
import json
import math
from pathlib import Path
import unittest

import networkx as nx


def compute_costs(fixture, closed_edge=None):
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(range(fixture["nodeCount"]))
    for edge_row, (source, destination, raw_weight) in enumerate(fixture["edges"]):
        weight = float(raw_weight)
        if edge_row != closed_edge and math.isfinite(weight) and 0 <= weight <= 2**80:
            graph.add_edge(source, destination, key=edge_row, weight=weight)
    costs = []
    for origin in fixture["origins"]:
        lengths = nx.single_source_dijkstra_path_length(graph, origin)
        costs.extend(lengths.get(destination) for destination in fixture["destinations"])
    return costs


def check_field(case, edge, field, actual, expected):
    if actual != expected:
        raise ValueError(f"{case}, {edge}, {field}: expected {expected!r}, got {actual!r}")


def verify_fixture(fixture):
    case = fixture.get("name", "bridge/parallel/irrelevant")
    baseline = compute_costs(fixture)
    check_field(case, "baseline", "costs", baseline, fixture["baselineCosts"])
    for closure in fixture["closures"]:
        edge_row = closure["edgeRow"]
        scenario = compute_costs(fixture, edge_row)
        pairs = list(zip(baseline, scenario, fixture["demand"]))
        reachable_demand_delta = sum(
            demand * (int(scenario_cost is not None) - int(baseline_cost is not None))
            for baseline_cost, scenario_cost, demand in pairs
            if (baseline_cost is None) != (scenario_cost is None)
        )
        finite_cost_delta = sum(
            scenario_cost - baseline_cost
            for baseline_cost, scenario_cost, _ in pairs
            if baseline_cost is not None and scenario_cost is not None
        )
        newly_disconnected_pairs = sum(
            baseline_cost is not None and scenario_cost is None
            for baseline_cost, scenario_cost, _ in pairs
        )
        actual = {
            "costs": scenario,
            "reachableDemandDelta": reachable_demand_delta,
            "finiteCostDelta": finite_cost_delta,
            "newlyDisconnectedPairs": newly_disconnected_pairs,
        }
        for field, value in actual.items():
            check_field(case, f"edge {edge_row}", field, value, closure[field])


class LinkClosureNetworkXTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name("link-closure-fixture.json")
        cls.fixture = json.loads(path.read_text(encoding="utf-8"))

    def test_exact_cost_fixtures(self):
        for fixture in [self.fixture, *self.fixture["additionalCases"]]:
            with self.subTest(case=fixture.get("name", "bridge/parallel/irrelevant")):
                verify_fixture(fixture)

    def test_rejects_wrong_expected_fields_under_optimization(self):
        corrupt_baseline = deepcopy(self.fixture)
        corrupt_baseline["baselineCosts"][0] = 3
        with self.assertRaisesRegex(ValueError, "baseline, costs"):
            verify_fixture(corrupt_baseline)

        corrupt_closure = deepcopy(self.fixture)
        corrupt_closure["closures"][0]["reachableDemandDelta"] = -20
        with self.assertRaisesRegex(ValueError, "edge 2, reachableDemandDelta"):
            verify_fixture(corrupt_closure)


if __name__ == "__main__":
    unittest.main()
