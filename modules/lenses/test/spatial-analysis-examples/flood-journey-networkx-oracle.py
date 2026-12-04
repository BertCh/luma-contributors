# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Check the GPU capture against NetworkX after removing the same directed CSR slots."""

import json
import sys
from pathlib import Path

import networkx


def route(fixture, closed_rows):
    graph = networkx.MultiDiGraph()
    graph.add_nodes_from(range(len(fixture["nodes"])))
    for row, road in enumerate(fixture["roads"]):
        graph.add_edge(road["from"], road["to"], key=row, weight=road["minutes"])
    for row in closed_rows:
        road = fixture["roads"][row]
        graph.remove_edge(road["from"], road["to"], key=row)
    distances = networkx.single_source_dijkstra_path_length(graph, fixture["origin"])
    return [distances.get(place["node"]) for place in fixture["destinations"]]


def measure(fixture, baseline, costs):
    demand = [place["demand"] for place in fixture["destinations"]]
    reachable = sum(weight for cost, weight in zip(costs, demand) if cost is not None)
    before = sum(weight for cost, weight in zip(baseline, demand) if cost is not None)
    return {
        "costs": costs,
        "reachableDemand": reachable,
        "reachableDemandDelta": reachable - before,
        "finiteCostDelta": sum(
            scenario - dry
            for dry, scenario in zip(baseline, costs)
            if dry is not None and scenario is not None
        ),
        "newlyDisconnectedPairs": sum(
            dry is not None and scenario is None for dry, scenario in zip(baseline, costs)
        ),
        "complete": 1,
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 flood-journey-networkx-oracle.py FIXTURE_JSON < CAPTURE_JSON")
    fixture = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    capture = json.load(sys.stdin)
    baseline = route(fixture, [])
    cases = {"baseline": [], **capture["closedEdges"]}
    for case in ("baseline", "runoff", "hand"):
        expected = measure(fixture, baseline, route(fixture, cases[case]))
        if capture[case] != expected:
            raise SystemExit(f"{case}: GPU {capture[case]!r}, NetworkX {expected!r}")
    print("NetworkX agrees with the dry baseline and both flood closure scenarios.")


if __name__ == "__main__":
    main()
