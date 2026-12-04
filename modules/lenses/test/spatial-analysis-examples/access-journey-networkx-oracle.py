# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
"""Compare an opt-in headless GPU capture with NetworkX on the original scene fixture."""

import json
import math
import sys
from itertools import combinations
from pathlib import Path

import networkx


def elevation_grid(fixture):
    elevations = [
        [
            fixture["minimumElevationMeters"] + column * fixture["elevationRisePerColumnMeters"]
            for column in range(fixture["width"])
        ]
        for _ in range(fixture["height"])
    ]
    for change in fixture["elevationAdjustments"]:
        elevations[change["row"]][change["column"]] += change["meters"]
    return elevations


def raster_paths(fixture):
    width = fixture["width"]
    elevations = elevation_grid(fixture)
    elevation_range = (width - 1) * fixture["elevationRisePerColumnMeters"]
    minimum = fixture["minimumElevationMeters"]
    scores = [
        (1 - (elevations[row][column] - minimum) / elevation_range) / 4
        + 3 * [1, 0.5, 0.25, math.nan][cover] / 4
        for row, cover_row in enumerate(fixture["landCoverRows"])
        for column, cover in enumerate(cover_row)
    ]
    cells = networkx.Graph()
    for cell, score in enumerate(scores):
        if math.isfinite(score):
            cells.add_node(cell)
    for first, second in combinations(cells, 2):
        first_row, first_column = divmod(first, width)
        second_row, second_column = divmod(second, width)
        columns = abs(second_column - first_column)
        rows = abs(second_row - first_row)
        if max(columns, rows) == 1:
            meters = math.hypot(columns * fixture["columnMeters"], rows * fixture["rowMeters"])
            cells.add_edge(first, second, weight=meters * (2 - (scores[first] + scores[second]) / 2))
    staging = fixture["stagingCell"]
    costs = networkx.single_source_dijkstra_path_length(
        cells, staging["row"] * width + staging["column"]
    )
    eligible = []
    for site in fixture["sites"]:
        node = fixture["nodes"][site["node"]]
        cell = node["row"] * width + node["column"]
        if (scores[cell] >= fixture["minimumSuitability"]
                and costs.get(cell, math.inf) <= fixture["maximumApproachSeconds"]):
            eligible.append(site["node"])
    return [costs.get(cell) for cell in range(len(scores))], eligible


def sample_elevation(elevations, row, column):
    north, west = math.floor(row), math.floor(column)
    south, east = math.ceil(row), math.ceil(column)
    south_fraction, east_fraction = row - north, column - west
    return (
        (1 - south_fraction) * (1 - east_fraction) * elevations[north][west]
        + (1 - south_fraction) * east_fraction * elevations[north][east]
        + south_fraction * (1 - east_fraction) * elevations[south][west]
        + south_fraction * east_fraction * elevations[south][east]
    )


def road_seconds(fixture, elevations, source, destination):
    first = fixture["nodes"][source]
    second = fixture["nodes"][destination]
    columns = second["column"] - first["column"]
    rows = second["row"] - first["row"]
    meters = math.hypot(columns * fixture["columnMeters"], rows * fixture["rowMeters"])
    pieces = math.ceil(meters / fixture["profileSpacingMeters"])
    leg_meters = meters / pieces
    heights = [
        sample_elevation(
            elevations, first["row"] + rows * piece / pieces, first["column"] + columns * piece / pieces
        )
        for piece in range(pieces + 1)
    ]
    return math.fsum(
        0.6 * leg_meters * math.exp(3.5 * abs((end - start) / leg_meters + 0.05))
        for start, end in zip(heights, heights[1:])
    )


def road_paths(fixture):
    nodes = fixture["nodes"]
    elevations = elevation_grid(fixture)
    roads = networkx.DiGraph()
    roads.add_nodes_from(range(len(nodes)))
    for road in fixture["roads"]:
        first, second = road["from"], road["to"]
        directed_legs = [(first, second)]
        if road["bidirectional"]:
            directed_legs.append((second, first))
        for source, destination in directed_legs:
            roads.add_edge(
                source, destination, weight=road_seconds(fixture, elevations, source, destination)
            )
    edges = sorted(roads.edges)
    forward = [roads[source][destination]["weight"] for source, destination in edges]
    reverse = [road_seconds(fixture, elevations, destination, source) for source, destination in edges]
    return dict(networkx.all_pairs_dijkstra_path_length(roads)), forward, reverse


def require_equal(name, actual, expected):
    if actual != expected:
        raise SystemExit(f"{name}: GPU {actual!r}, NetworkX reference {expected!r}")


def compare_seconds(name, actual, expected):
    require_equal(f"{name} length", len(actual), len(expected))
    for row, (measured, reference) in enumerate(zip(actual, expected)):
        if reference is None:
            require_equal(f"{name}[{row}]", measured, "+Infinity")
        elif not is_finite_number(measured) or not math.isclose(
            measured, reference, abs_tol=0.002, rel_tol=0
        ):
            raise SystemExit(f"{name}[{row}]: GPU {measured!r}, NetworkX reference {reference!r}")


def is_finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 access-journey-networkx-oracle.py FIXTURE_JSON < CAPTURE_JSON")
    fixture = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    capture = json.load(sys.stdin)
    approach, eligible = raster_paths(fixture)
    distances, forward, reverse = road_paths(fixture)
    demand = fixture["demand"]
    require_equal("eligibleNodes", capture["eligibleNodes"], eligible)
    compare_seconds("approachSeconds", capture["approachSeconds"], approach)
    compare_seconds("forwardCosts", capture["forwardCosts"], forward)
    compare_seconds("reverseCosts", capture["reverseCosts"], reverse)
    compare_seconds(
        "matrix", capture["matrix"],
        [distances[site].get(place["node"]) for site in eligible for place in demand]
    )
    probe = fixture["oneWayProbe"]
    compare_seconds(
        "oneWayProbeSeconds", [capture["oneWayProbeSeconds"]],
        [distances[probe["from"]].get(probe["to"])]
    )
    require_equal(
        "coverageSeconds", [plan["coverageSeconds"] for plan in capture["plans"]],
        list(fixture["coverageSeconds"].values())
    )
    for plan in capture["plans"]:
        cutoff = plan["coverageSeconds"]
        choices = []
        for sites in combinations(eligible, fixture["facilityBudget"]):
            times = [
                min(distances[site].get(place["node"], math.inf) for site in sites)
                for place in demand
            ]
            weight = sum(place["weight"] for place, time in zip(demand, times) if time <= cutoff)
            choices.append((weight, sites, times))
        choices.sort(key=lambda choice: (-choice[0], choice[1]))
        best_weight, chosen, expected_times = choices[0]
        if best_weight == choices[1][0]:
            raise SystemExit(f"{cutoff}s best facility pair must be unique")
        require_equal(f"{cutoff}s selectedNodes", plan["selectedNodes"], list(chosen))
        measured_weight = plan["reachableDemand"]
        if not is_finite_number(measured_weight) or not math.isclose(
            measured_weight, best_weight, abs_tol=0.0001, rel_tol=0
        ):
            raise SystemExit(f"{cutoff}s reachable demand: expected {best_weight}")
        compare_seconds(f"{cutoff}s demandTimes", plan["demandTimes"], [
            time if math.isfinite(time) else None for time in expected_times
        ])


if __name__ == "__main__":
    main()
