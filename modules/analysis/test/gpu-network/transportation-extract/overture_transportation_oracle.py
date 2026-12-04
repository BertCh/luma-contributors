# luma.gl
# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

"""Generate NetworkX reference answers for the original Overture-shaped fixtures."""

import itertools
import json
import math
from pathlib import Path

import networkx

PINNED_NETWORKX = "3.7"


def distance(first, second):
    """Equatorial radius and a three-sample meridian integral for the fixture's short legs."""
    equatorial_radius = 6378137
    flattening = 1 / 298.257223563
    eccentricity_squared = flattening * (2 - flattening)
    if first[1] == second[1] == 0:
        return equatorial_radius * math.radians(abs(second[0] - first[0]))
    if first[0] != second[0]:
        raise ValueError("Oracle fixture legs must be meridian or equator arcs")
    south, north = sorted(math.radians(point[1]) for point in (first, second))

    def meridian_radius(latitude):
        denominator = (1 - eccentricity_squared * math.sin(latitude) ** 2) ** 1.5
        return equatorial_radius * (1 - eccentricity_squared) / denominator

    return (north - south) / 6 * (
        meridian_radius(south) + 4 * meridian_radius((south + north) / 2) + meridian_radius(north)
    )


def edge_id(segment, lower, upper, heading):
    return json.dumps([segment, lower, upper, heading], separators=(",", ":"))


def matching_value(rules, position, heading, modes, field, default):
    # Evaluate in source order at one interior point of each constant-property interval.
    value = default
    for rule in rules:
        lower, upper = rule.get("between", (0, 1))
        scope = rule.get("when", {})
        if not lower < position < upper or scope.get("heading", heading) != heading:
            continue
        if "mode" in scope and modes.isdisjoint(scope["mode"]):
            continue
        if "during" in scope:
            raise ValueError("Oracle fixture has a conditional rule for the active mode")
        value = rule.get(field, default)
    return value


def speed_in_meters_per_second(limit):
    return limit["value"] * (0.44704 if limit["unit"] == "mph" else 1 / 3.6)


def create_graph(fixture):
    points = {row["id"]: row["geometry"] for row in fixture["connectors"]}
    modes = set(fixture["travelModes"])
    graph = networkx.MultiDiGraph()
    graph.add_nodes_from(points)
    for segment in fixture["segments"]:
        if segment.get("subtype", "road") != "road":
            continue
        vertices = segment["geometry"]
        distances = list(itertools.accumulate(
            (distance(first, second) for first, second in zip(vertices, vertices[1:])), initial=0
        ))
        total = distances[-1]
        references = []
        for reference in segment["connectors"]:
            identifier = reference["connector_id"]
            fraction = reference.get("at")
            if fraction is None:
                fraction = distances[vertices.index(points[identifier])] / total
            references.append((fraction, identifier))
        references.sort()
        access = segment.get("access_restrictions", ())
        speeds = segment.get("speed_limits", ())
        limits = {position for rule in (*access, *speeds) for position in rule.get("between", ())}
        for (lower, start), (upper, end) in zip(references, references[1:]):
            cuts = [lower, *sorted(limit for limit in limits if lower < limit < upper), upper]
            for heading, source, destination in (("forward", start, end), ("backward", end, start)):
                duration = 0
                for first, second in zip(cuts, cuts[1:]):
                    position = (first + second) / 2
                    if matching_value(access, position, heading, modes,
                                      "access_type", fixture["defaultAccess"]) == "denied":
                        break
                    limit = matching_value(speeds, position, heading, modes, "max_speed", None)
                    if limit is not None:
                        speed = speed_in_meters_per_second(limit)
                    else:
                        minimum = matching_value(speeds, position, heading, modes, "min_speed", None)
                        speed = max(fixture["defaultSpeedMetersPerSecond"],
                                    0 if minimum is None else speed_in_meters_per_second(minimum))
                    duration += total * (second - first) / speed
                else:
                    key = edge_id(segment["id"], start, end, heading)
                    graph.add_edge(source, destination, key=key, weight=duration, heading=heading)
    return graph


def restricted_distances(graph, source, fixture_case):
    # Hand-labelled forbidden itineraries from the fixture. Retain raw history in the oracle
    # instead of reproducing the production proper-prefix automaton.
    approach = edge_id("approach", "A", "B", "forward")
    if fixture_case == "via":
        forbidden = [
            (approach, edge_id("via", "B", "C", "forward"), edge_id("via", "C", "J", "forward"),
             edge_id("exit", "J", "D", "forward")),
            (approach, edge_id("detour", "B", "E", "forward")),
        ]
    elif fixture_case == "interior":
        forbidden = [(edge_id("trunk", "J", "B", "backward"),
                      edge_id("branch", "K", "J", "backward"))]
    else:
        raise ValueError(f"Unexpected fixture case {fixture_case}")
    retained = max(map(len, forbidden)) - 1
    start = (source, ())
    histories = networkx.DiGraph()
    histories.add_node(start)
    queue = [start]
    for node, history in queue:
        for _, destination, edge, attributes in graph.out_edges(node, keys=True, data=True):
            extended = (*history, edge)
            if any(extended[-len(pattern):] == pattern for pattern in forbidden):
                continue
            next_state = (destination, extended[-retained:])
            if next_state not in histories:
                queue.append(next_state)
            histories.add_edge((node, history), next_state, weight=attributes["weight"])
    result = {}
    for (node, _), weight in networkx.single_source_dijkstra_path_length(histories, start).items():
        result[node] = min(result.get(node, math.inf), weight)
    return result


def rounded_cost(value):
    return None if value is None else round(value, 9)


def reference(fixture):
    graph = create_graph(fixture)
    routes = []
    for source, destination in fixture["queries"]:
        unrestricted = networkx.single_source_dijkstra_path_length(graph, source)
        restricted = restricted_distances(graph, source, fixture["case"])
        routes.append({"from": source, "to": destination,
                       "unrestricted": rounded_cost(unrestricted.get(destination)),
                       "restricted": rounded_cost(restricted.get(destination))})
    edges = [{"id": key, "from": source, "to": destination, "heading": data["heading"],
              "seconds": rounded_cost(data["weight"])}
             for source, destination, key, data in graph.edges(keys=True, data=True)]
    return {
        "nodes": sorted(graph.nodes),
        "edges": sorted(edges, key=lambda edge: edge["id"]),
        "routes": routes,
    }


def main():
    if networkx.__version__ != PINNED_NETWORKX:
        raise ValueError(f"requires networkx=={PINNED_NETWORKX}; found {networkx.__version__}")
    directory = Path(__file__).resolve().parent
    source = json.loads((directory / "overture-transportation-oracle-input.json").read_text(encoding="utf-8"))
    output = {
        "versions": {"networkx": networkx.__version__},
        "cases": {name: reference({**source["profile"], **fixture, "case": name})
                  for name, fixture in source["cases"].items()},
    }
    (directory / "overture-transportation-networkx.json").write_text(
        json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
