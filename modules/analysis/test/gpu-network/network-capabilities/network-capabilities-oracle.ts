// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  dijkstra,
  NONE,
  type NetworkEdge
} from '../network-reachability/network-reachability-oracle';

export const QUERY_NODES = Uint32Array.of(0, 3, 4, 6, 99);
export const POI_NODES = Uint32Array.of(4, 4, 2, 1, 3, 5, 4, 1, 1, 99, 6);
export const POI_IDS = Uint32Array.of(
  700,
  0x80000000,
  700,
  40,
  700,
  0x90000000,
  1,
  40,
  NONE,
  10,
  11
);
export const NETWORK_NODE_COUNT = 7;
export const NEAREST_POI_COUNT = 4;
export const NETWORK_EDGES: readonly NetworkEdge[] = [
  [0, 1, 2],
  [0, 2, 9],
  [0, 2, 2],
  [0, 4, 7],
  [0, 6, NaN],
  [0, 6, Infinity],
  [0, 99, 0],
  [1, 3, 0],
  [2, 3, 1],
  [3, 4, 1],
  [4, 5, 0],
  [5, 1, -4]
];

export const STREET_OFFSETS = Uint32Array.of(0, 3, 3, 4, 8, 10);
export const SEGMENT_LENGTHS = Float32Array.of(8, 4, 6, 3, 2, NaN, 5, -2, 3e38, 3e38);
export const SEGMENT_ENDPOINT_DISTANCES = Float32Array.of(4, 4, 0, 0, 1, 0, 6, 0, 1, 1);

function getOneHopCosts(topology: Parameters<typeof dijkstra>[0], queryNode: number) {
  const costs = new Float32Array(topology.offsets.length - 1).fill(Infinity);
  if (queryNode >= costs.length) return costs;
  costs[queryNode] = 0;
  for (let edge = topology.offsets[queryNode]; edge < topology.offsets[queryNode + 1]; edge++) {
    const destination = topology.neighbors[edge];
    const weight = topology.weights[edge];
    if (destination < costs.length && Number.isFinite(weight) && weight >= 0) {
      costs[destination] = Math.min(costs[destination], weight);
    }
  }
  return costs;
}

/** Label-setting Dijkstra or direct edges only, followed by full sort and deduplication by ID. */
export function getNearestPOIsReference(
  topology: Parameters<typeof dijkstra>[0],
  queryNodes: Uint32Array,
  poiNodes: Uint32Array,
  poiIds: Uint32Array,
  count: number,
  maximumHops?: 1
) {
  const nodeCount = topology.offsets.length - 1;
  const ranked = Array.from(queryNodes).flatMap(queryNode => {
    const distances =
      maximumHops === 1
        ? getOneHopCosts(topology, queryNode)
        : dijkstra(topology, nodeCount, [{node: queryNode, cost: 0}]);
    const ordered = Array.from(poiIds, (id, row) => ({id, row, cost: distances[poiNodes[row]]}))
      .filter(candidate => candidate.id !== NONE && Number.isFinite(candidate.cost))
      .sort((left, right) => left.cost - right.cost || left.id - right.id || left.row - right.row);
    const seen = new Set<number>();
    const distinct = ordered.filter(({id}) => {
      if (seen.has(id)) return false;
      seen.add(id);
      return true;
    });
    return Array.from(
      {length: count},
      (_, rank) =>
        distinct[rank] ?? {
          id: NONE,
          row: NONE,
          cost: Infinity
        }
    );
  });
  return {
    poiIds: ranked.map(({id}) => id),
    poiRows: ranked.map(({row}) => row),
    costs: ranked.map(({cost}) => cost),
    validity: ranked.map(({id}) => Number(id !== NONE))
  };
}

/** Independent serial float64 aggregation over the documented numerical domain. */
export function getStreetStatisticsReference(
  offsets: Uint32Array,
  lengths: Float32Array,
  endpointDistances: Float32Array
) {
  const validLayout =
    offsets[0] === 0 &&
    offsets[offsets.length - 1] === lengths.length &&
    offsets.every((offset, row) => row === 0 || offset >= offsets[row - 1]);
  let complete = validLayout;
  const minimumPositive = 2 ** -126;
  const maximumLength = 2 ** 95;
  const maximumRatio = 2 ** 127;
  const rows = Array.from(offsets.slice(0, -1), (begin, row) => {
    if (!validLayout) {
      return {segmentCount: 0, validCount: 0, sum: NaN, mean: NaN, circuity: NaN, validity: 0};
    }
    const end = offsets[row + 1];
    const usable = Array.from(lengths.subarray(begin, end), (length, index) => ({
      length,
      chord: endpointDistances[begin + index]
    })).filter(
      ({length, chord}) =>
        (length === 0 || length >= minimumPositive) &&
        length <= maximumLength &&
        (chord === 0 || chord >= minimumPositive) &&
        chord <= length
    );
    const lengthTotal = usable.reduce((total, {length}) => total + length, 0);
    const chordTotal = usable.reduce((total, {chord}) => total + chord, 0);
    const ratio = chordTotal > 0 ? lengthTotal / chordTotal : NaN;
    const validity = Number(usable.length > 0);
    complete &&= usable.length === end - begin && (chordTotal === 0 || ratio <= maximumRatio);
    return {
      segmentCount: end - begin,
      validCount: usable.length,
      sum: Math.fround(lengthTotal),
      mean: validity ? Math.fround(lengthTotal / usable.length) : NaN,
      circuity: ratio <= maximumRatio ? Math.fround(ratio) : NaN,
      validity
    };
  });
  return {
    segmentCount: rows.map(({segmentCount}) => segmentCount),
    validCount: rows.map(({validCount}) => validCount),
    sum: rows.map(({sum}) => sum),
    mean: rows.map(({mean}) => mean),
    circuity: rows.map(({circuity}) => circuity),
    validity: rows.map(({validity}) => validity),
    complete: Number(complete)
  };
}
