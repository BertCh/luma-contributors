// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';

import {
  NETWORK_NEAREST_POIS_MAXIMUM_POI_COUNT as MAXIMUM_POI_COUNT,
  NETWORK_NEAREST_POIS_MAXIMUM_NEIGHBOR_COUNT as MAXIMUM_NEIGHBOR_COUNT
} from '../../analysis-core/contracts/network-nearest-pois-limits';

export {MAXIMUM_POI_COUNT, MAXIMUM_NEIGHBOR_COUNT};

export const NETWORK_NEAREST_POIS_SEED_WGSL = `
  let queryRow = batchState[batchStateOffset] + index;
  var expandedNode = 0xffffffffu;
  if (queryRow < QUERY_COUNT) {
    let node = queryNodes[queryNodesOffset + queryRow];
    if (node < NODE_COUNT) {
      expandedNode = index * NODE_COUNT + node;
      if (atomicLoad(&batchHasSeed[batchHasSeedOffset]) == 0u) {
        atomicOr(&batchHasSeed[batchHasSeedOffset], 1u);
      }
    }
  }
  seeds[seedsOffset + index] = expandedNode;`;

export const NETWORK_NEAREST_POIS_RANK_DECLARATIONS = `
override POI_COUNT: u32;
override NEIGHBOR_COUNT: u32;
${IS_FINITE_VALUE_WGSL}
struct PoiRank {
  cost: f32,
  poiId: u32,
  poiRow: u32,
}
fn comesBefore(candidate: PoiRank, incumbent: PoiRank) -> bool {
  return candidate.cost < incumbent.cost ||
    (candidate.cost == incumbent.cost &&
      (candidate.poiId < incumbent.poiId ||
        (candidate.poiId == incumbent.poiId && candidate.poiRow < incumbent.poiRow)));
}`;

export const NETWORK_NEAREST_POIS_RANK_WGSL = `
  let queryRow = batchState[batchStateOffset] + index;
  if (queryRow >= QUERY_COUNT) { return; }
  let laneBase = index * NODE_COUNT;
  var ranked: array<PoiRank, ${MAXIMUM_NEIGHBOR_COUNT}>;
  var rankCount = 0u;
  // contract-allow: single-invocation candidate scan bounded by MAXIMUM_POI_COUNT = 64
  for (var poiRow = 0u; poiRow < POI_COUNT; poiRow += 1u) {
    let poiId = poiIds[poiIdsOffset + poiRow];
    let node = poiNodes[poiNodesOffset + poiRow];
    if (poiId == 0xffffffffu || node >= NODE_COUNT) { continue; }
    let cost = laneCosts[laneCostsOffset + laneBase + node];
    if (!isFiniteValue(cost)) { continue; }
    let candidate = PoiRank(cost, poiId, poiRow);
    var insertAt = rankCount;
    var replaceAt = rankCount;
    // contract-allow: single-invocation rankCount bounded by MAXIMUM_NEIGHBOR_COUNT = 16
    for (var rank = 0u; rank < rankCount; rank += 1u) {
      let incumbent = ranked[rank];
      if (insertAt == rankCount && comesBefore(candidate, incumbent)) {
        insertAt = rank;
      }
      if (poiId == incumbent.poiId) {
        replaceAt = rank;
        break;
      }
    }
    // A better row of the same ID can only move that ID earlier. A distinct row may evict
    // the current worst rank. Only the populated prefix is ever read.
    if ((replaceAt < rankCount && insertAt > replaceAt) || insertAt >= NEIGHBOR_COUNT) {
      continue;
    }
    var shiftEnd = replaceAt;
    if (replaceAt == rankCount) {
      rankCount = min(rankCount + 1u, NEIGHBOR_COUNT);
      shiftEnd = rankCount - 1u;
    }
    // contract-allow: single-invocation shiftEnd bounded by MAXIMUM_NEIGHBOR_COUNT = 16
    for (var rank = shiftEnd; rank > insertAt; rank -= 1u) {
      ranked[rank] = ranked[rank - 1u];
    }
    ranked[insertAt] = candidate;
  }
  var infinityBits = 0x7f800000u;
  // contract-allow: single-invocation publication bounded by MAXIMUM_NEIGHBOR_COUNT = 16
  for (var rank = 0u; rank < NEIGHBOR_COUNT; rank += 1u) {
    var result = PoiRank(bitcast<f32>(infinityBits), 0xffffffffu, 0xffffffffu);
    if (rank < rankCount) { result = ranked[rank]; }
    let row = queryRow * NEIGHBOR_COUNT + rank;
    nearestCosts[nearestCostsOffset + row] = result.cost;
    nearestPoiIds[nearestPoiIdsOffset + row] = result.poiId;
    nearestPoiRows[nearestPoiRowsOffset + row] = result.poiRow;
    validity[validityOffset + row] = select(0u, 1u, rank < rankCount);
  }`;
