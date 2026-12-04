import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t}from"./fixed-point-accumulator-UHrsJ1AF.js";import{c as n,d as r,h as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{S as o,a as s,b as c,h as ee}from"./spatial-context-DmS4L1rK.js";import{t as l}from"./gpu-scan-DYqXBYCv.js";import{s as u,t as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as f,D as p,O as m,_ as h,f as g,j as _,k as v,w as y,x as b}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as te,i as x}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as ne}from"./scaled-quotient-wgsl-UDyhQag6.js";import{n as S,t as C}from"./network-topology-D81-sX4w.js";import{t as re}from"./network-spatial-context-vdXEE2YH.js";import{t as ie}from"./network-workgroup-counters-BG1Cyc9s.js";function ae(e){let t=16;for(;t<2*e;)t*=2;return t}function oe(e,t,n,r){return`${r}
${w()}
${se(e,t,n)}`}function se(e,t,n,r=``){return`${r}
const S: u32 = ${e}u;
const HASH_MASK: u32 = ${t-1}u;
var<private> tableNode: array<u32, ${e}>;
var<private> tableDistance: array<f32, ${e}>;
var<private> tableKey: array<f32, ${e}>;
var<private> tableDone: array<u32, ${e}>;
// Edge row that reached each table node with its current distance (NONE for the start).
var<private> tableParent: array<u32, ${e}>;
var<private> tableHash: array<u32, ${t}>;
var<private> pendingTargets: array<u32, ${n}>;
var<private> targetPositions: array<vec2<f32>, ${n}>;
var<private> targetTotal: u32 = 0u;
// Discovered nodes the full table could not keep in the last search.
var<private> droppedCount: u32 = 0u;

// Consistent A* heuristic: the distance to the nearest target node, planar or great-circle. Every
// edge is as long as the straight line (or great circle) between its nodes, so by the triangle
// inequality the heuristic never overestimates; the factor
// below 1 absorbs f32 rounding so it stays consistent in floating point.
fn getHeuristic(node: u32) -> f32 {
  if (targetTotal == 0u || node >= NODE_COUNT) {
    return 0.0;
  }
  let position = readNode(node);
  var nearest = 3.0e38;
  for (var slot = 0u; slot < targetTotal; slot++) {
    nearest = min(nearest, networkDistance(position, targetPositions[slot]));
  }
  return nearest * 0.999999;
}

fn getHashStart(node: u32) -> u32 {
  return ((node * 2654435761u) >> 7u) & HASH_MASK;
}
// Table slot of a node, or NONE. The hash has at least twice as many cells as table slots.
fn findEntry(node: u32) -> u32 {
  var cell = getHashStart(node);
  loop {
    let stored = tableHash[cell];
    if (stored == 0u) {
      return NONE;
    }
    if (tableNode[stored - 1u] == node) {
      return stored - 1u;
    }
    cell = (cell + 1u) & HASH_MASK;
  }
}
// Removes the hash cell of table slot 'slot' with backward-shift deletion: later cells of the
// probe run move into the hole unless their home cell lies cyclically after it, so every lookup
// still reaches its entry without tombstones. The hash always has an empty cell (it has at least
// twice as many cells as table slots), so the loops end.
fn removeHashEntry(slot: u32) {
  var hole = getHashStart(tableNode[slot]);
  while (tableHash[hole] != slot + 1u) {
    hole = (hole + 1u) & HASH_MASK;
  }
  tableHash[hole] = 0u;
  var cell = (hole + 1u) & HASH_MASK;
  loop {
    let stored = tableHash[cell];
    if (stored == 0u) {
      break;
    }
    let home = getHashStart(tableNode[stored - 1u]);
    if (((cell - home) & HASH_MASK) >= ((cell - hole) & HASH_MASK)) {
      tableHash[hole] = stored;
      tableHash[cell] = 0u;
      hole = cell;
    }
    cell = (cell + 1u) & HASH_MASK;
  }
}
// The open (unsettled) slot with the largest key, ties to the highest slot, or NONE.
fn findWorstOpenEntry(count: u32) -> u32 {
  var worst = NONE;
  for (var slot = 0u; slot < count; slot++) {
    if (tableDone[slot] == 0u && (worst == NONE || tableKey[slot] >= tableKey[worst])) {
      worst = slot;
    }
  }
  return worst;
}
fn addEntry(slot: u32, node: u32, distance: f32, parentEdge: u32) {
  tableNode[slot] = node;
  tableParent[slot] = parentEdge;
  tableDistance[slot] = distance;
  tableKey[slot] = distance + getHeuristic(node);
  tableDone[slot] = 0u;
  var cell = getHashStart(node);
  while (tableHash[cell] != 0u) {
    cell = (cell + 1u) & HASH_MASK;
  }
  tableHash[cell] = slot + 1u;
}

// Bounded A* from 'start' over the CSR network; distances within 'limit' land in the private
// table (at most S nodes; a full table counts every node it cannot keep in 'droppedCount' and keeps
// the open nodes with the best keys). Nodes are settled in order of distance plus the heuristic, so a node
// settled (done) has its exact network distance, and the search heads toward the targets instead of
// settling the whole disc of radius 'limit' as plain Dijkstra does. It stops once every node in
// 'pendingTargets' (NONE for unused slots; 'pendingCount' of them are set) is settled, or once the
// best key exceeds 'limit' (no remaining target can be within the bound). Returns the table size.
fn searchNetwork(start: u32, limit: f32, pendingCount: u32) -> u32 {
  var pending = pendingCount;
  droppedCount = 0u;
  targetTotal = 0u;
  for (var slot = 0u; slot < K; slot++) {
    if (pendingTargets[slot] != NONE) {
      targetPositions[targetTotal] = readNode(pendingTargets[slot]);
      targetTotal++;
    }
  }
  // A runtime trip count prevents the Metal back end from losing unrolled integer-table stores.
  let hashCellCount = (HASH_MASK + 1u) * min(arrayLength(&adjacency), 1u);
  for (var slot = 0u; slot < hashCellCount; slot++) {
    tableHash[slot] = 0u;
  }
  var count = 0u;
  addEntry(count, start, 0.0, NONE);
  count = 1u;
  loop {
    var best = NONE;
    // At large finite bounds, limit + 1 rounds back to limit. Select the first finite key
    // explicitly so a key exactly at the inclusive bound is still settled.
    var bestKey = limit;
    for (var slot = 0u; slot < count; slot++) {
      if (tableDone[slot] == 0u && bitcast<u32>(tableKey[slot]) < 0x7f800000u &&
          (best == NONE || tableKey[slot] < bestKey)) {
        best = slot;
        bestKey = tableKey[slot];
      }
    }
    if (best == NONE || bestKey > limit) {
      break;
    }
    let bestDistance = tableDistance[best];
    tableDone[best] = 1u;
    let node = tableNode[best];
    for (var slot = 0u; slot < K; slot++) {
      if (pendingTargets[slot] == node) {
        pendingTargets[slot] = NONE;
        pending--;
      }
    }
    if (pending == 0u) {
      break;
    }
    if (node >= NODE_COUNT) {
      continue;
    }
    let end = min(adjacency[adjacencyOffset + node + 1u], EDGE_COUNT);
    for (var edge = adjacency[adjacencyOffset + node]; edge < end; edge++) {
      if (!isEdgeValid(edge)) {
        continue;
      }
      let candidateDistance = bestDistance + edgeLength(edge);
      if (candidateDistance > limit) {
        continue;
      }
      let neighbor = edgeTarget(edge);
      let found = findEntry(neighbor);
      if (found != NONE) {
        if (tableDone[found] == 0u && candidateDistance < tableDistance[found]) {
          tableDistance[found] = candidateDistance;
          tableParent[found] = edge;
          tableKey[found] = candidateDistance + getHeuristic(neighbor);
        }
      } else if (count < S) {
        addEntry(count, neighbor, candidateDistance, edge);
        count++;
      } else {
        // Full table: the node is dropped, or replaces the open entry with the worst key when its
        // own key is better. Either way the search may now miss or overestimate a route.
        droppedCount++;
        let key = candidateDistance + getHeuristic(neighbor);
        let worst = findWorstOpenEntry(count);
        if (worst != NONE && key < tableKey[worst]) {
          removeHashEntry(worst);
          addEntry(worst, neighbor, candidateDistance, edge);
        }
      }
    }
  }
  return count;
}

fn lookupDistance(node: u32) -> f32 {
  let slot = findEntry(node);
  if (slot != NONE && tableDone[slot] != 0u) {
    return tableDistance[slot];
  }
  return -1.0;
}
`}function w(){return`fn readPoint(point: u32) -> vec2<f32> {
  return vec2<f32>(points[pointsOffset + point * 2u], points[pointsOffset + point * 2u + 1u]);
}
fn getCandidateEdge(point: u32, slot: u32) -> u32 {
  return candidates[candidatesOffset + (point * K + slot) * 3u];
}
fn getCandidateFraction(point: u32, slot: u32) -> f32 {
  return bitcast<f32>(candidates[candidatesOffset + (point * K + slot) * 3u + 1u]);
}
fn getCandidateDistance(point: u32, slot: u32) -> f32 {
  return bitcast<f32>(candidates[candidatesOffset + (point * K + slot) * 3u + 2u]);
}

`}function ce(e,t){return`let point = index / K;
  let fromSlot = index % K;
  ${e?`// A non-negative trailing word marks a row the route table resolved (route-table kernel).
  if (routes[routesOffset + index * ROUTE_STRIDE + K] >= 0.0) {
    return;
  }
  `:``}for (var to = 0u; to < K; to++) {
    routes[routesOffset + index * ROUTE_STRIDE + to] = -1.0;
  }
  routes[routesOffset + index * ROUTE_STRIDE + K] = 0.0;
  // Point 0 has no predecessor even when it lies before the first track (review B-23).
  ${le(t)}
  let fromEdge = getCandidateEdge(previous, fromSlot);
  if (fromEdge == NONE) {
    return;
  }
  let straight = networkDistance(readPoint(point), readPoint(previous));
  let bound = straight * parameters[parametersOffset + 3u] + parameters[parametersOffset + 4u];
  let fromLength = edgeLength(fromEdge);
  let fromFraction = getCandidateFraction(previous, fromSlot);
  let tail = (1.0 - fromFraction) * fromLength;
  let remaining = bound - tail;
  if (remaining >= 0.0) {
    var pendingCount = 0u;
    for (var to = 0u; to < K; to++) {
      let toEdge = getCandidateEdge(point, to);
      let isSameEdgeAhead = toEdge == fromEdge && getCandidateFraction(point, to) >= fromFraction;
      let isPending = toEdge != NONE && !isSameEdgeAhead;
      pendingTargets[to] = select(NONE, edgeSource(select(0u, toEdge, isPending)), isPending);
      pendingCount += select(0u, 1u, isPending);
    }
    searchNetwork(edgeTarget(fromEdge), remaining, pendingCount);
    routes[routesOffset + index * ROUTE_STRIDE + K] = f32(min(droppedCount, 16777216u));
  }
  for (var to = 0u; to < K; to++) {
    let toEdge = getCandidateEdge(point, to);
    if (toEdge == NONE) {
      continue;
    }
    let toFraction = getCandidateFraction(point, to);
    var route = -1.0;
    if (toEdge == fromEdge && toFraction >= fromFraction) {
      route = (toFraction - fromFraction) * fromLength;
    } else if (remaining >= 0.0) {
      let network = lookupDistance(edgeSource(toEdge));
      if (network >= 0.0) {
        route = tail + network + toFraction * edgeLength(toEdge);
      }
    }
    // The bound covers the whole route, including the partial edge at either end (review B-24).
    if (route > bound) {
      route = -1.0;
    }
    routes[routesOffset + index * ROUTE_STRIDE + to] = route;
  }`}function le(e){return e?`let previous = predecessors[predecessorsOffset + point];
  if (previous >= DROPPED_FIX) {
    return;
  }`:`if (point == 0u || pointStarts[pointStartsOffset + point] != 0u) {
    return;
  }
  let previous = point - 1u;`}function ue(){return`fn getCandidateEdge(point: u32, slot: u32) -> u32 {
  return candidates[candidatesOffset + (point * K + slot) * 3u];
}
fn getCandidateFraction(point: u32, slot: u32) -> f32 {
  return bitcast<f32>(candidates[candidatesOffset + (point * K + slot) * 3u + 1u]);
}
// Cost from 'row' to 'targetNode' by binary search of the row's ascending targets, or -1 when the
// table does not list it (the cost then exceeds the table's cost limit).
fn findTableCost(row: u32, targetNode: u32) -> f32 {
  var low = tableOffsets[tableOffsetsOffset + row];
  let end = tableOffsets[tableOffsetsOffset + row + 1u];
  var high = end;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (tableTargets[tableTargetsOffset + middle] < targetNode) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  if (low < end && tableTargets[tableTargetsOffset + low] == targetNode) {
    return tableCosts[tableCostsOffset + low];
  }
  return -1.0;
}`}function de(e){return`let base = routesOffset + index * ROUTE_STRIDE;
  let remaining = routes[base + K];
  if (!(remaining >= 0.0)) {
    return;
  }
  let bound = routes[base];
  let point = index / K;
  let previous = ${e?`predecessors[predecessorsOffset + point]`:`point - 1u`};
  let fromEdge = getCandidateEdge(previous, index % K);
  let fromFraction = getCandidateFraction(previous, index % K);
  let fromLength = edgeLength(fromEdge);
  let tail = (1.0 - fromFraction) * fromLength;
  let startNode = edgeTarget(fromEdge);
  for (var to = 0u; to < K; to++) {
    let toEdge = getCandidateEdge(point, to);
    var route = -1.0;
    if (toEdge != NONE) {
      let toFraction = getCandidateFraction(point, to);
      if (toEdge == fromEdge && toFraction >= fromFraction) {
        route = (toFraction - fromFraction) * fromLength;
      } else {
        let network = findTableCost(startNode, edgeSource(toEdge));
        // The A* search only admits costs within the allowance; the table also lists larger ones.
        if (network >= 0.0 && network <= remaining) {
          route = tail + network + toFraction * edgeLength(toEdge);
        }
      }
      // The bound covers the whole route, including the partial edge at either end (review B-24).
      if (route > bound) {
        route = -1.0;
      }
    }
    routes[base + to] = route;
  }
  routes[base + K] = 0.0;`}function fe(e){return`var<private> emittedCount: u32 = 0u;
var<private> pathEdges: array<u32, ${e}>;
fn emitEdge(track: u32, edge: u32) {
  if (emittedCount < EDGE_CAPACITY) {
    traversedEdges[traversedEdgesOffset + track * EDGE_CAPACITY + emittedCount] = edge;
  } else {
    atomicStore(&traversedStatus[traversedStatusOffset], 1u);
  }
  emittedCount++;
}`}function pe(){return`let first = trackOffsets[trackOffsetsOffset + index];
  let last = trackOffsets[trackOffsetsOffset + index + 1u];
  emittedCount = 0u;
  for (var point = first; point < last; point++) {
    let base = hopsOffset + point * 5u;
    let kind = hops[base];
    if (kind == 0u || kind == 3u) {
      continue;
    }
    let toEdge = hops[base + 4u];
    if (kind == 1u) {
      if (emittedCount > 0u) {
        emitEdge(index, NONE);
      }
      emitEdge(index, toEdge);
      continue;
    }
    // Hop over the network: search again with the allowance of the route kernel, then walk the
    // parent edges from the target node back to the start node.
    let startNode = hops[base + 1u];
    let targetNode = hops[base + 2u];
    var pathLength = 0u;
    var isRecovered = true;
    if (startNode != targetNode) {
      for (var slot = 0u; slot < K; slot++) {
        pendingTargets[slot] = NONE;
      }
      pendingTargets[0] = targetNode;
      searchNetwork(startNode, bitcast<f32>(hops[base + 3u]), 1u);
      if (droppedCount > 0u) { atomicStore(&traversedStatus[traversedStatusOffset + 1u], 1u); }
      var node = targetNode;
      loop {
        if (node == startNode) {
          break;
        }
        let entry = findEntry(node);
        if (entry == NONE || tableDone[entry] == 0u || pathLength >= S) {
          isRecovered = false;
          break;
        }
        pathEdges[pathLength] = tableParent[entry];
        pathLength++;
        node = edgeSource(tableParent[entry]);
      }
    }
    if (!isRecovered) {
      atomicStore(&traversedStatus[traversedStatusOffset + 1u], 1u);
      emitEdge(index, NONE);
    } else {
      for (var step = 0u; step < pathLength; step++) {
        emitEdge(index, pathEdges[pathLength - 1u - step]);
      }
    }
    emitEdge(index, toEdge);
  }
  traversedCounts[traversedCountsOffset + index] = emittedCount;`}function me(e){return`fn readPoint(point: u32) -> vec2<f32> {
  return vec2<f32>(points[pointsOffset + point * 2u], points[pointsOffset + point * 2u + 1u]);
}
fn getCandidateEdge(point: u32, slot: u32) -> u32 {
  return candidates[candidatesOffset + (point * K + slot) * 3u];
}
fn getCandidateFraction(point: u32, slot: u32) -> f32 {
  return bitcast<f32>(candidates[candidatesOffset + (point * K + slot) * 3u + 1u]);
}
fn getCandidateDistance(point: u32, slot: u32) -> f32 {
  return bitcast<f32>(candidates[candidatesOffset + (point * K + slot) * 3u + 2u]);
}

const LOG_TWO_PI_HALF: f32 = 0.9189385;
const CANDIDATE_COUNT: u32 = ${e}u;`}function he(e){return`let first = trackOffsets[trackOffsetsOffset + index];
  let last = trackOffsets[trackOffsetsOffset + index + 1u];
  let sigma = max(parameters[parametersOffset], 1.0e-6);
  let beta = max(parameters[parametersOffset + 1u], 1.0e-6);
  let emissionConstant = -log(sigma) - LOG_TWO_PI_HALF;
  let transitionConstant = -log(beta);
  for (var point = first; point < last; point++) {
    var newScore: array<f32, CANDIDATE_COUNT>;
    var newBack: array<u32, CANDIDATE_COUNT>;
    for (var slot = 0u; slot < K; slot++) {
      newScore[slot] = NEG;
      newBack[slot] = NONE;
    }
    var isReachable = false;
    var isBudgetLimited = false;
    ${e?`let previous = predecessors[predecessorsOffset + point];
    if (previous == DROPPED_FIX) {
      // A dropped fix is skipped: neither a source nor a target of a transition.
      for (var slot = 0u; slot < K; slot++) {
        scores[scoresOffset + point * SCORE_STRIDE + slot] = NEG;
        backPointers[backPointersOffset + point * K + slot] = NONE;
      }
      scores[scoresOffset + point * SCORE_STRIDE + K] = 0.0;
      continue;
    }
    if (previous != NONE) {`:`let previous = point - 1u;
    if (point > first) {`}
      let straight = networkDistance(readPoint(point), readPoint(previous));
      for (var fromSlot = 0u; fromSlot < K; fromSlot++) {
        let fromEdge = getCandidateEdge(previous, fromSlot);
        let fromScore = scores[scoresOffset + previous * SCORE_STRIDE + fromSlot];
        if (fromEdge == NONE || fromScore < -1.0e29) {
          continue;
        }
        let routeRow = routesOffset + (point * K + fromSlot) * ROUTE_STRIDE;
        isBudgetLimited = isBudgetLimited || routes[routeRow + K] > 0.0;
        for (var to = 0u; to < K; to++) {
          let route = routes[routeRow + to];
          if (route < 0.0) {
            continue;
          }
          let score = fromScore + transitionConstant - getScaledQuotient(abs(straight - route), beta, 1.0, 0);
          if (score > newScore[to]) {
            newScore[to] = score;
            newBack[to] = fromSlot;
            isReachable = true;
          }
        }
      }
    }
    for (var slot = 0u; slot < K; slot++) {
      if (getCandidateEdge(point, slot) == NONE) {
        newScore[slot] = NEG;
        newBack[slot] = NONE;
        continue;
      }
      let normalized = getScaledQuotient(getCandidateDistance(point, slot), sigma, 1.0, 0);
      let emission = emissionConstant - 0.5 * normalized * normalized;
      if (isReachable) {
        if (newScore[slot] > -1.0e29) {
          newScore[slot] += emission;
        }
      } else {
        // First point of the track or a break: restart from the emission alone. A break where a
        // route search dropped nodes is marked, since the missing route may be the budget's doing.
        newScore[slot] = emission;
        newBack[slot] = select(NONE, BUDGET_BREAK, isBudgetLimited);
      }
    }
    // Renormalize: subtract the best score of the step from every valid score. Every score of the
    // step moves by the same amount, so the best path is unchanged, and the magnitudes stay small
    // over any track length. The subtracted amount is kept for the log-likelihood.
    var maximum = NEG;
    for (var slot = 0u; slot < K; slot++) {
      if (newScore[slot] > -1.0e29) {
        maximum = max(maximum, newScore[slot]);
      }
    }
    let offset = select(0.0, maximum, maximum > -1.0e29);
    for (var slot = 0u; slot < K; slot++) {
      if (newScore[slot] > -1.0e29) {
        newScore[slot] -= offset;
      }
      scores[scoresOffset + point * SCORE_STRIDE + slot] = newScore[slot];
      backPointers[backPointersOffset + point * K + slot] = newBack[slot];
    }
    scores[scoresOffset + point * SCORE_STRIDE + K] = offset;
  }`}function ge(e,t){return`let first = trackOffsets[trackOffsetsOffset + index];
  let last = trackOffsets[trackOffsetsOffset + index + 1u];
  likelihoodSum = vec3<u32>(0u);
  ${e?`// Choose a shared scale from the actual finite terms, excluding sentinel scores.
  var maximumExponent = 0u;
  for (var point = first; point < last; point++) {
    ${t?`if (predecessors[predecessorsOffset + point] == DROPPED_FIX) { continue; }`:``}
    let row = scoresOffset + point * SCORE_STRIDE;
    maximumExponent = max(maximumExponent, getFixedPointExponentBits(scores[row + K]));
    for (var slot = 0u; slot < K; slot++) {
      let score = scores[row + slot];
      if (score > -1.0e29) { maximumExponent = max(maximumExponent, getFixedPointExponentBits(score)); }
    }
  }
  // At most two terms per uint32-indexed point: 33 bits of integer headroom cannot wrap.
  likelihoodUnitExponent = getFixedPointUnitExponent(maximumExponent, 33u);`:``}
  var current = NONE;
  var isPicking = true;
  for (var step = 0u; step < last - first; step++) {
    let point = last - 1u - step;
    ${t?`if (predecessors[predecessorsOffset + point] == DROPPED_FIX) {
      // Skipped: the walk continues with the slot chosen for the next retained fix.
      chosen[chosenOffset + point] = NONE;
      breaks[breaksOffset + point] = 0u;
      continue;
    }`:``}
    ${e?`// The scores of a stretch are renormalized per step: its log-likelihood is its final score
    // plus the amounts subtracted at its points.
    addToSum(scores[scoresOffset + point * SCORE_STRIDE + K]);`:``}
    if (isPicking) {
      var bestScore = -1.0e29;
      current = NONE;
      for (var slot = 0u; slot < K; slot++) {
        let score = scores[scoresOffset + point * SCORE_STRIDE + slot];
        if (score > bestScore) {
          bestScore = score;
          current = slot;
        }
      }
      if (current != NONE) {
        ${e?`addToSum(bestScore);`:``}
      }
    }
    chosen[chosenOffset + point] = current;
    var isBreak = current == NONE;
    var isBudgetBreak = false;
    isPicking = true;
    if (current != NONE) {
      let previous = backPointers[backPointersOffset + point * K + current];
      if (previous < K) {
        current = previous;
        isPicking = false;
      } else {
        isBreak = true;
        isBudgetBreak = previous == BUDGET_BREAK;
      }
    }
    breaks[breaksOffset + point] = select(0u, select(1u, 2u, isBudgetBreak), isBreak && point > first);
  }
  ${e?`logLikelihoods[logLikelihoodsOffset + index] = getSum();`:``}`}function _e(){return`${t}
var<private> likelihoodSum: vec3<u32> = vec3<u32>(0u);
var<private> likelihoodUnitExponent: i32 = 0;
fn addToSum(term: f32) {
  likelihoodSum = addFixedPoint(likelihoodSum, quantizeFixedPoint(term, likelihoodUnitExponent));
}
fn getSum() -> f32 {
  return getFixedPointFloat(likelihoodSum, likelihoodUnitExponent);
}`}function ve(e){return`let base = hopsOffset + index * 5u;
  hops[base] = 0u;
  let slot = chosen[chosenOffset + index];
  if (slot == NONE) {
    return;
  }
  let toEdge = getCandidateEdge(index, slot);
  hops[base + 4u] = toEdge;
  ${e?`let previous = predecessors[predecessorsOffset + index];
  if (previous >= DROPPED_FIX || breaks[breaksOffset + index] != 0u) {`:`let previous = index - 1u;
  if (index == 0u || pointStarts[pointStartsOffset + index] != 0u || breaks[breaksOffset + index] != 0u) {`}
    hops[base] = 1u;
    return;
  }
  let fromSlot = chosen[chosenOffset + previous];
  let fromEdge = getCandidateEdge(previous, fromSlot);
  let fromFraction = getCandidateFraction(previous, fromSlot);
  if (toEdge == fromEdge && getCandidateFraction(index, slot) >= fromFraction) {
    hops[base] = 3u;
    return;
  }
  let straight = networkDistance(readPoint(index), readPoint(previous));
  let bound = straight * parameters[parametersOffset + 3u] + parameters[parametersOffset + 4u];
  let tail = (1.0 - fromFraction) * edgeLength(fromEdge);
  hops[base] = 2u;
  hops[base + 1u] = edgeTarget(fromEdge);
  hops[base + 2u] = edgeSource(toEdge);
  hops[base + 3u] = bitcast<u32>(bound - tail);`}var T=[`id`,`spatialContext`,`positions`,`trackOffsets`,`parameters`,`topology`,`candidateCount`,`cellSize`,`bounds`,`entryCapacity`,`routeNodeBudget`,`minimumFixSpacingSigmas`,`traversedEdgeCapacity`,`routeTable`,`output`,`pointCount`,`trackCount`,`nodeCount`,`edgeCount`],E=[`minimum`,`maximum`],D=[`offsets`,`neighbors`,`weights`,`nodePositions`],O=[`offsets`,`targets`,`costs`],k=[`status`,`entryCount`],A=[`complete`],j=[`matchedEdges`,`matchedFractions`,`matchedOffsets`,`snapDistances`,`snappedPositions`,`breaks`,`trackLogLikelihoods`,`matchedCount`,`breakCount`,`status`,`traversedEdges`],M=[`overflow`,`candidateOverflow`,`routeOverflow`],N=[`edges`,`counts`,`status`],P=[`overflow`,`candidateOverflow`];function F(e,t){let r=a(e,T),i=r.bounds&&a(r.bounds,E),o=r.routeTable&&a(r.routeTable,[...O,t,...k]),s=r.output&&a(r.output,j),c=s?.traversedEdges&&a(s.traversedEdges,N);return Object.freeze({...r,...r.spatialContext?{spatialContext:n(r.spatialContext)}:{},...r.topology?{topology:a(r.topology,D)}:{},...i?{bounds:Object.freeze({...i,minimum:Object.freeze([...i.minimum]),maximum:Object.freeze([...i.maximum])})}:{},...o?{routeTable:Object.freeze({...o,...o.status?{status:a(o.status,A)}:{}})}:{},...s?{output:Object.freeze({...s,...s.status?{status:a(s.status,M)}:{},...c?{traversedEdges:Object.freeze({...c,...c.status?{status:a(c.status,P)}:{}})}:{}})}:{}})}var I=Object.freeze({...s,measure:`distance`}),L=`GPUMapMatching`,ye=3212836864,be=16,R=Math.floor(4294967295/be**2),z=2**24;function xe(e){return Math.min(R,g(e,12))}function Se(e){return g(e,4)}function Ce(e,t=8,n=!1){return Math.min(g(e,t*(t+1)*4),g(e,t*12),g(e,(t+1)*4),g(e,8),n?g(e,20):1/0)}function B(t){let n=t.spatialContext,r=[t.sigma,t.beta,t.searchRadius,t.routeFactor??3,t.routeSlack??50],i=new Float32Array(8),a=[`sigma`,`beta`,`searchRadius`,`routeFactor`,`routeSlack`];for(let t=0;t<a.length;t++){let n=a[t],o=Math.fround(r[t]);b(`GPUMapMatching`,n,o,0),t<2&&e(`GPUMapMatching`,o>0,`${n} must be positive after float32 conversion; received ${r[t]}`),i[t]=o}return o(`GPUMapMatching`,n,i[0]),o(`GPUMapMatching`,n,i[2]),i}var V=class{id;props;pointCount;trackCount;nodeCount;edgeCount;candidateCount;gridWidth;gridHeight;spatialContext;constructor(t){t=F(t,`builtCostLimit`),this.id=t.id??`map-matching`,this.props=t;let{id:n,props:r}={id:this.id,props:t},{output:i}=t;this.spatialContext=c(n,t.spatialContext,I);let a=ee(this.spatialContext);a!==void 0&&v(n,`spatialContext.sphereRadius`,a);let o=S(n,t.topology,{nodePositions:!0});_(t.positions,[`float32x2`],`${n} positions`),_(t.parameters,[`float32`],`${n} parameters`);for(let[e,r]of[[`trackOffsets`,t.trackOffsets],[`output.matchedEdges`,i.matchedEdges],[`output.breaks`,i.breaks],[`output.matchedCount`,i.matchedCount],[`output.breakCount`,i.breakCount],[`output.status.overflow`,i.status?.overflow],[`output.status.candidateOverflow`,i.status?.candidateOverflow],[`output.status.routeOverflow`,i.status?.routeOverflow],[`output.traversedEdges.edges`,i.traversedEdges?.edges],[`output.traversedEdges.counts`,i.traversedEdges?.counts],[`output.traversedEdges.status.overflow`,i.traversedEdges?.status?.overflow],[`output.traversedEdges.status.candidateOverflow`,i.traversedEdges?.status?.candidateOverflow]])r&&_(r,[`uint32`],`${n} ${e}`);for(let[e,t]of[[`output.matchedFractions`,i.matchedFractions],[`output.matchedOffsets`,i.matchedOffsets],[`output.snapDistances`,i.snapDistances],[`output.trackLogLikelihoods`,i.trackLogLikelihoods]])t&&_(t,[`float32`],`${n} ${e}`);if(i.snappedPositions&&_(i.snappedPositions,[`float32x2`],`${n} output.snappedPositions`),this.pointCount=t.positions.length,this.trackCount=t.trackOffsets.length-1,this.nodeCount=o.nodeCount,this.edgeCount=o.edgeCount,m(n,`topology edges`,this.edgeCount,R),this.candidateCount=t.candidateCount??8,this.trackCount<1)throw Error(`${n} trackOffsets needs at least one track`);if(this.pointCount<1||this.edgeCount<1||this.nodeCount<1)throw Error(`${n} needs at least one point, node and edge`);if(t.parameters.length!==8)throw Error(`${n} parameters must contain 8 rows`);h(n,`candidateCount`,this.candidateCount,1,8),h(n,`routeNodeBudget`,t.routeNodeBudget??64,8,128),b(n,`cellSize`,t.cellSize),e(n,Math.fround(t.cellSize)>0,`cellSize must be positive in float32`);let[s,l]=t.bounds.minimum,[u,d]=t.bounds.maximum;for(let[e,t]of[[`minimum.x`,s],[`minimum.y`,l],[`maximum.x`,u],[`maximum.y`,d]])b(n,`bounds.${e}`,t);if(!(u>s)||!(d>l))throw Error(`${n} bounds must have a positive extent`);if(this.gridWidth=Math.max(1,Math.ceil((u-s)/t.cellSize)),this.gridHeight=Math.max(1,Math.ceil((d-l)/t.cellSize)),m(n,`cellSize grid cells`,this.gridWidth*this.gridHeight,z),t.entryCapacity!==void 0&&h(n,`entryCapacity`,t.entryCapacity),t.minimumFixSpacingSigmas!==void 0){if(!(t.minimumFixSpacingSigmas>=0)||!Number.isFinite(t.minimumFixSpacingSigmas))throw Error(`${n} minimumFixSpacingSigmas must be a non-negative number`);b(n,`minimumFixSpacingSigmas`,t.minimumFixSpacingSigmas,0)}if(i.traversedEdges){h(n,`traversedEdgeCapacity`,t.traversedEdgeCapacity??0);let{edges:e,counts:r}=i.traversedEdges,a=i.traversedEdges.status?.overflow;if(e.length!==this.trackCount*t.traversedEdgeCapacity)throw Error(`${n} output.traversedEdges.edges must contain trackCount * traversedEdgeCapacity rows`);if(r.length!==this.trackCount)throw Error(`${n} output.traversedEdges.counts must contain ${this.trackCount} rows`);if(a&&a.length!==1)throw Error(`${n} output.traversedEdges.status.overflow must contain 1 rows`);let o=i.traversedEdges.status?.candidateOverflow;if(o&&o.length!==1)throw Error(`${n} output.traversedEdges.status.candidateOverflow must contain 1 rows`)}for(let[e,t,r]of[[`matchedEdges`,i.matchedEdges,this.pointCount],[`matchedFractions`,i.matchedFractions,this.pointCount],[`matchedOffsets`,i.matchedOffsets,this.pointCount],[`snapDistances`,i.snapDistances,this.pointCount],[`snappedPositions`,i.snappedPositions,this.pointCount],[`breaks`,i.breaks,this.pointCount],[`trackLogLikelihoods`,i.trackLogLikelihoods,this.trackCount],[`matchedCount`,i.matchedCount,1],[`breakCount`,i.breakCount,1],[`status.overflow`,i.status?.overflow,1],[`status.candidateOverflow`,i.status?.candidateOverflow,1],[`status.routeOverflow`,i.status?.routeOverflow,1]])if(t&&t.length!==r)throw Error(`${n} output.${e} must contain ${r} rows`);let{routeTable:f}=t;if(f){for(let[e,t]of[[`routeTable.offsets`,f.offsets],[`routeTable.targets`,f.targets],[`routeTable.status.complete`,f.status?.complete]])t&&_(t,[`uint32`],`${n} ${e}`);if(_(f.costs,[`float32`],`${n} routeTable.costs`),e(n,f.builtCostLimit!=null,`routeTable.builtCostLimit is required`),_(f.builtCostLimit,[`float32`],`${n} routeTable.builtCostLimit`),f.offsets.length!==this.nodeCount+1)throw Error(`${n} routeTable.offsets must contain nodeCount + 1 rows`);if(f.costs.length!==f.targets.length)throw Error(`${n} routeTable.costs length must equal routeTable.targets length`);for(let[e,t]of[[`builtCostLimit`,f.builtCostLimit],[`status.complete`,f.status?.complete]])if(t&&t.length!==1)throw Error(`${n} routeTable.${e} must contain exactly one row`)}let p=W(t);y(n,p,U(t)),x(n,Object.fromEntries(p.map((e,t)=>[`output ${t}`,e])))}getCommandNodes(e){let{id:t,props:n,pointCount:a,trackCount:o,nodeCount:s,edgeCount:c,candidateCount:_}=this,{output:v}=n;p(t,e,[...U(n),...W(n)]),te(e,t,Object.fromEntries([...U(n),...W(n)].map((e,t)=>[`view ${t}`,e]))),m(t,`topology edges`,c,xe(e.device)),m(t,`positions rows`,a,Ce(e.device,_,!!v.traversedEdges)),v.traversedEdges&&m(t,`trackCount * traversedEdgeCapacity`,o*n.traversedEdgeCapacity,g(e.device,4));let y=Se(e.device);n.entryCapacity!==void 0&&h(t,`entryCapacity`,n.entryCapacity,1,y);let b=n.routeNodeBudget??64,x=(n.minimumFixSpacingSigmas??0)>0,{traversedEdges:S}=v,C=this.gridWidth*this.gridHeight,T=n.entryCapacity??Math.min(16*c+256,y);for(let[r,o]of Object.entries({edgeTable:c*12,grid:C*4,entries:T*4,candidates:a*_*12,routes:a*_*(_+1)*4,scores:a*(_+1)*4,backPointers:a*_*4,points:a*4,...S?{hops:a*5*4}:{},...Object.fromEntries([...U(n),...W(n)].filter(e=>e!==void 0).map((e,t)=>[`view ${t}`,i(e).size]))}))f(e.device,t,r,o,`reduce point count, entryCapacity or grid cells`);let[E,D]=n.bounds.minimum,O=n.bounds.maximum[0],k=ee(this.spatialContext),A=(n,i,a)=>r(e,`${t}-${n}`,i,Math.max(a,1)),j=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),M=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),N=`${ne}
const POINT_COUNT: u32 = ${a}u;
const NODE_COUNT: u32 = ${s}u;
const EDGE_COUNT: u32 = ${c}u;
const K: u32 = ${_}u;
// Route rows: K route lengths, then the number of nodes the route search dropped (an exact f32).
const ROUTE_STRIDE: u32 = ${_+1}u;
const NONE: u32 = 0xffffffffu;
// Back pointer of a restart where a route search into the point dropped nodes: a budget break.
const BUDGET_BREAK: u32 = 0xfffffffeu;
// Predecessor of a fix dropped by the minimum fix spacing (NONE marks the first fix of a track).
const DROPPED_FIX: u32 = 0xfffffffeu;
// Score rows: K scores, then the offset subtracted from them (per-step renormalization).
const SCORE_STRIDE: u32 = ${_+1}u;
const NEG: f32 = -1.0e30;
const GRID_WIDTH: u32 = ${this.gridWidth}u;
const GRID_HEIGHT: u32 = ${this.gridHeight}u;
const CELL_COUNT: u32 = ${C}u;
const ENTRY_CAPACITY: u32 = ${T}u;
const GRID_MINIMUM: vec2<f32> = vec2<f32>(${H(E)}, ${H(D)});
const CELL_SIZE: f32 = ${H(n.cellSize)};
const MAX_EDGE_SPAN: u32 = ${be}u;
fn getCellX(x: f32) -> u32 {
  return u32(clamp(floor(getScaledQuotient(x - GRID_MINIMUM.x, CELL_SIZE, 1.0, 0)), 0.0, f32(GRID_WIDTH - 1u)));
}
fn getCellY(y: f32) -> u32 {
  return u32(clamp(floor(getScaledQuotient(y - GRID_MINIMUM.y, CELL_SIZE, 1.0, 0)), 0.0, f32(GRID_HEIGHT - 1u)));
}
${re(k)}
${Te(k!==void 0,E,O)}`,P=`
fn edgeSource(edge: u32) -> u32 { return edgeTable[edgeTableOffset + edge * 3u]; }
fn edgeTarget(edge: u32) -> u32 { return edgeTable[edgeTableOffset + edge * 3u + 1u]; }
fn edgeLength(edge: u32) -> f32 { return bitcast<f32>(edgeTable[edgeTableOffset + edge * 3u + 2u]); }
fn isEdgeValid(edge: u32) -> bool { return edgeLength(edge) >= 0.0; }`,F=(n,r,i,a,o=``)=>u(e,{id:`${t}-${n}`,operation:L,variant:n,bindings:r,invocationCount:i,declarations:`${N}
${r.some(e=>e.name===`nodePositions`)?`fn readNode(node: u32) -> vec2<f32> {
  return vec2<f32>(nodePositions[nodePositionsOffset + node * 2u], nodePositions[nodePositionsOffset + node * 2u + 1u]);
}`:``}
${o}`,body:a}),I=A(`edge-table`,`uint32`,c*3),R=A(`cell-counts`,`uint32`,C),z=A(`cell-ends`,`uint32`,C),B=A(`cursors`,`uint32`,C),V=A(`entries`,`uint32`,T),G=A(`candidates`,`uint32`,a*_*3),K=A(`point-starts`,`uint32`,a),q=A(`predecessors`,`uint32`,a),J=A(`routes`,`float32`,a*_*(_+1)),De=A(`scores`,`float32`,a*(_+1)),Oe=A(`back-pointers`,`uint32`,a*_),Y=A(`chosen`,`uint32`,a),X=v.breaks??A(`breaks`,`uint32`,a),Z=v.status?.candidateOverflow??A(`candidate-overflow`,`uint32`,1),ke=()=>{let{routeTable:e}=n;if(!e?.status?.complete)return[];let t=e.status.complete;return[F(`route-bounds`,[x?j(`predecessors`,q):j(`pointStarts`,K),j(`points`,n.positions,`f32`),j(`parameters`,n.parameters,`f32`),j(`candidates`,G),j(`edgeTable`,I),M(`routes`,J,`f32`),j(`tableCostLimit`,e.builtCostLimit,`f32`),j(`tableComplete`,t)],a*_,`let point = index / K;
  let fromSlot = index % K;
  let base = routesOffset + index * ROUTE_STRIDE;
  routes[base + K] = -1.0;
  ${le(x)}
  if (tableComplete[tableCompleteOffset] == 0u) { return; }
  let fromEdge = getCandidateEdge(previous, fromSlot);
  if (fromEdge == NONE) {
    return;
  }
  let straight = networkDistance(readPoint(point), readPoint(previous));
  let bound = straight * parameters[parametersOffset + 3u] + parameters[parametersOffset + 4u];
  let tail = (1.0 - getCandidateFraction(previous, fromSlot)) * edgeLength(fromEdge);
  let remaining = bound - tail;
  if (!(remaining >= 0.0) || !(remaining <= tableCostLimit[tableCostLimitOffset]) ||
      edgeTarget(fromEdge) >= NODE_COUNT) {
    return;
  }
  routes[base] = bound;
  routes[base + K] = remaining;`,`${P}
${w()}`),F(`route-table`,[j(`candidates`,G),j(`edgeTable`,I),M(`routes`,J,`f32`),j(`tableOffsets`,e.offsets),j(`tableTargets`,e.targets),j(`tableCosts`,e.costs,`f32`),...x?[j(`predecessors`,q)]:[]],a*_,de(x),`${P}
${ue()}`)]},Q=[];v.status?.overflow&&Q.push(d(e,{id:`${t}-clear-output-overflow`,operation:L,view:v.status.overflow,type:`u32`,value:`0u`})),Q.push(d(e,{id:`${t}-clear-edge-table`,operation:L,view:I,type:`u32`,value:`${ye}u`}),F(`edge-table`,[j(`adjacency`,n.topology.offsets),j(`edgeTargets`,n.topology.neighbors),j(`nodePositions`,n.topology.nodePositions,`f32`),M(`edgeTable`,I)],s,`let end = min(adjacency[adjacencyOffset + index + 1u], EDGE_COUNT);
  let start = readNode(index);
  for (var edge = adjacency[adjacencyOffset + index]; edge < end; edge++) {
    let targetNode = edgeTargets[edgeTargetsOffset + edge];
    var length = -1.0;
    if (targetNode < NODE_COUNT) {
      length = networkDistance(start, readNode(targetNode));
    }
    edgeTable[edgeTableOffset + edge * 3u] = index;
    edgeTable[edgeTableOffset + edge * 3u + 1u] = targetNode;
    edgeTable[edgeTableOffset + edge * 3u + 2u] = bitcast<u32>(length);
  }`),d(e,{id:`${t}-clear-counts`,operation:L,view:R,type:`u32`,value:`0u`}),d(e,{id:`${t}-clear-cursors`,operation:L,view:B,type:`u32`,value:`0u`}),d(e,{id:`${t}-clear-overflow`,operation:L,view:Z,type:`u32`,value:`0u`}));let $=`let a = readNode(edgeSource(index));
  let b = readNode(edgeTarget(index));
  let gridXA = getGridX(a.x);
  let gridXB = getGridXNear(b.x, a.x, gridXA);
  let cellX0 = getCellX(min(gridXA, gridXB));
  let cellX1 = getCellX(max(gridXA, gridXB));
  let cellY0 = getCellY(min(a.y, b.y));
  let cellY1 = getCellY(max(a.y, b.y));`;if(Q.push(F(`cell-count`,[j(`edgeTable`,I),j(`nodePositions`,n.topology.nodePositions,`f32`),M(`cellCounts`,R,`atomic<u32>`)],c,`if (!isEdgeValid(index)) {
    return;
  }
  ${$}
  for (var cellY = cellY0; cellY <= min(cellY1, cellY0 + MAX_EDGE_SPAN - 1u); cellY++) {
    for (var cellX = cellX0; cellX <= min(cellX1, cellX0 + MAX_EDGE_SPAN - 1u); cellX++) {
      atomicAdd(&cellCounts[cellCountsOffset + cellY * GRID_WIDTH + cellX], 1u);
    }
  }`,P),...new l({id:`${t}-cell-scan`,input:R,output:z,mode:`inclusive`}).getCommandNodes(e),F(`cell-fill`,[j(`edgeTable`,I),j(`nodePositions`,n.topology.nodePositions,`f32`),j(`cellEnds`,z),M(`cursors`,B,`atomic<u32>`),M(`entries`,V),M(`overflow`,Z,`atomic<u32>`)],c,`if (!isEdgeValid(index)) {
    return;
  }
  ${$}
  if (cellX1 - cellX0 >= MAX_EDGE_SPAN || cellY1 - cellY0 >= MAX_EDGE_SPAN) {
    atomicStore(&overflow[overflowOffset], 1u);
  }
  for (var cellY = cellY0; cellY <= min(cellY1, cellY0 + MAX_EDGE_SPAN - 1u); cellY++) {
    for (var cellX = cellX0; cellX <= min(cellX1, cellX0 + MAX_EDGE_SPAN - 1u); cellX++) {
      let cell = cellY * GRID_WIDTH + cellX;
      let start = select(0u, cellEnds[cellEndsOffset + cell - 1u], cell > 0u);
      let slot = start + atomicAdd(&cursors[cursorsOffset + cell], 1u);
      if (slot < ENTRY_CAPACITY) {
        entries[entriesOffset + slot] = index;
      } else {
        atomicStore(&overflow[overflowOffset], 1u);
      }
    }
  }`,P),F(`candidates`,[j(`points`,n.positions,`f32`),j(`nodePositions`,n.topology.nodePositions,`f32`),j(`edgeTable`,I),j(`cellEnds`,z),j(`entries`,V),j(`parameters`,n.parameters,`f32`),M(`candidates`,G)],a,`let point = vec2<f32>(points[pointsOffset + index * 2u], points[pointsOffset + index * 2u + 1u]);
  ${we(k!==void 0)}
  var bestEdge: array<u32, ${_}>;
  var bestFraction: array<f32, ${_}>;
  var bestDistance: array<f32, ${_}>;
  for (var slot = 0u; slot < K; slot++) {
    bestEdge[slot] = NONE;
    bestFraction[slot] = 0.0;
    bestDistance[slot] = 0.0;
  }
  let cellY0 = getCellY(point.y - latitudeExtent);
  let cellY1 = getCellY(point.y + latitudeExtent);
  for (var windowIndex = 0u; windowIndex < WINDOW_COUNT; windowIndex++) {
  let longitudeRange = getLongitudeRange(getGridX(point.x), longitudeExtent, windowIndex);
  if (longitudeRange.x > longitudeRange.y) {
    continue;
  }
  let cellX0 = getCellX(longitudeRange.x);
  let cellX1 = getCellX(longitudeRange.y);
  for (var cellY = cellY0; cellY <= cellY1; cellY++) {
    for (var cellX = cellX0; cellX <= cellX1; cellX++) {
      let cell = cellY * GRID_WIDTH + cellX;
      let start = select(0u, cellEnds[cellEndsOffset + cell - 1u], cell > 0u);
      let end = min(cellEnds[cellEndsOffset + cell], ENTRY_CAPACITY);
      for (var entry = start; entry < end; entry++) {
        let edge = entries[entriesOffset + entry];
        let origin = readNode(edgeSource(edge));
        let segmentEnd = readNode(edgeTarget(edge));
        let fraction = networkSegmentFraction(point, origin, segmentEnd);
        let distance = networkSegmentDistance(point, origin, segmentEnd, fraction);
        if (!(distance <= radius)) {
          continue;
        }
        var isKnown = false;
        for (var slot = 0u; slot < K; slot++) {
          isKnown = isKnown || bestEdge[slot] == edge;
        }
        if (isKnown) {
          continue;
        }
        // Insertion into the sorted list; the last slot is dropped when full.
        var position = K;
        for (var slot = 0u; slot < K; slot++) {
          if (position == K && (bestEdge[slot] == NONE || distance < bestDistance[slot] ||
              (distance == bestDistance[slot] && edge < bestEdge[slot]))) {
            position = slot;
          }
        }
        if (position < K) {
          for (var slot = K - 1u; slot > position; slot--) {
            bestEdge[slot] = bestEdge[slot - 1u];
            bestFraction[slot] = bestFraction[slot - 1u];
            bestDistance[slot] = bestDistance[slot - 1u];
          }
          bestEdge[position] = edge;
          bestFraction[position] = fraction;
          bestDistance[position] = distance;
        }
      }
    }
  }
  }
  for (var slot = 0u; slot < K; slot++) {
    let base = candidatesOffset + (index * K + slot) * 3u;
    candidates[base] = bestEdge[slot];
    candidates[base + 1u] = bitcast<u32>(bestFraction[slot]);
    candidates[base + 2u] = bitcast<u32>(bestDistance[slot]);
  }`,`${P}
${Ee(k!==void 0,O)}`),...x?[d(e,{id:`${t}-clear-predecessors`,operation:L,view:q,type:`u32`,value:`0xffffffffu`}),F(`fix-filter`,[j(`trackOffsets`,n.trackOffsets),j(`points`,n.positions,`f32`),j(`parameters`,n.parameters,`f32`),M(`predecessors`,q)],o,`let first = trackOffsets[trackOffsetsOffset + index];
  let last = min(trackOffsets[trackOffsetsOffset + index + 1u], POINT_COUNT);
  let minimumSpacing = max(parameters[parametersOffset], 1.0e-6) * MINIMUM_FIX_SPACING_SIGMAS;
  var kept = NONE;
  for (var point = first; point < last; point++) {
    var predecessor = kept;
    if (kept != NONE && networkDistance(readFixPoint(point), readFixPoint(kept)) < minimumSpacing) {
      predecessor = DROPPED_FIX;
    } else {
      kept = point;
    }
    predecessors[predecessorsOffset + point] = predecessor;
  }`,`const MINIMUM_FIX_SPACING_SIGMAS: f32 = ${H(n.minimumFixSpacingSigmas)};
fn readFixPoint(point: u32) -> vec2<f32> {
  return vec2<f32>(points[pointsOffset + point * 2u], points[pointsOffset + point * 2u + 1u]);
}`)]:[d(e,{id:`${t}-clear-starts`,operation:L,view:K,type:`u32`,value:`0u`}),F(`starts`,[j(`trackOffsets`,n.trackOffsets),M(`pointStarts`,K)],o,`let first = trackOffsets[trackOffsetsOffset + index];
  if (first < POINT_COUNT) {
    pointStarts[pointStartsOffset + first] = 1u;
  }`)],...ke(),F(`routes`,[x?j(`predecessors`,q):j(`pointStarts`,K),j(`points`,n.positions,`f32`),j(`nodePositions`,n.topology.nodePositions,`f32`),j(`adjacency`,n.topology.offsets),j(`edgeTable`,I),j(`candidates`,G),j(`parameters`,n.parameters,`f32`),M(`routes`,J,`f32`)],a*_,ce(!!n.routeTable?.status?.complete,x),oe(b,ae(b),_,P)),F(`forward`,[j(`trackOffsets`,n.trackOffsets),j(`points`,n.positions,`f32`),j(`candidates`,G),j(`parameters`,n.parameters,`f32`),j(`routes`,J,`f32`),M(`scores`,De,`f32`),M(`backPointers`,Oe),...x?[j(`predecessors`,q)]:[]],o,he(x),me(_)),F(`backward`,[j(`trackOffsets`,n.trackOffsets),j(`scores`,De,`f32`),j(`backPointers`,Oe),M(`chosen`,Y),M(`breaks`,X),...v.trackLogLikelihoods?[M(`logLikelihoods`,v.trackLogLikelihoods,`f32`)]:[],...x?[j(`predecessors`,q)]:[]],o,ge(!!v.trackLogLikelihoods,x),_e())),v.status?.routeOverflow&&Q.push(d(e,{id:`${t}-clear-route-overflow`,operation:L,view:v.status.routeOverflow,type:`u32`,value:`0u`})),Q.push(F(`route-status`,[j(`routes`,J,`f32`),M(`overflow`,Z,`atomic<u32>`),...v.status?.routeOverflow?[M(`routeOverflow`,v.status.routeOverflow,`atomic<u32>`)]:[]],a*_,`let dropped = u32(routes[routesOffset + index * ROUTE_STRIDE + K]);
  if (dropped == 0u) {
    return;
  }
  atomicStore(&overflow[overflowOffset], 1u);
  ${v.status?.routeOverflow?`// Saturating sum: an add that wraps pins the total at the maximum, and every later add
  // that wraps from there pins it again.
  let previous = atomicAdd(&routeOverflow[routeOverflowOffset], dropped);
  if (previous + dropped < previous) {
    atomicMax(&routeOverflow[routeOverflowOffset], 0xffffffffu);
  }`:``}`)),Q.push(F(`matched`,[j(`candidates`,G),j(`chosen`,Y),j(`edgeTable`,I),M(`matchedEdges`,v.matchedEdges),...v.matchedFractions?[M(`fractions`,v.matchedFractions,`f32`)]:[],...v.matchedOffsets?[M(`offsets`,v.matchedOffsets,`f32`)]:[],...v.snapDistances?[M(`distances`,v.snapDistances,`f32`)]:[]],a,`let slot = chosen[chosenOffset + index];
  let isMatched = slot != NONE;
  let base = candidatesOffset + (index * K + min(slot, K - 1u)) * 3u;
  let edge = candidates[base];
  matchedEdges[matchedEdgesOffset + index] = select(NONE, edge, isMatched);
  ${v.matchedFractions?`fractions[fractionsOffset + index] = select(-1.0, bitcast<f32>(candidates[base + 1u]), isMatched);`:``}
  ${v.matchedOffsets?`offsets[offsetsOffset + index] = select(-1.0, bitcast<f32>(candidates[base + 1u]) * edgeLength(select(0u, edge, isMatched)), isMatched);`:``}
  ${v.snapDistances?`distances[distancesOffset + index] = select(-1.0, bitcast<f32>(candidates[base + 2u]), isMatched);`:``}`,P)),S){let r=A(`hops`,`uint32`,a*5),i=n.traversedEdgeCapacity,s=A(`traversed-status`,`uint32`,2);Q.push(d(e,{id:`${t}-clear-traversed-overflow`,operation:L,view:s,type:`u32`,value:`0u`}),F(`hops`,[j(`chosen`,Y),j(`breaks`,X),j(`candidates`,G),j(`points`,n.positions,`f32`),j(`parameters`,n.parameters,`f32`),j(`edgeTable`,I),x?j(`predecessors`,q):j(`pointStarts`,K),M(`hops`,r)],a,ve(x),`${P}
${w()}`),F(`route-edges`,[j(`trackOffsets`,n.trackOffsets),j(`hops`,r),j(`nodePositions`,n.topology.nodePositions,`f32`),j(`adjacency`,n.topology.offsets),j(`edgeTable`,I),M(`traversedEdges`,S.edges),M(`traversedCounts`,S.counts),M(`traversedStatus`,s,`atomic<u32>`)],o,pe(),`const EDGE_CAPACITY: u32 = ${i}u;
${se(b,ae(b),_,P)}
${fe(b)}`)),Q.push(F(`traversed-status`,[j(`traversedStatus`,s),M(`candidateOverflow`,Z,`atomic<u32>`),...S.status?.overflow?[M(`outputOverflow`,S.status.overflow)]:[],...S.status?.candidateOverflow?[M(`outputCandidateOverflow`,S.status.candidateOverflow)]:[]],1,`let lost = traversedStatus[traversedStatusOffset + 1u];
  if (lost != 0u) { atomicStore(&candidateOverflow[candidateOverflowOffset], 1u); }
  ${S.status?.overflow?`outputOverflow[outputOverflowOffset] = traversedStatus[traversedStatusOffset];`:``}
  ${S.status?.candidateOverflow?`outputCandidateOverflow[outputCandidateOverflowOffset] = atomicLoad(&candidateOverflow[candidateOverflowOffset]);`:``}`))}if(v.snappedPositions&&Q.push(F(`positions`,[j(`points`,n.positions,`f32`),j(`candidates`,G),j(`chosen`,Y),j(`edgeTable`,I),j(`nodePositions`,n.topology.nodePositions,`f32`),M(`snappedPositions`,v.snappedPositions,`f32`)],a,`var position = vec2<f32>(points[pointsOffset + index * 2u], points[pointsOffset + index * 2u + 1u]);
  let slot = chosen[chosenOffset + index];
  if (slot != NONE) {
    let base = candidatesOffset + (index * K + slot) * 3u;
    let edge = candidates[base];
    let origin = readNode(edgeSource(edge));
    position = networkInterpolate(origin, readNode(edgeTarget(edge)), bitcast<f32>(candidates[base + 1u]));
  }
  snappedPositions[snappedPositionsOffset + index * 2u] = position.x;
  snappedPositions[snappedPositionsOffset + index * 2u + 1u] = position.y;`,P)),v.matchedCount||v.breakCount){let n=[v.matchedCount,v.breakCount].filter(e=>e);for(let r of n)Q.push(d(e,{id:`${t}-clear-${r===v.matchedCount?`matched`:`break`}-count`,operation:L,view:r,type:`u32`,value:`0u`}));let r=[],i=[];v.matchedCount&&(i.push(`if (chosen[chosenOffset + index] != NONE) { addCounter(${r.length}u, 1u); }`),r.push({target:`matchedCount`,word:0})),v.breakCount&&(i.push(`if (breaks[breaksOffset + index] != 0u) { addCounter(${r.length}u, 1u); }`),r.push({target:`breakCount`,word:0}));let o=ie({counters:r,rowCount:`POINT_COUNT`,rowSource:i.join(`
  `)});Q.push(u(e,{id:`${t}-summary`,operation:L,variant:`summary`,bindings:[j(`chosen`,Y),j(`breaks`,X),...v.matchedCount?[M(`matchedCount`,v.matchedCount,`atomic<u32>`)]:[],...v.breakCount?[M(`breakCount`,v.breakCount,`atomic<u32>`)]:[]],invocationCount:a,workgroupSize:256,guardIndex:!1,declarations:`${N}
${o.declarations}`,body:o.body}))}return Q}};function we(e){return e?`let radius = min(
    parameters[parametersOffset + 2u],
    2.0 * CELL_SIZE * GEODESIC_DEGREES_TO_RADIANS * NETWORK_EARTH_RADIUS
  );
  let latitudeExtent = getScaledQuotient(radius, NETWORK_EARTH_RADIUS, 1.0, 0) * GEODESIC_RADIANS_TO_DEGREES;
  let bandLatitude = min(abs(point.y) + latitudeExtent, 90.0);
  let longitudeExtent = min(latitudeExtent / max(geodesicCosLatitude(bandLatitude), 1.0e-6), 180.0);`:`let radius = min(parameters[parametersOffset + 2u], 2.0 * CELL_SIZE);
  let latitudeExtent = radius;
  let longitudeExtent = radius;`}function Te(e,t,n){return e?`const GRID_CENTER_X: f32 = ${H((t+n)/2)};
fn getGridX(x: f32) -> f32 {
  return GRID_CENTER_X + geodesicWrapLongitudeDelta(x - GRID_CENTER_X);
}
fn getGridXNear(x: f32, anchorX: f32, anchorGridX: f32) -> f32 {
  return anchorGridX + geodesicWrapLongitudeDelta(x - anchorX);
}`:`fn getGridX(x: f32) -> f32 {
  return x;
}
fn getGridXNear(x: f32, anchorX: f32, anchorGridX: f32) -> f32 {
  return x;
}`}function Ee(e,t){return e?`const WINDOW_COUNT: u32 = 3u;
const GRID_MAXIMUM_X: f32 = ${H(t)};
fn getLongitudeRange(x: f32, extent: f32, windowIndex: u32) -> vec2<f32> {
  let low = x - extent;
  let high = x + extent;
  let empty = vec2<f32>(1.0, 0.0);
  if (windowIndex == 1u) {
    let isWrapped = low < GRID_MINIMUM.x && low + 360.0 < GRID_MAXIMUM_X;
    return select(empty, vec2<f32>(low + 360.0, GRID_MAXIMUM_X), isWrapped);
  }
  if (windowIndex == 2u) {
    let isWrapped = high > GRID_MAXIMUM_X && high - 360.0 > GRID_MINIMUM.x;
    return select(empty, vec2<f32>(GRID_MINIMUM.x, high - 360.0), isWrapped);
  }
  return vec2<f32>(low, high);
}`:`const WINDOW_COUNT: u32 = 1u;
fn getLongitudeRange(x: f32, extent: f32, windowIndex: u32) -> vec2<f32> {
  return vec2<f32>(x - extent, x + extent);
}`}function H(e){let t=String(Math.fround(e));return/[.eE]/.test(t)?t:`${t}.0`}function U(e){return[e.positions,e.trackOffsets,...C(e.topology),e.parameters,e.routeTable?.offsets,e.routeTable?.targets,e.routeTable?.costs,e.routeTable?.builtCostLimit,e.routeTable?.status?.complete]}function W(e){let{output:t}=e;return[t.matchedEdges,t.matchedFractions,t.matchedOffsets,t.snapDistances,t.snappedPositions,t.breaks,t.trackLogLikelihoods,t.matchedCount,t.breakCount,t.status?.overflow,t.status?.candidateOverflow,t.status?.routeOverflow,t.traversedEdges?.edges,t.traversedEdges?.counts,t.traversedEdges?.status?.overflow,t.traversedEdges?.status?.candidateOverflow]}export{B as n,F as r,V as t};