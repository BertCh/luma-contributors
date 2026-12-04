import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t,s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-sort-DJW-ayr2.js";import{t as a}from"./gpu-compaction-By9Qv3eQ.js";import{A as o,D as s,O as c,_ as l,d as u,j as d,w as f,y as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as m,y as h}from"./spatial-context-DmS4L1rK.js";import{g}from"./wgsl-common-BKrfDSni.js";import{t as _}from"./sorted-segment-offsets-CEdZBaHs.js";import{n as v}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as y}from"./exact-geometry-wgsl-CRlROAfp.js";import{i as ee,r as b,v as te}from"./spatial-join-passes-vQPcJvPO.js";import{n as ne}from"./load-balanced-for-each-CnGbwNEl.js";import{a as x,i as S,r as re}from"./trajectory-common-pdQAJP1C.js";import{a as C,i as ie,n as ae,r as w}from"./trajectory-binding-validation-wnXxmVgH.js";import{n as T,t as E}from"./trajectory-counts-wgsl-CVOZcx6G.js";var D=`GPUZoneEvents`,oe=`0x80000000u`;function se(e){return e?{bindings:[{name:`timestamps`,view:e.timestamps,type:e.isWordMode?`u32`:`f32`,access:`read`},{name:`maximumGap`,view:e.maximumGap,type:`f32`,access:`read`}],declarations:`${S(e.isWordMode)}
fn isGapSegment(row: u32) -> bool {
  let limit = maximumGap[maximumGapOffset];
  return limit > 0.0 && rowTimeDifference(row, row - 1u) > limit;
}`}:{bindings:[],declarations:``}}var O=`
const NO_TRACK: u32 = 0xffffffffu;
fn findTrack(row: u32) -> u32 {
  if (row < trackOffsets[trackOffsetsOffset] || row >= trackOffsets[trackOffsetsOffset + TRACK_COUNT]) {
    return NO_TRACK;
  }
  var low = 0u;
  var high = TRACK_COUNT;
  loop {
    if (low >= high) { break; }
    let middle = (low + high) / 2u;
    if (trackOffsets[trackOffsetsOffset + middle] > row) { high = middle; } else { low = middle + 1u; }
  }
  return low - 1u;
}`;function k(e){return`const TRACK_COUNT: u32 = ${e.trackCount}u;
const ZONE_COUNT: u32 = ${e.zoneCount}u;
const EDGE_COUNT: u32 = ${e.edgeCount}u;
const CANDIDATE_CAPACITY: u32 = ${e.candidateCapacity}u;
const MAXIMUM_EVENTS_PER_TRACK: u32 = ${e.maximumEventsPerTrack}u;`}function A(e,t,n){return`fn ${e}(value: u32) -> u32 {
  if (value < ${t}[${t}Offset] || value >= ${t}[${t}Offset + ${n}u]) { return NO_INTERVAL; }
  var low = 0u;
  var high = ${n}u;
  loop {
    if (low >= high) { break; }
    let middle = (low + high) / 2u;
    if (${t}[${t}Offset + middle] > value) { high = middle; } else { low = middle + 1u; }
  }
  return low - 1u;
}`}function ce(e,t){let{zones:r}=t;return n(e,{id:t.id,operation:D,variant:`edges`,bindings:[{name:`positions`,view:r.positions,type:`f32`,access:`read`},{name:`featureOffsets`,view:r.featureOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:r.polygonOffsets,type:`u32`,access:`read`},{name:`ringOffsets`,view:r.ringOffsets,type:`u32`,access:`read`},{name:`edgeStarts`,view:t.edgeStarts,type:`f32`,access:`read_write`},{name:`edgeEnds`,view:t.edgeEnds,type:`f32`,access:`read_write`},{name:`edgeZones`,view:t.edgeZones,type:`u32`,access:`read_write`}],invocationCount:r.positions.length,declarations:`const NO_INTERVAL: u32 = 0xffffffffu;
${A(`findRing`,`ringOffsets`,r.ringOffsets.length-1)}
${A(`findPolygon`,`polygonOffsets`,r.polygonOffsets.length-1)}
${A(`findFeature`,`featureOffsets`,r.featureOffsets.length-1)}`,body:`let vertex = index;
  // A runtime expression keeps the quiet-NaN bit pattern out of const evaluation.
  let notANumber = bitcast<f32>(0x7fc00000u | (index & 0u));
  var zone = NO_INTERVAL;
  var start = vec2f(notANumber, notANumber);
  var end = vec2f(notANumber, notANumber);
  let ring = findRing(vertex);
  if (ring != NO_INTERVAL) {
    let ringStart = ringOffsets[ringOffsetsOffset + ring];
    let ringEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
    let polygon = findPolygon(ring);
    var feature = NO_INTERVAL;
    if (polygon != NO_INTERVAL) { feature = findFeature(polygon); }
    if (ringEnd - ringStart >= 3u && feature != NO_INTERVAL) {
      let next = select(vertex + 1u, ringStart, vertex + 1u >= ringEnd);
      let a = vec2f(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
      let b = vec2f(positions[positionsOffset + next * 2u], positions[positionsOffset + next * 2u + 1u]);
      let isRepeat = bitcast<u32>(a.x) == bitcast<u32>(b.x) && bitcast<u32>(a.y) == bitcast<u32>(b.y);
      if (!isRepeat) {
        zone = feature;
        start = a;
        end = b;
      }
    }
  }
  edgeStarts[edgeStartsOffset + vertex * 2u] = start.x;
  edgeStarts[edgeStartsOffset + vertex * 2u + 1u] = start.y;
  edgeEnds[edgeEndsOffset + vertex * 2u] = end.x;
  edgeEnds[edgeEndsOffset + vertex * 2u + 1u] = end.y;
  edgeZones[edgeZonesOffset + vertex] = zone;`})}function le(e,t){return n(e,{id:t.id,operation:D,variant:`clear`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read_write`},{name:`initialInside`,view:t.initialInside,type:`u32`,access:`read_write`}],invocationCount:Math.max(t.cellCount,4),body:`if (index < 4u) { state[stateOffset + index] = 0u; }
  if (index < ${t.cellCount}u) { initialInside[initialInsideOffset + index] = 0u; }`})}function ue(e,t){let{bvh:r,shape:i}=t;return n(e,{id:t.id,operation:D,variant:`probe`,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`trackOffsets`,view:t.trackOffsets,type:`u32`,access:`read`},{name:`nodeMinima`,view:r.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:r.nodeMaxima,type:`f32`,access:`read`},{name:`leafIds`,view:r.leafIds,type:`u32`,access:`read`},{name:`state`,view:t.state,type:`atomic<u32>`,access:`read_write`},{name:`candidatePairs`,view:t.candidatePairs,type:`u32`,access:`read_write`}],invocationCount:i.rowCount,declarations:`${T}
${b}
${k(i)}
const INTERNAL_NODE_COUNT: u32 = ${r.internalNodeCount}u;
${O}
${g}`,body:`let row = index;
  let track = findTrack(row);
  if (track == NO_TRACK) { return; }
  let isFirst = row == trackOffsets[trackOffsetsOffset + track];
  let current = vec2f(positions[positionsOffset + row * 2u], positions[positionsOffset + row * 2u + 1u]);
  if (!isFiniteValue(current.x) || !isFiniteValue(current.y)) { return; }
  var queryMinimum = current;
  var queryMaximum = vec2f(FLOAT32_MAXIMUM, current.y);
  if (!isFirst) {
    let previous = vec2f(positions[positionsOffset + (row - 1u) * 2u], positions[positionsOffset + (row - 1u) * 2u + 1u]);
    if (!isFiniteValue(previous.x) || !isFiniteValue(previous.y)) { return; }
    queryMinimum = min(previous, current);
    queryMaximum = max(previous, current);
  }
  let rowWord = select(row, row | ${oe}, isFirst);
  var node = 0u;
  loop {
    if (nodeOverlaps(node, queryMinimum, queryMaximum)) {
      if (node < INTERNAL_NODE_COUNT) {
        node = node * 2u + 1u;
        continue;
      }
      let edgeRow = leafIds[leafIdsOffset + node - INTERNAL_NODE_COUNT];
      if (edgeRow < EDGE_COUNT) {
        let slot = reserveTrajectoryCount();
        if (slot < CANDIDATE_CAPACITY) {
          candidatePairs[candidatePairsOffset + slot * 2u] = rowWord;
          candidatePairs[candidatePairsOffset + slot * 2u + 1u] = edgeRow;
        }
      }
    }
    loop {
      if (node == 0u || (node & 1u) == 1u) { break; }
      node = (node - 1u) / 2u;
    }
    if (node == 0u) { break; }
    node = node + 1u;
  }`})}function de(e,t){return n(e,{id:t.id,operation:D,variant:`crossing`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`candidatePairs`,view:t.candidatePairs,type:`u32`,access:`read`},{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`edgeStarts`,view:t.edgeStarts,type:`f32`,access:`read`},{name:`edgeEnds`,view:t.edgeEnds,type:`f32`,access:`read`},{name:`edgeZones`,view:t.edgeZones,type:`u32`,access:`read`},{name:`candidateKinds`,view:t.candidateKinds,type:`u32`,access:`read_write`},{name:`candidateParameters`,view:t.candidateParameters,type:`f32`,access:`read_write`}],invocationCount:t.shape.candidateCapacity,declarations:`${b}
${k(t.shape)}
${v}
${y}
fn cross2(a: vec2f, b: vec2f) -> f32 { return a.x * b.y - a.y * b.x; }`,body:`candidateKinds[candidateKindsOffset + index] = 0u;
  candidateParameters[candidateParametersOffset + index] = 0.0;
  if (index >= min(state[stateOffset], CANDIDATE_CAPACITY)) { return; }
  let rowWord = candidatePairs[candidatePairsOffset + index * 2u];
  let edge = candidatePairs[candidatePairsOffset + index * 2u + 1u];
  if (edgeZones[edgeZonesOffset + edge] >= ZONE_COUNT) { return; }
  let a = vec2f(edgeStarts[edgeStartsOffset + edge * 2u], edgeStarts[edgeStartsOffset + edge * 2u + 1u]);
  let b = vec2f(edgeEnds[edgeEndsOffset + edge * 2u], edgeEnds[edgeEndsOffset + edge * 2u + 1u]);
  if (!isFiniteValue(a.x) || !isFiniteValue(a.y) || !isFiniteValue(b.x) || !isFiniteValue(b.y)) { return; }
  let isRay = (rowWord & ${oe}) != 0u;
  let row = rowWord & 0x7fffffffu;
  let current = vec2f(positions[positionsOffset + row * 2u], positions[positionsOffset + row * 2u + 1u]);
  // Straddle rule of the perturbed point (see the boundary rule above): a.y >= y differs from b.y >= y.
  if (isRay && ((a.y >= current.y) == (b.y >= current.y))) { return; }
  var previous = current;
  if (!isRay) {
    previous = vec2f(positions[positionsOffset + (row - 1u) * 2u], positions[positionsOffset + (row - 1u) * 2u + 1u]);
  }
  // One batch of exact signs for both candidate kinds keeps a single orientSign call site:
  // the ray needs orient(a, b, current); the segment test all four.
  let exact = exactOrientSigns(
    select(4u, 1u, isRay),
    array<vec2f, 4>(a, a, previous, previous),
    array<vec2f, 4>(b, b, current, current),
    array<vec2f, 4>(current, previous, a, b)
  );
  if (isRay) {
    let side = sosPointSide(exact.signs.x, a, b);
    if (select((side < 0), (side > 0), (b.y > a.y))) { candidateKinds[candidateKindsOffset + index] = 2u; }
    return;
  }
  if (sosPointSide(exact.signs.y, a, b) == sosPointSide(exact.signs.x, a, b)) { return; }
  if (sosSegmentSide(exact.signs.z, previous, current) == sosSegmentSide(exact.signs.w, previous, current)) { return; }
  // Only the decision above is exact. The parameter places the event in time.
  let direction = current - previous;
  let edgeDirection = b - a;
  let offset = a - previous;
  let denominator = cross2(direction, edgeDirection);
  var along = 0.0;
  if (denominator != 0.0) {
    along = cross2(offset, edgeDirection) / denominator;
  } else {
    // Parallel track and edge: the perturbed crossing lies at the edge endpoint nearest the track.
    let length2 = dot(direction, direction);
    if (length2 > 0.0) { along = dot(offset, direction) / length2; }
  }
  along = select(0.0, clamp(along, 0.0, 1.0), isFiniteValue(along));
  candidateKinds[candidateKindsOffset + index] = 1u;
  candidateParameters[candidateParametersOffset + index] = along;`})}function fe(e,t){return n(e,{id:t.id,operation:D,variant:`initial-state`,bindings:[{name:`candidatePairs`,view:t.candidatePairs,type:`u32`,access:`read`},{name:`candidateKinds`,view:t.candidateKinds,type:`u32`,access:`read`},{name:`trackOffsets`,view:t.trackOffsets,type:`u32`,access:`read`},{name:`edgeZones`,view:t.edgeZones,type:`u32`,access:`read`},{name:`initialInside`,view:t.initialInside,type:`atomic<u32>`,access:`read_write`}],invocationCount:t.shape.candidateCapacity,declarations:`${k(t.shape)}
${O}`,body:`if (candidateKinds[candidateKindsOffset + index] != 2u) { return; }
  let row = candidatePairs[candidatePairsOffset + index * 2u] & 0x7fffffffu;
  let edge = candidatePairs[candidatePairsOffset + index * 2u + 1u];
  let track = findTrack(row);
  if (track == NO_TRACK) { return; }
  atomicXor(&initialInside[initialInsideOffset + track * ZONE_COUNT + edgeZones[edgeZonesOffset + edge]], 1u);`})}function pe(e,t){return n(e,{id:t.id,operation:D,variant:t.isWordMode?`event-time-words`:`event-time`,bindings:[{name:`candidatePairs`,view:t.candidatePairs,type:`u32`,access:`read`},{name:`candidateKinds`,view:t.candidateKinds,type:`u32`,access:`read`},{name:`candidateParameters`,view:t.candidateParameters,type:`f32`,access:`read`},{name:`timestamps`,view:t.timestamps,type:t.isWordMode?`u32`:`f32`,access:`read`},{name:`trackOffsets`,view:t.trackOffsets,type:`u32`,access:`read`},{name:`candidateTracks`,view:t.candidateTracks,type:`u32`,access:`read_write`},{name:`candidateTimes`,view:t.candidateTimes,type:`f32`,access:`read_write`},{name:`state`,view:t.state,type:`atomic<u32>`,access:`read_write`}],invocationCount:t.shape.candidateCapacity,declarations:`${k(t.shape)}
${O}
${S(t.isWordMode)}`,body:`candidateTracks[candidateTracksOffset + index] = TRACK_COUNT;
  candidateTimes[candidateTimesOffset + index] = 0.0;
  if (candidateKinds[candidateKindsOffset + index] != 1u) { return; }
  let row = candidatePairs[candidatePairsOffset + index * 2u];
  let track = findTrack(row);
  if (track == NO_TRACK) { return; }
  let firstRow = trackOffsets[trackOffsetsOffset + track];
  let base = rowTimeDifference(row - 1u, firstRow);
  let span = rowTimeDifference(row, row - 1u);
  let eventTime = max(base + candidateParameters[candidateParametersOffset + index] * span, 0.0);
  candidateTracks[candidateTracksOffset + index] = track;
  candidateTimes[candidateTimesOffset + index] = eventTime;
  atomicAdd(&state[stateOffset + 1u], 1u);`})}function me(e,t){let r=[],i;return t.variant===`edge`?(r.push({name:`candidatePairs`,view:t.candidatePairs,type:`u32`,access:`read`},{name:`candidateKinds`,view:t.candidateKinds,type:`u32`,access:`read`},{name:`identity`,view:t.identity,type:`u32`,access:`read_write`}),i=`identity[identityOffset + index] = index;
  let isEvent = candidateKinds[candidateKindsOffset + index] == 1u;
  keys[keysOffset + index] = select(0u, candidatePairs[candidatePairsOffset + index * 2u + 1u], isEvent);`):t.variant===`time`?(r.push({name:`order`,view:t.order,type:`u32`,access:`read`},{name:`candidateTimes`,view:t.candidateTimes,type:`f32`,access:`read`}),i=`keys[keysOffset + index] = bitcast<u32>(candidateTimes[candidateTimesOffset + order[orderOffset + index]]);`):(r.push({name:`order`,view:t.order,type:`u32`,access:`read`},{name:`candidateTracks`,view:t.candidateTracks,type:`u32`,access:`read`}),i=`keys[keysOffset + index] = candidateTracks[candidateTracksOffset + order[orderOffset + index]];`),r.push({name:`keys`,view:t.keys,type:`u32`,access:`read_write`}),n(e,{id:t.id,operation:D,variant:`sort-key-${t.variant}`,bindings:r,invocationCount:t.shape.candidateCapacity,body:i})}function he(e,t){return n(e,{id:t.id,operation:D,variant:`sorted-columns`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`order`,view:t.order,type:`u32`,access:`read`},{name:`candidatePairs`,view:t.candidatePairs,type:`u32`,access:`read`},{name:`edgeZones`,view:t.edgeZones,type:`u32`,access:`read`},{name:`candidateTimes`,view:t.candidateTimes,type:`f32`,access:`read`},{name:`sortedZones`,view:t.sortedZones,type:`u32`,access:`read_write`},{name:`sortedTimes`,view:t.sortedTimes,type:`f32`,access:`read_write`},{name:`sortedRows`,view:t.sortedRows,type:`u32`,access:`read_write`}],invocationCount:t.shape.candidateCapacity,body:`if (index >= state[stateOffset + 1u]) {
    sortedZones[sortedZonesOffset + index] = 0xffffffffu;
    sortedTimes[sortedTimesOffset + index] = 0.0;
    sortedRows[sortedRowsOffset + index] = 0xffffffffu;
    return;
  }
  let slot = order[orderOffset + index];
  let edge = candidatePairs[candidatePairsOffset + slot * 2u + 1u];
  sortedZones[sortedZonesOffset + index] = edgeZones[edgeZonesOffset + edge];
  sortedTimes[sortedTimesOffset + index] = candidateTimes[candidateTimesOffset + slot];
  sortedRows[sortedRowsOffset + index] = candidatePairs[candidatePairsOffset + slot * 2u];`})}function ge(e,t){return n(e,{id:t.id,operation:D,variant:`cell-keys`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`sortedTracks`,view:t.sortedTracks,type:`u32`,access:`read`},{name:`sortedZones`,view:t.sortedZones,type:`u32`,access:`read`},{name:`cellKeys`,view:t.cellKeys,type:`u32`,access:`read_write`},{name:`identity`,view:t.identity,type:`u32`,access:`read_write`}],invocationCount:t.shape.candidateCapacity,declarations:k(t.shape),body:`identity[identityOffset + index] = index;
  var key = TRACK_COUNT * ZONE_COUNT;
  if (index < state[stateOffset + 1u]) {
    key = sortedTracks[sortedTracksOffset + index] * ZONE_COUNT + sortedZones[sortedZonesOffset + index];
  }
  cellKeys[cellKeysOffset + index] = key;`})}function _e(e,t){let r=se(t.gap);return n(e,{id:t.id,operation:D,variant:t.gap.isWordMode?`gap-snap-words`:`gap-snap`,bindings:[...r.bindings,{name:`candidatePairs`,view:t.candidatePairs,type:`u32`,access:`read`},{name:`candidateKinds`,view:t.candidateKinds,type:`u32`,access:`read`},{name:`candidateParameters`,view:t.candidateParameters,type:`f32`,access:`read_write`}],invocationCount:t.shape.candidateCapacity,declarations:r.declarations,body:`if (candidateKinds[candidateKindsOffset + index] != 1u) { return; }
  if (isGapSegment(candidatePairs[candidatePairsOffset + index * 2u])) {
    candidateParameters[candidateParametersOffset + index] = 1.0;
  }`})}function ve(e,t){return n(e,{id:t.id,operation:D,variant:`observed-times`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`cellOrder`,view:t.cellOrder,type:`u32`,access:`read`},{name:`sortedRows`,view:t.sortedRows,type:`u32`,access:`read`},{name:`sortedTimes`,view:t.sortedTimes,type:`f32`,access:`read`},{name:`gapPrefix`,view:t.gapPrefix,type:`f32`,access:`read`},{name:`cellObservedTimes`,view:t.cellObservedTimes,type:`f32`,access:`read_write`}],invocationCount:t.shape.candidateCapacity,body:`if (index >= state[stateOffset + 1u]) {
    cellObservedTimes[cellObservedTimesOffset + index] = 0.0;
    return;
  }
  let slot = cellOrder[cellOrderOffset + index];
  cellObservedTimes[cellObservedTimesOffset + index] = sortedTimes[sortedTimesOffset + slot] - gapPrefix[gapPrefixOffset + sortedRows[sortedRowsOffset + slot]];`})}function ye(e,t){let r=se(t.gap);return n(e,{id:t.id,operation:D,variant:t.gap.isWordMode?`gap-prefix-words`:`gap-prefix`,bindings:[...r.bindings,{name:`trackOffsets`,view:t.trackOffsets,type:`u32`,access:`read`},{name:`gapPrefix`,view:t.gapPrefix,type:`f32`,access:`read_write`}],invocationCount:t.shape.trackCount,declarations:r.declarations,body:`let start = min(trackOffsets[trackOffsetsOffset + index], ${t.shape.rowCount}u);
  let end = min(trackOffsets[trackOffsetsOffset + index + 1u], ${t.shape.rowCount}u);
  if (start >= end) { return; }
  var total = 0.0;
  gapPrefix[gapPrefixOffset + start] = 0.0;
  for (var row = start + 1u; row < end; row++) {
    if (isGapSegment(row)) { total = total + rowTimeDifference(row, row - 1u); }
    gapPrefix[gapPrefixOffset + row] = total;
  }`})}function be(e,t){return n(e,{id:t.id,operation:D,variant:`cell-events`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`cellOrder`,view:t.cellOrder,type:`u32`,access:`read`},{name:`sortedCellKeys`,view:t.sortedCellKeys,type:`u32`,access:`read`},{name:`cellOffsets`,view:t.cellOffsets,type:`u32`,access:`read`},{name:`initialInside`,view:t.initialInside,type:`u32`,access:`read`},{name:`sortedTimes`,view:t.sortedTimes,type:`f32`,access:`read`},{name:`eventTypes`,view:t.eventTypes,type:`u32`,access:`read_write`},{name:`cellTimes`,view:t.cellTimes,type:`f32`,access:`read_write`}],invocationCount:t.shape.candidateCapacity,body:`if (index >= state[stateOffset + 1u]) {
    cellTimes[cellTimesOffset + index] = 0.0;
    return;
  }
  let cell = sortedCellKeys[sortedCellKeysOffset + index];
  let rank = index - cellOffsets[cellOffsetsOffset + cell];
  let after = (initialInside[initialInsideOffset + cell] & 1u) ^ ((rank + 1u) & 1u);
  let slot = cellOrder[cellOrderOffset + index];
  eventTypes[eventTypesOffset + slot] = select(1u, 0u, after == 1u);
  cellTimes[cellTimesOffset + index] = sortedTimes[sortedTimesOffset + slot];`})}var xe=`
fn getLoadBalancedContribution(row: u32, item: u32, lane: u32) -> f32 {
  let rank = item - loadBalancedOffsets[loadBalancedOffsetsOffset + row];
  let seed = initialInside[initialInsideOffset + row] & 1u;
  let after = seed ^ ((rank + 1u) & 1u);
  if (after == 1u) {
    return 0.0;
  }
  var enterTime = 0.0;
  if (rank > 0u) {
    enterTime = cellTimes[cellTimesOffset + item - 1u];
  }
  return cellTimes[cellTimesOffset + item] - enterTime;
}`;function Se(e,t){return n(e,{id:t.id,operation:D,variant:`event-ranks`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`sortedTracks`,view:t.sortedTracks,type:`u32`,access:`read`},{name:`eventRanks`,view:t.eventRanks,type:`u32`,access:`read_write`}],invocationCount:t.shape.candidateCapacity,body:`let eventTotal = state[stateOffset + 1u];
  if (index >= eventTotal) {
    eventRanks[eventRanksOffset + index] = 0xffffffffu;
    return;
  }
  let track = sortedTracks[sortedTracksOffset + index];
  var low = 0u;
  var high = index;
  loop {
    if (low >= high) { break; }
    let middle = (low + high) / 2u;
    if (sortedTracks[sortedTracksOffset + middle] < track) { low = middle + 1u; } else { high = middle; }
  }
  eventRanks[eventRanksOffset + index] = index - low;`})}function Ce(e,t){return n(e,{id:t.id,operation:D,variant:`track-counts`,bindings:[{name:`state`,view:t.state,type:`atomic<u32>`,access:`read_write`},{name:`sortedTracks`,view:t.sortedTracks,type:`u32`,access:`read`},{name:`trackEventCounts`,view:t.trackEventCounts,type:`u32`,access:`read_write`}],invocationCount:t.shape.trackCount,declarations:`${k(t.shape)}
// First event position whose track is at least (or, with strict, above) the given track.
fn findTrackBound(track: u32, eventTotal: u32, strict: bool) -> u32 {
  var low = 0u;
  var high = eventTotal;
  loop {
    if (low >= high) { break; }
    let middle = (low + high) / 2u;
    let value = sortedTracks[sortedTracksOffset + middle];
    if (value < track || (strict && value == track)) { low = middle + 1u; } else { high = middle; }
  }
  return low;
}`,body:`let eventTotal = atomicLoad(&state[stateOffset + 1u]);
  let count = findTrackBound(index, eventTotal, true) - findTrackBound(index, eventTotal, false);
  trackEventCounts[trackEventCountsOffset + index] = count;
  if (count > MAXIMUM_EVENTS_PER_TRACK) { atomicOr(&state[stateOffset + 2u], 1u); }`})}function we(e,t){return n(e,{id:t.id,operation:D,variant:`${t.isWordMode?`cell-finalize-words`:`cell-finalize`}${t.gapPrefix?`-gap`:``}`,bindings:[...t.gapPrefix?[{name:`gapPrefix`,view:t.gapPrefix,type:`f32`,access:`read`}]:[],{name:`timestamps`,view:t.timestamps,type:t.isWordMode?`u32`:`f32`,access:`read`},{name:`trackOffsets`,view:t.trackOffsets,type:`u32`,access:`read`},{name:`cellOffsets`,view:t.cellOffsets,type:`u32`,access:`read`},{name:`initialInside`,view:t.initialInside,type:`u32`,access:`read`},{name:`cellTimes`,view:t.cellTimes,type:`f32`,access:`read`},{name:`dwellTimes`,view:t.dwellTimes,type:`f32`,access:`read_write`},{name:`visitCounts`,view:t.visitCounts,type:`u32`,access:`read_write`}],invocationCount:t.shape.trackCount*t.shape.zoneCount,declarations:`${k(t.shape)}
${S(t.isWordMode)}`,body:`let start = cellOffsets[cellOffsetsOffset + index];
  let eventCount = cellOffsets[cellOffsetsOffset + index + 1u] - start;
  let seed = initialInside[initialInsideOffset + index] & 1u;
  let enters = select((eventCount + 1u) / 2u, eventCount / 2u, seed == 1u);
  visitCounts[visitCountsOffset + index] = seed + enters;
  if ((seed ^ (eventCount & 1u)) == 0u) { return; }
  var enterTime = 0.0;
  if (eventCount > 0u) { enterTime = cellTimes[cellTimesOffset + start + eventCount - 1u]; }
  let track = index / ZONE_COUNT;
  let firstRow = trackOffsets[trackOffsetsOffset + track];
  let lastRow = trackOffsets[trackOffsetsOffset + track + 1u] - 1u;
  let duration = rowTimeDifference(lastRow, firstRow)${t.gapPrefix?` - gapPrefix[gapPrefixOffset + lastRow]`:``};
  dwellTimes[dwellTimesOffset + index] = dwellTimes[dwellTimesOffset + index] + (duration - enterTime);`})}function Te(e,t){return n(e,{id:t.id,operation:D,variant:t.isWordMode?`cell-spans-words`:`cell-spans`,bindings:[{name:`timestamps`,view:t.timestamps,type:t.isWordMode?`u32`:`f32`,access:`read`},{name:`trackOffsets`,view:t.trackOffsets,type:`u32`,access:`read`},{name:`cellOffsets`,view:t.cellOffsets,type:`u32`,access:`read`},{name:`initialInside`,view:t.initialInside,type:`u32`,access:`read`},{name:`cellTimes`,view:t.cellTimes,type:`f32`,access:`read`},{name:`firstEnterTimes`,view:t.firstEnterTimes,type:`f32`,access:`read_write`},{name:`lastExitTimes`,view:t.lastExitTimes,type:`f32`,access:`read_write`}],invocationCount:t.shape.trackCount*t.shape.zoneCount,declarations:`${k(t.shape)}
${S(t.isWordMode)}`,body:`let start = cellOffsets[cellOffsetsOffset + index];
  let eventCount = cellOffsets[cellOffsetsOffset + index + 1u] - start;
  let seed = initialInside[initialInsideOffset + index] & 1u;
  var firstEnter = -1.0;
  if (seed == 1u) {
    firstEnter = 0.0;
  } else if (eventCount > 0u) {
    firstEnter = cellTimes[cellTimesOffset + start];
  }
  firstEnterTimes[firstEnterTimesOffset + index] = firstEnter;
  var lastExit = 0.0;
  if ((seed ^ (eventCount & 1u)) == 1u) {
    let track = index / ZONE_COUNT;
    let firstRow = trackOffsets[trackOffsetsOffset + track];
    let lastRow = trackOffsets[trackOffsetsOffset + track + 1u] - 1u;
    lastExit = rowTimeDifference(lastRow, firstRow);
  } else if (eventCount > 0u) {
    lastExit = cellTimes[cellTimesOffset + start + eventCount - 1u];
  }
  lastExitTimes[lastExitTimesOffset + index] = lastExit;`})}function Ee(e,t){return n(e,{id:t.id,operation:D,variant:`keep-flags`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`eventRanks`,view:t.eventRanks,type:`u32`,access:`read`},{name:`keepFlags`,view:t.keepFlags,type:`u32`,access:`read_write`},{name:`rowIds`,view:t.rowIds,type:`u32`,access:`read_write`}],invocationCount:t.shape.candidateCapacity,declarations:k(t.shape),body:`rowIds[rowIdsOffset + index] = index;
  let isKept = index < state[stateOffset + 1u] && eventRanks[eventRanksOffset + index] < MAXIMUM_EVENTS_PER_TRACK;
  keepFlags[keepFlagsOffset + index] = select(0u, 1u, isKept);`})}function De(e,t){let r=[{name:`keptTotal`,view:t.keptTotal,type:`u32`,access:`read`},{name:`keptRows`,view:t.keptRows,type:`u32`,access:`read`}],i=[];for(let[e,n]of t.columns.entries()){r.push({name:`source${e}`,view:n.source,type:`u32`,access:`read`},{name:`destination${e}`,view:n.destination,type:`u32`,access:`read_write`});let t=n.stride??1;for(let r=0;r<t;r++)i.push(`destination${e}[destination${e}Offset + index * ${t}u + ${r}u] = select(${n.sentinel}, source${e}[source${e}Offset + row * ${t}u + ${r}u], isLive);`)}return n(e,{id:t.id,operation:D,variant:`gather`,bindings:r,invocationCount:t.capacity,body:`let isLive = index < keptTotal[keptTotalOffset];
  let row = select(0u, keptRows[keptRowsOffset + index], isLive);
  ${i.join(`
  `)}`})}function Oe(e,t){return n(e,{id:t.id,operation:D,variant:`overflow`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`flag`,view:t.flag,type:`u32`,access:`read_write`}],invocationCount:1,declarations:k(t.shape),body:`let candidateOverflow = state[stateOffset] > CANDIDATE_CAPACITY;
  let trackOverflow = state[stateOffset + 2u] != 0u;
  flag[flagOffset] = select(0u, 1u, candidateOverflow || trackOverflow);`})}function ke(e,t){let r=[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`keptTotal`,view:t.keptTotal,type:`u32`,access:`read`}],i=[],a=[[`candidateCount`,t.candidateCount,`state[stateOffset]`],[`candidateOverflow`,t.candidateOverflow,`select(0u, 1u, state[stateOffset] > CANDIDATE_CAPACITY)`],[`trackOverflow`,t.trackOverflow,`select(0u, 1u, state[stateOffset + 2u] != 0u)`],[`eventOverflow`,t.eventOverflow,`select(0u, 1u, keptTotal[keptTotalOffset] > EVENT_CAPACITY)`]];for(let[e,t,n]of a)t&&(r.push({name:e,view:t,type:`u32`,access:`read_write`}),i.push(`${e}[${e}Offset] = ${n};`));return n(e,{id:t.id,operation:D,variant:`diagnostics`,bindings:r,invocationCount:1,declarations:`${k(t.shape)}
const EVENT_CAPACITY: u32 = ${t.eventCapacity}u;`,body:i.join(`
  `)})}function Ae(e,t){return n(e,{id:t.id,operation:D,variant:`sorted-positions`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`order`,view:t.order,type:`u32`,access:`read`},{name:`candidatePairs`,view:t.candidatePairs,type:`u32`,access:`read`},{name:`candidateParameters`,view:t.candidateParameters,type:`f32`,access:`read`},{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`sortedPositions`,view:t.sortedPositions,type:`f32`,access:`read_write`}],invocationCount:t.shape.candidateCapacity,body:`var crossing = vec2f(0.0, 0.0);
  if (index < state[stateOffset + 1u]) {
    let slot = order[orderOffset + index];
    let row = candidatePairs[candidatePairsOffset + slot * 2u];
    let along = candidateParameters[candidateParametersOffset + slot];
    let previous = vec2f(positions[positionsOffset + (row - 1u) * 2u], positions[positionsOffset + (row - 1u) * 2u + 1u]);
    let current = vec2f(positions[positionsOffset + row * 2u], positions[positionsOffset + row * 2u + 1u]);
    crossing = previous + along * (current - previous);
  }
  sortedPositions[sortedPositionsOffset + index * 2u] = crossing.x;
  sortedPositions[sortedPositionsOffset + index * 2u + 1u] = crossing.y;`})}function j(e,t){return n(e,{id:t.id,operation:D,variant:`table-flags`,bindings:[{name:`visitCounts`,view:t.visitCounts,type:`u32`,access:`read`},{name:`flags`,view:t.flags,type:`u32`,access:`read_write`},{name:`cellIds`,view:t.cellIds,type:`u32`,access:`read_write`}],invocationCount:t.cellCount,body:`cellIds[cellIdsOffset + index] = index;
  flags[flagsOffset + index] = select(0u, 1u, visitCounts[visitCountsOffset + index] > 0u);`})}function M(e){return e.kind===`value`?2:1}function N(e,t){let r=[{name:`keptTotal`,view:t.keptTotal,type:`u32`,access:`read`},{name:`keptCells`,view:t.keptCells,type:`u32`,access:`read`}],i=[];for(let[e,n]of t.columns.entries()){let t=n.destination.format===`float32`?`f32`:`u32`,a=t===`f32`?`0.0`:`0xffffffffu`;r.push({name:`destination${e}`,view:n.destination,type:t,access:`read_write`});let o;n.kind===`value`&&n.source?(r.push({name:`source${e}`,view:n.source,type:t,access:`read`}),o=`source${e}[source${e}Offset + cell]`):o=n.kind===`track`?`cell / ZONE_COUNT`:`cell % ZONE_COUNT`,i.push(`destination${e}[destination${e}Offset + index] = select(${a}, ${o}, isLive);`)}return c(t.id,`table gather storage bindings`,r.length,8),n(e,{id:t.id,operation:D,variant:`table-gather`,bindings:r,invocationCount:t.capacity,declarations:`const ZONE_COUNT: u32 = ${t.zoneCount}u;`,body:`let isLive = index < keptTotal[keptTotalOffset];
  let cell = select(0u, keptCells[keptCellsOffset + index], isLive);
  ${i.join(`
  `)}`})}var P=`GPUZoneEvents`,F=8,I=2,L=3,je=class{id;props;spatialContext;trackCount;zoneCount;edgeCount;leafCapacity;constructor(t){this.id=t.id??`zone-events`,this.props=t;let{id:n}=this;this.spatialContext=m(n,t.spatialContext),h(this.id,`zones`,t.zonesSpatialContext,this.spatialContext);let{tracks:r,zones:i,output:a}=t;if(d(r.positions,[`float32x2`],`${n} tracks.positions`),d(r.timestamps,[`float32`,`uint32x2`],`${n} tracks.timestamps`),d(r.trackOffsets,[`uint32`],`${n} tracks.trackOffsets`),d(i.positions,[`float32x2`],`${n} zones.positions`),d(i.featureOffsets,[`uint32`],`${n} zones.featureOffsets`),d(i.polygonOffsets,[`uint32`],`${n} zones.polygonOffsets`),d(i.ringOffsets,[`uint32`],`${n} zones.ringOffsets`),r.timestamps.length!==r.positions.length)throw Error(`${n} timestamps length must equal positions length`);if(r.trackOffsets.length<2)throw Error(`${n} trackOffsets must contain at least two rows`);if(t.maximumGap&&(d(t.maximumGap,[`float32`],`${n} maximumGap`),e(n,t.maximumGap.length>=1,`maximumGap must have at least one row`)),x(n,r.timestamps,r.temporalContext),i.featureOffsets.length<2)throw Error(`${n} zones need at least one feature`);if(i.polygonOffsets.length<1||i.ringOffsets.length<1)throw Error(`${n} zones polygonOffsets and ringOffsets must not be empty`);if(this.trackCount=r.trackOffsets.length-1,this.zoneCount=i.featureOffsets.length-1,this.edgeCount=i.positions.length,this.edgeCount<1)throw Error(`${n} zones need at least one vertex`);if(l(n,`candidateCapacity`,t.candidateCapacity,1,E),l(n,`trackEventCapacity`,t.trackEventCapacity),r.positions.length>=2147483648)throw Error(`${n} supports fewer than 2^31 rows`);let s=this.trackCount*this.zoneCount;if(s>4294967295)throw Error(`${n} trackCount * zoneCount must fit in 32 bits`);for(let[e,t,r]of[[`dwellTimes`,a.dwellTimes,`float32`],[`visitCounts`,a.visitCounts,`uint32`]])if(t&&(d(t,[r],`${n} ${e}`),t.length!==s))throw Error(`${n} ${e} length must equal trackCount * zoneCount`);if(a.trackEventCounts&&(d(a.trackEventCounts,[`uint32`],`${n} trackEventCounts`),a.trackEventCounts.length!==this.trackCount))throw Error(`${n} trackEventCounts length must equal the track count`);let{events:c}=a;p(n,c);let g=c.ids.length;for(let[e,t,r]of[[`eventZones`,c.eventZones,`uint32`],[`eventTypes`,c.eventTypes,`uint32`],[`eventTimes`,c.eventTimes,`float32`],[`eventRows`,c.eventRows,`uint32`]])if(t&&(d(t,[r],`${n} events.${e}`),t.length!==g))throw Error(`${n} events.${e} length must equal the capacity`);if(c.eventPositions&&(d(c.eventPositions,[`float32x2`],`${n} events.eventPositions`),c.eventPositions.length!==g))throw Error(`${n} events.eventPositions length must equal the capacity`);let{visitTable:_}=a;if(_){p(`${n} visitTable`,_);let e=_.ids.length;for(let[t,r,i]of[[`zones`,_.zones,`uint32`],[`visits`,_.visits,`uint32`],[`dwellTimes`,_.dwellTimes,`float32`],[`firstEnterTimes`,_.firstEnterTimes,`float32`],[`lastExitTimes`,_.lastExitTimes,`float32`]])if(r&&(d(r,[i],`${n} visitTable.${t}`),r.length!==e))throw Error(`${n} visitTable.${t} length must equal the capacity`)}for(let[e,t]of Object.entries(a.status??{}))if(t&&(d(t,[`uint32`],`${n} status.${e}`),t.length!==1))throw Error(`${n} status.${e} must have one row`);this.leafCapacity=t.leafCapacity??u(this.edgeCount),o(n,`leafCapacity`,this.leafCapacity),e(n,this.leafCapacity>=this.edgeCount,`leafCapacity must be at least edgeCount (${this.edgeCount})`),w(this.id,this.props.output),C(n,[{dwellTimes:a.dwellTimes,visitCounts:a.visitCounts},{...a.status},{...c.status},{..._?.status}]);let v=[c.ids,c.eventZones,c.eventRows,c.eventTypes,c.eventTimes,c.eventPositions].filter(e=>e!==void 0);for(let e=0;e<v.length;e+=L)C(n,[Object.fromEntries(v.slice(e,e+L).map((e,t)=>[`eventColumn${t}`,e]))]);if(_)for(let e of z(R(_,a)))f(n,e.map(e=>e.destination),e.map(e=>e.source)),C(n,[Object.fromEntries(e.map((e,t)=>[`tableColumn${t}`,e.destination]))]);f(n,[c.ids,c.status.count,c.status.overflow,c.status.candidateOverflow,c.status.requiredCount,c.eventZones,c.eventTypes,c.eventTimes,c.eventRows,c.eventPositions,...this.getTableViews(),a.dwellTimes,a.visitCounts,a.trackEventCounts,...Object.values(a.status??{})],[r.positions,r.timestamps,r.trackOffsets,i.positions,i.featureOffsets,i.polygonOffsets,i.ringOffsets,t.maximumGap])}getCommandNodes(e){ae(e,this.id,this.props);let{id:n,props:o,trackCount:c,edgeCount:l,leafCapacity:u}=this,{tracks:d,zones:f,output:p}=o,{events:m}=p;s(n,e,[d.positions,d.timestamps,d.trackOffsets,o.maximumGap,f.positions,f.featureOffsets,f.polygonOffsets,f.ringOffsets,m.ids,m.status.count,m.status.overflow,m.status.candidateOverflow,m.status.requiredCount,m.eventZones,m.eventTypes,m.eventTimes,m.eventRows,m.eventPositions,...this.getTableViews(),p.dwellTimes,p.visitCounts,p.trackEventCounts,...Object.values(p.status??{})]);let h=d.positions.length,g=o.candidateCapacity,v=c*this.zoneCount,y=d.timestamps.format===`uint32x2`,b={rowCount:h,trackCount:c,edgeCount:l,zoneCount:this.zoneCount,candidateCapacity:g,maximumEventsPerTrack:o.trackEventCapacity};ie(e,n,{"edge bounds":l*8,"BVH nodes":(2*u-1)*8,"candidate pairs":g*8,"track-zone cells":v*4,"row scratch":h*4});let x=(t,i)=>r(e,`${n}-${t}`,`uint32`,Math.max(i,1)),S=(t,i)=>r(e,`${n}-${t}`,`float32`,Math.max(i,1)),C=[],w=r(e,`${n}-edge-starts`,`float32x2`,l),T=r(e,`${n}-edge-ends`,`float32x2`,l),E=x(`edge-zones`,l);C.push(ce(e,{id:`${n}-edges`,zones:f,edgeStarts:w,edgeEnds:T,edgeZones:E}));let D=r(e,`${n}-edge-minima`,`float32x2`,l),oe=r(e,`${n}-edge-maxima`,`float32x2`,l);C.push(ee(e,{id:`${n}-bounds`,operation:P,featureCount:l,source:{kind:`segments`,starts:w,ends:T},minima:D,maxima:oe}));let{bvh:se,nodes:O}=te(e,n,P,D,oe,u,o.spatialSort??!1);C.push(...O);let k=o.maximumGap?{maximumGap:o.maximumGap,timestamps:d.timestamps,isWordMode:y}:void 0,A=k?S(`gap-prefix`,h):void 0;k&&A&&C.push(ye(e,{id:`${n}-gap-prefix`,shape:b,gap:k,trackOffsets:d.trackOffsets,gapPrefix:A}));let j=x(`state`,4),M=x(`initial-inside`,v),N=r(e,`${n}-candidate-pairs`,`uint32x2`,g),F=x(`candidate-kinds`,g),I=S(`candidate-parameters`,g),je=x(`candidate-tracks`,g),R=S(`candidate-times`,g);C.push(le(e,{id:`${n}-clear`,state:j,initialInside:M,cellCount:v}),ue(e,{id:`${n}-probe`,shape:b,positions:d.positions,trackOffsets:d.trackOffsets,bvh:se,state:j,candidatePairs:N}),de(e,{id:`${n}-crossing`,shape:b,positions:d.positions,edgeStarts:w,edgeEnds:T,edgeZones:E,state:j,candidatePairs:N,candidateKinds:F,candidateParameters:I}),...k?[_e(e,{id:`${n}-gap-snap`,shape:b,gap:k,candidatePairs:N,candidateKinds:F,candidateParameters:I})]:[],fe(e,{id:`${n}-initial-state`,shape:b,trackOffsets:d.trackOffsets,edgeZones:E,candidatePairs:N,candidateKinds:F,initialInside:M}),pe(e,{id:`${n}-event-time`,shape:b,isWordMode:y,timestamps:d.timestamps,trackOffsets:d.trackOffsets,state:j,candidatePairs:N,candidateKinds:F,candidateParameters:I,candidateTracks:je,candidateTimes:R}));let z=x(`identity`,g),Me=x(`edge-keys`,g),Ne=x(`edge-sorted-keys`,g),B=x(`edge-order`,g),V=x(`time-keys`,g),Pe=x(`time-sorted-keys`,g),H=x(`time-order`,g),U=x(`track-keys`,g),W=x(`sorted-tracks`,g),G=x(`order`,g);C.push(me(e,{id:`${n}-edge-keys`,shape:b,variant:`edge`,candidatePairs:N,candidateKinds:F,keys:Me,identity:z}),...new i({id:`${n}-edge-sort`,keys:Me,values:z,outputKeys:Ne,outputValues:B,keyBits:re(l-1)}).getCommandNodes(e),me(e,{id:`${n}-time-keys`,shape:b,variant:`time`,order:B,candidateTimes:R,keys:V}),...new i({id:`${n}-time-sort`,keys:V,values:B,outputKeys:Pe,outputValues:H,keyBits:32}).getCommandNodes(e),me(e,{id:`${n}-track-keys`,shape:b,variant:`track`,order:H,candidateTracks:je,keys:U}),...new i({id:`${n}-track-sort`,keys:U,values:H,outputKeys:W,outputValues:G,keyBits:re(c)}).getCommandNodes(e));let Fe=x(`sorted-zones`,g),K=S(`sorted-times`,g),Ie=x(`sorted-rows`,g),Le=x(`event-types`,g),Re=x(`event-ranks`,g),{visitTable:q}=p,ze=!!(q?.firstEnterTimes||q?.lastExitTimes),Be=ze?S(`first-enter-times`,v):void 0,Ve=ze?S(`last-exit-times`,v):void 0,He=p.dwellTimes??S(`dwell-times`,v),Ue=p.visitCounts??x(`visit-counts`,v),We=p.trackEventCounts??x(`track-event-counts`,c),Ge=x(`cell-keys`,g),Ke=x(`cell-identity`,g),qe=x(`sorted-cell-keys`,g),Je=x(`cell-order`,g),J=x(`cell-offsets`,v+1),Y=S(`cell-times`,g),X=A?S(`cell-observed-times`,g):void 0;C.push(he(e,{id:`${n}-sorted-columns`,shape:b,state:j,order:G,candidatePairs:N,edgeZones:E,candidateTimes:R,sortedZones:Fe,sortedTimes:K,sortedRows:Ie}),Se(e,{id:`${n}-event-ranks`,shape:b,state:j,sortedTracks:W,eventRanks:Re}),Ce(e,{id:`${n}-track-counts`,shape:b,state:j,sortedTracks:W,trackEventCounts:We}),ge(e,{id:`${n}-cell-keys`,shape:b,state:j,sortedTracks:W,sortedZones:Fe,cellKeys:Ge,identity:Ke}),...new i({id:`${n}-cell-sort`,keys:Ge,values:Ke,outputKeys:qe,outputValues:Je,keyBits:re(v)}).getCommandNodes(e),_(e,{id:`${n}-cell-offsets`,operation:P,variant:`cell-offsets`,segmentCount:v,sortedKeys:qe,segmentOffsets:J}),be(e,{id:`${n}-cell-events`,shape:b,state:j,cellOrder:Je,sortedCellKeys:qe,cellOffsets:J,initialInside:M,sortedTimes:K,eventTypes:Le,cellTimes:Y}),...A&&X?[ve(e,{id:`${n}-observed-times`,shape:b,state:j,cellOrder:Je,sortedRows:Ie,sortedTimes:K,gapPrefix:A,cellObservedTimes:X})]:[],...ne(e,{id:`${n}-dwell`,operation:P,variant:`dwell-sum`,offsets:J,itemCapacity:g,accumulatorType:`f32`,output:He,bindings:[{name:`initialInside`,view:M,type:`u32`,access:`read`},{name:`cellTimes`,view:X??Y,type:`f32`,access:`read`}],declarations:xe}),we(e,{id:`${n}-cell-finalize`,shape:b,isWordMode:y,timestamps:d.timestamps,trackOffsets:d.trackOffsets,cellOffsets:J,initialInside:M,cellTimes:X??Y,dwellTimes:He,visitCounts:Ue,gapPrefix:A})),Be&&Ve&&C.push(Te(e,{id:`${n}-cell-spans`,shape:b,isWordMode:y,timestamps:d.timestamps,trackOffsets:d.trackOffsets,cellOffsets:J,initialInside:M,cellTimes:Y,firstEnterTimes:Be,lastExitTimes:Ve}));let Z;m.eventPositions&&(Z=r(e,`${n}-sorted-positions`,`float32x2`,Math.max(g,1)),C.push(Ae(e,{id:`${n}-sorted-positions`,shape:b,state:j,order:G,candidatePairs:N,candidateParameters:I,positions:d.positions,sortedPositions:Z})));let Ye=x(`keep-flags`,g),Xe=x(`row-ids`,g),Ze=x(`kept-rows`,g),Q=x(`kept-total`,1),Qe=x(`overflow-flag`,1);C.push(Ee(e,{id:`${n}-keep-flags`,shape:b,state:j,eventRanks:Re,keepFlags:Ye,rowIds:Xe}),...new a({id:`${n}-kept`,input:Xe,flags:Ye,output:Ze,count:Q}).getCommandNodes(e),Oe(e,{id:`${n}-overflow`,shape:b,state:j,flag:Qe})),p.status&&Object.values(p.status).some(Boolean)&&C.push(ke(e,{id:`${n}-diagnostics`,shape:b,eventCapacity:m.ids.length,state:j,keptTotal:Q,...p.status}));let $e=p.status?.candidateOverflow??x(`visit-candidate-overflow`,1);q?.status.candidateOverflow&&!p.status?.candidateOverflow&&C.push(ke(e,{id:`${n}-visit-candidate-status`,shape:b,state:j,keptTotal:Q,eventCapacity:m.ids.length,candidateOverflow:$e}));let $=[{source:W,destination:m.ids,sentinel:`0xffffffffu`}];m.eventZones&&$.push({source:Fe,destination:m.eventZones,sentinel:`0xffffffffu`}),m.eventRows&&$.push({source:Ie,destination:m.eventRows,sentinel:`0xffffffffu`}),m.eventTypes&&$.push({source:Le,destination:m.eventTypes,sentinel:`0u`}),m.eventTimes&&$.push({source:K,destination:m.eventTimes,sentinel:`0u`}),m.eventPositions&&Z&&$.push({source:Z,destination:m.eventPositions,sentinel:`0u`,stride:2});for(let t=0,r=0;t<$.length;t+=L,r++)C.push(De(e,{id:`${n}-gather-${r}`,capacity:m.ids.length,keptTotal:Q,keptRows:Ze,columns:$.slice(t,t+L)}));return C.push(t(e,{id:`${n}-publish`,operation:P,requiredCount:Q,output:m,candidateOverflowSources:m.status.candidateOverflow?[Qe]:[]})),q&&C.push(...this.getTableNodes(e,{cellCount:v,visitCounts:Ue,dwellTimes:He,firstEnterTimes:Be,lastExitTimes:Ve,candidateOverflow:$e})),C}getTableViews(){let e=this.props.output.visitTable;return e?[e.ids,e.status.count,e.status.overflow,e.status.candidateOverflow,e.status.requiredCount,e.zones,e.visits,e.dwellTimes,e.firstEnterTimes,e.lastExitTimes]:[]}getTableNodes(e,n){let{id:i}=this,o=this.props.output.visitTable,{cellCount:s}=n,c=o.ids.length,l=(t,n)=>r(e,`${i}-${t}`,`uint32`,Math.max(n,1)),u=l(`table-flags`,s),d=l(`table-cell-ids`,s),f=l(`table-kept-cells`,s),p=l(`table-kept-total`,1),m=[j(e,{id:`${i}-table-flags`,cellCount:s,visitCounts:n.visitCounts,flags:u,cellIds:d}),...new a({id:`${i}-table-cells`,input:d,flags:u,output:f,count:p}).getCommandNodes(e)],h=z(R(o,n));for(let[t,n]of h.entries())m.push(N(e,{id:`${i}-table-gather-${t}`,capacity:c,zoneCount:this.zoneCount,keptTotal:p,keptCells:f,columns:n}));return m.push(t(e,{id:`${i}-table-publish`,operation:P,requiredCount:p,output:o,candidateOverflowSources:o.status.candidateOverflow?[n.candidateOverflow]:[]})),m}};function R(e,t){let n=[{kind:`track`,destination:e.ids}];return e.zones&&n.push({kind:`zone`,destination:e.zones}),e.visits&&n.push({kind:`value`,source:t.visitCounts,destination:e.visits}),e.dwellTimes&&n.push({kind:`value`,source:t.dwellTimes,destination:e.dwellTimes}),e.firstEnterTimes&&n.push({kind:`value`,source:t.firstEnterTimes,destination:e.firstEnterTimes}),e.lastExitTimes&&n.push({kind:`value`,source:t.lastExitTimes,destination:e.lastExitTimes}),n}function z(e){let t=[],n=[],r=I;for(let i of e){let e=M(i);r+e>F&&(t.push(n),n=[],r=I),n.push(i),r+=e}return n.length&&t.push(n),t}var Me=Uint32Array.from({length:4},(e,t)=>t),Ne=Uint32Array.from({length:4},(e,t)=>t*4),B=.02;function V(e){return Math.round(e/B)*B}function Pe(e){let t=[];for(let n=0;n<e.rowCount-1;n++){if(e.trackOffsets.includes(n+1))continue;let r=Math.hypot(e.positions[n*2+2]-e.positions[n*2],e.positions[n*2+3]-e.positions[n*2+1]),i=e.timestamps[n+1]-e.timestamps[n];i>0&&r/i<.001&&t.push([e.positions[n*2],e.positions[n*2+1]])}let n=t,r=[];for(r=[n[0]];r.length<3;){let e=n[0],t=-1;for(let i of n){let n=Math.min(...r.map(e=>Math.hypot(i[0]-e[0],i[1]-e[1])));n>t&&(t=n,e=i)}r.push(e)}for(let e=0;e<8;e++){let e=r.map(()=>[0,0,0]);for(let t of n){let n=0;for(let e=1;e<r.length;e++)Math.hypot(t[0]-r[e][0],t[1]-r[e][1])<Math.hypot(t[0]-r[n][0],t[1]-r[n][1])&&(n=e);e[n][0]+=t[0],e[n][1]+=t[1],e[n][2]++}r=r.map((t,n)=>e[n][2]?[e[n][0]/e[n][2],e[n][1]/e[n][2]]:t)}return r.sort((e,t)=>e[0]-t[0]).map(([e,t])=>[V(e),V(t)])}function H(e,t){let n=0;for(let r=1;r<e.length;r++)Math.hypot(t.x-e[r][0],t.y-e[r][1])<Math.hypot(t.x-e[n][0],t.y-e[n][1])&&(n=r);return{centers:e.map((e,r)=>r===n?[V(t.x),V(t.y)]:e),zone:n}}function U(e,t){return[.2*t*Math.min(e.width*.6,1.4),.2*t]}function W(e,t,n){let r=[],i=[];for(let[a,o]of n){let[n,s]=U(e,t),c=[[a-n,o-s],[a+n,o-s],[a+n,o+s],[a-n,o+s]];for(let[e,t]of c.entries()){let n=c[(e+1)%4];r.push(t[0],t[1]),i.push(t[0],t[1],n[0],n[1])}}return{positions:Float32Array.from(r),outline:Float32Array.from(i)}}function G(){let e=[],t=[];for(let n=0;n<3;n++){let r=n*4;e.push(r,r+1,r+2,r,r+2,r+3),t.push(n,n)}return{indices:Uint32Array.from(e),owners:Uint32Array.from(t)}}export{G as a,je as c,W as i,Ne as n,H as o,Pe as r,U as s,Me as t};