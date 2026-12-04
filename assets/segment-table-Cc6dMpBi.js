import{s as e}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t}from"./segment-intersection-wgsl-BcBeg4Lu.js";var n=1024;function r(e){return e.positions.length}function i(i,a){let{geometry:o}=a,s=o.kind===`polygons`,c=[{name:`positions`,view:o.positions,type:`f32`,access:`read`}],l;s?(c.push({name:`ringOffsets`,view:o.ringOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:o.polygonOffsets,type:`u32`,access:`read`},{name:`featureOffsets`,view:o.featureOffsets,type:`u32`,access:`read`}),l=`
const RING_COUNT: u32 = ${o.ringOffsets.length-1}u;
const POLYGON_COUNT: u32 = ${o.polygonOffsets.length-1}u;
const FEATURE_COUNT: u32 = ${o.featureOffsets.length-1}u;
const MINIMUM_RING_VERTICES: u32 = 3u;
fn lastAtMost(offsetsKind: u32, count: u32, value: u32) -> u32 {
  if (count == 0u) { return SEGMENT_NONE; }
  var low = 0u;
  var high = count;
  if (readOffset(offsetsKind, 0u) > value) { return SEGMENT_NONE; }
  while (high - low > 1u) {
    let middle = (low + high) / 2u;
    if (readOffset(offsetsKind, middle) <= value) { low = middle; } else { high = middle; }
  }
  return low;
}
fn readOffset(offsetsKind: u32, row: u32) -> u32 {
  if (offsetsKind == 0u) { return ringOffsets[ringOffsetsOffset + row]; }
  if (offsetsKind == 1u) { return polygonOffsets[polygonOffsetsOffset + row]; }
  return featureOffsets[featureOffsetsOffset + row];
}
fn ringStartOf(ring: u32) -> u32 { return ringOffsets[ringOffsetsOffset + ring]; }
fn ringEndOf(ring: u32) -> u32 { return min(ringOffsets[ringOffsetsOffset + ring + 1u], VERTEX_COUNT); }
fn featureOfRing(ring: u32) -> u32 {
  if (ring >= polygonOffsets[polygonOffsetsOffset + POLYGON_COUNT]) { return SEGMENT_NONE; }
  let polygon = lastAtMost(1u, POLYGON_COUNT, ring);
  if (polygon == SEGMENT_NONE) { return SEGMENT_NONE; }
  if (polygon >= featureOffsets[featureOffsetsOffset + FEATURE_COUNT]) { return SEGMENT_NONE; }
  return lastAtMost(2u, FEATURE_COUNT, polygon);
}
fn ringOfVertex(vertex: u32) -> u32 {
  let ring = lastAtMost(0u, RING_COUNT, vertex);
  if (ring == SEGMENT_NONE || vertex >= ringEndOf(ring)) { return SEGMENT_NONE; }
  return ring;
}`):(c.push({name:`lineOffsets`,view:o.lineOffsets,type:`u32`,access:`read`}),o.featureOffsets&&c.push({name:`featureOffsets`,view:o.featureOffsets,type:`u32`,access:`read`}),l=`
const RING_COUNT: u32 = ${o.lineOffsets.length-1}u;
const MINIMUM_RING_VERTICES: u32 = 2u;
fn readOffset(offsetsKind: u32, row: u32) -> u32 { return lineOffsets[lineOffsetsOffset + row]; }
fn lastAtMost(offsetsKind: u32, count: u32, value: u32) -> u32 {
  if (count == 0u) { return SEGMENT_NONE; }
  var low = 0u;
  var high = count;
  if (readOffset(offsetsKind, 0u) > value) { return SEGMENT_NONE; }
  while (high - low > 1u) {
    let middle = (low + high) / 2u;
    if (readOffset(offsetsKind, middle) <= value) { low = middle; } else { high = middle; }
  }
  return low;
}
fn ringStartOf(ring: u32) -> u32 { return lineOffsets[lineOffsetsOffset + ring]; }
fn ringEndOf(ring: u32) -> u32 { return min(lineOffsets[lineOffsetsOffset + ring + 1u], VERTEX_COUNT); }
${o.featureOffsets?`fn featureOfRing(ring: u32) -> u32 {
  var low = 0u;
  var high = ${o.featureOffsets.length-1}u;
  if (high == 0u || ring < featureOffsets[featureOffsetsOffset] || ring >= featureOffsets[featureOffsetsOffset + high]) { return SEGMENT_NONE; }
  while (high - low > 1u) {
    let middle = (low + high) / 2u;
    if (featureOffsets[featureOffsetsOffset + middle] <= ring) { low = middle; } else { high = middle; }
  }
  return low;
}`:`fn featureOfRing(ring: u32) -> u32 { return ring; }`}
fn ringOfVertex(vertex: u32) -> u32 {
  let ring = lastAtMost(0u, RING_COUNT, vertex);
  if (ring == SEGMENT_NONE || vertex >= ringEndOf(ring)) { return SEGMENT_NONE; }
  return ring;
}`),c.push({name:`table`,view:a.table,type:`u32`,access:`read_write`}),a.minima&&a.maxima&&c.push({name:`segmentMinima`,view:a.minima,type:`f32`,access:`read_write`},{name:`segmentMaxima`,view:a.maxima,type:`f32`,access:`read_write`});let u=!!(a.minima&&a.maxima);return e(i,{id:a.id,operation:a.operation,variant:`segment-table-${o.kind}`,bindings:c,invocationCount:r(o),declarations:`${t}
const VERTEX_COUNT: u32 = ${o.positions.length}u;
const CYCLIC: bool = ${s};
const MAXIMUM_SUCCESSOR_SCAN: u32 = ${n}u;
const FLOAT32_MAXIMUM: f32 = 3.402823466e+38;
${l}
fn vertexAt(vertex: u32) -> vec2f {
  return vec2f(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
}
fn finiteValue(value: f32) -> bool { return isFiniteBits(value); }
fn finitePoint(point: vec2f) -> bool { return finiteValue(point.x) && finiteValue(point.y); }
// The vertex that ends the segment starting at vertex, or SEGMENT_NONE when there is none.
fn nextVertex(vertex: u32, ringStart: u32, ringEnd: u32, closedLine: bool) -> u32 {
  if (vertex + 1u < ringEnd) { return vertex + 1u; }
  if (CYCLIC || closedLine) { return ringStart; }
  return SEGMENT_NONE;
}
fn segmentIsUsable(vertex: u32, ringStart: u32, ringEnd: u32, closedLine: bool) -> bool {
  let next = nextVertex(vertex, ringStart, ringEnd, closedLine);
  if (next == SEGMENT_NONE) { return false; }
  // A closed linestring's last vertex repeats its first and owns no segment.
  if (!CYCLIC && vertex + 1u == ringEnd) { return false; }
  let start = vertexAt(vertex);
  let end = vertexAt(next);
  return finitePoint(start) && finitePoint(end) && (start.x != end.x || start.y != end.y);
}`,body:`var row0 = 0u; var row1 = 0u; var row2 = 0u; var row3 = 0u;
  var rowRing = SEGMENT_NONE;
  var rowSuccessor = SEGMENT_NONE;
  var rowFeature = SEGMENT_NONE;
  var minimum = vec2f(FLOAT32_MAXIMUM);
  var maximum = vec2f(-FLOAT32_MAXIMUM);
  let ring = ringOfVertex(index);
  if (ring != SEGMENT_NONE) {
    let ringStart = ringStartOf(ring);
    let ringEnd = ringEndOf(ring);
    let feature = featureOfRing(ring);
    var closedLine = false;
    if (!CYCLIC && ringEnd - ringStart >= 3u) {
      let first = vertexAt(ringStart);
      let last = vertexAt(ringEnd - 1u);
      closedLine = first.x == last.x && first.y == last.y;
    }
    if (ringEnd - ringStart >= MINIMUM_RING_VERTICES && feature != SEGMENT_NONE &&
        segmentIsUsable(index, ringStart, ringEnd, closedLine)) {
      let start = vertexAt(index);
      let end = vertexAt(nextVertex(index, ringStart, ringEnd, closedLine));
      row0 = bitcast<u32>(start.x); row1 = bitcast<u32>(start.y);
      row2 = bitcast<u32>(end.x); row3 = bitcast<u32>(end.y);
      rowRing = ring;
      rowFeature = feature;
      minimum = min(start, end);
      maximum = max(start, end);
      var candidate = index;
      for (var step = 0u; step < min(ringEnd - ringStart, MAXIMUM_SUCCESSOR_SCAN); step++) {
        let following = nextVertex(candidate, ringStart, ringEnd, closedLine);
        if (following == SEGMENT_NONE) { break; }
        candidate = following;
        if (segmentIsUsable(candidate, ringStart, ringEnd, closedLine)) {
          rowSuccessor = candidate;
          break;
        }
      }
    }
  }
  let base = tableOffset + index * 8u;
  table[base] = row0; table[base + 1u] = row1; table[base + 2u] = row2; table[base + 3u] = row3;
  table[base + 4u] = rowRing; table[base + 5u] = rowSuccessor; table[base + 6u] = rowFeature;
  table[base + 7u] = 0u;
  ${u?`segmentMinima[segmentMinimaOffset + index * 2u] = minimum.x;
  segmentMinima[segmentMinimaOffset + index * 2u + 1u] = minimum.y;
  segmentMaxima[segmentMaximaOffset + index * 2u] = maximum.x;
  segmentMaxima[segmentMaximaOffset + index * 2u + 1u] = maximum.y;`:``}`})}export{r as n,i as t};