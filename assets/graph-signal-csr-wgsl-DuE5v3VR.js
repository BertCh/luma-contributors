import{i as e,o as t}from"./graph-signal-filter-parameters-Bg-0SNV9.js";var n=`
override VERTEX_COUNT: u32;
override EDGE_COUNT: u32;
const MAXIMUM_ROW_LENGTH: u32 = 256u;

fn isCSRSpanInRange(first: u32, last: u32) -> bool {
  return first <= last && last <= EDGE_COUNT && last - first <= MAXIMUM_ROW_LENGTH;
}

fn isCSRRowAdmitted(vertex: u32, first: u32, last: u32) -> bool {
  return isCSRSpanInRange(first, last) &&
    (vertex != 0u || first == 0u) && (vertex + 1u != VERTEX_COUNT || last == EDGE_COUNT);
}
`,r=`
const MINIMUM_WEIGHT: f32 = ${t};
const MAXIMUM_WEIGHT: f32 = ${e}.0;

fn isCSREdgeAdmitted(slot: u32, neighbor: u32, previousNeighbor: u32, weight: f32) -> bool {
  return neighbor < VERTEX_COUNT && (slot == 0u || neighbor > previousNeighbor) &&
    isFiniteValue(weight) && weight >= MINIMUM_WEIGHT && weight <= MAXIMUM_WEIGHT;
}
`;export{n,r as t};