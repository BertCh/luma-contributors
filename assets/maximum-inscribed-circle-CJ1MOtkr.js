import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,t as n}from"./refinement-output-validation-o71PoGGY.js";import{t as r}from"./refinement-empty-nodes-6uFlziUT.js";import{d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{s as o,u as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as c}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";import{t as l}from"./refinement-construction-snapshot-CjwlMh4N.js";import{a as u}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as d}from"./validate-outline-output-passes-BsmPd4Rg.js";import{i as f}from"./refinement-storage-validation-BWBLmr9Q.js";import{b as p}from"./spatial-context-DmS4L1rK.js";import{_ as m,j as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as _}from"./wgsl-common-BKrfDSni.js";import{j as v}from"./pointer-overlay-BrluZLp7.js";import{n as y}from"./define-run-CmSjKmXo.js";import{n as b,s as x,v as S,y as C}from"./polygon-set-DMrGwuDH.js";import{l as w,r as T,t as E}from"./pointer-support-0C5G28pV.js";import{r as D}from"./shape-segments-C12eHnty.js";import{Gd as O}from"./entry-preview-BpX85BBF.js";var k=`
fn closestSegmentPoint(query: vec2f, start: vec2f, end: vec2f) -> vec2f {
  let edge = end - start;
  let denominator = dot(edge, edge);
  if (!(denominator > 0.0)) { return start; }
  let fromStart = dot(query - start, edge);
  if (fromStart <= 0.0) { return start; }
  let fromEnd = dot(end - query, edge);
  if (fromEnd <= 0.0) { return end; }
  if (edge.y == 0.0) { return vec2f(query.x, start.y); }
  if (edge.x == 0.0) { return vec2f(start.x, query.y); }
  if (fromStart <= fromEnd) { return start + (fromStart / denominator) * edge; }
  return end - (fromEnd / denominator) * edge;
}
`,A=`
const EXACT_SUM_WORDS: u32 = 12u;
fn exactLowestExponent(value: f32) -> i32 {
  let biased = (bitcast<u32>(value) >> 23u) & 255u;
  return select(i32(biased) - 150, -149, biased == 0u);
}
fn exactSignificand(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return (bits & 8388607u) | select(8388608u, 0u, ((bits >> 23u) & 255u) == 0u);
}
fn exactMultiply(first: u32, second: u32) -> vec2u {
  let low = (first & 65535u) * (second & 65535u);
  let middleFirst = (first >> 16u) * (second & 65535u) + (low >> 16u);
  let middleSecond = (first & 65535u) * (second >> 16u) + (middleFirst & 65535u);
  return vec2u((middleSecond << 16u) | (low & 65535u),
    (first >> 16u) * (second >> 16u) + (middleFirst >> 16u) + (middleSecond >> 16u));
}
fn exactAdd(words: ptr<function, array<u32, 12>>, index: u32, value: u32) {
  var carry = value;
  for (var slot = index; slot < EXACT_SUM_WORDS && carry != 0u; slot++) {
    let previous = (*words)[slot];
    let sum = previous + carry;
    (*words)[slot] = sum;
    carry = select(0u, 1u, sum < previous);
  }
}
fn exactProductSumSign(values: ptr<function, array<f32, 16>>, count: u32) -> i32 {
  var base = 2147483647;
  for (var term = 0u; term < count; term++) {
    let first = (*values)[term * 2u]; let second = (*values)[term * 2u + 1u];
    if (first != 0.0 && second != 0.0) { base = min(base, exactLowestExponent(first) + exactLowestExponent(second)); }
  }
  if (base == 2147483647) { return 0; }
  var positive: array<u32, 12>;
  var negative: array<u32, 12>;
  for (var term = 0u; term < count; term++) {
    let first = (*values)[term * 2u]; let second = (*values)[term * 2u + 1u];
    if (first == 0.0 || second == 0.0) { continue; }
    let shift = exactLowestExponent(first) + exactLowestExponent(second) - base;
    if (shift > i32(EXACT_SUM_WORDS * 32u) - 49) { return 2; }
    let product = exactMultiply(exactSignificand(first), exactSignificand(second));
    let word = u32(shift) / 32u;
    let remainder = u32(shift) % 32u;
    var parts = vec3u(product, 0u);
    if (remainder != 0u) {
      parts = vec3u(product.x << remainder,
        (product.y << remainder) | (product.x >> (32u - remainder)),
        product.y >> (32u - remainder));
    }
    let subtract = (first < 0.0) != (second < 0.0);
    for (var part = 0u; part < 3u; part++) {
      if (word + part >= EXACT_SUM_WORDS) { continue; }
      if (subtract) { exactAdd(&negative, word + part, parts[part]); }
      else { exactAdd(&positive, word + part, parts[part]); }
    }
  }
  for (var word = i32(EXACT_SUM_WORDS) - 1; word >= 0; word--) {
    if (positive[u32(word)] > negative[u32(word)]) { return 1; }
    if (positive[u32(word)] < negative[u32(word)]) { return -1; }
  }
  return 0;
}
// Sign of dot(c - a, b - a).
fn exactDotSign(c: vec2f, a: vec2f, b: vec2f) -> i32 {
  var values = array<f32, 16>(c.x, b.x, -c.x, a.x, -a.x, b.x, a.x, a.x,
    c.y, b.y, -c.y, a.y, -a.y, b.y, a.y, a.y);
  return exactProductSumSign(&values, 8u);
}
// The stored witness w is the exact closest point of segment a-b to center c.
fn isExactClosestPoint(w: vec2f, c: vec2f, a: vec2f, b: vec2f) -> bool {
  if (all(w == a)) { return exactDotSign(c, a, b) <= 0; }
  if (all(w == b)) { return exactDotSign(c, b, a) <= 0; }
  if (exactDotSign(c, a, b) != 1 || exactDotSign(c, b, a) != 1) { return false; }
  // On the line: cross(b - a, w - a) == 0.
  var line = array<f32, 16>(b.x, w.y, -b.x, a.y, -a.x, w.y, -b.y, w.x, b.y, a.x, a.y, w.x,
    0.0, 0.0, 0.0, 0.0);
  if (exactProductSumSign(&line, 6u) != 0) { return false; }
  // Perpendicular foot: dot(w - c, b - a) == 0.
  var foot = array<f32, 16>(w.x, b.x, -w.x, a.x, -c.x, b.x, c.x, a.x,
    w.y, b.y, -w.y, a.y, -c.y, b.y, c.y, a.y);
  return exactProductSumSign(&foot, 8u) == 0;
}
`;function j(e,t,n){let r=n.featureOffsets.length-1,a=i(e,`${t}-publication`,`float32x4`,r),s=[o(e,{id:`${t}-published-circle`,operation:`GPUMaximumInscribedCircle`,variant:`published-circle`,invocationCount:r,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`ringOffsets`,view:n.ringOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:n.polygonOffsets,type:`u32`,access:`read`},{name:`featureOffsets`,view:n.featureOffsets,type:`u32`,access:`read`},{name:`circles`,view:n.output.circles,type:`f32`,access:`read_write`},{name:`witnesses`,view:n.output.witnesses,type:`f32`,access:`read_write`},{name:`publication`,view:a,type:`f32`,access:`read_write`}],declarations:`${c(`point`,`positions`)}
${k}
${A}
const VERTEX_COUNT: u32 = ${n.positions.length}u;
const RING_COUNT: u32 = ${n.ringOffsets.length-1}u;
const POLYGON_COUNT: u32 = ${n.polygonOffsets.length-1}u;
struct Nearest { absolute: vec2f, relative: vec2f, start: vec2f, end: vec2f, distance: f32, exact: f32 }
fn nearestBoundary(center: vec2f, firstRing: u32, lastRing: u32) -> Nearest {
  var inside = false;
  var result = Nearest(center, vec2f(0.0), center, center, 3.4028234663852886e38, 0.0);
  var distanceSquared = 3.4028234663852886e38;
  for (var ring = firstRing; ring < lastRing; ring++) {
    let first = min(ringOffsets[ringOffsetsOffset + ring], VERTEX_COUNT);
    let last = min(ringOffsets[ringOffsetsOffset + ring + 1u], VERTEX_COUNT);
    if (last <= first) { continue; }
    var previousPoint = point(last - 1u);
    var previous = previousPoint - center;
    for (var vertex = first; vertex < last; vertex++) {
      let currentPoint = point(vertex);
      let current = currentPoint - center;
      // Center-relative coordinates keep sub-ULP clearance; the projection starts from the
      // nearer endpoint (stable on long edges). Vertices and axis-aligned feet are exact.
      let relative = closestSegmentPoint(vec2f(0.0), previous, current);
      let squared = dot(relative, relative);
      if (squared < distanceSquared) {
        distanceSquared = squared;
        let edge = currentPoint - previousPoint;
        var absolute = center + relative;
        var exactWitness = false;
        if (all(relative == previous)) { absolute = previousPoint; exactWitness = true; }
        else if (all(relative == current)) { absolute = currentPoint; exactWitness = true; }
        else if (edge.y == 0.0) { absolute = vec2f(center.x, previousPoint.y); exactWitness = true; }
        else if (edge.x == 0.0) { absolute = vec2f(previousPoint.x, center.y); exactWitness = true; }
        var published = relative;
        if (exactWitness) { published = absolute - center; }
        result = Nearest(absolute, published, previousPoint, currentPoint, 0.0, select(0.0, 1.0, exactWitness));
      }
      if ((current.y > 0.0) != (previous.y > 0.0)) {
        if (0.0 < previous.x - previous.y * (current.x - previous.x) / (current.y - previous.y)) { inside = !inside; }
      }
      previous = current;
      previousPoint = currentPoint;
    }
  }
  result.distance = select(-sqrt(distanceSquared), sqrt(distanceSquared), inside);
  return result;
}`,body:`let address = circlesOffset + index * 4u;
var center = vec2f(circles[address], circles[address + 1u]);
let searchRadius = circles[address + 2u];
var relative = vec2f(searchRadius);
var clearance = searchRadius;
var limited = 0.0;
if (!any((bitcast<vec2u>(center) & vec2u(0x7f800000u)) == vec2u(0x7f800000u))) {
  let firstPolygon = min(featureOffsets[featureOffsetsOffset + index], POLYGON_COUNT);
  let lastPolygon = min(featureOffsets[featureOffsetsOffset + index + 1u], POLYGON_COUNT);
  let firstRing = min(polygonOffsets[polygonOffsetsOffset + firstPolygon], RING_COUNT);
  let lastRing = min(polygonOffsets[polygonOffsetsOffset + lastPolygon], RING_COUNT);
  var nearest = nearestBoundary(center, firstRing, lastRing);
  if (nearest.distance < 0.0) {
    // A stored source vertex is a representable boundary fallback, including with empty rings.
    for (var ring = firstRing; ring < lastRing; ring++) {
      let first = min(ringOffsets[ringOffsetsOffset + ring], VERTEX_COUNT);
      let last = min(ringOffsets[ringOffsetsOffset + ring + 1u], VERTEX_COUNT);
      if (last > first) { center = point(first); break; }
    }
    nearest = nearestBoundary(center, firstRing, lastRing);
    limited = 1.0;
  }
  clearance = max(0.0, nearest.distance);
  relative = nearest.relative;
  if (clearance < searchRadius) { limited = 1.0; }
  // An oblique foot is published only when the stored float32 witness is certified, with exact
  // integer arithmetic, as the closest point of its supporting edge to the stored center.
  if (nearest.exact == 0.0 && !isExactClosestPoint(nearest.absolute, center, nearest.start, nearest.end)) {
    limited = 1.0;
  }
  circles[address] = center.x; circles[address + 1u] = center.y;
  circles[address + 2u] = clearance;
  witnesses[witnessesOffset + index * 2u] = nearest.absolute.x;
  witnesses[witnessesOffset + index * 2u + 1u] = nearest.absolute.y;
}
publication[publicationOffset + index * 4u] = relative.x;
publication[publicationOffset + index * 4u + 1u] = relative.y;
publication[publicationOffset + index * 4u + 2u] = clearance;
publication[publicationOffset + index * 4u + 3u] = limited;`})];for(let[i,c]of Object.entries(n.output))c&&[`publishedCenterClearance`,`precisionLimited`,`witnessOffsets`].includes(i)&&s.push(o(e,{id:`${t}-published-${i}`,operation:`GPUMaximumInscribedCircle`,variant:`published-${i}`,invocationCount:r,bindings:[{name:`publication`,view:a,type:`f32`,access:`read`},{name:`output`,view:c,type:i===`precisionLimited`?`u32`:`f32`,access:`read_write`}],body:i===`precisionLimited`?`output[outputOffset + index] = select(0u, 1u, publication[publicationOffset + index * 4u + 3u] != 0.0);`:i===`witnessOffsets`?`output[outputOffset + index * 2u] = publication[publicationOffset + index * 4u]; output[outputOffset + index * 2u + 1u] = publication[publicationOffset + index * 4u + 1u];`:`output[outputOffset + index] = publication[publicationOffset + index * 4u + 2u];`}));return s}var M=class{id;props;spatialContext;cellCapacity;maximumIterations;constructor(r){this.id=r.id??`maximum-inscribed-circle`;let i={...r,...r.spatialContext?{spatialContext:l(r.spatialContext)}:{},output:a(r.output,[`circles`,`witnesses`,`status`,`publishedCenterClearance`,`precisionLimited`,`witnessOffsets`])};this.props=i,n({id:this.id,contributor:`GPUMaximumInscribedCircle`},`tolerance`,i.tolerance,!0),this.spatialContext=p(this.id,i.spatialContext),this.cellCapacity=i.cellCapacity??256,this.maximumIterations=i.maximumIterations??1024,m(this.id,`cellCapacity`,this.cellCapacity,1,4096),m(this.id,`maximumIterations`,this.maximumIterations,0,65536),h(i.positions,[`float32x2`],`${this.id} positions`,{id:this.id,contributor:`GPUMaximumInscribedCircle`});for(let e of[`ringOffsets`,`polygonOffsets`,`featureOffsets`])h(i[e],[`uint32`],`${this.id} ${e}`,{id:this.id,contributor:`GPUMaximumInscribedCircle`}),m(this.id,`${e}.length`,i[e].length,1);for(let[n,r]of[[`circles`,`float32x4`],[`witnesses`,`float32x2`],[`status`,`uint32`],[`publishedCenterClearance`,`float32`],[`precisionLimited`,`uint32`],[`witnessOffsets`,`float32x2`]]){let a=i.output[n];a===void 0?e(this.id,![`circles`,`witnesses`,`status`].includes(n),`output.${n} must be supplied; received undefined`):(h(a,[r],`${this.id} output.${n}`,{id:this.id,contributor:`GPUMaximumInscribedCircle`}),t({id:this.id,contributor:`GPUMaximumInscribedCircle`},`output.${n}`,a,i.featureOffsets.length-1,`featureOffsets.length - 1`))}d(this.id,i.output,[Object.keys(i.output)]),g(this.id,Object.values(i.output),[i.positions,i.ringOffsets,i.polygonOffsets,i.featureOffsets])}getCommandNodes(e){let{props:t,id:n}=this;if(t.positions.length===0||t.featureOffsets.length===1)return r(e,n,`GPUMaximumInscribedCircle`,{circles:{view:t.output.circles,value:NaN},witnesses:{view:t.output.witnesses,value:NaN},status:{view:t.output.status,value:2},publishedCenterClearance:{view:t.output.publishedCenterClearance,value:NaN},precisionLimited:{view:t.output.precisionLimited,value:0},witnessOffsets:{view:t.output.witnessOffsets,value:NaN}});u(e,n,Object.fromEntries([t.positions,t.ringOffsets,t.polygonOffsets,t.featureOffsets,...Object.values(t.output)].map((e,t)=>[`binding.${t}`,e]))),f(e,n,{cells:(t.featureOffsets.length-1)*this.cellCapacity*16});let a=i(e,`${n}-cells`,`float32`,(t.featureOffsets.length-1)*this.cellCapacity*4);return[o(e,{id:`${n}-search`,operation:`GPUMaximumInscribedCircle`,variant:`branch-bound`,invocationCount:t.featureOffsets.length-1,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`ringOffsets`,view:t.ringOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:t.polygonOffsets,type:`u32`,access:`read`},{name:`featureOffsets`,view:t.featureOffsets,type:`u32`,access:`read`},{name:`circles`,view:t.output.circles,type:`f32`,access:`read_write`},{name:`witnesses`,view:t.output.witnesses,type:`f32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`},{name:`cells`,view:a,type:`f32`,access:`read_write`}],declarations:`${_}
fn loadCell(base: u32, cell: u32) -> vec4f {
  let address = cellsOffset + base + cell * 4u;
  return vec4f(cells[address], cells[address + 1u], cells[address + 2u], cells[address + 3u]);
}
fn storeCell(base: u32, cell: u32, value: vec4f) {
  let address = cellsOffset + base + cell * 4u;
  cells[address] = value.x; cells[address + 1u] = value.y;
  cells[address + 2u] = value.z; cells[address + 3u] = value.w;
}
const CELL_CAPACITY: u32 = ${this.cellCapacity}u;
const MAXIMUM_ITERATIONS: u32 = ${this.maximumIterations}u;
const TOLERANCE: f32 = ${s(t.tolerance)};
const VERTEX_COUNT: u32 = ${t.positions.length}u;
const RING_COUNT: u32 = ${t.ringOffsets.length-1}u;
const POLYGON_COUNT: u32 = ${t.polygonOffsets.length-1}u;
${c(`point`,`positions`)}
${k}
fn signedDistance(query: vec2f, firstRing: u32, lastRing: u32, origin: vec2f) -> vec3f {
  var inside = false;
  var distanceSquared = 3.4028234663852886e38;
  var witness = query;
  for (var ring = firstRing; ring < lastRing; ring++) {
    let firstVertex = min(ringOffsets[ringOffsetsOffset + ring], VERTEX_COUNT);
    let lastVertex = min(ringOffsets[ringOffsetsOffset + ring + 1u], VERTEX_COUNT);
    if (lastVertex <= firstVertex) { continue; }
    var previous = point(lastVertex - 1u) - origin;
    for (var vertex = firstVertex; vertex < lastVertex; vertex++) {
      let current = point(vertex) - origin;
      let edge = current - previous;
      let denominator = dot(edge, edge);
      if ((bitcast<u32>(denominator) & 0x7f800000u) == 0x7f800000u) { return vec3f(getQuietNaN()); }
      // Project from the nearer endpoint: a long edge's rounded fraction displaces the witness.
      let candidate = closestSegmentPoint(query, previous, current);
      let candidateSquared = dot(query - candidate, query - candidate);
      if ((bitcast<u32>(candidateSquared) & 0x7f800000u) == 0x7f800000u) { return vec3f(getQuietNaN()); }
      if (candidateSquared < distanceSquared) { distanceSquared = candidateSquared; witness = candidate; }
      if ((current.y > query.y) != (previous.y > query.y)) {
        if (query.x < previous.x + (query.y - previous.y) * (current.x - previous.x) / (current.y - previous.y)) { inside = !inside; }
      }
      previous = current;
    }
  }
  return vec3f(witness, select(-sqrt(distanceSquared), sqrt(distanceSquared), inside));
}`,body:`let firstPolygon = min(featureOffsets[featureOffsetsOffset + index], POLYGON_COUNT);
let lastPolygon = min(featureOffsets[featureOffsetsOffset + index + 1u], POLYGON_COUNT);
let firstRing = min(polygonOffsets[polygonOffsetsOffset + firstPolygon], RING_COUNT);
let lastRing = min(polygonOffsets[polygonOffsetsOffset + lastPolygon], RING_COUNT);
var minimum = vec2f(3.0e38);
var maximum = vec2f(-3.0e38);
var vertexCount = 0u;
var invalid = false;
var bestPoint = vec2f(0.0);
for (var ring = firstRing; ring < lastRing; ring++) {
  for (var vertex = min(ringOffsets[ringOffsetsOffset + ring], VERTEX_COUNT); vertex < min(ringOffsets[ringOffsetsOffset + ring + 1u], VERTEX_COUNT); vertex++) {
    let current = point(vertex);
    if (any((bitcast<vec2u>(current) & vec2u(0x7f800000u)) == vec2u(0x7f800000u))) { invalid = true; }
    minimum = min(minimum, current); maximum = max(maximum, current);
    bestPoint = current; vertexCount++;
  }
}
let nan = getQuietNaN();
var bestRadius = 0.0;
var bestWitness = bestPoint;
var error = 0.0;
var resultStatus = 0u;
if (invalid || vertexCount == 0u) {
  bestPoint = vec2f(nan); bestRadius = nan; bestWitness = vec2f(nan); error = nan;
  resultStatus = select(2u, 3u, invalid);
} else {
  // Search in a local frame so sub-ULP interior points survive until publication.
  let searchOrigin = minimum;
  maximum = maximum - searchOrigin; minimum = vec2f(0.0);
  bestPoint = bestPoint - searchOrigin; bestWitness = bestPoint;
  let cellBase = index * CELL_CAPACITY * 4u;
  let center = 0.5 * minimum + 0.5 * maximum;
  let halfSize = 0.5 * max(maximum.x - minimum.x, maximum.y - minimum.y);
  let seed = signedDistance(center, firstRing, lastRing, searchOrigin);
  if (seed.z > bestRadius) { bestRadius = seed.z; bestPoint = center; bestWitness = seed.xy; }
  storeCell(cellBase, 0u, vec4f(center, halfSize, seed.z + 1.4142135623730951 * halfSize));
  var cellCount = 1u;
  var iterations = 0u;
  loop {
    if ((bitcast<u32>(seed.z) & 0x7f800000u) == 0x7f800000u) { resultStatus = 3u; break; }
    var winner = 0u;
    for (var cell = 1u; cell < cellCount; cell++) { if (loadCell(cellBase, cell).w > loadCell(cellBase, winner).w) { winner = cell; } }
    let parent = loadCell(cellBase, winner);
    error = max(0.0, parent.w - bestRadius);
    if (error <= TOLERANCE) { break; }
    if (iterations >= MAXIMUM_ITERATIONS || cellCount + 3u > CELL_CAPACITY || parent.z * 0.5 == parent.z) { resultStatus = 1u; break; }
    storeCell(cellBase, winner, loadCell(cellBase, cellCount - 1u)); cellCount--;
    let childHalfSize = parent.z * 0.5;
    for (var child = 0u; child < 4u; child++) {
      let childCenter = parent.xy + childHalfSize * vec2f(select(-1.0, 1.0, (child & 1u) != 0u), select(-1.0, 1.0, (child & 2u) != 0u));
      let distance = signedDistance(childCenter, firstRing, lastRing, searchOrigin);
      if ((bitcast<u32>(distance.z) & 0x7f800000u) == 0x7f800000u) { resultStatus = 3u; break; }
      if (distance.z > bestRadius) { bestRadius = distance.z; bestPoint = childCenter; bestWitness = distance.xy; }
      storeCell(cellBase, cellCount, vec4f(childCenter, childHalfSize, distance.z + 1.4142135623730951 * childHalfSize)); cellCount++;
    }
    if (resultStatus == 3u) { break; }
    // Compact cells already dominated by the best lower bound, but retain one.
    var kept = 0u;
    for (var cell = 0u; cell < cellCount; cell++) {
      if (loadCell(cellBase, cell).w > bestRadius) { storeCell(cellBase, kept, loadCell(cellBase, cell)); kept++; }
    }
    if (kept == 0u) { error = 0.0; break; }
    cellCount = kept; iterations++;
  }
  bestPoint = searchOrigin + bestPoint; bestWitness = searchOrigin + bestWitness;
}
// Arithmetic overflow cannot provide a geometric bound or a usable witness.
if (resultStatus == 3u) { bestPoint = vec2f(nan); bestRadius = nan; bestWitness = vec2f(nan); error = nan; }
circles[circlesOffset + index * 4u] = bestPoint.x;
circles[circlesOffset + index * 4u + 1u] = bestPoint.y;
circles[circlesOffset + index * 4u + 2u] = bestRadius;
circles[circlesOffset + index * 4u + 3u] = error;
witnesses[witnessesOffset + index * 2u] = bestWitness.x;
witnesses[witnessesOffset + index * 2u + 1u] = bestWitness.y;
status[statusOffset + index] = resultStatus;`}),...j(e,n,t)]}},N={irregularity:.2,rows:2,columns:4},P=y({parameters:O,caption:`The biggest circle that still fits in each polygon, and the boundary point it touches.`,createInputs:({seed:e,world:t})=>{let n=x(v(e),t,{...N,bend:.6});return{seed:e,world:t,set:n,...T(n,2)}},build(e,t,n){let r=S(e,t.set),i=e.allocate(`circles`,`float32x4`,t.set.count),a=e.allocate(`witnesses`,`float32x2`,t.set.count),o=e.allocate(`status`,`uint32`,t.set.count);e.graph.add(new M({positions:r.positions.view,featureOffsets:r.featureOffsets.view,polygonOffsets:r.polygonOffsets.view,ringOffsets:r.ringOffsets.view,tolerance:n.tolerance,output:{circles:i.view,witnesses:a.view,status:o.view}}));let s=D(e,`circle`,i);return{outputs:{...r,witnesses:a,circles:i,circleSegments:s},update:e=>{let n=x(v(t.seed),t.world,{...N,bend:e.bend});b(n,t.drag),t.set=n,C(r,n)}}},interaction:{kind:`drag`,hint:`push the boundary`,rest:({inputs:e,toUnit:t})=>t(w(e)),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=E(t,e,1,.3),o=i(n.circles),s=t.drag?.feature??0,c=o?.[s*4+2];return{rerun:!0,glyphs:a.glyphs,readout:`radius ${c===void 0?`...`:c.toFixed(3)} · tolerance ${r.tolerance.toFixed(3)}`}}},rebuildOn:[`tolerance`],draw:({inputs:e,outputs:t})=>[{layer:`lines`,context:!0,segments:t.outline,count:e.set.outlineCount},{layer:`lines`,segments:t.circleSegments,radius:2.8},{layer:`dots`,positions:t.witnesses,radius:6,color:[1,.6,.2,1]}]});export{P as default};