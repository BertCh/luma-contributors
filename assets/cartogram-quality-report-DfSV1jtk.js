import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,N as r,O as i,_ as a,j as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as u,s as d}from"./spatial-context-DmS4L1rK.js";import{c as f,d as p,l as m,n as h}from"./construction-snapshot-DoJVhTks.js";import{a as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as _,t as v}from"./segment-intersection-wgsl-BcBeg4Lu.js";import{t as y}from"./spatial-output-validation-j0DABPkV.js";import{l as b,p as x,r as S}from"./wgsl-common-BKrfDSni.js";import{t as C}from"./gpu-reduction-3lRYdrui.js";import{t as w}from"./gpu-segmented-reduction-CKOHljCl.js";import{d as T,s as E,t as D,u as O}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as k,t as A}from"./exact-orientation-wgsl-Dp1z44NC.js";import{n as j,t as M}from"./flow-cartogram-area-error-DECyXqsm.js";import{t as N}from"./gpu-grid-index-_DhdjU3a.js";import{t as P}from"./gpu-scan-DYqXBYCv.js";import{t as F}from"./segment-table-Cc6dMpBi.js";import{n as ee}from"./define-run-CmSjKmXo.js";import{mp as te}from"./entry-preview-BpX85BBF.js";import{t as I}from"./kernel-C81WZCjN.js";var L=`cartogram-quality-report`,R=1e9,z=1e-16,B=2**-30,ne=8192,re=1024,ie=2**24,ae=65536,oe=65536,se=2**24;function ce(t,n=new Float32Array(1)){let r=`getGPUCartogramQualityReportParameterValues`;return l(r,`positionScale`,t,B,2*R),e(r,n.length===1,`target length must be 1`),n[0]=t,n}var V=`
${x}
${S}
fn cross2(first: vec2f, second: vec2f) -> f32 {
  return first.x * second.y - first.y * second.x;
}
`;function H(e,t=!0){return`
const REGION_COUNT: u32 = ${e.featureOffsets.length-1}u;
const POLYGON_COUNT: u32 = ${e.polygonOffsets.length-1}u;
const RING_COUNT: u32 = ${e.ringOffsets.length-1}u;
const VERTEX_COUNT: u32 = ${e.positions.length}u;
fn featureOffset(row: u32) -> u32 { return featureOffsets[featureOffsetsOffset + row]; }
fn polygonOffset(row: u32) -> u32 { return polygonOffsets[polygonOffsetsOffset + row]; }
fn ringOffset(row: u32) -> u32 { return ringOffsets[ringOffsetsOffset + row]; }
${t?`fn vertexAt(row: u32) -> vec2f {
  let word = positionsOffset + 2u * row;
  return vec2f(positions[word], positions[word + 1u]);
}`:``}
`}var le=`
fn insidePolygons(firstPolygon: u32, endPolygon: u32, point: vec2f, origin: vec2f, center: vec2f, areaScale: f32) -> bool {
  for (var polygon = firstPolygon; polygon < endPolygon; polygon++) {
    var inside = false;
    let firstRing = polygonOffset(polygon);
    let endRing = polygonOffset(polygon + 1u);
    for (var ring = firstRing; ring < endRing; ring++) {
      let firstVertex = ringOffset(ring);
      let endVertex = ringOffset(ring + 1u);
      var previous = (vertexAt(endVertex - 1u) - origin - center) * areaScale;
      for (var vertex = firstVertex; vertex < endVertex; vertex++) {
        let current = (vertexAt(vertex) - origin - center) * areaScale;
        if ((previous.y > point.y) != (current.y > point.y)) {
          let atX = previous.x + (point.y - previous.y) / (current.y - previous.y) *
            (current.x - previous.x);
          if (point.x < atX) { inside = !inside; }
        }
        previous = current;
      }
    }
    if (inside) { return true; }
  }
  return false;
}
`,ue=`
fn samePoint(first: vec2f, second: vec2f) -> bool { return all(first == second); }

fn rayHalf(center: vec2f, point: vec2f) -> bool {
  return point.y > center.y || (point.y == center.y && point.x > center.x);
}

// Angular comparison without subtracting or normalizing the ray vectors.
// -1/1 order directions, 0 means coincident rays, and 2 means unresolved.
fn compareRays(center: vec2f, first: vec2f, second: vec2f) -> i32 {
  let firstHalf = rayHalf(center, first);
  let secondHalf = rayHalf(center, second);
  if (firstHalf != secondHalf) { return select(1, -1, firstHalf); }
  let turn = orientSign(center, first, second);
  if (turn == 2) { return 2; }
  return -turn;
}

fn inOpenSector(rayOrder: i32, startOrder: i32, endOrder: i32) -> bool {
  if (rayOrder < 0) { return startOrder < 0 && endOrder < 0; }
  return startOrder < 0 || endOrder < 0;
}

fn classifyContact(left: u32, right: u32, point: vec2f) -> u32 {
  let firstStart = edgeStart(left);
  let secondStart = edgeStart(right);
  // A start endpoint is owned by the preceding nonzero edge. It shares this contact
  // and therefore visits the same or an adjacent grid cell of the other incoming edge.
  if (samePoint(firstStart, point) || samePoint(secondStart, point)) { return KIND_NONE; }
  var firstEnd = edgeEnd(left);
  var secondEnd = edgeEnd(right);
  if (samePoint(firstEnd, point)) {
    let next = edgeSuccessor(left);
    if (next == right || next == left) { return KIND_NONE; }
    if (next == SEGMENT_NONE) { return KIND_UNCERTAIN; }
    firstEnd = edgeEnd(next);
  }
  if (samePoint(secondEnd, point)) {
    let next = edgeSuccessor(right);
    if (next == left || next == right) { return KIND_NONE; }
    if (next == SEGMENT_NONE) { return KIND_UNCERTAIN; }
    secondEnd = edgeEnd(next);
  }
  let rayOrder = compareRays(point, firstStart, firstEnd);
  let startToSecondStart = compareRays(point, firstStart, secondStart);
  let secondStartToEnd = compareRays(point, secondStart, firstEnd);
  let startToSecondEnd = compareRays(point, firstStart, secondEnd);
  let secondEndToEnd = compareRays(point, secondEnd, firstEnd);
  let secondOrder = compareRays(point, secondStart, secondEnd);
  if (rayOrder == 2 || secondOrder == 2 || startToSecondStart == 2 || secondStartToEnd == 2 ||
      startToSecondEnd == 2 || secondEndToEnd == 2) { return KIND_UNCERTAIN; }
  // Folded-back rays and shared border rays do not alternate strictly.
  if (rayOrder == 0 || secondOrder == 0 || startToSecondStart == 0 || secondStartToEnd == 0 ||
      startToSecondEnd == 0 || secondEndToEnd == 0) { return KIND_NONE; }
  let firstInside = inOpenSector(rayOrder, startToSecondStart, secondStartToEnd);
  let secondInside = inOpenSector(rayOrder, startToSecondEnd, secondEndToEnd);
  return select(KIND_NONE, KIND_PROPER, firstInside != secondInside);
}
`;function U(e){return[T(`positions`,e.positions),T(`featureOffsets`,e.featureOffsets),T(`polygonOffsets`,e.polygonOffsets),T(`ringOffsets`,e.ringOffsets)]}function de(e,t,n,r){let i=Math.max(r.featureOffsets.length,r.polygonOffsets.length,r.ringOffsets.length),a=r.featureOffsets.length-1,o=p(e,`${n}-layout-errors`,`uint32`,i),s=p(e,`${n}-malformed`,`uint32`,1),c=p(e,`${n}-invalid-regions`,`uint32`,a),l=p(e,`${n}-incomplete-regions`,`uint32`,1),u=U(r).slice(1),d=H(r,!1);return{nodes:[E(e,{id:`${n}-validate-hierarchy`,operation:t,bindings:[...u,T(`layoutErrors`,o,`read_write`)],invocationCount:i,declarations:`${d}
fn validRange(start: u32, end: u32, limit: u32) -> bool {
  return end <= limit && start <= end;
}`,body:`
var valid = true;
if (index == 0u) {
  valid = featureOffset(0u) == 0u && polygonOffset(0u) == 0u && ringOffset(0u) == 0u &&
    featureOffset(REGION_COUNT) == POLYGON_COUNT && polygonOffset(POLYGON_COUNT) == RING_COUNT &&
    ringOffset(RING_COUNT) == VERTEX_COUNT;
}
if (index < REGION_COUNT) {
  valid = valid && validRange(featureOffset(index), featureOffset(index + 1u), POLYGON_COUNT);
}
if (index < POLYGON_COUNT) {
  valid = valid && validRange(polygonOffset(index), polygonOffset(index + 1u), RING_COUNT);
}
if (index < RING_COUNT) {
  valid = valid && validRange(ringOffset(index), ringOffset(index + 1u), VERTEX_COUNT);
}
layoutErrors[layoutErrorsOffset + index] = u32(!valid);
`}),...new C({id:`${n}-reduce-layout-errors`,input:o,output:s,operation:`max`}).getCommandNodes(e),E(e,{id:`${n}-validate-regions`,operation:t,bindings:[...u,{name:`positionWords`,view:r.positions,type:`u32`,access:`read`},T(`malformed`,s),T(`invalidRegions`,c,`read_write`)],invocationCount:a,declarations:`${d}
fn supportedCoordinate(value: u32) -> bool {
  let magnitude = value & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= 0x00800000u &&
    magnitude <= bitcast<u32>(${O(R)}));
}`,body:`
var valid = malformed[malformedOffset] == 0u;
if (valid) {
  let firstPolygon = featureOffset(index);
  let endPolygon = featureOffset(index + 1u);
  let firstRing = polygonOffset(firstPolygon);
  let endRing = polygonOffset(endPolygon);
  let first = ringOffset(firstRing);
  let end = ringOffset(endRing);
  let capacity = ${re}u;
  valid = endPolygon > firstPolygon && endPolygon - firstPolygon <= capacity / 3u &&
    endRing - firstRing <= capacity / 3u && end - first <= capacity;
  for (var polygon = firstPolygon; valid && polygon < endPolygon; polygon++) {
    valid = polygonOffset(polygon + 1u) > polygonOffset(polygon);
  }
  for (var ring = firstRing; valid && ring < endRing; ring++) {
    valid = ringOffset(ring + 1u) - ringOffset(ring) >= 3u;
  }
  if (valid) {
    for (var vertex = first; vertex < end; vertex++) {
      let word = positionWordsOffset + 2u * vertex;
      if (!supportedCoordinate(positionWords[word]) || !supportedCoordinate(positionWords[word + 1u])) {
        valid = false;
        break;
      }
    }
  }
}
invalidRegions[invalidRegionsOffset + index] = u32(!valid);
`}),...new C({id:`${n}-count-incomplete-regions`,input:c,output:l,operation:`sum`}).getCommandNodes(e)],invalidRegions:c,incompleteCount:l}}var fe=`
const AREA_WORD_COUNT: u32 = 12u;
alias AreaSum = array<u32, 12>;

fn addAreaProduct(sum: ptr<function, AreaSum>, first: f32, second: f32, subtract: bool) {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  let firstMagnitude = firstBits & 0x7fffffffu;
  let secondMagnitude = secondBits & 0x7fffffffu;
  if (firstMagnitude == 0u || secondMagnitude == 0u) { return; }
  let product = multiply24(
    0x800000u | (firstMagnitude & 0x7fffffu),
    0x800000u | (secondMagnitude & 0x7fffffu)
  );
  let shift = (firstMagnitude >> 23u) + (secondMagnitude >> 23u) - 2u;
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  var words = vec3u(product.x << bit, product.y << bit, 0u);
  if (bit != 0u) {
    words.y |= product.x >> (32u - bit);
    words.z = product.y >> (32u - bit);
  }
  let negative = subtract != (((firstBits ^ secondBits) >> 31u) != 0u);
  let mask = select(0u, 0xffffffffu, negative);
  var carry = u32(negative);
  for (var word = firstWord; word < AREA_WORD_COUNT; word++) {
    let relative = word - firstWord;
    var addend = 0u;
    if (relative < 3u) { addend = words[relative]; }
    else if (carry == u32(negative)) { break; }
    let previous = (*sum)[word];
    let partial = previous + (addend ^ mask);
    let total = partial + carry;
    (*sum)[word] = total;
    carry = u32(partial < previous || total < partial);
  }
}

fn negativeArea(sum: AreaSum) -> bool {
  return (sum[AREA_WORD_COUNT - 1u] >> 31u) != 0u;
}

fn addRingArea(sum: ptr<function, AreaSum>, ring: AreaSum, subtract: bool) {
  let mask = select(0u, 0xffffffffu, subtract);
  var carry = u32(subtract);
  for (var word = 0u; word < AREA_WORD_COUNT; word++) {
    let previous = (*sum)[word];
    let partial = previous + (ring[word] ^ mask);
    let total = partial + carry;
    (*sum)[word] = total;
    carry = u32(partial < previous || total < partial);
  }
}

// Round only after the signed ring areas have been combined. The exponent also halves
// the doubled shoelace area. Values below the normal range cannot reach the area floor.
fn roundArea(sum: AreaSum) -> f32 {
  var lowestBit = 0u;
  var highestWord = 0u;
  var leading = 0u;
  var preceding = 0u;
  var lower = 0u;
  for (var word = 0u; word < AREA_WORD_COUNT; word++) {
    let value = sum[word];
    if (value != 0u) {
      if (leading == 0u) { lowestBit = word * 32u + countTrailingZeros(value); }
      highestWord = word;
      leading = value;
      lower = preceding;
    }
    preceding = value;
  }
  if (leading == 0u) { return 0.0; }
  let wordBit = 31u - countLeadingZeros(leading);
  let highestBit = highestWord * 32u + wordBit;
  if (highestBit < 173u) { return 0.0; }
  var significantAndGuard = leading >> (max(wordBit, 24u) - 24u);
  if (wordBit < 24u) {
    let shift = 24u - wordBit;
    significantAndGuard = (leading << shift) | (lower >> (32u - shift));
  }
  let significant = significantAndGuard >> 1u;
  let roundUp = (significantAndGuard & 1u) != 0u &&
    ((significant & 1u) != 0u || lowestBit < highestBit - 24u);
  let rounded = significant + u32(roundUp);
  let exponent = highestBit - (299u - 127u) + (rounded >> 24u);
  return bitcast<f32>((exponent << 23u) | (rounded & 0x7fffffu));
}
`,pe=1e-12,me=0xe8d4a51000,W=O(z),he=O(R);function G(e,t,n,r,i,a,o=`region`){let s=`${n}-${r}${o===`polygon`?`-paper`:``}`,c=(o===`region`?i.featureOffsets:i.polygonOffsets).length-1,l=p(e,`${s}-moments`,`float32`,c*9);return t.push(E(e,{id:`${s}-polygon-moments`,operation:n,bindings:[...U(i),T(`invalidRegions`,a.invalidRegions),T(`selfCrossings`,a.selfCrossings),T(`moments`,l,`read_write`)],invocationCount:c,declarations:`${H(i)}
${V}
${k}
${A}
${fe}
${o===`polygon`?`
fn polygonRegion(polygon: u32) -> u32 {
  // Locate the first feature whose terminal offset is greater than the polygon row.
  // Even on malformed input, only offsets and diagnostics within the view are read.
  var first = 0u;
  var last = REGION_COUNT - 1u;
  while (first < last) {
    let middle = (first + last) / 2u;
    if (polygon < featureOffset(middle + 1u)) { last = middle; }
    else { first = middle + 1u; }
  }
  return first;
}`:``}
fn canonicalRingStart(first: u32, end: u32) -> u32 {
  var canonical = first;
  var minimum = vertexAt(first);
  for (var row = first + 1u; row < end; row++) {
    let point = vertexAt(row);
    if (point.x < minimum.x || (point.x == minimum.x && point.y < minimum.y)) {
      minimum = point;
      canonical = row;
    }
  }
  return canonical;
}

fn fanDeterminant(origin: vec2f, previous: vec2f, current: vec2f) -> f32 {
  if (all(origin == previous) || all(origin == current) || all(previous == current)) { return 0.0; }
  let first = previous - origin;
  let second = current - origin;
  let positive = first.x * second.y;
  let negative = first.y * second.x;
  let determinant = positive - negative;
  if (abs(determinant) > 3.0e-7 * (abs(positive) + abs(negative))) { return determinant; }
  // Evaluate the fallback on the original vertices, retaining low coordinate bits lost in translation.
  return orientExactDeterminant(origin, previous, current);
}`,body:`
let base = momentsOffset + index * 9u;
var area = getNaN();
var origin = vec2f(0.0);
var center = vec2f(getNaN());
var low = vec2f(0.0);
var high = vec2f(0.0);
let region = ${o===`region`?`index`:`polygonRegion(index)`};
if (invalidRegions[invalidRegionsOffset + region] == 0u && selfCrossings[selfCrossingsOffset + region] == 0u) {
  let firstPolygon = ${o===`region`?`featureOffset(index)`:`index`};
  let endPolygon = ${o===`region`?`featureOffset(index + 1u)`:`index + 1u`};
  let firstShell = polygonOffset(firstPolygon);
  origin = vertexAt(canonicalRingStart(ringOffset(firstShell), ringOffset(firstShell + 1u)));
  var netArea: AreaSum;
  var certified = true;
  var moment = vec2f(0.0);
  // Construction and the layout pass cap the total vertices of these nested walks.
  for (var polygon = firstPolygon; polygon < endPolygon; polygon++) {
    let firstRing = polygonOffset(polygon);
    let endRing = polygonOffset(polygon + 1u);
    for (var ring = firstRing; ring < endRing; ring++) {
      let firstVertex = ringOffset(ring);
      let endVertex = ringOffset(ring + 1u);
      let anchor = canonicalRingStart(firstVertex, endVertex);
      let ringOrigin = vertexAt(anchor);
      var previous = ringOrigin;
      var ringArea: AreaSum;
      var fanArea = 0.0;
      var ringMoment = vec2f(0.0);
      for (var local = 0u; local < endVertex - firstVertex; local++) {
        var row = anchor + local;
        if (row >= endVertex) { row -= endVertex - firstVertex; }
        let vertex = vertexAt(row);
        addAreaProduct(&ringArea, previous.x, vertex.y, false);
        addAreaProduct(&ringArea, previous.y, vertex.x, true);
        let crossValue = fanDeterminant(ringOrigin, previous, vertex);
        if (isFiniteValue(crossValue)) {
          fanArea += crossValue;
          ringMoment += ((previous - ringOrigin) + (vertex - ringOrigin)) * crossValue;
        } else {
          certified = false;
        }
        low = min(low, vertex - origin);
        high = max(high, vertex - origin);
        previous = vertex;
      }
      addAreaProduct(&ringArea, previous.x, ringOrigin.y, false);
      addAreaProduct(&ringArea, previous.y, ringOrigin.x, true);
      let subtract = negativeArea(ringArea) == (ring == firstRing);
      addRingArea(&netArea, ringArea, subtract);
      let sign = select(1.0, -1.0, subtract);
      moment += sign * (ringMoment + 3.0 * fanArea * (ringOrigin - origin));
    }
  }
  if (!negativeArea(netArea)) { area = roundArea(netArea); }
  if (certified && isFiniteValue(area) && area >= ${W}) {
    let candidate = moment / (6.0 * area);
    let centroid = origin + candidate;
    if (isFiniteValue(centroid.x) && isFiniteValue(centroid.y) &&
        all(abs(centroid) <= vec2f(${he}))) {
      center = candidate;
      low -= center;
      high -= center;
    }
  }
}
moments[base] = area;
moments[base + 1u] = origin.x;
moments[base + 2u] = origin.y;
moments[base + 3u] = center.x;
moments[base + 4u] = center.y;
moments[base + 5u] = low.x;
moments[base + 6u] = low.y;
moments[base + 7u] = high.x;
moments[base + 8u] = high.y;
`})),l}function ge(e,t,n,r,i,a,o,s){let c=i.length/9,l=s===`region`?n:`${n}-paper`,u=o**2,d=p(e,`${l}-shape-samples`,`uint32`,c*u),f=p(e,`${l}-shape-offsets`,`uint32`,c+1),m=p(e,`${l}-shape-counts`,`uint32`,c);for(let f of[`before`,`after`])t.push(E(e,{id:`${l}-rasterize-${f}`,operation:n,bindings:[...U(r[f]),T(`beforeMoments`,i),T(`afterMoments`,a),T(`samples`,d,`read_write`)],invocationCount:c*u,declarations:`${H(r[f])}
${V}
${le}`,body:`
let row = index / ${u}u;
let cell = index % ${u}u;
let beforeBase = beforeMomentsOffset + row * 9u;
let afterBase = afterMomentsOffset + row * 9u;
let beforeArea = beforeMoments[beforeBase];
let afterArea = afterMoments[afterBase];
var inside = 0u;
if (isFiniteValue(beforeMoments[beforeBase + 3u]) && isFiniteValue(afterMoments[afterBase + 3u]) &&
    min(beforeArea, afterArea) >= ${W}) {
  let beforeScale = inverseSqrt(beforeArea);
  let afterScale = inverseSqrt(afterArea);
  let low = min(vec2f(beforeMoments[beforeBase + 5u], beforeMoments[beforeBase + 6u]) * beforeScale,
    vec2f(afterMoments[afterBase + 5u], afterMoments[afterBase + 6u]) * afterScale);
  let high = max(vec2f(beforeMoments[beforeBase + 7u], beforeMoments[beforeBase + 8u]) * beforeScale,
    vec2f(afterMoments[afterBase + 7u], afterMoments[afterBase + 8u]) * afterScale);
  let fraction = (vec2f(vec2u(cell % ${o}u, cell / ${o}u)) + 0.5) /
    ${o}.0;
  let point = low + (high - low) * fraction;
  let origin = vec2f(${f}Moments[${f}Base + 1u], ${f}Moments[${f}Base + 2u]);
  let center = vec2f(${f}Moments[${f}Base + 3u], ${f}Moments[${f}Base + 4u]);
  let firstPolygon = ${s===`region`?`featureOffset(row)`:`row`};
  let endPolygon = ${s===`region`?`featureOffset(row + 1u)`:`row + 1u`};
  inside = u32(insidePolygons(firstPolygon, endPolygon, point, origin, center, ${f}Scale));
}
${f===`before`?`samples[samplesOffset + index] = inside;`:`
let sourceInside = samples[samplesOffset + index];
// Sum of occupancies fits the upper 16 bits, XOR occupancy fits the lower 16 bits.
samples[samplesOffset + index] = ((sourceInside + inside) << 16u) |
  (${s===`region`?`sourceInside ^ inside`:`sourceInside | (inside << 1u)`});
`}
`}));return t.push(E(e,{id:`${l}-shape-offsets`,operation:n,bindings:[T(`offsets`,f,`read_write`)],invocationCount:c+1,body:`offsets[offsetsOffset + index] = index * ${u}u;`})),t.push(...new w({id:`${l}-reduce-shape`,input:d,segmentOffsets:f,output:m,operation:`sum`}).getCommandNodes(e)),{shapeCounts:m,samples:d}}function _e(e,t,n,r,i,a,o){let s=[],c=G(e,s,t,`before`,n.before,a),l=G(e,s,t,`after`,n.after,o),{output:u}=n,{shapeCounts:d}=ge(e,s,t,n,c,l,i,`region`),f=p(e,`${t}-shape-position-validity`,`uint32`,r);s.push(E(e,{id:`${t}-publish-shape-and-position`,operation:t,bindings:[T(`beforeMoments`,c),T(`afterMoments`,l),T(`shapeCounts`,d),T(`parameters`,n.parameters),T(`shapeError`,u.shapeError,`read_write`),T(`positionError`,u.positionError,`read_write`),T(`shapePositionValidity`,f,`read_write`)],invocationCount:r,declarations:V,body:`
let counts = shapeCounts[shapeCountsOffset + index];
let denominator = counts >> 16u;
var shape = getNaN();
if (denominator != 0u) { shape = f32(counts & 0xffffu) / f32(denominator); }
let scale = parameters[parametersOffset];
let source = beforeMomentsOffset + index * 9u;
let moved = afterMomentsOffset + index * 9u;
let beforeArea = beforeMoments[source];
let afterArea = afterMoments[moved];
var position = getNaN();
if (isFiniteValue(scale) && scale >= ${O(B)} &&
    scale <= 2.0 * ${he} && min(beforeArea, afterArea) >= ${W} &&
    isFiniteValue(beforeMoments[source + 3u]) && isFiniteValue(afterMoments[moved + 3u])) {
  let beforeOrigin = vec2f(beforeMoments[source + 1u], beforeMoments[source + 2u]);
  let afterOrigin = vec2f(afterMoments[moved + 1u], afterMoments[moved + 2u]);
  let beforeCenter = vec2f(beforeMoments[source + 3u], beforeMoments[source + 4u]);
  let afterCenter = vec2f(afterMoments[moved + 3u], afterMoments[moved + 4u]);
  position = length((afterOrigin - beforeOrigin) + (afterCenter - beforeCenter)) / scale;
}
shapeError[shapeErrorOffset + index] = shape;
positionError[positionErrorOffset + index] = position;
shapePositionValidity[shapePositionValidityOffset + index] = u32(isFiniteValue(shape) && isFiniteValue(position));
`}));let m=p(e,`${t}-source-areas`,`float32`,r),h=p(e,`${t}-usable-weights`,`float32`,r),g=p(e,`${t}-total-area`,`uint32`,10),_=p(e,`${t}-total-weight`,`uint32`,10);s.push(E(e,{id:`${t}-usable-targets`,operation:t,bindings:[T(`beforeMoments`,c),T(`values`,n.values),T(`sourceAreas`,m,`read_write`),T(`weights`,h,`read_write`)],invocationCount:r,declarations:V,body:`
let area = beforeMoments[beforeMomentsOffset + index * 9u];
let weight = values[valuesOffset + index];
let usable = isFiniteValue(area) && area >= ${W} &&
  isFiniteValue(weight) && weight >= ${O(pe)} &&
  weight <= ${O(me)};
sourceAreas[sourceAreasOffset + index] = select(0.0, area, usable);
weights[weightsOffset + index] = select(0.0, weight, usable);
`})),s.push(...j(e,`${t}-sum-area`,m,g),...j(e,`${t}-sum-weight`,h,_));let v=p(e,`${t}-area-validity`,`uint32`,r);s.push(E(e,{id:`${t}-publish-area-errors`,operation:t,bindings:[T(`afterMoments`,l),T(`weights`,h),T(`originalAreaTotal`,g),T(`targetWeightTotal`,_),T(`relativeAreaError`,u.relativeAreaError,`read_write`),T(`areaValidity`,v,`read_write`),T(`shapePositionValidity`,f),T(`validity`,u.validity,`read_write`)],invocationCount:r,declarations:`${V}\n${M}`,body:`
let area = afterMoments[afterMomentsOffset + index * 9u];
let weight = weights[weightsOffset + index];
var areaError = getNaN();
var valid = 0u;
if (weight > 0.0 && isFiniteValue(area)) {
  let ratioError = flowRelativeAreaError(area, weight);
  if (isFiniteValue(ratioError)) { areaError = ratioError; valid = 1u; }
}
relativeAreaError[relativeAreaErrorOffset + index] = areaError;
areaValidity[areaValidityOffset + index] = valid;
validity[validityOffset + index] = valid * shapePositionValidity[shapePositionValidityOffset + index];
`}));let y=p(e,`${t}-area-error-sum`,`float32`,1),b=p(e,`${t}-area-error-max`,`float32`,1),x=p(e,`${t}-area-valid-count`,`uint32`,1),S=p(e,`${t}-valid-count`,`uint32`,1),w=p(e,`${t}-normalized-area-errors`,`float32`,r);s.push(...new C({id:`${t}-area-error-max`,input:u.relativeAreaError,mask:v,output:b,operation:`max`}).getCommandNodes(e),E(e,{id:`${t}-normalize-area-errors`,operation:t,bindings:[T(`relativeAreaError`,u.relativeAreaError),T(`areaValidity`,v),T(`areaErrorMax`,b),T(`normalizedErrors`,w,`read_write`)],invocationCount:r,body:`
let maximum = areaErrorMax[areaErrorMaxOffset];
var scaled = 0.0;
// Scale the summands before reduction so a finite mean cannot be lost to a float32 sum overflow.
if (maximum > 0.0 && areaValidity[areaValidityOffset + index] != 0u) {
  let error = relativeAreaError[relativeAreaErrorOffset + index];
  if (error > 0.0) {
    let errorParts = frexp(error);
    let maximumParts = frexp(maximum);
    scaled = ldexp(errorParts.fract / maximumParts.fract, errorParts.exp - maximumParts.exp);
  }
}
normalizedErrors[normalizedErrorsOffset + index] = scaled;
`}),...new C({id:`${t}-area-error-sum`,input:w,output:y,operation:`sum`}).getCommandNodes(e));for(let[n,r,i]of[[`area-valid`,v,x],[`valid`,u.validity,S]])s.push(...new C({id:`${t}-count-${n}`,input:r,output:i,operation:`sum`}).getCommandNodes(e));return s.push(E(e,{id:`${t}-publish-aggregate-metrics`,operation:t,bindings:[T(`areaErrorSum`,y),T(`areaErrorMax`,b),T(`areaValidCount`,x),T(`validCount`,S),T(`meanAreaError`,u.meanAreaError,`read_write`),T(`maximumAreaError`,u.maximumAreaError,`read_write`),T(`invalidCount`,u.status.invalidCount,`read_write`),T(`approximation`,u.status.approximation,`read_write`)],invocationCount:1,declarations:V,body:`
let areaCount = areaValidCount[areaValidCountOffset];
var meanError = getNaN();
var maximumError = getNaN();
if (areaCount != 0u) {
  maximumError = areaErrorMax[areaErrorMaxOffset];
  meanError = min(1.0, areaErrorSum[areaErrorSumOffset] / f32(areaCount)) * maximumError;
}
meanAreaError[meanAreaErrorOffset] = meanError;
maximumAreaError[maximumAreaErrorOffset] = maximumError;
invalidCount[invalidCountOffset] = ${r}u - validCount[validCountOffset];
approximation[approximationOffset] = 1u;
`})),s}function ve(e){return Math.ceil(e/32)}function ye(e){return e*ve(e)}function be(e,t,n,r,i,a,o,s,c){let l=[],u=n.positions.length,d=ve(u),f=p(e,`${a}-self-crossings`,`uint32`,n.featureOffsets.length-1);l.push(D(e,{id:`${a}-clear-self-crossings`,operation:t,view:f,type:`u32`,value:`0u`}));let m=p(e,`${a}-outgoing-edges`,`uint32`,u*8);l.push(F(e,{id:`${a}-assemble-segments`,operation:t,geometry:{kind:`polygons`,...n},table:m}));let h=p(e,`${a}-midpoint-x`,`float32`,u),g=p(e,`${a}-midpoint-y`,`float32`,u),y=p(e,`${a}-edge-span`,`float32`,u),b=p(e,`${a}-midpoint-x-bounds`,`float32`,2),x=p(e,`${a}-midpoint-y-bounds`,`float32`,2),S=p(e,`${a}-valid-edge-centers`,`uint32`,u),w=p(e,`${a}-maximum-edge-span`,`float32`,1),O=T(`edgeTable`,m),k=_(`edge`);l.push(E(e,{id:`${a}-edge-midpoints`,operation:t,bindings:[O,T(`invalidRegions`,r),T(`centerX`,h,`read_write`),T(`centerY`,g,`read_write`),T(`span`,y,`read_write`),T(`indexed`,S,`read_write`)],invocationCount:u,declarations:`
const SEGMENT_NONE: u32 = 0xffffffffu;
${k}
`,body:`
var midpoint = vec2f(0.0);
var edgeSpan = 0.0;
var usable = false;
if (edgeValid(index)) {
  let feature = edgeFeature(index);
  if (feature < ${n.featureOffsets.length-1}u) {
    usable = invalidRegions[invalidRegionsOffset + feature] == 0u;
  }
}
if (usable) {
  let start = edgeStart(index);
  let end = edgeEnd(index);
  let difference = abs(end - start);
  edgeSpan = max(difference.x, difference.y);
  midpoint = (start + end) * 0.5;
}
centerX[centerXOffset + index] = midpoint.x;
centerY[centerYOffset + index] = midpoint.y;
span[spanOffset + index] = edgeSpan;
indexed[indexedOffset + index] = u32(usable);
`})),l.push(...new C({id:`${a}-midpoint-x-extent`,input:h,mask:S,output:b,operation:`extent`}).getCommandNodes(e),...new C({id:`${a}-midpoint-y-extent`,input:g,mask:S,output:x,operation:`extent`}).getCommandNodes(e),...new C({id:`${a}-max-edge-span`,input:y,output:w,operation:`max`}).getCommandNodes(e));let A=p(e,`${a}-grid-positions`,`float32x2`,u),j=p(e,`${a}-grid-offsets`,`uint32`,o**2+1),M=p(e,`${a}-grid-edges`,`uint32`,u),ee=p(e,`${a}-grid-count`,`uint32`,1),te=p(e,`${a}-grid-overflow`,`uint32`,1);l.push(E(e,{id:`${a}-grid-coordinates`,operation:t,bindings:[T(`centerX`,h),T(`centerY`,g),T(`boundsX`,b),T(`boundsY`,x),T(`maximumSpan`,w),T(`indexed`,S),T(`gridPositions`,A,`read_write`)],invocationCount:u,body:`
let midpoint = vec2f(centerX[centerXOffset + index], centerY[centerYOffset + index]);
var cell = vec2f(-1.0);
if (indexed[indexedOffset + index] != 0u) {
  let low = vec2f(boundsX[boundsXOffset], boundsY[boundsYOffset]);
  let high = vec2f(boundsX[boundsXOffset + 1u], boundsY[boundsYOffset + 1u]);
  // Intersecting edges' true midpoint difference on either axis is at most maximumSpan.
  // The factor of two leaves room for float32 rounding in both midpoints and cell assignment.
  let minimumStep = max(2.0 * maximumSpan[maximumSpanOffset], 1e-12);
  let step = max(vec2f(minimumStep), (high - low) / ${o-1}.0);
  cell = clamp(floor((midpoint - low) / step), vec2f(0.0), vec2f(${o-1}.0)) + 0.5;
}
let word = gridPositionsOffset + 2u * index;
gridPositions[word] = cell.x;
gridPositions[word + 1u] = cell.y;
`})),l.push(...new N({id:`${a}-grid`,positions:A,gridSize:[o,o],bounds:[0,0,o,o],cellOffsets:j,objectIds:M,count:ee,overflow:te}).getCommandNodes(e));let I=s>0?p(e,`${a}-crossing-bits`,`uint32`,ye(u)):void 0,L=c?p(e,`${a}-edge-counts`,`uint32`,u):void 0,R=c?p(e,`${a}-edge-unresolved`,`uint32`,u):void 0;if(I&&l.push(D(e,{id:`${a}-clear-crossings`,operation:t,view:I,type:`u32`,value:`0u`})),l.push(E(e,{id:`${a}-test-neighbor-edges`,operation:t,bindings:[O,T(`gridPositions`,A),T(`cellOffsets`,j),T(`objectIds`,M),...I?[T(`bits`,I,`read_write`)]:[],...L&&R?[T(`counts`,L,`read_write`),T(`unresolved`,R,`read_write`)]:[],T(`selfCrossings`,f,`atomic`)],invocationCount:u,declarations:`${v}\n${k}\n${ue}`,body:`
let word = gridPositionsOffset + 2u * index;
let cell = vec2i(floor(vec2f(gridPositions[word], gridPositions[word + 1u])));
var count = 0u;
var unresolvedCount = 0u;
if (all(cell >= vec2i(0))) {
  let start = edgeStart(index);
  let end = edgeEnd(index);
  let low = max(cell - vec2i(1), vec2i(0));
  let high = min(cell + vec2i(1), vec2i(${o-1}));
  for (var row = low.y; row <= high.y; row++) {
    for (var column = low.x; column <= high.x; column++) {
      let neighbor = cellOffsetsOffset + u32(row) * ${o}u + u32(column);
      let first = cellOffsets[neighbor];
      let last = cellOffsets[neighbor + 1u];
      // The grid owns one entry per edge. The global edge cap bounds even a fully clustered cell.
      for (var slot = first; slot < last; slot++) {
        let right = objectIds[objectIdsOffset + slot];
        if (right <= index || edgeSuccessor(index) == right || edgeSuccessor(right) == index) { continue; }
        let feature = edgeFeature(index);
        let sameFeature = feature == edgeFeature(right);
        ${c?``:`if (!sameFeature) { continue; }`}
        let hit = classifySegments(start, end, edgeStart(right), edgeEnd(right), false);
        var kind = hit.kind;
        if (kind == KIND_TOUCH || kind == KIND_COLLINEAR_TOUCH) {
          kind = classifyContact(index, right, hit.point);
        }
        if (sameFeature && (kind == KIND_PROPER || kind == KIND_UNCERTAIN || kind == KIND_OVERLAP)) {
          atomicOr(&selfCrossings[selfCrossingsOffset + feature], 1u);
        }
        if (kind == KIND_PROPER) {
          ${I?`let address = bitsOffset + index * ${d}u + right / 32u;
          bits[address] = bits[address] | (1u << (right % 32u));`:``}
          count++;
        } else if (kind == KIND_UNCERTAIN) {
          unresolvedCount++;
        }
      }
    }
  }
}
${c?`counts[countsOffset + index] = count;
unresolved[unresolvedOffset + index] = unresolvedCount;`:``}
`})),!c||!L||!R)return{nodes:l,selfCrossings:f};let z=p(e,`${a}-all-crossings`,`uint32`,1),B=p(e,`${a}-all-unresolved`,`uint32`,1);for(let[t,n,r]of[[`crossing`,L,z],[`unresolved`,R,B]])l.push(...new C({id:`${a}-reduce-${t}-count`,input:n,output:r,operation:`sum`}).getCommandNodes(e));if(I){let n=p(e,`${a}-pair-offsets`,`uint32`,u);l.push(...new P({id:`${a}-scan-crossings`,input:L,output:n}).getCommandNodes(e)),l.push(E(e,{id:`${a}-publish-crossing-pairs`,operation:t,bindings:[T(`bits`,I),T(`counts`,L),T(`starts`,n),T(`leftRows`,c.leftRows,`read_write`),T(`rightRows`,c.rightRows,`read_write`)],invocationCount:u,body:`
var destination = starts[startsOffset + index];
let end = min(destination + counts[countsOffset + index], ${s}u);
for (var word = index / 32u; word < ${d}u && destination < end; word++) {
  var hits = bits[bitsOffset + index * ${d}u + word];
  while (hits != 0u && destination < end) {
    let bit = firstTrailingBit(hits);
    leftRows[leftRowsOffset + destination] = index;
    rightRows[rightRowsOffset + destination] = word * 32u + u32(bit);
    hits &= hits - 1u;
    destination++;
  }
}
`}))}return l.push(E(e,{id:`${a}-publish-crossing-status`,operation:t,bindings:[T(`requiredCount`,z),T(`unresolvedCount`,B),T(`incompleteCount`,i),T(`outRequired`,c.status.requiredCount,`read_write`),T(`outCount`,c.status.count,`read_write`),T(`outOverflow`,c.status.overflow,`read_write`),T(`outComplete`,c.status.complete,`read_write`),T(`outUnresolved`,c.status.unresolvedCount,`read_write`)],invocationCount:1,body:`
let required = requiredCount[requiredCountOffset];
let unresolved = unresolvedCount[unresolvedCountOffset] + incompleteCount[incompleteCountOffset];
let written = min(required, ${s}u);
outRequired[outRequiredOffset] = required;
outCount[outCountOffset] = written;
outOverflow[outOverflowOffset] = u32(required > written);
outUnresolved[outUnresolvedOffset] = unresolved;
outComplete[outCompleteOffset] = u32(required == written && unresolved == 0u);
`})),{nodes:l,selfCrossings:f}}var xe=`
struct GradientPart { fraction: f32, exponent: i32 }

fn gradientPart(word: u32) -> GradientPart {
  let magnitude = word & 0x7fffffffu;
  if (magnitude == 0u) { return GradientPart(0.0, -512); }
  let exponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let bitCount = i32(32u - countLeadingZeros(significand));
  let sign = select(1.0, -1.0, (word >> 31u) != 0u);
  return GradientPart(sign * ldexp(f32(significand), -bitCount), i32(max(exponent, 1u)) - 150 + bitCount);
}

fn scaledPart(component: GradientPart, exponentShift: i32) -> f32 {
  // Keep the normal scaled components, including terms that only affect the small axis gap.
  if (exponentShift < -125 || component.fraction == 0.0) { return 0.0; }
  return ldexp(component.fraction, exponentShift);
}

fn gradientNorm(pair: vec2f) -> f32 {
  let scale = max(abs(pair.x), abs(pair.y));
  if (scale == 0.0) { return 0.0; }
  return scale * length(pair / scale);
}
`;function Se(e,t,n,r){let i=n.length,a=p(e,`${t}-tissot-log-ratios`,`float32`,i),o=p(e,`${t}-tissot-angular-errors`,`float32`,i),s=p(e,`${t}-tissot-validity`,`uint32`,i),c=p(e,`${t}-tissot-valid-count`,`uint32`,1),l=[E(e,{id:`${t}-tissot-samples`,operation:t,bindings:[{name:`gradients`,view:n,type:`u32`,access:`read`},T(`logRatios`,a,`read_write`),T(`angularErrors`,o,`read_write`),T(`validity`,s,`read_write`)],invocationCount:i,declarations:`${V}
${k}
${A}
${b}
${xe}`,body:`
let word = gradientsOffset + 4u * index;
let matrix = vec4u(gradients[word], gradients[word + 1u], gradients[word + 2u], gradients[word + 3u]);
var logRatio = 0.0;
var angularError = 0.0;
var valid = 0u;
if (all((matrix & vec4u(0x7fffffffu)) < vec4u(0x7f800000u))) {
  let topLeft = gradientPart(matrix.x);
  let topRight = gradientPart(matrix.y);
  let bottomLeft = gradientPart(matrix.z);
  let bottomRight = gradientPart(matrix.w);
  let matrixExponent = max(max(topLeft.exponent, topRight.exponent), max(bottomLeft.exponent, bottomRight.exponent));
  let first = vec2f(scaledPart(topLeft, topLeft.exponent - matrixExponent), scaledPart(bottomLeft, bottomLeft.exponent - matrixExponent));
  let second = vec2f(scaledPart(topRight, topRight.exponent - matrixExponent), scaledPart(bottomRight, bottomRight.exponent - matrixExponent));
  let firstNorm = dot(first, first);
  let secondNorm = dot(second, second);
  let correlation = dot(first, second);
  let majorSquared = 0.5 * (firstNorm + secondNorm +
    length(vec2f(firstNorm - secondNorm, 2.0 * correlation)));

  // Scale determinant terms independently of the major axis so small nonzero axes survive.
  let positiveExponent = select(-1024, topLeft.exponent + bottomRight.exponent,
    topLeft.fraction != 0.0 && bottomRight.fraction != 0.0);
  let negativeExponent = select(-1024, bottomLeft.exponent + topRight.exponent,
    bottomLeft.fraction != 0.0 && topRight.fraction != 0.0);
  let productExponent = max(positiveExponent, negativeExponent);
  let firstFactor = vec2f(scaledPart(topLeft, positiveExponent - productExponent),
    scaledPart(bottomLeft, negativeExponent - productExponent));
  let secondFactor = vec2f(topRight.fraction, bottomRight.fraction);
  let positive = firstFactor.x * secondFactor.y;
  let negative = firstFactor.y * secondFactor.x;
  var determinant = positive - negative;
  if (abs(determinant) <= 3.0e-7 * (abs(positive) + abs(negative))) {
    determinant = orientExactDeterminant(vec2f(0.0), firstFactor, secondFactor);
  }
  if (majorSquared > 0.0 && isFiniteValue(determinant) && determinant != 0.0) {
    // For a 2x2 matrix, these two norms are the singular-value sum and difference.
    // A reflection exchanges their roles. Form the small difference before any rounding
    // against the major axis and use the determinant route for highly unequal axes.
    let orientation = sign(determinant);
    let axisSum = gradientNorm(first + orientation * vec2f(second.y, -second.x));
    let axisDifference = gradientNorm(first - orientation * vec2f(second.y, -second.x));
    let anisotropy = axisDifference / axisSum;
    if (anisotropy <= 0.03125) {
      let square = anisotropy * anisotropy;
      // 2 atanh(q) and 2 asin(q), with relative truncation error below 2e-7 here.
      logRatio = 2.0 * anisotropy * (1.0 + square / 3.0);
      angularError = 2.0 * anisotropy * (1.0 + square / 6.0);
    } else {
      let logRatioBaseTwo = max(0.0, log2(majorSquared) - log2(abs(determinant)) +
        f32(2 * matrixExponent - productExponent));
      let reciprocalRatio = exp2(-logRatioBaseTwo);
      logRatio = logRatioBaseTwo * 0.6931471805599453;
      angularError = 2.0 * guardedAtan2(1.0 - reciprocalRatio, 2.0 * sqrt(reciprocalRatio));
    }
    valid = 1u;
  }
}
logRatios[logRatiosOffset + index] = logRatio;
angularErrors[angularErrorsOffset + index] = angularError;
validity[validityOffset + index] = valid;
`}),...new C({id:`${t}-tissot-count`,input:s,output:c,operation:`sum`}).getCommandNodes(e)];for(let[i,s,u,d]of[[`log-ratio`,a,r.meanLogAxisRatio,r.maximumLogAxisRatio],[`angular-error`,o,r.meanAngularDistortion,r.maximumAngularDistortion]]){let a=p(e,`${t}-tissot-${i}-sum-value`,`float32`,1),o=p(e,`${t}-tissot-${i}-max-value`,`float32`,1);for(let[n,r]of[[`sum`,a],[`max`,o]])l.push(...new C({id:`${t}-tissot-${i}-${n}`,input:s,output:r,operation:n}).getCommandNodes(e));let f=i===`log-ratio`;l.push(E(e,{id:`${t}-tissot-publish-${i}`,operation:t,bindings:[T(`sumValues`,a),T(`largest`,o),T(`validCount`,c),T(`mean`,u,`read_write`),T(`maximum`,d,`read_write`),...f?[T(`outValidCount`,r.validCount,`read_write`),T(`outUnresolved`,r.unresolvedCount,`read_write`),T(`outComplete`,r.complete,`read_write`)]:[]],invocationCount:1,declarations:V,body:`
let count = validCount[validCountOffset];
var average = getNaN();
var maxValue = getNaN();
if (count != 0u) {
  average = sumValues[sumValuesOffset] / f32(count);
  maxValue = largest[largestOffset];
}
mean[meanOffset] = average;
maximum[maximumOffset] = maxValue;
${f?`outValidCount[outValidCountOffset] = count;
outUnresolved[outUnresolvedOffset] = ${n.length}u - count;
outComplete[outCompleteOffset] = u32(count == ${n.length}u);`:``}
`}))}return l}function Ce(e,t,n,r,i,a,o,s,c){if(a===0)return[E(e,{id:`${t}-paper-unavailable`,operation:t,bindings:[T(`shape`,c.totalShapeError,`read_write`),T(`position`,c.relativePositionError,`read_write`),T(`shapeCount`,c.shapeValidCount,`read_write`),T(`pairCount`,c.positionPairCount,`read_write`)],invocationCount:1,declarations:V,body:`
shape[shapeOffset] = getNaN();
position[positionOffset] = getNaN();
shapeCount[shapeCountOffset] = 0u;
pairCount[pairCountOffset] = 0u;
`})];let l=[],u=G(e,l,t,`before`,n.before,r,`polygon`),d=G(e,l,t,`after`,n.after,i,`polygon`),f=n.before.featureOffsets.length,m=p(e,`${t}-paper-offset-mismatches`,`uint32`,f),h=p(e,`${t}-paper-correspondence-mismatch`,`uint32`,1);l.push(E(e,{id:`${t}-paper-compare-feature-offsets`,operation:t,bindings:[T(`beforeFeatures`,n.before.featureOffsets),T(`afterFeatures`,n.after.featureOffsets),T(`mismatches`,m,`read_write`)],invocationCount:f,body:`
mismatches[mismatchesOffset + index] = u32(
  beforeFeatures[beforeFeaturesOffset + index] != afterFeatures[afterFeaturesOffset + index]
);
`}),...new C({id:`${t}-paper-reduce-feature-offset-mismatches`,input:m,output:h,operation:`max`}).getCommandNodes(e));let{shapeCounts:g,samples:_}=ge(e,l,t,n,u,d,o,`polygon`),v=2*s+1,y=v**2,x=a*y,S=p(e,`${t}-paper-overlap-rows`,`uint32`,x*o),D=p(e,`${t}-paper-shift-offsets`,`uint32`,x+1),k=p(e,`${t}-paper-polygon-offsets`,`uint32`,a+1),A=p(e,`${t}-paper-shift-overlap`,`uint32`,x),j=p(e,`${t}-paper-best-overlap`,`uint32`,a);l.push(E(e,{id:`${t}-paper-shifted-overlap`,operation:t,bindings:[T(`samples`,_),T(`partials`,S,`read_write`)],invocationCount:x*o,body:`
let polygon = index / ${y*o}u;
let shift = (index / ${o}u) % ${y}u;
let row = i32(index % ${o}u);
let shiftX = i32(shift % ${v}u) - ${s};
let shiftY = i32(shift / ${v}u) - ${s};
let otherRow = row - shiftY;
let base = samplesOffset + polygon * ${o**2}u;
var overlap = 0u;
if (otherRow >= 0 && otherRow < ${o}) {
  let begin = max(0, shiftX);
  let end = min(${o}, ${o} + shiftX);
  for (var column = begin; column < end; column++) {
    let source = samples[base + u32(row * ${o} + column)] & 1u;
    let moved = (samples[base + u32(otherRow * ${o} + column - shiftX)] >> 1u) & 1u;
    overlap += source & moved;
  }
}
partials[partialsOffset + index] = overlap;
`}),E(e,{id:`${t}-paper-overlap-offsets`,operation:t,bindings:[T(`shiftOffsets`,D,`read_write`),T(`polygonOffsets`,k,`read_write`)],invocationCount:x+1,body:`
shiftOffsets[shiftOffsetsOffset + index] = index * ${o}u;
if (index <= ${a}u) { polygonOffsets[polygonOffsetsOffset + index] = index * ${y}u; }
`}),...new w({id:`${t}-paper-sum-overlap`,input:S,segmentOffsets:D,output:A,operation:`sum`}).getCommandNodes(e),...new w({id:`${t}-paper-max-overlap`,input:A,segmentOffsets:k,output:j,operation:`max`}).getCommandNodes(e));let M=p(e,`${t}-paper-shape-scores`,`float32`,a),N=p(e,`${t}-paper-shape-validity`,`uint32`,a);l.push(E(e,{id:`${t}-paper-shape-scores`,operation:t,bindings:[T(`counts`,g),T(`bestOverlap`,j),T(`scores`,M,`read_write`),T(`validity`,N,`read_write`)],invocationCount:a,body:`
let denominator = counts[countsOffset + index] >> 16u;
var score = 0.0;
if (denominator != 0u) {
  score = f32(denominator - 2u * bestOverlap[bestOverlapOffset + index]) / f32(denominator);
}
scores[scoresOffset + index] = score;
validity[validityOffset + index] = u32(denominator != 0u);
`}));let P=p(e,`${t}-paper-position-scores`,`float32`,a),F=p(e,`${t}-paper-position-counts`,`uint32`,a);l.push(E(e,{id:`${t}-paper-position-pairs`,operation:t,bindings:[T(`beforeMoments`,u),T(`afterMoments`,d),T(`scores`,P,`read_write`),T(`counts`,F,`read_write`)],invocationCount:a,declarations:`${V}
${b}
fn validArea(area: f32) -> bool {
  return isFiniteValue(area) && area >= ${O(z)};
}
fn storedOffset(words: vec4f, other: vec4f) -> vec2f {
  return (words.xy - other.xy) + (words.zw - other.zw);
}
fn beforeCenter(base: u32) -> vec4f {
  return vec4f(beforeMoments[base + 1u], beforeMoments[base + 2u], beforeMoments[base + 3u], beforeMoments[base + 4u]);
}
fn afterCenter(base: u32) -> vec4f {
  return vec4f(afterMoments[base + 1u], afterMoments[base + 2u], afterMoments[base + 3u], afterMoments[base + 4u]);
}`,body:`
let beforeLeft = beforeMomentsOffset + index * 9u;
let afterLeft = afterMomentsOffset + index * 9u;
var sum = 0.0;
var count = 0u;
if (validArea(beforeMoments[beforeLeft]) && validArea(afterMoments[afterLeft]) &&
    isFiniteValue(beforeMoments[beforeLeft + 3u]) && isFiniteValue(afterMoments[afterLeft + 3u])) {
  for (var right = index + 1u; right < ${a}u; right++) {
    let beforeRight = beforeMomentsOffset + right * 9u;
    let afterRight = afterMomentsOffset + right * 9u;
    if (!validArea(beforeMoments[beforeRight]) || !validArea(afterMoments[afterRight]) ||
        !isFiniteValue(beforeMoments[beforeRight + 3u]) || !isFiniteValue(afterMoments[afterRight + 3u])) { continue; }
    let source = storedOffset(beforeCenter(beforeLeft), beforeCenter(beforeRight));
    let moved = storedOffset(afterCenter(afterLeft), afterCenter(afterRight));
    let sourceScale = max(abs(source.x), abs(source.y));
    let movedScale = max(abs(moved.x), abs(moved.y));
    if (sourceScale > 0.0 && movedScale > 0.0) {
      let first = source / sourceScale;
      let second = moved / movedScale;
      sum += guardedAtan2(abs(cross2(first, second)), dot(first, second)) / 3.141592653589793;
      count++;
    }
  }
}
scores[scoresOffset + index] = sum;
counts[countsOffset + index] = count;
`}));for(let[n,r,i,a,o]of[[`shape`,M,N,c.totalShapeError,c.shapeValidCount],[`position`,P,F,c.relativePositionError,c.positionPairCount]]){let s=p(e,`${t}-paper-${n}-sum`,`float32`,1),c=p(e,`${t}-paper-${n}-count`,`uint32`,1);l.push(...new C({id:`${t}-paper-sum-${n}`,input:r,output:s,operation:`sum`}).getCommandNodes(e),...new C({id:`${t}-paper-count-${n}`,input:i,output:c,operation:`sum`}).getCommandNodes(e),E(e,{id:`${t}-paper-publish-${n}`,operation:t,bindings:[T(`sum`,s),T(`used`,c),T(`mismatch`,h),T(`destination`,a,`read_write`),T(`count`,o,`read_write`)],invocationCount:1,declarations:V,body:`
let entries = select(0u, used[usedOffset], mismatch[mismatchOffset] == 0u);
var score = getNaN();
if (entries != 0u) { score = sum[sumOffset]${n===`position`?` / f32(entries)`:``}; }
destination[destinationOffset] = score;
count[countOffset] = entries;
`}))}return l}var we=44,Te=24,K=[`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`],Ee=[`relativeAreaError`,`meanAreaError`,`maximumAreaError`,`shapeError`,`positionError`,`validity`,`crossings`,`tissot`,`paper`,`status`],q=[`invalidCount`,`approximation`],De=[`count`,`requiredCount`,`overflow`,`complete`,`unresolvedCount`],Oe=[`meanLogAxisRatio`,`maximumLogAxisRatio`,`meanAngularDistortion`,`maximumAngularDistortion`,`validCount`,`unresolvedCount`,`complete`],ke=[`totalShapeError`,`relativePositionError`,`shapeValidCount`,`positionPairCount`];function J(t,n,r){e(t,typeof r==`object`&&!!r,`${n} must be an object`)}function Y(t,n,i,a,s){e(t,!!i,`${n} must be a packed ${a} view with ${s} rows`),o(i,[a],`${t} ${n}`),r(t,n,i,s)}var Ae=class{id;spatialContext;regionCount;shapeGridSize;topologyGridSize;maximumCrossingPairs;maximumShapeShiftCells;estimatedCommandNodeCount;props;inputs;outputs;paperPolygonCount;constructor(t){J(L,`props`,t);let n=h(t,[`id`,`spatialContext`,`before`,`after`,`values`,`parameters`,`shapeGridSize`,`topologyGridSize`,`maximumShapeShiftCells`,`maximumCrossingPairs`,`deformationGradients`,`output`]),l=n.id??`cartogram-quality-report`;this.id=l,this.spatialContext=u(l,n.spatialContext&&f(n.spatialContext),d),J(l,`before`,n.before),J(l,`after`,n.after),J(l,`output`,n.output);let p=h(n.before,K),g=h(n.after,K),_=h(n.output,Ee);J(l,`output.crossings`,_.crossings);let v=h(_.crossings,[`leftRows`,`rightRows`,`status`]);J(l,`output.status`,_.status),J(l,`output.crossings.status`,v.status),m(l,_.status,q),m(l,v.status,De,`output.crossings.status`);let b={..._,crossings:{...v,status:h(v.status,De)},status:h(_.status,q),tissot:_.tissot&&h(_.tissot,Oe),paper:_.paper&&h(_.paper,ke)},x={...n,before:p,after:g,output:b};this.props=x;for(let[e,t]of[[`before`,p],[`after`,g]])for(let n of K)o(t[n],[n===`positions`?`float32x2`:`uint32`],`${l} ${e}.${n}`);o(v.leftRows,[`uint32`],`${l} output.crossings.leftRows`),this.regionCount=p.featureOffsets.length-1,a(l,`before.featureOffsets region count`,this.regionCount,1,256);for(let[e,t]of[[`before`,p],[`after`,g]])a(l,`${e}.positions rows`,t.positions.length,3,ne),a(l,`${e}.polygonOffsets rows`,t.polygonOffsets.length,2,t.positions.length+1),a(l,`${e}.ringOffsets rows`,t.ringOffsets.length,2,t.positions.length+1),r(l,`${e}.featureOffsets`,t.featureOffsets,this.regionCount+1);this.shapeGridSize=n.shapeGridSize??32,this.topologyGridSize=n.topologyGridSize??32,this.maximumCrossingPairs=n.maximumCrossingPairs??v.leftRows.length,a(l,`shapeGridSize`,this.shapeGridSize,2,128),a(l,`topologyGridSize`,this.topologyGridSize,2,128),a(l,`maximumCrossingPairs`,this.maximumCrossingPairs,0,ae),i(l,`shapeGridSize squared times total before and after positions rows`,this.shapeGridSize**2*(p.positions.length+g.positions.length),ie),e(l,!!b.paper||n.maximumShapeShiftCells===void 0,`maximumShapeShiftCells requires output.paper`),this.maximumShapeShiftCells=b.paper?n.maximumShapeShiftCells??Math.min(8,this.shapeGridSize-1):0;let S=p.polygonOffsets.length-1,C=g.polygonOffsets.length-1;if(this.paperPolygonCount=b.paper&&S===C&&3*S<=Math.min(p.positions.length,g.positions.length)?S:0,b.paper){a(l,`maximumShapeShiftCells`,this.maximumShapeShiftCells,0,Math.min(32,this.shapeGridSize-1)),i(l,`output.paper translation sample count`,this.paperPolygonCount*this.shapeGridSize**2*(2*this.maximumShapeShiftCells+1)**2,se);for(let e of ke)Y(l,`output.paper.${e}`,b.paper[e],e===`shapeValidCount`||e===`positionPairCount`?`uint32`:`float32`,1)}this.estimatedCommandNodeCount=168+(b.tissot?Te:0)+(b.paper?we:0),s(l,this.estimatedCommandNodeCount),Y(l,`values`,x.values,`float32`,this.regionCount),Y(l,`parameters`,x.parameters,`float32`,1);for(let e of[`relativeAreaError`,`shapeError`,`positionError`,`meanAreaError`,`maximumAreaError`])Y(l,`output.${e}`,b[e],`float32`,e===`meanAreaError`||e===`maximumAreaError`?1:this.regionCount);Y(l,`output.validity`,b.validity,`uint32`,this.regionCount),Y(l,`output.crossings.leftRows`,v.leftRows,`uint32`,this.maximumCrossingPairs),Y(l,`output.crossings.rightRows`,v.rightRows,`uint32`,this.maximumCrossingPairs);for(let e of q)Y(l,`output.status.${e}`,b.status[e],`uint32`,1);for(let e of De)Y(l,`output.crossings.status.${e}`,b.crossings.status[e],`uint32`,1);if(e(l,!!x.deformationGradients==!!b.tissot,`deformationGradients and output.tissot must be supplied together`),x.deformationGradients&&b.tissot){a(l,`deformationGradients rows`,x.deformationGradients.length,1,oe),Y(l,`deformationGradients`,x.deformationGradients,`float32x4`,x.deformationGradients.length);for(let e of Oe)Y(l,`output.tissot.${e}`,b.tissot[e],e===`validCount`||e===`unresolvedCount`||e===`complete`?`uint32`:`float32`,1)}this.inputs={"before.positions":p.positions,"before.featureOffsets":p.featureOffsets,"before.polygonOffsets":p.polygonOffsets,"before.ringOffsets":p.ringOffsets,"after.positions":g.positions,"after.featureOffsets":g.featureOffsets,"after.polygonOffsets":g.polygonOffsets,"after.ringOffsets":g.ringOffsets,values:x.values,parameters:x.parameters,deformationGradients:x.deformationGradients},this.outputs={relativeAreaError:b.relativeAreaError,shapeError:b.shapeError,positionError:b.positionError,meanAreaError:b.meanAreaError,maximumAreaError:b.maximumAreaError,validity:b.validity,"crossings.leftRows":v.leftRows,"crossings.rightRows":v.rightRows,...Object.fromEntries(Object.entries(b.status).map(([e,t])=>[`status.${e}`,t])),...Object.fromEntries(Object.entries(b.crossings.status).map(([e,t])=>[`crossings.status.${e}`,t])),...Object.fromEntries(Object.entries(b.paper??{}).map(([e,t])=>[`paper.${e}`,t])),...Object.fromEntries(Object.entries(b.tissot??{}).map(([e,t])=>[`tissot.${e}`,t]))},c(l,this.outputs,this.inputs),y(l,this.outputs,[[b.relativeAreaError,b.validity],[b.shapeError,b.positionError],[b.meanAreaError,b.maximumAreaError,b.status.invalidCount,b.status.approximation],[v.leftRows,v.rightRows],Object.values(b.crossings.status),Object.values(b.tissot??{}),Object.values(b.paper??{})])}getCommandNodes(e){let{id:r,props:i,regionCount:a,shapeGridSize:o,topologyGridSize:s,paperPolygonCount:c}=this,l=[...Object.values(this.inputs),...Object.values(this.outputs)];n(r,e,l),g(e,r,{...this.inputs,...this.outputs});for(let[n,l]of[[`after.positions crossing bitset`,this.maximumCrossingPairs>0?ye(i.after.positions.length)*4:0],[`topologyGridSize index offsets`,(s**2+1)*4],[`shapeGridSize raster samples`,a*o**2*4],[`region moments`,a*9*4],[`segment tables`,Math.max(i.before.positions.length,i.after.positions.length)*8*4],[`output.paper overlap rows`,c*o*(2*this.maximumShapeShiftCells+1)**2*4],[`output.paper raster samples`,c*o**2*4],[`output.paper polygon moments`,c*9*4],[`geometry validation`,Math.max(i.before.positions.length+1,i.after.positions.length+1,a+1)*4],[`deformationGradients reduction scratch`,(i.deformationGradients?.length??0)*4]])t(e.device,r,n,l,`reduce the input or grid size`);let u=de(e,r,`${r}-before`,i.before),d=de(e,r,`${r}-after`,i.after),f=be(e,r,i.before,u.invalidRegions,u.incompleteCount,`${r}-before`,s,0),p=be(e,r,i.after,d.invalidRegions,d.incompleteCount,r,s,this.maximumCrossingPairs,i.output.crossings),m={...u,selfCrossings:f.selfCrossings},h={...d,selfCrossings:p.selfCrossings},_=_e(e,r,i,a,o,m,h);return[...u.nodes,...d.nodes,...f.nodes,...p.nodes,..._,...i.deformationGradients&&i.output.tissot?Se(e,r,i.deformationGradients,i.output.tissot):[],...i.output.paper?Ce(e,r,i,m,h,c,o,this.maximumShapeShiftCells,i.output.paper):[]]}},X=2,je=4,Z=8,Q=[.72,.48],Me=`Drag to move. Fill shows area error, dots show shift, red marks crossings.`,Ne=.105,Pe=.13;function $(e,t,n,r){return[e-n,t-r,e+n,t-r,e+n,t+r,e-n,t+r]}var Fe=ee({parameters:te,caption:Me,createInputs({world:e}){let{width:t}=e,n=Float32Array.of(.3*t,.56,Q[0]*t,1-Q[1]);return{before:Float32Array.of(...$(.27*t,.53,.13*t,.15),...$(.73*t,.45,.13*t,.15)),after:Float32Array.of(...$(n[0],n[1],.15*t,.18),...$(n[2],n[3],Ne*t,Pe)),centers:n,width:t}},build(e,t){let n=e.upload(`original-positions`,`float32x2`,t.before),r=e.upload(`moved-positions`,`float32x2`,t.after),i=e.upload(`moved-centers`,`float32x2`,t.centers),a=e.upload(`triangle-owners`,`uint32`,Uint32Array.of(0,0,1,1)),o=e.upload(`triangles`,`uint32x3`,Uint32Array.of(0,1,2,0,2,3,4,5,6,4,6,7)),s=e.upload(`outlines`,`uint32x2`,Uint32Array.of(0,1,1,2,2,3,3,0,4,5,5,6,6,7,7,4)),c=(t,n)=>({positions:t.view,featureOffsets:e.upload(`${n}-features`,`uint32`,Uint32Array.of(0,1,2)).view,polygonOffsets:e.upload(`${n}-polygons`,`uint32`,Uint32Array.of(0,1,2)).view,ringOffsets:e.upload(`${n}-rings`,`uint32`,Uint32Array.of(0,4,8)).view}),l=e.allocate(`target-weights`,`float32`,X),u=e.allocate(`quality-controls`,`float32`,1),d=e.allocate(`area-error`,`float32`,X),f=e.allocate(`position-error`,`float32`,X),p=e.allocate(`shape-error`,`float32`,X),m=e.allocate(`left-crossing-rows`,`uint32`,Z),h=e.allocate(`right-crossing-rows`,`uint32`,Z),g=e.allocate(`crossing-count`,`uint32`,1),_=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new Ae({before:c(n,`original`),after:c(r,`moved`),values:l.view,parameters:u.view,shapeGridSize:16,topologyGridSize:8,maximumCrossingPairs:Z,output:{relativeAreaError:d.view,positionError:f.view,shapeError:p.view,validity:e.allocate(`validity`,`uint32`,X).view,meanAreaError:e.allocate(`mean-area-error`,`float32`,1).view,maximumAreaError:e.allocate(`maximum-area-error`,`float32`,1).view,status:{invalidCount:_(`invalid-count`),approximation:_(`approximation`)},crossings:{leftRows:m.view,rightRows:h.view,status:{count:g.view,requiredCount:_(`required-crossing-count`),overflow:_(`crossing-overflow`),complete:_(`crossing-complete`),unresolvedCount:_(`unresolved-crossing-count`)}}}}));let v=e.allocate(`left-crossing-edges`,`float32x4`,Z),y=e.allocate(`right-crossing-edges`,`float32x4`,Z);return I(e,{id:`draw-cartogram-crossing-edges`,invocationCount:Z,bindings:[{name:`positions`,buffer:r,access:`read`},{name:`count`,buffer:g,access:`read`},{name:`leftRows`,buffer:m,access:`read`},{name:`rightRows`,buffer:h,access:`read`},{name:`leftEdges`,buffer:v,access:`read_write`},{name:`rightEdges`,buffer:y,access:`read_write`}],declarations:`
fn edgeAt(row: u32) -> vec4f {
  let ringSize = ${je}u;
  let ringStart = (row / ringSize) * ringSize;
  let next = ringStart + (row + 1u) % ringSize;
  return vec4f(positions[positionsOffset + row], positions[positionsOffset + next]);
}`,body:`
  if (index < count[countOffset]) {
    leftEdges[leftEdgesOffset + index] = edgeAt(leftRows[leftRowsOffset + index]);
    rightEdges[rightEdgesOffset + index] = edgeAt(rightRows[rightRowsOffset + index]);
  }`}),{outputs:{before:n,after:r,owners:a,triangles:o,outlines:s,area:d,position:f,centers:i,shape:p,count:g,leftEdges:v,rightEdges:y},update:({values:e,positionScale:n})=>{l.write(Float32Array.of(e,1)),u.write(ce(n)),r.write(t.after),i.write(t.centers)}}},interaction:{kind:`drag`,hint:`move right region`,rest:Q,resolve(e,{inputs:t,outputs:n,peek:r}){let i=Math.fround(Math.min(.89,Math.max(.11,e.unitX))*t.width),a=Math.fround(Math.min(.86,Math.max(.14,1-e.unitY))),o=i!==t.centers[2]||a!==t.centers[3];o&&(t.after.set($(i,a,Ne*t.width,Pe),8),t.centers.set([i,a],2));let s=r(n.count)?.[0],c=r(n.shape)?.[1];return{rerun:o,glyphs:[{shape:`ring`,at:[i,a],radius:.026}],readout:s===void 0?`Measuring regions`:`Crossings ${s}${Number.isFinite(c)?` · shape ${c?.toFixed(2)}`:``}`}}},draw:({outputs:e})=>[{layer:`segments`,context:!0,nodes:e.before,edges:e.outlines,radius:2},{layer:`polygons`,positions:e.after,indices:e.triangles,owners:e.owners,values:e.area,triangleCount:4,range:[0,.85],alpha:.72},{layer:`segments`,nodes:e.after,edges:e.outlines,radius:1.2},{layer:`dots`,positions:e.centers,values:e.position,count:X,range:[0,1.5],radius:7},{layer:`lines`,segments:e.leftEdges,count:e.count,color:[.96,.22,.14,1],radius:3},{layer:`lines`,segments:e.rightEdges,count:e.count,color:[.96,.22,.14,1],radius:3}]});export{Fe as default};