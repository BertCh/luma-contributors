import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,o as n,s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b as i}from"./spatial-context-DmS4L1rK.js";import{d as a,n as o,r as s}from"./construction-snapshot-DoJVhTks.js";import{a as c,i as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as u,D as d,M as f,N as p,O as m,_ as h,j as g,v as _,w as v}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as y}from"./exact-planar-squared-distance-wgsl-B6XHGgBv.js";import{t as b}from"./gpu-reduction-3lRYdrui.js";import{t as x}from"./gpu-sort-DJW-ayr2.js";import{c as S,i as C,p as w}from"./wgsl-common-BKrfDSni.js";import{t as T}from"./scaled-quotient-wgsl-UDyhQag6.js";import{n as E}from"./uint64-wgsl-j3I60ZlC.js";import{n as D}from"./define-run-CmSjKmXo.js";import{M as O,N as k}from"./pointer-overlay-BrluZLp7.js";import{ph as A}from"./entry-preview-BpX85BBF.js";var j=1073741823,M=2147483647,N=1024,P=32768,F=1024,I=2**24,L=2**61,ee=`
fn getRadiusWord() -> u32 {
  let radiusBits = parameters[parametersOffset];
  if ((radiusBits & LOW_BITS) == 0u) { return 0u; }
  if (radiusBits == 0x7f800000u) { return radiusBits; }
  if (radiusBits < bitcast<u32>(f32(${(2**-62).toExponential()})) ||
      radiusBits > bitcast<u32>(f32(${(2**63).toExponential()}))) { return NONE; }
  return radiusBits;
}`,R=[`complete`,`converged`,`iterationCount`,`iterationLimitReached`,`candidateOverflow`,`inputIncomplete`];function te(e){return Math.ceil(Math.log2(Math.max(1,e)))}function z(e,t){return Math.min(t,Math.max(1,e-1))}function B(e){return 15+e*(e+1)/2}var ne=`
const RADIUS_WORD: u32 = 4u;
`,V=`
fn readPositionWords(row: u32) -> vec3u {
  let start = positionsOffset + 3u * row;
  return vec3u(positions[start], positions[start + 1u], positions[start + 2u]);
}`,re=`
fn isUsablePosition(positionWords: vec3u) -> bool {
  let magnitude = positionWords & vec3u(LOW_BITS);
  let maximum = bitcast<u32>(f32(${L.toExponential()}));
  return all(magnitude <= vec3u(maximum));
}`,ie=`
fn readEdgeEndpoints(slot: u32) -> vec2u {
  return vec2u(slot / POINT_COUNT, slot % POINT_COUNT);
}`,ae=`
${y}

fn getSquaredDistance3D(first: vec3u, second: vec3u) -> ForestSquaredDistance {
  // In units of 2^-300, the sum is below 2^426 and fits the shared 448-bit accumulator.
  var squared: ForestSquaredDistance;
  addForestSquaredAxis(&squared, first.x, second.x);
  addForestSquaredAxis(&squared, first.y, second.y);
  addForestSquaredAxis(&squared, first.z, second.z);
  return squared;
}

fn getRoundedDistanceKey(squared: ptr<function, ForestSquaredDistance>) -> u32 {
  var highestWord = 13u;
  while ((*squared)[highestWord] == 0u) {
    if (highestWord == 0u) { return 0u; }
    highestWord--;
  }
  let highestBit = 32u * highestWord + firstLeadingBit((*squared)[highestWord]);
  // Bit 174 is the smallest normal float32 value in units of 2^-300. Subnormals
  // share its spacing (2^-149, bit 151); normals keep the leading bit and 23 more.
  let exponentBit = max(174u, highestBit);
  let discarded = exponentBit - 23u;
  let firstKeptWord = discarded / 32u;
  let shift = discarded % 32u;
  var significand = (*squared)[firstKeptWord] >> shift;
  if (shift != 0u) {
    significand |= (*squared)[firstKeptWord + 1u] << (32u - shift);
  }
  let halfwayWord = (discarded - 1u) / 32u;
  let halfwayMask = 1u << ((discarded - 1u) % 32u);
  if (((*squared)[halfwayWord] & halfwayMask) != 0u) {
    var sticky = ((*squared)[halfwayWord] & (halfwayMask - 1u)) != 0u;
    for (var word = 0u; word < halfwayWord && !sticky; word++) {
      sticky = (*squared)[word] != 0u;
    }
    significand += u32(sticky || (significand & 1u) != 0u);
  }
  // Addition folds the implicit leading bit and any rounding carry into the exponent.
  return ((exponentBit - 174u) << 23u) + significand;
}
`;function oe(e=``){return`
edgeWords[edgeWordsOffset + index] = NONE;
${e}
let endpoints = readEdgeEndpoints(index);
if (endpoints.x >= endpoints.y) { return; }
let radiusWord = state[stateOffset + RADIUS_WORD];
if (radiusWord == NONE) { return; }
if (all(readAxis(endpoints.x) == vec3f(0.0)) || all(readAxis(endpoints.y) == vec3f(0.0))) { return; }
var squared = getSquaredDistance3D(readPositionWords(endpoints.x), readPositionWords(endpoints.y));
if (radiusWord != 0x7f800000u) {
  var squaredRadius: ForestSquaredDistance;
  addForestSquaredAxis(&squaredRadius, radiusWord, 0u);
  if (compareForestSquaredDistances(&squared, &squaredRadius) > 0i) { return; }
}
let distanceKey = getRoundedDistanceKey(&squared);
let flip = isNormalInputDotNegative(readNormalWords(endpoints.x), readNormalWords(endpoints.y));
edgeWords[edgeWordsOffset + index] = distanceKey | select(0u, FLIP, flip);`}function se(e){return`
const INDEX_CAPACITY: u32 = ${e}u;
const INDEX_AXIS: u32 = 5u;
const INDEX_CANDIDATE_OVERFLOW: u32 = 6u;
`}var H=`
fn getOrientationAxisWord(key: u32) -> u32 {
  return select(~key, key ^ FLIP, (key & FLIP) != 0u);
}
`,U=`
let sourceRow = sortedRows[sortedRowsOffset + index];
indexRows[indexRowsOffset + POINT_COUNT + sourceRow] = index;
let first = index + 1u;
indexRows[indexRowsOffset + index] = first;
let radiusWord = atomicLoad(&state[stateOffset + RADIUS_WORD]);
if (radiusWord == NONE || sortedKeys[sortedKeysOffset + index] == NONE) { return; }
let axis = atomicLoad(&state[stateOffset + INDEX_AXIS]);
let coordinate = readPositionWords(sourceRow)[axis];
var squaredRadius: ForestSquaredDistance;
if (radiusWord != 0x7f800000u) {
  addForestSquaredAxis(&squaredRadius, radiusWord, 0u);
}
// Look one row past capacity. All later valid keys are at least as far along this axis.
// Squared axis separation is a lower bound for squared XYZ separation, including at zero.
var lower = first;
var upper = min(POINT_COUNT, first + INDEX_CAPACITY + 1u);
while (lower < upper) {
  let middle = lower + (upper - lower) / 2u;
  let key = sortedKeys[sortedKeysOffset + middle];
  var within = key != NONE;
  if (within && radiusWord != 0x7f800000u) {
    var squared: ForestSquaredDistance;
    addForestSquaredAxis(&squared, coordinate, getOrientationAxisWord(key));
    within = compareForestSquaredDistances(&squared, &squaredRadius) <= 0i;
  }
  if (within) { lower = middle + 1u; }
  else { upper = middle; }
}
indexRows[indexRowsOffset + index] = lower;
if (lower - first > INDEX_CAPACITY) {
  atomicOr(&state[stateOffset + INDEX_CANDIDATE_OVERFLOW], 1u);
}
`,ce=`
fn readEdgeEndpoints(slot: u32) -> vec2u {
  let firstRank = slot / INDEX_CAPACITY;
  let secondRank = firstRank + 1u + slot % INDEX_CAPACITY;
  let first = sortedRows[sortedRowsOffset + firstRank];
  let second = sortedRows[sortedRowsOffset + secondRank];
  return vec2u(min(first, second), max(first, second));
}
`,le=`
fn getIndexedEdgeSlot(endpointKey: u32) -> u32 {
  let firstRank = indexRows[indexRowsOffset + POINT_COUNT + endpointKey / POINT_COUNT];
  let secondRank = indexRows[indexRowsOffset + POINT_COUNT + endpointKey % POINT_COUNT];
  let earlier = min(firstRank, secondRank);
  let later = max(firstRank, secondRank);
  return earlier * INDEX_CAPACITY + (later - earlier - 1u);
}
`,ue=`
let firstRank = index / INDEX_CAPACITY;
let secondRank = firstRank + 1u + index % INDEX_CAPACITY;
if (secondRank >= indexRows[indexRowsOffset + firstRank]) { return; }
`;function de(e,t){return`
const POINT_COUNT: u32 = ${e}u;
const NEIGHBOR_CAPACITY: u32 = ${t}u;
const NEIGHBOR_SLOT_COUNT: u32 = ${e*t}u;
const NONE: u32 = 0xffffffffu;
const FLIP: u32 = 0x80000000u;
const LOW_BITS: u32 = 0x7fffffffu;
const PENDING: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const CANDIDATE_OVERFLOW: u32 = 2u;
const INPUT_INCOMPLETE: u32 = 3u;
`}var fe=`
${w}
${T}
fn getUnitAxis(vector: vec3f, magnitudeBits: u32) -> vec3f {
  let scale = bitcast<f32>(magnitudeBits);
  let scaled = vec3f(
    getScaledQuotient(vector.x, scale, 1.0, 0),
    getScaledQuotient(vector.y, scale, 1.0, 0),
    getScaledQuotient(vector.z, scale, 1.0, 0)
  );
  return scaled * inverseSqrt(dot(scaled, scaled));
}
`;function pe(e,t,n){let r=n?`rowIncluded && (`:``,i=n?`)`:``;return`
${n?`let rowIncluded = ${n.hasMask?`mask[maskOffset + index] != 0u`:`true`};
let positionUsable = rowIncluded && isUsablePosition(readPositionWords(index));
`:``}let neighborhoodFlags = ${e?`neighborhoodStatus[neighborhoodStatusOffset + index]`:`0u`};
let featureFlags = ${t?`featureStatus[featureStatusOffset + index]`:`0u`};
let normalStart = normalsOffset + 3u * index;
let normalVector = vec3f(normals[normalStart], normals[normalStart + 1u], normals[normalStart + 2u]);
let finite = isFiniteValue(normalVector.x) && isFiniteValue(normalVector.y) && isFiniteValue(normalVector.z);
let magnitudeBits = bitcast<vec3u>(normalVector) & vec3u(LOW_BITS);
let largest = max(magnitudeBits.x, max(magnitudeBits.y, magnitudeBits.z));
if (${r}${n?``:`counts[countsOffset + index] > NEIGHBOR_CAPACITY ||
    `}(neighborhoodFlags & 2u) != 0u ||
    (featureFlags & 2u) != 0u${i}) {
  atomicOr(&state[stateOffset + CANDIDATE_OVERFLOW], 1u);
}
if (${r}${n?`!positionUsable || `:``}!finite ||
    (neighborhoodFlags & 5u) != 0u ||
    (featureFlags & 12u) != 0u${i}) {
  atomicOr(&state[stateOffset + INPUT_INCOMPLETE], 1u);
}
var axis = vec3f(0.0);
if (${n?`positionUsable && `:``}finite && largest >= 0x00800000u &&
    (neighborhoodFlags & 1u) == 0u &&
    (featureFlags & 5u) == 0u) {
  axis = getUnitAxis(normalVector, largest);
}
let axisStart = axesOffset + 3u * index;
axes[axisStart] = axis.x;
axes[axisStart + 1u] = axis.y;
axes[axisStart + 2u] = axis.z;
components[componentsOffset + index] = index;
anchors[anchorsOffset + index] = NONE;`}var me=`
edgeWords[edgeWordsOffset + index] = NONE;
let isNeighborhoodSlot = index < NEIGHBOR_SLOT_COUNT;
if (isNeighborhoodSlot &&
    index % NEIGHBOR_CAPACITY >= counts[countsOffset + index / NEIGHBOR_CAPACITY]) {
  return;
}
let endpoints = readEdgeEndpoints(index);
let source = endpoints.x;
let neighbor = endpoints.y;
if (source >= POINT_COUNT || neighbor >= POINT_COUNT || (!isNeighborhoodSlot && source == neighbor)) {
  atomicOr(&state[stateOffset + INPUT_INCOMPLETE], 1u);
  return;
}
if (neighbor == source) { return; }
let first = readAxis(source);
let second = readAxis(neighbor);
if (all(first == vec3f(0.0)) || all(second == vec3f(0.0))) { return; }
let agreement = dot(first, second);
// Ranking by decreasing absolute dot product orders Hoppe's costs without subtractive rounding.
let costRank = 0x3f800000u - bitcast<u32>(min(1.0, abs(agreement)));
let flip = isNormalInputDotNegative(readNormalWords(source), readNormalWords(neighbor));
edgeWords[edgeWordsOffset + index] = costRank | select(0u, FLIP, flip);`;function he(e){return`
fn readEdgeEndpoints(slot: u32) -> vec2u {
  ${e?`if (slot >= NEIGHBOR_SLOT_COUNT) {
    let start = euclideanTreeEdgesOffset + 2u * (slot - NEIGHBOR_SLOT_COUNT);
    return vec2u(euclideanTreeEdges[start], euclideanTreeEdges[start + 1u]);
  }`:``}
  return vec2u(slot / NEIGHBOR_CAPACITY, indices[indicesOffset + slot]);
}`}var ge=`
fn readNormalWords(row: u32) -> vec3u {
  let start = normalWordsOffset + 3u * row;
  return vec3u(normalWords[start], normalWords[start + 1u], normalWords[start + 2u]);
}`,W=`
fn readAxis(row: u32) -> vec3f {
  let start = axesOffset + 3u * row;
  return vec3f(axes[start], axes[start + 1u], axes[start + 2u]);
}`,G=`
let edgeWord = edgeWords[edgeWordsOffset + index];
if (edgeWord == NONE) { return; }
let endpoints = readEdgeEndpoints(index);
let firstRoot = components[componentsOffset + endpoints.x] & LOW_BITS;
let secondRoot = components[componentsOffset + endpoints.y] & LOW_BITS;
if (firstRoot == secondRoot) { return; }`,_e=`
${G}
let costRank = edgeWord & LOW_BITS;
atomicMin(&bestCosts[bestCostsOffset + firstRoot], costRank);
atomicMin(&bestCosts[bestCostsOffset + secondRoot], costRank);`;function ve(e){let t=e?`endpoints.x * POINT_COUNT + endpoints.y`:`index`;return`
${G}
let costRank = edgeWord & LOW_BITS;
if (costRank == bestCosts[bestCostsOffset + firstRoot]) {
  atomicMin(&bestSlots[bestSlotsOffset + firstRoot], ${t});
}
if (costRank == bestCosts[bestCostsOffset + secondRoot]) {
  atomicMin(&bestSlots[bestSlotsOffset + secondRoot], ${t});
}`}function ye(e){return`
parentOut[parentOutOffset + index] = index;
let edgeOrder = bestSlots[bestSlotsOffset + index];
if (edgeOrder == NONE) { return; }
let slot = ${e?`getIndexedEdgeSlot(edgeOrder)`:`edgeOrder`};
let endpoints = readEdgeEndpoints(slot);
let first = components[componentsOffset + endpoints.x];
let second = components[componentsOffset + endpoints.y];
let firstRoot = first & LOW_BITS;
let secondRoot = second & LOW_BITS;
let otherRoot = select(firstRoot, secondRoot, firstRoot == index);
// The global (cost, edgeOrder) order prevents cycles longer than two. Keep the mutual edge once.
if (bestSlots[bestSlotsOffset + otherRoot] == edgeOrder && index < otherRoot) { return; }
// Relate the existing component signs through the two points incident on this edge.
let flip = (first ^ second ^ edgeWords[edgeWordsOffset + slot]) & FLIP;
parentOut[parentOutOffset + index] = otherRoot | flip;
atomicOr(&state[stateOffset + PENDING], 1u);`}var be=`
let parent = parentIn[parentInOffset + index];
let ancestor = parentIn[parentInOffset + (parent & LOW_BITS)];
parentOut[parentOutOffset + index] = (ancestor & LOW_BITS) | ((ancestor ^ parent) & FLIP);`,xe=`
let component = components[componentsOffset + index];
let parent = parentIn[parentInOffset + (component & LOW_BITS)];
components[componentsOffset + index] = (parent & LOW_BITS) | ((parent ^ component) & FLIP);`,Se=`
let outputStart = resultNormalsOffset + 3u * index;
if (all(readAxis(index) == vec3f(0.0))) {
  resultNormals[outputStart] = 0.0;
  resultNormals[outputStart + 1u] = 0.0;
  resultNormals[outputStart + 2u] = 0.0;
  componentRows[componentRowsOffset + index] = NONE;
  validity[validityOffset + index] = 0u;
  return;
}
let component = components[componentsOffset + index];
let anchor = anchors[anchorsOffset + (component & LOW_BITS)];
let flip = (components[componentsOffset + anchor] ^ component) & FLIP;
let inputStart = normalsOffset + 3u * index;
resultNormals[outputStart] = bitcast<f32>(bitcast<u32>(normals[inputStart]) ^ flip);
resultNormals[outputStart + 1u] = bitcast<f32>(bitcast<u32>(normals[inputStart + 1u]) ^ flip);
resultNormals[outputStart + 2u] = bitcast<f32>(bitcast<u32>(normals[inputStart + 2u]) ^ flip);
componentRows[componentRowsOffset + index] = anchor;
validity[validityOffset + index] = 1u;`;function Ce(e,n,i,o,s,c,l){let u=[],d=s.length,f=(t,r=d)=>a(e,`${n}-${t}`,`uint32`,r),p=[`X`,`Y`,`Z`],m=p.map(e=>f(`keys-${e}`)),h=p.map(e=>f(`extent-${e}`,2)),g=f(`usable`),_={...t(`positions`,s),type:`u32`};u.push(r(e,{id:`${n}-prepare-extents`,operation:i,variant:`indexed-prepare-extents`,invocationCount:d,bindings:[_,t(`axes`,c),t(`usable`,g,`read_write`),...p.map((e,n)=>t(`keys${e}`,m[n],`read_write`))],declarations:[o,C,S,V,W].join(`
`),body:`
let words = readPositionWords(index);
usable[usableOffset + index] = u32(any(readAxis(index) != vec3f(0.0)));
keysX[keysXOffset + index] = getZeroNormalizedOrderedKeyFromBits(words.x);
keysY[keysYOffset + index] = getZeroNormalizedOrderedKeyFromBits(words.y);
keysZ[keysZOffset + index] = getZeroNormalizedOrderedKeyFromBits(words.z);`}));for(let[t,r]of p.entries())u.push(...new b({id:`${n}-extent-${r}`,input:m[t],mask:g,output:h[t],operation:`extent`}).getCommandNodes(e));u.push(r(e,{id:`${n}-choose-axis`,operation:i,variant:`indexed-choose-axis`,invocationCount:1,bindings:[_,t(`state`,l,`read_write`),...p.map((e,n)=>t(`extent${e}`,h[n]))],declarations:`
${o}
${H}
${y}
fn getSquaredAxisSpan(lower: u32, upper: u32) -> ForestSquaredDistance {
  var squared: ForestSquaredDistance;
  // An empty extent is two zero keys. Equal keys always give zero span.
  if (lower != upper) {
    addForestSquaredAxis(&squared, getOrientationAxisWord(lower), getOrientationAxisWord(upper));
  }
  return squared;
}`,body:`
var squaredX = getSquaredAxisSpan(extentX[extentXOffset], extentX[extentXOffset + 1u]);
var squaredY = getSquaredAxisSpan(extentY[extentYOffset], extentY[extentYOffset + 1u]);
var squaredZ = getSquaredAxisSpan(extentZ[extentZOffset], extentZ[extentZOffset + 1u]);
// Compare the unrounded spans through their exact squares. Ties prefer X, then Y, then Z.
let planarAxis = select(0u, 1u, compareForestSquaredDistances(&squaredY, &squaredX) > 0i);
let chooseZ = compareForestSquaredDistances(&squaredZ, &squaredX) > 0i &&
  compareForestSquaredDistances(&squaredZ, &squaredY) > 0i;
state[stateOffset + INDEX_AXIS] = select(planarAxis, 2u, chooseZ);`}));let v=f(`keys`),w=f(`rows`);u.push(r(e,{id:`${n}-make-sort-keys`,operation:i,variant:`indexed-make-sort-keys`,invocationCount:d,bindings:[t(`state`,l),t(`usable`,g),...p.map((e,n)=>t(`keys${e}`,m[n])),t(`keys`,v,`read_write`),t(`rows`,w,`read_write`)],declarations:o,body:`
rows[rowsOffset + index] = index;
let axis = state[stateOffset + INDEX_AXIS];
let axisKey = vec3u(
  keysX[keysXOffset + index], keysY[keysYOffset + index], keysZ[keysZOffset + index]
)[axis];
keys[keysOffset + index] = select(NONE, axisKey, usable[usableOffset + index] != 0u);`}));let T=f(`sorted-keys`),E=f(`sorted-rows`);u.push(...new x({id:`${n}-sort`,keys:v,values:w,outputKeys:T,outputValues:E,algorithm:`bitonic`}).getCommandNodes(e));let D=f(`windows-and-ranks`,2*d);return u.push(r(e,{id:`${n}-find-windows`,operation:i,variant:`indexed-find-windows`,invocationCount:d,bindings:[_,t(`sortedKeys`,T),t(`sortedRows`,E),t(`indexRows`,D,`read_write`),t(`state`,l,`atomic`)],declarations:[o,H,V,y].join(`
`),body:U})),{nodes:u,sortedRows:E,indexRows:D}}var K=`
// The smallest nonzero product is 2^-298. This exponent orders zero below every product
// and every nonzero difference of two products.
const ZERO_PRODUCT_EXPONENT: i32 = -1000i;

struct DotMagnitude {
  // Exact significand normalized so that its leading bit is bit 47, or zero.
  significand: vec2u,
  exponent: i32,
}

fn normalizeDotMagnitude(significand: vec2u, power: i32) -> DotMagnitude {
  if (all(significand == vec2u(0u))) {
    return DotMagnitude(significand, ZERO_PRODUCT_EXPONENT);
  }
  var highest = firstLeadingBit(significand.y);
  if (significand.x != 0u) {
    highest = 32u + firstLeadingBit(significand.x);
  }
  return DotMagnitude(shiftLeftUint64(significand, 47u - highest), power + i32(highest));
}

fn getDotProductMagnitude(first: u32, second: u32) -> DotMagnitude {
  let firstExponent = (first >> 23u) & 0xffu;
  let secondExponent = (second >> 23u) & 0xffu;
  let firstSignificand = (first & 0x007fffffu) | select(0u, 0x00800000u, firstExponent != 0u);
  let secondSignificand = (second & 0x007fffffu) | select(0u, 0x00800000u, secondExponent != 0u);
  let power = i32(max(1u, firstExponent) + max(1u, secondExponent)) - 300i;
  return normalizeDotMagnitude(multiplyUint32Wide(firstSignificand, secondSignificand), power);
}

fn compareDotMagnitude(first: DotMagnitude, second: DotMagnitude) -> i32 {
  if (first.exponent != second.exponent) {
    return select(-1i, 1i, first.exponent > second.exponent);
  }
  return compareUint64(first.significand, second.significand);
}

fn compareDotMagnitudeWithSum(lone: DotMagnitude, larger: DotMagnitude, smaller: DotMagnitude) -> i32 {
  let order = compareDotMagnitude(lone, larger);
  if (order < 0i || smaller.exponent == ZERO_PRODUCT_EXPONENT) { return order; }
  if (order == 0i) { return -1i; }

  // If the leading exponents differ by at least two, lone is at least twice the next
  // power of two above each addend. Otherwise the exact difference fits in 49 bits.
  let exponentGap = lone.exponent - larger.exponent;
  if (exponentGap >= 2i) { return 1i; }
  let difference = subtractUint64(
    shiftLeftUint64(lone.significand, u32(exponentGap)), larger.significand
  );
  // A 49-bit difference already exceeds the smaller (at most 48-bit) addend
  // at the same scale. The remaining differences can be normalized exactly.
  if (difference.x >= 0x10000u) { return 1i; }
  return compareDotMagnitude(normalizeDotMagnitude(difference, larger.exponent - 47i), smaller);
}

fn isNormalInputDotNegative(first: vec3u, second: vec3u) -> bool {
  let firstNonzero = (first & vec3u(LOW_BITS)) != vec3u(0u);
  let bothNonzero = select(vec3u(0u), second & vec3u(LOW_BITS), firstNonzero) != vec3u(0u);
  // Code zero for an absent product, one for a positive product and two for a negative one.
  let signs = select(vec3u(0u), vec3u(1u) + ((first ^ second) >> vec3u(31u)), bothNonzero);
  let hasNegative = any(signs == vec3u(2u));
  if (!hasNegative || !any(signs == vec3u(1u))) { return hasNegative; }

  // Mixed signs are the only case where cancellation can change the result. Compare the
  // term with the lone sign against the sum of the opposing terms, including a zero term.
  let negativeCount = u32(signs.x == 2u) + u32(signs.y == 2u) + u32(signs.z == 2u);
  let loneCode = select(1u, 2u, negativeCount == 1u);
  let loneLane = select(select(2u, 1u, signs.y == loneCode), 0u, signs.x == loneCode);
  let otherLane = (loneLane + 1u) % 3u;
  let lastLane = (loneLane + 2u) % 3u;
  let lone = getDotProductMagnitude(first[loneLane], second[loneLane]);
  var larger = getDotProductMagnitude(first[otherLane], second[otherLane]);
  var smaller = getDotProductMagnitude(first[lastLane], second[lastLane]);
  if (compareDotMagnitude(larger, smaller) < 0i) {
    let previousLarger = larger;
    larger = smaller;
    smaller = previousLarger;
  }
  let comparison = compareDotMagnitudeWithSum(lone, larger, smaller);
  // Separate the comparisons so the WGSL parser cannot read the angle brackets as a template.
  let opposingTermsDominate = comparison < 0i;
  let loneTermDominates = comparison > 0i;
  return select(opposingTermsDominate, loneTermDominates, loneCode == 2u);
}
`,we=`
${E}${K}`,q=`GPUPointCloudNormalOrientation`,Te=0,Ee=1;function De(e,i,o,s,c,l){let{normals:u,featureStatus:d,output:f}=o,p=`positions`in o?o:void 0,{neighbors:m,euclideanTreeEdges:h}=o,g=p?.positions,_=p?.mask,v=p?.parameters,y=u.length,b=v?[{...t(`parameters`,v),type:`u32`}]:[],x=de(y,m?.capacity??0)+(m?``:ne)+(l===void 0?``:se(l)),S=R.map(e=>t(e,f.status[e],`read_write`));if(y===0)return[r(e,{id:`${i}-publish-empty`,operation:q,variant:`publish-empty`,invocationCount:1,bindings:[...S,...b],declarations:v?x+ee:``,body:`
let invalidRadius = ${v?`getRadiusWord() == NONE`:`false`};
complete[completeOffset] = u32(!invalidRadius);
converged[convergedOffset] = 1u;
iterationCount[iterationCountOffset] = 0u;
iterationLimitReached[iterationLimitReachedOffset] = 0u;
candidateOverflow[candidateOverflowOffset] = 0u;
inputIncomplete[inputIncompleteOffset] = u32(invalidRadius);`})];let C=[],w=(t,n,a,o,s,c=``,l)=>{C.push(r(e,{id:`${i}-${t}`,operation:q,variant:n,invocationCount:a,bindings:o,declarations:`${x}\n${c}`,body:s,...l}))},T=n(e,{id:`${i}-dispatch`,operation:q,shapes:[[y],[c]]}),E=T.getGate(Te),D=T.getGate(Ee),O=a(e,`${i}-state`,`uint32`,l===void 0?m?4:5:7),k=a(e,`${i}-unit-axes`,`float32x3`,y),A=a(e,`${i}-components`,`uint32`,y),j=a(e,`${i}-anchors`,`uint32`,y),M=a(e,`${i}-edge-words`,`uint32`,c),N=t(`normals`,u),P=[...m?[t(`indices`,m.indices)]:[],...h?.length?[t(`euclideanTreeEdges`,h)]:[]],F=m?[t(`counts`,m.counts)]:[],I=g?[{...t(`positions`,g),type:`u32`}]:[],L=t(`axes`,k),z=t(`components`,A),B=t(`components`,A,`read_write`),H=t(`state`,O,`atomic`),U=t(`state`,O,`read_write`),De=m?``:`let radiusWord = ${v?`getRadiusWord()`:`0x7f800000u`};
state[stateOffset + RADIUS_WORD] = radiusWord;
`,Oe=m?we:[V,ae,K].join(`
`);w(`start`,`start`,1,[U,T.binding,...b],`
${De}state[stateOffset + PENDING] = 0u;
${l===void 0?``:`state[stateOffset + INDEX_CANDIDATE_OVERFLOW] = 0u;`}
state[stateOffset + ITERATION_COUNT] = 0u;
state[stateOffset + CANDIDATE_OVERFLOW] = 0u;
state[stateOffset + INPUT_INCOMPLETE] = ${v?`u32(radiusWord == NONE)`:`0u`};
${T.armWGSL}`,v?ee:``),w(`initialize-rows`,`initialize-rows`,y,[N,...F,...m?.status?[t(`neighborhoodStatus`,m.status)]:[],...I,..._?[t(`mask`,_)]:[],...d?[t(`featureStatus`,d)]:[],t(`axes`,k,`read_write`),B,t(`anchors`,j,`read_write`),H],pe(!!m?.status,!!d,m?void 0:{hasMask:!!_}),m?fe:[fe,V,re].join(`
`));let J=l!==void 0&&g?Ce(e,`${i}-internal-index`,q,x,g,k,O):void 0;J&&(C.push(...J.nodes),P.push(t(`sortedRows`,J.sortedRows)));let Y=J?[t(`indexRows`,J.indexRows)]:[],X=m?he(!!h?.length):J?ce:ie,Z=[...P,z,t(`edgeWords`,M)];if(w(`build-edges`,`build-edges`,c,[...P,...Y,...F,...I,L,{...N,name:`normalWords`,type:`u32`},t(`edgeWords`,M,`read_write`),m?H:t(`state`,O)],m?me:oe(J?ue:``),[X,W,ge,Oe].join(`
`)),s>0){let n=te(y),r=a(e,`${i}-best-costs`,`uint32`,y),o=a(e,`${i}-best-slots`,`uint32`,y),l=a(e,`${i}-parent-first`,`uint32`,y),u=a(e,`${i}-parent-second`,`uint32`,y),d=t(`bestCosts`,r),f=t(`bestSlots`,o);for(let e=0;e<s;e++){let i=`round-${e}`;w(`${i}-clear-choices`,`clear-choices`,y,[t(`bestCosts`,r,`read_write`),t(`bestSlots`,o,`read_write`)],`bestCosts[bestCostsOffset + index] = NONE; bestSlots[bestSlotsOffset + index] = NONE;`,``,E),w(`${i}-choose-cost`,`choose-cost`,c,[...Z,t(`bestCosts`,r,`atomic`)],_e,X,D),w(`${i}-choose-slot`,`choose-slot`,c,[...Z,d,t(`bestSlots`,o,`atomic`)],ve(!!J),X,D),w(`${i}-link`,`link`,y,[...Z,...Y,f,t(`parentOut`,l,`read_write`),H],ye(!!J),X+(J?le:``),E),w(`${i}-update-gate`,`update-gate`,1,[U,T.binding],`
if (state[stateOffset + PENDING] != 0u) {
  state[stateOffset + ITERATION_COUNT] += 1u;
} else {
  ${T.disarmWGSL}
}
state[stateOffset + PENDING] = 0u;`);let a=l,s=u;for(let r=0;r<n-e;r++)w(`${i}-jump-${r}`,`jump`,y,[t(`parentIn`,a),t(`parentOut`,s,`read_write`)],be,``,E),[a,s]=[s,a];w(`${i}-commit`,`commit`,y,[B,t(`parentIn`,a)],xe,``,E)}}return w(`check-cut`,`check-cut`,c,[...Z,H],`${G}\natomicOr(&state[stateOffset + PENDING], 1u);`,X,D),w(`choose-anchors`,`choose-anchors`,y,[z,t(`anchors`,j,`atomic`)],`
let root = components[componentsOffset + index] & LOW_BITS;
atomicMin(&anchors[anchorsOffset + root], index);`),w(`publish-rows`,`publish-rows`,y,[N,L,z,t(`anchors`,j),t(`resultNormals`,f.normals,`read_write`),t(`validity`,f.validity,`read_write`),t(`componentRows`,f.componentRows,`read_write`)],Se,W),w(`publish-status`,`publish-status`,1,[t(`state`,O),...S],`
let pending = state[stateOffset + PENDING];
let indexOverflow = ${J?`state[stateOffset + INDEX_CANDIDATE_OVERFLOW]`:`0u`};
let lostCandidates = state[stateOffset + CANDIDATE_OVERFLOW] | indexOverflow;
let lostSupport = state[stateOffset + INPUT_INCOMPLETE];
complete[completeOffset] = u32((pending | lostCandidates | lostSupport) == 0u);
converged[convergedOffset] = u32((pending | indexOverflow) == 0u);
iterationCount[iterationCountOffset] = state[stateOffset + ITERATION_COUNT];
iterationLimitReached[iterationLimitReachedOffset] = pending;
candidateOverflow[candidateOverflowOffset] = lostCandidates;
inputIncomplete[inputIncompleteOffset] = lostSupport;`),C}var Oe=[`id`,`normals`,`neighbors`,`euclideanTreeEdges`,`positions`,`candidateCapacity`,`mask`,`parameters`,`spatialContext`,`featureStatus`,`maximumIterations`,`output`],J=[`indices`,`counts`,`capacity`,`status`,`queryOrder`],Y=[`normals`,`validity`,`componentRows`,`status`],X=class{id;estimatedCommandNodeCount;props;roundCount;constructor(t){let{neighbors:n,euclideanTreeEdges:r,positions:a,candidateCapacity:c,mask:u,parameters:d,spatialContext:y,...b}=o(t,Oe),x=b.id??`gpu-pointcloud-normal-orientation`;this.id=x,e(x,!!b.output,`output must provide normals, validity, componentRows and status`);let S=o(b.output,Y);e(x,!!S.status,`output.status must provide six uint32 scalars`),f(x,S.status,R,e=>`output.status.${String(e)} is unsupported`);let C=s(x,S.status,R);f(x,S.status,R,e=>`output.status.${String(e)} is unsupported`),g(b.normals,[`float32x3`],`${x} normals`,x);let w=b.normals.length;h(x,`normals row count`,w,0,j);let T;if(n){for(let[t,n]of Object.entries({positions:a,mask:u,parameters:d,spatialContext:y,candidateCapacity:c}))e(x,n===void 0,`${t} must be omitted with supplied neighbors`);T=Z(x,w,n,r)}else e(x,n===void 0&&a!==void 0,`neighbors must provide counts, indices and capacity, or provide positions for automatic orientation`),e(x,r===void 0,`euclideanTreeEdges requires supplied neighbors`),g(a,[`float32x3`],`${x} positions`,x),p(x,`positions`,a,w),h(x,`positions row count`,w,0,c===void 0?N:P),c!==void 0&&(h(x,`candidateCapacity`,c,1,F),m(x,`positions row count times effective candidateCapacity`,w*z(w,c),I)),u!==void 0&&(g(u,[`uint32`],`${x} mask`,x),p(x,`mask`,u,w)),d!==void 0&&(g(d,[`float32`],`${x} parameters`,x),p(x,`parameters`,d,1)),T={positions:a,...c===void 0?{}:{candidateCapacity:c},mask:u,parameters:d,spatialContext:i(`${x} spatialContext`,y,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`})};let E=Object.freeze({...b,...T,output:Object.freeze({...S,status:C})});for(let[e,t]of[[`featureStatus`,E.featureStatus],[`neighbors.status`,E.neighbors?.status]])t!==void 0&&(g(t,[`uint32`],`${x} ${e}`,x),p(x,e,t,w));g(S.normals,[`float32x3`],`${x} output.normals`,x),g(S.validity,[`uint32`],`${x} output.validity`,x),g(S.componentRows,[`uint32`],`${x} output.componentRows`,x);let D=Ae(S),O=Q(C);for(let[e,t]of Object.entries(D))p(x,e,t,w);for(let[e,t]of Object.entries(O))g(t,[`uint32`],`${x} ${e}`,x),p(x,e,t,1);let k={...D,...O};v(x,k,ke(E)),l(x,k,{separateDispatches:!0}),w>0&&l(x,D,{strictAlignedBindings:!0}),l(x,O,{strictAlignedBindings:!0});let A=te(w),M=E.maximumIterations===void 0?A:E.maximumIterations;h(x,`maximumIterations`,M,0,30),this.roundCount=Math.min(M,A),this.estimatedCommandNodeCount=w===0?1:7+this.roundCount*(6+A)-this.roundCount*(this.roundCount-1)/2+(c===void 0?0:B(A)),_(x,this.estimatedCommandNodeCount),this.props=E}getCommandNodes(e){let{id:t}=this,n=this.props,r={...ke(n),...Ae(n.output),...Q(n.output.status)};d(t,e,Object.values(r));let i=n.normals.length,a=`positions`in n?n.candidateCapacity:void 0,o=a===void 0?void 0:z(i,a),s=n.neighbors?n.neighbors.indices.length+(n.euclideanTreeEdges?.length??0):i*(o??i);return i>0?(c(e,t,r),u(e.device,t,`normal axis scratch`,i*12,`reduce normals row count`),u(e.device,t,`edge scratch`,s*4,n.neighbors?`reduce normals row count or neighbors.capacity`:o===void 0?`reduce positions row count`:`reduce positions row count or candidateCapacity`)):c(e,t,{...Q(n.output.status),parameters:`positions`in n?n.parameters:void 0}),De(e,t,n,this.roundCount,s,o)}};function Z(t,n,r,i){let a=o(r,J),s=a.queryOrder;e(t,s===void 0||s?.kind===`identity`,`neighbors.queryOrder must be identity so normal and neighbor rows share the same order`),h(t,`neighbors.capacity`,a.capacity,1,64),i!==void 0&&(g(i,[`uint32x2`],`${t} euclideanTreeEdges`,t),p(t,`euclideanTreeEdges`,i,Math.max(0,n-1)));let c=n*a.capacity+(i?.length??0);return h(t,`neighbors.indices and euclideanTreeEdges slot count`,c,0,M),g(a.counts,[`uint32`],`${t} neighbors.counts`,t),g(a.indices,[`uint32`],`${t} neighbors.indices`,t),p(t,`neighbors.counts`,a.counts,n),p(t,`neighbors.indices`,a.indices,n*a.capacity),{neighbors:s?Object.freeze({...a,queryOrder:Object.freeze({kind:`identity`})}):a,euclideanTreeEdges:i}}function ke(e){return{normals:e.normals,"neighbors.counts":e.neighbors?.counts,"neighbors.indices":e.neighbors?.indices,"neighbors.status":e.neighbors?.status,euclideanTreeEdges:e.euclideanTreeEdges,positions:e.positions,mask:e.mask,parameters:e.parameters,featureStatus:e.featureStatus}}function Ae(e){return{"output.normals":e.normals,"output.validity":e.validity,"output.componentRows":e.componentRows}}function Q(e){return Object.fromEntries(R.map(t=>[`output.status.${t}`,e[t]]))}var $=16,je=D({parameters:A,caption:`Synthetic surface section. Dots mark oriented normal tips and share a color within each tree.`,createInputs({world:e}){let t=new Float32Array(32),n=new Float32Array(48);for(let r=0;r<$;r++){let i=r/15,a=Math.floor(r/2),o=-.55+a*.08+Math.floor(a/4)*.45,s=r%4==0||r%4==3?1:-1;t.set([e.width*(.09+.82*i),.42+.23*Math.sin(Math.PI*i)],r*2),n.set([s*Math.sin(o),s*Math.cos(o),0],r*3)}return{positions:t,axes:n,index:k(t),focus:{row:-1}}},build(e,{positions:t,axes:n},i){let a=i.capacity,o=new Uint32Array($*a),s=new Uint32Array($);for(let e=0;e<$;e++)o[e*a]=e^1,s[e]=1,a===2&&e%2==1&&e+1<$&&(o[e*a+1]=e+1,s[e]=2);let c=e.upload(`positions`,`float32x2`,t),l=e.allocate(`oriented-normals`,`float32x3`,$),u=e.allocate(`component-rows`,`uint32`,$),d=e.allocate(`iteration-count`,`uint32`,1),f=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new X({normals:e.upload(`input-normals`,`float32x3`,n).view,neighbors:{indices:e.upload(`neighbor-indices`,`uint32`,o).view,counts:e.upload(`neighbor-counts`,`uint32`,s).view,capacity:a},maximumIterations:i.maximumIterations,output:{normals:l.view,validity:e.allocate(`validity`,`uint32`,$).view,componentRows:u.view,status:{complete:f(`complete`),converged:f(`converged`),iterationCount:d.view,iterationLimitReached:f(`iteration-limit-reached`),candidateOverflow:f(`candidate-overflow`),inputIncomplete:f(`input-incomplete`)}}}));let p=e.allocate(`normal-segments`,`float32x4`,$),m=e.allocate(`normal-tips`,`float32x2`,$);return e.graph.add({getCommandNodes:e=>[r(e,{id:`draw-oriented-normals`,operation:`PointCloudNormalOrientationDisplay`,invocationCount:$,bindings:[{name:`centers`,view:c.view,type:`f32`,access:`read`},{name:`normals`,view:l.view,type:`f32`,access:`read`},{name:`segments`,view:p.view,type:`f32`,access:`read_write`},{name:`tips`,view:m.view,type:`f32`,access:`read_write`}],body:`
let point = centersOffset + index * 2u;
let axis = normalsOffset + index * 3u;
let segment = segmentsOffset + index * 4u;
let tip = tipsOffset + index * 2u;
let start = vec2f(centers[point], centers[point + 1u]);
let end = start + 0.16 * vec2f(normals[axis], normals[axis + 1u]);
segments[segment] = start.x;
segments[segment + 1u] = start.y;
segments[segment + 2u] = end.x;
segments[segment + 3u] = end.y;
tips[tip] = end.x;
tips[tip + 1u] = end.y;`})]}),{outputs:{centers:c,segments:p,tips:m,componentRows:u,iterationCount:d}}},rebuildOn:[`capacity`,`maximumIterations`],interaction:{kind:`probe`,hint:`probe a normal`,rest:[.47,.35],resolve(e,{inputs:t,outputs:n,peek:r}){let i=O(t.index,e.x,e.y,t.focus.row);t.focus.row=i;let a=r(n.componentRows),o=r(n.iterationCount)?.[0],s=r(n.tips),c=[t.positions[i*2],t.positions[i*2+1]];return{glyphs:s?[{shape:`arrow`,from:c,to:[s[i*2],s[i*2+1]]}]:[{shape:`dot`,at:c}],readout:a&&o!==void 0?`Row ${i} · root ${a[i]} · ${o} rounds`:`Reading oriented normals`}}},draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.centers,radius:4},{layer:`lines`,segments:e.segments,radius:3.25},{layer:`dots`,positions:e.tips,values:e.componentRows,radius:7.5}]});export{je as default};