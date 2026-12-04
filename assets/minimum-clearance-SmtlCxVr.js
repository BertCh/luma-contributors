import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,s as n}from"./spatial-context-DmS4L1rK.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{p as o}from"./wgsl-common-BKrfDSni.js";import{i as s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as c}from"./geometry-storage-validation-B30NLr5Y.js";import{s as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{A as u,D as d,O as f,P as p,d as m,j as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as g}from"./segment-bvh-DZr3zTR3.js";import{t as _}from"./segment-table-Cc6dMpBi.js";import{a as v,n as y,r as b}from"./segment-intersection-wgsl-BcBeg4Lu.js";import{a as x}from"./ports-ZYNG_8nR.js";import{t as S}from"./spatial-join-construction-snapshot-BOK9K7uS.js";import{n as C}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as w}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{j as T}from"./pointer-overlay-BrluZLp7.js";import{n as E}from"./define-run-CmSjKmXo.js";import{c as D,r as O}from"./text-fVlFSh6m.js";import{n as k,s as A,v as j,y as M}from"./polygon-set-DMrGwuDH.js";import{s as N}from"./shape-segments-C12eHnty.js";import{l as P,r as F,t as I}from"./pointer-support-0C5G28pV.js";import{Ud as L}from"./entry-preview-BpX85BBF.js";var R=`
${w}
struct ClearanceSquare {
  band: i32,
  value: f32,
}
const CLEARANCE_ZERO_BAND: i32 = -2147483647;
const CLEARANCE_MISSING_BAND: i32 = 2147483647;
const CLEARANCE_FLOAT32_MINIMUM_NORMAL: f32 = 1.1754943508222875e-38;
// Ordinary squares retain their original f32 value in band zero. Outside the normal f32 range
// store the exponent and significand separately so neither the square nor its order is lost.
fn clearanceOrdinarySquare(value: f32) -> ClearanceSquare {
  if (value == 0.0) { return ClearanceSquare(CLEARANCE_ZERO_BAND, 0.0); }
  return ClearanceSquare(0, value);
}
fn clearanceScaledSquare(value: PlanarDistanceValue) -> ClearanceSquare {
  if (value.significand == 0.0) { return ClearanceSquare(CLEARANCE_ZERO_BAND, 0.0); }
  if (value.exponent < -125 || value.exponent > 128) {
    return ClearanceSquare(value.exponent, value.significand);
  }
  return ClearanceSquare(0, convertPlanarDistanceValue(value));
}
fn clearanceSquareBefore(first: ClearanceSquare, second: ClearanceSquare) -> bool {
  return first.band < second.band || (first.band == second.band && first.value < second.value);
}
fn clearanceSquareEqual(first: ClearanceSquare, second: ClearanceSquare) -> bool {
  return first.band == second.band && first.value == second.value;
}
fn clearanceSquareRoot(square: ClearanceSquare) -> f32 {
  if (square.band == 0 || square.band == CLEARANCE_ZERO_BAND) { return sqrt(square.value); }
  if (square.band == CLEARANCE_MISSING_BAND) {
    return bitcast<f32>(0x7f800000u | (bitcast<u32>(square.value) & 0u));
  }
  // Make the square's exponent even, then restore position units after taking the root.
  let odd = square.band & 1;
  let distance = getPlanarDistanceValue(sqrt(square.value * f32(1 + odd)), (square.band - odd) / 2);
  if (distance.exponent < -125 && distance.exponent >= -149) {
    return ldexp(ldexp(distance.significand, -125), distance.exponent + 125);
  }
  return convertPlanarDistanceValue(distance);
}
fn clearanceMagnitude(value: vec2f) -> f32 {
  return max(abs(value.x), abs(value.y));
}
fn clearanceCanSubtract(first: vec2f, second: vec2f) -> bool {
  // Differences of two values with magnitude at most 2^126 are finite.
  return max(clearanceMagnitude(first), clearanceMagnitude(second)) <= 8.507059173023462e37;
}
fn clearanceCanSquare(magnitude: f32) -> bool {
  // In [2^-63, 2^63), at least one square is normal and the sum of two stays finite.
  return magnitude >= 1.0842021724855044e-19 && magnitude < 9.223372036854776e18;
}
fn clearancePointSquare(first: vec2f, second: vec2f) -> ClearanceSquare {
  if (clearanceCanSubtract(first, second)) {
    let delta = first - second;
    if (clearanceCanSquare(clearanceMagnitude(delta))) {
      return clearanceOrdinarySquare(dot(delta, delta));
    }
    if (all(first == second)) { return ClearanceSquare(CLEARANCE_ZERO_BAND, 0.0); }
  }
  let delta = getPlanarDistanceVector(first, second);
  return clearanceScaledSquare(dotPlanarDistanceVectors(delta, delta));
}
fn clearanceBoxSquare(point: vec2f, minimum: vec2f, maximum: vec2f) -> ClearanceSquare {
  if (any(minimum > maximum)) { return ClearanceSquare(CLEARANCE_MISSING_BAND, 0.0); }
  return clearancePointSquare(point, clamp(point, minimum, maximum));
}
`,z=`
${C}

// A product of two finite f32 values is a multiple of 2^-298 and below 2^256.
// Eighteen words allow the six signed products to accumulate without overflow.
const CLEARANCE_SIDE_WORDS = 18u;
fn accumulateClearanceSide(words: ptr<function, array<u32, 18>>, product: vec2u, shift: u32) {
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  var middle = product.y << bit;
  var high = 0u;
  if (bit != 0u) {
    middle |= product.x >> (32u - bit);
    high = product.y >> (32u - bit);
  }
  var carry = 0u;
  for (var word = firstWord; word < CLEARANCE_SIDE_WORDS; word++) {
    var addend = 0u;
    switch (word - firstWord) {
      case 0u: { addend = product.x << bit; }
      case 1u: { addend = middle; }
      case 2u: { addend = high; }
      default: {}
    }
    let previous = (*words)[word];
    let partial = previous + addend;
    let sum = partial + carry;
    carry = select(0u, 1u, partial < previous || sum < partial);
    (*words)[word] = sum;
    if (word - firstWord >= 2u && carry == 0u) { break; }
  }
}

fn getClearanceSegmentSide(start: vec2f, end: vec2f, point: vec2f) -> PlanarDistanceValue {
  // Expand cross(end - start, point - start) before subtraction can discard endpoint bits.
  let left = array<u32, 6>(bitcast<u32>(start.x), bitcast<u32>(start.y) ^ 0x80000000u,
    bitcast<u32>(end.x), bitcast<u32>(end.y) ^ 0x80000000u,
    bitcast<u32>(point.x), bitcast<u32>(point.y) ^ 0x80000000u);
  let right = array<u32, 6>(bitcast<u32>(end.y), bitcast<u32>(end.x),
    bitcast<u32>(point.y), bitcast<u32>(point.x), bitcast<u32>(start.y), bitcast<u32>(start.x));
  var positive: array<u32, 18>;
  var negative: array<u32, 18>;
  for (var term = 0u; term < 6u; term++) {
    let leftExponent = (left[term] >> 23u) & 255u;
    let rightExponent = (right[term] >> 23u) & 255u;
    let leftSignificand = (left[term] & 0x7fffffu) | select(0u, 0x800000u, leftExponent > 0u);
    let rightSignificand = (right[term] & 0x7fffffu) | select(0u, 0x800000u, rightExponent > 0u);
    if (leftSignificand == 0u || rightSignificand == 0u) { continue; }
    let product = multiply24(leftSignificand, rightSignificand);
    let shift = max(leftExponent, 1u) + max(rightExponent, 1u) - 2u;
    if (((left[term] ^ right[term]) >> 31u) != 0u) {
      accumulateClearanceSide(&negative, product, shift);
    } else {
      accumulateClearanceSide(&positive, product, shift);
    }
  }
  var negativeResult = false;
  for (var word = CLEARANCE_SIDE_WORDS; word > 0u; word--) {
    if (positive[word - 1u] != negative[word - 1u]) {
      negativeResult = positive[word - 1u] < negative[word - 1u];
      break;
    }
  }

  var borrow = 0u;
  var leadingWord = 0u;
  var precedingWord = 0u;
  var lowerWord = 0u;
  var highest = 0u;
  var lowestBit = 0u;
  for (var word = 0u; word < CLEARANCE_SIDE_WORDS; word++) {
    let larger = select(positive[word], negative[word], negativeResult);
    let smaller = select(negative[word], positive[word], negativeResult);
    let difference = larger - smaller - borrow;
    borrow = select(0u, 1u, larger < smaller || (larger == smaller && borrow != 0u));
    if (difference != 0u) {
      if (leadingWord == 0u) { lowestBit = 32u * word + countTrailingZeros(difference); }
      highest = word;
      leadingWord = difference;
      lowerWord = precedingWord;
    }
    precedingWord = difference;
  }
  if (leadingWord == 0u) { return PlanarDistanceValue(0.0, 0); }

  let highestBit = 31u - countLeadingZeros(leadingWord);
  let leadingBit = 32u * highest + highestBit;
  var significand = 0u;
  if (highestBit >= 23u) {
    significand = leadingWord >> (highestBit - 23u);
  } else {
    significand = (leadingWord << (23u - highestBit)) | (lowerWord >> (9u + highestBit));
  }
  if (leadingBit >= 24u) {
    let roundBit = leadingBit - 24u;
    var roundUp = false;
    if (highestBit >= 24u) {
      roundUp = ((leadingWord >> (highestBit - 24u)) & 1u) != 0u;
    } else {
      roundUp = ((lowerWord >> (highestBit + 8u)) & 1u) != 0u;
    }
    if (roundUp && (lowestBit < roundBit || (significand & 1u) != 0u)) { significand += 1u; }
  }
  return getPlanarDistanceValue(select(f32(significand), -f32(significand), negativeResult),
    i32(leadingBit) - 321i);
}
`;function B(e,t){let{id:n,positions:i,features:a,nearest:o,leafCapacity:s,spatialSort:c}=t,u=i.length,d=r(e,`${n}-vertex-minima`,`float32x2`,u),f=r(e,`${n}-vertex-maxima`,`float32x2`,u),p=[l(e,{id:`${n}-vertex-bounds`,operation:`GPUMinimumClearance`,invocationCount:u,bindings:[{name:`positions`,view:i,type:`f32`,access:`read`},{name:`minima`,view:d,type:`f32`,access:`read_write`},{name:`maxima`,view:f,type:`f32`,access:`read_write`}],body:`let point=vec2f(positions[positionsOffset+index*2u],positions[positionsOffset+index*2u+1u]);let usable=all((bitcast<vec2u>(point)&vec2u(0x7f800000u))!=vec2u(0x7f800000u));let minimum=select(vec2f(3.402823466e+38),point,usable);let maximum=select(vec2f(-3.402823466e+38),point,usable);minima[minimaOffset+index*2u]=minimum.x;minima[minimaOffset+index*2u+1u]=minimum.y;maxima[maximaOffset+index*2u]=maximum.x;maxima[maximaOffset+index*2u+1u]=maximum.y;`})],{bvh:m,nodes:h}=g(e,{id:`${n}-vertices`,operation:`GPUMinimumClearance`,minima:d,maxima:f,leafCapacity:s,spatialSort:c});return p.push(...h),p.push(l(e,{id:`${n}-vertex-probe`,operation:`GPUMinimumClearance`,invocationCount:u,bindings:[{name:`positions`,view:i,type:`f32`,access:`read`},{name:`features`,view:a,type:`u32`,access:`read`},{name:`minima`,view:m.nodeMinima,type:`f32`,access:`read`},{name:`maxima`,view:m.nodeMaxima,type:`f32`,access:`read`},{name:`leaves`,view:m.leafIds,type:`u32`,access:`read`},{name:`nearest`,view:o,type:`f32`,access:`read_write`}],declarations:`${R}
const INFINITY_BITS: u32 = 0x7f800000u;
const LAST_FINITE_BITS: u32 = 0x7f7fffffu;
fn vertex(row: u32) -> vec2f {
  return vec2f(positions[positionsOffset + row * 2u], positions[positionsOffset + row * 2u + 1u]);
}
// Expand the rounded incumbent before squaring: sqrt(2) rounds downward in f32.
fn squaredUpperBound(bits: u32) -> ClearanceSquare {
  if (bits >= LAST_FINITE_BITS) { return ClearanceSquare(CLEARANCE_MISSING_BAND, 0.0); }
  let upper = bitcast<f32>(bits + 1u);
  return clearancePointSquare(vec2f(upper, 0.0), vec2f(0.0));
}
fn boxDistance(node: u32, point: vec2f) -> ClearanceSquare {
  let minimum = vec2f(minima[minimaOffset + node * 2u], minima[minimaOffset + node * 2u + 1u]);
  let maximum = vec2f(maxima[maximaOffset + node * 2u], maxima[maximaOffset + node * 2u + 1u]);
  return clearanceBoxSquare(point, minimum, maximum);
}`,body:`let feature = features[featuresOffset + index];
if (feature == 0xffffffffu) { return; }
let point = vertex(index);
if (any((bitcast<vec2u>(point) & vec2u(INFINITY_BITS)) == vec2u(INFINITY_BITS))) { return; }
let base = nearestOffset + index * 4u;
var bestBits = bitcast<u32>(nearest[base]);
var bestPoint = vec2f(nearest[base + 1u], nearest[base + 2u]);
let incumbentPoint = bestPoint;
let incumbentBits = bestBits;
var incumbentIsVertex = false;
var bestPartner = 0xffffffffu;
var bestSquared = squaredUpperBound(bestBits);
var stack: array<u32, 64>;
var depth = 1u;
stack[0] = 0u;
loop {
  if (depth == 0u) { break; }
  depth -= 1u;
  let node = stack[depth];
  if (clearanceSquareBefore(bestSquared, boxDistance(node, point))) { continue; }
  if (node < ${m.internalNodeCount}u) {
    stack[depth] = node * 2u + 1u;
    stack[depth + 1u] = node * 2u + 2u;
    depth += 2u;
    continue;
  }
  let row = leaves[leavesOffset + node - ${m.internalNodeCount}u];
  if (row >= ${u}u || features[featuresOffset + row] != feature) { continue; }
  let candidate = vertex(row);
  let square = clearancePointSquare(point, candidate);
  if (square.band == CLEARANCE_ZERO_BAND) { continue; }
  let bits = bitcast<u32>(clearanceSquareRoot(square));
  if (bits >= INFINITY_BITS) { continue; }
  if (bits == incumbentBits && all(candidate == incumbentPoint)) { incumbentIsVertex = true; }
  if (bits < bestBits || (bits == bestBits && row < bestPartner)) {
    bestBits = bits;
    bestSquared = squaredUpperBound(bits);
    if (clearanceSquareBefore(bestSquared, square)) { bestSquared = square; }
    bestPoint = candidate;
    bestPartner = row;
  }
}
// Keep an interior segment witness when no stored endpoint represents its tied point.
if (bestBits == incumbentBits && !incumbentIsVertex) { bestPoint = incumbentPoint; }
nearest[base] = bitcast<f32>(bestBits);
nearest[base + 1u] = bestPoint.x;
nearest[base + 2u] = bestPoint.y;`})),t.overflow&&p.push(l(e,{id:`${n}-vertex-overflow`,operation:`GPUMinimumClearance`,invocationCount:1,bindings:[{name:`input`,view:m.overflow,type:`u32`,access:`read`},{name:`output`,view:t.overflow,type:`u32`,access:`read_write`}],body:`output[outputOffset]=select(0u,1u,output[outputOffset]!=0u||input[inputOffset]!=0u);`})),p}var V=Object.freeze({...n,measure:`distance`}),H=`GPUMinimumClearance`,U=1024,W=64,G=class{id;props;spatialContext;featureCount;vertexCount;leafCapacity;spatialSort;constructor(n){let r=i(n,[`id`,`spatialContext`,`geometry`,`leafCapacity`,`spatialSort`,`output`]);this.id=r.id??`minimum-clearance`,this.spatialContext=t(this.id,r.spatialContext,V);let o=i(r.output,[`clearances`,`lines`,`vertexIds`,`status`]),l=Object.freeze({...r,geometry:S(r.geometry),output:Object.freeze({...o,status:o.status&&a(this.id,o.status,[`candidateOverflow`])})});this.props=l;let{id:d}=this,{geometry:f}=l;h(f.positions,[`float32x2`],`${d} geometry.positions`),f.kind===`lines`&&f.featureOffsets&&(x(d,f),h(f.featureOffsets,[`uint32`],`${d} geometry.featureOffsets`));let g=f.kind===`lines`?[[`lineOffsets`,f.lineOffsets]]:[[`featureOffsets`,f.featureOffsets],[`polygonOffsets`,f.polygonOffsets],[`ringOffsets`,f.ringOffsets]];for(let[e,t]of g)if(h(t,[`uint32`],`${d} geometry.${e}`),t.length<1)throw Error(`${d} geometry.${e} requires a terminal entry`);if(this.vertexCount=f.positions.length,this.featureCount=(f.kind===`lines`?(f.featureOffsets??f.lineOffsets).length:f.featureOffsets.length)-1,this.featureCount<1)throw Error(`${d} geometry must contain at least one feature`);let{clearances:_,lines:v,vertexIds:y}=l.output;if(!_&&!v&&!y)throw Error(`${d} requires at least one of clearances, lines or vertexIds`);for(let[e,t,n]of[[`clearances`,_,`float32`],[`lines`,v,`float32x4`],[`vertexIds`,y,`uint32`]])if(t&&(h(t,[n],`${d} output.${e}`),t.length!==this.featureCount))throw Error(`${d} output.${e} length must equal the feature count`);let b=l.output.status?.candidateOverflow;if(b!==void 0){let t=`output.status.candidateOverflow`;e(d,b?.format===`uint32`&&b.length===1,`${t} must contain exactly one uint32 row`),h(b,[`uint32`],`${d} ${t}`)}this.spatialSort=l.spatialSort??this.vertexCount>=U,this.leafCapacity=l.leafCapacity??m(Math.max(this.vertexCount,1)),u(d,`leafCapacity`,this.leafCapacity),e(d,this.leafCapacity>=this.vertexCount||!!b,`output.status.candidateOverflow is required when leafCapacity is below geometry.positions.length`);let C={"output.clearances":_,"output.lines":v,"output.vertexIds":y};this.vertexCount>0&&(p(d,C,{"geometry.positions":f.positions}),s(d,C)),c(d,this.getInputViews(),this.getOutputViews()),s(d,{...C,"output.status.candidateOverflow":b},{separateDispatches:!0})}getInputViews(){let{geometry:e}=this.props;return e.kind===`lines`?[e.positions,e.lineOffsets,...e.featureOffsets?[e.featureOffsets]:[]]:[e.positions,e.featureOffsets,e.polygonOffsets,e.ringOffsets]}getOutputViews(){let{clearances:e,lines:t,vertexIds:n,status:r}=this.props.output;return[e,t,n,r?.candidateOverflow]}getCommandNodes(e){let{id:t,props:n,featureCount:i,vertexCount:a,leafCapacity:s,spatialSort:c}=this,{geometry:u}=n,{clearances:p,lines:m,vertexIds:h}=n.output;d(t,e,[...this.getInputViews(),...this.getOutputViews()]),f(t,`geometry.positions rows`,a,y(e.device));let x=[];if(a===0){for(let[r,i]of Object.entries({clearances:p,lines:m,vertexIds:h,candidateOverflow:n.output.status?.candidateOverflow}))i&&x.push(l(e,{id:`${t}-empty-${r}`,operation:H,invocationCount:r===`lines`?i.length*4:i.length,bindings:[{name:`output`,view:i,type:r===`vertexIds`||r===`candidateOverflow`?`u32`:`f32`,access:`read_write`}],body:`output[outputOffset+index]=${r===`vertexIds`?`0xffffffffu`:r===`candidateOverflow`?`0u`:`bitcast<f32>(${r===`clearances`?`0x7f800000`:`0x7fc00000`}u | (index & 0u))`};`}));return x}let S=r(e,`${t}-table`,`uint32`,a*8),C=r(e,`${t}-bounds-minima`,`float32x2`,a),w=r(e,`${t}-bounds-maxima`,`float32x2`,a);x.push(_(e,{id:`${t}-table`,operation:H,geometry:u,table:S,minima:C,maxima:w}));let{bvh:T,nodes:E}=g(e,{id:t,operation:H,minima:C,maxima:w,leafCapacity:s,spatialSort:c});x.push(...E),n.output.status?.candidateOverflow&&x.push(l(e,{id:`${t}-candidate-overflow`,operation:H,variant:`candidate-overflow`,bindings:[{name:`bvhOverflow`,view:T.overflow,type:`u32`,access:`read`},{name:`candidateOverflow`,view:n.output.status.candidateOverflow,type:`u32`,access:`read_write`}],invocationCount:1,body:`candidateOverflow[candidateOverflowOffset] = select(0u, 1u, bvhOverflow[bvhOverflowOffset] != 0u);`}));let D=r(e,`${t}-vertex-features`,`uint32`,a),O=u.kind===`polygons`,k=O?[{name:`ringOffsets`,view:u.ringOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:u.polygonOffsets,type:`u32`,access:`read`},{name:`featureOffsets`,view:u.featureOffsets,type:`u32`,access:`read`}]:[{name:`lineOffsets`,view:u.lineOffsets,type:`u32`,access:`read`},...u.featureOffsets?[{name:`featureOffsets`,view:u.featureOffsets,type:`u32`,access:`read`}]:[]];x.push(l(e,{id:`${t}-vertex-features`,operation:H,variant:`vertex-features`,bindings:[...k,{name:`vertexFeatures`,view:D,type:`u32`,access:`read_write`}],invocationCount:a,declarations:`const SEGMENT_NONE: u32 = ${v}u;
const VERTEX_COUNT: u32 = ${a}u;
${O?`const RING_COUNT: u32 = ${u.ringOffsets.length-1}u;
const POLYGON_COUNT: u32 = ${u.polygonOffsets.length-1}u;
const FEATURE_COUNT: u32 = ${u.featureOffsets.length-1}u;
fn readOffset(kind: u32, row: u32) -> u32 {
  if (kind == 0u) { return ringOffsets[ringOffsetsOffset + row]; }
  if (kind == 1u) { return polygonOffsets[polygonOffsetsOffset + row]; }
  return featureOffsets[featureOffsetsOffset + row];
}`:`const RING_COUNT: u32 = ${u.lineOffsets.length-1}u;
${u.featureOffsets?`const FEATURE_COUNT: u32 = ${u.featureOffsets.length-1}u;`:``}
fn readOffset(kind: u32, row: u32) -> u32 {
  ${u.featureOffsets?`if (kind == 1u) { return featureOffsets[featureOffsetsOffset + row]; }`:``}
  return lineOffsets[lineOffsetsOffset + row];
}`}
// Last row in [0, count) whose offset is at most value, or SEGMENT_NONE.
fn lastAtMost(kind: u32, count: u32, value: u32) -> u32 {
  if (count == 0u || readOffset(kind, 0u) > value) { return SEGMENT_NONE; }
  var low = 0u;
  var high = count;
  while (high - low > 1u) {
    let middle = (low + high) / 2u;
    if (readOffset(kind, middle) <= value) { low = middle; } else { high = middle; }
  }
  return low;
}`,body:`var feature = SEGMENT_NONE;
  let ring = lastAtMost(0u, RING_COUNT, index);
  if (ring != SEGMENT_NONE) {
    let ringStart = readOffset(0u, ring);
    let ringEnd = min(readOffset(0u, ring + 1u), VERTEX_COUNT);
    if (index < ringEnd) {
      ${O?`if (ringEnd - ringStart >= 3u && ring < readOffset(1u, POLYGON_COUNT)) {
        let polygon = lastAtMost(1u, POLYGON_COUNT, ring);
        if (polygon != SEGMENT_NONE && polygon < readOffset(2u, FEATURE_COUNT)) {
          feature = lastAtMost(2u, FEATURE_COUNT, polygon);
        }
      }`:u.featureOffsets?`if (ring < readOffset(1u, FEATURE_COUNT)) { feature = lastAtMost(1u, FEATURE_COUNT, ring); }`:`feature = ring;`}
    }
  }
  vertexFeatures[vertexFeaturesOffset + index] = feature;`}));let A=r(e,`${t}-vertex-nearest`,`float32x4`,a);x.push(l(e,{id:`${t}-probe`,operation:H,variant:`probe`,bindings:[{name:`positions`,view:u.positions,type:`f32`,access:`read`},{name:`rightTable`,view:S,type:`u32`,access:`read`},{name:`nodeMinima`,view:T.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:T.nodeMaxima,type:`f32`,access:`read`},{name:`leafIds`,view:T.leafIds,type:`u32`,access:`read`},{name:`vertexFeatures`,view:D,type:`u32`,access:`read`},{name:`nearest`,view:A,type:`f32`,access:`read_write`}],invocationCount:a,declarations:`const SEGMENT_NONE: u32 = ${v}u;
${o}
${R}
${z}
const VERTEX_COUNT: u32 = ${a}u;
const INTERNAL_NODE_COUNT: u32 = ${T.internalNodeCount}u;
${b(`right`)}
struct Candidate {
  band: i32,
  squaredValue: f32,
  point: vec2f,
}
fn getCandidate(square: ClearanceSquare, point: vec2f) -> Candidate {
  return Candidate(square.band, square.value, point);
}
fn scaledInteriorSegmentCandidate(
  point: vec2f, start: vec2f, end: vec2f, edge: PlanarDistanceVector, side: PlanarDistanceValue
) -> Candidate {
  let lengthSquared = dotPlanarDistanceVectors(edge, edge);
  let ratio = getPlanarDistanceValue(side.significand / lengthSquared.significand,
    side.exponent - lengthSquared.exponent);
  // Subtract the perpendicular displacement from the point to preserve its along-edge
  // coordinate even when the segment endpoints are far away.
  let closestX = addPlanarDistanceValues(getPlanarDistanceValue(point.x, 0),
    multiplyPlanarDistanceValues(edge.y, ratio));
  let closestY = addPlanarDistanceValues(getPlanarDistanceValue(point.y, 0),
    negatePlanarDistanceValue(multiplyPlanarDistanceValues(edge.x, ratio)));
  let closest = vec2f(convertPlanarDistanceValue(closestX), convertPlanarDistanceValue(closestY));
  let square = multiplyPlanarDistanceValues(side, ratio);
  return getCandidate(clearanceScaledSquare(square), clamp(closest, min(start, end), max(start, end)));
}
fn scaledSegmentCandidate(point: vec2f, start: vec2f, end: vec2f) -> Candidate {
  let edge = getPlanarDistanceVector(end, start);
  let offset = getPlanarDistanceVector(point, start);
  let along = dotPlanarDistanceVectors(offset, edge);
  if (along.significand <= 0.0) { return getCandidate(clearancePointSquare(point, start), start); }
  let toEnd = getPlanarDistanceVector(point, end);
  if (dotPlanarDistanceVectors(toEnd, edge).significand >= 0.0) {
    return getCandidate(clearancePointSquare(point, end), end);
  }
  return scaledInteriorSegmentCandidate(point, start, end, edge, getClearanceSegmentSide(start, end, point));
}
// Squared distance from point to the segment (a, b) with a != b, and the closest point.
fn segmentCandidate(point: vec2f, a: vec2f, b: vec2f) -> Candidate {
  if (clearanceCanSubtract(b, a) && clearanceCanSubtract(point, a)) {
    let edge = b - a;
    let offset = point - a;
    if (clearanceCanSquare(clearanceMagnitude(edge)) && clearanceCanSquare(clearanceMagnitude(offset))) {
      let lengthSquared = dot(edge, edge);
      let along = dot(offset, edge);
      if (along <= 0.0) { return getCandidate(clearanceOrdinarySquare(dot(offset, offset)), a); }
      if (along > lengthSquared) { return getCandidate(clearancePointSquare(point, b), b); }
      // A rounded tie can hide a small displacement along the edge from b.
      if (along == lengthSquared) { return scaledSegmentCandidate(point, a, b); }
      let side = edge.x * offset.y - edge.y * offset.x;
      let firstProduct = abs(edge.x * offset.y);
      let secondProduct = abs(edge.y * offset.x);
      // Allow eight unit roundoffs for the two differences, multiply and subtract.
      let sideError = 4.76837158203125e-7 * (firstProduct + secondProduct);
      if (abs(side) <= sideError) {
        let bothProductsZero = (b.x == a.x || point.y == a.y) && (b.y == a.y || point.x == a.x);
        var storedSide = PlanarDistanceValue(0.0, 0);
        if (!bothProductsZero) { storedSide = getClearanceSegmentSide(a, b, point); }
        if (side == 0.0) {
          // Preserve the ordinary projection for an exact zero unless a product may have flushed.
          if (storedSide.significand == 0.0 &&
              (bothProductsZero || firstProduct >= CLEARANCE_FLOAT32_MINIMUM_NORMAL)) {
            return getCandidate(clearanceOrdinarySquare(0.0), a + edge * (along / lengthSquared));
          }
          return scaledInteriorSegmentCandidate(point, a, b, getPlanarDistanceVector(b, a), storedSide);
        }
        // A confirmed determinant keeps the original squared-distance and projection arithmetic.
        let roundedSide = getPlanarDistanceValue(side, 0);
        if (storedSide.significand != roundedSide.significand || storedSide.exponent != roundedSide.exponent) {
          return scaledInteriorSegmentCandidate(point, a, b, getPlanarDistanceVector(b, a), storedSide);
        }
      }
      if (clearanceCanSquare(abs(side))) {
        let sideSquared = side * side;
        if (lengthSquared <= 1.0 || sideSquared >= CLEARANCE_FLOAT32_MINIMUM_NORMAL * lengthSquared) {
          return getCandidate(clearanceOrdinarySquare(sideSquared / lengthSquared),
            a + edge * (along / lengthSquared));
        }
      }
    }
  }
  return scaledSegmentCandidate(point, a, b);
}
// Candidate of one segment row for a vertex: the segment itself, or its other endpoint when the
// vertex is one of its endpoints.
fn rowCandidate(point: vec2f, row: u32) -> Candidate {
  let start = rightStart(row);
  let end = rightEnd(row);
  if (point.x == start.x && point.y == start.y) {
    return getCandidate(clearancePointSquare(point, end), end);
  }
  if (point.x == end.x && point.y == end.y) {
    return getCandidate(clearancePointSquare(point, start), start);
  }
  return segmentCandidate(point, start, end);
}
fn boxDistanceSquared(node: u32, point: vec2f) -> ClearanceSquare {
  let component = node * 2u;
  let minimum = vec2f(nodeMinima[nodeMinimaOffset + component], nodeMinima[nodeMinimaOffset + component + 1u]);
  let maximum = vec2f(nodeMaxima[nodeMaximaOffset + component], nodeMaxima[nodeMaximaOffset + component + 1u]);
  return clearanceBoxSquare(point, minimum, maximum);
}`,body:`let feature = vertexFeatures[vertexFeaturesOffset + index];
  var bestSquared = ClearanceSquare(CLEARANCE_MISSING_BAND, 0.0);
  var bestPoint = vec2f(0.0);
  var bestRow = SEGMENT_NONE;
  let point = vec2f(positions[positionsOffset + index * 2u], positions[positionsOffset + index * 2u + 1u]);
  if (feature != SEGMENT_NONE && isFiniteValue(point.x) && isFiniteValue(point.y)) {
    // Seed the bound with this vertex's own segment and the previous slot (usually the other
    // incident segment). Any valid segment of the same feature is a legitimate candidate, so the
    // result is unchanged; the bound just starts at about the shortest incident edge, which
    // prunes almost the whole tree (including other features' overlapping nodes) up front.
    for (var seed = 0u; seed < 2u; seed++) {
      if (seed == 1u && index == 0u) { break; }
      let seedRow = index - seed;
      if (!rightValid(seedRow) || rightFeature(seedRow) != feature) { continue; }
      let seedCandidate = rowCandidate(point, seedRow);
      let square = ClearanceSquare(seedCandidate.band, seedCandidate.squaredValue);
      if (clearanceSquareBefore(square, bestSquared) ||
          (clearanceSquareEqual(square, bestSquared) && seedRow < bestRow)) {
        bestSquared = square;
        bestPoint = seedCandidate.point;
        bestRow = seedRow;
      }
    }
    // Stack entries carry their box distance, tested when pushed and again when popped.
    var stack: array<u32, 64>;
    var stackLower: array<ClearanceSquare, 64>;
    var depth = 1u;
    stack[0] = 0u;
    stackLower[0] = boxDistanceSquared(0u, point);
    loop {
      if (depth == 0u) { break; }
      depth = depth - 1u;
      let node = stack[depth];
      if (clearanceSquareBefore(bestSquared, stackLower[depth])) { continue; }
      if (node < INTERNAL_NODE_COUNT) {
        let first = node * 2u + 1u;
        let second = first + 1u;
        let firstLower = boxDistanceSquared(first, point);
        let secondLower = boxDistanceSquared(second, point);
        // Push the farther child first so the nearer one is popped next.
        if (!clearanceSquareBefore(secondLower, firstLower)) {
          if (!clearanceSquareBefore(bestSquared, secondLower)) { stack[depth] = second; stackLower[depth] = secondLower; depth = depth + 1u; }
          if (!clearanceSquareBefore(bestSquared, firstLower)) { stack[depth] = first; stackLower[depth] = firstLower; depth = depth + 1u; }
        } else {
          if (!clearanceSquareBefore(bestSquared, firstLower)) { stack[depth] = first; stackLower[depth] = firstLower; depth = depth + 1u; }
          if (!clearanceSquareBefore(bestSquared, secondLower)) { stack[depth] = second; stackLower[depth] = secondLower; depth = depth + 1u; }
        }
        continue;
      }
      let row = leafIds[leafIdsOffset + node - INTERNAL_NODE_COUNT];
      if (row >= VERTEX_COUNT || !rightValid(row) || rightFeature(row) != feature) { continue; }
      let candidate = rowCandidate(point, row);
      let square = ClearanceSquare(candidate.band, candidate.squaredValue);
      if (clearanceSquareBefore(square, bestSquared) ||
          (clearanceSquareEqual(square, bestSquared) && row < bestRow)) {
        bestSquared = square;
        bestPoint = candidate.point;
        bestRow = row;
      }
    }
  }
  let base = nearestOffset + index * 4u;
  nearest[base] = clearanceSquareRoot(bestSquared);
  nearest[base + 1u] = bestPoint.x;
  nearest[base + 2u] = bestPoint.y;
  nearest[base + 3u] = 0.0;`})),u.kind===`lines`&&u.featureOffsets&&x.push(...B(e,{id:t,positions:u.positions,features:D,nearest:A,leafCapacity:s,spatialSort:c,overflow:n.output.status?.candidateOverflow}));let j=r(e,`${t}-feature-state`,`uint32`,i*2);x.push(l(e,{id:`${t}-feature-minimum`,operation:H,variant:`feature-minimum-${u.kind}`,bindings:[...k,{name:`vertexFeatures`,view:D,type:`u32`,access:`read`},{name:`nearest`,view:A,type:`f32`,access:`read`},{name:`featureState`,view:j,type:`u32`,access:`read_write`}],workgroupSize:W,invocationCount:i*W,guardIndex:!1,declarations:`const SEGMENT_NONE: u32 = ${v}u;
const INFINITY_BITS: u32 = 0x7f800000u;
const VERTEX_COUNT: u32 = ${a}u;
const LANE_COUNT: u32 = ${W}u;
${O?`const RING_COUNT: u32 = ${u.ringOffsets.length-1}u;
const POLYGON_COUNT: u32 = ${u.polygonOffsets.length-1}u;
// First vertex row of a feature row (the feature count gives the end), clamped like the offsets.
fn getFeatureStart(row: u32) -> u32 {
  let polygon = min(featureOffsets[featureOffsetsOffset + row], POLYGON_COUNT);
  let ring = min(polygonOffsets[polygonOffsetsOffset + polygon], RING_COUNT);
  return min(ringOffsets[ringOffsetsOffset + ring], VERTEX_COUNT);
}`:`fn getFeatureStart(row: u32) -> u32 {
  return min(lineOffsets[lineOffsetsOffset + ${u.kind===`lines`&&u.featureOffsets?`featureOffsets[featureOffsetsOffset + row]`:`row`}], VERTEX_COUNT);
}`}
var<workgroup> laneBits: array<u32, ${W}>;
var<workgroup> laneRows: array<u32, ${W}>;
// Lexicographic (distance bits, vertex row) order: non-negative f32 values order like their bits.
fn isBefore(bits: u32, row: u32, otherBits: u32, otherRow: u32) -> bool {
  return bits < otherBits || (bits == otherBits && row < otherRow);
}`,body:`let feature = index / LANE_COUNT;
  let isInRange = index < INVOCATION_COUNT;
  var bestBits = 0xffffffffu;
  var bestRow = 0xffffffffu;
  if (isInRange) {
    let begin = getFeatureStart(feature);
    let end = getFeatureStart(feature + 1u);
    for (var vertex = begin + localInvocationIndex; vertex < end; vertex += LANE_COUNT) {
      let bits = bitcast<u32>(nearest[nearestOffset + vertex * 4u]);
      if (vertexFeatures[vertexFeaturesOffset + vertex] == feature && bits < INFINITY_BITS &&
          isBefore(bits, vertex, bestBits, bestRow)) {
        bestBits = bits;
        bestRow = vertex;
      }
    }
  }
  laneBits[localInvocationIndex] = bestBits;
  laneRows[localInvocationIndex] = bestRow;
  workgroupBarrier();
  for (var stride = LANE_COUNT / 2u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      let otherBits = laneBits[localInvocationIndex + stride];
      let otherRow = laneRows[localInvocationIndex + stride];
      if (isBefore(otherBits, otherRow, laneBits[localInvocationIndex], laneRows[localInvocationIndex])) {
        laneBits[localInvocationIndex] = otherBits;
        laneRows[localInvocationIndex] = otherRow;
      }
    }
    workgroupBarrier();
  }
  if (isInRange && localInvocationIndex == 0u) {
    featureState[featureStateOffset + feature * 2u] = laneBits[0];
    featureState[featureStateOffset + feature * 2u + 1u] = laneRows[0];
  }`}));let M=[{name:`positions`,view:u.positions,type:`f32`,access:`read`},{name:`nearest`,view:A,type:`f32`,access:`read`},{name:`featureState`,view:j,type:`u32`,access:`read`}],N=[];return p&&(M.push({name:`clearances`,view:p,type:`f32`,access:`read_write`}),N.push(`clearances[clearancesOffset + index] = select(infinity, nearest[nearestOffset + row * 4u], found);`)),m&&(M.push({name:`lines`,view:m,type:`f32`,access:`read_write`}),N.push(`let lineBase = linesOffset + index * 4u;
  lines[lineBase] = select(notANumber, positions[positionsOffset + row * 2u], found);
  lines[lineBase + 1u] = select(notANumber, positions[positionsOffset + row * 2u + 1u], found);
  lines[lineBase + 2u] = select(notANumber, nearest[nearestOffset + row * 4u + 1u], found);
  lines[lineBase + 3u] = select(notANumber, nearest[nearestOffset + row * 4u + 2u], found);`)),h&&(M.push({name:`vertexIds`,view:h,type:`u32`,access:`read_write`}),N.push(`vertexIds[vertexIdsOffset + index] = rowWord;`)),x.push(l(e,{id:`${t}-write`,operation:H,variant:`write`,bindings:M,invocationCount:i,declarations:`const SEGMENT_NONE: u32 = 0xffffffffu;`,body:`let rowWord = featureState[featureStateOffset + index * 2u + 1u];
  let found = rowWord != SEGMENT_NONE;
  let row = select(0u, rowWord, found);
  // Runtime zeros keep the bit patterns of infinity and NaN from being rejected as constants.
  let infinity = bitcast<f32>(0x7f800000u | (index & 0u));
  let notANumber = bitcast<f32>(0x7fc00000u | (index & 0u));
  ${N.join(`
  `)}`})),x}},K={rows:2,columns:3},q=E({parameters:L,caption:`The tightest spot of each polygon, joined by its witness line.`,createInputs:({seed:e,world:t})=>{let n=A(T(e),t,{...K,irregularity:.5});return{seed:e,world:t,set:n,...F(n,1)}},build(e,t){let n=j(e,t.set),r=e.allocate(`clearances`,`float32`,t.set.count),i=e.allocate(`lines`,`float32x4`,t.set.count);e.graph.add(new G({geometry:{kind:`polygons`,positions:n.positions.view,featureOffsets:n.featureOffsets.view,polygonOffsets:n.polygonOffsets.view,ringOffsets:n.ringOffsets.view},output:{clearances:r.view,lines:i.view}}));let a=e.allocate(`witness-ends`,`float32x2`,t.set.count*2);return N(e,{id:`witness-ends-kernel`,invocationCount:t.set.count,bindings:[{name:`lines`,buffer:i,access:`read`},{name:`ends`,buffer:a,access:`read_write`}],body:`ends[endsOffset + index * 4u] = lines[linesOffset + index * 4u];
  ends[endsOffset + index * 4u + 1u] = lines[linesOffset + index * 4u + 1u];
  ends[endsOffset + index * 4u + 2u] = lines[linesOffset + index * 4u + 2u];
  ends[endsOffset + index * 4u + 3u] = lines[linesOffset + index * 4u + 3u];`}),{outputs:{...n,clearances:r,lines:i,witnessEnds:a},update:e=>{let r=A(T(t.seed),t.world,{...K,irregularity:e.irregularity});k(r,t.drag),t.set=r,M(n,r)}}},interaction:{kind:`drag`,hint:`squeeze a vertex`,rest:({inputs:e,toUnit:t})=>t(P(e)),resolve(e,{inputs:t,outputs:n,peek:r}){let i=I(t,e,0,.3),a=t.drag?.feature??0,o=r(n.clearances),s=r(n.lines);return{rerun:!0,glyphs:[...i.glyphs,...s?[{shape:`line`,from:[s[a*4],s[a*4+1]],to:[s[a*4+2],s[a*4+3]]}]:[]],readout:`clearance ${o?o[a].toFixed(3):`...`}`}}},async afterRun({outputs:e}){let t=await e.clearances.buffer.readAsync();return new Float32Array(t.slice().buffer)},draw:({inputs:e,outputs:t,theme:n,extra:r})=>{let i=r?Array.from(r,(t,n)=>({text:t.toFixed(3),at:[e.set.centers[n*2],e.set.centers[n*2+1]],role:`value`,anchor:`top`,offset:[0,-6]})):[];return[{layer:`polygons`,positions:t.fillVertices,indices:t.fillIndices,owners:t.fillOwners,values:t.clearances,triangleCount:e.set.fillTriangleCount,range:[0,.08]},{layer:`lines`,context:!0,segments:t.outline,count:e.set.outlineCount},{layer:`lines`,segments:t.lines,color:[...n.ink,1],radius:3.2},{layer:`dots`,positions:t.witnessEnds,color:[...n.ink,1],radius:5.5},{layer:`text`,...D({labels:i},O({corner:`bottom-left`,entries:[{label:`witness line: its length is the clearance`,swatch:[...n.ink]}]}))}]}});export{q as default};