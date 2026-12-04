import{i as e,t}from"./line-feature-provenance-KIOyDmdZ.js";import{d as n,n as r,v as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./common-BvC4CAOY.js";import{t as o}from"./gpu-scan-DYqXBYCv.js";import{t as s}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{s as c,u as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{A as u,D as d,O as ee,_ as f,f as p,j as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{m as te,r as h,u as g}from"./wgsl-common-BKrfDSni.js";import{i as ne,n as re}from"./segment-intersection-wgsl-BcBeg4Lu.js";import{t as ie}from"./gpu-segment-intersection-CEH2wonS.js";import{t as ae}from"./bounds-reduction-Clyie4Wg.js";import{r as _,s as v}from"./topology-status-Bc1c6AYr.js";import{b as y}from"./spatial-context-DmS4L1rK.js";var oe=2**22+1,se=`
fn latticeSignOf(value: i32) -> i32 {
  return select(select(0, -1, value < 0), 1, value > 0);
}

fn latticeBigSign(value: array<u32, 6>) -> i32 { return bitcast<i32>(value[0]); }

fn latticeBigZero() -> array<u32, 6> {
  return array<u32, 6>(0u, 0u, 0u, 0u, 0u, 0u);
}

// |value| < 2^31.
fn latticeBigFromI32(value: i32) -> array<u32, 6> {
  let magnitude = u32(abs(value));
  return array<u32, 6>(bitcast<u32>(latticeSignOf(value)), magnitude & 0xffffu, magnitude >> 16u, 0u, 0u, 0u);
}

fn latticeBigNegate(value: array<u32, 6>) -> array<u32, 6> {
  var result = value;
  result[0] = bitcast<u32>(-bitcast<i32>(value[0]));
  return result;
}

// Compares magnitudes (words 1 to 5): -1, 0 or 1.
fn latticeCompareMagnitude(first: array<u32, 6>, second: array<u32, 6>) -> i32 {
  // Parameters are copied to variables before indexing them with a loop index.
  var firstLimbs = first;
  var secondLimbs = second;
  for (var slot = 5u; slot > 0u; slot--) {
    if (firstLimbs[slot] != secondLimbs[slot]) { return select(-1, 1, firstLimbs[slot] > secondLimbs[slot]); }
  }
  return 0;
}

// Compares signed values: -1, 0 or 1.
fn latticeBigCompare(first: array<u32, 6>, second: array<u32, 6>) -> i32 {
  let firstSign = latticeBigSign(first);
  let secondSign = latticeBigSign(second);
  if (firstSign != secondSign) { return select(-1, 1, firstSign > secondSign); }
  if (firstSign == 0) { return 0; }
  let order = latticeCompareMagnitude(first, second);
  return select(-order, order, firstSign > 0);
}

fn latticeBigAdd(first: array<u32, 6>, second: array<u32, 6>) -> array<u32, 6> {
  let firstSign = latticeBigSign(first);
  let secondSign = latticeBigSign(second);
  if (firstSign == 0) { return second; }
  if (secondSign == 0) { return first; }
  var result = latticeBigZero();
  var firstLimbs = first;
  var secondLimbs = second;
  if (firstSign == secondSign) {
    var carry = 0u;
    for (var slot = 1u; slot < 6u; slot++) {
      let total = firstLimbs[slot] + secondLimbs[slot] + carry;
      result[slot] = total & 0xffffu;
      carry = total >> 16u;
    }
    result[0] = first[0];
    return result;
  }
  let order = latticeCompareMagnitude(first, second);
  if (order == 0) { return result; }
  var larger = firstLimbs;
  var smaller = secondLimbs;
  if (order < 0) {
    larger = secondLimbs;
    smaller = firstLimbs;
  }
  var borrow = 0u;
  for (var slot = 1u; slot < 6u; slot++) {
    let difference = larger[slot] + 0x10000u - smaller[slot] - borrow;
    result[slot] = difference & 0xffffu;
    borrow = 1u - (difference >> 16u);
  }
  result[0] = larger[0];
  return result;
}

// value * factor for |factor| < 2^31 (the product must stay below 2^80).
fn latticeBigMultiply(value: array<u32, 6>, factor: i32) -> array<u32, 6> {
  var result = latticeBigZero();
  if (latticeBigSign(value) == 0 || factor == 0) { return result; }
  let magnitude = u32(abs(factor));
  var factorLimbs = array<u32, 2>(magnitude & 0xffffu, magnitude >> 16u);
  var valueLimbs = value;
  for (var factorSlot = 0u; factorSlot < 2u; factorSlot++) {
    var carry = 0u;
    for (var slot = 1u; slot + factorSlot < 6u; slot++) {
      let total = result[slot + factorSlot] + valueLimbs[slot] * factorLimbs[factorSlot] + carry;
      result[slot + factorSlot] = total & 0xffffu;
      carry = total >> 16u;
    }
  }
  result[0] = bitcast<u32>(latticeBigSign(value) * latticeSignOf(factor));
  return result;
}

// Denominator D = cross(b - a, d - c) (words 0 to 5) and numerator N = cross(c - a, d - c) (words
// 6 to 11) of the crossing parameter of segments ab and cd. Coordinates are lattice integers
// (magnitude <= 2^22 + 1).
fn latticeCrossingTerms(a: vec2i, b: vec2i, c: vec2i, d: vec2i) -> array<u32, 12> {
  var left = array<i32, 4>(b.x - a.x, b.y - a.y, c.x - a.x, c.y - a.y);
  var right = array<i32, 4>(d.y - c.y, d.x - c.x, d.y - c.y, d.x - c.x);
  var denominator = latticeBigZero();
  var numerator = latticeBigZero();
  for (var term = 0u; term < 4u; term++) {
    var product = latticeBigMultiply(latticeBigFromI32(left[term]), right[term]);
    if ((term & 1u) == 1u) { product = latticeBigNegate(product); }
    if (term < 2u) { denominator = latticeBigAdd(denominator, product); } else { numerator = latticeBigAdd(numerator, product); }
  }
  var terms = array<u32, 12>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
  for (var slot = 0u; slot < 6u; slot++) {
    terms[slot] = denominator[slot];
    terms[slot + 6u] = numerator[slot];
  }
  return terms;
}

// The crossing point of ab and cd rounded half up to the lattice: per axis the largest integer k
// in the range of the segment with (2 (k - a) - 1) D <= 2 N (b - a), D > 0. Requires D != 0 and a
// crossing on ab (the exact point lies within the range of the segment).
fn latticeRoundedCrossing(a: vec2i, b: vec2i, terms: array<u32, 12>) -> vec2i {
  var denominator = latticeBigZero();
  var numerator = latticeBigZero();
  var termWords = terms;
  for (var slot = 0u; slot < 6u; slot++) {
    denominator[slot] = termWords[slot];
    numerator[slot] = termWords[slot + 6u];
  }
  if (latticeBigSign(denominator) < 0) {
    denominator = latticeBigNegate(denominator);
    numerator = latticeBigNegate(numerator);
  }
  var result = vec2i(0, 0);
  for (var axis = 0u; axis < 2u; axis++) {
    let origin = select(a.y, a.x, axis == 0u);
    let endCoordinate = select(b.y, b.x, axis == 0u);
    var low = min(origin, endCoordinate);
    var high = max(origin, endCoordinate);
    var right = latticeBigZero();
    var middle = low;
    // Step 0 forms 2 N (b - a); every later step tests one candidate. The at most 23 candidate
    // steps of a range below 2^23 fit the 24 steps.
    for (var step = 0u; step < 25u; step++) {
      var multiplicand = denominator;
      var factor = 0i;
      if (step == 0u) {
        multiplicand = numerator;
        factor = 2 * (endCoordinate - origin);
      } else {
        if (low >= high) { break; }
        middle = low + (high - low + 1) / 2;
        factor = 2 * (middle - origin) - 1;
      }
      let product = latticeBigMultiply(multiplicand, factor);
      if (step == 0u) {
        right = product;
      } else if (latticeBigCompare(product, right) <= 0) {
        low = middle;
      } else {
        high = middle - 1;
      }
    }
    if (axis == 0u) { result.x = low; } else { result.y = low; }
  }
  return result;
}

// Signs of cross(b - a, corner - a) for the four corners of the unit square around center, in the
// order bottom-left, top-left, top-right, bottom-right (coordinates doubled so corners are integers).
fn latticeCornerSigns(a: vec2i, b: vec2i, center: vec2i) -> vec4i {
  let edge = b - a;
  var signs = array<i32, 4>(0, 0, 0, 0);
  for (var corner = 0u; corner < 4u; corner++) {
    let cornerX = 2 * center.x + select(1, -1, corner < 2u);
    let cornerY = 2 * center.y + select(-1, 1, corner == 1u || corner == 2u);
    let relativeX = cornerX - 2 * a.x;
    let relativeY = cornerY - 2 * a.y;
    var difference = latticeBigZero();
    for (var term = 0u; term < 2u; term++) {
      var product = latticeBigMultiply(latticeBigFromI32(select(edge.x, edge.y, term == 1u)), select(relativeY, relativeX, term == 1u));
      if (term == 1u) { product = latticeBigNegate(product); }
      difference = latticeBigAdd(difference, product);
    }
    signs[corner] = latticeBigSign(difference);
  }
  return vec4i(signs[0], signs[1], signs[2], signs[3]);
}

// Whether segment ab meets the half-open pixel [center - 1/2, center + 1/2) in x and y, for a
// segment with lattice endpoints that meets the closed square. Only a segment that touches the
// closed square in exactly one top-left, top-right or bottom-right corner misses the half-open
// square (an endpoint is a lattice point, so the segment passes through such a corner and the
// square lies entirely on one side of its line).
fn latticeSegmentMeetsPixel(a: vec2i, b: vec2i, center: vec2i) -> bool {
  let signs = latticeCornerSigns(a, b, center);
  var values = array<i32, 4>(signs.x, signs.y, signs.z, signs.w);
  for (var corner = 1u; corner < 4u; corner++) {
    if (values[corner] != 0) { continue; }
    let cornerX = 2 * center.x + select(1, -1, corner < 2u);
    let cornerY = 2 * center.y + select(-1, 1, corner == 1u || corner == 2u);
    let onSegment = 2 * min(a.x, b.x) <= cornerX && cornerX <= 2 * max(a.x, b.x) &&
      2 * min(a.y, b.y) <= cornerY && cornerY <= 2 * max(a.y, b.y);
    if (!onSegment) { continue; }
    var hasPositive = false;
    var hasNegative = false;
    for (var other = 0u; other < 4u; other++) {
      if (other == corner) { continue; }
      hasPositive = hasPositive || values[other] > 0;
      hasNegative = hasNegative || values[other] < 0;
    }
    if (!(hasPositive && hasNegative)) { return false; }
  }
  return true;
}
`,b=`GPUSnapRoundedNoding`,x=23,S=2**x-1,C=8;function w(e){let t=Math.ceil(Math.log2(e));for(;2**t<e;)t++;for(;2**(t-1)>=e;)t--;return 2**a(t,-126,127)}function T(e,t){return p(e,128)-t}var E=class{id;props;spatialContext;gridCell;constructor(t){this.id=t.id??`snap-rounded-noding`,this.spatialContext=y(this.id,t.spatialContext);let n=r(t,[`id`,`spatialContext`,`lines`,`gridSize`,`intersectionCapacity`,`output`,`spatialSort`,`leafCapacity`]),a=r(n.output,[`endpoints`,`latticeEndpoints`,`lattice`,`sourceFeatureIds`,`sourceRingIds`,`sourceEdgeIds`,`sourceStartParameters`,`sourceEndParameters`,`status`]);_(this.id,a.status,`output.status`);let o=Object.freeze({...n,lines:e(this.id,n.lines),output:Object.freeze({...a,status:r(a.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`uncertainCount`])})});this.props=o;let{id:s}=this,{lines:c,output:l}=o;if(c.kind!==`lines`)throw Error(`${s} lines must be linestring geometry`);if(m(c.positions,[`float32x2`],`${s} lines.positions`),i(c.lineOffsets,`${s} lines.lineOffsets`),c.lineOffsets.length<2||c.positions.length<1)throw Error(`${s} lines require at least one line and one vertex`);if(c.sourceIds&&i(c.sourceIds,`${s} lines.sourceIds`),!Number.isFinite(o.gridSize)||!(o.gridSize>0)||o.gridSize>2**127)throw Error(`${s} gridSize must be finite and positive`);this.gridCell=w(o.gridSize),f(s,`intersectionCapacity`,o.intersectionCapacity),o.leafCapacity!==void 0&&u(s,`leafCapacity`,o.leafCapacity);let d=l.endpoints.length;if(m(l.endpoints,[`float32x4`],`${s} output.endpoints`),m(l.latticeEndpoints,[`float32x4`],`${s} output.latticeEndpoints`),l.latticeEndpoints.length!==d)throw Error(`${s} output.latticeEndpoints length must equal output.endpoints length`);if(m(l.lattice,[`float32`],`${s} output.lattice`),l.lattice.length!==4)throw Error(`${s} output.lattice must contain four rows`);for(let[e,t]of[[`sourceFeatureIds`,l.sourceFeatureIds],[`sourceRingIds`,l.sourceRingIds],[`sourceEdgeIds`,l.sourceEdgeIds]])if(i(t,`${s} output.${e}`),t.length!==d)throw Error(`${s} output.${e} length must equal output.endpoints length`);for(let[e,t]of[[`sourceStartParameters`,l.sourceStartParameters],[`sourceEndParameters`,l.sourceEndParameters]])if(m(t,[`float32`],`${s} output.${e}`),t.length!==d)throw Error(`${s} output.${e} length must equal output.endpoints length`);for(let[e,t]of Object.entries(l.status))if(t&&(i(t,`${s} output.status.${e}`),t.length<1))throw Error(`${s} output.status.${e} must contain one row`);if(!l.status.requiredCount||!l.status.candidateOverflow)throw Error(`${s} output.status requires requiredCount and candidateOverflow`)}getCommandNodes(e){return D(e,this)}};function D(e,r,i){let{id:a,props:u}=r,{lines:f,output:p}=u;d(a,e,[f.positions,f.lineOffsets,f.sourceIds,f.featureOffsets,p.endpoints,p.latticeEndpoints,p.lattice,p.sourceFeatureIds,p.sourceRingIds,p.sourceEdgeIds,p.sourceStartParameters,p.sourceEndParameters,...Object.values(p.status)]);let m=f.positions.length,_=f.lineOffsets.length-1,y=p.endpoints.length,w=u.intersectionCapacity,T=m+w,E=Math.max(y+m,2*T),D=2*E;ee(a,`lines.positions rows`,m,re(e.device)),ee(a,`4 x (lines.positions rows + intersectionCapacity)`,4*T,re(e.device));let O=(t,r,i)=>n(e,`${a}-${t}`,r,i),k=[],ce={name:`positions`,view:f.positions,type:`f32`,access:`read`},le={name:`lineOffsets`,view:f.lineOffsets,type:`u32`,access:`read`},ue=`fn isLineRow(row: u32) -> bool {
  return row >= lineOffsets[lineOffsetsOffset] && row < min(lineOffsets[lineOffsetsOffset + ${_}u], ${m}u);
}`,A=O(`state`,`uint32`,4);k.push(c(e,{id:`${a}-clear-state`,operation:b,variant:`clear-state`,bindings:[{name:`state`,view:A,type:`u32`,access:`read_write`}],invocationCount:4,body:`state[stateOffset + index] = 0u;`}));let de=O(`bounds`,`float32`,4);k.push(...ae(e,{id:a,operation:b,variant:`bounds`,bindings:[ce,le],declarations:`${g}
${ue}
fn readItem(row: u32) -> vec4f {
  let point = vec2f(positions[positionsOffset + row * 2u], positions[positionsOffset + row * 2u + 1u]);
  let valid = isLineRow(row) && isFiniteBits(point.x) && isFiniteBits(point.y);
  return vec4f(point, select(0.0, 1.0, valid), 0.0);
}`,itemCount:m,output:de})),k.push(c(e,{id:`${a}-lattice`,operation:b,variant:`lattice`,bindings:[{name:`bounds`,view:de,type:`f32`,access:`read`},{name:`lattice`,view:p.lattice,type:`f32`,access:`read_write`},{name:`state`,view:A,type:`atomic<u32>`,access:`read_write`}],invocationCount:1,declarations:`${g}
const GRID_CELL: f32 = ${l(r.gridCell)};
// Smallest power of two at least value, for a finite value >= 0 (at least 2^-126).
fn ceilPowerOfTwo(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  let exponent = bits >> 23u;
  if (exponent == 0u) { return 1.17549435e-38; }
  let isExact = (bits & 0x7fffffu) == 0u;
  return bitcast<f32>(select(exponent + 1u, exponent, isExact) << 23u);
}`,body:`let minimum = vec2f(bounds[boundsOffset], bounds[boundsOffset + 1u]);
  let maximum = vec2f(bounds[boundsOffset + 2u], bounds[boundsOffset + 3u]);
  let extent = max(maximum.x - minimum.x, maximum.y - minimum.y);
  var usable = isFiniteBits(extent);
  let extentPower = ceilPowerOfTwo(select(0.0, extent, usable));
  usable = usable && isFiniteBits(extentPower);
  // The cell is also at least 2^-24 of the largest coordinate magnitude (one f32 step there, or
  // of the binade below when the magnitude is a power of two), so every lattice point of the data
  // is a multiple of the cell below 2^24 and therefore an f32 value. Sized from the extent alone,
  // a lattice far from zero is finer than f32: distinct lattice vertices were then written as one
  // world vertex and the output held zero-area rings.
  let magnitude = max(max(abs(minimum.x), abs(minimum.y)), max(abs(maximum.x), abs(maximum.y)));
  // Half the magnitude, so its power of two stays finite up to the largest f32.
  let halfMagnitudePower = ceilPowerOfTwo(select(0.0, 0.5 * magnitude, usable));
  // All operands are powers of two: so is the largest (the grid, 2^-22 of the extent, or 2^-24
  // of the magnitude, written as 2^-23 of its half).
  let cell = select(
    1.0,
    max(max(GRID_CELL, extentPower * 2.384185791015625e-7), halfMagnitudePower * 1.1920928955078125e-7),
    usable);
  let scaled = minimum / cell;
  usable = usable && isFiniteBits(scaled.x) && isFiniteBits(scaled.y);
  // The origin is a multiple of the cell, so the origin (and every lattice offset) is exact.
  let origin = select(vec2f(0.0), floor(scaled) * cell, usable);
  lattice[latticeOffset] = origin.x;
  lattice[latticeOffset + 1u] = origin.y;
  lattice[latticeOffset + 2u] = select(1.0, cell, usable);
  lattice[latticeOffset + 3u] = 0.0;
  if (!usable) { atomicOr(&state[stateOffset], 1u); }`})),i&&k.push(i());let j=O(`lattice-positions`,`float32x2`,m);k.push(c(e,{id:`${a}-snap-vertices`,operation:b,variant:`snap-vertices`,bindings:[ce,le,{name:`lattice`,view:p.lattice,type:`f32`,access:`read`},{name:`latPos`,view:j,type:`f32`,access:`read_write`},{name:`state`,view:A,type:`atomic<u32>`,access:`read_write`}],invocationCount:m,declarations:`${g}
${h}
${ue}
const MAXIMUM_COORDINATE: f32 = ${oe}.0;
// floor((value - origin) / cell + 1/2) without a rounding step: the scaled value, its floor and
// the origin multiple are exact, and only the fraction decides the half.
fn snapAxis(value: f32, originMultiple: f32, cell: f32) -> f32 {
  let scaled = value / cell;
  let base = floor(scaled);
  let fraction = scaled - base;
  return (base - originMultiple) + select(0.0, 1.0, fraction >= 0.5);
}`,body:`let cell = lattice[latticeOffset + 2u];
  let point = vec2f(positions[positionsOffset + index * 2u], positions[positionsOffset + index * 2u + 1u]);
  var snapped = vec2f(getNaN());
  // A padding row (outside every line) stays NaN: no segment uses it, and it is no invalid input.
  let lineRow = isLineRow(index);
  if (lineRow && isFiniteBits(point.x) && isFiniteBits(point.y)) {
    let x = snapAxis(point.x, lattice[latticeOffset] / cell, cell);
    let y = snapAxis(point.y, lattice[latticeOffset + 1u] / cell, cell);
    if (isFiniteBits(x) && isFiniteBits(y) && x >= 0.0 && y >= 0.0 && x <= MAXIMUM_COORDINATE && y <= MAXIMUM_COORDINATE) {
      snapped = vec2f(x, y);
    } else {
      atomicOr(&state[stateOffset], 1u);
    }
  } else if (lineRow) {
    atomicOr(&state[stateOffset], 1u);
  }
  latPos[latPosOffset + index * 2u] = snapped.x;
  latPos[latPosOffset + index * 2u + 1u] = snapped.y;`}));let fe={kind:`lines`,positions:j,lineOffsets:f.lineOffsets},M=`const LINE_COUNT: u32 = ${_}u;
const VERTEX_COUNT: u32 = ${m}u;
const LINE_NONE: u32 = 0xffffffffu;
// The line holding the vertex, or LINE_NONE.
fn lineOfVertex(vertex: u32) -> u32 {
  if (lineOffsets[lineOffsetsOffset] > vertex) { return LINE_NONE; }
  var low = 0u;
  var high = LINE_COUNT;
  while (high - low > 1u) {
    let middle = (low + high) / 2u;
    if (lineOffsets[lineOffsetsOffset + middle] <= vertex) { low = middle; } else { high = middle; }
  }
  if (vertex >= min(lineOffsets[lineOffsetsOffset + low + 1u], VERTEX_COUNT)) { return LINE_NONE; }
  return low;
}`,N=`${te}
const LATTICE_VERTEX_COUNT: u32 = ${m}u;
// The vertex is clamped so that a read of the row after the last vertex stays in range even where a
// caller evaluates both sides of an && (the executed specs' interpreter does).
fn latticeFloat(vertex: u32) -> vec2f {
  let row = min(vertex, LATTICE_VERTEX_COUNT - 1u);
  return vec2f(latPos[latPosOffset + row * 2u], latPos[latPosOffset + row * 2u + 1u]);
}
fn latticePoint(vertex: u32) -> vec2i {
  let point = latticeFloat(vertex);
  return vec2i(i32(point.x), i32(point.y));
}
// Both ends finite and distinct: the segment starting at vertex survives snapping.
fn segmentUsable(vertex: u32) -> bool {
  let start = latticeFloat(vertex);
  let end = latticeFloat(vertex + 1u);
  return !isNanBits(start.x) && !isNanBits(start.y) && !isNanBits(end.x) && !isNanBits(end.y) &&
    (start.x != end.x || start.y != end.y);
}`,P=O(`keys-x`,`uint32`,T),F=O(`keys-y`,`uint32`,T);k.push(c(e,{id:`${a}-mark-vertices`,operation:b,variant:`mark-vertices`,bindings:[{name:`latPos`,view:j,type:`f32`,access:`read`},{name:`lineOffsets`,view:f.lineOffsets,type:`u32`,access:`read`},{name:`keysX`,view:P,type:`u32`,access:`read_write`},{name:`keysY`,view:F,type:`u32`,access:`read_write`},{name:`state`,view:A,type:`atomic<u32>`,access:`read_write`}],invocationCount:m,declarations:`${M}
${N}
const KEY_SENTINEL: u32 = ${S}u;`,body:`let line = lineOfVertex(index);
  var hot = false;
  if (line != LINE_NONE) {
    let lineStart = lineOffsets[lineOffsetsOffset + line];
    let lineEnd = min(lineOffsets[lineOffsetsOffset + line + 1u], VERTEX_COUNT);
    let hasNext = index + 1u < lineEnd && segmentUsable(index);
    let hasPrevious = index > lineStart && segmentUsable(index - 1u);
    hot = hasNext || hasPrevious;
    if (hasNext) { atomicAdd(&state[stateOffset + 1u], 1u); }
  }
  let point = latticePoint(index);
  keysX[keysXOffset + index] = select(KEY_SENTINEL, u32(point.x), hot);
  keysY[keysYOffset + index] = select(KEY_SENTINEL, u32(point.y), hot);`}));let I=O(`crossing-left`,`uint32`,w),L=O(`crossing-right`,`uint32`,w),R=O(`crossing-count`,`uint32`,1),z=O(`crossing-overflow`,`uint32`,1),B=O(`crossing-candidate-overflow`,`uint32`,1),pe=O(`crossing-required`,`uint32`,1),V=O(`crossing-kinds`,`uint32`,w),H=p.status.uncertainCount??O(`uncertain-count`,`uint32`,1);k.push(...new ie({id:`${a}-crossings`,left:fe,spatialSort:u.spatialSort,leafCapacity:u.leafCapacity,output:{pairs:{leftRows:I,rightRows:L,status:{count:R,overflow:z,candidateOverflow:B,requiredCount:pe}},kinds:V,status:{uncertainCount:H}}}).getCommandNodes(e));let U=O(`crossing-terms`,`uint32`,w*C),me=[{name:`pairLeft`,view:I,type:`u32`,access:`read`},{name:`pairRight`,view:L,type:`u32`,access:`read`},{name:`pairCount`,view:R,type:`u32`,access:`read`},{name:`kinds`,view:V,type:`u32`,access:`read`},{name:`latPos`,view:j,type:`f32`,access:`read`}],he=`${se}
${N.replace(/fn segmentUsable[\s\S]*$/,``)}
const KIND_PROPER: u32 = ${ne.proper}u;
fn isProperPair(row: u32) -> bool {
  return row < min(pairCount[pairCountOffset], ${w}u) && kinds[kindsOffset + row] == KIND_PROPER;
}`;k.push(c(e,{id:`${a}-crossing-terms`,operation:b,variant:`crossing-terms`,bindings:[...me,{name:`termWords`,view:U,type:`u32`,access:`read_write`}],invocationCount:w,declarations:he,body:`var found = array<u32, 12>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
  if (isProperPair(index)) {
    let left = pairLeft[pairLeftOffset + index];
    let right = pairRight[pairRightOffset + index];
    found = latticeCrossingTerms(latticePoint(left), latticePoint(left + 1u), latticePoint(right), latticePoint(right + 1u));
  }
  // Sign and three limbs (below 2^48) of the denominator, then of the numerator.
  let base = termWordsOffset + index * ${C}u;
  for (var slot = 0u; slot < 4u; slot++) {
    termWords[base + slot] = found[slot];
    termWords[base + 4u + slot] = found[6u + slot];
  }`}),c(e,{id:`${a}-round-crossings`,operation:b,variant:`round-crossings`,bindings:[...me,{name:`termWords`,view:U,type:`u32`,access:`read`},{name:`keysX`,view:P,type:`u32`,access:`read_write`},{name:`keysY`,view:F,type:`u32`,access:`read_write`}],invocationCount:w,declarations:`${he}
const KEY_SENTINEL: u32 = ${S}u;
fn readTerms(index: u32) -> array<u32, 12> {
  let base = termWordsOffset + index * ${C}u;
  var terms = array<u32, 12>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
  for (var slot = 0u; slot < 4u; slot++) {
    terms[slot] = termWords[base + slot];
    terms[6u + slot] = termWords[base + 4u + slot];
  }
  return terms;
}`,body:`var keyX = KEY_SENTINEL;
  var keyY = KEY_SENTINEL;
  if (isProperPair(index)) {
    let left = pairLeft[pairLeftOffset + index];
    let rounded = latticeRoundedCrossing(latticePoint(left), latticePoint(left + 1u), readTerms(index));
    keyX = u32(rounded.x);
    keyY = u32(rounded.y);
  }
  keysX[keysXOffset + ${m}u + index] = keyX;
  keysY[keysYOffset + ${m}u + index] = keyY;`}));let ge=O(`row-ids`,`uint32`,T),_e=s(e,{id:`${a}-hot-sort`,algorithm:`radix`,operation:b,indices:ge,indicesAreIdentity:!0,keys:[{view:P,keyBits:x},{view:F,keyBits:x}]}),ve=_e.sortedIndices,W=O(`hot-flags`,`uint32`,T),G=O(`hot-scan`,`uint32`,T),K=O(`hot`,`uint32x2`,T);k.push(c(e,{id:`${a}-row-ids`,operation:b,variant:`row-ids`,bindings:[{name:`rowIds`,view:ge,type:`u32`,access:`read_write`}],invocationCount:T,body:`rowIds[rowIdsOffset + index] = index;`}),..._e.nodes,c(e,{id:`${a}-unique-hot`,operation:b,variant:`unique-hot`,bindings:[{name:`hotOrder`,view:ve,type:`u32`,access:`read`},{name:`keysX`,view:P,type:`u32`,access:`read`},{name:`keysY`,view:F,type:`u32`,access:`read`},{name:`hotFlags`,view:W,type:`u32`,access:`read_write`}],invocationCount:T,declarations:`const KEY_SENTINEL: u32 = ${S}u;`,body:`let row = hotOrder[hotOrderOffset + index];
  var unique = keysX[keysXOffset + row] != KEY_SENTINEL;
  if (unique && index > 0u) {
    let previous = hotOrder[hotOrderOffset + index - 1u];
    unique = keysX[keysXOffset + previous] != keysX[keysXOffset + row] ||
      keysY[keysYOffset + previous] != keysY[keysYOffset + row];
  }
  hotFlags[hotFlagsOffset + index] = select(0u, 1u, unique);`}),...new o({id:`${a}-hot-scan`,input:W,output:G,mode:`inclusive`}).getCommandNodes(e),c(e,{id:`${a}-compact-hot`,operation:b,variant:`compact-hot`,bindings:[{name:`hotOrder`,view:ve,type:`u32`,access:`read`},{name:`keysX`,view:P,type:`u32`,access:`read`},{name:`keysY`,view:F,type:`u32`,access:`read`},{name:`hotFlags`,view:W,type:`u32`,access:`read`},{name:`hotScan`,view:G,type:`u32`,access:`read`},{name:`hot`,view:K,type:`u32`,access:`read_write`}],invocationCount:T,body:`if (hotFlags[hotFlagsOffset + index] == 0u) { return; }
  let row = hotOrder[hotOrderOffset + index];
  let pixel = hotScan[hotScanOffset + index] - 1u;
  hot[hotOffset + pixel * 2u] = keysX[keysXOffset + row];
  hot[hotOffset + pixel * 2u + 1u] = keysY[keysYOffset + row];`}));let ye=O(`diagonal-positions`,`float32x2`,4*T),be=O(`diagonal-offsets`,`uint32`,2*T+1);k.push(c(e,{id:`${a}-build-diagonals`,operation:b,variant:`build-diagonals`,bindings:[{name:`hot`,view:K,type:`u32`,access:`read`},{name:`hotScan`,view:G,type:`u32`,access:`read`},{name:`diagonalPositions`,view:ye,type:`f32`,access:`read_write`},{name:`diagonalOffsets`,view:be,type:`u32`,access:`read_write`}],invocationCount:T,declarations:h,body:`diagonalOffsets[diagonalOffsetsOffset + index * 2u] = index * 4u;
  diagonalOffsets[diagonalOffsetsOffset + index * 2u + 1u] = index * 4u + 2u;
  if (index + 1u == ${T}u) { diagonalOffsets[diagonalOffsetsOffset + index * 2u + 2u] = ${4*T}u; }
  let isPixel = index < hotScan[hotScanOffset + ${T-1}u];
  let nan = getNaN();
  let center = vec2f(f32(hot[hotOffset + index * 2u]), f32(hot[hotOffset + index * 2u + 1u]));
  // Diagonals bottom-left to top-right and top-left to bottom-right. Half-integers are exact.
  var corners = array<vec2f, 4>(
    center + vec2f(-0.5, -0.5), center + vec2f(0.5, 0.5),
    center + vec2f(-0.5, 0.5), center + vec2f(0.5, -0.5));
  for (var corner = 0u; corner < 4u; corner++) {
    let point = select(vec2f(nan), corners[corner], isPixel);
    diagonalPositions[diagonalPositionsOffset + (index * 4u + corner) * 2u] = point.x;
    diagonalPositions[diagonalPositionsOffset + (index * 4u + corner) * 2u + 1u] = point.y;
  }`}));let q=O(`candidate-left`,`uint32`,D),J=O(`candidate-right`,`uint32`,D),xe=O(`candidate-count`,`uint32`,1),Se=O(`candidate-overflow`,`uint32`,1),Ce=O(`incidence-candidate-overflow`,`uint32`,1),we=O(`candidate-required`,`uint32`,1);k.push(...new ie({id:`${a}-incidence`,left:fe,right:{kind:`lines`,positions:ye,lineOffsets:be},output:{pairs:{leftRows:q,rightRows:J,status:{count:xe,overflow:Se,candidateOverflow:Ce,requiredCount:we}}}}).getCommandNodes(e));let Y=O(`candidate-flags`,`uint32`,D),X=O(`candidate-scan`,`uint32`,D),Te=O(`incidence-segments`,`uint32`,E),Ee=O(`incidence-pixels`,`uint32`,E);k.push(c(e,{id:`${a}-filter-candidates`,operation:b,variant:`filter-candidates`,bindings:[{name:`pairLeft`,view:q,type:`u32`,access:`read`},{name:`pairRight`,view:J,type:`u32`,access:`read`},{name:`pairCount`,view:xe,type:`u32`,access:`read`},{name:`latPos`,view:j,type:`f32`,access:`read`},{name:`hot`,view:K,type:`u32`,access:`read`},{name:`candidateFlags`,view:Y,type:`u32`,access:`read_write`}],invocationCount:D,declarations:`${se}
${N.replace(/fn segmentUsable[\s\S]*$/,``)}`,body:`var keep = false;
  if (index < min(pairCount[pairCountOffset], ${D}u)) {
    let segment = pairLeft[pairLeftOffset + index];
    let pixel = pairRight[pairRightOffset + index] >> 2u;
    var duplicate = false;
    if (index > 0u) {
      duplicate = pairLeft[pairLeftOffset + index - 1u] == segment &&
        (pairRight[pairRightOffset + index - 1u] >> 2u) == pixel;
    }
    if (!duplicate) {
      let center = vec2i(i32(hot[hotOffset + pixel * 2u]), i32(hot[hotOffset + pixel * 2u + 1u]));
      keep = latticeSegmentMeetsPixel(latticePoint(segment), latticePoint(segment + 1u), center);
    }
  }
  candidateFlags[candidateFlagsOffset + index] = select(0u, 1u, keep);`}),...new o({id:`${a}-candidate-scan`,input:Y,output:X,mode:`inclusive`}).getCommandNodes(e),c(e,{id:`${a}-scatter-incidences`,operation:b,variant:`scatter-incidences`,bindings:[{name:`pairLeft`,view:q,type:`u32`,access:`read`},{name:`pairRight`,view:J,type:`u32`,access:`read`},{name:`candidateScan`,view:X,type:`u32`,access:`read`},{name:`incidenceSegments`,view:Te,type:`u32`,access:`read_write`},{name:`incidencePixels`,view:Ee,type:`u32`,access:`read_write`}],invocationCount:D,body:`let slot = candidateScan[candidateScanOffset + index];
  var before = 0u;
  if (index > 0u) { before = candidateScan[candidateScanOffset + index - 1u]; }
  if (slot == before || slot > ${E}u) { return; }
  incidenceSegments[incidenceSegmentsOffset + slot - 1u] = pairLeft[pairLeftOffset + index];
  incidencePixels[incidencePixelsOffset + slot - 1u] = pairRight[pairRightOffset + index] >> 2u;`}));let Z=O(`ordered-segments`,`uint32`,E),De=O(`ordered-pixels`,`uint32`,E),Oe=`fn incidenceTotal() -> u32 { return min(candidateScan[candidateScanOffset + ${D-1}u], ${E}u); }`;k.push(c(e,{id:`${a}-order-incidences`,operation:b,variant:`order-incidences`,bindings:[{name:`candidateScan`,view:X,type:`u32`,access:`read`},{name:`incidenceSegments`,view:Te,type:`u32`,access:`read`},{name:`incidencePixels`,view:Ee,type:`u32`,access:`read`},{name:`hot`,view:K,type:`u32`,access:`read`},{name:`latPos`,view:j,type:`f32`,access:`read`},{name:`orderedSegments`,view:Z,type:`u32`,access:`read_write`},{name:`orderedPixels`,view:De,type:`u32`,access:`read_write`}],invocationCount:E,declarations:`${N.replace(/fn segmentUsable[\s\S]*$/,``)}
${Oe}
// Key of an incidence row for the binary searches: the segment (mode 0, 1) or the pixel x (2, 3).
fn rowKey(row: u32, mode: u32) -> u32 {
  if (mode < 2u) { return incidenceSegments[incidenceSegmentsOffset + row]; }
  return hot[hotOffset + incidencePixels[incidencePixelsOffset + row] * 2u];
}
// First row in [first, last) whose key is at least searchKey (even mode) or above it (odd mode).
fn searchRows(first: u32, last: u32, mode: u32, searchKey: u32) -> u32 {
  var low = first;
  var high = last;
  while (low < high) {
    let middle = (low + high) / 2u;
    let key = rowKey(middle, mode);
    let before = select(key < searchKey, key <= searchKey, (mode & 1u) == 1u);
    if (before) { low = middle + 1u; } else { high = middle; }
  }
  return low;
}`,body:`let total = incidenceTotal();
  if (index >= total) { return; }
  let segment = incidenceSegments[incidenceSegmentsOffset + index];
  let groupStart = searchRows(0u, total, 0u, segment);
  let groupEnd = searchRows(groupStart, total, 1u, segment);
  let x = rowKey(index, 2u);
  let runStart = searchRows(groupStart, groupEnd, 2u, x);
  let runEnd = searchRows(runStart, groupEnd, 3u, x);
  let start = latticePoint(segment);
  let end = latticePoint(segment + 1u);
  var before = groupEnd - runEnd;
  if (end.x >= start.x) { before = runStart - groupStart; }
  var offset = runEnd - 1u - index;
  if (end.y >= start.y) { offset = index - runStart; }
  let targetRow = groupStart + before + offset;
  orderedSegments[orderedSegmentsOffset + targetRow] = segment;
  orderedPixels[orderedPixelsOffset + targetRow] = incidencePixels[incidencePixelsOffset + index];`}));let ke=O(`piece-flags`,`uint32`,E),Ae=O(`piece-scan`,`uint32`,E);k.push(c(e,{id:`${a}-flag-pieces`,operation:b,variant:`flag-pieces`,bindings:[{name:`candidateScan`,view:X,type:`u32`,access:`read`},{name:`orderedSegments`,view:Z,type:`u32`,access:`read`},{name:`pieceFlags`,view:ke,type:`u32`,access:`read_write`}],invocationCount:E,declarations:Oe,body:`let total = incidenceTotal();
  var isPiece = false;
  if (index + 1u < total) {
    isPiece = orderedSegments[orderedSegmentsOffset + index] == orderedSegments[orderedSegmentsOffset + index + 1u];
  }
  pieceFlags[pieceFlagsOffset + index] = select(0u, 1u, isPiece);`}),...new o({id:`${a}-piece-scan`,input:ke,output:Ae,mode:`inclusive`}).getCommandNodes(e));let Q=`// Output row of piece i, or NONE when it is not a piece or beyond the capacity.
const OUTPUT_CAPACITY: u32 = ${y}u;
const ROW_NONE: u32 = 0xffffffffu;
fn pieceRow(index: u32) -> u32 {
  let scan = pieceScan[pieceScanOffset + index];
  var before = 0u;
  if (index > 0u) { before = pieceScan[pieceScanOffset + index - 1u]; }
  if (scan == before || scan > OUTPUT_CAPACITY) { return ROW_NONE; }
  return scan - 1u;
}`,$={name:`pieceScan`,view:Ae,type:`u32`,access:`read`},je=f.sourceIds&&!f.featureOffsets?[{name:`inputSourceIds`,view:f.sourceIds,type:`u32`,access:`read`}]:[];return k.push(c(e,{id:`${a}-initialize`,operation:b,variant:`initialize`,bindings:[{name:`endpoints`,view:p.endpoints,type:`f32`,access:`read_write`},{name:`latticeEndpoints`,view:p.latticeEndpoints,type:`f32`,access:`read_write`},{name:`sourceFeatureIds`,view:p.sourceFeatureIds,type:`u32`,access:`read_write`},{name:`sourceRingIds`,view:p.sourceRingIds,type:`u32`,access:`read_write`},{name:`sourceEdgeIds`,view:p.sourceEdgeIds,type:`u32`,access:`read_write`},{name:`startParameters`,view:p.sourceStartParameters,type:`f32`,access:`read_write`},{name:`endParameters`,view:p.sourceEndParameters,type:`f32`,access:`read_write`}],invocationCount:y,body:`let endpoint = index * 4u;
  for (var component = 0u; component < 4u; component++) {
    endpoints[endpointsOffset + endpoint + component] = 0.0;
    latticeEndpoints[latticeEndpointsOffset + endpoint + component] = 0.0;
  }
  sourceFeatureIds[sourceFeatureIdsOffset + index] = ${v}u;
  sourceRingIds[sourceRingIdsOffset + index] = ${v}u;
  sourceEdgeIds[sourceEdgeIdsOffset + index] = ${v}u;
  startParameters[startParametersOffset + index] = 0.0;
  endParameters[endParametersOffset + index] = 0.0;`}),c(e,{id:`${a}-write-geometry`,operation:b,variant:`write-geometry`,bindings:[$,{name:`orderedPixels`,view:De,type:`u32`,access:`read`},{name:`hot`,view:K,type:`u32`,access:`read`},{name:`lattice`,view:p.lattice,type:`f32`,access:`read`},{name:`latticeEndpoints`,view:p.latticeEndpoints,type:`f32`,access:`read_write`},{name:`endpoints`,view:p.endpoints,type:`f32`,access:`read_write`}],invocationCount:E,declarations:Q,body:`let row = pieceRow(index);
  if (row == ROW_NONE) { return; }
  let first = orderedPixels[orderedPixelsOffset + index];
  let second = orderedPixels[orderedPixelsOffset + index + 1u];
  let firstCenter = vec2f(f32(hot[hotOffset + first * 2u]), f32(hot[hotOffset + first * 2u + 1u]));
  let secondCenter = vec2f(f32(hot[hotOffset + second * 2u]), f32(hot[hotOffset + second * 2u + 1u]));
  let origin = vec2f(lattice[latticeOffset], lattice[latticeOffset + 1u]);
  let cell = lattice[latticeOffset + 2u];
  // World position origin + k * cell: k * cell is exact (power-of-two scaling), the sum rounds once.
  let world = array<vec2f, 2>(origin + firstCenter * cell, origin + secondCenter * cell);
  let base = row * 4u;
  latticeEndpoints[latticeEndpointsOffset + base] = firstCenter.x;
  latticeEndpoints[latticeEndpointsOffset + base + 1u] = firstCenter.y;
  latticeEndpoints[latticeEndpointsOffset + base + 2u] = secondCenter.x;
  latticeEndpoints[latticeEndpointsOffset + base + 3u] = secondCenter.y;
  endpoints[endpointsOffset + base] = world[0].x;
  endpoints[endpointsOffset + base + 1u] = world[0].y;
  endpoints[endpointsOffset + base + 2u] = world[1].x;
  endpoints[endpointsOffset + base + 3u] = world[1].y;`}),c(e,{id:`${a}-write-provenance`,operation:b,variant:`write-provenance`,bindings:[$,{name:`orderedSegments`,view:Z,type:`u32`,access:`read`},{name:`lineOffsets`,view:f.lineOffsets,type:`u32`,access:`read`},...je,{name:`sourceFeatureIds`,view:p.sourceFeatureIds,type:`u32`,access:`read_write`},{name:`sourceRingIds`,view:p.sourceRingIds,type:`u32`,access:`read_write`},{name:`sourceEdgeIds`,view:p.sourceEdgeIds,type:`u32`,access:`read_write`}],invocationCount:E,declarations:`${Q}
${M}`,body:`let row = pieceRow(index);
  if (row == ROW_NONE) { return; }
  let segment = orderedSegments[orderedSegmentsOffset + index];
  let line = lineOfVertex(segment);
  sourceFeatureIds[sourceFeatureIdsOffset + row] = ${f.sourceIds&&!f.featureOffsets?`inputSourceIds[inputSourceIdsOffset + line]`:`line`};
  sourceRingIds[sourceRingIdsOffset + row] = line;
  sourceEdgeIds[sourceEdgeIdsOffset + row] = segment;`}),c(e,{id:`${a}-write-parameters`,operation:b,variant:`write-parameters`,bindings:[$,{name:`latPos`,view:j,type:`f32`,access:`read`},{name:`latticeEndpoints`,view:p.latticeEndpoints,type:`f32`,access:`read`},{name:`sourceEdgeIds`,view:p.sourceEdgeIds,type:`u32`,access:`read`},{name:`startParameters`,view:p.sourceStartParameters,type:`f32`,access:`read_write`},{name:`endParameters`,view:p.sourceEndParameters,type:`f32`,access:`read_write`}],invocationCount:E,declarations:`${Q}
${N.replace(/fn segmentUsable[\s\S]*$/,``)}`,body:`let row = pieceRow(index);
  if (row == ROW_NONE) { return; }
  let segment = sourceEdgeIds[sourceEdgeIdsOffset + row];
  let start = latticeFloat(segment);
  let delta = latticeFloat(segment + 1u) - start;
  let lengthSquared = dot(delta, delta);
  let base = row * 4u;
  let first = vec2f(latticeEndpoints[latticeEndpointsOffset + base], latticeEndpoints[latticeEndpointsOffset + base + 1u]);
  let second = vec2f(latticeEndpoints[latticeEndpointsOffset + base + 2u], latticeEndpoints[latticeEndpointsOffset + base + 3u]);
  startParameters[startParametersOffset + row] = clamp(dot(first - start, delta) / lengthSquared, 0.0, 1.0);
  endParameters[endParametersOffset + row] = clamp(dot(second - start, delta) / lengthSquared, 0.0, 1.0);`})),k.push(c(e,{id:`${a}-status-candidates`,operation:b,variant:`status-candidates`,bindings:[{name:`crossingOverflow`,view:z,type:`u32`,access:`read`},{name:`incidenceOverflow`,view:Se,type:`u32`,access:`read`},{name:`crossingCandidateOverflow`,view:B,type:`u32`,access:`read`},{name:`incidenceCandidateOverflow`,view:Ce,type:`u32`,access:`read`},{name:`candidateScan`,view:X,type:`u32`,access:`read`},{name:`state`,view:A,type:`u32`,access:`read`},{name:`uncertainCount`,view:H,type:`u32`,access:`read_write`},{name:`candidateOverflow`,view:p.status.candidateOverflow,type:`u32`,access:`read_write`}],invocationCount:1,body:`candidateOverflow[candidateOverflowOffset] =
    select(0u, 1u, crossingOverflow[crossingOverflowOffset] != 0u || incidenceOverflow[incidenceOverflowOffset] != 0u || crossingCandidateOverflow[crossingCandidateOverflowOffset] != 0u || incidenceCandidateOverflow[incidenceCandidateOverflowOffset] != 0u || candidateScan[candidateScanOffset + ${D-1}u] > ${E}u || state[stateOffset] != 0u || uncertainCount[uncertainCountOffset] != 0u);`}),c(e,{id:`${a}-status`,operation:b,variant:`status`,bindings:[{name:`candidateScan`,view:X,type:`u32`,access:`read`},{name:`state`,view:A,type:`u32`,access:`read`},{name:`count`,view:p.status.count,type:`u32`,access:`read_write`},{name:`requiredCount`,view:p.status.requiredCount,type:`u32`,access:`read_write`},{name:`overflow`,view:p.status.overflow,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const OUTPUT_CAPACITY: u32 = ${y}u;`,body:`let incidences = candidateScan[candidateScanOffset + ${D-1}u];
  let segments = min(state[stateOffset + 1u], incidences);
  let required = incidences - segments;
  requiredCount[requiredCountOffset] = required;
  count[countOffset] = min(required, OUTPUT_CAPACITY);
  overflow[overflowOffset] = select(0u, 1u, required > OUTPUT_CAPACITY);`})),f.featureOffsets&&k.push(t(e,{id:`${a}-feature-provenance`,geometry:f,partRows:p.sourceRingIds,featureIds:p.sourceFeatureIds,count:p.status.count})),k}export{T as n,D as r,E as t};