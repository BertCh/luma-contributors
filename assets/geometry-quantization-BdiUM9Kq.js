import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,I as n,N as r,_ as i,j as a,v as o,w as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as l,s as u}from"./spatial-context-DmS4L1rK.js";import{d,n as f,r as p}from"./construction-snapshot-DoJVhTks.js";import{a as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./binary-search-wgsl-KqEjkes6.js";import{d as g,s as _,t as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as y}from"./gpu-line-simplification-7u1V8XqZ.js";import{t as b}from"./gpu-coverage-simplification-CqZ0u5st.js";import{t as x}from"./exact-geometry-wgsl-CRlROAfp.js";import{n as S}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as C}from"./scaled-planar-distance-wgsl-BTfGg91B.js";import{p as w,r as T}from"./wgsl-common-BKrfDSni.js";import{t as E}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as D}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{t as O}from"./half-up-rounding-C17gEbUF.js";import{t as k}from"./validate-writable-import-handles-G4nkyxoD.js";import{t as ee}from"./gpu-scan-DYqXBYCv.js";import{n as A}from"./define-run-CmSjKmXo.js";import{M as j,N as M}from"./pointer-overlay-BrluZLp7.js";import{rp as N}from"./entry-preview-BpX85BBF.js";import{l as P,n as F,r as I,t as L}from"./lines-Dx6x66hs.js";var R=32767,z=Object.freeze({point:0,line:1,shell:2,hole:3}),B=2**20,V=2**-20;function H(e){return Math.ceil((e+1)/7)}function te(t){let n=`GPUGeometryQuantization`,{extent:r,tolerances:a}=t;i(n,`extent length`,r.length,4,4),i(n,`tolerances length`,a.length,1,4);let o=new Float32Array(4+a.length);for(let[e,t]of r.entries())c(n,`extent[${e}]`,t,-B,B),o[e]=t;for(let t=0;t<2;t++)e(n,Math.fround(o[t+2]-o[t])>=V,`extent axis ${t} span must be at least ${V} in float32`);for(let[e,t]of a.entries())c(n,`tolerances[${e}]`,t,0),o[4+e]=t;return o}var U=`
const DISTANCE_SENTINEL: f32 = ${4*B}.0;
struct BoundarySegments {
  count: u32,
  segments: array<vec4f, MAXIMUM_FEATURE_VERTICES>
}
struct EdgeProfile {
  endpoints: vec4f,
  tangent: vec2f,
  edgeLength: f32,
  splits: vec2f
}
fn nearestBoundaryDistanceAbove(point: vec2f, boundary: ptr<function, BoundarySegments>,
    threshold: f32) -> f32 {
  var nearest = DISTANCE_SENTINEL;
  for (var segment = 0u; segment < (*boundary).count; segment++) {
    let edge = (*boundary).segments[segment];
    nearest = min(nearest, getPlanarPointSegmentDistance(point, edge.xy, edge.zw));
    // The exact nearest distance cannot improve the caller's maximum once one edge is close.
    if (nearest <= threshold) { break; }
  }
  return nearest;
}
fn getEdgeProfile(edge: vec4f, relativeEdge: vec4f, direction: vec2f) -> EdgeProfile {
  let displacement = edge.zw - edge.xy;
  let scale = max(abs(displacement.x), abs(displacement.y));
  if (scale == 0.0) {
    return EdgeProfile(relativeEdge, vec2f(0.0), 0.0, vec2f(0.0));
  }
  let scaledDirection = displacement / scale;
  let lengthScale = length(scaledDirection);
  let tangent = scaledDirection / lengthScale;
  let edgeLength = scale * lengthScale;
  let slope = dot(direction, tangent);
  var splits = vec2f(0.0);
  if (slope != 0.0) {
    let first = dot(relativeEdge.xy, tangent) / slope;
    let second = dot(relativeEdge.zw, tangent) / slope;
    splits = clamp(vec2f(min(first, second), max(first, second)), vec2f(0.0), vec2f(1.0));
  }
  return EdgeProfile(relativeEdge, tangent, edgeLength, splits);
}
fn distanceRegime(profile: EdgeProfile, point: vec2f) -> u32 {
  if (dot(point - profile.endpoints.xy, profile.tangent) <= 0.0) { return 0u; }
  if (dot(point - profile.endpoints.zw, profile.tangent) >= 0.0) { return 2u; }
  return 1u;
}
fn residualVector(profile: EdgeProfile, regime: u32, point: vec2f) -> vec2f {
  let fromStart = point - profile.endpoints.xy;
  if (regime == 0u) { return fromStart; }
  if (regime == 2u) { return point - profile.endpoints.zw; }
  let normal = vec2f(-profile.tangent.y, profile.tangent.x);
  return vec2f(dot(fromStart, normal), 0.0);
}
fn residualScale(first: vec2f, second: vec2f) -> f32 {
  let magnitude = max(abs(first), abs(second));
  return max(magnitude.x, magnitude.y);
}
fn quadraticRoots(quadratic: f32, linear: f32, constantTerm: f32) -> vec2f {
  if (quadratic == 0.0) {
    if (linear == 0.0) { return vec2f(-1.0); }
    return vec2f(-constantTerm / linear, -1.0);
  }
  let discriminant = linear * linear - 4.0 * quadratic * constantTerm;
  if (discriminant < 0.0) { return vec2f(-1.0); }
  let radical = sqrt(discriminant);
  let numerator = -0.5 * (linear + select(-radical, radical, linear >= 0.0));
  if (numerator == 0.0) { return vec2f(0.0, -1.0); }
  return vec2f(numerator / quadratic, constantTerm / numerator);
}
fn evaluateCrossings(first: EdgeProfile, second: EdgeProfile, direction: vec2f,
    opposing: ptr<function, BoundarySegments>, best: f32) -> f32 {
  let firstBounds = vec4f(0.0, first.splits, 1.0);
  let secondBounds = vec4f(0.0, second.splits, 1.0);
  var maximum = best;
  var firstPiece = 0u;
  var secondPiece = 0u;
  // The two sorted four-boundary lists have at most five nonempty pairwise overlaps.
  while (firstPiece < 3u && secondPiece < 3u) {
    let firstEnd = firstBounds[firstPiece + 1u];
    let secondEnd = secondBounds[secondPiece + 1u];
    let lower = max(firstBounds[firstPiece], secondBounds[secondPiece]);
    let upper = min(firstEnd, secondEnd);
    if (lower < upper) {
      let midpoint = direction * (0.5 * (upper + lower));
      let firstRegime = distanceRegime(first, midpoint);
      let secondRegime = distanceRegime(second, midpoint);
      let lowerPoint = direction * lower;
      let upperPoint = direction * upper;
      let firstStart = residualVector(first, firstRegime, lowerPoint);
      let firstStop = residualVector(first, firstRegime, upperPoint);
      let secondStart = residualVector(second, secondRegime, lowerPoint);
      let secondStop = residualVector(second, secondRegime, upperPoint);
      let scale = max(residualScale(firstStart, firstStop), residualScale(secondStart, secondStop));
      if (scale > 0.0) {
        // Compare squared residuals on the overlap, using a fresh parameter in [0,1].
        let start = firstStart / scale;
        let otherStart = secondStart / scale;
        let change = firstStop / scale - start;
        let otherChange = secondStop / scale - otherStart;
        let startDifference = start - otherStart;
        let changeDifference = change - otherChange;
        let roots = quadraticRoots(
          dot(changeDifference, change + otherChange),
          2.0 * (dot(startDifference, change) + dot(otherStart, changeDifference)),
          dot(startDifference, start + otherStart));
        for (var root = 0u; root < 2u; root++) {
          if (roots[root] > 0.0 && roots[root] < 1.0) {
            let ratio = lower + roots[root] * (upper - lower);
            let point = direction * ratio;
            let distanceToFirst = getPlanarPointSegmentDistance(
              point, first.endpoints.xy, first.endpoints.zw);
            if (distanceToFirst > maximum) {
              maximum = max(maximum, nearestBoundaryDistanceAbove(point, opposing, maximum));
            }
          }
        }
      }
    }
    firstPiece += u32(firstEnd <= secondEnd);
    secondPiece += u32(secondEnd <= firstEnd);
  }
  return maximum;
}
fn edgeDirectedMaximum(edge: vec4f, opposing: ptr<function, BoundarySegments>) -> f32 {
  if (all(edge.xy == edge.zw)) { return nearestBoundaryDistanceAbove(edge.xy, opposing, 0.0); }
  for (var segment = 0u; segment < (*opposing).count; segment++) {
    let other = (*opposing).segments[segment];
    if (all(edge == other) || all(edge == other.zwxy)) { return 0.0; }
  }
  var maximum = max(nearestBoundaryDistanceAbove(edge.xy, opposing, 0.0),
    nearestBoundaryDistanceAbove(edge.zw, opposing, 0.0));
  // Keep evaluation local to the source edge so its interior can be represented even
  // when its world-coordinate endpoints are adjacent float32 values.
  var localBoundary: BoundarySegments;
  localBoundary.count = (*opposing).count;
  var profiles: array<EdgeProfile, MAXIMUM_FEATURE_VERTICES>;
  let direction = edge.zw - edge.xy;
  for (var segment = 0u; segment < localBoundary.count; segment++) {
    let other = (*opposing).segments[segment];
    let shifted = vec4f(other.xy - edge.xy, other.zw - edge.xy);
    localBoundary.segments[segment] = shifted;
    profiles[segment] = getEdgeProfile(other, shifted, direction);
  }
  for (var first = 0u; first < localBoundary.count; first++) {
    let profile = profiles[first];
    for (var split = 0u; split < 2u; split++) {
      let ratio = profile.splits[split];
      if (ratio > 0.0 && ratio < 1.0) {
        maximum = max(maximum, nearestBoundaryDistanceAbove(
          direction * ratio, &localBoundary, maximum));
      }
    }
    for (var second = first + 1u; second < localBoundary.count; second++) {
      maximum = evaluateCrossings(profile, profiles[second], direction, &localBoundary, maximum);
    }
  }
  return maximum;
}
fn measureDirectedError(source: ptr<function, BoundarySegments>,
    opposing: ptr<function, BoundarySegments>) -> f32 {
  var maximum = 0.0;
  for (var segment = 0u; segment < (*source).count; segment++) {
    maximum = max(maximum, edgeDirectedMaximum((*source).segments[segment], opposing));
  }
  return maximum;
}
`,ne=`
fn readBoundary(startPart: u32, endPart: u32, decoded: bool,
    boundary: ptr<function, BoundarySegments>) {
  (*boundary).count = 0u;
  for (var part = startPart; part < endPart; part++) {
    let start = readPartOffset(part, decoded);
    let end = readPartOffset(part + 1u, decoded);
    var previous = readVertex(start, decoded);
    if (end == start + 1u) {
      (*boundary).segments[(*boundary).count] = vec4f(previous, previous);
      (*boundary).count++;
    }
    for (var row = start + 1u; row < end; row++) {
      let next = readVertex(row, decoded);
      (*boundary).segments[(*boundary).count] = vec4f(previous, next);
      (*boundary).count++;
      previous = next;
    }
  }
}
`,W=`
${w}
const COORDINATE_LIMIT: f32 = ${B}.0;
fn isCodecPosition(point: vec2f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y) &&
    all(abs(point) <= vec2f(COORDINATE_LIMIT));
}
`,G=W,K=`
fn isCoveragePosition(point: vec2f) -> bool {
  let magnitude = bitcast<vec2u>(point) & vec2u(0x7fffffffu);
  return all((magnitude == vec2u(0u)) | (magnitude >= vec2u(0x00800000u)));
}
`,q=`
${W}
const MINIMUM_GRID_SPAN: f32 = ${V};
fn readExtentMinimum() -> vec2f {
  return vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]);
}
fn readExtentMaximum() -> vec2f {
  return vec2f(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
}
fn validExtent(minimum: vec2f, maximum: vec2f) -> bool {
  return isCodecPosition(minimum) && isCodecPosition(maximum) &&
    all(maximum - minimum >= vec2f(MINIMUM_GRID_SPAN));
}
`,re=`
const POINT_PART: u32 = ${z.point}u;
const LINE_PART: u32 = ${z.line}u;
const SHELL_PART: u32 = ${z.shell}u;
const HOLE_PART: u32 = ${z.hole}u;
const MAXIMUM_FEATURE_VERTICES: u32 = 32u;
`,J=`
const VERTEX_COUNT_BITS: u32 = 15u;
const VERTEX_COUNT_MASK: u32 = ${R}u;
const STAGING_WORDS_PER_VERTEX: u32 = 3u;
fn vertexPrefix(packedCount: u32) -> u32 {
  return packedCount & VERTEX_COUNT_MASK;
}
fn wordPrefix(packedCount: u32) -> u32 {
  return packedCount >> VERTEX_COUNT_BITS;
}
`,ie=`
${q}
${re}
${K}
fn readSourcePosition(row: u32) -> vec2f {
  let word = positionsOffset + row * 2u;
  return vec2f(positions[word], positions[word + 1u]);
}
fn featureIsUsable(feature: u32) -> bool {
  let minimum = readExtentMinimum();
  let maximum = readExtentMaximum();
  if (!validExtent(minimum, maximum)) { return false; }
  for (var level = 0u; level < LEVEL_COUNT; level++) {
    let tolerance = parameters[parametersOffset + 4u + level];
    if (!isFiniteValue(tolerance) || tolerance < 0.0) { return false; }
  }

  let startPart = featureOffsets[featureOffsetsOffset + feature];
  let endPart = featureOffsets[featureOffsetsOffset + feature + 1u];
  let startVertex = partOffsets[partOffsetsOffset + startPart];
  let endVertex = partOffsets[partOffsetsOffset + endPart];
  if (endVertex - startVertex > MAXIMUM_FEATURE_VERTICES) { return false; }
  for (var part = startPart; part < endPart; part++) {
    let kind = partKinds[partKindsOffset + part];
    if (COVERAGE_SIMPLIFICATION &&
        kind != select(HOLE_PART, SHELL_PART, part == startPart)) { return false; }
    let first = partOffsets[partOffsetsOffset + part];
    let end = partOffsets[partOffsetsOffset + part + 1u];
    let size = end - first;
    if (kind == POINT_PART) {
      if (size != 1u) { return false; }
    } else if (kind == LINE_PART) {
      if (size < 2u) { return false; }
    } else if (kind == SHELL_PART || kind == HOLE_PART) {
      if (size < 4u || any(readSourcePosition(first) != readSourcePosition(end - 1u))) {
        return false;
      }
    } else {
      return false;
    }
  }
  for (var row = startVertex; row < endVertex; row++) {
    let point = readSourcePosition(row);
    if (!isCodecPosition(point) || any(point < minimum) || any(point > maximum) ||
        (COVERAGE_SIMPLIFICATION && !isCoveragePosition(point))) {
      return false;
    }
  }
  return true;
}
`,ae=`
${q}
${O}
fn compareCodecCell(value: f32, minimum: f32, maximum: f32, twiceBoundary: i32) -> i32 {
  var positive: array<u32, 10>;
  var negative: array<u32, 10>;
  let twiceMaximum = 2 * i32(GRID_MAXIMUM);
  // Compare 2M(x-min) with (2k+1)(max-min) using the original operands.
  gridRoundTerm(&positive, &negative, value, twiceMaximum);
  gridRoundTerm(&positive, &negative, minimum, twiceBoundary - twiceMaximum);
  gridRoundTerm(&positive, &negative, maximum, -twiceBoundary);
  for (var word = 9; word >= 0; word--) {
    if (positive[u32(word)] > negative[u32(word)]) { return 1; }
    if (positive[u32(word)] < negative[u32(word)]) { return -1; }
  }
  return 0;
}
fn quantizeAxis(value: f32, minimum: f32, maximum: f32) -> u32 {
  if (value <= minimum) { return 0u; }
  if (value >= maximum) { return GRID_MAXIMUM; }
  let scaled = clamp((value - minimum) / (maximum - minimum), 0.0, 1.0) * f32(GRID_MAXIMUM);
  var cell = clamp(i32(roundHalfUp(scaled)), 0, i32(GRID_MAXIMUM));
  // At 16 bits the f32 quotient is well within one cell. Allow four corrections
  // as in roundGridHalfUp for the rounded arithmetic that only seeds the search.
  for (var correction = 0u; correction < 4u; correction++) {
    if (cell > 0 && compareCodecCell(value, minimum, maximum, 2 * cell - 1) < 0) {
      cell--;
    } else if (cell < i32(GRID_MAXIMUM) &&
        compareCodecCell(value, minimum, maximum, 2 * cell + 1) >= 0) {
      cell++;
    } else { break; }
  }
  return u32(cell);
}
`,oe=`
${re}
${J}
override VARINT_BYTE_LIMIT: u32;
struct WordWriter {
  cursor: u32,
  pendingWord: u32
}
fn appendVarint(base: u32, writer: ptr<function, WordWriter>, difference: i32) {
  var remaining = (bitcast<u32>(difference) << 1u) ^ bitcast<u32>(difference >> 31u);
  for (var byteIndex = 0u; byteIndex < VARINT_BYTE_LIMIT; byteIndex++) {
    let continuation = remaining >= 128u;
    let octet = (remaining & 127u) | select(0u, 128u, continuation);
    let cursor = (*writer).cursor;
    let lane = cursor & 3u;
    (*writer).pendingWord |= octet << (8u * lane);
    (*writer).cursor = cursor + 1u;
    if (lane == 3u) {
      stagingWords[stagingWordsOffset + base + cursor / 4u] = (*writer).pendingWord;
      (*writer).pendingWord = 0u;
    }
    if (!continuation) { break; }
    remaining >>= 7u;
  }
}
`,se=`
const COVERAGE_STREAM_ESCAPE: u32 = 0x0080u;
const COVERAGE_STREAM_TAG: u32 = 0x020080u;
const COVERAGE_STREAM_HEADER_BYTES: u32 = 3u;
`,ce=`
fn codecFloatKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  return select(0x80000000u + magnitude, 0x80000000u - magnitude, (bits >> 31u) != 0u);
}
fn codecFloatBits(key: u32) -> u32 {
  if (key < 0x80000000u) { return 0x80000000u | (0x80000000u - key); }
  return key - 0x80000000u;
}
fn compareCodecDecodedMidpoint(first: u32, second: u32, minimum: f32, maximum: f32,
    value: i32) -> i32 {
  var positive: array<u32, 10>;
  var negative: array<u32, 10>;
  let denominator = i32(GRID_MAXIMUM);
  // Sign of denominator * (first + second) - 2 * ((denominator - value) * min + value * max).
  gridRoundTerm(&positive, &negative, bitcast<f32>(codecFloatBits(first)), denominator);
  gridRoundTerm(&positive, &negative, bitcast<f32>(codecFloatBits(second)), denominator);
  gridRoundTerm(&positive, &negative, minimum, -2 * (denominator - value));
  gridRoundTerm(&positive, &negative, maximum, -2 * value);
  for (var word = 9; word >= 0; word--) {
    if (positive[u32(word)] > negative[u32(word)]) { return 1; }
    if (positive[u32(word)] < negative[u32(word)]) { return -1; }
  }
  return 0;
}
fn dequantizeCoverageAxis(value: i32, minimum: f32, maximum: f32) -> f32 {
  if (value == 0) { return minimum; }
  if (value == i32(GRID_MAXIMUM)) { return maximum; }
  var lower = codecFloatKey(minimum);
  var upper = codecFloatKey(maximum);
  var key = codecFloatKey(clamp(
    minimum + (f32(value) / f32(GRID_MAXIMUM)) * (maximum - minimum), minimum, maximum));
  // One approximate seed, then at most 32 bisections of the ordered binary32 keys.
  // Midpoint ties belong to the even significand. Interior zero has one key (+0).
  for (var step = 0u; step < 33u && lower < upper; step++) {
    let odd = (codecFloatBits(key) & 1u) != 0u;
    if (key > lower) {
      let comparison = compareCodecDecodedMidpoint(key - 1u, key, minimum, maximum, value);
      if (comparison > 0 || (comparison == 0 && odd)) {
        upper = key - 1u;
        key = lower + (upper - lower) / 2u;
        continue;
      }
    }
    if (key < upper) {
      let comparison = compareCodecDecodedMidpoint(key, key + 1u, minimum, maximum, value);
      if (comparison < 0 || (comparison == 0 && odd)) {
        lower = key + 1u;
        key = lower + (upper - lower) / 2u;
        continue;
      }
    }
    break;
  }
  return bitcast<f32>(codecFloatBits(key));
}
`,le=`
${q}
override VARINT_BYTE_LIMIT: u32;
struct DecodedDelta {
  valid: bool,
  difference: i32
}
fn readVarint(base: u32, byteCount: u32, cursor: ptr<function, u32>) -> DecodedDelta {
  var value = 0u;
  for (var byteIndex = 0u; byteIndex < VARINT_BYTE_LIMIT; byteIndex++) {
    let byteOffset = *cursor;
    if (byteOffset >= byteCount) { break; }
    let packed = codecWords[codecWordsOffset + base + byteOffset / 4u];
    let octet = (packed >> ((byteOffset & 3u) * 8u)) & 255u;
    *cursor = byteOffset + 1u;
    value |= (octet & 127u) << (7u * byteIndex);
    if ((octet & 128u) == 0u) {
      let valid = (byteIndex == 0u || octet != 0u) && value <= 2u * GRID_MAXIMUM;
      return DecodedDelta(valid, i32(value >> 1u) ^ -i32(value & 1u));
    }
  }
  return DecodedDelta(false, 0);
}
fn dequantizeAxis(value: i32, minimum: f32, maximum: f32) -> f32 {
  if (value == 0) { return minimum; }
  if (value == i32(GRID_MAXIMUM)) { return maximum; }
  return clamp(minimum + (f32(value) / f32(GRID_MAXIMUM)) * (maximum - minimum),
    minimum, maximum);
}
`,ue=`
${le}
${se}
${O}
${ce}
`,de=`
${re}
${T}
${C}
${E}
${D}
struct CodecSum {
  value: f32,
  correction: f32
}
struct GeometryMeasures {
  area: CodecSum,
  perimeter: CodecSum
}
fn addCodecTerm(sum: CodecSum, term: f32) -> CodecSum {
  let rounded = sum.value + term;
  return CodecSum(rounded, sum.correction + getAdditionRoundingError(sum.value, term, rounded));
}
fn addCodecProduct(sum: CodecSum, first: f32, second: f32) -> CodecSum {
  let product = first * second;
  let next = addCodecTerm(sum, product);
  return CodecSum(next.value, next.correction + getMultiplicationRoundingError(first, second, product));
}
fn addMeasureChange(change: CodecSum, original: CodecSum, rebuilt: CodecSum) -> CodecSum {
  // First cancel high parts, then pass the original residuals to the accumulator.
  let difference = rebuilt.value - original.value;
  let subtractionError = getAdditionRoundingError(rebuilt.value, -original.value, difference);
  let withDifference = addCodecTerm(change, difference);
  let withSubtractionError = addCodecTerm(withDifference, subtractionError);
  let withRebuiltResidual = addCodecTerm(withSubtractionError, rebuilt.correction);
  return addCodecTerm(withRebuiltResidual, -original.correction);
}
fn readPartOffset(part: u32, decoded: bool) -> u32 {
  if (decoded) { return decodedOffsets[decodedOffsetsOffset + part]; }
  return partOffsets[partOffsetsOffset + part];
}
fn readVertex(row: u32, decoded: bool) -> vec2f {
  if (decoded) {
    let word = decodedPositionsOffset + 2u * row;
    return vec2f(decodedPositions[word], decodedPositions[word + 1u]);
  }
  let word = positionsOffset + 2u * row;
  return vec2f(positions[word], positions[word + 1u]);
}
fn measurePart(part: u32, decoded: bool) -> GeometryMeasures {
  let start = readPartOffset(part, decoded);
  let end = readPartOffset(part + 1u, decoded);
  let kind = partKinds[partKindsOffset + part];
  let isRing = kind == SHELL_PART || kind == HOLE_PART;
  var previous = readVertex(start, decoded);
  var areaSum = CodecSum(0.0, 0.0);
  var lengthSum = CodecSum(0.0, 0.0);
  for (var row = start + 1u; row < end; row++) {
    let point = readVertex(row, decoded);
    let edgeLength = getPlanarPointSegmentDistance(point, previous, previous);
    lengthSum = addCodecTerm(lengthSum, edgeLength);
    if (isRing) {
      // Accumulate each shoelace product and its residual separately. The ring's
      // repeated closing vertex supplies its last edge.
      areaSum = addCodecProduct(areaSum, previous.x, point.y);
      areaSum = addCodecProduct(areaSum, -previous.y, point.x);
    }
    previous = point;
  }
  let negative = areaSum.value + areaSum.correction < 0.0;
  let areaScale = select(0.5, -0.5, negative != (kind == HOLE_PART));
  return GeometryMeasures(
    CodecSum(areaScale * areaSum.value, areaScale * areaSum.correction), lengthSum);
}
${U}
${ne}
`,Y=`

fn sourcePoint(row: u32) -> vec2f {
  let word = positionsOffset + 2u * row;
  return vec2f(positions[word], positions[word + 1u]);
}

const NO_EDGE: u32 = 0xffffffffu;
fn sourceRing(row: u32) -> u32 { return sourceLinks[sourceLinksOffset + 4u * row]; }
fn sourcePrevious(row: u32) -> u32 { return sourceLinks[sourceLinksOffset + 4u * row + 1u]; }
fn sourceNext(row: u32) -> u32 { return sourceLinks[sourceLinksOffset + 4u * row + 2u]; }
fn sourceComponent(row: u32) -> u32 { return sourceLinks[sourceLinksOffset + 4u * row + 3u]; }
`,fe=Y,X=`
${Y}
const TOPOLOGY_UNCERTIFIED: u32 = 1u;
const MAXIMUM_FEATURE_VERTICES: u32 = 32u;
fn snappedPoint(row: u32) -> vec2f {
  let word = snappedPositionsOffset + 2u * row;
  return vec2f(snappedPositions[word], snappedPositions[word + 1u]);
}
fn routeNext(row: u32, route: u32) -> u32 {
  if (route == 0u) { return candidateNext[candidateNextOffset + row]; }
  // MIXED_ROUTE
  return sourceNext(row);
}
`;function pe(e){return e.replace(`// MIXED_ROUTE`,`if (route == 2u) { return mixedNext[mixedNextOffset + row]; }`)}var me=`
${Y}
override VERTEX_COUNT: u32;

// Keep point contacts and junctions even when the coverage simplifier didn't mark them.
// A coincident row can disappear only along a shared through-chain (same two neighbours).
fn isCoverageJunction(row: u32) -> bool {
  let point = sourcePoint(row);
  let previous = sourcePoint(sourcePrevious(row));
  let following = sourcePoint(sourceNext(row));
  for (var other = 0u; other < VERTEX_COUNT; other++) {
    if (sourceRing(row) == sourceRing(other) || sourceNext(other) == NO_EDGE ||
        any(point != sourcePoint(other))) { continue; }
    let otherPrevious = sourcePoint(sourcePrevious(other));
    let otherFollowing = sourcePoint(sourceNext(other));
    let same = all(previous == otherPrevious) && all(following == otherFollowing);
    let reversed = all(previous == otherFollowing) && all(following == otherPrevious);
    if (!same && !reversed) { return true; }
  }
  return false;
}
`,he=`
${X}
${S}
${x}
${K}

fn inEdgeBox(point: vec2f, first: vec2f, second: vec2f) -> bool {
  return all(point >= min(first, second)) && all(point <= max(first, second));
}

// A coincident shortcut is a shared edge only if both source walks used the same edge chain.
fn sameSourceChain(first: u32, firstEnd: u32, second: u32, secondEnd: u32,
    reversed: bool) -> bool {
  var left = first;
  var right = second;
  for (var step = 0u; step < MAXIMUM_FEATURE_VERTICES; step++) {
    if (any(sourcePoint(left) != sourcePoint(right))) { return false; }
    if (left == firstEnd || right == secondEnd) {
      return left == firstEnd && right == secondEnd;
    }
    left = sourceNext(left);
    right = select(sourceNext(right), sourcePrevious(right), reversed);
  }
  return false;
}

fn segmentPairIsSafe(first: u32, firstEnd: u32, second: u32, secondEnd: u32) -> bool {
  let firstStartPoint = snappedPoint(first);
  let firstEndPoint = snappedPoint(firstEnd);
  let secondStartPoint = snappedPoint(second);
  let secondEndPoint = snappedPoint(secondEnd);
  if (!isCoveragePosition(firstStartPoint) || !isCoveragePosition(firstEndPoint) ||
      !isCoveragePosition(secondStartPoint) || !isCoveragePosition(secondEndPoint) ||
      all(firstStartPoint == firstEndPoint) || all(secondStartPoint == secondEndPoint)) {
    return false;
  }
  if (first == second) { return true; }
  if (any(max(firstStartPoint, firstEndPoint) < min(secondStartPoint, secondEndPoint)) ||
      any(max(secondStartPoint, secondEndPoint) < min(firstStartPoint, firstEndPoint))) { return true; }

  let firstRows = vec4u(first, first, firstEnd, firstEnd);
  let secondRows = vec4u(second, secondEnd, second, secondEnd);
  var contacts = 0u;
  var contact = 0u;
  for (var corner = 0u; corner < 4u; corner++) {
    let left = firstRows[corner];
    let right = secondRows[corner];
    if (all(snappedPoint(left) == snappedPoint(right))) {
      if (any(sourcePoint(left) != sourcePoint(right))) { return false; }
      if (sourceRing(first) == sourceRing(second) && left != right) { return false; }
      contacts++;
      contact = corner;
    }
  }
  if (contacts == 2u) {
    let reversed = all(firstStartPoint == secondEndPoint);
    return sourceRing(first) != sourceRing(second) && sameSourceChain(first, firstEnd,
      select(second, secondEnd, reversed), select(secondEnd, second, reversed), reversed);
  }

  let exact = exactOrientSigns(4u,
    array<vec2f, 4>(firstStartPoint, firstStartPoint, secondStartPoint, secondStartPoint),
    array<vec2f, 4>(firstEndPoint, firstEndPoint, secondEndPoint, secondEndPoint),
    array<vec2f, 4>(secondStartPoint, secondEndPoint, firstStartPoint, firstEndPoint));
  if (exact.uncertain) { return false; }
  if (contacts == 1u) {
    let left = firstRows[contact];
    let right = secondRows[contact];
    let newSign = select(exact.signs.y, exact.signs.x, right == secondEnd);
    if (newSign == 0) {
      let commonPoint = snappedPoint(left);
      let leftPoint = select(firstStartPoint, firstEndPoint, left == first);
      let rightPoint = select(secondStartPoint, secondEndPoint, right == second);
      if (inEdgeBox(leftPoint, commonPoint, rightPoint) ||
          inEdgeBox(rightPoint, commonPoint, leftPoint)) { return false; }
    }
    return true;
  }
  let signs = exact.signs;
  if (signs.x * signs.y < 0 && signs.z * signs.w < 0) { return false; }
  return !((signs.x == 0 && inEdgeBox(secondStartPoint, firstStartPoint, firstEndPoint)) ||
    (signs.y == 0 && inEdgeBox(secondEndPoint, firstStartPoint, firstEndPoint)) ||
    (signs.z == 0 && inEdgeBox(firstStartPoint, secondStartPoint, secondEndPoint)) ||
    (signs.w == 0 && inEdgeBox(firstEndPoint, secondStartPoint, secondEndPoint)));
}
`,ge=`
${X}
${S}
${x}

// Split the circle at the reference ray and its antipode. Use component signs to distinguish
// same-direction and opposite collinear rays without a rounded dot product.
fn angularHalf(point: vec2f, reference: vec2f, ray: vec2f, side: i32) -> i32 {
  if (side != 0) { return i32(side < 0); }
  if (reference.x != point.x) { return i32((reference.x > point.x) != (ray.x > point.x)); }
  return i32((reference.y > point.y) != (ray.y > point.y));
}

fn junctionPairIsSafe(first: u32, firstEnd: u32, second: u32, secondEnd: u32, route: u32) -> bool {
  let leftRows = vec2u(first, firstEnd);
  let rightRows = vec2u(second, secondEnd);
  for (var endpoints = 0u; endpoints < 4u; endpoints++) {
    let leftSide = endpoints / 2u;
    let rightSide = endpoints % 2u;
    let left = leftRows[leftSide];
    let right = rightRows[rightSide];
    if (any(sourcePoint(left) != sourcePoint(right))) { continue; }
    let origin = sourcePoint(left);
    // The lowest retained occurrence's outgoing edge gives every ray pair the same cut.
    var reference = min(left, right);
    for (var row = 0u; row < reference; row++) {
      if (all(sourcePoint(row) == origin) && routeNext(row, route) != NO_EDGE) {
        reference = row;
        break;
      }
    }
    var orders = vec2i(0);
    for (var check = 0u; check < 2u; check++) {
      let source = check == 0u;
      var point = snappedPoint(left);
      var baseline = snappedPoint(routeNext(reference, route));
      var leftRay = snappedPoint(leftRows[1u - leftSide]);
      var rightRay = snappedPoint(rightRows[1u - rightSide]);
      if (source) {
        point = origin;
        baseline = sourcePoint(sourceNext(reference));
        leftRay = sourcePoint(select(sourceNext(left), sourcePrevious(left), leftSide == 1u));
        rightRay = sourcePoint(select(sourceNext(right), sourcePrevious(right), rightSide == 1u));
      }
      let exact = exactOrientSigns(3u,
        array<vec2f, 4>(point, point, point, point),
        array<vec2f, 4>(baseline, baseline, leftRay, leftRay),
        array<vec2f, 4>(leftRay, rightRay, rightRay, rightRay));
      if (exact.uncertain) { return false; }
      let leftHalf = angularHalf(point, baseline, leftRay, exact.signs.x);
      let rightHalf = angularHalf(point, baseline, rightRay, exact.signs.y);
      orders[check] = select(rightHalf - leftHalf, exact.signs.z, leftHalf == rightHalf);
    }
    if (orders.x != orders.y) { return false; }
  }
  return true;
}
`,_e=`
${X}
fn auditPoint(row: u32, source: bool) -> vec2f {
  if (source) { return sourcePoint(row); }
  return snappedPoint(row);
}

`,ve=`
${_e}
${S}
// A simple ring's turn at its lexicographically smallest vertex gives its orientation.
// The segment audit independently rejects overlaps, self-intersections and zero-length edges.
fn ringOrientation(first: u32, route: u32, source: bool) -> i32 {
  var smallest = first;
  var previousSmallest = first;
  var row = first;
  var count = 0u;
  for (var step = 0u; step < MAXIMUM_FEATURE_VERTICES; step++) {
    let next = routeNext(row, select(route, 1u, source));
    if (next == NO_EDGE) { return 0; }
    let point = auditPoint(next, source);
    let minimum = auditPoint(smallest, source);
    if (point.x < minimum.x || (point.x == minimum.x && point.y < minimum.y) || next == smallest) {
      smallest = next;
      previousSmallest = row;
    }
    count++;
    if (next == first) { break; }
    row = next;
  }
  if (count < 3u) { return 0; }
  let following = routeNext(smallest, select(route, 1u, source));
  return orientSign(auditPoint(previousSmallest, source), auditPoint(smallest, source),
    auditPoint(following, source));
}

`,ye=`
${_e}
${S}
${x}

fn ringRelation(probeRow: u32, first: u32, route: u32, source: bool) -> i32 {
  let point = auditPoint(probeRow, source);
  let probe = ExactProbe(point, point, point, EXACT_PROBE_POINT);
  var winding = 0;
  var flags = 0u;
  var row = first;
  for (var step = 0u; step < MAXIMUM_FEATURE_VERTICES; step++) {
    let next = routeNext(row, select(route, 1u, source));
    if (next == NO_EDGE) { return 3; }
    let crossing = exactProbeCrossing(probe, auditPoint(row, source), auditPoint(next, source));
    winding += crossing.x;
    flags |= u32(crossing.y);
    if (next == first) { break; }
    row = next;
  }
  if ((flags & EXACT_FLAG_UNCERTAIN) != 0u) { return 3; }
  if ((flags & EXACT_FLAG_BOUNDARY) != 0u) { return 2; }
  return winding;
}
`,be=`
${X}
${C}
${w}
${U}

fn readCoverageBoundary(feature: u32, route: u32, source: bool,
    boundary: ptr<function, BoundarySegments>) {
  (*boundary).count = 0u;
  let firstPart = featureOffsets[featureOffsetsOffset + feature];
  let endPart = featureOffsets[featureOffsetsOffset + feature + 1u];
  let first = partOffsets[partOffsetsOffset + firstPart];
  let end = partOffsets[partOffsetsOffset + endPart];
  for (var row = first; row < end; row++) {
    let following = routeNext(row, select(route, 1u, source));
    if (following != NO_EDGE) {
      var edge = vec4f(snappedPoint(row), snappedPoint(following));
      if (source) { edge = vec4f(sourcePoint(row), sourcePoint(following)); }
      (*boundary).segments[(*boundary).count] = edge;
      (*boundary).count++;
    }
  }
}
`,Z=`GPUGeometryQuantization`,xe=1,Se=2,Q=g,$=(e,t)=>g(e,t,`read_write`);function Ce(e,t,n,r,i){let{positions:a,partOffsets:o,featureOffsets:s}=n,c=a.length,l=o.length-1,u=s.length-1,f=d(e,`${t}-coverage-positions`,`float32x2`,c-l),p=d(e,`${t}-ring-offsets`,`uint32`,l+1),m=d(e,`${t}-polygon-features`,`uint32`,u+1),g=d(e,`${t}-polygon-rings`,`uint32`,u+1),y=d(e,`${t}-coverage-adjacency`,`uint32`,u),b=d(e,`${t}-coverage-components`,`uint32`,u),x=d(e,`${t}-source-links`,`uint32x4`,c),S=d(e,`${t}-coverage-summary`,`uint32`,1);return i.push(v(e,{id:`${t}-coverage-reset`,operation:Z,view:S,type:`u32`,value:`0u`}),_(e,{id:`${t}-coverage-polygons`,operation:Z,variant:`coverage-polygons`,invocationCount:u+1,bindings:[Q(`codecState`,r),Q(`featureOffsets`,s),$(`polygonFeatures`,m),$(`polygonRings`,g)],declarations:`override FEATURE_COUNT: u32;
override PART_COUNT: u32;`,constants:{FEATURE_COUNT:u,PART_COUNT:l},body:`
  let dummy = select(index, PART_COUNT, index == FEATURE_COUNT);
  polygonFeatures[polygonFeaturesOffset + index] = index;
  polygonRings[polygonRingsOffset + index] = select(dummy,
    featureOffsets[featureOffsetsOffset + index], codecState[codecStateOffset + 1u] == 0u);`}),_(e,{id:`${t}-coverage-input`,operation:Z,variant:`coverage-input`,invocationCount:c,bindings:[Q(`positions`,a),Q(`partOffsets`,o),Q(`featureOffsets`,s),Q(`codecState`,r),$(`coveragePositions`,f),$(`ringOffsets`,p),$(`sourceLinks`,x)],declarations:`
override VERTEX_COUNT: u32;
override PART_COUNT: u32;
override FEATURE_COUNT: u32;
${h(`partOffsets`)}
${h(`featureOffsets`)}`,constants:{VERTEX_COUNT:c,PART_COUNT:l,FEATURE_COUNT:u},body:`
  let usable = codecState[codecStateOffset + 1u] == 0u;
  if (index <= PART_COUNT) {
    ringOffsets[ringOffsetsOffset + index] = select(3u * index,
      partOffsets[partOffsetsOffset + index] - index, usable);
  }
  let link = sourceLinksOffset + 4u * index;
  if (!usable) {
    sourceLinks[link + 2u] = 0xffffffffu;
    if (index < VERTEX_COUNT - PART_COUNT) {
      let corner = index % 3u;
      let word = coveragePositionsOffset + 2u * index;
      coveragePositions[word] = f32(2u * (index / 3u) + u32(corner == 1u));
      coveragePositions[word + 1u] = f32(u32(corner == 2u));
    }
    return;
  }
  let ring = upperBoundPartOffsets(0u, PART_COUNT + 1u, index) - 1u;
  let first = partOffsets[partOffsetsOffset + ring];
  let closing = partOffsets[partOffsetsOffset + ring + 1u] - 1u;
  sourceLinks[link] = ring;
  sourceLinks[link + 1u] = select(index - 1u, closing - 1u, index == first);
  sourceLinks[link + 2u] = select(index + 1u, first, index + 1u == closing);
  sourceLinks[link + 3u] = upperBoundFeatureOffsets(0u, FEATURE_COUNT + 1u, ring) - 1u;
  if (index == closing) {
    sourceLinks[link + 2u] = 0xffffffffu;
    return;
  }
  let word = coveragePositionsOffset + 2u * (index - ring);
  coveragePositions[word] = positions[positionsOffset + 2u * index];
  coveragePositions[word + 1u] = positions[positionsOffset + 2u * index + 1u];`}),_(e,{id:`${t}-coverage-adjacency`,operation:Z,variant:`coverage-adjacency`,invocationCount:u,bindings:[Q(`positions`,a),Q(`sourceLinks`,x),Q(`partOffsets`,o),Q(`featureOffsets`,s),Q(`codecState`,r),$(`adjacency`,y)],declarations:`override VERTEX_COUNT: u32;\n${fe}`,constants:{VERTEX_COUNT:c},body:`
  var neighbours = 1u << index;
  if (codecState[codecStateOffset + 1u] == 0u) {
    let first = partOffsets[partOffsetsOffset + featureOffsets[featureOffsetsOffset + index]];
    let end = partOffsets[partOffsetsOffset + featureOffsets[featureOffsetsOffset + index + 1u]];
    for (var row = first; row < end; row++) {
      if (sourceNext(row) == NO_EDGE) { continue; }
      let point = sourcePoint(row);
      for (var other = 0u; other < VERTEX_COUNT; other++) {
        if (sourceNext(other) != NO_EDGE && all(point == sourcePoint(other))) {
          neighbours |= 1u << sourceComponent(other);
        }
      }
    }
  }
  adjacency[adjacencyOffset + index] = neighbours;`}),_(e,{id:`${t}-coverage-components`,operation:Z,variant:`coverage-components`,invocationCount:u,bindings:[Q(`adjacency`,y),$(`components`,b)],declarations:`override FEATURE_COUNT: u32;`,constants:{FEATURE_COUNT:u},body:`
  var visited = 0u;
  var frontier = 1u << index;
  for (var step = 0u; step < FEATURE_COUNT && frontier != 0u; step++) {
    let feature = firstTrailingBit(frontier);
    visited |= 1u << feature;
    frontier = (frontier | adjacency[adjacencyOffset + feature]) & ~visited;
  }
  components[componentsOffset + index] = firstTrailingBit(visited);`}),_(e,{id:`${t}-coverage-relabel-vertices`,operation:Z,variant:`coverage-relabel-vertices`,invocationCount:c,bindings:[Q(`components`,b),$(`sourceLinks`,x)],body:`
  let link = sourceLinksOffset + 4u * index;
  if (sourceLinks[link + 2u] != 0xffffffffu) {
    sourceLinks[link + 3u] = components[componentsOffset + sourceLinks[link + 3u]];
  }`})),{coveragePositions:f,ringOffsets:p,polygonFeatures:m,polygonRings:g,sourceLinks:x,components:b,summary:S}}function we(e,t,n,r,i,a,o,s,c,l){let{positions:u,partOffsets:f,featureOffsets:p,parameters:m,spatialContext:h}=n,{coveragePositions:y,ringOffsets:x,polygonFeatures:S,polygonRings:C,sourceLinks:w,components:T,summary:E}=r,D=u.length,O=f.length-1,k=p.length-1,ee=4+i,A=(n,r)=>d(e,`${t}-${n}`,`uint32`,r),j=d(e,`${t}-tolerance`,`float32`,4),M=A(`coverage-keep`,y.length),N=A(`coverage-topology`,4),P=A(`coverage-converged`,1),F=A(`coverage-overflow`,1),I=A(`coverage-selected`,D),L=A(`coverage-next`,D),R=A(`coverage-route-flags`,2*k+1),z=A(`coverage-component-choices`,k),B=A(`coverage-mixed-next`,D),V=A(`coverage-tile-flags`,3),H=A(`coverage-feature-state`,k),te=A(`coverage-choice`,1),U=(n,r)=>{l.push(_(e,{...r,id:`${t}-${n}`,operation:Z,variant:n}))};U(`coverage-tolerance`,{invocationCount:4,bindings:[Q(`parameters`,m),Q(`codecState`,a),$(`tolerance`,j)],declarations:`override TOLERANCE_WORD: u32;`,constants:{TOLERANCE_WORD:ee},body:`tolerance[toleranceOffset + index] = select(0.0,
      parameters[parametersOffset + TOLERANCE_WORD], index == 0u && codecState[codecStateOffset + 1u] == 0u);`}),l.push(...new b({id:`${t}-coverage`,spatialContext:h,positions:y,ringOffsets:x,polygonOffsets:C,featureOffsets:S,parameters:j,maximumIterations:xe,topologyIterationCount:Se,topologyPairCapacity:y.length*y.length,output:{positions:d(e,`${t}-coverage-output`,`float32x2`,y.length),ringOffsets:A(`coverage-output-offsets`,O+1),outputMask:M,topologyStatistics:N,status:{converged:P,overflow:F}}}).getCommandNodes(e)),U(`coverage-augment-mask`,{invocationCount:D,bindings:[Q(`positions`,u),Q(`sourceLinks`,w),Q(`coverageKeep`,M),Q(`tolerance`,j),$(`selected`,I)],declarations:me,constants:{VERTEX_COUNT:D},body:`
  var keep = false;
  if (sourceNext(index) != NO_EDGE) {
    let part = sourceRing(index);
    keep = sourcePrevious(index) > index ||
      tolerance[toleranceOffset] == 0.0 ||
      coverageKeep[coverageKeepOffset + index - part] != 0u || isCoverageJunction(index);
  }
  selected[selectedOffset + index] = u32(keep);`}),U(`coverage-link-mask`,{invocationCount:D,bindings:[Q(`sourceLinks`,w),Q(`selected`,I),$(`candidateNext`,L)],declarations:`
const NO_EDGE: u32 = 0xffffffffu;
const ROW_LIMIT: u32 = 32u;`,body:`
  var following = NO_EDGE;
  if (selected[selectedOffset + index] != 0u) {
    following = sourceLinks[sourceLinksOffset + 4u * index + 2u];
    for (var step = 0u; step < ROW_LIMIT; step++) {
      if (selected[selectedOffset + following] != 0u) { break; }
      following = sourceLinks[sourceLinksOffset + 4u * following + 2u];
    }
  }
  candidateNext[candidateNextOffset + index] = following;`}),U(`coverage-reset-routes`,{invocationCount:2*k+1,bindings:[Q(`codecState`,a),$(`routeFlags`,R)],body:`
  routeFlags[routeFlagsOffset + index] = u32(codecState[codecStateOffset + 1u] != 0u);`});let ne=[Q(`positions`,u),Q(`snappedPositions`,c),Q(`sourceLinks`,w),Q(`candidateNext`,L)],W=[...ne,g(`routeFlags`,R,`atomic`)],G=[...ne,Q(`mixedNext`,B),g(`routeFlags`,V,`atomic`)],K=(e,t,n)=>{let r=t?ge:he;U(e,{invocationCount:(n?3:2)*D*D,bindings:n?G:W,declarations:`
override VERTEX_COUNT: u32;
override FEATURE_COUNT: u32;
${n?pe(r):r}`,constants:{VERTEX_COUNT:D,FEATURE_COUNT:k},body:`
  let route = index / (VERTEX_COUNT * VERTEX_COUNT);
  let first = index / VERTEX_COUNT % VERTEX_COUNT;
  let second = index % VERTEX_COUNT;
  if (first > second || sourceNext(first) == NO_EDGE || sourceNext(second) == NO_EDGE) { return; }
  let component = sourceComponent(first);
  ${n?`
  _ = FEATURE_COUNT;
  if (component == sourceComponent(second)) { return; }
  let flag = routeFlagsOffset + route;`:`
  if (component != sourceComponent(second)) { return; }
  let flag = routeFlagsOffset + route * FEATURE_COUNT + component;`}
  if ((atomicLoad(&routeFlags[flag]) & TOPOLOGY_UNCERTIFIED) != 0u) { return; }
  let firstEnd = routeNext(first, route);
  let secondEnd = routeNext(second, route);
  if (firstEnd == NO_EDGE || secondEnd == NO_EDGE) { return; }
  if (!${t?`junctionPairIsSafe(first, firstEnd, second, secondEnd, route)`:`segmentPairIsSafe(first, firstEnd, second, secondEnd)`}) {
    atomicOr(&routeFlags[flag], TOPOLOGY_UNCERTIFIED);
  }`})},q=e=>{U(e?`coverage-check-combined-containment`:`coverage-check-containment`,{invocationCount:(e?3:2)*O*O,bindings:[...e?G:W,Q(`partOffsets`,f)],declarations:`
override PART_COUNT: u32;
override FEATURE_COUNT: u32;
${e?pe(ye):ye}`,constants:{PART_COUNT:O,FEATURE_COUNT:k},body:`
  let route = index / (PART_COUNT * PART_COUNT);
  ${e?`
  _ = FEATURE_COUNT;
  if ((atomicLoad(&routeFlags[routeFlagsOffset + route]) & TOPOLOGY_UNCERTIFIED) != 0u) {
    return;
  }`:`
  if (atomicLoad(&routeFlags[routeFlagsOffset + 2u * FEATURE_COUNT]) != 0u) { return; }`}
  let first = index / PART_COUNT % PART_COUNT;
  let second = index % PART_COUNT;
  if (first == second) { return; }
  let firstRow = partOffsets[partOffsetsOffset + first];
  let secondRow = partOffsets[partOffsetsOffset + second];
  let component = sourceComponent(firstRow);
  ${e?`
  if (component == sourceComponent(secondRow)) { return; }
  let flag = routeFlagsOffset + route;`:`
  if (component != sourceComponent(secondRow)) { return; }
  let flag = routeFlagsOffset + route * FEATURE_COUNT + component;
  if ((atomicLoad(&routeFlags[flag]) & TOPOLOGY_UNCERTIFIED) != 0u) { return; }`}
  var relations = vec2i(0);
  for (var check = 0u; check < 2u; check++) {
    relations[check] = ringRelation(firstRow, secondRow, route, check == 0u);
  }
  if (relations.x == 3 || relations.x != relations.y) {
    atomicOr(&routeFlags[flag], TOPOLOGY_UNCERTIFIED);
  }`})};return K(`coverage-check-segments`,!1,!1),K(`coverage-check-junctions`,!0,!1),U(`coverage-check-orientation`,{invocationCount:2*O,bindings:[...W,Q(`partOffsets`,f)],declarations:`
override PART_COUNT: u32;
override FEATURE_COUNT: u32;
${ve}`,constants:{PART_COUNT:O,FEATURE_COUNT:k},body:`
  if (atomicLoad(&routeFlags[routeFlagsOffset + 2u * FEATURE_COUNT]) != 0u) { return; }
  let route = index / PART_COUNT;
  let firstRow = partOffsets[partOffsetsOffset + index % PART_COUNT];
  let flag = routeFlagsOffset + route * FEATURE_COUNT + sourceComponent(firstRow);
  if (atomicLoad(&routeFlags[flag]) != 0u) { return; }
  var directions = vec2i(0);
  for (var check = 0u; check < 2u; check++) {
    directions[check] = ringOrientation(firstRow, route, check == 0u);
  }
  if (abs(directions.x) != 1 || directions.x != directions.y) {
    atomicOr(&routeFlags[flag], TOPOLOGY_UNCERTIFIED);
  }`}),q(!1),U(`coverage-check-error`,{invocationCount:2*k,bindings:[...W,Q(`partOffsets`,f),Q(`featureOffsets`,p),Q(`tolerance`,j)],declarations:`override FEATURE_COUNT: u32;\n${be}`,constants:{FEATURE_COUNT:k},body:`
  if (atomicLoad(&routeFlags[routeFlagsOffset + 2u * FEATURE_COUNT]) != 0u) { return; }
  let route = index / FEATURE_COUNT;
  let feature = index % FEATURE_COUNT;
  let firstRow = partOffsets[partOffsetsOffset + featureOffsets[featureOffsetsOffset + feature]];
  let flag = routeFlagsOffset + route * FEATURE_COUNT + sourceComponent(firstRow);
  if (atomicLoad(&routeFlags[flag]) != 0u) { return; }
  var originalBoundary: BoundarySegments;
  var rebuiltBoundary: BoundarySegments;
  readCoverageBoundary(feature, route, true, &originalBoundary);
  readCoverageBoundary(feature, route, false, &rebuiltBoundary);
  let forward = measureDirectedError(&originalBoundary, &rebuiltBoundary);
  let reverse = measureDirectedError(&rebuiltBoundary, &originalBoundary);
  let limit = tolerance[toleranceOffset];
  if (!isFiniteValue(forward) || !isFiniteValue(reverse) || max(forward, reverse) > limit) {
    atomicOr(&routeFlags[flag], 2u);
  }`}),l.push(v(e,{id:`${t}-coverage-tile-reset`,operation:Z,view:V,type:`u32`,value:`0u`})),U(`coverage-choose-component-routes`,{invocationCount:k,bindings:[Q(`routeFlags`,R),Q(`components`,T),$(`componentChoices`,z),g(`tileFlags`,V,`atomic`)],declarations:`override FEATURE_COUNT: u32;`,constants:{FEATURE_COUNT:k},body:`
  let component = components[componentsOffset + index];
  let proposal = routeFlags[routeFlagsOffset + component];
  let fallback = routeFlags[routeFlagsOffset + FEATURE_COUNT + component];
  var route = 2u;
  var result = 1u;
  if (proposal == 0u || ((proposal & 1u) == 0u && fallback != 0u)) {
    route = 0u;
    result = proposal;
  } else if ((fallback & 1u) == 0u) {
    route = 1u;
    result = fallback;
  }
  componentChoices[componentChoicesOffset + index] = route;
  atomicOr(&tileFlags[tileFlagsOffset], proposal);
  atomicOr(&tileFlags[tileFlagsOffset + 1u], fallback);
  atomicOr(&tileFlags[tileFlagsOffset + 2u], result);`}),U(`coverage-mix-component-routes`,{invocationCount:D,bindings:[Q(`positions`,u),Q(`sourceLinks`,w),Q(`candidateNext`,L),Q(`componentChoices`,z),$(`mixedNext`,B)],declarations:fe,body:`
  var following = sourceNext(index);
  if (following != NO_EDGE) {
    let route = componentChoices[componentChoicesOffset + sourceComponent(index)];
    if (route == 0u) { following = candidateNext[candidateNextOffset + index]; }
  }
  mixedNext[mixedNextOffset + index] = following;`}),K(`coverage-check-combined-segments`,!1,!0),q(!0),U(`coverage-choose-tile-route`,{invocationCount:1,bindings:[Q(`tileFlags`,V),Q(`codecState`,a),Q(`converged`,P),Q(`topology`,N),Q(`tolerance`,j),$(`choice`,te),g(`summary`,E,`atomic`)],body:`
  let proposal = tileFlags[tileFlagsOffset];
  let fallback = tileFlags[tileFlagsOffset + 1u];
  let mixed = tileFlags[tileFlagsOffset + 2u];
  var route = 3u;
  var result = 1u;
  if (mixed == 0u) {
    route = 2u;
    result = mixed;
  } else if (proposal == 0u) {
    route = 0u;
    result = proposal;
  } else if (fallback == 0u) {
    route = 1u;
    result = fallback;
  } else if ((mixed & 1u) == 0u) {
    route = 2u;
    result = mixed;
  } else if ((proposal & 1u) == 0u) {
    route = 0u;
    result = proposal;
  } else if ((fallback & 1u) == 0u) {
    route = 1u;
    result = fallback;
  }
  if (codecState[codecStateOffset + 1u] == 0u && tolerance[toleranceOffset] > 0.0 &&
      (converged[convergedOffset] == 0u || topology[topologyOffset + 1u] != 0u)) {
    result |= 4u;
  }
  choice[choiceOffset] = route;
  atomicOr(&summary[summaryOffset], result);`}),U(`coverage-publish-route`,{invocationCount:D,bindings:[Q(`choice`,te),Q(`selected`,I),Q(`mixedNext`,B),Q(`featureState`,o),$(`quantized`,s),$(`levelState`,H)],declarations:`override FEATURE_COUNT: u32;`,constants:{FEATURE_COUNT:k},body:`
  let route = choice[choiceOffset];
  let keep = route == 1u || (route == 0u && selected[selectedOffset + index] != 0u) ||
    (route == 2u && mixedNext[mixedNextOffset + index] != 0xffffffffu);
  quantized[quantizedOffset + 2u * index + 1u] = u32(keep) << 31u;
  if (index < FEATURE_COUNT) {
    let original = featureState[featureStateOffset + index];
    levelState[levelStateOffset + index] = select(original, min(1u, original), route == 3u);
  }`}),H}var Te=[`invalidCount`,`complete`];function Ee(t,r,i){s(t,r,i);let a=new Map;for(let[i,o]of Object.entries(r)){let r=n(o),s=a.get(r);e(t,s===void 0,`${i} must use a separate buffer from ${s}`),a.set(r,i)}k(t,r,i)}function De(t){let n=f(t,[`id`,`spatialContext`,`bits`,`featureOffsets`,`partOffsets`,`wordOffsets`,`byteCounts`,`words`,`parameters`,`output`]),{id:o=`geometry-quantization`,bits:s,featureOffsets:c,partOffsets:l,wordOffsets:u,byteCounts:d,words:m,parameters:h,output:g}=n;e(o,typeof g==`object`&&!!g,`output must be a destination record`);let _=f(g,[`positions`,`validity`,`sourceFeatureRows`,`status`]);e(o,_.status!==null&&typeof _.status==`object`,`output.status must be a destination record`);let v=p(o,_.status,Te),y={featureOffsets:c,partOffsets:l,wordOffsets:u,byteCounts:d,words:m,parameters:h};for(let[e,t]of Object.entries(y))a(t,[e===`parameters`?`float32`:`uint32`],`${o} ${e}`);i(o,`bits`,s,1,16),i(o,`partOffsets rows`,l.length,2,R+1),i(o,`featureOffsets rows`,c.length,2,l.length),i(o,`words rows`,m.length,1),i(o,`parameters rows`,h.length,4,8);let b=c.length-1;r(o,`wordOffsets`,u,b+1),r(o,`byteCounts`,d,b);let x={"output.positions":_.positions,"output.validity":_.validity,"output.sourceFeatureRows":_.sourceFeatureRows,"output.status.invalidCount":v.invalidCount,"output.status.complete":v.complete};a(_.positions,[`float32x2`],`${o} output.positions`),i(o,`output.positions rows`,_.positions.length,1);for(let[e,t]of[[`output.validity`,_.validity],[`output.sourceFeatureRows`,_.sourceFeatureRows],[`output.status.invalidCount`,v.invalidCount],[`output.status.complete`,v.complete]])a(t,[`uint32`],`${o} ${e}`),r(o,e,t,e.startsWith(`output.status.`)?1:b);return Ee(o,x,y),{props:Object.freeze({...n,id:o,mode:`decode`,output:Object.freeze({..._,status:v})}),views:Object.freeze({...y,...x})}}function Oe(e,t,n){let{featureOffsets:r,partOffsets:i,wordOffsets:a,byteCounts:o,words:s,parameters:c,output:l}=n,u=r.length-1,f=i.length-1,p=d(e,`${t}-decode-state`,`uint32`,u+2),m=g,h=(e,t)=>g(e,t,`read_write`),v=g(`codecState`,p,`atomic`),y=`GPUGeometryQuantization`;return[_(e,{id:`${t}-decode-reset`,operation:y,variant:`decode-reset`,invocationCount:1,bindings:[h(`codecState`,p)],body:`
  codecState[codecStateOffset] = 0u;
  codecState[codecStateOffset + 1u] = 0u;`}),_(e,{id:`${t}-decode-check-offsets`,operation:y,variant:`decode-check-offsets`,invocationCount:Math.max(u,f),bindings:[m(`featureOffsets`,r),m(`partOffsets`,i),m(`wordOffsets`,a),v],declarations:`
override FEATURE_COUNT: u32;
override PART_COUNT: u32;
override CODEC_WORD_CAPACITY: u32;
override POSITION_CAPACITY: u32;`,constants:{FEATURE_COUNT:u,PART_COUNT:f,CODEC_WORD_CAPACITY:Math.min(s.length,R*2),POSITION_CAPACITY:Math.min(l.positions.length,R)},body:`
  var invalid = false;
  if (index == 0u) {
    invalid = featureOffsets[featureOffsetsOffset] != 0u ||
      featureOffsets[featureOffsetsOffset + FEATURE_COUNT] != PART_COUNT ||
      partOffsets[partOffsetsOffset] != 0u ||
      partOffsets[partOffsetsOffset + PART_COUNT] > POSITION_CAPACITY ||
      wordOffsets[wordOffsetsOffset] != 0u ||
      wordOffsets[wordOffsetsOffset + FEATURE_COUNT] > CODEC_WORD_CAPACITY;
  }
  if (index < PART_COUNT) {
    invalid = invalid || partOffsets[partOffsetsOffset + index] >
      partOffsets[partOffsetsOffset + index + 1u];
  }
  if (index < FEATURE_COUNT) {
    invalid = invalid || featureOffsets[featureOffsetsOffset + index] >=
      featureOffsets[featureOffsetsOffset + index + 1u] ||
      wordOffsets[wordOffsetsOffset + index] > wordOffsets[wordOffsetsOffset + index + 1u];
  }
  if (invalid) { atomicStore(&codecState[codecStateOffset], 1u); }`}),_(e,{id:`${t}-decode-payload`,operation:y,variant:`decode-payload`,invocationCount:u,bindings:[m(`featureOffsets`,r),m(`partOffsets`,i),m(`wordOffsets`,a),m(`byteCounts`,o),m(`codecWords`,s),m(`parameters`,c),v,h(`decodedPositions`,l.positions)],declarations:`
override GRID_MAXIMUM: u32;
${ue}
const MAXIMUM_FEATURE_VERTICES: u32 = 32u;
fn decodeFeature(index: u32) -> bool {
  let minimum = readExtentMinimum();
  let maximum = readExtentMaximum();
  if (!validExtent(minimum, maximum)) { return false; }
  let firstPart = featureOffsets[featureOffsetsOffset + index];
  let endPart = featureOffsets[featureOffsetsOffset + index + 1u];
  let first = partOffsets[partOffsetsOffset + firstPart];
  let end = partOffsets[partOffsetsOffset + endPart];
  let base = wordOffsets[wordOffsetsOffset + index];
  let wordCount = wordOffsets[wordOffsetsOffset + index + 1u] - base;
  let byteCount = byteCounts[byteCountsOffset + index];
  let vertexCount = end - first;
  if (vertexCount == 0u || vertexCount > MAXIMUM_FEATURE_VERTICES ||
      endPart - firstPart > vertexCount ||
      byteCount < 2u * vertexCount ||
      byteCount > 2u * VARINT_BYTE_LIMIT * vertexCount + COVERAGE_STREAM_HEADER_BYTES ||
      (byteCount + 3u) / 4u != wordCount) {
    return false;
  }
  let firstWord = codecWords[codecWordsOffset + base];
  var payloadStart = 0u;
  if ((firstWord & 0xffffu) == COVERAGE_STREAM_ESCAPE) {
    if (byteCount < COVERAGE_STREAM_HEADER_BYTES ||
        (firstWord & 0xffffffu) != COVERAGE_STREAM_TAG) { return false; }
    payloadStart = COVERAGE_STREAM_HEADER_BYTES;
  }
  let coordinateBytes = byteCount - payloadStart;
  if (coordinateBytes < 2u * vertexCount ||
      coordinateBytes > 2u * VARINT_BYTE_LIMIT * vertexCount) { return false; }
  for (var part = firstPart; part < endPart; part++) {
    if (partOffsets[partOffsetsOffset + part] == partOffsets[partOffsetsOffset + part + 1u]) {
      return false;
    }
  }
  let tailBytes = byteCount & 3u;
  if (tailBytes != 0u) {
    let tailWord = codecWords[codecWordsOffset + base + wordCount - 1u];
    if ((tailWord >> (8u * tailBytes)) != 0u) { return false; }
  }
  var coordinates: array<vec2i, MAXIMUM_FEATURE_VERTICES>;
  var point = vec2i(0);
  var cursor = payloadStart;
  for (var row = 0u; row < vertexCount; row++) {
    let deltaX = readVarint(base, byteCount, &cursor);
    let deltaY = readVarint(base, byteCount, &cursor);
    if (!deltaX.valid || !deltaY.valid) { return false; }
    point += vec2i(deltaX.difference, deltaY.difference);
    if (any(point < vec2i(0)) || any(point > vec2i(i32(GRID_MAXIMUM)))) { return false; }
    coordinates[row] = point;
  }
  if (cursor != byteCount) { return false; }
  for (var row = 0u; row < vertexCount; row++) {
    let vertex = coordinates[row];
    let word = decodedPositionsOffset + 2u * (first + row);
    if (payloadStart == 0u) {
      decodedPositions[word] = dequantizeAxis(vertex.x, minimum.x, maximum.x);
      decodedPositions[word + 1u] = dequantizeAxis(vertex.y, minimum.y, maximum.y);
    } else {
      decodedPositions[word] = dequantizeCoverageAxis(vertex.x, minimum.x, maximum.x);
      decodedPositions[word + 1u] = dequantizeCoverageAxis(vertex.y, minimum.y, maximum.y);
    }
  }
  return true;
}`,constants:{GRID_MAXIMUM:2**n.bits-1,VARINT_BYTE_LIMIT:H(n.bits)},body:`
  var valid = false;
  if (atomicLoad(&codecState[codecStateOffset]) == 0u) { valid = decodeFeature(index); }
  if (!valid) { atomicAdd(&codecState[codecStateOffset + 1u], 1u); }
  atomicStore(&codecState[codecStateOffset + 2u + index], u32(valid));`}),_(e,{id:`${t}-decode-publish`,operation:y,variant:`decode-publish`,invocationCount:u,bindings:[m(`codecState`,p),h(`validity`,l.validity),h(`sourceRows`,l.sourceFeatureRows),h(`invalidCount`,l.status.invalidCount),h(`complete`,l.status.complete)],body:`
  validity[validityOffset + index] = codecState[codecStateOffset + 2u + index];
  sourceRows[sourceRowsOffset + index] = index;
  if (index == 0u) {
    let rejected = codecState[codecStateOffset + 1u];
    invalidCount[invalidCountOffset] = rejected;
    complete[completeOffset] = u32(rejected == 0u);
  }`})]}var ke=`GPUGeometryQuantization`;function Ae(e,t,n){let{positions:r,featureOffsets:i,partOffsets:a,partKinds:o,parameters:s,spatialContext:c,output:l}=n,u=n.simplification===`coverage`,f=r.length,p=o.length,m=i.length-1,v=[],b=g,x=(e,t)=>g(e,t,`read_write`),S=(t,n,r)=>{v.push(_(e,{...r,id:`${t}-${n}`,operation:ke,variant:n}))},C={FEATURE_COUNT:m,PART_COUNT:p},T=`override FEATURE_COUNT: u32;
override PART_COUNT: u32;`,E=d(e,`${t}-state`,`uint32`,2),D=g(`codecState`,E,`atomic`),O=d(e,`${t}-feature-state`,`uint32`,m),k=d(e,`${t}-safe-positions`,`float32x2`,f),A=u?void 0:d(e,`${t}-safe-offsets`,`uint32`,p+1),j=u?void 0:d(e,`${t}-importance`,`float32`,f),M=u?void 0:d(e,`${t}-converged`,`uint32`,1);S(t,`reset-state`,{invocationCount:1,bindings:[x(`codecState`,E)],body:`
  codecState[codecStateOffset] = 0u;
  codecState[codecStateOffset + 1u] = 0u;`}),S(t,`check-partitions`,{invocationCount:Math.max(i.length,a.length),bindings:[b(`featureOffsets`,i),b(`partOffsets`,a),D],declarations:`${T}\noverride VERTEX_COUNT: u32;`,constants:{...C,VERTEX_COUNT:f},body:`
  var invalid = false;
  if (index < FEATURE_COUNT) {
    invalid = featureOffsets[featureOffsetsOffset + index] >=
      featureOffsets[featureOffsetsOffset + index + 1u];
  }
  if (index < PART_COUNT) {
    invalid = invalid || partOffsets[partOffsetsOffset + index] >=
      partOffsets[partOffsetsOffset + index + 1u];
  }
  if (index == 0u) {
    invalid = invalid || featureOffsets[featureOffsetsOffset] != 0u ||
      featureOffsets[featureOffsetsOffset + FEATURE_COUNT] != PART_COUNT ||
      partOffsets[partOffsetsOffset] != 0u ||
      partOffsets[partOffsetsOffset + PART_COUNT] != VERTEX_COUNT;
  }
  if (invalid) { atomicStore(&codecState[codecStateOffset], 1u); }`}),S(t,`prepare-simplifier`,{invocationCount:A?Math.max(f,a.length):f,bindings:[b(`positions`,r),x(`safePositions`,k),...A?[b(`partOffsets`,a),b(`codecState`,E),x(`safePartOffsets`,A)]:[]],declarations:`${G}
override VERTEX_COUNT: u32;
${A?`override OFFSET_COUNT: u32;`:``}`,constants:{VERTEX_COUNT:f,...A?{OFFSET_COUNT:a.length}:{}},body:`
  ${A?`
  if (index < OFFSET_COUNT) {
    safePartOffsets[safePartOffsetsOffset + index] = select(
      partOffsets[partOffsetsOffset + index], 0u, codecState[codecStateOffset] != 0u);
  }`:``}
  if (index < VERTEX_COUNT) {
    let word = 2u * index;
    let point = vec2f(positions[positionsOffset + word], positions[positionsOffset + word + 1u]);
    let safePoint = select(vec2f(0.0), point, isCodecPosition(point));
    safePositions[safePositionsOffset + word] = safePoint.x;
    safePositions[safePositionsOffset + word + 1u] = safePoint.y;
  }`}),S(t,`validate-features`,{invocationCount:m,bindings:[b(`featureOffsets`,i),b(`partOffsets`,a),b(`partKinds`,o),b(`positions`,r),b(`parameters`,s),D,x(`featureState`,O)],declarations:`override LEVEL_COUNT: u32;
const COVERAGE_SIMPLIFICATION: bool = ${u};
${ie}`,constants:{LEVEL_COUNT:l.levels.length},body:`
  var classification = 0u;
  if (atomicLoad(&codecState[codecStateOffset]) == 0u) {
    classification = select(1u, 2u, featureIsUsable(index));
  }
  if (classification != 2u) { atomicAdd(&codecState[codecStateOffset + 1u], 1u); }
  featureState[featureStateOffset + index] = classification;`});let N=u?Ce(e,t,n,E,v):void 0;j&&M&&A&&v.push(...new y({id:`${t}-simplification`,positions:k,lineOffsets:A,spatialContext:c,importance:j,finishSpanLimit:32,maximumIterations:1,output:{status:{converged:M,iterationCount:l.status.iterationCount}}}).getCommandNodes(e));for(let[c,u]of l.levels.entries()){let l=`${t}-level-${c}`,_=d(e,`${l}-quantized`,`uint32x2`,f),y=d(e,`${l}-staging`,`uint32`,3*f),D=d(e,`${l}-part-starts`,`uint32`,p),A=d(e,`${l}-sizes`,`uint32`,m+1),M=d(e,`${l}-prefixes`,`uint32`,m+1),P=2**u.bits-1,F=H(u.bits),I=N?d(e,`${l}-snapped`,`float32x2`,f):void 0;S(l,`quantize`,{invocationCount:f,bindings:[b(`safePositions`,k),...j?[b(`importance`,j)]:[],b(`parameters`,s),x(`quantized`,_),...I?[x(`snappedPositions`,I)]:[]],declarations:`override GRID_MAXIMUM: u32;
${I?``:`override TOLERANCE_WORD: u32;`}
${ae}
${I?ce:``}`,constants:{GRID_MAXIMUM:P,...I?{}:{TOLERANCE_WORD:4+c}},body:`
  let row = 2u * index;
  let minimum = readExtentMinimum();
  let maximum = readExtentMaximum();
  var coordinateWord = 0u;
  if (validExtent(minimum, maximum)) {
    let x = quantizeAxis(safePositions[safePositionsOffset + row], minimum.x, maximum.x);
    let y = quantizeAxis(safePositions[safePositionsOffset + row + 1u], minimum.y, maximum.y);
    coordinateWord = x | (y << 16u);
  }
  quantized[quantizedOffset + row] = coordinateWord;
  ${I?`
  snappedPositions[snappedPositionsOffset + row] = dequantizeCoverageAxis(
    i32(coordinateWord & 65535u), minimum.x, maximum.x);
  snappedPositions[snappedPositionsOffset + row + 1u] = dequantizeCoverageAxis(
    i32(coordinateWord >> 16u), minimum.y, maximum.y);`:`
  let tolerance = parameters[parametersOffset + TOLERANCE_WORD];
  let priority = importance[importanceOffset + index];
  let keepBit = u32(tolerance == 0.0 || priority > tolerance) << 31u;
  quantized[quantizedOffset + row + 1u] = bitcast<u32>(priority) | keepBit;`}`});let L=N&&I?we(e,l,n,N,c,E,O,_,I,v):O;S(l,`encode-plan`,{invocationCount:m+1,bindings:[b(`featureOffsets`,i),b(`partOffsets`,a),b(`partKinds`,o),b(`featureState`,L),b(`quantized`,_),x(`stagingWords`,y),x(`localStarts`,D),x(`sizes`,A)],declarations:`override FEATURE_COUNT: u32;
${oe}
${N?se:``}`,constants:{FEATURE_COUNT:m,VARINT_BYTE_LIMIT:F},body:`
  sizes[sizesOffset + index] = 0u;
  if (index == FEATURE_COUNT || featureState[featureStateOffset + index] != 2u) { return; }
  let startPart = featureOffsets[featureOffsetsOffset + index];
  let endPart = featureOffsets[featureOffsetsOffset + index + 1u];
  let firstVertex = partOffsets[partOffsetsOffset + startPart];
  let header = STAGING_WORDS_PER_VERTEX * firstVertex;
  let base = header + 1u;
  var writer = ${N?`WordWriter(COVERAGE_STREAM_HEADER_BYTES, COVERAGE_STREAM_TAG)`:`WordWriter(0u, 0u)`};
  var previous = vec2i(0);
  var vertexCount = 0u;
  for (var part = startPart; part < endPart; part++) {
    localStarts[localStartsOffset + part] = vertexCount;
    let first = partOffsets[partOffsetsOffset + part];
    let end = partOffsets[partOffsetsOffset + part + 1u];
    ${N?``:`
    let kind = partKinds[partKindsOffset + part];
    var firstAnchor = end;
    var secondAnchor = end;
    if (kind == SHELL_PART || kind == HOLE_PART) {
      var firstPriority = 0u;
      var secondPriority = 0u;
      for (var row = first + 1u; row + 1u < end; row++) {
        let priority = quantized[quantizedOffset + 2u * row + 1u] & 0x7fffffffu;
        if (firstAnchor == end || priority > firstPriority) {
          secondAnchor = firstAnchor;
          secondPriority = firstPriority;
          firstAnchor = row;
          firstPriority = priority;
        } else if (secondAnchor == end || priority > secondPriority) {
          secondAnchor = row;
          secondPriority = priority;
        }
      }
    }
    `}
    for (var row = first; row < end; row++) {
      let word = quantizedOffset + 2u * row;
      if (row == first || row + 1u == end ||
          ${N?``:`row == firstAnchor || row == secondAnchor ||`}
          (quantized[word + 1u] & 0x80000000u) != 0u) {
        let coordinateWord = quantized[word];
        let point = vec2i(i32(coordinateWord & 65535u), i32(coordinateWord >> 16u));
        let difference = point - previous;
        appendVarint(base, &writer, difference.x);
        appendVarint(base, &writer, difference.y);
        previous = point;
        vertexCount++;
      }
    }
  }
  if ((writer.cursor & 3u) != 0u) {
    stagingWords[stagingWordsOffset + base + writer.cursor / 4u] = writer.pendingWord;
  }
  stagingWords[stagingWordsOffset + header] = writer.cursor;
  let wordCount = (writer.cursor + 3u) / 4u;
  sizes[sizesOffset + index] = (wordCount << VERTEX_COUNT_BITS) | vertexCount;`}),v.push(...new ee({id:`${l}-scan`,mode:`exclusive`,input:A,output:M}).getCommandNodes(e)),S(l,`publish-stream`,{invocationCount:m+1,bindings:[b(`featureOffsets`,i),b(`partOffsets`,a),b(`featureState`,L),b(`stagingWords`,y),b(`prefixes`,M),x(`codecWords`,u.words),x(`wordOffsets`,u.wordOffsets),x(`byteCounts`,u.byteCounts)],declarations:`override FEATURE_COUNT: u32;\n${J}`,constants:{FEATURE_COUNT:m},body:`
  let firstWord = wordPrefix(prefixes[prefixesOffset + index]);
  wordOffsets[wordOffsetsOffset + index] = firstWord;
  if (index == FEATURE_COUNT) { return; }
  byteCounts[byteCountsOffset + index] = 0u;
  if (featureState[featureStateOffset + index] != 2u) { return; }
  let startPart = featureOffsets[featureOffsetsOffset + index];
  let firstVertex = partOffsets[partOffsetsOffset + startPart];
  let header = stagingWordsOffset + STAGING_WORDS_PER_VERTEX * firstVertex;
  let endWord = wordPrefix(prefixes[prefixesOffset + index + 1u]);
  for (var word = firstWord; word < endWord; word++) {
    codecWords[codecWordsOffset + word] = stagingWords[header + 1u + word - firstWord];
  }
  byteCounts[byteCountsOffset + index] = stagingWords[header];`}),S(l,`publish-offsets`,{invocationCount:p+1,bindings:[b(`featureOffsets`,i),b(`featureState`,L),b(`localStarts`,D),b(`prefixes`,M),x(`decodedOffsets`,u.partOffsets)],declarations:`${T}\n${J}\n${h(`featureOffsets`)}`,constants:C,body:`
  var row = 0u;
  if (index == PART_COUNT) {
    row = vertexPrefix(prefixes[prefixesOffset + FEATURE_COUNT]);
  } else if (featureState[featureStateOffset] != 0u) {
    let feature = upperBoundFeatureOffsets(0u, FEATURE_COUNT + 1u, index) - 1u;
    row = vertexPrefix(prefixes[prefixesOffset + feature]);
    if (featureState[featureStateOffset + feature] == 2u) {
      row += localStarts[localStartsOffset + index];
    }
  }
  decodedOffsets[decodedOffsetsOffset + index] = row;`}),I?S(l,`publish-certified-positions`,{invocationCount:m,bindings:[b(`featureState`,L),b(`featureOffsets`,i),b(`partOffsets`,a),b(`decodedOffsets`,u.partOffsets),b(`quantized`,_),b(`snappedPositions`,I),x(`decodedPositions`,u.positions)],body:`
  if (featureState[featureStateOffset + index] != 2u) { return; }
  let firstPart = featureOffsets[featureOffsetsOffset + index];
  let endPart = featureOffsets[featureOffsetsOffset + index + 1u];
  var destination = decodedOffsets[decodedOffsetsOffset + firstPart];
  for (var part = firstPart; part < endPart; part++) {
    let first = partOffsets[partOffsetsOffset + part];
    let end = partOffsets[partOffsetsOffset + part + 1u];
    for (var row = first; row < end; row++) {
      if (row != first && row + 1u != end &&
          (quantized[quantizedOffset + 2u * row + 1u] & 0x80000000u) == 0u) { continue; }
      decodedPositions[decodedPositionsOffset + 2u * destination] =
        snappedPositions[snappedPositionsOffset + 2u * row];
      decodedPositions[decodedPositionsOffset + 2u * destination + 1u] =
        snappedPositions[snappedPositionsOffset + 2u * row + 1u];
      destination++;
    }
  }`}):S(l,`decode`,{invocationCount:m,bindings:[b(`featureOffsets`,i),b(`decodedOffsets`,u.partOffsets),b(`wordOffsets`,u.wordOffsets),b(`byteCounts`,u.byteCounts),b(`codecWords`,u.words),b(`parameters`,s),x(`decodedPositions`,u.positions)],declarations:`override GRID_MAXIMUM: u32;\n${le}`,constants:{GRID_MAXIMUM:P,VARINT_BYTE_LIMIT:F},body:`
  let byteCount = byteCounts[byteCountsOffset + index];
  if (byteCount == 0u) { return; }
  let firstPart = featureOffsets[featureOffsetsOffset + index];
  let endPart = featureOffsets[featureOffsetsOffset + index + 1u];
  let first = decodedOffsets[decodedOffsetsOffset + firstPart];
  let end = decodedOffsets[decodedOffsetsOffset + endPart];
  let base = wordOffsets[wordOffsetsOffset + index];
  let minimum = readExtentMinimum();
  let maximum = readExtentMaximum();
  var cursor = 0u;
  var point = vec2i(0);
  for (var row = first; row < end; row++) {
    let deltaX = readVarint(base, byteCount, &cursor);
    let deltaY = readVarint(base, byteCount, &cursor);
    point += vec2i(deltaX.difference, deltaY.difference);
    let word = decodedPositionsOffset + 2u * row;
    decodedPositions[word] = dequantizeAxis(point.x, minimum.x, maximum.x);
    decodedPositions[word + 1u] = dequantizeAxis(point.y, minimum.y, maximum.y);
  }`}),S(l,`measure`,{invocationCount:m,bindings:[b(`featureOffsets`,i),b(`partOffsets`,a),b(`partKinds`,o),b(`positions`,r),b(`decodedOffsets`,u.partOffsets),b(`decodedPositions`,u.positions),b(`featureState`,L),x(`errors`,u.errors)],declarations:de,body:`
  let word = errorsOffset + 4u * index;
  if (featureState[featureStateOffset + index] != 2u) {
    let missing = getNaN();
    errors[word] = missing;
    errors[word + 1u] = missing;
    errors[word + 2u] = missing;
    errors[word + 3u] = missing;
    return;
  }
  let startPart = featureOffsets[featureOffsetsOffset + index];
  let endPart = featureOffsets[featureOffsetsOffset + index + 1u];
  var originalBoundary: BoundarySegments;
  var rebuiltBoundary: BoundarySegments;
  readBoundary(startPart, endPart, false, &originalBoundary);
  readBoundary(startPart, endPart, true, &rebuiltBoundary);
  let forward = measureDirectedError(&originalBoundary, &rebuiltBoundary);
  let reverse = measureDirectedError(&rebuiltBoundary, &originalBoundary);
  var areaChange = CodecSum(0.0, 0.0);
  var lengthChange = CodecSum(0.0, 0.0);
  for (var part = startPart; part < endPart; part++) {
    let original = measurePart(part, false);
    let rebuilt = measurePart(part, true);
    areaChange = addMeasureChange(areaChange, original.area, rebuilt.area);
    lengthChange = addMeasureChange(lengthChange, original.perimeter, rebuilt.perimeter);
  }
  errors[word] = max(forward, reverse);
  errors[word + 1u] = 0.0;
  errors[word + 2u] = areaChange.value + areaChange.correction;
  errors[word + 3u] = lengthChange.value + lengthChange.correction;`}),N&&S(l,`coverage-check-report`,{invocationCount:m,bindings:[b(`featureState`,L),b(`errors`,u.errors),b(`parameters`,s),g(`summary`,N.summary,`atomic`)],declarations:`override TOLERANCE_WORD: u32;\n${w}`,constants:{TOLERANCE_WORD:4+c},body:`
  if (featureState[featureStateOffset + index] != 2u) { return; }
  let error = errors[errorsOffset + 4u * index];
  if (!isFiniteValue(error) || error > parameters[parametersOffset + TOLERANCE_WORD]) {
    atomicOr(&summary[summaryOffset], 2u);
  }`})}return S(t,`publish-feature-rows`,{invocationCount:m,bindings:[b(`featureState`,O),...N?[b(`summary`,N.summary)]:[],x(`validity`,l.validity),x(`sourceRows`,l.sourceFeatureRows)],body:`
  validity[validityOffset + index] = u32(featureState[featureStateOffset + index] == 2u
    ${N?`&& (summary[summaryOffset] & 1u) == 0u`:``});
  sourceRows[sourceRowsOffset + index] = index;`}),N?(S(t,`publish-coverage-status`,{invocationCount:1,bindings:[b(`codecState`,E),b(`summary`,N.summary),x(`invalidCount`,l.status.invalidCount),x(`converged`,l.status.converged),x(`iterationCount`,l.status.iterationCount),x(`iterationLimitReached`,l.status.iterationLimitReached),x(`complete`,l.status.complete),x(`approximation`,l.status.approximation)],declarations:`override LEVEL_COUNT: u32;`,constants:{LEVEL_COUNT:l.levels.length},body:`
  let rejected = codecState[codecStateOffset + 1u];
  let flags = summary[summaryOffset];
  let exhausted = (flags & 4u) != 0u;
  invalidCount[invalidCountOffset] = rejected;
  converged[convergedOffset] = u32(rejected == 0u && !exhausted);
  iterationCount[iterationCountOffset] = select(0u, LEVEL_COUNT, rejected == 0u);
  iterationLimitReached[iterationLimitReachedOffset] = u32(exhausted);
  complete[completeOffset] = u32(rejected == 0u && flags == 0u);
  approximation[approximationOffset] = 1u;`}),v):(S(t,`publish-status`,{invocationCount:1,bindings:[b(`codecState`,E),...M?[b(`simplificationConverged`,M)]:[],x(`invalidCount`,l.status.invalidCount),x(`converged`,l.status.converged),x(`iterationLimitReached`,l.status.iterationLimitReached),x(`complete`,l.status.complete),x(`approximation`,l.status.approximation)],body:`
  let rejected = codecState[codecStateOffset + 1u];
  let finished = simplificationConverged[simplificationConvergedOffset];
  invalidCount[invalidCountOffset] = rejected;
  converged[convergedOffset] = finished;
  iterationLimitReached[iterationLimitReachedOffset] = 1u - finished;
  complete[completeOffset] = u32(rejected == 0u && finished != 0u);
  approximation[approximationOffset] = 1u;`}),v)}var je=[`invalidCount`,`complete`,`approximation`,`iterationCount`,`converged`,`iterationLimitReached`],Me=[`words`,`wordOffsets`,`byteCounts`,`positions`,`partOffsets`,`errors`],Ne=16,Pe=22,Fe=class{id;spatialContext;estimatedCommandNodeCount;props;views;constructor(t){let n=t.mode;if(n===`decode`){let{props:e,views:n}=De(t);this.id=e.id,this.spatialContext=l(`${this.id} spatialContext`,e.spatialContext),this.props=e,this.views=n,this.estimatedCommandNodeCount=4;return}let{id:s=`geometry-quantization`,simplification:c,spatialContext:d,positions:m,featureOffsets:h,partOffsets:g,partKinds:_,parameters:v,output:y}=f(t,[`id`,`simplification`,`spatialContext`,`positions`,`featureOffsets`,`partOffsets`,`partKinds`,`parameters`,`output`]);this.id=s,e(s,n===void 0||n===`round-trip`,`mode must be round-trip or decode`),e(s,c===void 0||c===`coverage`,`simplification must be coverage when supplied`),this.spatialContext=l(`${s} spatialContext`,d,{...u,measure:`distance`}),e(s,typeof y==`object`&&!!y,`output must be a destination record`);let b=f(y,[`levels`,`validity`,`sourceFeatureRows`,`status`]),x=b.levels;e(s,Array.isArray(x),`output.levels must be an array of level descriptors`);let S=x.length;i(s,`output.levels length`,S,1,4);let C=Object.freeze(Array.from({length:S},(t,n)=>{let r=`output.levels[${n}]`;e(s,Object.hasOwn(x,n),`${r} must be a level descriptor`);let i=x[n];return e(s,typeof i==`object`&&!!i&&!Array.isArray(i),`${r} must be a level descriptor`),f(i,[`bits`,...Me])}));e(s,b.status!==null&&typeof b.status==`object`,`output.status must be a destination record`);let w=p(s,b.status,je);this.props=Object.freeze({id:s,simplification:c,spatialContext:this.spatialContext,positions:m,featureOffsets:h,partOffsets:g,partKinds:_,parameters:v,output:Object.freeze({...b,levels:C,status:w})}),a(m,[`float32x2`],`${s} positions`),a(h,[`uint32`],`${s} featureOffsets`),a(g,[`uint32`],`${s} partOffsets`),a(_,[`uint32`],`${s} partKinds`),a(v,[`float32`],`${s} parameters`);let T=m.length,E=_.length,D=h.length-1;i(s,`positions rows`,T,1,R),i(s,`partKinds rows`,E,1,T),c===`coverage`&&i(s,`positions rows for coverage simplification`,T,4*E,96),i(s,`featureOffsets rows`,h.length,2,E+1),r(s,`partOffsets`,g,E+1),r(s,`parameters`,v,4+C.length);let O={positions:m,featureOffsets:h,partOffsets:g,partKinds:_,parameters:v},k={"output.validity":b.validity,"output.sourceFeatureRows":b.sourceFeatureRows};for(let[e,t]of Object.entries(k))a(t,[`uint32`],`${s} ${e}`),r(s,e,t,D);for(let e of je){let t=`output.status.${e}`,n=w[e];a(n,[`uint32`],`${s} ${t}`),r(s,t,n,1),k[t]=n}for(let[t,n]of C.entries()){let o=`output.levels[${t}]`;i(s,`${o}.bits`,n.bits,1,16);let c=[[`words`,`uint32`,T*2,!0],[`wordOffsets`,`uint32`,D+1,!1],[`byteCounts`,`uint32`,D,!1],[`positions`,`float32x2`,T,!0],[`partOffsets`,`uint32`,E+1,!1],[`errors`,`float32x4`,D,!1]];for(let[t,i,l,u]of c){let c=`${o}.${t}`,d=n[t];a(d,[i],`${s} ${c}`),u?e(s,d.length>=l,`${c} must hold at least ${l} rows`):r(s,c,d,l),k[c]=d}}Ee(s,k,O),this.views=Object.freeze({...O,...k}),this.estimatedCommandNodeCount=Ne+Pe*C.length+(c===`coverage`?6+512*C.length:0),o(s,this.estimatedCommandNodeCount)}getCommandNodes(e){if(m(e,this.id,this.views),this.props.mode===`decode`)return t(e.device,this.id,`featureOffsets-derived state`,(this.props.featureOffsets.length+1)*Uint32Array.BYTES_PER_ELEMENT,`reduce featureOffsets.length`),Oe(e,this.id,this.props);if(t(e.device,this.id,`positions-derived staging words`,3*this.props.positions.length*Uint32Array.BYTES_PER_ELEMENT,`reduce positions.length`),this.props.simplification===`coverage`){let n=this.props.positions.length-this.props.partKinds.length;t(e.device,this.id,`positions-derived coverage segment table`,n*8*Uint32Array.BYTES_PER_ELEMENT,`reduce positions.length`),t(e.device,this.id,`positions-derived coverage topology pair columns`,n**2*Uint32Array.BYTES_PER_ELEMENT,`reduce positions.length`)}return Ae(e,this.id,this.props)}},Ie=A({parameters:N,rebuildOn:[`bits`],caption:`Synthetic line and polygon with a hole. The blue outlines are decoded on the GPU.`,createInputs:({world:e})=>{let t=[[[.08,.29],[.12,.44],[.18,.48],[.21,.56],[.17,.64],[.23,.71],[.28,.67],[.31,.56],[.38,.58],[.42,.74],[.46,.76]],[[.52,.27],[.5,.43],[.55,.55],[.53,.68],[.63,.79],[.73,.81],[.77,.74],[.87,.76],[.93,.59],[.89,.47],[.92,.33],[.8,.22],[.69,.25],[.61,.21],[.52,.27]],[[.65,.41],[.66,.57],[.76,.62],[.82,.52],[.76,.38],[.65,.41]]],n=Float32Array.from(t.flatMap(t=>t.flatMap(([t,n])=>[t*e.width,n])));return{positions:n,partOffsets:Uint32Array.of(0,t[0].length,t[0].length+t[1].length,n.length/2),extent:[0,0,e.width,e.height],index:M(n),focus:-1}},build(e,t,n){let r=t.positions.length/2,i=e.allocate(`decoded-part-offsets`,`uint32`,4),a=e.allocate(`decoded-positions`,`float32x2`,r),o=e.allocate(`byte-counts`,`uint32`,2),s=e.allocate(`errors`,`float32x4`,2),c=e.allocate(`extent-and-tolerances`,`float32`,5),l=t=>e.allocate(t,`uint32`,1).view,{line:u,shell:d,hole:f}=z;return e.graph.add(new Fe({positions:e.upload(`source-positions`,`float32x2`,t.positions).view,featureOffsets:e.upload(`feature-offsets`,`uint32`,Uint32Array.of(0,1,3)).view,partOffsets:e.upload(`source-part-offsets`,`uint32`,t.partOffsets).view,partKinds:e.upload(`part-kinds`,`uint32`,Uint32Array.of(u,d,f)).view,parameters:c.view,output:{levels:[{bits:n.bits,words:e.allocate(`words`,`uint32`,2*r).view,wordOffsets:e.allocate(`word-offsets`,`uint32`,3).view,byteCounts:o.view,positions:a.view,partOffsets:i.view,errors:s.view}],validity:e.allocate(`validity`,`uint32`,2).view,sourceFeatureRows:e.allocate(`source-feature-rows`,`uint32`,2).view,status:{invalidCount:l(`invalid-count`),complete:l(`complete`),approximation:l(`approximation`),iterationCount:l(`iteration-count`),converged:l(`converged`),iterationLimitReached:l(`iteration-limit-reached`)}}})),{outputs:{original:e.upload(`original`,`float32x4`,P(t.positions,t.partOffsets,!1)),decoded:I(e,`decoded`,a,i),byteCounts:o,errors:s},update:e=>c.write(te({extent:t.extent,tolerances:[e.tolerances]}))}},interaction:{kind:`probe`,hint:`inspect feature error`,rest:[.21,.44],resolve(e,{inputs:t,outputs:n,peek:r}){let i=j(t.index,e.x,e.y,t.focus);t.focus=i;let a=i<t.partOffsets[1]?0:1,o=r(n.byteCounts)?.[a],s=r(n.errors)?.[4*a],c=a===0?`Line`:`Polygon`;return{glyphs:[{shape:`dot`,at:[t.positions[i*2],t.positions[i*2+1]]}],readout:o===void 0||s===void 0?c:`${c} · ${o} B · Hausdorff ${s.toFixed(3)}`}}},draw:({outputs:e})=>[{layer:`lines`,context:!0,segments:e.original,radius:2},{layer:`lines`,segments:e.decoded.segments,color:F,radius:2},{layer:`dots`,positions:e.decoded.points,color:L,radius:3}]});export{Ie as default};