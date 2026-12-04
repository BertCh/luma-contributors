import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,s as n}from"./spatial-context-DmS4L1rK.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{C as o,D as s,N as c,P as l,_ as u,j as d,v as f,w as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as h,i as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{p as _}from"./wgsl-common-BKrfDSni.js";import{t as v}from"./gpu-reduction-3lRYdrui.js";import{C as y,d as b,s as x,t as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{s as C,t as w}from"./line-segmentize-kernels-D9Xa50ky.js";import{n as T}from"./segment-bvh-DZr3zTR3.js";import{t as ee}from"./spatial-join-candidates-CgSCZhYm.js";import{n as te}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as ne}from"./gpu-compaction-By9Qv3eQ.js";import{a as re}from"./sorted-segment-sums-CXGMYNg_.js";import{t as ie}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{t as E}from"./binary-search-wgsl-KqEjkes6.js";import{t as ae}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{n as oe}from"./define-run-CmSjKmXo.js";import{a as se}from"./pointer-overlay-BrluZLp7.js";import{Hf as D}from"./entry-preview-BpX85BBF.js";import{f as ce,l as le,n as ue,r as de}from"./lines-Dx6x66hs.js";var O=`GPULinearNetworkConflation`,k=`linear-network-conflation`,A=2**50,fe=2**-63,pe=2**-126,me=Math.PI/2;function he(t){let{bufferDistance:n,maximumDirectionAngle:r=Math.PI/4,ignoreDirection:i=!1}=t;m(k,`bufferDistance`,n,0,A),e(k,n>=0,`bufferDistance must be nonnegative before float32 conversion`);let a=typeof r==`number`?Math.fround(Math.tan(r)):NaN;return e(k,a>=pe&&r>0&&r<me,`maximumDirectionAngle must be in (0, pi/2) radians with a normal float32 tangent`),e(k,typeof i==`boolean`,`ignoreDirection must be a boolean`),new Float32Array([n===0?0:n,a,Number(i)])}var ge=`
const MAXIMUM_COORDINATE: f32 = ${A}.0;
${_}
fn validConflationParameters() -> bool {
  let distanceLimit = parameters[parametersOffset];
  let directionTangent = parameters[parametersOffset + 1u];
  let ignoreDirection = parameters[parametersOffset + 2u];
  return isFiniteValue(distanceLimit) && isFiniteValue(directionTangent) &&
    isFiniteValue(ignoreDirection) && distanceLimit >= 0.0 && distanceLimit <= MAXIMUM_COORDINATE &&
    directionTangent >= ${pe} && directionTangent <= 3.4028234e38 &&
    (ignoreDirection == 0.0 || ignoreDirection == 1.0);
}
`,j=`
const NO_MATCH: u32 = 0xffffffffu;
const MISSING_FLOAT_BITS: u32 = 0x7fc00000u;
`,M=`
fn loadVertex(row: u32) -> vec2f {
  let base = positionsOffset + 2u * row;
  return vec2f(positions[base], positions[base + 1u]);
}
`;function _e(e){return`
const LINE_COUNT: u32 = ${e}u;
const SEGMENT_WORDS: u32 = 8u;
${w}
${M}
`}var ve=`
  let segmentBase = segmentsOffset + index * SEGMENT_WORDS;
  segments[segmentBase + 4u] = NO_LINE;
  let boundsBase = 2u * index;
  minima[minimaOffset + boundsBase] = 3.4028234e38;
  minima[minimaOffset + boundsBase + 1u] = 3.4028234e38;
  maxima[maximaOffset + boundsBase] = -3.4028234e38;
  maxima[maximaOffset + boundsBase + 1u] = -3.4028234e38;
  let feature = findLine(index);
  if (feature == NO_LINE) { return; }
  let endRow = lineOffsets[lineOffsetsOffset + feature + 1u] - 1u;
  if (index >= endRow) { return; }
  let first = loadVertex(index);
  let second = loadVertex(index + 1u);
  let segmentLength = distance(first, second);
  if (!(segmentLength > 0.0)) { return; }
  let lineLength = measures[measuresOffset + endRow];
  if (!(lineLength > 0.0)) { return; }
  segments[segmentBase] = bitcast<u32>(first.x);
  segments[segmentBase + 1u] = bitcast<u32>(first.y);
  segments[segmentBase + 2u] = bitcast<u32>(second.x);
  segments[segmentBase + 3u] = bitcast<u32>(second.y);
  segments[segmentBase + 4u] = feature;
  segments[segmentBase + 5u] = bitcast<u32>(lineLength);
  segments[segmentBase + 6u] = bitcast<u32>(measures[measuresOffset + index]);
  segments[segmentBase + 7u] = bitcast<u32>(segmentLength);
  let minimum = min(first, second);
  let maximum = max(first, second);
  minima[minimaOffset + boundsBase] = minimum.x;
  minima[minimaOffset + boundsBase + 1u] = minimum.y;
  maxima[maximaOffset + boundsBase] = maximum.x;
  maxima[maximaOffset + boundsBase + 1u] = maximum.y;
`,N=`
fn stationLess(first: vec2f, second: vec2f) -> bool {
  return first.x < second.x || (first.x == second.x && first.y < second.y);
}

fn orderedFloat(value: f32) -> u32 {
  let bits = bitcast<u32>(select(value, 0.0, value == 0.0));
  return bits ^ select(0x80000000u, 0xffffffffu, (bits & 0x80000000u) != 0u);
}

fn fromOrderedFloat(key: u32) -> f32 {
  return bitcast<f32>(key ^ select(0xffffffffu, 0x80000000u, (key & 0x80000000u) != 0u));
}

fn orderedStation(station: vec2f) -> vec2u {
  return vec2u(orderedFloat(station.x), orderedFloat(station.y));
}
`,P=`
${N}
const STATION_ZERO: vec2f = vec2f(0.0);
const STATION_ONE: vec2f = vec2f(1.0, 0.0);

fn stationSpan(lower: vec2f, upper: vec2f) -> f32 {
  if (!stationLess(lower, upper)) { return 0.0; }
  return sub_fp64(upper, lower).x;
}

fn interpolateStation(first: vec2f, second: vec2f, fraction: vec2f) -> vec2f {
  if (fraction.x >= 0.5) {
    return sum_fp64(second, mul_fp64(sub_fp64(first, second), sub_fp64(STATION_ONE, fraction)));
  }
  return sum_fp64(first, mul_fp64(sub_fp64(second, first), fraction));
}
`,F=`
${j}
${P}
${te}
const SEGMENT_WORDS: u32 = 8u;
const SCORE_WORDS: u32 = 11u;
// Each product uses two deltas bounded by twice the maximum coordinate. Leave a
// factor of two above the sum of two such products for the overflow guard.
const CROSS_MAGNITUDE_BOUND: f32 = ${16*A**2};

struct TargetInterval {
  lower: vec2f,
  upper: vec2f,
}

fn subtractPosition(first: vec2f, second: vec2f) -> vec4f {
  return vec4f(sub_fp64(vec2f(first.x, 0.0), vec2f(second.x, 0.0)),
    sub_fp64(vec2f(first.y, 0.0), vec2f(second.y, 0.0)));
}

fn projectAlong(first: vec4f, second: vec4f) -> vec2f {
  return sum_fp64(mul_fp64(first.xy, second.xy), mul_fp64(first.zw, second.zw));
}

fn projectAcross(first: vec4f, second: vec4f) -> vec2f {
  return sub_fp64(mul_fp64(first.xy, second.zw), mul_fp64(first.zw, second.xy));
}

fn directionWithinLimit(sourceDelta: vec4f, targetDelta: vec4f, tangent: f32, undirected: bool) -> bool {
  let directionDot = projectAlong(sourceDelta, targetDelta);
  let allowedDot = select(directionDot, -directionDot, undirected && stationLess(directionDot, STATION_ZERO));
  if (!stationLess(STATION_ZERO, allowedDot)) { return false; }
  let directionCross = projectAcross(sourceDelta, targetDelta);
  let absoluteCross = select(directionCross, -directionCross, stationLess(directionCross, STATION_ZERO));
  if (all(absoluteCross == STATION_ZERO)) { return true; }
  // Below 2^24 the product fits in f32 at the coordinate cap. For larger tangents,
  // a product above CROSS_MAGNITUDE_BOUND is already greater than any possible cross.
  if (tangent > 16777216.0 && allowedDot.x > CROSS_MAGNITUDE_BOUND / tangent) { return true; }
  return stationLess(absoluteCross, mul_fp64(allowedDot, vec2f(tangent, 0.0)));
}

// The signed endpoint values are relative to the relevant boundary. Keep the
// small distance to the nearer endpoint when forming a crossing close to 0 or 1.
fn clipNonnegative(interval: TargetInterval, first: vec2f, second: vec2f) -> TargetInterval {
  let firstOutside = stationLess(first, STATION_ZERO);
  let secondOutside = stationLess(second, STATION_ZERO);
  if (firstOutside == secondOutside) {
    if (firstOutside) { return TargetInterval(STATION_ZERO, STATION_ZERO); }
    return interval;
  }
  let magnitude = sub_fp64(select(first, second, firstOutside), select(second, first, firstOutside));
  var crossing = STATION_ZERO;
  if (abs(first.x) <= abs(second.x)) {
    crossing = div_fp64(select(first, -first, firstOutside), magnitude);
  } else {
    crossing = sub_fp64(STATION_ONE, div_fp64(select(second, -second, secondOutside), magnitude));
  }
  var result = interval;
  if (firstOutside && stationLess(result.lower, crossing)) { result.lower = crossing; }
  if (secondOutside && stationLess(crossing, result.upper)) { result.upper = crossing; }
  return result;
}
`,ye=`
  pairKeys[pairKeysOffset + index] = NO_MATCH;
  let pairBase = candidatePairsOffset + 2u * index;
  let targetRow = candidatePairs[pairBase];
  let sourceRow = candidatePairs[pairBase + 1u];
  if (targetRow == NO_MATCH) { return; }
  let targetBase = targetSegmentsOffset + targetRow * SEGMENT_WORDS;
  let sourceBase = sourceSegmentsOffset + sourceRow * SEGMENT_WORDS;
  let targetFeature = targetSegments[targetBase + 4u];
  let sourceFeature = sourceSegments[sourceBase + 4u];
  if (targetFeature == NO_MATCH || sourceFeature == NO_MATCH) { return; }
  let targetStart = vec2f(bitcast<f32>(targetSegments[targetBase]), bitcast<f32>(targetSegments[targetBase + 1u]));
  let targetEnd = vec2f(bitcast<f32>(targetSegments[targetBase + 2u]), bitcast<f32>(targetSegments[targetBase + 3u]));
  let sourceStart = vec2f(bitcast<f32>(sourceSegments[sourceBase]), bitcast<f32>(sourceSegments[sourceBase + 1u]));
  let sourceEnd = vec2f(bitcast<f32>(sourceSegments[sourceBase + 2u]), bitcast<f32>(sourceSegments[sourceBase + 3u]));
  let targetLength = bitcast<f32>(targetSegments[targetBase + 7u]);
  let sourceLength = bitcast<f32>(sourceSegments[sourceBase + 7u]);
  let targetDelta = subtractPosition(targetEnd, targetStart);
  let sourceDelta = subtractPosition(sourceEnd, sourceStart);
  let ignoresDirection = parameters[parametersOffset + 2u] == 1.0;
  if (!directionWithinLimit(sourceDelta, targetDelta, parameters[parametersOffset + 1u], ignoresDirection)) {
    return;
  }
  let targetUnit = targetDelta.xz / targetLength;
  let sourceUnit = sourceDelta.xz / sourceLength;
  let directionCosine = clamp(dot(sourceUnit, targetUnit), -1.0, 1.0);

  let bufferDistance = parameters[parametersOffset];
  if (bufferDistance == 0.0) {
    let firstSign = orientSign(sourceStart, sourceEnd, targetStart);
    let secondSign = orientSign(sourceStart, sourceEnd, targetEnd);
    if (abs(firstSign) == 1 || abs(secondSign) == 1) { return; }
    if (firstSign == 2 || secondSign == 2) {
      atomicStore(&featureUnresolved[featureUnresolvedOffset + targetFeature], 1u);
      return;
    }
  }

  let relativeFirst = subtractPosition(targetStart, sourceStart);
  let relativeSecond = subtractPosition(targetEnd, sourceStart);
  let alongFirst = projectAlong(sourceDelta, relativeFirst);
  let alongSecond = projectAlong(sourceDelta, relativeSecond);
  let startClipped = clipNonnegative(TargetInterval(STATION_ZERO, STATION_ONE), alongFirst, alongSecond);
  var interval = clipNonnegative(startClipped,
    projectAlong(sourceDelta, subtractPosition(sourceEnd, targetStart)),
    projectAlong(sourceDelta, subtractPosition(sourceEnd, targetEnd)));
  if (!stationLess(interval.lower, interval.upper)) { return; }
  var acrossFirst = STATION_ZERO;
  var acrossSecond = STATION_ZERO;
  if (bufferDistance > 0.0) {
    acrossFirst = projectAcross(sourceDelta, relativeFirst);
    acrossSecond = projectAcross(sourceDelta, relativeSecond);
    let scaledBuffer = mul_fp64(vec2f(bufferDistance, 0.0), vec2f(sourceLength, 0.0));
    interval = clipNonnegative(interval, sum_fp64(scaledBuffer, acrossFirst), sum_fp64(scaledBuffer, acrossSecond));
    interval = clipNonnegative(interval, sub_fp64(scaledBuffer, acrossFirst), sub_fp64(scaledBuffer, acrossSecond));
    if (!stationLess(interval.lower, interval.upper)) { return; }
  }

  let squaredSourceLength = projectAlong(sourceDelta, sourceDelta).x;
  let prefix = bitcast<f32>(sourceSegments[sourceBase + 6u]);
  let sourceLineLength = bitcast<f32>(sourceSegments[sourceBase + 5u]);
  let stationFirst = clamp(interpolateStation(alongFirst, alongSecond, interval.lower).x / squaredSourceLength, 0.0, 1.0);
  let stationSecond = clamp(interpolateStation(alongFirst, alongSecond, interval.upper).x / squaredSourceLength, 0.0, 1.0);
  let normalized = clamp((vec2f(prefix) + vec2f(stationFirst, stationSecond) * sourceLength) / sourceLineLength,
    vec2f(0.0), vec2f(1.0));
  let firstDeviation = interpolateStation(acrossFirst, acrossSecond, interval.lower).x / sourceLength;
  let secondDeviation = interpolateStation(acrossFirst, acrossSecond, interval.upper).x / sourceLength;
  let scoreBase = scoresOffset + index * SCORE_WORDS;
  scores[scoreBase] = interval.lower.x;
  scores[scoreBase + 1u] = interval.lower.y;
  scores[scoreBase + 2u] = interval.upper.x;
  scores[scoreBase + 3u] = interval.upper.y;
  scores[scoreBase + 4u] = min(normalized.x, normalized.y);
  scores[scoreBase + 5u] = max(normalized.x, normalized.y);
  scores[scoreBase + 6u] = clamp(firstDeviation, -bufferDistance, bufferDistance);
  scores[scoreBase + 7u] = clamp(secondDeviation, -bufferDistance, bufferDistance);
  scores[scoreBase + 8u] = directionCosine;
  scores[scoreBase + 9u] = targetLength;
  // This is the difference between the source stations, evaluated without cancelling
  // two large stations. The along projection is linear in the target fraction.
  let projectedSpan = mul_fp64(projectAlong(sourceDelta, targetDelta), sub_fp64(interval.upper, interval.lower));
  scores[scoreBase + 10u] = abs(projectedSpan.x) / sourceLength;
  pairKeys[pairKeysOffset + index] = (targetFeature << 16u) | sourceFeature;
`,I=`
${j}
fn isFeaturePairTail(row: u32, key: u32) -> bool {
  if (key == NO_MATCH) { return false; }
  if (row + 1u == CANDIDATE_CAPACITY) { return true; }
  return sortedKeys[sortedKeysOffset + row + 1u] != key;
}
`;function be(e,t){return x(e,{id:`${t.id}-nearest-deviation`,operation:O,variant:`nearest-deviation`,invocationCount:t.sortedKeys.length,bindings:[b(`sortedKeys`,t.sortedKeys),b(`sortedIndices`,t.sortedIndices),b(`orderedSegments`,t.orderedSegments),b(`scores`,t.scores),b(`upperEnds`,t.upperEnds),b(`winningRow`,t.winningRow),b(`maximumDeviations`,t.maximumDeviations,`atomic`),b(`featureUnresolved`,t.featureUnresolved,`atomic`)],modules:[y],declarations:`
${j}
${P}
${E(`orderedSegments`,`u64`)}
${E(`upperEnds`,`u64`)}
const SCORE_WORDS: u32 = 11u;
const MAXIMUM_DEVIATION_NEIGHBOUR_COUNT: u32 = 32u;
const CANDIDATE_CAPACITY: u32 = ${t.sortedKeys.length}u;

struct DistanceInterval {
  lower: vec2f,
  upper: vec2f,
  distances: vec2f,
}

fn getDistanceInterval(row: u32) -> DistanceInterval {
  let base = scoresOffset + sortedIndices[sortedIndicesOffset + row] * SCORE_WORDS;
  return DistanceInterval(vec2f(scores[base], scores[base + 1u]),
    vec2f(scores[base + 2u], scores[base + 3u]), vec2f(scores[base + 6u], scores[base + 7u]));
}

fn signedDistance(interval: DistanceInterval, station: vec2f) -> f32 {
  if (interval.distances.x == interval.distances.y) { return interval.distances.x; }
  let before = stationSpan(interval.lower, station);
  let after = stationSpan(station, interval.upper);
  let width = before + after;
  if (width == 0.0) { return interval.distances.x; }
  if (before <= after) {
    return mix(interval.distances.x, interval.distances.y, before / width);
  }
  return mix(interval.distances.y, interval.distances.x, after / width);
}

fn nearestDistance(groupStart: u32, groupCount: u32, station: vec2f, side: i32) -> f32 {
  var nearest = 3.4028234e38;
  // contract-allow: bounded neighbourhood, MAXIMUM_DEVIATION_NEIGHBOUR_COUNT = 32 checked before this walk.
  for (var neighbour = 0u; neighbour < MAXIMUM_DEVIATION_NEIGHBOUR_COUNT; neighbour++) {
    if (neighbour >= groupCount) { break; }
    let interval = getDistanceInterval(groupStart + neighbour);
    if (stationLess(station, interval.lower) || stationLess(interval.upper, station)) { continue; }
    if (side > 0 && !stationLess(station, interval.upper)) { continue; }
    if (side < 0 && !stationLess(interval.lower, station)) { continue; }
    nearest = min(nearest, abs(signedDistance(interval, station)));
  }
  return nearest;
}

fn crossingDeviation(
  lower: vec2f, upper: vec2f, firstDelta: f32, secondDelta: f32, groupStart: u32, groupCount: u32
) -> f32 {
  if (!((firstDelta < 0.0 && secondDelta > 0.0) ||
        (firstDelta > 0.0 && secondDelta < 0.0))) { return 0.0; }
  let fraction = abs(firstDelta) / (abs(firstDelta) + abs(secondDelta));
  let crossing = interpolateStation(lower, upper, vec2f(fraction, 0.0));
  return nearestDistance(groupStart, groupCount, crossing, 0);
}
`,body:`
  let key = sortedKeys[sortedKeysOffset + index];
  if (key == NO_MATCH) { return; }
  let targetFeature = key >> 16u;
  let winner = winningRow[winningRowOffset + targetFeature];
  if (winner == NO_MATCH || key != sortedKeys[sortedKeysOffset + winner]) { return; }
  let own = getDistanceInterval(index);
  // A zero-distance interval contributes zero on its inward sides. Any nonzero interval
  // spanning one of its boundaries samples the outward side in the loop below.
  if (all(own.distances == vec2f(0.0))) { return; }
  let groupKey = vec2u(key, orderedSegments[orderedSegmentsOffset + 2u * index]);
  let first = lowerBoundOrderedSegments(0u, index, groupKey);
  let last = upperBoundOrderedSegments(index + 1u, CANDIDATE_CAPACITY, groupKey);
  // Earlier rows with prefix ends at or left of own.lower cannot affect any
  // interior or one-sided sample. Later rows starting at own.upper behave likewise.
  let groupStart = upperBoundUpperEnds(first, index + 1u, orderedStation(own.lower));
  let groupEnd = min(last, groupStart + MAXIMUM_DEVIATION_NEIGHBOUR_COUNT);
  let groupCount = groupEnd - groupStart;
  let outputRow = maximumDeviationsOffset + targetFeature;
  if (groupEnd < last && stationLess(getDistanceInterval(groupEnd).lower, own.upper)) {
    atomicMax(&maximumDeviations[outputRow], MISSING_FLOAT_BITS);
    atomicStore(&featureUnresolved[featureUnresolvedOffset + targetFeature], 1u);
    return;
  }

  var deviation = max(nearestDistance(groupStart, groupCount, own.lower, 1),
    nearestDistance(groupStart, groupCount, own.upper, -1));
  if (groupCount > 1u) {
    // contract-allow: bounded neighbourhood, MAXIMUM_DEVIATION_NEIGHBOUR_COUNT = 32 checked before this walk.
    for (var neighbour = 0u; neighbour < MAXIMUM_DEVIATION_NEIGHBOUR_COUNT; neighbour++) {
      let otherRow = groupStart + neighbour;
      if (otherRow >= groupEnd) { break; }
      if (otherRow == index) { continue; }
      let other = getDistanceInterval(otherRow);
      if (!stationLess(other.lower, own.upper)) { break; }
      // A boundary inside own has coverage even on the side where other is inactive.
      // The inside limit belongs to other's invocation and is zero for a zero-distance interval.
      if (stationLess(own.lower, other.lower)) {
        deviation = max(deviation, nearestDistance(groupStart, groupCount, other.lower, -1));
      }
      if (stationLess(own.lower, other.upper) && stationLess(other.upper, own.upper)) {
        deviation = max(deviation, nearestDistance(groupStart, groupCount, other.upper, 1));
      }
      // Visit each pair of intervals only once for crossings.
      if (otherRow > index) { continue; }
      let lower = select(own.lower, other.lower, stationLess(own.lower, other.lower));
      let upper = select(own.upper, other.upper, stationLess(other.upper, own.upper));
      if (!stationLess(lower, upper)) { continue; }
      let first = vec2f(signedDistance(own, lower), signedDistance(own, upper));
      let second = vec2f(signedDistance(other, lower), signedDistance(other, upper));
      let difference = first - second;
      let reflection = first + second;
      deviation = max(deviation, crossingDeviation(lower, upper, difference.x, difference.y, groupStart, groupCount));
      deviation = max(deviation, crossingDeviation(lower, upper, reflection.x, reflection.y, groupStart, groupCount));
    }
  }
  atomicMax(&maximumDeviations[outputRow], bitcast<u32>(deviation));`})}var L=Object.freeze({maximumSourceEdgeCount:32,maximumTargetEdgeCount:16,maximumPathEdgeCount:4,maximumPathOptionCount:32,maximumEvidencePairCount:256,maximumPathEnumerationIterations:4096,maximumIterations:4096,defaultMaximumIterations:1024}),R=Object.freeze({unmatched:0,resolved:1,unresolved:2}),z=[`edgeCount`,`pathState`,`sourceEdgeRows`,`sourceEdgeDirections`],B=[`complete`,`unresolvedCount`,`invalidCount`,`candidateOverflow`,`iterationCount`,`iterationLimitReached`,`converged`];function xe(t,n,r,o,s){if(e(t,n===void 0==(r===void 0),`topology and output.paths must both be supplied for topology refinement`),n===void 0||r===void 0)return;e(t,typeof n==`object`&&!!n,`topology must be a port map`),e(t,typeof r==`object`&&!!r,`output.paths must be a port map`);let c=i(n,[`sourceEdges`,`targetEdges`,`maximumPathEdgeCount`,`maximumIterations`]),l=i(r,[...z,`status`]);e(t,typeof l.status==`object`&&l.status!==null,`output.paths.status must be a port map`);let d=a(t,l.status,B,`output.paths.status`),f=L,p=c.maximumIterations===void 0?f.defaultMaximumIterations:c.maximumIterations;u(t,`source.lineOffsets.length - 1 with topology`,o,0,f.maximumSourceEdgeCount),u(t,`target.lineOffsets.length - 1 with topology`,s,0,f.maximumTargetEdgeCount),u(t,`topology.maximumPathEdgeCount`,c.maximumPathEdgeCount,1,f.maximumPathEdgeCount),u(t,`topology.maximumIterations`,p,0,f.maximumIterations),V(t,`topology.sourceEdges`,c.sourceEdges,`uint32x3`,o),V(t,`topology.targetEdges`,c.targetEdges,`uint32x3`,s);for(let e of z){let n=e===`edgeCount`||e===`pathState`?s:s*c.maximumPathEdgeCount;V(t,`output.paths.${e}`,l[e],`uint32`,n)}for(let e of B)V(t,`output.paths.status.${e}`,d[e],`uint32`,1);return{topology:Object.freeze({...c,maximumIterations:p}),paths:Object.freeze({...l,status:d})}}function Se(e){return Object.fromEntries([...z.map(t=>[`output.paths.${t}`,e?.[t]]),...B.map(t=>[`output.paths.status.${t}`,e?.status[t]])])}function V(t,n,r,i,a){e(t,r!==void 0,`${n} must be a ${i} view with ${a} rows`),d(r,[i],{id:t,contributor:`GPULinearNetworkConflation`},n),c(t,n,r,a)}var Ce=8,H=B.length+2,we=B.map((e,t)=>`const ${e.toUpperCase()}_WORD: u32 = ${t}u;`).join(`
`),U=`
const SUMMARY_WORDS: u32 = 19u;
const ORIENTED_SUMMARY_WORDS: u32 = ${Ce}u;
const TAIL_WORD: u32 = 1u;
const EVIDENCE_LIMIT_WORD: u32 = 2u;
const FIRST_STATION_WORD: u32 = 2u;
const LAST_STATION_WORD: u32 = 5u;
fn summaryBase(targetEdge: u32, sourceEdge: u32) -> u32 {
  return summariesOffset + (targetEdge * SOURCE_EDGE_COUNT + sourceEdge) * SUMMARY_WORDS;
}
fn orientedSummaryBase(summary: u32, direction: u32) -> u32 {
  return summary + 3u + direction * ORIENTED_SUMMARY_WORDS;
}
`;function Te(e,t){return`
const SOURCE_EDGE_COUNT: u32 = ${e}u;
const CANDIDATE_CAPACITY: u32 = ${t}u;
const SCORE_WORDS: u32 = 11u;
const STATION_WORDS: u32 = 5u;
const MAXIMUM_EVIDENCE_PAIR_COUNT: u32 = ${L.maximumEvidencePairCount}u;
${I}
${P}
${E(`sortedKeys`)}
${U}
${W}

struct OrientedCoverage {
  hasEvidence: bool,
  reversedOrder: bool,
  sourceRow: u32,
  upperProjection: vec2f,
  firstStation: vec3u,
  lastStation: vec3u,
  coverage: vec2f,
}

fn storeOrientedCoverage(base: u32, evidence: OrientedCoverage) {
  if (!evidence.hasEvidence || evidence.reversedOrder || !(evidence.coverage.x > 0.0)) { return; }
  summaries[base] = bitcast<u32>(evidence.coverage.x);
  summaries[base + 1u] = bitcast<u32>(evidence.coverage.y);
  summaries[base + FIRST_STATION_WORD] = evidence.firstStation.x;
  summaries[base + FIRST_STATION_WORD + 1u] = evidence.firstStation.y;
  summaries[base + FIRST_STATION_WORD + 2u] = evidence.firstStation.z;
  summaries[base + LAST_STATION_WORD] = evidence.lastStation.x;
  summaries[base + LAST_STATION_WORD + 1u] = evidence.lastStation.y;
  summaries[base + LAST_STATION_WORD + 2u] = evidence.lastStation.z;
}
`}var Ee=`
  let key = sortedKeys[sortedKeysOffset + index];
  if (!isFeaturePairTail(index, key)) { return; }
  let legacyCoverage = aggregates[aggregatesOffset + index * 3u];
  if (!(legacyCoverage > 0.0)) { return; }
  let destination = summaryBase(key >> 16u, key & 0xffffu);
  summaries[destination] = 1u;
  summaries[destination + TAIL_WORD] = index;
  let first = lowerBoundSortedKeys(0u, index, key);
  let pairCount = index - first + 1u;
  if (pairCount > MAXIMUM_EVIDENCE_PAIR_COUNT) {
    summaries[destination + EVIDENCE_LIMIT_WORD] = 1u;
    return;
  }

  // Target intervals arrive in target segment and ascending start-station order.
  var orientations: array<OrientedCoverage, 2>;
  for (var pair = 0u; pair < pairCount; pair++) {
    let original = sortedIndices[sortedIndicesOffset + first + pair];
    let pairBase = candidatePairsOffset + 2u * original;
    let targetRow = candidatePairs[pairBase];
    let sourceRow = candidatePairs[pairBase + 1u];
    let stationBase = stationEvidenceOffset + original * STATION_WORDS;
    let direction = stationEvidence[stationBase];
    var evidence = orientations[direction];
    if (evidence.reversedOrder) { continue; }

    let scoreBase = scoresOffset + original * SCORE_WORDS;
    let lower = vec2f(scores[scoreBase], scores[scoreBase + 1u]);
    let upper = vec2f(scores[scoreBase + 2u], scores[scoreBase + 3u]);
    let lowerProjection = vec2f(
      bitcast<f32>(stationEvidence[stationBase + 1u]), bitcast<f32>(stationEvidence[stationBase + 2u]));
    let upperProjection = vec2f(
      bitcast<f32>(stationEvidence[stationBase + 3u]), bitcast<f32>(stationEvidence[stationBase + 4u]));
    let lowerKey = orderedStation(lower);
    var unionUpper = upper;
    var contribution = stationSpan(lower, upper);
    if (evidence.hasEvidence) {
      let backwards = select(
        (sourceRow < evidence.sourceRow), (sourceRow > evidence.sourceRow), direction == 1u);
      if (backwards || (sourceRow == evidence.sourceRow && stationLess(lowerProjection, evidence.upperProjection))) {
        evidence.reversedOrder = true;
        orientations[direction] = evidence;
        continue;
      }
      if (evidence.lastStation.x == targetRow) {
        let precedingUpper = vec2f(fromOrderedFloat(evidence.lastStation.y), fromOrderedFloat(evidence.lastStation.z));
        if (stationLess(lower, precedingUpper)) {
          contribution = stationSpan(precedingUpper, upper);
        }
        if (stationLess(upper, precedingUpper)) { unionUpper = precedingUpper; }
      }
    } else {
      evidence.firstStation = vec3u(targetRow, lowerKey.x, lowerKey.y);
    }
    let upperKey = orderedStation(unionUpper);
    evidence.lastStation = vec3u(targetRow, upperKey.x, upperKey.y);
    evidence.sourceRow = sourceRow;
    evidence.upperProjection = upperProjection;
    evidence.hasEvidence = true;
    evidence.coverage = addPathCoverage(evidence.coverage, vec2f(contribution * scores[scoreBase + 9u], 0.0));
    orientations[direction] = evidence;
  }
  storeOrientedCoverage(orientedSummaryBase(destination, 0u), orientations[0u]);
  storeOrientedCoverage(orientedSummaryBase(destination, 1u), orientations[1u]);
`;function De(e,t,n){let r=L;return`
${j}
const SOURCE_EDGE_COUNT: u32 = ${e}u;
const TARGET_EDGE_COUNT: u32 = ${t}u;
const MAXIMUM_PATH_EDGES: u32 = ${n}u;
const MAXIMUM_PATH_OPTIONS: u32 = ${r.maximumPathOptionCount}u;
const MAXIMUM_PATH_ENUMERATION_ITERATIONS: u32 = ${r.maximumPathEnumerationIterations}u;
const OPTION_HEADER_WORDS: u32 = 4u;
const OPTION_COVERAGE_HIGH_WORD: u32 = 1u;
const OPTION_COVERAGE_LOW_WORD: u32 = 2u;
const OPTION_TAIL_WORD: u32 = 3u;
const OPTION_WORDS: u32 = OPTION_HEADER_WORDS + MAXIMUM_PATH_EDGES;
const ROW_WORDS: u32 = 3u;
const PATH_STORAGE_LOSS: u32 = 1u;
const PATH_WORK_LIMIT: u32 = 2u;
const SCORING_LOSS: u32 = 4u;
const TRUNCATED_CANDIDATES: u32 = 8u;
const SELECTION_HEADER_WORDS: u32 = ${H}u;
const WORK_MASK_WORD: u32 = SELECTION_HEADER_WORDS - 2u;
const ANCHOR_MASK_WORD: u32 = SELECTION_HEADER_WORDS - 1u;
const PATH_UNMATCHED: u32 = ${R.unmatched}u;
const PATH_RESOLVED: u32 = ${R.resolved}u;
const PATH_UNRESOLVED: u32 = ${R.unresolved}u;
${we}
fn optionBase(targetEdge: u32, option: u32) -> u32 {
  return pathOptionsOffset + (targetEdge * MAXIMUM_PATH_OPTIONS + option) * OPTION_WORDS;
}
`}function Oe(e,t){return`
fn readSourceEdge(edge: u32) -> vec3u {
  ${e?`let base = sourceEdgesOffset + 3u * edge;
  return vec3u(sourceEdges[base], sourceEdges[base + 1u], sourceEdges[base + 2u]);`:`return vec3u(NO_MATCH, NO_MATCH, 0u);`}
}
fn readTargetEdge(edge: u32) -> vec3u {
  ${t?`let base = targetEdgesOffset + 3u * edge;
  return vec3u(targetEdges[base], targetEdges[base + 1u], targetEdges[base + 2u]);`:`return vec3u(NO_MATCH, NO_MATCH, 0u);`}
}
`}var W=`
${ae}
// A path sums at most four disjoint coverage groups, and a solution sums at most sixteen paths.
fn addPathCoverage(first: vec2f, second: vec2f) -> vec2f {
  let sum = first.x + second.x;
  let remainder = first.y + second.y + getAdditionRoundingError(first.x, second.x, sum);
  let high = sum + remainder;
  return vec2f(high, getAdditionRoundingError(sum, remainder, high));
}
`,ke=`
${U}
${W}
fn precedesOnTarget(previous: u32, following: u32) -> bool {
  let last = previous + LAST_STATION_WORD;
  let first = following + FIRST_STATION_WORD;
  return summaries[last] < summaries[first] ||
    (summaries[last] == summaries[first] &&
      (summaries[last + 1u] < summaries[first + 1u] ||
        (summaries[last + 1u] == summaries[first + 1u] &&
          summaries[last + 2u] <= summaries[first + 2u])));
}
`;function Ae(e){return`
  let rowBase = topologyRowsOffset + index * ROW_WORDS;
  let targetEdge = readTargetEdge(index);
  var loss = ${e?`select(0u, SCORING_LOSS, featureUnresolved[featureUnresolvedOffset + index] != 0u) |
    select(0u, TRUNCATED_CANDIDATES, truncatedFeatures[truncatedFeaturesOffset + index] != 0u)`:`0u`};
  var candidateCount = 0u;
  for (var sourceEdge = 0u; sourceEdge < SOURCE_EDGE_COUNT; sourceEdge++) {
    let summary = summaryBase(index, sourceEdge);
    candidateCount += summaries[summary];
    if (summaries[summary + EVIDENCE_LIMIT_WORD] != 0u) { loss |= PATH_WORK_LIMIT; }
  }
  topologyRows[rowBase] = candidateCount;
  topologyRows[rowBase + 1u] = 0u;
  topologyRows[rowBase + 2u] = loss;
  if (candidateCount == 0u || targetEdge.z == 0u || targetEdge.z > 3u) { return; }
  let closesAtStart = targetEdge.x == targetEdge.y;
  var pathCount = 0u;
  var depth = 0u;
  var nextEdge: array<u32, MAXIMUM_PATH_EDGES + 1u>;
  var pathEdges: array<u32, MAXIMUM_PATH_EDGES>;
  var pathNodes: array<u32, MAXIMUM_PATH_EDGES + 1u>;
  var coverageAtDepth: array<vec2f, MAXIMUM_PATH_EDGES + 1u>;
  nextEdge[0u] = 0u;
  coverageAtDepth[0u] = vec2f(0.0);
  for (var iteration = 0u; iteration < MAXIMUM_PATH_ENUMERATION_ITERATIONS; iteration++) {
    let directed = nextEdge[depth];
    if (directed == 2u * SOURCE_EDGE_COUNT) {
      if (depth == 0u) { return; }
      depth--;
      continue;
    }
    nextEdge[depth]++;
    let sourceRow = directed >> 1u;
    let direction = directed & 1u;
    let group = summaryBase(index, sourceRow);
    let summary = orientedSummaryBase(group, direction);
    let coverage = vec2f(bitcast<f32>(summaries[summary]), bitcast<f32>(summaries[summary + 1u]));
    if (!(coverage.x > 0.0)) { continue; }
    let sourceEdge = readSourceEdge(sourceRow);
    let reverse = direction == 1u;
    let allowed = select(sourceEdge.z, ((sourceEdge.z & 1u) << 1u) | ((sourceEdge.z & 2u) >> 1u), reverse);
    if ((allowed & targetEdge.z) != targetEdge.z) { continue; }
    let startNode = select(sourceEdge.x, sourceEdge.y, reverse);
    let endNode = select(sourceEdge.y, sourceEdge.x, reverse);
    if (depth == 0u) {
      pathNodes[0u] = startNode;
    } else {
      if (pathNodes[depth] != startNode) { continue; }
      let previous = pathEdges[depth - 1u];
      let previousSummary = orientedSummaryBase(summaryBase(index, previous >> 1u), previous & 1u);
      if (!precedesOnTarget(previousSummary, summary)) { continue; }
    }
    let closesPath = endNode == pathNodes[0u];
    if (closesPath && !closesAtStart) { continue; }
    var repeatsEdgeOrJunction = false;
    // The start junction may close a loop. Every source edge is used once, in either direction.
    for (var prefixEdge = 0u; prefixEdge < depth; prefixEdge++) {
      if ((pathEdges[prefixEdge] >> 1u) == sourceRow || pathNodes[prefixEdge + 1u] == endNode) {
        repeatsEdgeOrJunction = true;
        break;
      }
    }
    if (repeatsEdgeOrJunction) { continue; }
    if (depth == MAXIMUM_PATH_EDGES) {
      topologyRows[rowBase + 2u] |= PATH_STORAGE_LOSS;
      continue;
    }

    let length = depth + 1u;
    pathEdges[depth] = directed;
    pathNodes[length] = endNode;
    let pathCoverage = addPathCoverage(coverageAtDepth[depth], coverage);
    coverageAtDepth[length] = pathCoverage;
    if (closesPath == closesAtStart) {
      if (pathCount == MAXIMUM_PATH_OPTIONS) {
        topologyRows[rowBase + 2u] |= PATH_STORAGE_LOSS;
        return;
      }
      let destination = optionBase(index, pathCount);
      pathOptions[destination] = length;
      pathOptions[destination + OPTION_COVERAGE_HIGH_WORD] = bitcast<u32>(pathCoverage.x);
      pathOptions[destination + OPTION_COVERAGE_LOW_WORD] = bitcast<u32>(pathCoverage.y);
      pathOptions[destination + OPTION_TAIL_WORD] = select(NO_MATCH, summaries[group + TAIL_WORD], length == 1u);
      for (var station = 0u; station < length; station++) {
        pathOptions[destination + OPTION_HEADER_WORDS + station] = pathEdges[station];
      }
      pathCount++;
      topologyRows[rowBase + 1u] = pathCount;
    }
    // A unique corridor owner is an anchor. A closed loop cannot be extended.
    if (candidateCount > 1u && !closesPath) {
      depth = length;
      nextEdge[depth] = 0u;
    }
  }
  topologyRows[rowBase + 2u] |= PATH_WORK_LIMIT;
`}var je=`
${W}
fn validEdgeTopology(edge: vec3u) -> bool {
  return edge.x != NO_MATCH && edge.y != NO_MATCH && edge.z <= 3u;
}
fn pathJunction(base: u32, length: u32, station: u32) -> u32 {
  let directed = pathOptions[base + OPTION_HEADER_WORDS + min(station, length - 1u)];
  let edge = readSourceEdge(directed >> 1u);
  let endpoint = (directed & 1u) ^ select(0u, 1u, station == length);
  return edge[endpoint];
}
fn compatiblePaths(firstTarget: u32, firstBase: u32, secondTarget: u32, secondBase: u32) -> bool {
  let firstLength = pathOptions[firstBase];
  let secondLength = pathOptions[secondBase];
  let firstEdge = readTargetEdge(firstTarget);
  let secondEdge = readTargetEdge(secondTarget);
  for (var firstStation = 0u; firstStation <= firstLength; firstStation++) {
    let firstNode = pathJunction(firstBase, firstLength, firstStation);
    let firstIsEndpoint = firstStation == 0u || firstStation == firstLength;
    let firstTargetNode = firstEdge[select(0u, 1u, firstStation == firstLength)];
    for (var secondStation = 0u; secondStation <= secondLength; secondStation++) {
      if (firstStation < firstLength && secondStation < secondLength) {
        let firstRow = pathOptions[firstBase + OPTION_HEADER_WORDS + firstStation] >> 1u;
        let secondRow = pathOptions[secondBase + OPTION_HEADER_WORDS + secondStation] >> 1u;
        if (firstRow == secondRow) { return false; }
      }
      let secondNode = pathJunction(secondBase, secondLength, secondStation);
      let secondIsEndpoint = secondStation == 0u || secondStation == secondLength;
      let secondTargetNode = secondEdge[select(0u, 1u, secondStation == secondLength)];
      let mustMeet = firstIsEndpoint && secondIsEndpoint && firstTargetNode == secondTargetNode;
      if ((firstNode == secondNode) != mustMeet) { return false; }
    }
  }
  return true;
}
`,Me=`
  let destination = selectionOffset + SELECTION_HEADER_WORDS;
  var participating: array<u32, ${L.maximumTargetEdgeCount}>;
  var participatingCount = 0u;
  var invalid = 0u;
  var storageLoss = false;
  var workLimit = false;
  let geometryInvalidFrame = geometryInvalid[geometryInvalidOffset] != 0u;
  var inputLoss = geometryInvalidFrame || geometryOverflow[geometryOverflowOffset] != 0u;
  var workMask = 0u;
  var anchorMask = 0u;
  for (var sourceRow = 0u; sourceRow < SOURCE_EDGE_COUNT; sourceRow++) {
    if (!validEdgeTopology(readSourceEdge(sourceRow))) { invalid++; }
  }
  for (var targetRow = 0u; targetRow < TARGET_EDGE_COUNT; targetRow++) {
    selection[destination + targetRow] = NO_MATCH;
    let targetEdge = readTargetEdge(targetRow);
    if (!validEdgeTopology(targetEdge)) { invalid++; }
    let base = topologyRowsOffset + targetRow * ROW_WORDS;
    let candidateCount = topologyRows[base];
    let loss = topologyRows[base + 2u];
    let rowBit = 1u << targetRow;
    if (candidateCount == 1u && !geometryInvalidFrame && (loss & (SCORING_LOSS | TRUNCATED_CANDIDATES)) == 0u) {
      anchorMask |= rowBit;
    }
    if (targetEdge.z == 0u) { continue; }
    if (candidateCount > 0u || loss != 0u) { workMask |= rowBit; }
    inputLoss = inputLoss || (loss & (SCORING_LOSS | TRUNCATED_CANDIDATES)) != 0u;
    storageLoss = storageLoss || (loss & PATH_STORAGE_LOSS) != 0u;
    workLimit = workLimit || (loss & PATH_WORK_LIMIT) != 0u;
    if (topologyRows[base + 1u] == 0u) { continue; }
    participating[participatingCount] = targetRow;
    participatingCount++;
  }

  var iterationCount = 0u;
  var searchExhausted = false;
  var searchFinished = false;
  if (!inputLoss && invalid == 0u) {
    if (participatingCount == 0u) {
      searchFinished = true;
    } else {
      var nextOption: array<u32, ${L.maximumTargetEdgeCount}>;
      var chosenOption: array<u32, ${L.maximumTargetEdgeCount}>;
      var matchedAtDepth: array<u32, ${L.maximumTargetEdgeCount}>;
      var coverageAtDepth: array<vec2f, ${L.maximumTargetEdgeCount}>;
      var bestMatched = 0u;
      var bestScore = vec2f(0.0);
      var depth = 0u;
      nextOption[0u] = 0u;
      matchedAtDepth[0u] = 0u;
      coverageAtDepth[0u] = vec2f(0.0);
      for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration++) {
        iterationCount++;
        let targetRow = participating[depth];
        let option = nextOption[depth];
        let optionCount = topologyRows[topologyRowsOffset + targetRow * ROW_WORDS + 1u];
        if (option > optionCount) {
          if (depth == 0u) { searchFinished = true; break; }
          depth--;
          continue;
        }
        nextOption[depth]++;
        let matched = option < optionCount;
        let matchCount = matchedAtDepth[depth] + select(0u, 1u, matched);
        if (matchCount + participatingCount - depth - 1u < bestMatched) { continue; }
        var score = coverageAtDepth[depth];
        chosenOption[depth] = NO_MATCH;
        if (matched) {
          let base = optionBase(targetRow, option);
          var compatible = true;
          for (var earlier = 0u; earlier < depth; earlier++) {
            if (chosenOption[earlier] == NO_MATCH) { continue; }
            let otherRow = participating[earlier];
            if (!compatiblePaths(targetRow, base, otherRow, optionBase(otherRow, chosenOption[earlier]))) {
              compatible = false;
              break;
            }
          }
          if (!compatible) { continue; }
          chosenOption[depth] = option;
          score = addPathCoverage(score, vec2f(
            bitcast<f32>(pathOptions[base + OPTION_COVERAGE_HIGH_WORD]),
            bitcast<f32>(pathOptions[base + OPTION_COVERAGE_LOW_WORD])
          ));
        }
        if (depth + 1u == participatingCount) {
          let greaterScore = score.x > bestScore.x || (score.x == bestScore.x && score.y > bestScore.y);
          if (matchCount > bestMatched || (matchCount == bestMatched && greaterScore)) {
            bestMatched = matchCount;
            bestScore = score;
            // Equal results keep the first assignment in target and directed source row order.
            for (var row = 0u; row < participatingCount; row++) {
              selection[destination + participating[row]] = chosenOption[row];
            }
          }
        } else {
          depth++;
          nextOption[depth] = 0u;
          matchedAtDepth[depth] = matchCount;
          coverageAtDepth[depth] = score;
        }
      }
      searchExhausted = !searchFinished;
    }
  }
  let complete = searchFinished && !storageLoss && !workLimit;
  if (geometryInvalidFrame || invalid != 0u) { workMask = (1u << TARGET_EDGE_COUNT) - 1u; }
  selection[selectionOffset + COMPLETE_WORD] = select(0u, 1u, complete);
  selection[selectionOffset + UNRESOLVEDCOUNT_WORD] = select(countOneBits(workMask), 0u, complete);
  selection[selectionOffset + INVALIDCOUNT_WORD] = invalid;
  selection[selectionOffset + CANDIDATEOVERFLOW_WORD] = select(0u, 1u, storageLoss);
  selection[selectionOffset + ITERATIONCOUNT_WORD] = iterationCount;
  selection[selectionOffset + ITERATIONLIMITREACHED_WORD] = select(0u, 1u, workLimit || searchExhausted);
  selection[selectionOffset + CONVERGED_WORD] = select(0u, 1u, complete);
  selection[selectionOffset + WORK_MASK_WORD] = workMask;
  selection[selectionOffset + ANCHOR_MASK_WORD] = anchorMask;
`;function Ne(e){return`
  let option = selection[selectionOffset + SELECTION_HEADER_WORDS + index];
  let complete = selection[selectionOffset + COMPLETE_WORD] != 0u;
  let rowBit = 1u << index;
  let work = (selection[selectionOffset + WORK_MASK_WORD] & rowBit) != 0u;
  var state = PATH_UNMATCHED;
  if (!complete && work) {
    state = PATH_UNRESOLVED;
  } else if (option != NO_MATCH) {
    state = PATH_RESOLVED;
  }
  var length = 0u;
  var base = 0u;
  if (option != NO_MATCH) {
    base = optionBase(index, option);
    length = pathOptions[base];
  }
  pathState[pathStateOffset + index] = state;
  edgeCount[edgeCountOffset + index] = length;
  ${e?`
  if (state == PATH_RESOLVED && length == 1u) {
    winningRow[winningRowOffset + index] = pathOptions[base + OPTION_TAIL_WORD];
  } else if (state == PATH_RESOLVED ||
      (selection[selectionOffset + ANCHOR_MASK_WORD] & rowBit) == 0u) {
    winningRow[winningRowOffset + index] = NO_MATCH;
  }`:``}
  for (var station = 0u; station < MAXIMUM_PATH_EDGES; station++) {
    var row = NO_MATCH;
    var direction = NO_MATCH;
    if (station < length) {
      let directed = pathOptions[base + OPTION_HEADER_WORDS + station];
      row = directed >> 1u;
      direction = directed & 1u;
    }
    let destination = index * MAXIMUM_PATH_EDGES + station;
    sourceEdgeRows[sourceEdgeRowsOffset + destination] = row;
    sourceEdgeDirections[sourceEdgeDirectionsOffset + destination] = direction;
  }
`}var G=O;function Pe(e){let{sourceEdges:t,targetEdges:n,maximumPathEdgeCount:r}=e,i=n.length;return{summaries:Math.max(1,t.length*i*19),pathOptions:Math.max(1,i*L.maximumPathOptionCount*(4+r)),rows:Math.max(1,i*3),truncatedFeatures:Math.max(1,i),selection:H+i}}function Fe(e){return Object.fromEntries(Object.entries(Pe(e)).map(([e,t])=>[`topology ${e} scratch`,t*Uint32Array.BYTES_PER_ELEMENT]))}function Ie(e,t,n,i){let{topology:a,paths:o,geometryStatus:s}=n,{sourceEdges:c,targetEdges:l,maximumPathEdgeCount:u}=a,d=Pe(a),f=r(e,`${t}-path-summaries`,`uint32`,d.summaries),p=r(e,`${t}-path-options`,`uint32`,d.pathOptions),m=r(e,`${t}-path-rows`,`uint32`,d.rows),h=r(e,`${t}-path-selection`,`uint32`,d.selection),g=i?r(e,`${t}-truncated-features`,`uint32`,d.truncatedFeatures):void 0,_=De(c.length,l.length,u),v=Oe(c.length>0,l.length>0),C=[...c.length>0?[b(`sourceEdges`,c)]:[],...l.length>0?[b(`targetEdges`,l)]:[]],w=[S(e,{id:`${t}-clear-path-summaries`,operation:G,view:f,type:`u32`,value:`0u`})];return i&&g&&w.push(S(e,{id:`${t}-clear-truncated-features`,operation:G,view:g,type:`u32`,value:`0u`}),x(e,{id:`${t}-collect-truncated-features`,operation:G,variant:`collect-truncated-features`,invocationCount:i.candidateTruncated.length,bindings:[b(`candidateTruncated`,i.candidateTruncated),b(`targetSegments`,i.targetSegments),b(`truncatedFeatures`,g,`atomic`)],declarations:`${j}
const SEGMENT_WORDS: u32 = 8u;`,body:`if (candidateTruncated[candidateTruncatedOffset + index] == 0u) { return; }
  let feature = targetSegments[targetSegmentsOffset + index * SEGMENT_WORDS + 4u];
  if (feature != NO_MATCH) { atomicStore(&truncatedFeatures[truncatedFeaturesOffset + feature], 1u); }`}),x(e,{id:`${t}-summarize-path-candidates`,operation:G,variant:`summarize-path-candidates`,invocationCount:i.sortedKeys.length,bindings:[b(`sortedKeys`,i.sortedKeys),b(`sortedIndices`,i.sortedIndices),b(`aggregates`,i.aggregates),b(`candidatePairs`,i.candidatePairs),b(`stationEvidence`,i.stationEvidence),b(`scores`,i.scores),b(`summaries`,f,`read_write`)],modules:[y],declarations:Te(c.length,i.sortedKeys.length),body:Ee})),l.length>0&&w.push(x(e,{id:`${t}-enumerate-paths`,operation:G,variant:`enumerate-paths`,invocationCount:l.length,bindings:[...C,b(`summaries`,f),b(`pathOptions`,p,`read_write`),b(`topologyRows`,m,`read_write`),...i&&g?[b(`featureUnresolved`,i.featureUnresolved),b(`truncatedFeatures`,g)]:[]],declarations:`${_}\n${v}\n${ke}`,body:Ae(!!(i&&g))})),w.push(x(e,{id:`${t}-solve-paths`,operation:G,variant:`solve-paths`,invocationCount:1,bindings:[...C,b(`pathOptions`,p),b(`topologyRows`,m),b(`selection`,h,`read_write`),b(`geometryInvalid`,s.invalidCount),b(`geometryOverflow`,s.candidateOverflow)],declarations:`${_}\n${v}\n${je}
override MAXIMUM_ITERATIONS: u32;`,constants:{MAXIMUM_ITERATIONS:a.maximumIterations??L.defaultMaximumIterations},body:Me}),x(e,{id:`${t}-publish-path-status`,operation:G,variant:`publish-path-status`,invocationCount:1,bindings:[b(`selection`,h),...B.map(e=>b(e,o.status[e],`read_write`))],body:B.map((e,t)=>`${e}[${e}Offset] = selection[selectionOffset + ${t}u];`).join(`
`)})),l.length>0&&w.push(x(e,{id:`${t}-publish-paths`,operation:G,variant:`publish-paths`,invocationCount:l.length,bindings:[b(`pathOptions`,p),b(`selection`,h),...i?[b(`winningRow`,i.winningRow,`read_write`)]:[],b(`pathState`,o.pathState,`read_write`),b(`edgeCount`,o.edgeCount,`read_write`),b(`sourceEdgeRows`,o.sourceEdgeRows,`read_write`),b(`sourceEdgeDirections`,o.sourceEdgeDirections,`read_write`)],declarations:_,body:Ne(!!i)})),w}var K=O,q=`const SCORE_WORDS: u32 = 11u;`,Le=`
${j}
const RESULT_WORDS: u32 = 6u;
fn writeMissing(row: u32) {
  let base = resultsOffset + row * RESULT_WORDS;
  results[base] = NO_MATCH;
  results[base + 1u] = 0u;
  results[base + 2u] = 0u;
  results[base + 3u] = MISSING_FLOAT_BITS;
  results[base + 4u] = MISSING_FLOAT_BITS;
  results[base + 5u] = MISSING_FLOAT_BITS;
}
`;function Re(e,t){let{id:n,candidatePairs:i,sourceSegments:a,targetSegments:o,parameters:s,segmentPairs:c}=t,l=i.length,u=[],d=r(e,`${n}-pair-keys`,`uint32`,l),f=r(e,`${n}-segment-keys`,`uint32`,l),p=r(e,`${n}-interval-start-high-keys`,`uint32`,l),m=r(e,`${n}-interval-start-low-keys`,`uint32`,l),h=r(e,`${n}-feature-unresolved`,`uint32`,t.targetFeatureCount),g=r(e,`${n}-indices`,`uint32`,l),_=r(e,`${n}-scores`,`float32`,l*11),v=t.topologyStage?r(e,`${n}-candidate-stations`,`uint32`,l*5):void 0,C=c?r(e,`${n}-accepted`,`uint32`,l):void 0;u.push(S(e,{id:`${n}-clear-unresolved`,operation:K,view:h,type:`u32`,value:`0u`}),x(e,{id:`${n}-score-pairs`,operation:K,variant:`score-pairs`,invocationCount:l,bindings:[b(`candidatePairs`,i),b(`sourceSegments`,a),b(`targetSegments`,o),b(`parameters`,s),b(`pairKeys`,d,`read_write`),b(`scores`,_,`read_write`),b(`featureUnresolved`,h,`atomic`)],modules:[y],declarations:F,body:ye}),x(e,{id:`${n}-score-indices`,operation:K,variant:`score-indices`,invocationCount:l,bindings:[b(`candidatePairs`,i),b(`pairKeys`,d),b(`scores`,_),b(`indices`,g,`read_write`),b(`segmentKeys`,f,`read_write`),b(`startHighKeys`,p,`read_write`),b(`startLowKeys`,m,`read_write`),...C?[b(`flags`,C,`read_write`)]:[]],declarations:`${j}
${q}
${N}`,body:`indices[indicesOffset + index] = index;
  let accepted = pairKeys[pairKeysOffset + index] != NO_MATCH;
  ${C?`flags[flagsOffset + index] = select(0u, 1u, accepted);`:``}
  segmentKeys[segmentKeysOffset + index] = 0u;
  startHighKeys[startHighKeysOffset + index] = 0u;
  startLowKeys[startLowKeysOffset + index] = 0u;
  if (accepted) {
    let scoreBase = scoresOffset + index * SCORE_WORDS;
    segmentKeys[segmentKeysOffset + index] = candidatePairs[candidatePairsOffset + 2u * index];
    startHighKeys[startHighKeysOffset + index] = orderedFloat(scores[scoreBase]);
    startLowKeys[startLowKeysOffset + index] = orderedFloat(scores[scoreBase + 1u]);
  }`})),v&&u.push(x(e,{id:`${n}-path-candidate-stations`,operation:K,variant:`path-candidate-stations`,invocationCount:l,bindings:[b(`candidatePairs`,i),b(`pairKeys`,d),b(`sourceSegments`,a),b(`targetSegments`,o),b(`scores`,_),b(`stationEvidence`,v,`read_write`)],modules:[y],declarations:`${F}
const STATION_WORDS: u32 = 5u;`,body:`if (pairKeys[pairKeysOffset + index] == NO_MATCH) { return; }
  let pairBase = candidatePairsOffset + 2u * index;
  let sourceBase = sourceSegmentsOffset + candidatePairs[pairBase + 1u] * SEGMENT_WORDS;
  let targetBase = targetSegmentsOffset + candidatePairs[pairBase] * SEGMENT_WORDS;
  let sourceStart = vec2f(bitcast<f32>(sourceSegments[sourceBase]), bitcast<f32>(sourceSegments[sourceBase + 1u]));
  let sourceEnd = vec2f(bitcast<f32>(sourceSegments[sourceBase + 2u]), bitcast<f32>(sourceSegments[sourceBase + 3u]));
  let targetStart = vec2f(bitcast<f32>(targetSegments[targetBase]), bitcast<f32>(targetSegments[targetBase + 1u]));
  let targetEnd = vec2f(bitcast<f32>(targetSegments[targetBase + 2u]), bitcast<f32>(targetSegments[targetBase + 3u]));
  let sourceDelta = subtractPosition(sourceEnd, sourceStart);
  let signedDot = projectAlong(sourceDelta, subtractPosition(targetEnd, targetStart));
  let reverse = stationLess(signedDot, STATION_ZERO);
  let alongFirst = projectAlong(sourceDelta, subtractPosition(targetStart, sourceStart));
  let alongSecond = projectAlong(sourceDelta, subtractPosition(targetEnd, sourceStart));
  let scoreBase = scoresOffset + index * SCORE_WORDS;
  let first = interpolateStation(alongFirst, alongSecond, vec2f(scores[scoreBase], scores[scoreBase + 1u]));
  let second = interpolateStation(alongFirst, alongSecond, vec2f(scores[scoreBase + 2u], scores[scoreBase + 3u]));
  let destination = stationEvidenceOffset + index * STATION_WORDS;
  stationEvidence[destination] = select(0u, 1u, reverse);
  stationEvidence[destination + 1u] = bitcast<u32>(select(first.x, -first.x, reverse));
  stationEvidence[destination + 2u] = bitcast<u32>(select(first.y, -first.y, reverse));
  stationEvidence[destination + 3u] = bitcast<u32>(select(second.x, -second.x, reverse));
  stationEvidence[destination + 4u] = bitcast<u32>(select(second.y, -second.y, reverse));`})),c&&C&&u.push(...Ue(e,n,c,i,_,g,C));let w=ie(e,{id:`${n}-interval-order`,operation:K,indices:g,indicesAreIdentity:!0,keys:[{view:d},{view:f,keyBits:re(o.length/8-1)},{view:p},{view:m}]});u.push(...w.nodes);let{aggregates:T,orderedSegments:ee,upperEnds:te}=ze(e,u,n,w.sortedPrimaryKeys,w.sortedIndices,f,_);return u.push(...Be(e,t,w.sortedPrimaryKeys,w.sortedIndices,T,ee,te,_,h,v)),u}function ze(e,t,n,i,a,o,s){let c=i.length,l=r(e,`${n}-ordered-segments`,`uint32x2`,c),u=r(e,`${n}-upper-first`,`uint32x2`,c),d=r(e,`${n}-upper-second`,`uint32x2`,c);t.push(x(e,{id:`${n}-ordered-ends`,operation:K,variant:`ordered-ends`,invocationCount:c,bindings:[b(`sortedKeys`,i),b(`sortedIndices`,a),b(`segmentKeys`,o),b(`scores`,s),b(`orderedSegments`,l,`read_write`),b(`upperEnds`,u,`read_write`)],declarations:`${j}\n${q}\n${N}`,body:`let segmentBase = orderedSegmentsOffset + 2u * index;
  orderedSegments[segmentBase] = NO_MATCH;
  orderedSegments[segmentBase + 1u] = sortedKeys[sortedKeysOffset + index];
  let upperBase = upperEndsOffset + 2u * index;
  upperEnds[upperBase] = 0u;
  upperEnds[upperBase + 1u] = 0u;
  if (sortedKeys[sortedKeysOffset + index] == NO_MATCH) { return; }
  let original = sortedIndices[sortedIndicesOffset + index];
  orderedSegments[segmentBase] = segmentKeys[segmentKeysOffset + original];
  let scoreBase = scoresOffset + original * SCORE_WORDS;
  let upper = orderedStation(vec2f(scores[scoreBase + 2u], scores[scoreBase + 3u]));
  upperEnds[upperBase] = upper.y;
  upperEnds[upperBase + 1u] = upper.x;`}));let f=`fn sameSegment(first: u32, second: u32) -> bool {
  return sortedKeys[sortedKeysOffset + first] == sortedKeys[sortedKeysOffset + second] &&
    orderedSegments[orderedSegmentsOffset + 2u * first] == orderedSegments[orderedSegmentsOffset + 2u * second];
}`,p=u,m=d;for(let r=1;r<c;r*=2)t.push(x(e,{id:`${n}-prefix-end-${r}`,operation:K,variant:`prefix-end`,invocationCount:c,bindings:[b(`sortedKeys`,i),b(`orderedSegments`,l),b(`inputEnds`,p),b(`outputEnds`,m,`read_write`)],declarations:`override STRIDE: u32;\n${f}`,constants:{STRIDE:r},body:`let base = inputEndsOffset + 2u * index;
  var upperEnd = vec2u(inputEnds[base + 1u], inputEnds[base]);
  if (index >= STRIDE && sameSegment(index, index - STRIDE)) {
    let previous = base - 2u * STRIDE;
    let earlier = vec2u(inputEnds[previous + 1u], inputEnds[previous]);
    if (upperEnd.x < earlier.x || (upperEnd.x == earlier.x && upperEnd.y < earlier.y)) {
      upperEnd = earlier;
    }
  }
  let destination = outputEndsOffset + 2u * index;
  outputEnds[destination] = upperEnd.y;
  outputEnds[destination + 1u] = upperEnd.x;`})),[p,m]=[m,p];let h=r(e,`${n}-coverage-first`,`float32x3`,c),g=r(e,`${n}-coverage-second`,`float32x3`,c);t.push(x(e,{id:`${n}-new-coverage`,operation:K,variant:`new-coverage`,invocationCount:c,bindings:[b(`sortedKeys`,i),b(`sortedIndices`,a),b(`orderedSegments`,l),b(`scores`,s),b(`upperEnds`,p),b(`coverage`,h,`read_write`)],modules:[y],declarations:`${j}\n${q}\n${f}\n${P}`,body:`let base = coverageOffset + 3u * index;
  if (sortedKeys[sortedKeysOffset + index] == NO_MATCH) {
    coverage[base] = 0.0;
    coverage[base + 1u] = 0.0;
    coverage[base + 2u] = 0.0;
    return;
  }
  let original = sortedIndices[sortedIndicesOffset + index];
  let scoreBase = scoresOffset + original * SCORE_WORDS;
  var lower = vec2f(scores[scoreBase], scores[scoreBase + 1u]);
  if (index > 0u && sameSegment(index, index - 1u)) {
    let previous = upperEndsOffset + 2u * (index - 1u);
    let earlier = vec2f(fromOrderedFloat(upperEnds[previous + 1u]), fromOrderedFloat(upperEnds[previous]));
    if (stationLess(lower, earlier)) { lower = earlier; }
  }
  let upper = vec2f(scores[scoreBase + 2u], scores[scoreBase + 3u]);
  coverage[base] = stationSpan(lower, upper) * scores[scoreBase + 9u];
  coverage[base + 1u] = scores[scoreBase + 4u];
  coverage[base + 2u] = scores[scoreBase + 5u];`}));let _=h,v=g;for(let r=1;r<c;r*=2)t.push(x(e,{id:`${n}-prefix-coverage-${r}`,operation:K,variant:`prefix-coverage`,invocationCount:c,bindings:[b(`sortedKeys`,i),b(`inputCoverage`,_),b(`outputCoverage`,v,`read_write`)],declarations:`override STRIDE: u32;`,constants:{STRIDE:r},body:`let base = inputCoverageOffset + 3u * index;
  var covered = inputCoverage[base];
  var minimumMeasure = inputCoverage[base + 1u];
  var maximumMeasure = inputCoverage[base + 2u];
  if (index >= STRIDE && sortedKeys[sortedKeysOffset + index] == sortedKeys[sortedKeysOffset + index - STRIDE]) {
    let previous = base - 3u * STRIDE;
    covered += inputCoverage[previous];
    minimumMeasure = min(minimumMeasure, inputCoverage[previous + 1u]);
    maximumMeasure = max(maximumMeasure, inputCoverage[previous + 2u]);
  }
  let destination = outputCoverageOffset + 3u * index;
  outputCoverage[destination] = covered;
  outputCoverage[destination + 1u] = minimumMeasure;
  outputCoverage[destination + 2u] = maximumMeasure;`})),[_,v]=[v,_];return{aggregates:_,orderedSegments:l,upperEnds:p}}function Be(e,t,n,i,a,o,s,c,l,u){let{id:d,targetFeatureCount:f,targetSegments:p,candidatePairs:m,assignmentRows:h}=t,g=r(e,`${d}-winning-score`,`uint32`,f),_=r(e,`${d}-maximum-deviations`,`uint32`,f),y=r(e,`${d}-winning-row`,`uint32`,f),S={operation:K,invocationCount:n.length,declarations:`const CANDIDATE_CAPACITY: u32 = ${n.length}u;\n${I}`},C=`let key = sortedKeys[sortedKeysOffset + index];
  if (!isFeaturePairTail(index, key)) { return; }
  let lengthBits = bitcast<u32>(aggregates[aggregatesOffset + 3u * index]);
  if (lengthBits == 0u) { return; }
  let targetFeature = key >> 16u;`;return[x(e,{id:`${d}-clear-winners`,operation:K,variant:`clear-winners`,invocationCount:f,bindings:[b(`winningScore`,g,`read_write`),b(`winningRow`,y,`read_write`),b(`maximumDeviations`,_,`read_write`)],declarations:j,body:`winningScore[winningScoreOffset + index] = 0u;
  winningRow[winningRowOffset + index] = NO_MATCH;
  maximumDeviations[maximumDeviationsOffset + index] = 0u;`}),x(e,{...S,id:`${d}-greatest-length`,variant:`greatest-length`,bindings:[b(`sortedKeys`,n),b(`aggregates`,a),b(`winningScore`,g,`atomic`)],body:`${C}
  atomicMax(&winningScore[winningScoreOffset + targetFeature], lengthBits);`}),x(e,{...S,id:`${d}-break-ties`,variant:`break-ties`,bindings:[b(`sortedKeys`,n),b(`aggregates`,a),b(`winningScore`,g),b(`winningRow`,y,`atomic`)],body:`${C}
  if (lengthBits == winningScore[winningScoreOffset + targetFeature]) {
    atomicMin(&winningRow[winningRowOffset + targetFeature], index);
  }`}),...t.topologyStage&&u&&t.candidateTruncated?Ie(e,d,t.topologyStage,{sortedKeys:n,sortedIndices:i,aggregates:a,candidatePairs:m,candidateTruncated:t.candidateTruncated,targetSegments:p,stationEvidence:u,scores:c,winningRow:y,featureUnresolved:l}):[],be(e,{id:d,sortedKeys:n,sortedIndices:i,orderedSegments:o,upperEnds:s,scores:c,winningRow:y,maximumDeviations:_,featureUnresolved:l}),...new v({id:`${d}-total-unresolved`,input:l,output:t.unresolvedCount,operation:`sum`}).getCommandNodes(e),x(e,{id:`${d}-gather-assignment`,operation:K,variant:`gather-assignment`,invocationCount:f,bindings:[b(`winningRow`,y),b(`sortedKeys`,n),b(`sortedIndices`,i),b(`aggregates`,a),b(`candidatePairs`,m),b(`targetSegments`,p),b(`maximumDeviations`,_),b(`results`,h,`read_write`)],declarations:`${Le}
const SEGMENT_WORDS: u32 = 8u;`,body:`let winner = winningRow[winningRowOffset + index];
  if (winner == NO_MATCH) { writeMissing(index); return; }
  let key = sortedKeys[sortedKeysOffset + winner];
  let aggregate = aggregatesOffset + 3u * winner;
  let original = sortedIndices[sortedIndicesOffset + winner];
  let vertexRow = candidatePairs[candidatePairsOffset + 2u * original];
  let lineLength = bitcast<f32>(targetSegments[targetSegmentsOffset + vertexRow * SEGMENT_WORDS + 5u]);
  let coverage = aggregates[aggregate];
  let base = resultsOffset + index * RESULT_WORDS;
  results[base] = key & 0xffffu;
  results[base + 1u] = bitcast<u32>(coverage);
  results[base + 2u] = bitcast<u32>(clamp(coverage / lineLength, 0.0, 1.0));
  results[base + 3u] = bitcast<u32>(aggregates[aggregate + 1u]);
  results[base + 4u] = bitcast<u32>(aggregates[aggregate + 2u]);
  results[base + 5u] = maximumDeviations[maximumDeviationsOffset + index];`})]}function Ve(e,t,n,r){return x(e,{id:`${t}-empty-assignment`,operation:K,variant:`empty-assignment`,invocationCount:r,bindings:[b(`results`,n,`read_write`)],declarations:Le,body:`writeMissing(index);`})}function He(e,t,n,r){let{output:i,sourceAttribute:a}=r,o=r.target.lineOffsets.length-1,s=`${j}
const RESULT_WORDS: u32 = 6u;`,c=[x(e,{id:`${t}-publish-features`,operation:K,variant:`publish-features`,invocationCount:o,bindings:[b(`results`,n),b(`matchedSourceRows`,i.matchedSourceRows,`read_write`),b(`matchedLength`,i.matchedLength,`read_write`),b(`coveredFraction`,i.coveredFraction,`read_write`),b(`matchedSourceInterval`,i.matchedSourceInterval,`read_write`),b(`maximumDeviation`,i.maximumDeviation,`read_write`),b(`validity`,i.validity,`read_write`)],declarations:s,body:`let base = resultsOffset + index * RESULT_WORDS;
  let sourceRow = results[base];
  matchedSourceRows[matchedSourceRowsOffset + index] = sourceRow;
  matchedLength[matchedLengthOffset + index] = bitcast<f32>(results[base + 1u]);
  coveredFraction[coveredFractionOffset + index] = bitcast<f32>(results[base + 2u]);
  matchedSourceInterval[matchedSourceIntervalOffset + 2u * index] = bitcast<f32>(results[base + 3u]);
  matchedSourceInterval[matchedSourceIntervalOffset + 2u * index + 1u] = bitcast<f32>(results[base + 4u]);
  maximumDeviation[maximumDeviationOffset + index] = bitcast<f32>(results[base + 5u]);
  validity[validityOffset + index] = select(1u, 0u, sourceRow == NO_MATCH);`})];if(i.attribute&&a){let r=i.attribute.format===`uint32`?`NO_MATCH`:`bitcast<f32>(MISSING_FLOAT_BITS | (index & 0u))`,l=a.length>0;c.push(x(e,{id:`${t}-transfer-attribute`,operation:K,variant:`transfer-attribute`,invocationCount:o,bindings:[...l?[b(`results`,n),b(`sourceAttribute`,a)]:[],b(`attributeOutput`,i.attribute,`read_write`)],declarations:s,body:`var value = ${r};
  ${l?`let sourceRow = results[resultsOffset + index * RESULT_WORDS];
  if (sourceRow != NO_MATCH) { value = sourceAttribute[sourceAttributeOffset + sourceRow]; }`:``}
  attributeOutput[attributeOutputOffset + index] = value;`}))}return c}function Ue(e,t,n,i,a,o,s){let{status:c,targetSegmentRows:l,sourceSegmentRows:u,overlapLength:d,directionAgreement:f,maximumDeviation:p}=n,m=r(e,`${t}-compacted-pair-indices`,`uint32`,o.length),h=l.length;return[...new ne({id:`${t}-accepted-pairs`,input:o,flags:s,output:m,count:c.requiredCount}).getCommandNodes(e),x(e,{id:`${t}-pair-count`,operation:K,variant:`pair-count`,invocationCount:1,bindings:[b(`requiredCount`,c.requiredCount),b(`count`,c.count,`read_write`),b(`overflow`,c.overflow,`read_write`)],declarations:`const PAIR_CAPACITY: u32 = ${h}u;`,body:`let total = requiredCount[requiredCountOffset];
  count[countOffset] = min(total, PAIR_CAPACITY);
  overflow[overflowOffset] = select(0u, 1u, total > PAIR_CAPACITY);`}),x(e,{id:`${t}-publish-pair-rows`,operation:K,variant:`publish-pair-rows`,invocationCount:h,bindings:[b(`count`,c.count),b(`compacted`,m),b(`candidatePairs`,i),b(`targetSegmentRows`,l,`read_write`),b(`sourceSegmentRows`,u,`read_write`)],body:`if (index >= count[countOffset]) { return; }
  let original = compacted[compactedOffset + index];
  let base = candidatePairsOffset + 2u * original;
  targetSegmentRows[targetSegmentRowsOffset + index] = candidatePairs[base];
  sourceSegmentRows[sourceSegmentRowsOffset + index] = candidatePairs[base + 1u];`}),x(e,{id:`${t}-publish-pair-scores`,operation:K,variant:`publish-pair-scores`,invocationCount:h,bindings:[b(`count`,c.count),b(`compacted`,m),b(`scores`,a),b(`overlapLength`,d,`read_write`),b(`directionAgreement`,f,`read_write`),b(`maximumDeviation`,p,`read_write`)],declarations:q,body:`if (index >= count[countOffset]) { return; }
  let original = compacted[compactedOffset + index];
  let base = scoresOffset + original * SCORE_WORDS;
  overlapLength[overlapLengthOffset + index] = scores[base + 10u];
  maximumDeviation[maximumDeviationOffset + index] = max(abs(scores[base + 6u]), abs(scores[base + 7u]));
  directionAgreement[directionAgreementOffset + index] = scores[base + 8u];`})]}var J=O;function We(e,t,n,i){let a=[],{source:o,target:s,output:c,parameters:l}=t,{status:u,segmentPairs:d,paths:f}=c,p=t.topology&&f?{topology:t.topology,paths:f,geometryStatus:u}:void 0,m=r(e,`${n}-unresolved`,`uint32`,1),h=Ge(e,a,`${n}-source`,o),g=Ge(e,a,`${n}-target`,s);a.push(x(e,{id:`${n}-invalid-count`,operation:J,variant:`invalid-count`,invocationCount:1,bindings:[b(`parameters`,l),b(`sourceInvalid`,h),b(`targetInvalid`,g),b(`invalidCount`,u.invalidCount,`read_write`)],declarations:ge,body:`invalidCount[invalidCountOffset] = sourceInvalid[sourceInvalidOffset] +
      targetInvalid[targetInvalidOffset] + select(1u, 0u, validConflationParameters());`}));let _=s.lineOffsets.length-1,v=_>0?r(e,`${n}-results`,`uint32`,_*6):void 0;if(v&&o.lineOffsets.length>1&&o.positions.length>1&&s.positions.length>1){let c=Ke(e,a,`${n}-source`,o,u.invalidCount),f=Ke(e,a,`${n}-target`,s,u.invalidCount),{bvh:h,nodes:g}=T(e,{id:`${n}-source-index`,operation:J,minima:c.minima,maxima:c.maxima,leafCapacity:i,spatialSort:!0});a.push(...g);let y=r(e,`${n}-candidate-pairs`,`uint32x2`,t.candidateCapacity),b=p?r(e,`${n}-truncated-segments`,`uint32`,s.positions.length):void 0;a.push(S(e,{id:`${n}-clear-candidates`,operation:J,view:y,type:`u32`,value:`0xffffffffu`}),...ee(e,{id:`${n}-probe`,leftCount:s.positions.length,rightCount:o.positions.length,leftMinima:f.minima,leftMaxima:f.maxima,tree:{nodeMinima:h.nodeMinima,nodeMaxima:h.nodeMaxima,leafIds:h.leafIds,internalNodeCount:h.internalNodeCount,spatialSort:!0},candidateCapacity:t.candidateCapacity,margin:l,state:u.requiredCandidateCount,candidatePairs:y,candidateTruncated:b,candidateOverflow:u.candidateOverflow,bvhOverflow:h.overflow}),...Re(e,{id:n,parameters:l,candidatePairs:y,sourceSegments:c.segments,targetSegments:f.segments,targetFeatureCount:_,assignmentRows:v,unresolvedCount:m,segmentPairs:d,topologyStage:p,candidateTruncated:b}))}else{v&&a.push(Ve(e,n,v,_));let t={candidateOverflow:u.candidateOverflow,requiredCandidateCount:u.requiredCandidateCount,unresolvedCount:m,pairCount:d?.status.count,pairRequiredCount:d?.status.requiredCount,pairOverflow:d?.status.overflow};for(let[r,i]of Object.entries(t))i&&a.push(S(e,{id:`${n}-empty-${r}`,operation:J,view:i,type:`u32`,value:`0u`}));p&&a.push(...Ie(e,n,p))}return v&&a.push(...He(e,n,v,t)),a.push(x(e,{id:`${n}-complete`,operation:J,variant:`complete`,invocationCount:1,bindings:[b(`invalidCount`,u.invalidCount),b(`candidateOverflow`,u.candidateOverflow),b(`unresolvedCount`,m),...u.unresolvedCount?[b(`unresolvedCountOutput`,u.unresolvedCount,`read_write`)]:[],...d?[b(`pairOverflow`,d.status.overflow)]:[],...f?[b(`pathsComplete`,f.status.complete)]:[],b(`complete`,u.complete,`read_write`)],body:`let unresolved = unresolvedCount[unresolvedCountOffset];
      complete[completeOffset] = select(0u, 1u,
        invalidCount[invalidCountOffset] == 0u && candidateOverflow[candidateOverflowOffset] == 0u &&
        unresolved == 0u ${d?`&& pairOverflow[pairOverflowOffset] == 0u`:``}
        ${f?`&& pathsComplete[pathsCompleteOffset] != 0u`:``});
      ${u.unresolvedCount?`unresolvedCountOutput[unresolvedCountOutputOffset] = unresolved;`:``}`})),a}function Ge(e,t,n,i){let{positions:a,lineOffsets:o}=i,s=r(e,`${n}-invalid-rows`,`uint32`,a.length+o.length),c=r(e,`${n}-invalid`,`uint32`,1);return t.push(x(e,{id:`${n}-validate-geometry`,operation:J,variant:`validate-geometry`,invocationCount:s.length,bindings:[b(`lineOffsets`,o),...a.length?[b(`positions`,a)]:[],b(`flags`,s,`read_write`)],declarations:`const OFFSET_COUNT: u32 = ${o.length}u;
const VERTEX_COUNT: u32 = ${a.length}u;
const MAXIMUM_COORDINATE: f32 = ${A}.0;
${_}
${a.length?`const LINE_COUNT: u32 = ${o.length-1}u;
const MINIMUM_SEGMENT_AXIS_DELTA: f32 = ${fe};
${w}
${M}
fn sameCoordinate(first: f32, second: f32) -> bool {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  return firstBits == secondBits || ((firstBits | secondBits) & 0x7fffffffu) == 0u;
}
fn isValidPosition(position: vec2f) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y) &&
    all(abs(position) <= vec2f(MAXIMUM_COORDINATE));
}
fn startsUnsupportedShortSegment(row: u32, position: vec2f) -> bool {
  if (row + 1u >= VERTEX_COUNT) { return false; }
  let next = loadVertex(row + 1u);
  if (!isValidPosition(next) || any(abs(next - position) >= vec2f(MINIMUM_SEGMENT_AXIS_DELTA))) {
    return false;
  }
  // Compare stored coordinates so a flushed delta cannot masquerade as a repeated vertex.
  if (sameCoordinate(position.x, next.x) && sameCoordinate(position.y, next.y)) { return false; }
  let feature = findLine(row);
  return feature != NO_LINE && row + 1u < lineOffsets[lineOffsetsOffset + feature + 1u];
}`:``}`,body:`var valid = false;
  if (index < OFFSET_COUNT) {
    let offset = lineOffsets[lineOffsetsOffset + index];
    valid = offset <= VERTEX_COUNT;
    if (index == 0u) { valid = valid && offset == 0u; }
    if (index > 0u) { valid = valid && lineOffsets[lineOffsetsOffset + index - 1u] <= offset; }
    if (index + 1u == OFFSET_COUNT) { valid = valid && offset == VERTEX_COUNT; }
  }${a.length?` else {
    let row = index - OFFSET_COUNT;
    let position = loadVertex(row);
    valid = isValidPosition(position) && !startsUnsupportedShortSegment(row, position);
  }`:``}
  flags[flagsOffset + index] = select(1u, 0u, valid);`}),...new v({id:`${n}-count-invalid`,input:s,output:c,operation:`sum`}).getCommandNodes(e)),c}function Ke(e,t,n,i,a){let{positions:o,lineOffsets:s}=i,c=r(e,`${n}-safe-offsets`,`uint32`,s.length),l=r(e,`${n}-measures`,`float32`,o.length),u=r(e,`${n}-minima`,`float32x2`,o.length),d=r(e,`${n}-maxima`,`float32x2`,o.length),f=r(e,`${n}-segments`,`uint32`,o.length*8);return t.push(x(e,{id:`${n}-sanitize-offsets`,operation:J,variant:`sanitize-offsets`,invocationCount:s.length,bindings:[b(`lineOffsets`,s),b(`invalidCount`,a),b(`safeOffsets`,c,`read_write`)],body:`safeOffsets[safeOffsetsOffset + index] =
    select(0u, lineOffsets[lineOffsetsOffset + index], invalidCount[invalidCountOffset] == 0u);`}),C(e,{id:`${n}-line-measures`,operation:J,positions:o,lineOffsets:c,coordinateSystem:`planar`,radius:1,rowMeasures:l}),x(e,{id:`${n}-segment-table`,operation:J,variant:`segment-table`,invocationCount:o.length,bindings:[b(`positions`,o),b(`lineOffsets`,c),b(`measures`,l),b(`minima`,u,`read_write`),b(`maxima`,d,`read_write`),b(`segments`,f,`read_write`)],declarations:_e(s.length-1),body:ve})),{minima:u,maxima:d,segments:f}}var qe=2**20,Je=2**20,Ye=2048,Xe={...n,measure:`distance`},Ze=[`positions`,`lineOffsets`],Qe=[`matchedSourceRows`,`matchedLength`,`coveredFraction`,`matchedSourceInterval`,`maximumDeviation`,`validity`,`attribute`],Y=[`complete`,`candidateOverflow`,`requiredCandidateCount`,`invalidCount`,`unresolvedCount`],X=[`targetSegmentRows`,`sourceSegmentRows`,`overlapLength`,`directionAgreement`,`maximumDeviation`],Z=[`count`,`requiredCount`,`overflow`],$e=class{id;spatialContext;estimatedCommandNodeCount;props;constructor(n){let r=i(n,[`id`,`source`,`target`,`parameters`,`candidateCapacity`,`spatialContext`,`sourceAttribute`,`topology`,`output`]),o=r.id??`linear-network-conflation`;$(o,`source`,r.source),$(o,`target`,r.target),$(o,`output`,r.output);let s=i(r.source,Ze),c=i(r.target,Ze),l=i(r.output,[...Qe,`segmentPairs`,`paths`,`status`]),m=l.segmentPairs?i(l.segmentPairs,[...X,`status`]):void 0;$(o,`output.status`,l.status),m&&$(o,`output.segmentPairs.status`,m.status);let h=m&&Object.freeze({...m,status:a(o,m.status,Z,`output.segmentPairs.status`)}),_=Object.freeze({...l,segmentPairs:h,status:a(o,l.status,Y)});this.id=o,this.spatialContext=t(`${o} spatialContext`,r.spatialContext,Xe),u(o,`candidateCapacity`,r.candidateCapacity,1,Je);for(let[e,t]of[[`source`,s],[`target`,c]])d(t.positions,[`float32x2`],`${o} ${e}.positions`),d(t.lineOffsets,[`uint32`],`${o} ${e}.lineOffsets`),u(o,`${e}.positions.length`,t.positions.length,0,qe),u(o,`${e}.lineOffsets.length`,t.lineOffsets.length,1,65536);Q(o,`parameters`,r.parameters,[`float32`],3);let v=c.lineOffsets.length-1;if(Q(o,`output.matchedSourceRows`,_.matchedSourceRows,[`uint32`],v),Q(o,`output.matchedLength`,_.matchedLength,[`float32`],v),Q(o,`output.coveredFraction`,_.coveredFraction,[`float32`],v),Q(o,`output.matchedSourceInterval`,_.matchedSourceInterval,[`float32x2`],v),Q(o,`output.maximumDeviation`,_.maximumDeviation,[`float32`],v),Q(o,`output.validity`,_.validity,[`uint32`],v),e(o,!!r.sourceAttribute==!!_.attribute,`sourceAttribute and output.attribute must both be supplied to transfer one column`),r.sourceAttribute&&_.attribute&&(Q(o,`sourceAttribute`,r.sourceAttribute,[`float32`,`uint32`],s.lineOffsets.length-1),Q(o,`output.attribute`,_.attribute,[r.sourceAttribute.format],v)),h){let e=h.targetSegmentRows?.length;u(o,`output.segmentPairs.targetSegmentRows.length`,e,1,r.candidateCapacity);for(let t of X){let n=t===`sourceSegmentRows`||t===`targetSegmentRows`?`uint32`:`float32`;Q(o,`output.segmentPairs.${t}`,h[t],[n],e)}for(let e of Z)Q(o,`output.segmentPairs.status.${e}`,h.status[e],[`uint32`],1)}for(let e of Y)(e!==`unresolvedCount`||_.status.unresolvedCount)&&Q(o,`output.status.${e}`,_.status[e],[`uint32`],1);let y=xe(o,r.topology,_.paths,s.lineOffsets.length-1,v);this.props=Object.freeze({...r,id:o,source:s,target:c,topology:y?.topology,output:Object.freeze({..._,paths:y?.paths}),spatialContext:this.spatialContext});let b=tt(this.props),x=nt(this.props.output);p(o,x,b),g(o,x,{strictAlignedBindings:!0}),et(o,this.props.output,v>0&&s.lineOffsets.length>1&&s.positions.length>1&&c.positions.length>1),this.estimatedCommandNodeCount=Ye+2*Math.ceil(Math.log2(r.candidateCapacity))+(y?10:0),f(o,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n}=this,r={...tt(n),...nt(n.output)};s(t,e,Object.values(r)),h(e,t,r);let i=n.source.positions.length,a=n.target.positions.length,c=2**Math.ceil(Math.log2(Math.max(1,i)));for(let[r,s]of Object.entries({"source geometry validation":(i+n.source.lineOffsets.length)*4,"target geometry validation":(a+n.target.lineOffsets.length)*4,"source segment table":i*8*4,"target segment table":a*8*4,"source BVH bounds and children":(2*c-1)*8,"candidateCapacity scoring scratch":n.candidateCapacity*11*4,"target assignment scratch":(n.target.lineOffsets.length-1)*6*4,...n.topology?{...Fe(n.topology),"topology candidate station scratch":n.candidateCapacity*5*4,"topology target-segment truncation scratch":a*4}:{}}))o(e.device,t,r,s,`reduce network size or candidateCapacity`);return We(e,n,t,c)}};function et(e,t,n){let{status:r,segmentPairs:i,paths:a}=t;l(e,{"output.status.complete":r.complete,"output.status.unresolvedCount":r.unresolvedCount},{"output.status.invalidCount":r.invalidCount,"output.status.candidateOverflow":r.candidateOverflow,"output.segmentPairs.status.overflow":i?.status.overflow,"output.paths.status.complete":a?.status.complete}),n&&(l(e,{"output.status.candidateOverflow":r.candidateOverflow},{"output.status.requiredCandidateCount":r.requiredCandidateCount}),i&&(l(e,{"output.segmentPairs.status.count":i.status.count,"output.segmentPairs.status.overflow":i.status.overflow},{"output.segmentPairs.status.requiredCount":i.status.requiredCount}),l(e,Object.fromEntries(X.map(e=>[`output.segmentPairs.${e}`,i[e]])),{"output.segmentPairs.status.count":i.status.count})))}function Q(t,n,r,i,a){e(t,r!==void 0,`${n} must be a view with ${a} rows`),d(r,i,`${t} ${n}`),c(t,n,r,a)}function $(t,n,r){e(t,typeof r==`object`&&!!r,`${n} must be a port map`)}function tt(e){return{"source.positions":e.source.positions,"source.lineOffsets":e.source.lineOffsets,"target.positions":e.target.positions,"target.lineOffsets":e.target.lineOffsets,"topology.sourceEdges":e.topology?.sourceEdges,"topology.targetEdges":e.topology?.targetEdges,parameters:e.parameters,sourceAttribute:e.sourceAttribute}}function nt(e){return{...Object.fromEntries([...Qe.map(t=>[`output.${t}`,e[t]]),...Y.map(t=>[`output.status.${t}`,e.status[t]]),...X.map(t=>[`output.segmentPairs.${t}`,e.segmentPairs?.[t]]),...Z.map(t=>[`output.segmentPairs.status.${t}`,e.segmentPairs?.status[t]])]),...Se(e.paths)}}function rt(e,t){let n=[0];for(let t of e)n.push(n[n.length-1]+t.length/2);let r=Float32Array.from(e.flat(),(e,n)=>n%2==0?e*t:e),i=Uint32Array.from(n);return{positions:r,lineOffsets:i,segments:le(r,i,!1)}}var it=oe({parameters:D,caption:`Synthetic roads. Blue marks assigned roads. Hover for coverage and source class.`,createInputs({world:e}){let t=.4*Math.min(e.width,1);return{source:rt([[.12,.79,.42,.79,.88,.79],[.12,.61,.88,.61],[.12,.39,.39,.39,.39,.24,.61,.24,.61,.39,.88,.39],[.12,.13,.88,.13]],e.width),revised:rt([[.16,.83,.34,.83,.46,.83],[.49,.86,.83,.86],[.83,.655,.17,.655],[.16,.435,.84,.435],[.74,.32,.74,.52],[.26,.155,.26+t/e.width,.155+.42*t]],e.width)}},build(e,{source:t,revised:n}){let r=e.upload(`source-positions`,`float32x2`,t.positions),i=e.upload(`source-offsets`,`uint32`,t.lineOffsets),a=e.upload(`target-positions`,`float32x2`,n.positions),o=e.upload(`target-offsets`,`uint32`,n.lineOffsets),s=e.upload(`source-class`,`uint32`,Uint32Array.of(1,2,3,4)),c=e.allocate(`parameters`,`float32`,3),l=o.length-1,u=e.allocate(`covered-fraction`,`float32`,l),d=e.allocate(`validity`,`uint32`,l),f=e.allocate(`transferred-class`,`uint32`,l),p=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new $e({source:{positions:r.view,lineOffsets:i.view},target:{positions:a.view,lineOffsets:o.view},parameters:c.view,candidateCapacity:t.segments.length/4*(n.segments.length/4),sourceAttribute:s.view,output:{matchedSourceRows:e.allocate(`matched-source-rows`,`uint32`,l).view,matchedLength:e.allocate(`matched-length`,`float32`,l).view,coveredFraction:u.view,matchedSourceInterval:e.allocate(`source-interval`,`float32x2`,l).view,maximumDeviation:e.allocate(`maximum-deviation`,`float32`,l).view,validity:d.view,attribute:f.view,status:{candidateOverflow:p(`candidate-overflow`),requiredCandidateCount:p(`candidate-count`),invalidCount:p(`invalid-count`),complete:p(`complete`)}}}));let m=de(e,`assigned`,a,o,{lineFlags:d});return{outputs:{source:e.upload(`source-segments`,`float32x4`,t.segments),revised:e.upload(`target-segments`,`float32x4`,n.segments),assigned:m.segments,coveredFraction:u,attribute:f},update:e=>c.write(he({bufferDistance:e.bufferDistance,maximumDirectionAngle:e.maximumDirectionAngle,ignoreDirection:e.ignoreDirection===1}))}},draw:({outputs:e,theme:t})=>[{layer:`lines`,context:!0,segments:e.source,color:[...t.ink,.7],radius:4},{layer:`lines`,context:!0,segments:e.revised,radius:2},{layer:`lines`,segments:e.assigned,color:ue,radius:4}],interaction:se(D,{kind:`pad`,hint:`set distance and angle`,x:`bufferDistance`,y:`maximumDirectionAngle`,decorate({bufferDistance:e,maximumDirectionAngle:t},n,{inputs:r,outputs:i,peek:a}){let o=ce(r.revised,n.x,n.y),s=a(i.coveredFraction)?.[o?.line??-1],c=a(i.attribute)?.[o?.line??-1],l=s===void 0?`…`:`${Math.round(s*100)}%`,u=c===void 0||c===4294967295?``:` · class ${c}`;return{glyphs:[{shape:`ring`,at:[n.x,n.y],radius:e,dashed:!0}],readout:`${l} covered${u} · ${e.toFixed(3)} / ${t.toFixed(2)} rad`}}})});export{it as default};