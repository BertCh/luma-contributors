import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{t as n}from"./gpu-scan-DYqXBYCv.js";import{b as r,s as i}from"./spatial-context-DmS4L1rK.js";import{n as a}from"./temporal-context-xddVhAJD.js";import{t as o}from"./prepared-recipe-BXtVhXfU.js";import{n as s,t as c}from"./recipe-builder-1vyvzFhJ.js";import{a as l,i as u}from"./graph-chunk-dispatch-DLy3DHz3.js";import{A as d,C as f,N as p,O as m,_ as h,j as g,w as _,x as v}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as ee}from"./gpu-linear-referencing-CB98--eK.js";import{t as te}from"./gpu-segment-intersection-CEH2wonS.js";import{t as y}from"./binary-search-wgsl-KqEjkes6.js";import{c as ne,i as b,p as x,r as S,t as C}from"./wgsl-common-BKrfDSni.js";import{s as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as T}from"./segment-intersection-wgsl-BcBeg4Lu.js";import{t as E}from"./gwr-student-t-Vj_-6QB8.js";import{n as D}from"./define-run-CmSjKmXo.js";import{M as O,N as k}from"./pointer-overlay-BrluZLp7.js";import{t as A}from"./kernel-C81WZCjN.js";import{vf as j}from"./entry-preview-BpX85BBF.js";var M=`shoreline-change`,N=31557600;function P(t,n=new Float32Array(65)){let r=M;p(r,`parameter destination`,n,65);let{landwardDistance:i,seawardDistance:a,seawardSide:o,confidenceLevel:s=.95}=t;for(let[t,n]of[[`landwardDistance`,i],[`seawardDistance`,a]])v(r,t,n),e(r,n>=0&&Number.isFinite(Math.fround(n)),`${t} must be non-negative and representable as finite float32`);e(r,Math.fround(i)>0||Math.fround(a)>0,`landwardDistance and seawardDistance must include at least one positive float32 reach`),e(r,o===`left`||o===`right`,`seawardSide must be left or right`),e(r,s>0&&s<1,`confidenceLevel must be in (0, 1)`);let c=[i,a,o===`left`?1:-1];for(let t=1;t<=62;t++){let n=Math.fround(E(1-s,t));e(r,n>0&&Number.isFinite(n),`confidenceLevel must produce positive finite float32 Student t critical values`),c.push(n)}return n.set(c),n}var F=`GPUShorelineChangeRecipe`,I=`
fn finitePosition(value: vec2f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}
fn shoreUnitDirection(direction: vec2f) -> vec2f {
  let scale = max(abs(direction.x), abs(direction.y));
  if (!finitePosition(direction) || scale <= 0.0) { return vec2f(0.0); }
  return normalize(direction / scale);
}
`,L=`
fn validTransectParameters() -> bool {
  let landward = parameters[parametersOffset];
  let seaward = parameters[parametersOffset + 1u];
  let side = parameters[parametersOffset + 2u];
  return isFiniteValue(landward) && isFiniteValue(seaward) &&
    landward >= 0.0 && seaward >= 0.0 && (landward > 0.0 || seaward > 0.0) &&
    (side == 1.0 || side == -1.0);
}
`;function re(e,t,n,r){return w(e,{id:`${t}-baseline-segment-flags`,operation:F,bindings:[{name:`positions`,view:n,type:`f32`,access:`read`},{name:`flags`,view:r,type:`u32`,access:`read_write`}],invocationCount:n.length,declarations:x+I,body:`
var flag = 0u;
if (index + 1u < INVOCATION_COUNT) {
  let word = positionsOffset + 2u * index;
  let first = vec2f(positions[word], positions[word + 1u]);
  let second = vec2f(positions[word + 2u], positions[word + 3u]);
  // Nonfinite edges break a repeated-vertex run as well.
  flag = select(0u, 1u, !finitePosition(first) || !finitePosition(second) || any(first != second));
}
// Cast searches stay within their linestring, so cross-line rank increments cancel.
flags[flagsOffset + index] = flag;
`})}function ie(e,t,n,r,i,a,o){let{baseline:s,output:c,parameters:l}=n;return w(e,{id:`${t}-cast-transects`,operation:F,bindings:[{name:`baselinePositions`,view:s.positions,type:`f32`,access:`read`},{name:`baselineOffsets`,view:s.lineOffsets,type:`u32`,access:`read`},{name:`lineIndices`,view:r,type:`u32`,access:`read`},{name:`segmentIndices`,view:i,type:`u32`,access:`read`},{name:`footPoints`,view:a,type:`f32`,access:`read`},{name:`parameters`,view:l,type:`f32`,access:`read`},{name:`segmentRanks`,view:o,type:`u32`,access:`read`},{name:`transectPositions`,view:c.transects.positions,type:`f32`,access:`read_write`}],invocationCount:r.length,declarations:`
${S}
${x}
${I}
${L}
${y(`segmentRanks`)}
const BASELINE_VERTEX_COUNT: u32 = ${s.positions.length}u;
const BASELINE_LINE_COUNT: u32 = ${s.lineOffsets.length-1}u;

fn baselineVertex(vertex: u32) -> vec2f {
  let word = baselinePositionsOffset + 2u * vertex;
  return vec2f(baselinePositions[word], baselinePositions[word + 1u]);
}

fn baselineTangent(vertex: u32, first: u32, end: u32) -> vec2f {
  let anchor = baselineVertex(vertex);
  let following = baselineVertex(vertex + 1u);
  if (!finitePosition(anchor) || !finitePosition(following)) { return vec2f(0.0); }
  if (any(anchor != following)) { return shoreUnitDirection(following - anchor); }

  // Prefer the outgoing segment of the repeated vertex run, then its incoming segment.
  let rank = segmentRanks[segmentRanksOffset + vertex];
  let next = upperBoundSegmentRanks(vertex + 1u, end - 1u, rank);
  if (next < end - 1u && all(baselineVertex(next) == anchor)) {
    return shoreUnitDirection(baselineVertex(next + 1u) - anchor);
  }
  let previous = lowerBoundSegmentRanks(first, vertex, rank);
  if (previous < vertex && any(baselineVertex(previous) != anchor) &&
      all(baselineVertex(previous + 1u) == anchor)) {
    return shoreUnitDirection(anchor - baselineVertex(previous));
  }
  return vec2f(0.0);
}

fn castTransect(row: u32, missing: f32) -> vec4f {
  let line = lineIndices[lineIndicesOffset + row];
  if (line >= BASELINE_LINE_COUNT || !validTransectParameters()) { return vec4f(missing); }
  let first = baselineOffsets[baselineOffsetsOffset + line];
  let end = baselineOffsets[baselineOffsetsOffset + line + 1u];
  let segment = segmentIndices[segmentIndicesOffset + row];
  if (end > BASELINE_VERTEX_COUNT || end <= first || segment >= end - first - 1u) {
    return vec4f(missing);
  }
  let startVertex = first + segment;
  let tangent = baselineTangent(startVertex, first, end);
  if (all(tangent == vec2f(0.0))) { return vec4f(missing); }

  let word = footPointsOffset + 2u * row;
  let origin = vec2f(footPoints[word], footPoints[word + 1u]);
  let normal = vec2f(-tangent.y, tangent.x) * parameters[parametersOffset + 2u];
  let land = origin - normal * parameters[parametersOffset];
  let sea = origin + normal * parameters[parametersOffset + 1u];
  if (!finitePosition(land) || !finitePosition(sea) ||
      !finitePosition(sea - land) || all(land == sea)) { return vec4f(missing); }
  return vec4f(land, sea);
}
`,body:`
let transect = castTransect(index, getNaN());
let word = transectPositionsOffset + 4u * index;
transectPositions[word] = transect.x;
transectPositions[word + 1u] = transect.y;
transectPositions[word + 2u] = transect.z;
transectPositions[word + 3u] = transect.w;
`})}function ae(e,t,n,r,i){let{positions:a,lineOffsets:o,validity:s}=n;return w(e,{id:`${t}-initialize-crossings`,operation:F,bindings:[{name:`lineOffsets`,view:o,type:`u32`,access:`read_write`},{name:`keys`,view:r,type:`u32`,access:`read_write`},{name:`positions`,view:a,type:`f32`,access:`read`},{name:`transectValidity`,view:s,type:`u32`,access:`read_write`},{name:`unresolvedCoordinates`,view:i,type:`u32`,access:`read_write`}],invocationCount:Math.max(o.length,r.length),declarations:x+`
const OFFSET_COUNT: u32 = ${o.length}u;
const CROSSING_COUNT: u32 = ${r.length}u;
`,body:`
if (index < OFFSET_COUNT) { lineOffsets[lineOffsetsOffset + index] = 2u * index; }
if (index + 1u < OFFSET_COUNT) {
  let valid = isFiniteValue(positions[positionsOffset + 4u * index]);
  transectValidity[transectValidityOffset + index] = select(0u, 1u, valid);
}
if (index == 0u) { unresolvedCoordinates[unresolvedCoordinatesOffset] = 0u; }
// Zero sorts below the ordered key of every finite float32.
if (index < CROSSING_COUNT) { keys[keysOffset + index] = 0u; }
`})}function oe(e,t,n,r,i){return w(e,{id:`${t}-check-crossing-coordinates`,operation:F,bindings:[{name:`pairCount`,view:r.count,type:`u32`,access:`read`},{name:`leftFeatures`,view:r.leftFeatures,type:`u32`,access:`read`},{name:`rightRows`,view:r.rightRows,type:`u32`,access:`read`},{name:`kinds`,view:r.kinds,type:`u32`,access:`read`},{name:`hitPoints`,view:r.points,type:`f32`,access:`read`},{name:`transectPositions`,view:n.output.transects.positions,type:`f32`,access:`read`},{name:`shorelinePositions`,view:n.shorelines.positions,type:`f32`,access:`read`},{name:`unresolvedCoordinates`,view:i,type:`atomic<u32>`,access:`read_write`}],invocationCount:n.pairCapacity,declarations:`
${x}
${I}
const PROPER: u32 = ${T.proper}u;
const MINIMUM_CROSSING_SINE: f32 = 0.000244140625; // 2^-12 conditioning cutoff
const MINIMUM_NORMAL_FLOAT: f32 = 1.1754943508222875e-38;

fn crossingDeterminant(first: vec2f, second: vec2f) -> f32 {
  return first.x * second.y - first.y * second.x;
}
`,body:`
if (index >= pairCount[pairCountOffset] || kinds[kindsOffset + index] != PROPER) { return; }
let transectWord = transectPositionsOffset + 4u * leftFeatures[leftFeaturesOffset + index];
let shoreWord = shorelinePositionsOffset + 2u * rightRows[rightRowsOffset + index];
let transectDirection =
  vec2f(transectPositions[transectWord + 2u], transectPositions[transectWord + 3u]) -
  vec2f(transectPositions[transectWord], transectPositions[transectWord + 1u]);
let shoreDirection =
  vec2f(shorelinePositions[shoreWord + 2u], shorelinePositions[shoreWord + 3u]) -
  vec2f(shorelinePositions[shoreWord], shorelinePositions[shoreWord + 1u]);
let sine = crossingDeterminant(shoreUnitDirection(transectDirection), shoreUnitDirection(shoreDirection));
let denominator = crossingDeterminant(transectDirection, shoreDirection);
let hitWord = hitPointsOffset + 2u * index;
let hitPosition = vec2f(hitPoints[hitWord], hitPoints[hitWord + 1u]);
// The exact orientation signs certify the hit, but do not certify its rounded coordinate.
if (abs(sine) <= MINIMUM_CROSSING_SINE || !isFiniteValue(denominator) ||
    abs(denominator) < MINIMUM_NORMAL_FLOAT || !finitePosition(hitPosition)) {
  atomicAdd(&unresolvedCoordinates[unresolvedCoordinatesOffset], 1u);
}
`})}function se(e,t,n,r,i,a){return w(e,{id:`${t}-select-crossings`,operation:F,bindings:[{name:`pairCount`,view:r.count,type:`u32`,access:`read`},{name:`leftFeatures`,view:r.leftFeatures,type:`u32`,access:`read`},{name:`rightFeatures`,view:r.rightFeatures,type:`u32`,access:`read`},{name:`hitPoints`,view:r.points,type:`f32`,access:`read`},{name:`otherPoints`,view:r.endPoints,type:`f32`,access:`read`},{name:`footPoints`,view:i,type:`f32`,access:`read`},{name:`transectPositions`,view:n.output.transects.positions,type:`f32`,access:`read`},{name:`keys`,view:a,type:`atomic<u32>`,access:`read_write`}],invocationCount:n.pairCapacity,declarations:`
${x}
${I}
${b}
${ne}
const DATE_COUNT: u32 = ${n.dates.length}u;
const TRANSECT_COUNT: u32 = ${i.length}u;

fn crossingKey(distance: f32) -> u32 {
  if (!isFiniteValue(distance)) { return 0u; }
  return getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(distance));
}
`,body:`
if (index >= pairCount[pairCountOffset]) { return; }
let transect = leftFeatures[leftFeaturesOffset + index];
let dateRow = rightFeatures[rightFeaturesOffset + index];
if (transect >= TRANSECT_COUNT || dateRow >= DATE_COUNT) { return; }

let footWord = footPointsOffset + 2u * transect;
let origin = vec2f(footPoints[footWord], footPoints[footWord + 1u]);
let word = transectPositionsOffset + 4u * transect;
let land = vec2f(transectPositions[word], transectPositions[word + 1u]);
let sea = vec2f(transectPositions[word + 2u], transectPositions[word + 3u]);
let normal = shoreUnitDirection(sea - land);
let firstWord = hitPointsOffset + 2u * index;
let otherWord = otherPointsOffset + 2u * index;
let first = vec2f(hitPoints[firstWord], hitPoints[firstWord + 1u]);
let other = vec2f(otherPoints[otherWord], otherPoints[otherWord + 1u]);
// The second point equals the first for point intersections. For overlaps, take the seaward end.
let key = max(crossingKey(dot(first - origin, normal)), crossingKey(dot(other - origin, normal)));
atomicMax(&keys[keysOffset + transect * DATE_COUNT + dateRow], key);
`})}function ce(e,t,n,r,i,a,o){return w(e,{id:`${t}-crossing-status`,operation:F,bindings:[{name:`referenceOverflow`,view:r,type:`u32`,access:`read`},{name:`intersectionOverflow`,view:i,type:`u32`,access:`read`},{name:`unresolvedCount`,view:a,type:`u32`,access:`read`},{name:`unresolvedCoordinates`,view:o,type:`u32`,access:`read`},{name:`searchRadius`,view:n.radius,type:`f32`,access:`read`},{name:`parameters`,view:n.parameters,type:`f32`,access:`read`},{name:`complete`,view:n.output.status.complete,type:`u32`,access:`read_write`}],invocationCount:1,declarations:x+L,body:`
let radius = searchRadius[searchRadiusOffset];
let usable = isFiniteValue(radius) && radius >= 0.0 && validTransectParameters();
complete[completeOffset] = select(0u, 1u, usable &&
  referenceOverflow[referenceOverflowOffset] == 0u &&
  intersectionOverflow[intersectionOverflowOffset] == 0u &&
  unresolvedCount[unresolvedCountOffset] == 0u && unresolvedCoordinates[unresolvedCoordinatesOffset] == 0u);
`})}function le(e,t,n,r){return w(e,{id:`${t}-publish-crossings`,operation:F,bindings:[{name:`complete`,view:n.output.status.complete,type:`u32`,access:`read`},{name:`keys`,view:r,type:`u32`,access:`read`},{name:`distances`,view:n.output.distances,type:`f32`,access:`read_write`},{name:`validity`,view:n.output.validity,type:`u32`,access:`read_write`}],invocationCount:r.length,declarations:S+C,body:`
let key = keys[keysOffset + index];
let found = complete[completeOffset] != 0u && key != 0u;
var distance = getNaN();
if (found) { distance = decodeOrderedKey(key); }
distances[distancesOffset + index] = distance;
validity[validityOffset + index] = select(0u, 1u, found);
`})}function ue(e,t,n){let{output:r,dates:i,positionalUncertainty:a,parameters:o}=n;return w(e,{id:`${t}-rates`,operation:F,bindings:[{name:`distances`,view:r.distances,type:`f32`,access:`read`},{name:`dates`,view:i,type:`f32`,access:`read`},{name:`uncertainties`,view:a,type:`f32`,access:`read`},{name:`parameters`,view:o,type:`f32`,access:`read`},{name:`endpointRate`,view:r.endpointRate,type:`f32`,access:`read_write`},{name:`regressionRate`,view:r.regressionRate,type:`f32`,access:`read_write`},{name:`validCount`,view:r.validCount,type:`u32`,access:`read_write`}],invocationCount:n.transectIds.length,declarations:`
${S}
${x}
const DATE_COUNT: u32 = ${i.length}u;
const SECONDS_PER_YEAR: f32 = ${N}.0;
const CRITICAL_OFFSET: u32 = 3u;

fn usableObservation(date: f32, distance: f32) -> bool {
  return isFiniteValue(date) && isFiniteValue(distance);
}

fn elapsedYears(date: f32, origin: f32) -> f32 {
  return (date - origin) / SECONDS_PER_YEAR;
}

fn rateRecord(rate: f32, halfWidth: f32, missing: f32) -> vec4f {
  if (!isFiniteValue(rate)) { return vec4f(missing); }
  let lower = rate - halfWidth;
  let upper = rate + halfWidth;
  if (!isFiniteValue(halfWidth) || !isFiniteValue(lower) || !isFiniteValue(upper)) {
    return vec4f(rate, missing, missing, missing);
  }
  return vec4f(rate, halfWidth, lower, upper);
}

fn endpointHalfWidth(first: u32, last: u32, span: f32, missing: f32) -> f32 {
  let uncertainty = vec2f(
    uncertainties[uncertaintiesOffset + first], uncertainties[uncertaintiesOffset + last]
  );
  if (!isFiniteValue(uncertainty.x) || !isFiniteValue(uncertainty.y) ||
      any(uncertainty < vec2f(0.0))) { return missing; }
  let scale = max(uncertainty.x, uncertainty.y);
  if (scale == 0.0) { return 0.0; }
  return (scale / span) * length(uncertainty / scale);
}

struct ShorelineRates {
  endpoint: vec4f,
  regression: vec4f,
  count: u32,
}

fn computeShorelineRates(base: u32, missing: f32) -> ShorelineRates {
  var result = ShorelineRates(vec4f(missing), vec4f(missing), 0u);
  var earliest = 0u;
  var latest = 0u;
  var firstDate = 0.0;
  var firstDistance = 0.0;
  var earliestDate = 0.0;
  var latestDate = 0.0;
  var timeSum = 0.0;
  var distanceSum = 0.0;

  for (var dateRow = 0u; dateRow < DATE_COUNT; dateRow++) {
    let date = dates[datesOffset + dateRow];
    let distance = distances[base + dateRow];
    if (!usableObservation(date, distance)) { continue; }
    if (result.count == 0u) {
      earliest = dateRow;
      latest = dateRow;
      earliestDate = date;
      latestDate = date;
      firstDate = date;
      firstDistance = distance;
    }
    // Strict comparisons keep the lowest date row on a duplicate timestamp.
    if (date < earliestDate) { earliestDate = date; earliest = dateRow; }
    if (date > latestDate) { latestDate = date; latest = dateRow; }
    result.count += 1u;
    timeSum += elapsedYears(date, firstDate);
    distanceSum += distance - firstDistance;
  }

  let span = elapsedYears(latestDate, earliestDate);
  if (result.count < 2u || !isFiniteValue(span) || span <= 0.0) { return result; }
  let movement = distances[base + latest] - distances[base + earliest];
  result.endpoint = rateRecord(movement / span, endpointHalfWidth(earliest, latest, span, missing), missing);
  if (result.count < 3u) { return result; }

  let meanTime = timeSum / f32(result.count);
  let meanDistance = distanceSum / f32(result.count);
  var timeSquares = 0.0;
  var crossProducts = 0.0;
  for (var dateRow = 0u; dateRow < DATE_COUNT; dateRow++) {
    let date = dates[datesOffset + dateRow];
    let distance = distances[base + dateRow];
    if (!usableObservation(date, distance)) { continue; }
    let timeDelta = elapsedYears(date, firstDate) - meanTime;
    let distanceDelta = (distance - firstDistance) - meanDistance;
    timeSquares += timeDelta * timeDelta;
    crossProducts += timeDelta * distanceDelta;
  }
  if (!isFiniteValue(timeSquares) || timeSquares <= 0.0) { return result; }
  let slope = crossProducts / timeSquares;
  if (!isFiniteValue(slope)) { return result; }

  // Form residuals explicitly to avoid subtracting nearly equal sums on translating shores.
  var residualSquares = 0.0;
  for (var dateRow = 0u; dateRow < DATE_COUNT; dateRow++) {
    let date = dates[datesOffset + dateRow];
    let distance = distances[base + dateRow];
    if (!usableObservation(date, distance)) { continue; }
    let timeDelta = elapsedYears(date, firstDate) - meanTime;
    let distanceDelta = (distance - firstDistance) - meanDistance;
    let residual = distanceDelta - slope * timeDelta;
    residualSquares += residual * residual;
  }
  let degreesOfFreedom = result.count - 2u;
  let critical = parameters[parametersOffset + CRITICAL_OFFSET + degreesOfFreedom - 1u];
  var halfWidth = missing;
  if (isFiniteValue(residualSquares) && isFiniteValue(critical) && critical > 0.0) {
    halfWidth = critical * (sqrt(residualSquares / f32(degreesOfFreedom)) / sqrt(timeSquares));
  }
  result.regression = rateRecord(slope, halfWidth, missing);
  return result;
}
`,body:`
let result = computeShorelineRates(distancesOffset + index * DATE_COUNT, getNaN());
let endpointWord = endpointRateOffset + 4u * index;
endpointRate[endpointWord] = result.endpoint.x;
endpointRate[endpointWord + 1u] = result.endpoint.y;
endpointRate[endpointWord + 2u] = result.endpoint.z;
endpointRate[endpointWord + 3u] = result.endpoint.w;
let regressionWord = regressionRateOffset + 4u * index;
regressionRate[regressionWord] = result.regression.x;
regressionRate[regressionWord + 1u] = result.regression.y;
regressionRate[regressionWord + 2u] = result.regression.z;
regressionRate[regressionWord + 3u] = result.regression.w;
validCount[validCountOffset + index] = result.count;
`})}var de=1073741823,fe=4294967295,pe={...i,measure:`distance`},me={encodings:[`float32-relative`],units:[`second`]};function R(e,t){return o(e,t,z)}function z(i,o){let v=o.id??`shoreline-change`,y=r(v,o.spatialContext,pe);e(v,!!o.temporalContext,`temporalContext is required`);let ne=a(v,o.temporalContext,me),{baseline:b,queryPositions:x,transectIds:S,radius:C,shorelines:w,dates:T,positionalUncertainty:E,parameters:D,baselineLeafCapacity:O,baselineCandidateCapacity:k,pairCapacity:A,output:j}=o;e(v,!!b,`baseline is required`),e(v,!!w,`shorelines is required`),e(v,!!j?.transects,`output.transects is required`),e(v,!!j?.status,`output.status is required`);let{positions:M,lineOffsets:N,featureOffsets:P}=w,F={id:v,contributor:`GPUShorelineChangeRecipe`};for(let[e,t,n]of[[`baseline.positions`,b.positions,`float32x2`],[`baseline.lineOffsets`,b.lineOffsets,`uint32`],[`queryPositions`,x,`float32x2`],[`shorelines.positions`,M,`float32x2`],[`shorelines.lineOffsets`,N,`uint32`],[`dates`,T,`float32`]])g(t,[n],F,e);P!==void 0&&g(P,[`uint32`],F,`shorelines.featureOffsets`);let I=x.length,L=T.length,R=I*L;h(v,`queryPositions rows`,I,1,de),h(v,`dates rows`,L,1,64),m(v,`queryPositions × dates rows`,R,fe),h(v,`baseline.positions rows`,b.positions.length,2),h(v,`baseline.lineOffsets rows`,b.lineOffsets.length,2),h(v,`shorelines.positions rows`,M.length,2),h(v,`shorelines.lineOffsets rows`,N.length,2),p(v,`dates`,T,(P??N).length-1),O!==void 0&&d(v,`baselineLeafCapacity`,O),h(v,`baselineCandidateCapacity`,k),h(v,`pairCapacity`,A);for(let t of s(j.status))e(v,t===`complete`||t===`requiredCandidateCount`||Reflect.get(j.status,t)===void 0,`output.status.${t} is unsupported; use complete or requiredCandidateCount`);let z={"baseline.positions":b.positions,"baseline.lineOffsets":b.lineOffsets,queryPositions:x,transectIds:S,radius:C,"shorelines.positions":M,"shorelines.lineOffsets":N,"shorelines.featureOffsets":P,dates:T,positionalUncertainty:E,parameters:D},B={"output.transects.positions":j.transects.positions,"output.transects.lineOffsets":j.transects.lineOffsets,"output.transects.validity":j.transects.validity,"output.distances":j.distances,"output.validity":j.validity,"output.endpointRate":j.endpointRate,"output.regressionRate":j.regressionRate,"output.validCount":j.validCount,"output.status.complete":j.status.complete,"output.status.requiredCandidateCount":j.status.requiredCandidateCount};for(let[e,t,n,r]of[[`transectIds`,S,`uint32`,I],[`radius`,C,`float32`,1],[`positionalUncertainty`,E,`float32`,L],[`parameters`,D,`float32`,65],[`output.transects.positions`,j.transects.positions,`float32x2`,2*I],[`output.transects.lineOffsets`,j.transects.lineOffsets,`uint32`,I+1],[`output.transects.validity`,j.transects.validity,`uint32`,I],[`output.distances`,j.distances,`float32`,R],[`output.validity`,j.validity,`uint32`,R],[`output.endpointRate`,j.endpointRate,`float32x4`,I],[`output.regressionRate`,j.regressionRate,`float32x4`,I],[`output.validCount`,j.validCount,`uint32`,I],[`output.status.complete`,j.status.complete,`uint32`,1]])g(t,[n],F,e),p(v,e,t,r);if(j.status.requiredCandidateCount!==void 0){let e=`output.status.requiredCandidateCount`;g(j.status.requiredCandidateCount,[`uint32`],F,e),p(v,e,j.status.requiredCandidateCount,1)}l(i,v,{...z,...B}),_(v,B,z),u(v,B,{strictAlignedBindings:!0}),_(v,{"output.transects.lineOffsets":j.transects.lineOffsets,"output.transects.validity":j.transects.validity},{"output.transects.positions":j.transects.positions}),_(v,{"output.distances":j.distances,"output.validity":j.validity},{"output.status.complete":j.status.complete}),_(v,{"output.endpointRate":j.endpointRate,"output.regressionRate":j.regressionRate,"output.validCount":j.validCount},{"output.distances":j.distances}),f(i.device,v,`pairCapacity scratch`,A*8,`reduce pairCapacity`),f(i.device,v,`baselineCandidateCapacity scratch`,k*8,`reduce baselineCandidateCapacity`),f(i.device,v,`crossing keys scratch`,R*4,`reduce queryPositions or dates`);let V=new c(i),H=`${v}-internal`,U=t(i,`${H}-foot-points`,`float32x2`,I),W=t(i,`${H}-line-indices`,`uint32`,I),G=t(i,`${H}-segment-indices`,`uint32`,I),K=t(i,`${H}-reference-overflow`,`uint32`,1),he=j.status.requiredCandidateCount??t(i,`${H}-required-candidates`,`uint32`,1),ge=t(i,`${H}-baseline-segment-flags`,`uint32`,b.positions.length),_e=t(i,`${H}-baseline-segment-ranks`,`uint32`,b.positions.length),q=t(i,`${H}-crossing-keys`,`uint32`,R),J=t(i,`${H}-pair-count`,`uint32`,1),Y=t(i,`${H}-pair-overflow`,`uint32`,1),ve=t(i,`${H}-required-pairs`,`uint32`,1),X=t(i,`${H}-unresolved-pairs`,`uint32`,1),Z=t(i,`${H}-unresolved-coordinates`,`uint32`,1),Q=t(i,`${H}-left-features`,`uint32`,A),ye=t(i,`${H}-right-features`,`uint32`,A),$=t(i,`${H}-points`,`float32x2`,A),be=t(i,`${H}-end-points`,`float32x2`,A),xe=t(i,`${H}-intersection-kinds`,`uint32`,A),Se=t(i,`${H}-right-rows`,`uint32`,A);V.addGlue(`baseline-segment-flags`,re(i,v,b.positions,ge)),V.add(new n({id:`${H}-baseline-segment-scan`,input:ge,output:_e,mode:`inclusive`})),V.add(new ee({id:`${H}-reference`,spatialContext:y,positions:b.positions,lineOffsets:b.lineOffsets,queryPositions:x,radius:C,leafCapacity:O,candidateCapacity:k,output:{footPoints:U,lineIndices:W,segmentIndices:G,status:{candidateOverflow:K,requiredCandidateCount:he}}})),V.addGlue(`cast-transects`,[ie(i,v,o,W,G,U,_e),ae(i,v,j.transects,q,Z)]);let Ce={kind:`lines`,positions:j.transects.positions,lineOffsets:j.transects.lineOffsets,validity:j.transects.validity,sourceIds:S};return V.add(new te({id:`${H}-intersection`,spatialContext:y,left:Ce,right:P?{kind:`lines`,positions:M,lineOffsets:N,featureOffsets:P}:{kind:`lines`,positions:M,lineOffsets:N},output:{pairs:{leftRows:t(i,`${H}-left-rows`,`uint32`,A),rightRows:Se,status:{count:J,requiredCount:ve,overflow:Y}},status:{uncertainCount:X},kinds:xe,leftFeatures:Q,rightFeatures:ye,points:$,endPoints:be}})),V.addGlue(`crossing-selection`,[oe(i,v,o,{count:J,leftFeatures:Q,rightRows:Se,kinds:xe,points:$},Z),se(i,v,o,{count:J,leftFeatures:Q,rightFeatures:ye,points:$,endPoints:be},U,q),ce(i,v,o,K,Y,X,Z),le(i,v,o,q)]),V.addGlue(`shoreline-rates`,ue(i,v,o)),{contributors:V.contributors,outputs:{transects:Ce,transectIds:S,dates:T,temporalContext:ne,distances:j.distances,validity:j.validity,endpointRate:j.endpointRate,regressionRate:j.regressionRate,validCount:j.validCount,status:{complete:j.status.complete,requiredCandidateCount:he}},intermediates:{footPoints:U,lineIndices:W,segmentIndices:G},status:{stages:[{stage:`baseline-referencing`,status:{candidateOverflow:K}},{stage:`shoreline-intersection`,status:{count:J,requiredCount:ve,overflow:Y,unresolvedCount:X}},{stage:`crossing-selection`,status:{complete:j.status.complete,unresolvedCount:Z}}]}}}var B=17,V=.5,H=[5,0,2,4,1],U=D({parameters:j,caption:`Transects and selected crossings on synthetic dated shorelines. Hover for the fitted rate.`,createInputs:({world:e})=>{let t=e.width*.14,n=e.width*.72/16,r=new Float32Array(34);for(let e=0;e<B;e++)r.set([t+e*n,V],e*2);let i=[],a=[],o=[0],s=[0];for(let t of H){if(t!==4){let n=t===2?2:1;for(let r=0;r<n;r++){for(let n=0;n<=8;n++){let o=n/8,s=i.length/2;i.push(e.width*(.06+.88*o),.25+.105*t-.055*r+.035*Math.sin(9*o+.6*t)),n>0&&a.push(s-1,s)}o.push(i.length/2)}}s.push(o.length-1)}return{stations:r,stationIndex:k(r),focus:{row:-1},baseline:Float32Array.of(e.width*.07,V,e.width*.93,V),shorelinePositions:Float32Array.from(i),shorelineEdges:Uint32Array.from(a),shorelineOffsets:Uint32Array.from(o),featureOffsets:Uint32Array.from(s)}},build(e,t){let n=H.length,r=B*n,i=e.upload(`baseline`,`float32x2`,t.baseline),a=e.upload(`baseline-edge`,`uint32x2`,Uint32Array.of(0,1)),o=e.upload(`shorelines`,`float32x2`,t.shorelinePositions),s=e.upload(`shoreline-edges`,`uint32x2`,t.shorelineEdges),c=e.upload(`transect-edges`,`uint32x2`,Uint32Array.from({length:34},(e,t)=>t)),l=e.allocate(`cast-settings`,`float32`,65),u=e.allocate(`transects`,`float32x2`,34),d=e.allocate(`distances`,`float32`,r),f=e.allocate(`crossing-validity`,`uint32`,r),p=e.allocate(`regression-rate`,`float32x4`,B),m=e.allocate(`valid-count`,`uint32`,B),h=e.allocate(`complete`,`uint32`,1);R(e.graph,{baseline:{positions:i.view,lineOffsets:e.upload(`baseline-offsets`,`uint32`,Uint32Array.of(0,2)).view},queryPositions:e.upload(`stations`,`float32x2`,t.stations).view,transectIds:e.upload(`station-ids`,`uint32`,Uint32Array.from({length:B},(e,t)=>t+1)).view,radius:e.upload(`snap-radius`,`float32`,Float32Array.of(.025)).view,baselineCandidateCapacity:34,pairCapacity:B*(t.shorelineEdges.length/2),shorelines:{positions:o.view,lineOffsets:e.upload(`shoreline-offsets`,`uint32`,t.shorelineOffsets).view,featureOffsets:e.upload(`acquisitions`,`uint32`,t.featureOffsets).view},dates:e.upload(`dates`,`float32`,Float32Array.from(H,e=>e*31557600)).view,positionalUncertainty:e.upload(`uncertainty`,`float32`,Float32Array.of(.014,.012,.015,NaN,.012)).view,temporalContext:{unit:`second`,encoding:`float32-relative`,epoch:0n,axis:{kind:`irregular`}},parameters:l.view,output:{transects:{positions:u.view,lineOffsets:e.allocate(`transect-offsets`,`uint32`,18).view,validity:e.allocate(`transect-validity`,`uint32`,B).view},distances:d.view,validity:f.view,endpointRate:e.allocate(`endpoint-rate`,`float32x4`,B).view,regressionRate:p.view,validCount:m.view,status:{complete:h.view}}});let g=e.allocate(`crossing-points`,`float32x2`,r);return A(e,{id:`draw-selected-shoreline-crossings`,invocationCount:r,bindings:[{name:`castPositions`,buffer:u,access:`read`},{name:`castSettings`,buffer:l,access:`read`},{name:`crossingDistances`,buffer:d,access:`read`},{name:`crossingValidity`,buffer:f,access:`read`},{name:`crossingPoints`,buffer:g,access:`read_write`}],body:`
  crossingPoints[crossingPointsOffset + index] = vec2f(-10.0);
  if (crossingValidity[crossingValidityOffset + index] != 0u) {
    let vertex = castPositionsOffset + 2u * (index / ${n}u);
    let start = castPositions[vertex];
    let direction = normalize(castPositions[vertex + 1u] - start);
    let alongCast = castSettings[castSettingsOffset] + crossingDistances[crossingDistancesOffset + index];
    crossingPoints[crossingPointsOffset + index] = start + direction * alongCast;
  }`}),{outputs:{baseline:i,baselineEdge:a,shorelinePositions:o,shorelineEdges:s,transectPositions:u,transectEdges:c,crossingPoints:g,regressionRate:p,validCount:m,complete:h},update:e=>l.write(P({landwardDistance:e.landwardDistance,seawardDistance:e.seawardDistance,seawardSide:`left`}))}},interaction:{kind:`probe`,hint:`pick a transect`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,peek:r}){let i=O(t.stationIndex,e.x,V,t.focus.row);if(t.focus.row=i,i<0)return{};let a=r(n.complete),o=r(n.validCount),s=r(n.regressionRate)?.[i*4],c=`Reading crossings`;return a?.[0]===0?c=`Crossings incomplete`:s!==void 0&&Number.isFinite(s)?c=`OLS ${s.toFixed(3)} units/yr`:o&&(c=`${o[i]} dated crossings`),{focus:i,glyphs:[{shape:`ring`,at:[t.stations[2*i],V],radius:.026}],readout:c}}},draw:({outputs:e,interaction:t})=>[{layer:`segments`,context:!0,nodes:e.shorelinePositions,edges:e.shorelineEdges,radius:2},{layer:`segments`,context:!0,nodes:e.baseline,edges:e.baselineEdge,radius:2},{layer:`segments`,nodes:e.transectPositions,edges:e.transectEdges,radius:1.4,highlight:{id:typeof t.focus==`number`?t.focus:void 0,color:[.95,.56,.18,1]}},{layer:`dots`,positions:e.crossingPoints,radius:3.3,color:[.17,.69,.73,1]}]});export{U as default};