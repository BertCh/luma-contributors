import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,t as n}from"./local-regression-intercept-wgsl-Cqlk5Qxc.js";import{t as r}from"./rounded-difference-wgsl-DgXXQtNj.js";import{f as i,h as a,o,s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c,d as l,n as u}from"./construction-snapshot-DoJVhTks.js";import{t as d}from"./bounds-reduction-Clyie4Wg.js";import{C as f,a as p,n as m,u as h}from"./local-weighted-least-squares-wgsl-D6BGfOce.js";import{C as g,D as _,N as v,_ as y,j as b,v as x,w as S}from"./gpu-contributor-utils-OuVhDNj4.js";import{p as C,r as w,u as T}from"./wgsl-common-BKrfDSni.js";import{n as E}from"./grouped-sum-reduction-D9A-UCrI.js";import{b as D}from"./spatial-context-DmS4L1rK.js";import{n as O}from"./status-MPS6789t.js";import{t as k}from"./local-regression-pairs-wgsl-C5hbwSsM.js";import{r as A,t as j}from"./gwr-golden-section-nodes-D_HQOLgq.js";import{t as ee}from"./regression-output-dispatches-BS2cuspK.js";import{a as M}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as te}from"./temporal-context-xddVhAJD.js";import{n as ne}from"./point-neighbor-grid-index-VRPoS6gn.js";import{n as N}from"./spatial-regression-solve-BI7Ti-Za.js";function P(n,r,c,u,p){p&&a(n);let m=c.response.length,h=`GPUGeographicallyTemporallyWeightedRegression`,{output:g}=c,_=u??g.residuals;e(r,!!_,`centered residuals must be supplied to summarize GTWR; use the residuals from the fit, not rounded fitted values`),b(_,[`float32`],`${r} centeredResiduals`),v(r,`centeredResiduals`,_,m);let y=Array.from({length:4},(e,t)=>l(n,`${r}-statistic-${t}`,`float32`,1)),x=l(n,`${r}-included-count`,`uint32`,1),S=l(n,`${r}-response-anchor`,`float32`,4),C=l(n,`${r}-total-squares`,`float32`,1),T=[...d(n,{id:`${r}-response-anchor`,operation:h,variant:`response-anchor`,itemCount:m,output:S,bindings:[{name:`response`,view:c.response,type:`f32`,access:`read`},{name:`localStatus`,view:g.localStatus,type:`u32`,access:`read`}],declarations:`fn readItem(row: u32) -> vec4f {
  return vec4f(response[responseOffset + row], 0.0,
    select(0.0, 1.0, localStatus[localStatusOffset + row] == ${f.OK}u), 0.0);
}`}),...E(n,{id:`${r}-statistics`,operation:h,rows:m,groupCount:1,bindings:[{name:`response`,view:c.response,type:`f32`,access:`read`},{name:`responseAnchor`,view:S,type:`f32`,access:`read`},{name:`residuals`,view:_,type:`f32`,access:`read`},{name:`hatDiagonal`,view:g.hatDiagonal,type:`f32`,access:`read`},{name:`localStatus`,view:g.localStatus,type:`u32`,access:`read`}],outputs:y,countOutput:x,rowSnippet:`let code = localStatus[localStatusOffset + row];
  if (code != ${f.EXCLUDED}u) { group = 0u; }
  if (code == ${f.OK}u) {
    let observed = response[responseOffset + row];
    let residual = residuals[residualsOffset + row];
    value0 = residual * residual;
    value1 = hatDiagonal[hatDiagonalOffset + row];
    // Center before reducing: every constant response gives exactly zero, even when 1/ROWS
    // is inexact. Half scaling keeps subtraction finite for opposite finite extrema.
    value2 = (observed * 0.5 - responseAnchor[responseAnchorOffset] * 0.5) / f32(ROWS);
    value3 = 1.0;
  }`}),...E(n,{id:`${r}-variance`,operation:h,rows:m,groupCount:1,bindings:[{name:`response`,view:c.response,type:`f32`,access:`read`},{name:`localStatus`,view:g.localStatus,type:`u32`,access:`read`},{name:`scaledDeviation`,view:y[2],type:`f32`,access:`read`},{name:`responseAnchor`,view:S,type:`f32`,access:`read`},{name:`observationCount`,view:y[3],type:`f32`,access:`read`}],outputs:[C],rowSnippet:`if (localStatus[localStatusOffset + row] == ${f.OK}u) {
    group = 0u;
    let meanDeviation = scaledDeviation[scaledDeviationOffset] / (observationCount[observationCountOffset] / f32(ROWS));
    let deviation = 2.0 * ((response[responseOffset + row] * 0.5 - responseAnchor[responseAnchorOffset] * 0.5) - meanDeviation);
    value0 = deviation * deviation;
  }`,foldSuffix:`summary`,finish:{bindings:[{name:`residualSums`,view:y[0],type:`f32`,access:`read`},{name:`hatTrace`,view:y[1],type:`f32`,access:`read`},{name:`observationCount`,view:y[3],type:`f32`,access:`read`},{name:`includedCount`,view:x,type:`u32`,access:`read`},{name:`summary`,view:g.summary,type:`f32`,access:`read_write`}],declarations:w,body:`let count = observationCount[observationCountOffset];
  let included = f32(includedCount[includedCountOffset]);
  let singular = included - count;
  let residualSquares = residualSums[residualSumsOffset];
  let trace = hatTrace[hatTraceOffset];
  let totalSquares = sum0;
${t}`}})];if(!p)return T;let D=T.map(e=>i(n,e.id)),O=o(n,{id:`${r}-summary-gate`,operation:h,shapes:D.map(e=>[e.invocationCount,e.workgroupSize[0]])});return[s(n,{id:`${r}-summary-arm`,operation:h,invocationCount:1,bindings:[{name:`parent`,view:p.view,type:`u32`,access:`read`},O.binding],body:`if (parent[parentOffset] != 0u) { ${O.armWGSL} } else { ${O.disarmWGSL} }`}),...D.map((e,t)=>s(n,{id:e.id,operation:e.operation,variant:e.variant,invocationCount:e.invocationCount,workgroupSize:e.workgroupSize[0],guardIndex:!1,bindings:e.bindings,declarations:e.declarations,body:e.body,constants:e.constants,...O.getGate(t)}))]}var re=1.0000001,F=2**126,I=`
// The maximum scaled span is below 2^125, so its reciprocal stays normal.
const GTWR_EXTREME_COORDINATE_SHIFT: i32 = 4i;

fn scaleGTWRExtremeCoordinate(value: f32) -> f32 {
  // Adjust the exponent in integer space so relaxed math cannot move scaling after subtraction.
  let bits = bitcast<u32>(value);
  let shift = u32(GTWR_EXTREME_COORDINATE_SHIFT) << 23u;
  // A value that would become subnormal is negligible compared with the extreme axis magnitude.
  if ((bits & 0x7f800000u) <= shift) { return 0.0; }
  return bitcast<f32>(bits - shift);
}
`;function L(e=null){return`
${p(e)}
${I}
// Distances at or above 2^126 use units of 2^67, so even the largest possible weighted
// time difference (less than 2^193) fits. Other normal distances retain their original units.
const GTWR_SAFE_COORDINATE_MAGNITUDE: f32 = ${F};
const GTWR_EXTENDED_DISTANCE_EXPONENT: i32 = 67;
// Subnormal distances use units of 2^-128 so weighted time deltas stay normal.
const GTWR_TINY_DISTANCE_EXPONENT: i32 = -128;
// Smaller than any nonzero component exponent, even after applying sqrt(timeScale).
const GTWR_ZERO_DELTA_EXPONENT: i32 = -512;
struct GTWRDistance {
  value: f32,
  exponent: i32,
}

fn scaleGTWRTinyCoordinate(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude >= 0x00800000u) {
    return bitcast<f32>(bits + (64u << 23u));
  }
  let scaled = f32(magnitude) * 2.5849394142282115e-26; // 2^(64 - 149)
  return select(scaled, -scaled, (bits & 0x80000000u) != 0u);
}

fn getGTWRDelta(first: f32, second: f32) -> GTWRDistance {
  var shift = 0i;
  var delta: f32;
  if ((first < 0.0) != (second < 0.0) && max(abs(first), abs(second)) > GTWR_SAFE_COORDINATE_MAGNITUDE) {
    delta = scaleGTWRExtremeCoordinate(first) - scaleGTWRExtremeCoordinate(second);
    shift = GTWR_EXTREME_COORDINATE_SHIFT;
  } else if (max(bitcast<u32>(first) & 0x7fffffffu,
    bitcast<u32>(second) & 0x7fffffffu) < 0x0c800000u) {
    // Same-sign operands below 2^-102 can differ by a subnormal.
    delta = scaleGTWRTinyCoordinate(first) - scaleGTWRTinyCoordinate(second);
    shift = -64i;
  } else {
    delta = first - second;
  }
  if (delta == 0.0) { return GTWRDistance(0.0, GTWR_ZERO_DELTA_EXPONENT); }
  let parts = frexp(abs(delta));
  return GTWRDistance(parts.fract, parts.exp + shift);
}

fn getGTWRDistance(first: vec3f, second: vec3f, timeScale: f32) -> GTWRDistance {
  // Keep the original operation order when the sum of squares has headroom.
  let coordinateMagnitude = max(max(max(abs(first.x), abs(second.x)),
    max(abs(first.y), abs(second.y))), max(abs(first.z), abs(second.z)));
  let timeScaleBits = bitcast<u32>(timeScale) & 0x7fffffffu;
  if (coordinateMagnitude <= GTWR_SAFE_COORDINATE_MAGNITUDE &&
    (timeScaleBits == 0u || timeScaleBits >= 0x00800000u)) {
    let delta = first - second;
    let timeMagnitude = bitcast<u32>(delta.z) & 0x7fffffffu;
    let spatialMagnitude = max(bitcast<u32>(delta.x) & 0x7fffffffu, bitcast<u32>(delta.y) & 0x7fffffffu);
    if (spatialMagnitude <= 0x5e800000u &&
        ((timeMagnitude <= 0x5e800000u && timeScaleBits <= 0x3f800000u)
          || (timeMagnitude <= 0x53800000u && timeScaleBits <= 0x53800000u))) {
      let square = delta.x * delta.x + delta.y * delta.y + timeScale * delta.z * delta.z;
      // The upper guards (2^62, 2^40) protect squaring. Exponent bits also detect
      // a subnormal or flushed square from a distance whose length can still be normal.
      if (bitcast<u32>(square) >= 0x00800000u) {
        return GTWRDistance(sqrt(square), 0i);
      }
      if (bitcast<u32>(first.x) == bitcast<u32>(second.x) &&
          bitcast<u32>(first.y) == bitcast<u32>(second.y) &&
          (timeScaleBits == 0u || bitcast<u32>(first.z) == bitcast<u32>(second.z))) {
        return GTWRDistance(0.0, 0i);
      }
    }
  }
  let spatialX = getGTWRDelta(first.x, second.x);
  let spatialY = getGTWRDelta(first.y, second.y);
  var temporal = GTWRDistance(0.0, GTWR_ZERO_DELTA_EXPONENT);
  if (timeScaleBits != 0u) {
    temporal = getGTWRDelta(first.z, second.z);
    var scaleOperand = timeScale;
    var rootShift = 0i;
    if (timeScaleBits < 0x00800000u) {
      scaleOperand = scaleGTWRTinyCoordinate(timeScale);
      rootShift = -32i;
    }
    let scale = frexp(sqrt(scaleOperand));
    temporal.value *= scale.fract;
    temporal.exponent += scale.exp + rootShift;
  }
  if (max(max(spatialX.value, spatialY.value), temporal.value) == 0.0) {
    return GTWRDistance(0.0, 0i);
  }
  // Bring each weighted component into the largest component's units before squaring.
  let commonExponent = max(max(spatialX.exponent, spatialY.exponent), temporal.exponent);
  let scaledX = ldexp(spatialX.value, spatialX.exponent - commonExponent);
  let scaledY = ldexp(spatialY.value, spatialY.exponent - commonExponent);
  let scaledTime = ldexp(temporal.value, temporal.exponent - commonExponent);
  let lengthParts = frexp(sqrt(scaledX * scaledX + scaledY * scaledY + scaledTime * scaledTime));
  let distanceExponent = commonExponent + lengthParts.exp;
  if (distanceExponent < -125i) {
    return GTWRDistance(ldexp(lengthParts.fract, distanceExponent - GTWR_TINY_DISTANCE_EXPONENT), GTWR_TINY_DISTANCE_EXPONENT);
  }
  if (distanceExponent <= 126i) {
    return GTWRDistance(ldexp(lengthParts.fract, distanceExponent), 0i);
  }
  return GTWRDistance(ldexp(lengthParts.fract, distanceExponent - GTWR_EXTENDED_DISTANCE_EXPONENT), GTWR_EXTENDED_DISTANCE_EXPONENT);
}

fn gtwrDistanceLess(first: GTWRDistance, second: GTWRDistance) -> bool {
  if (first.value == 0.0 || second.value == 0.0) { return first.value < second.value; }
  return first.exponent < second.exponent || (first.exponent == second.exponent && first.value < second.value);
}

fn isValidGTWRBandwidth(bandwidth: GTWRDistance) -> bool {
  return bandwidth.value > 0.0 && isFiniteBits(bandwidth.value);
}

fn getGTWRFixedBandwidth(value: f32) -> GTWRDistance {
  let bits = bitcast<u32>(value);
  if (bits > 0u && bits < 0x00800000u) {
    // Convert the subnormal's integer units of 2^-149 to units of 2^-128.
    return GTWRDistance(f32(bits) * 4.76837158203125e-7, GTWR_TINY_DISTANCE_EXPONENT);
  }
  if (isFiniteBits(value) && value >= GTWR_SAFE_COORDINATE_MAGNITUDE) {
    return GTWRDistance(ldexp(value, -GTWR_EXTENDED_DISTANCE_EXPONENT), GTWR_EXTENDED_DISTANCE_EXPONENT);
  }
  return GTWRDistance(value, 0i);
}

fn getGTWRKernelWeight(distance: GTWRDistance, bandwidth: GTWRDistance, isBisquare: bool) -> f32 {
  if (distance.exponent == 0i && bandwidth.exponent == 0i${e===null?``:` && (isBisquare || bandwidth.value <= GTWR_SAFE_COORDINATE_MAGNITUDE / max(1.0, GAUSSIAN_CUTOFF))`}) {
    return getLocalKernelWeight(distance.value, bandwidth.value, isBisquare);
  }
  if (distance.value == 0.0) { return 1.0; }
  let distanceParts = frexp(distance.value);
  let bandwidthParts = frexp(bandwidth.value);
  let power = distanceParts.exp - bandwidthParts.exp + distance.exponent - bandwidth.exponent;
  // At this exponent either kernel has zero weight in float32. Avoid overflowing the ratio.
  if (power > 8i) { return 0.0; }
  let ratio = ldexp(distanceParts.fract / bandwidthParts.fract, power);
  return getLocalKernelWeight(ratio, 1.0, isBisquare);
}
`}function ie(t,n,r){if(e(t,!r||!!n,`output.status requires bandwidthSearch`),!n)return 0;b(n.parameters,[`float32`],`${t} bandwidthSearch.parameters`),e(t,n.parameters.length>=6,`bandwidthSearch.parameters must have at least 6 values`);let i=n.maximumIterations??8;return y(t,`bandwidthSearch.maximumIterations`,i,1,32),r&&O(t,r),i}function R(e,t){return A(e,A(e,t+2)+1)+1}var z=`
  var distances: array<GTWRDistance, 128>;
  for (var neighbor = 0u; neighbor < count; neighbor++) {
    distances[neighbor] = GTWRDistance(3.402823466e+38, GTWR_EXTENDED_DISTANCE_EXPONENT);
  }
`,B=`
    if (gtwrDistanceLess(distance, distances[count - 1u])) {
      var position = count - 1u;
      loop {
        if (position == 0u) { break; }
        if (!gtwrDistanceLess(distance, distances[position - 1u])) { break; }
        distances[position] = GTWRDistance(distances[position - 1u].value,
          distances[position - 1u].exponent);
        position--;
      }
      distances[position] = distance;
    }
`,V=`
  // The inflation includes the kth distance in bisquare support. A zero kth distance
  // still gives zero bandwidth and a singular local fit.
  let kth = distances[count - 1u];
  return GTWRDistance(kth.value * ${re}, kth.exponent);
`;function H(e){return`
fn getAdaptiveBandwidth(focal: u32, requested: f32, timeScale: f32) -> GTWRDistance {
  if (!isFiniteBits(requested) || requested < 1.0 || requested != round(requested)
      || requested > 128.0 || !isFiniteBits(timeScale) || timeScale < 0.0) { return GTWRDistance(getNaN(), 0i); }
  let count = u32(requested);
  ${z}
  let origin = pointsOffset + focal * 3u;
  if (!isFiniteBits(points[origin])) { return GTWRDistance(getNaN(), 0i); }
  var included = 0u;
  for (var row = 0u; row < ${e}u; row++) {
    let base = pointsOffset + row * 3u;
    if (!isFiniteBits(points[base])) { continue; }
    included++;
    let distance = getGTWRDistance(
      vec3f(points[base], points[base + 1u], points[base + 2u]),
      vec3f(points[origin], points[origin + 1u], points[origin + 2u]), timeScale);
    ${B}
  }
  if (included < count) { return GTWRDistance(getNaN(), 0i); }
  ${V}
}`}function U(e,t){let n=t.search.maximumIterations??8,r=(r,i,a,o)=>j(e,{id:i,bounds:t.search.parameters,axis:r,integer:r===0&&t.adaptive,maximumValue:r===0&&t.adaptive?128:void 0,maximumIterations:n,parent:a,evaluate:o}),i=r(1,`${t.id}-time-scale`,void 0,(n,i,a,c)=>{let u=r(0,`${c}-bandwidth`,a,(r,i,a,c)=>{let u=l(e,`${c}-parameters`,`float32`,4),d=o(e,{id:`${c}-gate`,operation:`GTWRBandwidthSearch`,shapes:[[t.rows],[1]]}),f=t.evaluate(u,d,c);return[s(e,{id:`${c}-parameters`,operation:`GTWRBandwidthSearch`,invocationCount:1,bindings:[{name:`bandwidth`,view:r,type:`f32`,access:`read`},{name:`timeScale`,view:n,type:`f32`,access:`read`},{name:`enabled`,view:a,type:`f32`,access:`read`},{name:`parameters`,view:u,type:`f32`,access:`read_write`},d.binding],body:`parameters[parametersOffset] = bandwidth[bandwidthOffset];
  parameters[parametersOffset + 1u] = timeScale[timeScaleOffset];
  parameters[parametersOffset + 2u] = 0.0;
  parameters[parametersOffset + 3u] = 0.0;
  if (enabled[enabledOffset + 5u] > 0.5) { ${d.armWGSL} }
  else { ${d.disarmWGSL} }`}),...f.nodes,s(e,{id:`${c}-objective`,operation:`GTWRBandwidthSearch`,invocationCount:1,...d.getGate(1),bindings:[{name:`summary`,view:f.summary,type:`f32`,access:`read`},{name:`score`,view:i,type:`f32`,access:`read_write`}],declarations:w,body:`score[scoreOffset] = select(getNaN(), summary[summaryOffset + 2u],
    summary[summaryOffset + 6u] == 0.0 && summary[summaryOffset + 4u] > 0.0);
  score[scoreOffset + 1u] = 0.0;
  score[scoreOffset + 2u] = 1.0;
  score[scoreOffset + 3u] = 0.0;`})]});return[...u.nodes,s(e,{id:`${c}-profile`,operation:`GTWRBandwidthSearch`,invocationCount:1,bindings:[{name:`result`,view:u.result,type:`f32`,access:`read`},{name:`score`,view:i,type:`f32`,access:`read_write`}],body:`score[scoreOffset] = result[resultOffset + 1u];
  score[scoreOffset + 1u] = result[resultOffset];
  score[scoreOffset + 2u] = result[resultOffset + 3u];
  score[scoreOffset + 3u] = result[resultOffset + 6u];`})]}),a=Object.entries(t.status??{}).filter(e=>!!e[1]);return[...i.nodes,s(e,{id:`${t.id}-selected-parameters`,operation:`GTWRBandwidthSearch`,invocationCount:1,bindings:[{name:`result`,view:i.result,type:`f32`,access:`read`},{name:`parameters`,view:t.parameters,type:`f32`,access:`read_write`},...a.map(([e,t])=>({name:e,view:t,type:`u32`,access:`read_write`}))],body:`parameters[parametersOffset + ${t.parameterOffset??0}u] = result[resultOffset + 2u];
  parameters[parametersOffset + ${(t.parameterOffset??0)+1}u] = result[resultOffset];
  ${a.map(([e])=>{let n=e===`iterationCount`?`u32(result[resultOffset + 4u])`:e===`converged`?`u32(result[resultOffset + 3u])`:`u32(result[resultOffset + 6u])`;return`${e}[${e}Offset] = ${t.accumulateStatus?e===`iterationCount`?`${e}[${e}Offset] + ${n}`:`${e===`converged`?`min`:`max`}(${e}[${e}Offset], ${n})`:n};`}).join(`
  `)}`})]}function ae(e,t){let{id:n,rows:r,gate:i}=t,a=l(e,`${n}-fit`,`float32`,r*4),o=l(e,`${n}-score-fit`,`float32`,r*3),c=l(e,`${n}-residuals`,`float32`,r),u=l(e,`${n}-summary`,`float32`,12),d=e=>t.component===0?`1.0`:`predictors[predictorsOffset + ${e} * ${t.predictorCount}u + ${t.component-1}u]`;return{summary:u,nodes:[s(e,{id:`${n}-fit`,operation:`MGTWRComponentBandwidthSearch`,invocationCount:r,...i.getGate(0),bindings:[{name:`points`,view:t.points,type:`f32`,access:`read`},{name:`predictors`,view:t.predictors,type:`f32`,access:`read`},{name:`partial`,view:t.partial,type:`f32`,access:`read`},...t.partialCorrections?[{name:`partialCorrections`,view:t.partialCorrections,type:`f32`,access:`read`}]:[],{name:`parameters`,view:t.parameters,type:`f32`,access:`read`},{name:`scratch`,view:a,type:`f32`,access:`read_write`}],declarations:`${w}\n${T}\n${L()}\n${k}\n${t.adaptive?H(r):``}
fn readPartialValue(row: u32) -> vec2f {
  return vec2f(partial[partialOffset + row], ${t.partialCorrections?`partialCorrections[partialCorrectionsOffset + row]`:`0.0`});
}`,body:`let base = scratchOffset + index * 4u;
  scratch[base] = getNaN();
  scratch[base + 1u] = getNaN();
  scratch[base + 2u] = select(0.0, 1.0, isFiniteBits(points[pointsOffset + index * 3u]));
  scratch[base + 3u] = getNaN();
  if (scratch[base + 2u] == 0.0) { return; }
  let timeScale = parameters[parametersOffset + 1u];
  let bandwidth = ${t.adaptive?`getAdaptiveBandwidth(index, parameters[parametersOffset], timeScale)`:`getGTWRFixedBandwidth(parameters[parametersOffset])`};
  if (!(isValidGTWRBandwidth(bandwidth) && timeScale >= 0.0 && isFiniteBits(timeScale))) { return; }
  var numeratorPair = vec2f(0.0);
  var denominatorPair = vec2f(0.0);
  ${t.component===0?`var minimum = 3.402823466e+38;
  var maximum = -3.402823466e+38;
  for (var row = 0u; row < ${r}u; row++) {
    if (!isFiniteBits(points[pointsOffset + row * 3u])) { continue; }
    let origin = pointsOffset + index * 3u;
    let distance = getGTWRDistance(
      vec3f(points[pointsOffset + row * 3u], points[pointsOffset + row * 3u + 1u], points[pointsOffset + row * 3u + 2u]),
      vec3f(points[origin], points[origin + 1u], points[origin + 2u]), timeScale);
    if (!(getGTWRKernelWeight(distance, bandwidth, ${t.bisquare?`true`:`false`}) > 0.0)) { continue; }
    minimum = min(minimum, partial[partialOffset + row]);
    maximum = max(maximum, partial[partialOffset + row]);
  }
  let partialAnchor = getRegressionResponseOrigin(minimum, maximum);`:`let partialAnchor = 0.0;`}
  for (var row = 0u; row < ${r}u; row++) {
    let point = pointsOffset + row * 3u;
    let origin = pointsOffset + index * 3u;
    if (!isFiniteBits(points[point])) { continue; }
    let distance = getGTWRDistance(
      vec3f(points[point], points[point + 1u], points[point + 2u]),
      vec3f(points[origin], points[origin + 1u], points[origin + 2u]), timeScale);
    let weight = getGTWRKernelWeight(distance, bandwidth, ${t.bisquare?`true`:`false`});
    let design = ${d(`row`)};
    if (!(weight > 0.0)) { continue; }
    let centered = addRegressionPairs(readPartialValue(row), vec2f(-partialAnchor, 0.0));
    numeratorPair = addRegressionPairs(numeratorPair, multiplyRegressionPair(multiplyRegressionPair(centered, design), weight));
    denominatorPair = addRegressionPairs(denominatorPair, multiplyRegressionPair(multiplyRegressionPair(vec2f(design, 0.0), design), weight));
  }
  let ownDesign = ${d(`index`)};
  let numerator = numeratorPair.x + numeratorPair.y;
  let denominator = denominatorPair.x + denominatorPair.y;
  if (denominator > 0.0 && isFiniteBits(numerator) && isFiniteBits(denominator)) {
    // Divide before multiplying by the focal design, as in the final component smoother.
    // ownDesign * numerator can overflow even when the coefficient and fitted value are finite.
    let coefficient = addRegressionPairs(vec2f(partialAnchor, 0.0), divideRegressionPair(numeratorPair, denominatorPair));
    let fitted = multiplyRegressionPair(coefficient, ownDesign);
    let residual = addRegressionPairs(readPartialValue(index), -fitted);
    scratch[base] = fitted.x + fitted.y;
    scratch[base + 3u] = residual.x + residual.y;
    scratch[base + 1u] = ownDesign * ownDesign / denominator;
  }`}),s(e,{id:`${n}-retain-residuals`,operation:`MGTWRComponentBandwidthSearch`,invocationCount:r,...i.getGate(0),bindings:[{name:`fit`,view:a,type:`f32`,access:`read`},{name:`scratch`,view:o,type:`f32`,access:`read_write`},{name:`residuals`,view:c,type:`f32`,access:`read_write`}],declarations:T,body:`let source = fitOffset + index * 4u;
  let destination = scratchOffset + index * 3u;
  scratch[destination] = select(fit[source], 0.0, isFiniteBits(fit[source]));
  scratch[destination + 1u] = fit[source + 1u];
  scratch[destination + 2u] = fit[source + 2u];
  residuals[residualsOffset + index] = fit[source + 3u];`}),s(e,{id:`${n}-summary`,operation:`MGTWRComponentBandwidthSearch`,invocationCount:1,...i.getGate(1),bindings:[{name:`scratch`,view:o,type:`f32`,access:`read`},{name:`partial`,view:c,type:`f32`,access:`read`},{name:`summary`,view:u,type:`f32`,access:`read_write`}],declarations:`${w}\n${T}`,body:`var count = 0.0;
  var singular = 0.0;
  var residualSquares = 0.0;
  var trace = 0.0;
  for (var row = 0u; row < ${r}u; row++) {
    let base = scratchOffset + row * 3u;
    if (scratch[base + 2u] == 0.0) { continue; }
    if (!isFiniteBits(scratch[base]) || !isFiniteBits(scratch[base + 1u])) { singular += 1.0; continue; }
    count += 1.0;
    let residual = partial[partialOffset + row] - scratch[base];
    residualSquares += residual * residual;
    trace += scratch[base + 1u];
  }
  let denominator = count - trace - 2.0;
  // Work in log space: 2 pi * RSS can overflow even when RSS and 2 pi * RSS / n are finite.
  let logVariance = log(residualSquares) - log(count);
  let logLikelihood = -0.5 * count * (logVariance + 1.8378770664093453 + 1.0);
  for (var field = 0u; field < 12u; field++) { summary[summaryOffset + field] = getNaN(); }
  summary[summaryOffset + 2u] = select(getNaN(), -2.0 * logLikelihood + 2.0 * count * (trace + 1.0) / denominator, count > 0.0 && denominator > 0.0);
  summary[summaryOffset + 4u] = count;
  summary[summaryOffset + 6u] = singular;`})]}}var W=10842021724855044e-35,G=11754943508222875e-54;function oe(){return`
// Distance to a not-yet-visited slab, padded by a whole cell for float bin/edge rounding.
fn getUnvisitedAxisGap(origin: f32, lower: f32, upper: f32, firstCell: i32, lastCell: i32) -> f32 {
  if (max(abs(lower), abs(upper)) > GTWR_SAFE_COORDINATE_MAGNITUDE) { return 0.0; }
  let width = (upper - lower) / f32(GRID_DIMENSION);
  if (!isFiniteBits(width) || !(width > 0.0)) { return 0.0; }
  var gap = 3.402823466e+38;
  if (firstCell > 0) {
    gap = min(gap, origin - (lower + f32(firstCell) * width));
  }
  if (lastCell < i32(GRID_DIMENSION) - 1) {
    gap = min(gap, lower + f32(lastCell + 1) * width - origin);
  }
  return max(0.0, gap - width - abs(origin) * 1.0e-6);
}

fn getAdaptiveBandwidth(focal: u32, requested: f32, timeScale: f32) -> GTWRDistance {
  if (!isFiniteBits(requested) || requested < 1.0 || requested != round(requested)
      || requested > 128.0 || !isFiniteBits(timeScale) || timeScale < 0.0) {
    return GTWRDistance(getNaN(), 0i);
  }
  let count = u32(requested);
  if (count > cellOffsets[cellOffsetsOffset + GRID_DIMENSION * GRID_DIMENSION * GRID_DIMENSION]) { return GTWRDistance(getNaN(), 0i); }
  let originBase = recordsOffset + focal * RECORD_WORDS;
  let originX = records[originBase];
  if (!isFiniteBits(originX)) { return GTWRDistance(getNaN(), 0i); }
  let originY = records[originBase + 1u];
  let originTime = records[originBase + 2u];
  let minimumX = spatialBounds[spatialBoundsOffset];
  let maximumX = spatialBounds[spatialBoundsOffset + 2u];
  let minimumY = spatialBounds[spatialBoundsOffset + 1u];
  let maximumY = spatialBounds[spatialBoundsOffset + 3u];
  let minimumTime = temporalBounds[temporalBoundsOffset];
  let maximumTime = temporalBounds[temporalBoundsOffset + 2u];
  let centerColumn = i32(getGTWRBinIndex(originX, minimumX, maximumX));
  let centerRow = i32(getGTWRBinIndex(originY, minimumY, maximumY));
  var centerTime = 0;
  var lastTime = 0;
  if (timeScale > 0.0 && maximumTime > minimumTime) {
    centerTime = i32(getGTWRBinIndex(originTime, minimumTime, maximumTime));
    lastTime = i32(GRID_DIMENSION) - 1;
  }
  let lastColumnCell = select(0, i32(GRID_DIMENSION) - 1, maximumX > minimumX);
  let lastRowCell = select(0, i32(GRID_DIMENSION) - 1, maximumY > minimumY);
  let lastRing = max(max(lastColumnCell, lastRowCell), lastTime);
  ${z}
  for (var ring = 0; ring <= lastRing; ring++) {
    let firstColumn = max(0, centerColumn - ring);
    let lastColumn = min(lastColumnCell, centerColumn + ring);
    let firstRow = max(0, centerRow - ring);
    let lastRow = min(lastRowCell, centerRow + ring);
    let firstTimeCell = max(0, centerTime - ring);
    let lastTimeCell = min(lastTime, centerTime + ring);
    for (var timeCell = firstTimeCell; timeCell <= lastTimeCell; timeCell++) {
      let timeEdge = timeScale > 0.0 && abs(timeCell - centerTime) == ring;
      for (var gridRow = firstRow; gridRow <= lastRow; gridRow++) {
        let fullColumns = timeEdge || abs(gridRow - centerRow) == ring;
        for (var side = 0; side < 2; side++) {
          var columnLow = firstColumn;
          var columnHigh = lastColumn;
          if (fullColumns) {
            if (side == 1) { continue; }
          } else {
            let column = select(centerColumn + ring, centerColumn - ring, side == 0);
            if (column < 0 || column > lastColumnCell) { continue; }
            columnLow = column;
            columnHigh = column;
          }
          let cellBase = (u32(timeCell) * GRID_DIMENSION + u32(gridRow)) * GRID_DIMENSION;
          let firstSlot = cellOffsets[cellOffsetsOffset + cellBase + u32(columnLow)];
          let endSlot = cellOffsets[cellOffsetsOffset + cellBase + u32(columnHigh) + 1u];
          for (var slot = firstSlot; slot < endSlot; slot++) {
            let row = sortedRows[sortedRowsOffset + slot];
            let base = recordsOffset + row * RECORD_WORDS;
            let distance = getGTWRDistance(
              vec3f(records[base], records[base + 1u], records[base + 2u]),
              vec3f(originX, originY, originTime), timeScale);
            ${B}
          }
        }
      }
    }
    var gap = 3.402823466e+38;
    if (firstColumn > 0 || lastColumn < lastColumnCell) {
      gap = min(gap, getUnvisitedAxisGap(originX, minimumX, maximumX, firstColumn, lastColumn));
    }
    if (firstRow > 0 || lastRow < lastRowCell) {
      gap = min(gap, getUnvisitedAxisGap(originY, minimumY, maximumY, firstRow, lastRow));
    }
    if (firstTimeCell > 0 || lastTimeCell < lastTime) {
      let rawTimeGap = getUnvisitedAxisGap(originTime, minimumTime, maximumTime, firstTimeCell, lastTimeCell);
      var timeGap = 0.0;
      if (rawTimeGap > max(${W}, ${G} / timeScale)) {
        let timeRoot = sqrt(timeScale);
        timeGap = rawTimeGap * min(timeRoot, GTWR_SAFE_COORDINATE_MAGNITUDE / max(1.0, rawTimeGap));
      }
      gap = min(gap, timeGap);
    }
    // Never stop on a distance that could be affected by subnormal squared-distance flushing.
    gap = max(0.0, gap - ${2*W});
    if (distances[count - 1u].exponent == 0i && distances[count - 1u].value < gap) { break; }
  }
  ${V}
}`}var se=8,K=4;function q(e){return Math.max(1,Math.ceil(Math.cbrt(e/se)))}function ce(e,t,n,r){let i=q(n),a=Math.min(256,Math.ceil(n/4096)),o=Math.min(1024,Math.ceil(n/256));for(let[s,c]of[[`packed input and fit records`,n*(r+K+1)*4],[`grid cell offsets`,(i**3+1)*4],[`grid keys and source rows`,n*4],[`grid radix histogram and scan scratch`,Math.ceil(n/256)*16*4],[`bounds`,16],[`bounds partials`,a>1?a*16:0],[`summary partials`,o*4*4]])g(e,t,s,c,`reduce rows or predictorCount`)}function le(e,t,i){let a=i.response.length,o=i.predictorCount,c=o+1,u=o+K,f=q(a),p=f**3,g=`GPUGeographicallyTemporallyWeightedRegression`,_=l(e,`${t}-records`,`float32`,a*u),v=l(e,`${t}-fits`,`float32`,a*(u+1)),y=i.output.residuals??l(e,`${t}-centered-residuals`,`float32`,a),b=l(e,`${t}-spatial-bounds`,`float32`,4),x=l(e,`${t}-temporal-bounds`,`float32`,4),S=l(e,`${t}-cell-keys`,`uint32`,a),E=l(e,`${t}-source-rows`,`uint32`,a),D=`const RECORD_WORDS: u32 = ${u}u;
const FIT_WORDS: u32 = ${u+1}u;
const GRID_DIMENSION: u32 = ${f}u;
${n}
${r}
${T}
${w}`,O=`
${h}
// Keep extreme extents and their reciprocals normal even if division is lowered to a reciprocal.
fn getGTWRBinIndex(value: f32, lower: f32, upper: f32) -> u32 {
  if (max(abs(lower), abs(upper)) > ${F/2}) {
    return getBinIndex(scaleGTWRExtremeCoordinate(value), scaleGTWRExtremeCoordinate(lower),
      scaleGTWRExtremeCoordinate(upper), GRID_DIMENSION);
  }
  return getBinIndex(value, lower, upper, GRID_DIMENSION);
}`,k=[s(e,{id:`${t}-pack-records`,operation:g,invocationCount:a,bindings:[{name:`positions`,view:i.positions,type:`f32`,access:`read`},{name:`times`,view:i.times,type:`f32`,access:`read`},{name:`predictors`,view:i.predictors,type:`f32`,access:`read`},{name:`response`,view:i.response,type:`f32`,access:`read`},...i.mask?[{name:`mask`,view:i.mask,type:`u32`,access:`read`}]:[],{name:`records`,view:_,type:`f32`,access:`read_write`}],declarations:D,body:`let base = recordsOffset + index * RECORD_WORDS;
  let positionX = positions[positionsOffset + 2u * index];
  let positionY = positions[positionsOffset + 2u * index + 1u];
  let time = times[timesOffset + index];
  let observed = response[responseOffset + index];
  var included = ${i.mask?`mask[maskOffset + index] != 0u`:`true`};
  included = included && isFiniteBits(positionX) && isFiniteBits(positionY) && isFiniteBits(time) && isFiniteBits(observed);
  for (var column = 0u; column < ${o}u; column++) {
    let predictor = predictors[predictorsOffset + index * ${o}u + column];
    included = included && isFiniteBits(predictor);
    records[base + 4u + column] = predictor;
  }
  records[base] = select(getNaN(), positionX, included);
  records[base + 1u] = positionY;
  records[base + 2u] = time;
  records[base + 3u] = observed;`})];for(let[n,r,i,o]of[[`spatial`,b,0,1],[`temporal`,x,2,2]])k.push(...d(e,{id:`${t}-${n}`,operation:g,variant:`${n}-extent`,itemCount:a,output:r,bindings:[{name:`records`,view:_,type:`f32`,access:`read`}],declarations:`${D}
fn readItem(row: u32) -> vec4f {
  let base = recordsOffset + row * RECORD_WORDS;
  let included = isFiniteBits(records[base]);
  return vec4f(records[base + ${i}u], records[base + ${o}u], select(0.0, 1.0, included), 0.0);
}`}));k.push(s(e,{id:`${t}-cell-keys`,operation:g,invocationCount:a,bindings:[{name:`records`,view:_,type:`f32`,access:`read`},{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`spatialBounds`,view:b,type:`f32`,access:`read`},{name:`temporalBounds`,view:x,type:`f32`,access:`read`},{name:`cellKeys`,view:S,type:`u32`,access:`read_write`},{name:`sourceRows`,view:E,type:`u32`,access:`read_write`}],declarations:`${D}\n${I}\n${O}`,body:`let base = recordsOffset + index * RECORD_WORDS;
  var key = ${p}u;
  if (isFiniteBits(records[base])) {
    let column = getGTWRBinIndex(records[base], spatialBounds[spatialBoundsOffset], spatialBounds[spatialBoundsOffset + 2u]);
    let gridRow = getGTWRBinIndex(records[base + 1u], spatialBounds[spatialBoundsOffset + 1u], spatialBounds[spatialBoundsOffset + 3u]);
    var timeCell = 0u;
    if (parameters[parametersOffset + 1u] > 0.0) {
      timeCell = getGTWRBinIndex(records[base + 2u], temporalBounds[temporalBoundsOffset], temporalBounds[temporalBoundsOffset + 2u]);
    }
    key = (timeCell * GRID_DIMENSION + gridRow) * GRID_DIMENSION + column;
  }
  cellKeys[cellKeysOffset + index] = key;
  sourceRows[sourceRowsOffset + index] = index;`}));let A=ne(e,{id:`${t}-grid`,rowCount:a,cellKeys:S,sourceRows:E,cellCount:p});k.push(...A.nodes),k.push(s(e,{id:`${t}-fit`,operation:g,variant:`indexed-local-fit`,invocationCount:a,bindings:[{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`records`,view:_,type:`f32`,access:`read`},{name:`cellOffsets`,view:A.cellOffsets,type:`u32`,access:`read`},{name:`sortedRows`,view:A.sortedRows,type:`u32`,access:`read`},{name:`spatialBounds`,view:b,type:`f32`,access:`read`},{name:`temporalBounds`,view:x,type:`f32`,access:`read`},{name:`fits`,view:v,type:`f32`,access:`read_write`}],declarations:`${D}
${C}
${N(c,c)}
${m(c)}
${L(i.gaussianCutoff??null)}
${O}
${i.adaptive?oe():``}
// Inclusive padded cell range. Exact original metric/weight tests reject false positives.
fn getCellRange(origin: f32, reach: f32, lower: f32, upper: f32) -> vec2u {
  if (max(abs(origin), reach) > GTWR_SAFE_COORDINATE_MAGNITUDE) {
    return vec2u(0u, GRID_DIMENSION - 1u);
  }
  let padded = reach * 1.0001 + abs(origin) * 2.4e-7;
  return vec2u(getGTWRBinIndex(clamp(origin - padded, lower, upper), lower, upper),
    getGTWRBinIndex(clamp(origin + padded, lower, upper), lower, upper));
}`,body:ue(o,i.kernel===`bisquare`,i.gaussianCutoff!==void 0,i.adaptive??!1)}));let{output:j}=i;return k.push(s(e,{id:`${t}-publish-fit`,operation:g,invocationCount:a,bindings:[{name:`fits`,view:v,type:`f32`,access:`read`},{name:`coefficients`,view:j.coefficients,type:`f32`,access:`read_write`},{name:`fitted`,view:j.fitted,type:`f32`,access:`read_write`},{name:`hatDiagonal`,view:j.hatDiagonal,type:`f32`,access:`read_write`},{name:`localStatus`,view:j.localStatus,type:`u32`,access:`read_write`},{name:`residuals`,view:y,type:`f32`,access:`read_write`}],body:`let base = fitsOffset + index * ${u+1}u;
  for (var column = 0u; column < ${c}u; column++) {
    coefficients[coefficientsOffset + index * ${c}u + column] = fits[base + column];
  }
  fitted[fittedOffset + index] = fits[base + ${c}u];
  hatDiagonal[hatDiagonalOffset + index] = fits[base + ${c+1}u];
  localStatus[localStatusOffset + index] = u32(fits[base + ${c+2}u]);
  residuals[residualsOffset + index] = fits[base + ${c+3}u];`})),k.push(...P(e,t,i,y)),k}function ue(e,t,n,r){let i=e+1;return`let timeScale = parameters[parametersOffset + 1u];
  let bandwidth = ${r?`getAdaptiveBandwidth(index, parameters[parametersOffset], timeScale)`:`getGTWRFixedBandwidth(parameters[parametersOffset])`};
  let originX = records[recordsOffset + RECORD_WORDS * index];
  var code = ${f.SINGULAR}u;
  var coefficient: array<f32, ${i}>;
  for (var column = 0u; column < ${i}u; column++) {
    coefficient[column] = getNaN();
  }
  var fittedValue = getNaN();
  var centeredResidual = getNaN();
  var hat = getNaN();
  if (!isFiniteBits(originX)) {
    code = ${f.EXCLUDED}u;
  } else if (isValidGTWRBandwidth(bandwidth) && timeScale >= 0.0 && isFiniteBits(timeScale)) {
    let originY = records[recordsOffset + RECORD_WORDS * index + 1u];
    let originTime = records[recordsOffset + RECORD_WORDS * index + 2u];
    let originBase = recordsOffset + index * RECORD_WORDS + 4u;
    var normalMatrix: array<f32, ${i*i}>;
    var normalResponse: array<f32, ${i}>;
    var design: array<f32, ${i}>;
    for (var entry = 0u; entry < ${i*i}u; entry++) { normalMatrix[entry] = 0.0; }
    for (var column = 0u; column < ${i}u; column++) { normalResponse[column] = 0.0; }
    design[0] = 1.0;
    // When a reach can overflow, visit the full axis and let the exact kernel test admit rows.
    let fullRange = vec2u(0u, GRID_DIMENSION - 1u);
    var columnRange = fullRange;
    var rowRange = fullRange;
    var timeRange = select(vec2u(0u), fullRange, timeScale > 0.0);
    if (bandwidth.exponent == 0i${t||!n?``:` && bandwidth.value <= GTWR_SAFE_COORDINATE_MAGNITUDE / max(1.0, GAUSSIAN_CUTOFF)`}) {
      let radius = max(${t||!n?`bandwidth.value`:`bandwidth.value * GAUSSIAN_CUTOFF`}, ${W});
      columnRange = getCellRange(originX, radius, spatialBounds[spatialBoundsOffset], spatialBounds[spatialBoundsOffset + 2u]);
      rowRange = getCellRange(originY, radius, spatialBounds[spatialBoundsOffset + 1u], spatialBounds[spatialBoundsOffset + 3u]);
      let timeRoot = sqrt(timeScale);
      if (timeScale > 0.0 && radius / GTWR_SAFE_COORDINATE_MAGNITUDE <= timeRoot) {
        // Account for either multiplication order of tau * dt * dt and subnormal flushing.
        let timeReach = max(max(radius / timeRoot, ${W}), ${G} / timeScale);
        timeRange = getCellRange(originTime, timeReach, temporalBounds[temporalBoundsOffset], temporalBounds[temporalBoundsOffset + 2u]);
      }
    }
    var responseMinimum = records[recordsOffset + index * RECORD_WORDS + 3u];
    var responseMaximum = responseMinimum;
    for (var timeCell = timeRange.x; timeCell <= timeRange.y; timeCell++) {
      for (var gridRow = rowRange.x; gridRow <= rowRange.y; gridRow++) {
        let cellBase = (timeCell * GRID_DIMENSION + gridRow) * GRID_DIMENSION;
        let firstSlot = cellOffsets[cellOffsetsOffset + cellBase + columnRange.x];
        let endSlot = cellOffsets[cellOffsetsOffset + cellBase + columnRange.y + 1u];
        for (var slot = firstSlot; slot < endSlot; slot++) {
          let row = sortedRows[sortedRowsOffset + slot];
          let rowX = records[recordsOffset + RECORD_WORDS * row];
          if (!isFiniteBits(rowX)) { continue; }
          let distance = getGTWRDistance(
            vec3f(rowX, records[recordsOffset + RECORD_WORDS * row + 1u], records[recordsOffset + RECORD_WORDS * row + 2u]),
            vec3f(originX, originY, originTime), timeScale);
          if (!(getGTWRKernelWeight(distance, bandwidth, ${t?`true`:`false`}) > 0.0)) { continue; }
          let observed = records[recordsOffset + row * RECORD_WORDS + 3u];
          responseMinimum = min(responseMinimum, observed);
          responseMaximum = max(responseMaximum, observed);
        }
      }
    }
    let closeResponses = (responseMinimum > 0.0 && responseMinimum >= responseMaximum * 0.5)
      || (responseMaximum < 0.0 && responseMinimum * 0.5 >= responseMaximum);
    let responseAnchor = select(max(responseMinimum, min(0.0, responseMaximum)), responseMinimum * 0.5 + responseMaximum * 0.5, closeResponses);
    let runtimeZero = bitcast<u32>(parameters[parametersOffset]) & 0x80000000u;
    for (var timeCell = timeRange.x; timeCell <= timeRange.y; timeCell++) {
      for (var gridRow = rowRange.x; gridRow <= rowRange.y; gridRow++) {
        let cellBase = (timeCell * GRID_DIMENSION + gridRow) * GRID_DIMENSION;
        let firstSlot = cellOffsets[cellOffsetsOffset + cellBase + columnRange.x];
        let endSlot = cellOffsets[cellOffsetsOffset + cellBase + columnRange.y + 1u];
        for (var slot = firstSlot; slot < endSlot; slot++) {
          let row = sortedRows[sortedRowsOffset + slot];
          let rowX = records[recordsOffset + RECORD_WORDS * row];
          if (!isFiniteBits(rowX)) { continue; }
          let distance = getGTWRDistance(
            vec3f(rowX, records[recordsOffset + RECORD_WORDS * row + 1u], records[recordsOffset + RECORD_WORDS * row + 2u]),
            vec3f(originX, originY, originTime), timeScale);
          let weight = getGTWRKernelWeight(distance, bandwidth, ${t?`true`:`false`});
          if (!(weight > 0.0)) { continue; }
          let rowBase = recordsOffset + row * RECORD_WORDS + 4u;
          for (var column = 0u; column < ${e}u; column++) {
            design[column + 1u] = records[rowBase + column] - records[originBase + column];
          }
          let observed = getRoundedDifference(records[recordsOffset + row * RECORD_WORDS + 3u], responseAnchor, runtimeZero);
          for (var firstColumn = 0u; firstColumn < ${i}u; firstColumn++) {
            let weighted = weight * design[firstColumn];
            normalResponse[firstColumn] = normalResponse[firstColumn] + weighted * observed;
            for (var secondColumn = 0u; secondColumn <= firstColumn; secondColumn++) {
              normalMatrix[firstColumn * ${i}u + secondColumn] = normalMatrix[firstColumn * ${i}u + secondColumn] + weighted * design[secondColumn];
            }
          }
        }
      }
    }
    var scale: array<f32, ${i}>;
    if (factorEquilibrated_${i}(&normalMatrix, &scale)) {
      let inverse00 = inverseDiagonalEquilibrated_${i}(&normalMatrix, &scale, 0u);
      // normalResponse is X'Wy of the centered design; the solve is in place and unscales the coefficients.
      solveEquilibrated_${i}(&normalMatrix, &scale, &normalResponse);
      // Refine only when response differences satisfy Sterbenz's exact-subtraction interval.
      if (closeResponses) {
        for (var refinement = 0u; refinement < 2u; refinement++) {
        var correction: array<f32, ${i}>;
        for (var timeCell = timeRange.x; timeCell <= timeRange.y; timeCell++) {
          for (var gridRow = rowRange.x; gridRow <= rowRange.y; gridRow++) {
            let cellBase = (timeCell * GRID_DIMENSION + gridRow) * GRID_DIMENSION;
            let firstSlot = cellOffsets[cellOffsetsOffset + cellBase + columnRange.x];
            let endSlot = cellOffsets[cellOffsetsOffset + cellBase + columnRange.y + 1u];
            for (var slot = firstSlot; slot < endSlot; slot++) {
              let row = sortedRows[sortedRowsOffset + slot];
              let rowX = records[recordsOffset + RECORD_WORDS * row];
              if (!isFiniteBits(rowX)) { continue; }
              let distance = getGTWRDistance(
                vec3f(rowX, records[recordsOffset + RECORD_WORDS * row + 1u], records[recordsOffset + RECORD_WORDS * row + 2u]),
                vec3f(originX, originY, originTime), timeScale);
              let weight = getGTWRKernelWeight(distance, bandwidth, ${t?`true`:`false`});
              if (!(weight > 0.0)) { continue; }
              var predicted = normalResponse[0];
              for (var column = 0u; column < ${e}u; column++) {
                design[column + 1u] = records[recordsOffset + row * RECORD_WORDS + 4u + column] - records[originBase + column];
                predicted += normalResponse[column + 1u] * design[column + 1u];
              }
              let residual = getRoundedDifference(records[recordsOffset + row * RECORD_WORDS + 3u], responseAnchor, runtimeZero) - predicted;
              for (var column = 0u; column < ${i}u; column++) { correction[column] += weight * design[column] * residual; }
            }
          }
        }
        solveEquilibrated_${i}(&normalMatrix, &scale, &correction);
        for (var column = 0u; column < ${i}u; column++) { normalResponse[column] += correction[column]; }
        }
      }
      var finite = isFiniteBits(inverse00) && inverse00 >= 0.0;
      for (var column = 0u; column < ${i}u; column++) {
        finite = finite && isFiniteBits(normalResponse[column]);
      }
      if (finite) {
        code = ${f.OK}u;
        // The centered intercept is the fitted value; uncentering it gives the raw intercept.
        centeredResidual = getRoundedDifference(records[recordsOffset + index * RECORD_WORDS + 3u], responseAnchor, runtimeZero) - normalResponse[0];
        fittedValue = responseAnchor + normalResponse[0];
        hat = inverse00;
        var intercept = vec2f(responseAnchor, normalResponse[0]);
        for (var column = 0u; column < ${e}u; column++) {
          coefficient[column + 1u] = normalResponse[column + 1u];
          intercept = subtractLocalRegressionInterceptProduct(intercept, normalResponse[column + 1u], records[originBase + column]);
        }
        coefficient[0] = intercept.x + intercept.y;
      }
    }
  }
  for (var column = 0u; column < ${i}u; column++) {
    fits[fitsOffset + index * FIT_WORDS + column] = coefficient[column];
  }
  fits[fitsOffset + index * FIT_WORDS + ${i}u] = fittedValue;
  fits[fitsOffset + index * FIT_WORDS + ${i+1}u] = hat;
  fits[fitsOffset + index * FIT_WORDS + ${i+2}u] = f32(code);
  fits[fitsOffset + index * FIT_WORDS + ${i+3}u] = centeredResidual;`}var J=32768,de=16777216;function fe(e,t=new Float32Array(4)){let n=Math.fround(e.bandwidth),r=Math.fround(e.timeScale);if(!(Number.isFinite(n)&&n>0))throw Error(`getGPUGTWRParameterValues bandwidth must be a positive finite number`);if(!(Number.isFinite(r)&&r>=0))throw Error(`getGPUGTWRParameterValues timeScale must be a non-negative finite number`);if(t.length<4)throw Error(`getGPUGTWRParameterValues target needs 4 elements`);return t.set([n,r,0,0]),t}var Y=`GPUGeographicallyTemporallyWeightedRegression`,X=f,Z=new WeakMap;function pe(e,t,n){let r=new Q(t);Z.set(r,n);try{return r.getCommandNodes(e)}finally{Z.delete(r)}}var me=[`id`,`positions`,`times`,`temporalContext`,`spatialContext`,`predictors`,`predictorCount`,`response`,`mask`,`kernel`,`adaptive`,`searchStructure`,`gaussianCutoff`,`bandwidthSearch`,`parameters`,`iterationCount`,`output`],he=[`coefficients`,`fitted`,`residuals`,`hatDiagonal`,`localStatus`,`summary`,`scores`,`selectedParameters`,`status`],ge=[`iterationCount`,`converged`,`iterationLimitReached`];function _e(e){let t=u(e,me),n=u(t.temporalContext,[`unit`,`epoch`,`encoding`,`timeZone`,`axis`]),r=n.axis,i=r?.kind,a=i===`regular`?{kind:i,step:r.step}:r&&{kind:i},o=u(t.output,he);return Object.freeze({...t,temporalContext:Object.freeze({...n,axis:a?.kind===`regular`?Object.freeze({kind:a.kind,step:typeof a.step==`object`&&a.step!==null?u(a.step,[`calendarUnit`,`interval`]):a.step}):a&&Object.freeze(a)}),spatialContext:t.spatialContext?c(t.spatialContext):void 0,bandwidthSearch:t.bandwidthSearch?u(t.bandwidthSearch,[`parameters`,`maximumIterations`]):void 0,output:Object.freeze({...o,status:o.status?u(o.status,ge):void 0})})}var Q=class t{id;rows;estimatedCommandNodeCount;searchStructure;props;constructor(t){let n=_e(t);this.props=n,this.id=n.id??`geographically-temporally-weighted-regression`;let{id:r}=this,i=n.predictorCount,a=ie(r,n.bandwidthSearch,n.output.status);e(r,n.kernel===void 0||[`gaussian`,`bisquare`].includes(n.kernel),`kernel must be gaussian or bisquare`),e(r,n.searchStructure===void 0||[`grid`,`brute-force`].includes(n.searchStructure),`searchStructure must be grid or brute-force`),n.gaussianCutoff!==void 0&&e(r,Number.isFinite(Math.fround(n.gaussianCutoff))&&Math.fround(n.gaussianCutoff)>0,`gaussianCutoff must be positive and finite in float32`);let o=n.kernel===`bisquare`||n.gaussianCutoff!==void 0;this.searchStructure=n.searchStructure??(o&&!n.bandwidthSearch?`grid`:`brute-force`),e(r,this.searchStructure!==`grid`||o&&!n.bandwidthSearch,`searchStructure grid requires a compact kernel and no bandwidthSearch`);let s=7+Number(n.response.length>4096)+1;if(this.estimatedCommandNodeCount=this.searchStructure===`grid`?256:s+(a?R(a,s)+Number(!!n.output.selectedParameters):0),x(r,this.estimatedCommandNodeCount),D(r,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`}),y(r,`predictorCount`,i,1,11),te(r,n.temporalContext,{encodings:[`float32-relative`]}),b(n.response,[`float32`],`${r} response`),this.rows=n.response.length,y(r,`rows`,this.rows,2,this.searchStructure===`grid`?de:J),b(n.positions,[`float32x2`],`${r} positions`),v(r,`positions`,n.positions,this.rows),b(n.times,[`float32`],`${r} times`),v(r,`times`,n.times,this.rows),b(n.predictors,[`float32`],`${r} predictors`),v(r,`predictors`,n.predictors,this.rows*i),n.mask&&(b(n.mask,[`uint32`],`${r} mask`),v(r,`mask`,n.mask,this.rows)),b(n.parameters,[`float32`],`${r} parameters`),n.parameters.length<4)throw Error(`${r} parameters must have at least 4 values`);let{output:c}=n;for(let[e,t,n,a]of[[`coefficients`,c.coefficients,`float32`,this.rows*(i+1)],[`localStatus`,c.localStatus,`uint32`,this.rows],[`fitted`,c.fitted,`float32`,this.rows],[`hatDiagonal`,c.hatDiagonal,`float32`,this.rows],[`summary`,c.summary,`float32`,12]])b(t,[n],`${r} output.${e}`),v(r,`output.${e}`,t,a);c.residuals&&(b(c.residuals,[`float32`],`${r} output.residuals`),v(r,`output.residuals`,c.residuals,this.rows)),c.selectedParameters&&(b(c.selectedParameters,[`float32`],`${r} output.selectedParameters`),e(r,!!n.bandwidthSearch,`output.selectedParameters requires bandwidthSearch`),e(r,c.selectedParameters.length>=2,`output.selectedParameters must have at least 2 values`)),S(r,this.getOutputViews(),this.getInputViews()),ee(r,{...c,status:void 0,...Object.fromEntries(Object.entries(c.status??{}).map(([e,t])=>[`status.${e}`,t]))},[[`coefficients`,`fitted`,`hatDiagonal`,`localStatus`,...this.searchStructure===`grid`?[`residuals`]:[]],[`fitted`,`residuals`],{read:[`residuals`,`hatDiagonal`,`localStatus`],write:[`summary`]},Object.keys(c.status??{}).map(e=>`status.${e}`)])}getInputViews(){let{props:e}=this;return[e.positions,e.times,e.predictors,e.response,e.mask,e.bandwidthSearch?void 0:e.parameters,e.bandwidthSearch?.parameters].filter(e=>e!==void 0)}getOutputViews(){let{status:e,...t}=this.props.output;return[...Object.values(t),...Object.values(e??{})].filter(e=>!!e)}getCommandNodes(t){let n=Z.get(this);return _(this.id,t,[...this.getInputViews(),...this.getOutputViews()]),M(t,this.id,{...Object.fromEntries(this.getInputViews().map((e,t)=>[`input[${t}]`,e])),...Object.fromEntries(this.getOutputViews().map((e,t)=>[`output[${t}]`,e]))}),g(t.device,this.id,`space-time and coefficient scratch`,this.rows*Math.max(3,this.props.predictorCount+1)*4,`reduce rows or predictorCount`),n&&(e(this.id,this.searchStructure===`brute-force`,`internal residual corrections require the dense route`),b(n,[`float32`],`${this.id} centeredResidualCorrections`),v(this.id,`centeredResidualCorrections`,n,this.rows),_(this.id,t,[n]),M(t,this.id,{centeredResidualCorrections:n}),S(this.id,[n],[...this.getInputViews(),...this.getOutputViews()])),this.searchStructure===`grid`?(ce(t.device,this.id,this.rows,this.props.predictorCount),le(t,this.id,this.props)):this.createNodes(t,void 0,void 0,n)}createNodes(e,i,a,o){let{id:c,props:u,rows:d}=this,{output:f}=u,p=u.predictorCount,h=p+1;if(_(c,e,[...this.getInputViews(),...this.getOutputViews()]),g(e.device,c,`space-time and coefficient scratch`,d*Math.max(3,h)*4,`reduce rows or predictorCount`),u.bandwidthSearch){let n=$(e,c,u,d),r=l(e,`${c}-selected`,`float32`,4),i=U(e,{id:c,rows:d,adaptive:u.adaptive??!1,search:u.bandwidthSearch,parameters:r,status:f.status,evaluate:(r,i,a)=>{let o={coefficients:l(e,`${a}-coefficients`,`float32`,d*h),localStatus:l(e,`${a}-status`,`uint32`,d),fitted:l(e,`${a}-fitted`,`float32`,d),hatDiagonal:l(e,`${a}-hat`,`float32`,d),summary:l(e,`${a}-summary`,`float32`,12)};return{nodes:new t({...u,id:a,bandwidthSearch:void 0,searchStructure:`brute-force`,parameters:r,output:o}).createNodes(e,i,n.points),summary:o.summary}}}),{status:a,selectedParameters:p,...m}=f,g=new t({...u,id:`${c}-selected-fit`,bandwidthSearch:void 0,searchStructure:`brute-force`,parameters:r,output:m});return p&&i.push(s(e,{id:`${c}-publish-selected`,operation:Y,invocationCount:2,bindings:[{name:`selected`,view:r,type:`f32`,access:`read`},{name:`output`,view:p,type:`f32`,access:`read_write`}],body:`output[outputOffset + index] = selected[selectedOffset + index];`})),[...n.nodes,...i,...g.createNodes(e,void 0,n.points,o)]}let v=a?{points:a,nodes:[]}:$(e,c,u,d,i),y=v.points,b=o?3:2,x=l(e,`${c}-fit-values`,`float32`,d*b),S=f.residuals??l(e,`${c}-centered-residuals`,`float32`,d);return[...v.nodes,s(e,{id:`${c}-fit`,operation:Y,variant:`local-fit`,invocationCount:d,...i?.getGate(0),bindings:[{name:`parameters`,view:u.parameters,type:`f32`,access:`read`},{name:`points`,view:y,type:`f32`,access:`read`},{name:`predictors`,view:u.predictors,type:`f32`,access:`read`},{name:`response`,view:u.response,type:`f32`,access:`read`},{name:`coefficients`,view:f.coefficients,type:`f32`,access:`read_write`},{name:`fitted`,view:x,type:`f32`,access:`read_write`},{name:`hatDiagonal`,view:f.hatDiagonal,type:`f32`,access:`read_write`},{name:`localStatus`,view:f.localStatus,type:`u32`,access:`read_write`}],declarations:`${n}
${r}
${T}
${C}
${w}
${N(h,h)}
${m(h)}
${L(u.gaussianCutoff??null)}
${u.adaptive?H(d):``}`,body:`let timeScale = parameters[parametersOffset + 1u];
  let bandwidth = ${u.adaptive?`getAdaptiveBandwidth(index, parameters[parametersOffset], timeScale)`:`getGTWRFixedBandwidth(parameters[parametersOffset])`};
  let originX = points[pointsOffset + 3u * index];
  var code = ${X.SINGULAR}u;
  var coefficient: array<f32, ${h}>;
  for (var column = 0u; column < ${h}u; column++) {
    coefficient[column] = getNaN();
  }
  var fittedValue = getNaN();
  var centeredResidual = getNaN();
  ${o?`var residualCorrection = getNaN();`:``}
  var hat = getNaN();
  if (!isFiniteBits(originX)) {
    code = ${X.EXCLUDED}u;
  } else if (isValidGTWRBandwidth(bandwidth) && timeScale >= 0.0 && isFiniteBits(timeScale)) {
    let originY = points[pointsOffset + 3u * index + 1u];
    let originTime = points[pointsOffset + 3u * index + 2u];
    let originBase = predictorsOffset + index * ${p}u;
    // Use the range endpoint closest to zero, or zero for mixed signs. A negligible extreme
    // must not drag a small neighborhood's response origin toward its own magnitude.
    var responseMinimum = response[responseOffset + index];
    var responseMaximum = responseMinimum;
    for (var row = 0u; row < ${d}u; row++) {
      let rowX = points[pointsOffset + 3u * row];
      if (!isFiniteBits(rowX)) { continue; }
      let distance = getGTWRDistance(
        vec3f(rowX, points[pointsOffset + 3u * row + 1u], points[pointsOffset + 3u * row + 2u]),
        vec3f(originX, originY, originTime), timeScale);
      if (!(getGTWRKernelWeight(distance, bandwidth, ${u.kernel===`bisquare`?`true`:`false`}) > 0.0)) { continue; }
      responseMinimum = min(responseMinimum, response[responseOffset + row]);
      responseMaximum = max(responseMaximum, response[responseOffset + row]);
    }
    let closeResponses = (responseMinimum > 0.0 && responseMinimum >= responseMaximum * 0.5)
      || (responseMaximum < 0.0 && responseMinimum * 0.5 >= responseMaximum);
    let responseAnchor = select(max(responseMinimum, min(0.0, responseMaximum)), responseMinimum * 0.5 + responseMaximum * 0.5, closeResponses);
    // A valid requested bandwidth is positive, so its buffer-loaded sign bit is runtime zero.
    let runtimeZero = bitcast<u32>(parameters[parametersOffset]) & 0x80000000u;
    var a: array<f32, ${h*h}>;
    var b: array<f32, ${h}>;
    var z: array<f32, ${h}>;
    for (var entry = 0u; entry < ${h*h}u; entry++) { a[entry] = 0.0; }
    for (var column = 0u; column < ${h}u; column++) { b[column] = 0.0; }
    z[0] = 1.0;
    for (var row = 0u; row < ${d}u; row++) {
      let rowX = points[pointsOffset + 3u * row];
      if (!isFiniteBits(rowX)) { continue; }
      let distance = getGTWRDistance(
        vec3f(rowX, points[pointsOffset + 3u * row + 1u], points[pointsOffset + 3u * row + 2u]),
        vec3f(originX, originY, originTime), timeScale);
      let weight = getGTWRKernelWeight(distance, bandwidth, ${u.kernel===`bisquare`?`true`:`false`});
      if (!(weight > 0.0)) { continue; }
      let rowBase = predictorsOffset + row * ${p}u;
      for (var column = 0u; column < ${p}u; column++) {
        z[column + 1u] = predictors[rowBase + column] - predictors[originBase + column];
      }
      let observed = getRoundedDifference(response[responseOffset + row], responseAnchor, runtimeZero);
      for (var r = 0u; r < ${h}u; r++) {
        let weighted = weight * z[r];
        b[r] = b[r] + weighted * observed;
        for (var c = 0u; c <= r; c++) {
          a[r * ${h}u + c] = a[r * ${h}u + c] + weighted * z[c];
        }
      }
    }
    var scale: array<f32, ${h}>;
    if (factorEquilibrated_${h}(&a, &scale)) {
      let inverse00 = inverseDiagonalEquilibrated_${h}(&a, &scale, 0u);
      // b is X'Wy of the centered design; the solve is in place and unscales the coefficients.
      solveEquilibrated_${h}(&a, &scale, &b);
      // When all responses lie within a factor of two, their differences are exact
      // (Sterbenz). Refine the centered solve without losing small response terms.
      if (closeResponses) {
        for (var refinement = 0u; refinement < 2u; refinement++) {
        var correction: array<f32, ${h}>;
        for (var row = 0u; row < ${d}u; row++) {
          let rowX = points[pointsOffset + 3u * row];
          if (!isFiniteBits(rowX)) { continue; }
          let distance = getGTWRDistance(
            vec3f(rowX, points[pointsOffset + 3u * row + 1u], points[pointsOffset + 3u * row + 2u]),
            vec3f(originX, originY, originTime), timeScale);
          let weight = getGTWRKernelWeight(distance, bandwidth, ${u.kernel===`bisquare`?`true`:`false`});
          if (!(weight > 0.0)) { continue; }
          var predicted = b[0];
          for (var column = 0u; column < ${p}u; column++) {
            z[column + 1u] = predictors[predictorsOffset + row * ${p}u + column] - predictors[originBase + column];
            predicted += b[column + 1u] * z[column + 1u];
          }
          let residual = getRoundedDifference(response[responseOffset + row], responseAnchor, runtimeZero) - predicted;
          for (var column = 0u; column < ${h}u; column++) { correction[column] += weight * z[column] * residual; }
        }
        solveEquilibrated_${h}(&a, &scale, &correction);
        for (var column = 0u; column < ${h}u; column++) { b[column] += correction[column]; }
        }
      }
      var finite = isFiniteBits(inverse00) && inverse00 >= 0.0;
      for (var column = 0u; column < ${h}u; column++) {
        finite = finite && isFiniteBits(b[column]);
      }
      if (finite) {
        code = ${X.OK}u;
        // The centered intercept is the fitted value; uncentering it gives the raw intercept.
        centeredResidual = getRoundedDifference(response[responseOffset + index], responseAnchor, runtimeZero) - b[0];
        ${o?`let observedDifference = getRoundedDifference(response[responseOffset + index], responseAnchor, runtimeZero);
        residualCorrection = getAdditionRoundingError(response[responseOffset + index], -responseAnchor, observedDifference)
          + getAdditionRoundingError(observedDifference, -b[0], centeredResidual);`:``}
        fittedValue = responseAnchor + b[0];
        hat = inverse00;
        var intercept = vec2f(responseAnchor, b[0]);
        for (var column = 0u; column < ${p}u; column++) {
          coefficient[column + 1u] = b[column + 1u];
          intercept = subtractLocalRegressionInterceptProduct(intercept, b[column + 1u], predictors[originBase + column]);
        }
        coefficient[0] = intercept.x + intercept.y;
      }
    }
  }
  for (var column = 0u; column < ${h}u; column++) {
    coefficients[coefficientsOffset + index * ${h}u + column] = coefficient[column];
  }
  fitted[fittedOffset + ${b}u * index] = fittedValue;
  fitted[fittedOffset + ${b}u * index + 1u] = centeredResidual;
  ${o?`fitted[fittedOffset + ${b}u * index + 2u] = residualCorrection;`:``}
  hatDiagonal[hatDiagonalOffset + index] = hat;
  localStatus[localStatusOffset + index] = code;`}),s(e,{id:`${c}-publish-fit-values`,operation:Y,invocationCount:d,...i?.getGate(0),bindings:[{name:`values`,view:x,type:`f32`,access:`read`},{name:`fitted`,view:f.fitted,type:`f32`,access:`read_write`},{name:`residuals`,view:S,type:`f32`,access:`read_write`},...o?[{name:`corrections`,view:o,type:`f32`,access:`read_write`}]:[]],body:`fitted[fittedOffset + index] = values[valuesOffset + ${b}u * index];
  residuals[residualsOffset + index] = values[valuesOffset + ${b}u * index + 1u];
  ${o?`corrections[correctionsOffset + index] = values[valuesOffset + ${b}u * index + 2u];`:``}`}),...P(e,c,u,S,i)]}};function $(e,t,n,r,i){let a=n.predictorCount,o=l(e,`${t}-points`,`float32`,r*3);return{nodes:[s(e,{id:`${t}-points`,operation:Y,variant:`usable-rows`,invocationCount:r,...i?.getGate(0),bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`times`,view:n.times,type:`f32`,access:`read`},{name:`predictors`,view:n.predictors,type:`f32`,access:`read`},{name:`response`,view:n.response,type:`f32`,access:`read`},...n.mask?[{name:`mask`,view:n.mask,type:`u32`,access:`read`}]:[],{name:`points`,view:o,type:`f32`,access:`read_write`}],declarations:`${T}\n${w}`,body:`var valid = ${n.mask?`mask[maskOffset + index] != 0u`:`true`};
  let x = positions[positionsOffset + 2u * index];
  let y = positions[positionsOffset + 2u * index + 1u];
  let time = times[timesOffset + index];
  valid = valid && isFiniteBits(x) && isFiniteBits(y) && isFiniteBits(time) && isFiniteBits(response[responseOffset + index]);
  for (var column = 0u; column < ${a}u; column++) {
    valid = valid && isFiniteBits(predictors[predictorsOffset + index * ${a}u + column]);
  }
  points[pointsOffset + 3u * index] = select(getNaN(), x, valid);
  points[pointsOffset + 3u * index + 1u] = y;
  points[pointsOffset + 3u * index + 2u] = time;`})],points:o}}export{fe as a,z as c,ae as d,H as f,ie as h,$ as i,B as l,L as m,J as n,_e as o,R as p,pe as r,V as s,Q as t,U as u};