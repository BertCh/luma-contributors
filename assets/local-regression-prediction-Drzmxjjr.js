import{d as e,n as t,r as n}from"./construction-snapshot-DoJVhTks.js";import{a as r,b as i,v as a}from"./spatial-context-DmS4L1rK.js";import{a as o,i as s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as c,N as l,O as u,_ as d,j as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as h,r as g,u as _}from"./wgsl-common-BKrfDSni.js";import{T as v,a as y,d as b,n as x,r as S,w as C}from"./local-weighted-least-squares-wgsl-D6BGfOce.js";import{c as w,l as T,m as E,s as D}from"./gpu-geographically-temporally-weighted-regression-Tk-naame.js";import{a as O}from"./gwr-scalability-utils-BLP4NZ7k.js";import{n as k}from"./temporal-context-xddVhAJD.js";import{r as A}from"./analysis-validation-error-CvcPbFHS.js";import{t as j}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as M}from"./rounded-difference-wgsl-DgXXQtNj.js";import{n as N}from"./spatial-regression-solve-BI7Ti-Za.js";import{t as P}from"./gpu-geographically-weighted-regression-ATVHgUVX.js";import{n as F}from"./define-run-CmSjKmXo.js";import{a as I}from"./pointer-overlay-BrluZLp7.js";import{Zi as L}from"./entry-preview-BpX85BBF.js";var R=4096,z=65536,B=8388608,V={coordinateSpaces:[`planar`],metrics:[`native`],measure:`distance`};function H(e,n){let{kernel:r,adaptive:i,temporalContext:a}=t(n,[`kernel`,`adaptive`,`temporalContext`]);A(e,r===void 0||r===`gaussian`||r===`bisquare`,`model.kernel must be gaussian or bisquare`),A(e,i===void 0||typeof i==`boolean`,`model.adaptive must be a boolean`),A(e,typeof a==`object`&&!!a,`model.temporalContext must declare a shared float32-relative time context`);let o=t(a,[`unit`,`epoch`,`encoding`,`timeZone`,`axis`]),s=o.axis,c=s;switch(s?.kind){case`regular`:{let e=s.step;c=Object.freeze({kind:`regular`,step:typeof e==`object`&&e?t(e,[`calendarUnit`,`interval`]):e});break}case`irregular`:c=Object.freeze({kind:`irregular`})}let l=Object.freeze({...o,axis:c});return k(`${e} model.temporalContext`,l,{encodings:[`float32-relative`]}),{kernel:r,adaptive:i,temporalContext:l}}function U(e){let{trainingRowCount:t,trainingStride:n,predictorCount:r,sphereRadius:i,gaussianCutoff:a,isMultiscale:o,spatiotemporal:s,maximumNeighborCount:c}=e,l=r+1,u=s?`vec3f`:`vec2f`;return`${g}
${h}
${s?`${_}\n${E(a)}`:`${S(i)}
${y(a)}
// The common Gaussian factor at the nearest eligible row cancels from all local solves.
// Factor the squared-distance difference so nearby large distances do not cancel.
fn predictionWeight(distance: f32, bandwidth: f32, nearestDistance: f32, isBisquare: bool) -> f32 {
  if (isBisquare) { return getLocalKernelWeight(distance, bandwidth, true); }
  ${a===null?``:`if (distance > GAUSSIAN_CUTOFF * bandwidth) { return 0.0; }`}
  if (distance == nearestDistance) { return 1.0; }
  let difference = (distance - nearestDistance) / bandwidth;
  let halfSum = 0.5 * (distance / bandwidth) + 0.5 * (nearestDistance / bandwidth);
  return exp(-difference * halfSum);
}
`}
const TRAINING_ROW_COUNT = ${t}u;
const PREDICTOR_COUNT = ${r}u;
const COEFFICIENT_COUNT = ${l}u;
const TRAINING_STRIDE = ${n}u;
const MISSING_ROW = 0xffffffffu;
fn trainingBase(row: u32) -> u32 {
  return trainingOffset + row * TRAINING_STRIDE;
}
fn trainingPosition(base: u32) -> ${u} {
  return ${u}(training[base + 1u], training[base + 2u]${s?`, training[base + TRAINING_STRIDE - 1u]`:``});
}
fn trainingPredictor(base: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  return training[base + 2u + column];
}
fn queryPredictor(query: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  return queryPredictors[queryPredictorsOffset + query * PREDICTOR_COUNT + column - 1u];
}
fn queryPosition(query: u32) -> ${u} {
  return ${u}(queryPositions[queryPositionsOffset + 2u * query], queryPositions[queryPositionsOffset + 2u * query + 1u]${s?`, queryTimes[queryTimesOffset + query]`:``});
}
fn queryIsValid(query: u32, position: ${u}) -> bool {
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y)${i===null?``:` || abs(position.y) > 90.0`}${s?` || !isFiniteValue(position.z)`:``}) {
    return false;
  }
  for (var column = 1u; column < COEFFICIENT_COUNT; column++) {
    if (!isFiniteValue(queryPredictor(query, column))) { return false; }
  }
  return true;
}
${o?ne:te(r,c,s,a)}`}function W(e){return`const MAXIMUM_NEIGHBORS = ${e}u;
fn adaptiveBandwidth(origin: vec2f, selected: f32) -> f32 {
  if (selected < 2.0 || selected > f32(MAXIMUM_NEIGHBORS)) { return 0.0; }
  let count = u32(floor(selected + 0.5));
  let missingDistance = bitcast<f32>(0x7f7fffffu);
  var nearest: array<f32, MAXIMUM_NEIGHBORS>;
  for (var slot = 0u; slot < count; slot++) { nearest[slot] = missingDistance; }
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    let distance = getDistance(origin, trainingPosition(base));
    if (!isFiniteValue(distance) || !(distance < nearest[count - 1u])) { continue; }
    var slot = count - 1u;
    loop {
      if (slot == 0u || nearest[slot - 1u] <= distance) { break; }
      nearest[slot] = nearest[slot - 1u];
      slot -= 1u;
    }
    nearest[slot] = distance;
  }
  let distance = nearest[count - 1u];
  if (distance == missingDistance) { return 0.0; }
  return distance * ${b};
}`}function G(){return`const MAXIMUM_NEIGHBORS = 128u;
fn adaptiveBandwidth(origin: vec3f, selected: f32, timeScale: f32) -> GTWRDistance {
  if (selected < 1.0 || selected > f32(MAXIMUM_NEIGHBORS) || selected != round(selected)) {
    return GTWRDistance(0.0, 0i);
  }
  let count = u32(selected);
  ${w}
  var included = 0u;
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    included++;
    let distance = getGTWRDistance(origin, trainingPosition(base), timeScale);
    ${T}
  }
  if (included < count) { return GTWRDistance(0.0, 0i); }
  ${D}
}`}function ee(e){return`
fn gtwrGaussianPredictionWeight(distance: GTWRDistance, bandwidth: GTWRDistance,
  nearestDistance: GTWRDistance, runtimeZero: u32) -> f32 {
  if (distance.value == 0.0) { return 1.0; }
  let distanceParts = frexp(distance.value);
  let bandwidthParts = frexp(bandwidth.value);
  let distanceExponent = distanceParts.exp + distance.exponent;
  let bandwidthExponent = bandwidthParts.exp + bandwidth.exponent;
  ${e===null?``:`// Compare support in exponent/mantissa form without overflowing cutoff * bandwidth.
  let cutoff = getGTWRFixedBandwidth(GAUSSIAN_CUTOFF);
  let cutoffParts = frexp(cutoff.value);
  let support = frexp(cutoffParts.fract * bandwidthParts.fract);
  let supportExponent = support.exp + cutoffParts.exp + cutoff.exponent + bandwidthExponent;
  if (distanceExponent > supportExponent ||
    (distanceExponent == supportExponent && distanceParts.fract > support.fract)) { return 0.0; }`}
  // Remove the common nearest-row exponent from the weights. Factor (d² - nearest²)
  // in the distance's significand units so the subtraction and the ratios cannot overflow.
  var nearestSignificand = 0.0;
  if (nearestDistance.value > 0.0) {
    let nearestParts = frexp(nearestDistance.value);
    nearestSignificand = ldexp(nearestParts.fract,
      nearestParts.exp + nearestDistance.exponent - distanceExponent);
  }
  let difference = getRoundedDifference(distanceParts.fract, nearestSignificand, runtimeZero);
  if (!(difference > 0.0)) { return 1.0; }
  let halfSum = 0.5 * distanceParts.fract + 0.5 * nearestSignificand;
  let magnitude = frexp(difference * halfSum / (bandwidthParts.fract * bandwidthParts.fract));
  let power = magnitude.exp + 2i * (distanceExponent - bandwidthExponent);
  if (power > 8i) { return 0.0; }
  if (power < -126i) { return 1.0; }
  return exp(-ldexp(magnitude.fract, power));
}`}function te(e,t,n,r){let i=n?`origin: vec3f, timeScale: f32`:`origin: vec2f`,a=n?`getGTWRDistance(origin, trainingPosition(base), timeScale)`:`getDistance(origin, trainingPosition(base))`,o=n&&n.kernel!==`bisquare`,s=n?o?`gtwrGaussianPredictionWeight(distance, bandwidth, nearestDistance, runtimeZero)`:`getGTWRKernelWeight(distance, bandwidth, true)`:`predictionWeight(distance, bandwidth, nearestDistance, kernel == 1.0)`,c=n?``:`if (!isFiniteValue(distance)) { continue; }`,l=n?`getRoundedDifference(training[base + responseIndex], anchorResponse, runtimeZero)`:`(training[base + responseIndex] - anchorResponse)`;return`${N(e)}
${x(e)}
${n?`${j}\n${M}`:``}
${o?ee(r):``}
${n?n.adaptive?G():``:W(t)}
// Anchor the centered design at the closest eligible row.
fn closestTrainingRow(${i}) -> u32 {
  var nearestRow = MISSING_ROW;
  var nearestDistance = ${n?`GTWRDistance(3.402823466e+38, GTWR_EXTENDED_DISTANCE_EXPONENT)`:`bitcast<f32>(0x7f7fffffu)`};
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    let distance = ${a};
    if (${n?`gtwrDistanceLess(distance, nearestDistance)`:`isFiniteValue(distance) && (nearestRow == MISSING_ROW || distance < nearestDistance)`}) {
      nearestRow = row;
      nearestDistance = distance;
    }
  }
  return nearestRow;
}

fn predict(query: u32, origin: ${n?`vec3f`:`vec2f`}) -> f32 {
  ${n?`let selected = parameters[parametersOffset];
  let timeScale = parameters[parametersOffset + 1u];
  if (!isFiniteBits(selected) || !isFiniteBits(timeScale) || bitcast<u32>(timeScale) > 0x80000000u) {
    return getNaN();
  }
  let bandwidth = ${n.adaptive?`adaptiveBandwidth(origin, selected, timeScale)`:`getGTWRFixedBandwidth(selected)`};
  if (!isValidGTWRBandwidth(bandwidth)) { return getNaN(); }`:`
  let selected = bandwidths[bandwidthsOffset + 1u];
  let kernel = parameters[parametersOffset];
  let bandwidthMode = parameters[parametersOffset + 1u];
  if (!(selected > 0.0) || !isFiniteValue(selected) || !isFiniteValue(kernel) || !isFiniteValue(bandwidthMode) ||
      (kernel != 0.0 && kernel != 1.0) || (bandwidthMode != 0.0 && bandwidthMode != 1.0)) {
    return getNaN();
  }
  var bandwidth = selected;
  if (bandwidthMode == 1.0) { bandwidth = adaptiveBandwidth(origin, selected); }
  if (!(bandwidth > 0.0) || !isFiniteValue(bandwidth)) { return getNaN(); }`}
  let nearest = closestTrainingRow(${n?`origin, timeScale`:`origin`});
  if (nearest == MISSING_ROW) { return getNaN(); }
  let anchor = trainingBase(nearest);
  ${n?`// A valid bandwidth request is positive. Its runtime sign bit pins rounded differences.
  let runtimeZero = bitcast<u32>(selected) & 0x80000000u;
  ${o?`let nearestDistance = getGTWRDistance(origin, trainingPosition(anchor), timeScale);`:``}`:`let nearestDistance = getDistance(origin, trainingPosition(anchor));`}
  let responseIndex = 3u + PREDICTOR_COUNT;
  ${n?`// Keep small response endpoints when the closest row happens to have a large response.
  var responseMinimum = bitcast<f32>(0x7f7fffffu);
  var responseMaximum = -responseMinimum;
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    let distance = ${a};
    if (!(${s} > 0.0)) { continue; }
    let observed = training[base + responseIndex];
    responseMinimum = min(responseMinimum, observed);
    responseMaximum = max(responseMaximum, observed);
  }
  if (responseMinimum > responseMaximum) { return getNaN(); }
  let closeResponses = (responseMinimum > 0.0 && responseMinimum >= responseMaximum * 0.5)
    || (responseMaximum < 0.0 && responseMinimum * 0.5 >= responseMaximum);
  let anchorResponse = select(max(responseMinimum, min(0.0, responseMaximum)),
    responseMinimum * 0.5 + responseMaximum * 0.5, closeResponses);`:`let anchorResponse = training[anchor + responseIndex];`}
  var predictorMean: array<f32, PREDICTOR_COUNT>;
  var responseMean = 0.0;
  var weightSum = 0.0;
  var sampleCount = 0u;
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    let distance = ${a};
    ${c}
    let weight = ${s};
    if (!(weight > 0.0)) { continue; }
    weightSum += weight;
    sampleCount += 1u;
    responseMean += weight * ${l};
    for (var column = 0u; column < PREDICTOR_COUNT; column++) {
      predictorMean[column] += weight * (training[base + 3u + column] - training[anchor + 3u + column]);
    }
  }
  if (sampleCount < COEFFICIENT_COUNT || !(weightSum > 0.0)) { return getNaN(); }
  responseMean /= weightSum;
  for (var column = 0u; column < PREDICTOR_COUNT; column++) { predictorMean[column] /= weightSum; }
  var matrix: array<f32, ${e*e}>;
  var rightHandSide: array<f32, PREDICTOR_COUNT>;
  var design: array<f32, PREDICTOR_COUNT>;
  ${n?`var matrixCompensation: array<f32, ${e*e}>;`:``}
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    if (training[base] == 0.0) { continue; }
    let distance = ${a};
    ${c}
    let weight = ${s};
    if (!(weight > 0.0)) { continue; }
    let response = ${l} - responseMean;
    for (var column = 0u; column < PREDICTOR_COUNT; column++) {
      design[column] = (training[base + 3u + column] - training[anchor + 3u + column]) - predictorMean[column];
    }
    for (var first = 0u; first < PREDICTOR_COUNT; first++) {
      let weighted = weight * design[first];
      rightHandSide[first] += weighted * response;
      for (var second = 0u; second <= first; second++) {
        ${n?`let entry = first * PREDICTOR_COUNT + second;
        let term = weighted * design[second];
        let next = matrix[entry] + term;
        matrixCompensation[entry] += getAdditionRoundingError(matrix[entry], term, next);
        matrix[entry] = next;`:`matrix[first * PREDICTOR_COUNT + second] += weighted * design[second];`}
      }
    }
  }
  ${n?`// Restore rounding losses before equilibration so a false pivot cannot come from the
  // accumulated rounding bias of up to 4096 float32 products.
  for (var entry = 0u; entry < ${e*e}u; entry++) {
    matrix[entry] += matrixCompensation[entry];
  }`:``}
  var scale: array<f32, PREDICTOR_COUNT>;
  if (!factorEquilibrated_${e}(&matrix, &scale)) { return getNaN(); }
  solveEquilibrated_${e}(&matrix, &scale, &rightHandSide);
  var prediction = ${n?`0.0`:`responseMean`};
  for (var column = 0u; column < PREDICTOR_COUNT; column++) {
    prediction += ((queryPredictor(query, column + 1u) - training[anchor + 3u + column]) - predictorMean[column]) * rightHandSide[column];
  }
  return anchorResponse + ${n?`getRoundedDifference(responseMean, -prediction, runtimeZero)`:`prediction`};
}`}var ne=`
fn predict(query: u32, origin: vec2f) -> f32 {
  var nearestDistance: array<f32, COEFFICIENT_COUNT>;
  var numerator: array<f32, COEFFICIENT_COUNT>;
  var denominator: array<f32, COEFFICIENT_COUNT>;
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    let bandwidth = bandwidths[bandwidthsOffset + column];
    if (!(bandwidth > 0.0) || !isFiniteValue(bandwidth)) { return getNaN(); }
    nearestDistance[column] = bitcast<f32>(0x7f7fffffu);
  }
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    let rowCode = training[base];
    if (rowCode == 1.0) { continue; }
    if (rowCode != 0.0 && rowCode != 3.0) { return getNaN(); }
    let distance = getDistance(origin, trainingPosition(base));
    if (!isFiniteValue(distance)) { continue; }
    for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
      // A zero design value contributes to neither moment and cannot anchor this component.
      if (trainingPredictor(base, column) != 0.0) {
        nearestDistance[column] = min(nearestDistance[column], distance);
      }
    }
  }
  for (var row = 0u; row < TRAINING_ROW_COUNT; row++) {
    let base = trainingBase(row);
    let rowCode = training[base];
    if (rowCode == 1.0) { continue; } // Excluded training row.
    let distance = getDistance(origin, trainingPosition(base));
    if (!isFiniteValue(distance)) { continue; }
    for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
      let bandwidth = bandwidths[bandwidthsOffset + column];
      let value = trainingPredictor(base, column);
      if (value == 0.0) { continue; }
      let weight = predictionWeight(distance, bandwidth, nearestDistance[column], IS_BISQUARE);
      if (!(weight > 0.0)) { continue; }
      let partialResponse = training[base + 3u + PREDICTOR_COUNT + column];
      numerator[column] += weight * value * partialResponse;
      denominator[column] += weight * value * value;
    }
  }
  var prediction = 0.0;
  for (var column = 0u; column < COEFFICIENT_COUNT; column++) {
    if (!(denominator[column] > 0.0) || !isFiniteValue(denominator[column])) { return getNaN(); }
    prediction += queryPredictor(query, column) * (numerator[column] / denominator[column]);
  }
  return prediction;
}
`,K=`GPULocalRegressionPrediction`,re=class{id;props;sphereRadius;trainingStride;constructor(e){let o=t(e,[`id`,`positions`,`predictors`,`predictorCount`,`queryPositions`,`queryPredictors`,`spatialContext`,`gaussianCutoff`,`model`,`output`]);this.id=o.id??`local-regression-prediction`;let c=this.id,m={id:c,contributor:K},h=o.model;A(c,h!=null,`model must supply a gwr, mgwr or gtwr descriptor`);let g=h.kind;A(c,g===`gwr`||g===`mgwr`||g===`gtwr`,`model.kind must be gwr, mgwr or gtwr`);let _=Object.freeze(g===`gwr`?{...t(h,[`response`,`mask`,`parameters`,`selectedBandwidth`,`maximumNeighborCount`]),kind:g}:g===`gtwr`?{...t(h,[`response`,`mask`,`times`,`queryTimes`,`parameters`]),...H(c,h),kind:g}:{...t(h,[`kernel`,`selectedBandwidths`,`partialResponses`,`codes`]),kind:g});A(c,!!o.output,`output must supply predictions and validity views`);let v=t(o.output,[`predictions`,`validity`,`status`]),y=i(c,o.spatialContext,g===`gtwr`?V:{...r,measure:`distance`});this.sphereRadius=y.metric===`great-circle`?a(y):null,this.sphereRadius!==null&&O(c,`spatialContext.sphereRadius`,this.sphereRadius);let b=Object.freeze({...o,spatialContext:y,model:_,output:Object.freeze({...v,status:v.status&&n(c,v.status,[`approximation`,`iterationLimitReached`])})});this.props=b;let x=b.predictorCount;d(c,`predictorCount`,x,1,_.kind===`gwr`||_.kind===`gtwr`?11:24),b.gaussianCutoff!==void 0&&O(c,`gaussianCutoff`,b.gaussianCutoff),f(b.positions,[`float32x2`],m,`positions`),f(b.queryPositions,[`float32x2`],m,`queryPositions`);let S=b.positions.length,C=b.queryPositions.length;d(c,`positions.length`,S,1,R),d(c,`queryPositions.length`,C,1,z),u(c,`positions.length * queryPositions.length`,S*C,B);let w=x+1;for(let[e,t,n]of[[`predictors`,b.predictors,S*x],[`queryPredictors`,b.queryPredictors,C*x],[`output.predictions`,v.predictions,C]])f(t,[`float32`],m,e),l(c,e,t,n);f(v.validity,[`uint32`],m,`output.validity`),l(c,`output.validity`,v.validity,C);for(let[e,t]of Object.entries(b.output.status??{})){if(!t)continue;let n=`output.status.${e}`;f(t,[`uint32`],m,n),l(c,n,t,1)}_.kind===`mgwr`?(A(c,_.kernel===void 0||_.kernel===`gaussian`||_.kernel===`bisquare`,`model.kernel must be gaussian or bisquare`),f(_.selectedBandwidths,[`float32`],m,`model.selectedBandwidths`),l(c,`model.selectedBandwidths`,_.selectedBandwidths,w),f(_.partialResponses,[`float32`],m,`model.partialResponses`),l(c,`model.partialResponses`,_.partialResponses,S*w),f(_.codes,[`uint32`],m,`model.codes`),l(c,`model.codes`,_.codes,S)):(f(_.response,[`float32`],m,`model.response`),l(c,`model.response`,_.response,S),_.mask!==void 0&&(f(_.mask,[`uint32`],m,`model.mask`),l(c,`model.mask`,_.mask,S)),f(_.parameters,[`float32`],m,`model.parameters`),d(c,`model.parameters.length`,_.parameters.length,_.kind===`gtwr`?2:4),_.kind===`gtwr`?(f(_.times,[`float32`],m,`model.times`),l(c,`model.times`,_.times,S),f(_.queryTimes,[`float32`],m,`model.queryTimes`),l(c,`model.queryTimes`,_.queryTimes,C)):(f(_.selectedBandwidth,[`float32`],m,`model.selectedBandwidth`),d(c,`model.selectedBandwidth.length`,_.selectedBandwidth.length,2),d(c,`model.maximumNeighborCount`,_.maximumNeighborCount??128,1,128)));let T=_.kind===`mgwr`?w:_.kind===`gtwr`?2:1;this.trainingStride=3+x+T;let E=X(b.output);p(c,E,Y(b)),s(c,E,{separateDispatches:!0}),s(c,{"output.predictions":v.predictions,"output.validity":v.validity}),s(c,{"output.status.approximation":b.output.status?.approximation,"output.status.iterationLimitReached":b.output.status?.iterationLimitReached})}getCommandNodes(t){let{id:n,props:r,trainingStride:i,sphereRadius:a}=this,{model:s,predictorCount:l,output:u}=r,d=Y(r);o(t,n,{...d,...X(u)});let f=r.positions.length,p=f*i;c(t.device,n,`packed training rows`,p*4,`reduce positions.length or predictorCount`);let g=e(t,`${n}-training`,`float32`,p),_=s.kind===`mgwr`,v=s.kind===`gtwr`,y=[m(t,{id:`${n}-prepare`,operation:K,variant:s.kind+`-prepare`,invocationCount:f,bindings:[q(`positions`,r.positions),q(`predictors`,r.predictors),q(`responses`,_?s.partialResponses:s.response),...v?[q(`times`,s.times)]:[],..._?[q(`codes`,s.codes,`u32`)]:s.mask?[q(`mask`,s.mask,`u32`)]:[],J(`training`,g)],declarations:h,body:`let base = trainingOffset + index * ${i}u;
let positionX = positions[positionsOffset + 2u * index];
let positionY = positions[positionsOffset + 2u * index + 1u];
var finiteRow = isFiniteValue(positionX) && isFiniteValue(positionY)${a===null?``:` && abs(positionY) <= 90.0`};
training[base + 1u] = positionX;
training[base + 2u] = positionY;
for (var column = 0u; column < ${l}u; column++) {
  let value = predictors[predictorsOffset + index * ${l}u + column];
  finiteRow = finiteRow && isFiniteValue(value);
  training[base + 3u + column] = value;
}
for (var column = 0u; column < ${_?l+1:1}u; column++) {
  let value = responses[responsesOffset + index * ${_?l+1:1}u + column];
  finiteRow = finiteRow && isFiniteValue(value);
  training[base + ${3+l}u + column] = value;
}
${v?`let time = times[timesOffset + index];
finiteRow = finiteRow && isFiniteValue(time);
training[base + ${i-1}u] = time;`:``}
${_?`let code = codes[codesOffset + index];
training[base] = f32(select(4u, code, code == 1u || ((code == 0u || code == 3u) && finiteRow)));`:`training[base] = select(0.0, 1.0, finiteRow${s.mask?` && mask[maskOffset + index] != 0u`:``});`}`}),m(t,{id:`${n}-predict`,operation:K,variant:s.kind,invocationCount:r.queryPositions.length,bindings:[q(`training`,g),q(`queryPositions`,r.queryPositions),q(`queryPredictors`,r.queryPredictors),...v?[q(`queryTimes`,s.queryTimes)]:[q(`bandwidths`,_?s.selectedBandwidths:s.selectedBandwidth)],..._?[]:[q(`parameters`,s.parameters)],J(`predictions`,u.predictions),J(`validity`,u.validity,`u32`)],declarations:`${U({trainingRowCount:f,trainingStride:i,predictorCount:l,sphereRadius:a,gaussianCutoff:r.gaussianCutoff??null,isMultiscale:_,spatiotemporal:v?s:void 0,maximumNeighborCount:s.kind===`gwr`?s.maximumNeighborCount??128:1})}\n${_?`const IS_BISQUARE = ${s.kernel===`bisquare`};`:``}`,body:`let origin = queryPosition(index);
var prediction = getNaN();
if (queryIsValid(index, origin)) { prediction = predict(index, origin); }
let valid = isFiniteValue(prediction);
predictions[predictionsOffset + index] = select(getNaN(), prediction, valid);
validity[validityOffset + index] = select(0u, 1u, valid);`})],{approximation:b,iterationLimitReached:x}=u.status??{};if(b||x){let e=r.gaussianCutoff!==void 0;y.push(m(t,{id:`${n}-status`,operation:K,variant:s.kind+`-status`,invocationCount:1,bindings:[...b?[J(`approximation`,b,`u32`)]:[],...x?[J(`iterationLimitReached`,x,`u32`)]:[],...b&&e&&s.kind===`gwr`?[q(`parameters`,s.parameters)]:[],...x&&_?[q(`codes`,s.codes,`u32`)]:[]],body:`${b?`approximation[approximationOffset] = ${e?s.kind===`gwr`?`select(0u, 1u, parameters[parametersOffset] == 0.0)`:s.kernel===`bisquare`?`0u`:`1u`:`0u`};`:``}
${x?`var exhausted = 0u;
${_?`for (var row = 0u; row < ${f}u; row++) {
  if (codes[codesOffset + row] == 3u) { exhausted = 1u; break; }
}`:``}
iterationLimitReached[iterationLimitReachedOffset] = exhausted;`:``}`}))}return y}};function q(e,t,n=`f32`){return{name:e,view:t,type:n,access:`read`}}function J(e,t,n=`f32`){return{name:e,view:t,type:n,access:`read_write`}}function Y({positions:e,predictors:t,queryPositions:n,queryPredictors:r,model:i}){return{positions:e,predictors:t,queryPositions:n,queryPredictors:r,...i.kind===`mgwr`?{"model.partialResponses":i.partialResponses,"model.selectedBandwidths":i.selectedBandwidths,"model.codes":i.codes}:{"model.response":i.response,"model.mask":i.mask,"model.parameters":i.parameters,...i.kind===`gtwr`?{"model.times":i.times,"model.queryTimes":i.queryTimes}:{"model.selectedBandwidth":i.selectedBandwidth}}}}function X({predictions:e,validity:t,status:n}){return{"output.predictions":e,"output.validity":t,"output.status.approximation":n?.approximation,"output.status.iterationLimitReached":n?.iterationLimitReached}}var Z=36,Q=24,$=63,ie=F({parameters:L,caption:`Local predictions on a new grid from 63 synthetic observations.`,createInputs({world:e}){let t=new Float32Array(126),n=new Float32Array(t.length),r=new Float32Array($),i=new Float32Array($);for(let a=0;a<$;a++){let o=.08+a%9*.105,s=.08+.14*Math.floor(a/9);t.set([o,s],a*2),n.set([o*e.width,s],a*2),r[a]=Math.sin(11*o+3*s)+Math.cos(8*s),i[a]=(2.4*o-1.2)*r[a]+.8*Math.sin(6*s+3*o)}let a=new Float32Array(1728),o=new Float32Array(864);for(let e=0;e<o.length;e++){let t=(e%Z+.5)/Z,n=1-(Math.floor(e/Z)+.5)/Q;a.set([t,n],e*2),o[e]=Math.sin(11*t+3*n)+Math.cos(8*n)}return{positions:t,displayPositions:n,predictors:r,response:i,queries:a,queryPredictors:o}},build(e,t){let n=e.upload(`training-positions`,`float32x2`,t.positions).view,r=e.upload(`training-predictors`,`float32`,t.predictors).view,i=e.upload(`training-response`,`float32`,t.response),a=e.allocate(`parameters`,`float32`,C(1)),o=e.allocate(`selected-bandwidth`,`float32`,2).view;e.graph.add(new P({positions:n,predictors:r,predictorCount:1,response:i.view,parameters:a.view,maximumBandwidthCount:1,refinement:!1,indexGridSize:!1,gaussianMode:`exact`,output:{coefficients:e.allocate(`training-coefficients`,`float32`,126).view,selectedBandwidth:o}}));let s=e.allocate(`predictions`,`float32`,864);return e.graph.add(new re({positions:n,predictors:r,predictorCount:1,queryPositions:e.upload(`query-positions`,`float32x2`,t.queries).view,queryPredictors:e.upload(`query-predictors`,`float32`,t.queryPredictors).view,model:{kind:`gwr`,response:i.view,parameters:a.view,selectedBandwidth:o},output:{predictions:s.view,validity:e.allocate(`validity`,`uint32`,864).view}})),{outputs:{predictions:s,response:i,observations:e.upload(`observations`,`float32x2`,t.displayPositions)},update:e=>a.write(v({bandwidths:[e.bandwidths],kernel:e.kernel===0?`gaussian`:`bisquare`},1))}},interaction:I(L,{kind:`reach`,hint:`change bandwidth`,x:`bandwidths`,decorate:(e,t,{world:n})=>({glyphs:[{shape:`line`,from:[n.width*.5,.16],to:[n.width*.5,.16+e.bandwidths],dashed:!0}]})}),draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.observations,values:e.response,ramp:`diverging`,range:[-1.8,1.8],radius:2.5},{layer:`raster`,values:e.predictions,columns:Z,rows:Q,ramp:`diverging`,range:[-1.8,1.8],smoothing:!0,alpha:.78}]});export{ie as default};