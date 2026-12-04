import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,n,r}from"./trajectory-binding-validation-wnXxmVgH.js";import{d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{s as o,u as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as c}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as l}from"./multiplication-rounding-error-wgsl-P721A62W.js";import{r as u}from"./wgsl-common-BKrfDSni.js";import{t as d}from"./time-words-C7J95AWO.js";import{a as f,n as p,o as m,s as h}from"./trajectory-common-pdQAJP1C.js";import{b as g,s as _}from"./spatial-context-DmS4L1rK.js";import{D as v,N as y,j as b,w as x}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as S}from"./define-run-CmSjKmXo.js";import{a as C}from"./pointer-overlay-BrluZLp7.js";import{t as w}from"./fleet-Cm7PfbI5.js";import{xa as T}from"./entry-preview-BpX85BBF.js";var E=`${c}
${l}
struct KalmanPosition { high: vec2<f32>, low: vec2<f32> }
fn kalmanAdditionError(first: vec2<f32>, second: vec2<f32>, sum: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(getAdditionRoundingError(first.x, second.x, sum.x), getAdditionRoundingError(first.y, second.y, sum.y));
}
fn kalmanPositionNormalize(high: vec2<f32>, low: vec2<f32>) -> KalmanPosition {
  let sum = high + low;
  return KalmanPosition(sum, kalmanAdditionError(high, low, sum));
}
fn kalmanPositionAdd(first: KalmanPosition, second: KalmanPosition) -> KalmanPosition {
  let high = first.high + second.high;
  let low = (first.low + second.low) + kalmanAdditionError(first.high, second.high, high);
  return kalmanPositionNormalize(high, low);
}
fn kalmanPositionSubtract(first: KalmanPosition, second: KalmanPosition) -> KalmanPosition {
  return kalmanPositionAdd(first, KalmanPosition(-second.high, -second.low));
}
fn kalmanPositionProduct(first: vec2<f32>, second: vec2<f32>) -> KalmanPosition {
  let high = first * second;
  return KalmanPosition(high, vec2<f32>(getMultiplicationRoundingError(first.x, second.x, high.x), getMultiplicationRoundingError(first.y, second.y, high.y)));
}
fn kalmanPositionScale(position: KalmanPosition, scale: vec2<f32>) -> KalmanPosition {
  return kalmanPositionAdd(kalmanPositionProduct(position.high, scale), kalmanPositionProduct(position.low, scale));
}
fn kalmanPositionMultiply(matrix: mat2x2<f32>, position: KalmanPosition) -> KalmanPosition {
  return kalmanPositionAdd(kalmanPositionScale(KalmanPosition(vec2<f32>(position.high.x), vec2<f32>(position.low.x)), matrix[0]), kalmanPositionScale(KalmanPosition(vec2<f32>(position.high.y), vec2<f32>(position.low.y)), matrix[1]));
}
fn kalmanPositionAdvance(position: KalmanPosition, velocity: vec2<f32>, delta: f32) -> KalmanPosition {
  return kalmanPositionAdd(position, kalmanPositionProduct(velocity, vec2<f32>(delta)));
}
fn kalmanPositionValue(position: KalmanPosition) -> vec2<f32> { return position.high + position.low; }
`;function D(e,t,n){let r=n.covarianceMode===`full`?10:4,a=i(e,`${t}-local-metadata`,`float32`,r+4*Math.max(n.positions.length,1));return{parameters:a,origins:e.createDataView(a.buffer,{format:`float32x4`,byteOffset:r*4,length:n.positions.length}),initialize:o(e,{id:`${t}-initialize-local-metadata`,operation:`GPUTrajectoryKalman`,variant:`initialize-local-metadata`,invocationCount:a.length,bindings:[{name:`inputParameters`,view:n.parameters,type:`f32`,access:`read`},{name:`metadata`,view:a,type:`f32`,access:`read_write`}],body:`var value = 0.0;
if (index < ${r}u) { value = inputParameters[inputParametersOffset + index]; }
metadata[metadataOffset + index] = value;`}),originSource:`fn rowOrigin(row: u32) -> vec2<f32> { let base = parametersOffset + ${r}u + 4u * row; return vec2<f32>(parameters[base], parameters[base + 1u]); }
fn rowSmoothedOrigin(row: u32) -> vec2<f32> { let base = parametersOffset + ${r}u + 4u * row + 2u; return vec2<f32>(parameters[base], parameters[base + 1u]); }
fn storeSmoothedOrigin(row: u32, origin: vec2<f32>) { let base = parametersOffset + ${r}u + 4u * row + 2u; parameters[base] = origin.x; parameters[base + 1u] = origin.y; }`}}function O(e,t,n,r){let i=!!n.output.smoothedState;return o(e,{id:`${t}-publish-absolute`,operation:`GPUTrajectoryKalman`,variant:`publish-absolute`,invocationCount:n.positions.length,bindings:[{name:`origins`,view:r,type:`f32`,access:`read`},{name:`state`,view:n.output.filteredState,type:`f32`,access:`read_write`},...n.output.smoothedState?[{name:`smoothedState`,view:n.output.smoothedState,type:`f32`,access:`read_write`}]:[]],body:`let origin = vec2<f32>(origins[originsOffset + 4u * index], origins[originsOffset + 4u * index + 1u]);
state[stateOffset + 4u * index] += origin.x;
state[stateOffset + 4u * index + 1u] += origin.y;
${i?`smoothedState[smoothedStateOffset + 4u * index] += origins[originsOffset + 4u * index + 2u];
smoothedState[smoothedStateOffset + 4u * index + 1u] += origins[originsOffset + 4u * index + 3u];`:``}`})}function k(e){let t=e.timeUnitsPerSecond??1,n=t===1?`elapsed`:`elapsed / ${s(t)}`;return e.timestamps.format===`uint32x2`?{bindingType:`u32`,source:`${d}
fn getTimeWords(row: u32) -> vec2<u32> { return vec2<u32>(times[timesOffset + 2u * row], times[timesOffset + 2u * row + 1u]); }
fn isRowTimeFinite(row: u32) -> bool { _ = row; return true; }
fn rowElapsed(row: u32, previous: u32) -> f32 { return timeWordsDifferenceToF32(getTimeWords(row), getTimeWords(previous)); }`,deltaExpression:n}:{bindingType:`f32`,source:`fn isRowTimeFinite(row: u32) -> bool { return finite(times[timesOffset + row]); }
fn rowElapsed(row: u32, previous: u32) -> f32 { return times[timesOffset + row] - times[timesOffset + previous]; }`,deltaExpression:n}}function A(e,t,n,r){let{origins:i}=r,a=`${u}
${E}
const IDENTITY = mat4x4<f32>(vec4<f32>(1.0,0.0,0.0,0.0),vec4<f32>(0.0,1.0,0.0,0.0),vec4<f32>(0.0,0.0,1.0,0.0),vec4<f32>(0.0,0.0,0.0,1.0));
const OBSERVATION = mat4x2<f32>(vec2<f32>(1.0,0.0),vec2<f32>(0.0,1.0),vec2<f32>(0.0),vec2<f32>(0.0));
fn finite(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }
fn transition(delta: f32) -> mat4x4<f32> { var result = IDENTITY; result[2][0] = delta; result[3][1] = delta; return result; }
fn covariance2(offset: u32) -> mat2x2<f32> { return mat2x2<f32>(parameters[parametersOffset + offset],parameters[parametersOffset + offset + 1u],parameters[parametersOffset + offset + 1u],parameters[parametersOffset + offset + 2u]); }
fn processCovariance(delta: f32) -> mat4x4<f32> {
  let noise = covariance2(0u); let first = delta * delta * delta / 3.0; let second = delta * delta / 2.0;
  return mat4x4<f32>(vec4<f32>(noise[0] * first, noise[0] * second),vec4<f32>(noise[1] * first, noise[1] * second),vec4<f32>(noise[0] * second, noise[0] * delta),vec4<f32>(noise[1] * second, noise[1] * delta));
}
fn symmetric(value: mat4x4<f32>) -> mat4x4<f32> { return (value + transpose(value)) * 0.5; }
fn covarianceScale(value: mat2x2<f32>) -> f32 { return max(max(abs(value[0][0]), abs(value[0][1])), max(abs(value[1][0]), abs(value[1][1]))); }
fn normalizedCovariance(value: mat2x2<f32>, scale: f32) -> mat2x2<f32> { return mat2x2<f32>(value[0] / scale, value[1] / scale); }
fn validCovariance(value: mat2x2<f32>, positive: bool) -> bool {
  if (!finite(value[0][0]) || !finite(value[0][1]) || !finite(value[1][1]) || value[0][0] < 0.0 || value[1][1] < 0.0) { return false; }
  let scale = covarianceScale(value); if (scale == 0.0) { return !positive; }
  let normalized = normalizedCovariance(value, scale);
  let determinant = normalized[0][0] * normalized[1][1] - normalized[0][1] * normalized[1][0];
  return select(determinant >= 0.0, determinant > 0.0, positive);
}
fn inverse2(value: mat2x2<f32>) -> mat2x2<f32> {
  let scale = covarianceScale(value); let normalized = normalizedCovariance(value, scale);
  let determinant = normalized[0][0] * normalized[1][1] - normalized[0][1] * normalized[1][0];
  return mat2x2<f32>(normalized[1][1],-normalized[0][1],-normalized[1][0],normalized[0][0]) * (1.0 / determinant) * (1.0 / scale);
}
struct InverseResult { value: mat4x4<f32>, valid: bool }
fn inverse4(value: mat4x4<f32>) -> InverseResult {
  var left = transpose(value); var right = IDENTITY;
  for (var column = 0u; column < 4u; column++) {
    var pivot = column;
    for (var row = column + 1u; row < 4u; row++) { if (abs(left[row][column]) > abs(left[pivot][column])) { pivot = row; } }
    let divisor = left[pivot][column]; if (!finite(divisor) || divisor == 0.0) { return InverseResult(IDENTITY, false); }
    let temporaryLeft = left[column]; left[column] = left[pivot]; left[pivot] = temporaryLeft;
    let temporaryRight = right[column]; right[column] = right[pivot]; right[pivot] = temporaryRight;
    left[column] *= 1.0 / divisor; right[column] *= 1.0 / divisor;
    for (var row = 0u; row < 4u; row++) { if (row != column) { let factor = left[row][column]; left[row] -= left[column] * factor; right[row] -= right[column] * factor; } }
  }
  return InverseResult(transpose(right), true);
}`,s=(e,t,n)=>{let r=t?`mat4x4<f32>`:`vec4<f32>`,i=t?16:4,a=e[0].toUpperCase()+e.slice(1);return`fn load${a}(row: u32) -> ${r} { let base = ${e}Offset + row * ${i}u; return ${r}(${Array.from({length:i},(t,n)=>`${e}[base + ${n}u]`).join(`,`)}); }
${n?`fn store${a}(row: u32, value: ${r}) { let base = ${e}Offset + row * ${i}u; ${Array.from({length:i},(n,r)=>`${e}[base + ${r}u] = value[${t?`${Math.floor(r/4)}][${r%4}`:r}];`).join(` `)} }`:``}`},c=k(n),l=c.bindingType===`u32`?`-words`:``,d=[o(e,{id:`${t}-filter`,operation:`GPUTrajectoryKalman`,variant:`full-covariance-filter${l}`,invocationCount:n.trackOffsets.length-1,workgroupSize:32,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`origins`,view:i,type:`f32`,access:`read_write`},{name:`times`,view:n.timestamps,type:c.bindingType,access:`read`},{name:`offsets`,view:n.trackOffsets,type:`u32`,access:`read`},{name:`parameters`,view:n.parameters,type:`f32`,access:`read`},{name:`state`,view:n.output.filteredState,type:`f32`,access:`read_write`},{name:`covariance`,view:n.output.filteredCovariance,type:`f32`,access:`read_write`},{name:`status`,view:n.output.status,type:`u32`,access:`read_write`}],declarations:a+c.source+s(`state`,!1,!0)+s(`covariance`,!0,!0),body:`let start = min(offsets[offsetsOffset + index], ${n.positions.length}u); let end = min(offsets[offsetsOffset + index + 1u], ${n.positions.length}u);
let noise = covariance2(0u); let measurement = covariance2(3u); let initialVelocity = covariance2(6u); let maximumGap = ${p(`parameters[parametersOffset + 9u]`)};
let validParameters = validCovariance(noise, false) && validCovariance(measurement, true) && validCovariance(initialVelocity, false) && maximumGap > 0.0;
var initialized = false; var estimate = vec4<f32>(0.0); var origin = vec2<f32>(0.0); var uncertainty = IDENTITY; var previousRow = start;
for (var row = start; row < end; row++) {
  origins[originsOffset + 4u * row] = 0.0; origins[originsOffset + 4u * row + 1u] = 0.0;
  let missing = getNaN(); storeState(row, vec4<f32>(missing)); storeCovariance(row, mat4x4<f32>(vec4<f32>(missing),vec4<f32>(missing),vec4<f32>(missing),vec4<f32>(missing)));
  let elapsed = rowElapsed(row, previousRow); let delta = ${c.deltaExpression}; let position = vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]); let measured = finite(position.x) && finite(position.y);
  if (!validParameters || !isRowTimeFinite(row) || (initialized && elapsed < 0.0)) { status[statusOffset + row] = 4u; initialized = false; continue; }
  if (initialized && elapsed > maximumGap) { initialized = false; }
  var flags = 0u;
  if (!initialized) {
    if (!measured) { status[statusOffset + row] = 6u; continue; }
    origin = position; estimate = vec4<f32>(0.0);
    uncertainty = mat4x4<f32>(vec4<f32>(measurement[0],0.0,0.0),vec4<f32>(measurement[1],0.0,0.0),vec4<f32>(0.0,0.0,initialVelocity[0]),vec4<f32>(0.0,0.0,initialVelocity[1]));
    initialized = true; flags = 1u;
  } else {
    let prediction = transition(delta);
    let predictedPosition = kalmanPositionAdvance(KalmanPosition(origin, estimate.xy), estimate.zw, delta);
    origin = predictedPosition.high; estimate = vec4<f32>(predictedPosition.low, estimate.zw);
    uncertainty = prediction * uncertainty * transpose(prediction) + processCovariance(delta);
    if (measured) {
      let innovation = OBSERVATION * uncertainty * transpose(OBSERVATION) + measurement;
      if (!validCovariance(innovation, true)) { status[statusOffset + row] = 4u; initialized = false; continue; }
      let gain = uncertainty * transpose(OBSERVATION) * inverse2(innovation);
      let residual = kalmanPositionSubtract(KalmanPosition(position, vec2<f32>(0.0)), KalmanPosition(origin, estimate.xy));
      let updatedPosition = kalmanPositionAdd(KalmanPosition(origin, estimate.xy), kalmanPositionMultiply(mat2x2<f32>(gain[0].xy, gain[1].xy), residual));
      estimate = vec4<f32>(updatedPosition.low, estimate.zw + kalmanPositionValue(kalmanPositionMultiply(mat2x2<f32>(gain[0].zw, gain[1].zw), residual)));
      origin = updatedPosition.high;
      let correction = IDENTITY - gain * OBSERVATION;
      uncertainty = symmetric(correction * uncertainty * transpose(correction) + gain * measurement * transpose(gain));
    } else { flags = 2u; }
  }
  var valid = finite(estimate.x + origin.x) && finite(estimate.y + origin.y);
  for (var component = 0u; component < 4u; component++) { valid = valid && finite(estimate[component]); for (var column = 0u; column < 4u; column++) { valid = valid && finite(uncertainty[column][component]); } }
  if (!valid) { status[statusOffset + row] = 4u; initialized = false; continue; }
  previousRow = row; storeState(row, estimate); storeCovariance(row, uncertainty); status[statusOffset + row] = flags;
  origins[originsOffset + 4u * row] = origin.x; origins[originsOffset + 4u * row + 1u] = origin.y;
}`})];return n.output.smoothedState&&n.output.smoothedCovariance&&d.push(o(e,{id:`${t}-smooth`,operation:`GPUTrajectoryKalman`,variant:`full-covariance-smooth${l}`,invocationCount:n.trackOffsets.length-1,workgroupSize:32,bindings:[{name:`times`,view:n.timestamps,type:c.bindingType,access:`read`},{name:`offsets`,view:n.trackOffsets,type:`u32`,access:`read`},{name:`parameters`,view:r.parameters,type:`f32`,access:`read_write`},{name:`state`,view:n.output.filteredState,type:`f32`,access:`read`},{name:`covariance`,view:n.output.filteredCovariance,type:`f32`,access:`read`},{name:`status`,view:n.output.status,type:`u32`,access:`read_write`},{name:`smoothedState`,view:n.output.smoothedState,type:`f32`,access:`read_write`},{name:`smoothedCovariance`,view:n.output.smoothedCovariance,type:`f32`,access:`read_write`}],declarations:a+c.source+s(`state`,!1,!1)+r.originSource+s(`covariance`,!0,!1)+s(`smoothedState`,!1,!0)+s(`smoothedCovariance`,!0,!0),body:`let start = min(offsets[offsetsOffset + index], ${n.positions.length}u); let end = min(offsets[offsetsOffset + index + 1u], ${n.positions.length}u);
var row = end;
loop {
  if (row <= start) { break; } row--;
  let estimate = loadState(row); let uncertainty = loadCovariance(row); storeSmoothedState(row, estimate); storeSmoothedCovariance(row, uncertainty);
  storeSmoothedOrigin(row, rowOrigin(row));
  if (row + 1u >= end || (status[statusOffset + row] & 4u) != 0u || (status[statusOffset + row + 1u] & 5u) != 0u) { continue; }
  let elapsed = rowElapsed(row + 1u, row); let delta = ${c.deltaExpression}; let prediction = transition(delta); let predicted = prediction * uncertainty * transpose(prediction) + processCovariance(delta); let inverse = inverse4(predicted);
  if (!inverse.valid) { status[statusOffset + row] |= 8u; continue; }
  let gain = uncertainty * transpose(prediction) * inverse.value;
  let nextEstimate = loadSmoothedState(row + 1u);
  let residualPosition = kalmanPositionSubtract(KalmanPosition(rowSmoothedOrigin(row + 1u), nextEstimate.xy), kalmanPositionAdvance(KalmanPosition(rowOrigin(row), estimate.xy), estimate.zw, delta));
  let residualVelocity = nextEstimate.zw - estimate.zw;
  let positionCorrection = kalmanPositionAdd(kalmanPositionMultiply(mat2x2<f32>(gain[0].xy, gain[1].xy), residualPosition), kalmanPositionMultiply(mat2x2<f32>(gain[2].xy, gain[3].xy), KalmanPosition(residualVelocity, vec2<f32>(0.0))));
  let correctedPosition = kalmanPositionAdd(KalmanPosition(rowOrigin(row), estimate.xy), positionCorrection);
  let velocityCorrection = kalmanPositionAdd(kalmanPositionMultiply(mat2x2<f32>(gain[0].zw, gain[1].zw), residualPosition), kalmanPositionMultiply(mat2x2<f32>(gain[2].zw, gain[3].zw), KalmanPosition(residualVelocity, vec2<f32>(0.0))));
  let correctedState = vec4<f32>(correctedPosition.low, estimate.zw + kalmanPositionValue(velocityCorrection));
  let correctedCovariance = symmetric(uncertainty + gain * (loadSmoothedCovariance(row + 1u) - predicted) * transpose(gain));
  let absolutePosition = kalmanPositionValue(correctedPosition);
  var valid = finite(absolutePosition.x) && finite(absolutePosition.y);
  for (var component = 0u; component < 4u; component++) { valid = valid && finite(correctedState[component]); for (var column = 0u; column < 4u; column++) { valid = valid && finite(correctedCovariance[column][component]); } }
  if (!valid) { status[statusOffset + row] |= 8u; continue; }
  storeSmoothedState(row, correctedState); storeSmoothedCovariance(row, correctedCovariance);
  storeSmoothedOrigin(row, correctedPosition.high);
}`})),d}var j=Object.freeze({..._,measure:`distance`}),M={second:1,millisecond:1e3,microsecond:1e6,nanosecond:1e9},N=class{id;props;spatialContext;constructor(n){let i=a(n,[`id`,`spatialContext`,`temporalContext`,`positions`,`timestamps`,`trackOffsets`,`timeUnitsPerSecond`,`covarianceMode`,`parameters`,`output`]);this.id=i.id??`trajectory-kalman`,e(this.id,i.covarianceMode===void 0||i.covarianceMode===`isotropic`||i.covarianceMode===`full`,`covarianceMode must be isotropic or full; received ${i.covarianceMode}`),this.spatialContext=g(this.id,i.spatialContext,j),h(this.id,i);let o=f(this.id,i.timestamps,m(i.temporalContext)),s=o&&M[o.unit];e(this.id,i.timeUnitsPerSecond===void 0||(s??i.timeUnitsPerSecond)===i.timeUnitsPerSecond,`timeUnitsPerSecond must equal the ticks per second of the temporalContext unit`),e(this.id,o!==void 0||i.timeUnitsPerSecond===void 0||i.timestamps.format===`uint32x2`,`timeUnitsPerSecond needs a temporalContext or uint32x2 timestamps`),this.props={...i,output:a(i.output,[`filteredState`,`filteredCovariance`,`status`,`smoothedState`,`smoothedCovariance`]),temporalContext:o,timeUnitsPerSecond:s??i.timeUnitsPerSecond};let{props:c}=this;b(c.positions,[`float32x2`],this.id),b(c.timestamps,[`float32`,`uint32x2`],this.id),e(this.id,c.timeUnitsPerSecond===void 0||Number.isFinite(Math.fround(c.timeUnitsPerSecond))&&Math.fround(c.timeUnitsPerSecond)>0,`timeUnitsPerSecond must be a positive finite number`),b(c.trackOffsets,[`uint32`],this.id),b(c.parameters,[`float32`],this.id),y(this.id,`timestamps`,c.timestamps,c.positions.length),e(this.id,c.trackOffsets.length>=1,`trackOffsets must have at least 1 row`),y(this.id,`parameters`,c.parameters,c.covarianceMode===`full`?10:4);for(let e of[c.output.filteredState,c.output.filteredCovariance,c.output.smoothedState,c.output.smoothedCovariance])e&&(b(e,[`float32x4`],this.id),y(this.id,`output state or covariance`,e,c.positions.length*(c.covarianceMode===`full`&&(e===c.output.filteredCovariance||e===c.output.smoothedCovariance)?4:1)));b(c.output.status,[`uint32`],this.id),y(this.id,`output.status`,c.output.status,c.positions.length),e(this.id,!!c.output.smoothedState==!!c.output.smoothedCovariance,`output.smoothedState and output.smoothedCovariance must be given together`),r(this.id,this.props.output),t(this.id,[{filteredState:c.output.filteredState,filteredCovariance:c.output.filteredCovariance,status:c.output.status},{smoothedState:c.output.smoothedState,smoothedCovariance:c.output.smoothedCovariance,status:c.output.status}]),c.output.smoothedState&&x(this.id,[c.output.status,c.output.smoothedState,c.output.smoothedCovariance],[c.output.filteredState,c.output.filteredCovariance]),x(this.id,Object.values(c.output),[c.positions,c.timestamps,c.trackOffsets,c.parameters])}getCommandNodes(e){n(e,this.id,this.props);let{props:t,id:r}=this;if(t.positions.length===0)return[];v(r,e,[t.positions,t.timestamps,t.trackOffsets,t.parameters,...Object.values(t.output)]);let i=D(e,r,t),{origins:a}=i;if(t.covarianceMode===`full`)return[i.initialize,...A(e,r,t,i),O(e,r,t,a)];let s=k(t),c=s.bindingType===`u32`?`-words`:``,l=`${u}
const OBSERVATION_COUNT: u32 = ${t.positions.length}u;
fn finite(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }
fn transition(delta: f32) -> mat2x2<f32> { return mat2x2<f32>(1.0, 0.0, delta, 1.0); }
fn processCovariance(delta: f32, noise: f32) -> mat2x2<f32> {
  return mat2x2<f32>(delta * delta * delta / 3.0, delta * delta / 2.0, delta * delta / 2.0, delta) * noise;
}
fn unpackCovariance(packed: vec4<f32>) -> mat2x2<f32> { return mat2x2<f32>(packed.xy, packed.zw); }
fn packCovariance(matrix: mat2x2<f32>) -> vec4<f32> { return vec4<f32>(matrix[0][0], (matrix[0][1] + matrix[1][0]) * 0.5, (matrix[0][1] + matrix[1][0]) * 0.5, matrix[1][1]); }
${s.source}
${E}`,d=[i.initialize,o(e,{id:`${r}-filter`,operation:`GPUTrajectoryKalman`,variant:`filter${c}`,invocationCount:t.trackOffsets.length-1,workgroupSize:32,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`origins`,view:a,type:`f32`,access:`read_write`},{name:`times`,view:t.timestamps,type:s.bindingType,access:`read`},{name:`offsets`,view:t.trackOffsets,type:`u32`,access:`read`},{name:`parameters`,view:t.parameters,type:`f32`,access:`read`},{name:`state`,view:t.output.filteredState,type:`f32`,access:`read_write`},{name:`covariance`,view:t.output.filteredCovariance,type:`f32`,access:`read_write`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`}],declarations:l+P(!1),body:`let start = min(offsets[offsetsOffset + index], OBSERVATION_COUNT);
let end = min(offsets[offsetsOffset + index + 1u], OBSERVATION_COUNT);
let noise = parameters[parametersOffset];
let measurementVariance = parameters[parametersOffset + 1u];
let velocityVariance = parameters[parametersOffset + 2u];
let maximumGap = ${p(`parameters[parametersOffset + 3u]`)};
let parametersValid = finite(noise) && noise >= 0.0 && finite(measurementVariance) && measurementVariance > 0.0 && finite(velocityVariance) && velocityVariance >= 0.0 && maximumGap > 0.0;
let invalidValue = getNaN();
var initialized = false;
var estimate = vec4<f32>(0.0);
var origin = vec2<f32>(0.0);
var uncertainty = mat2x2<f32>();
var previousObservation = start;
for (var observation = start; observation < end; observation++) {
  origins[originsOffset + 4u * observation] = 0.0;
  origins[originsOffset + 4u * observation + 1u] = 0.0;
  let position = vec2<f32>(positions[positionsOffset + 2u * observation], positions[positionsOffset + 2u * observation + 1u]);
  let measured = finite(position.x) && finite(position.y);
  let elapsed = rowElapsed(observation, previousObservation);
  let delta = ${s.deltaExpression};
  var flags = 0u;
  storeState(observation, vec4<f32>(invalidValue));
  storeCovariance(observation, vec4<f32>(invalidValue));
  if (!parametersValid || !isRowTimeFinite(observation) || (initialized && elapsed < 0.0)) {
    status[statusOffset + observation] = 4u;
    initialized = false;
    continue;
  }
  if (initialized && elapsed > maximumGap) { initialized = false; }
  if (!initialized) {
    if (!measured) { status[statusOffset + observation] = 6u; continue; }
    origin = position;
    estimate = vec4<f32>(0.0);
    uncertainty = mat2x2<f32>(measurementVariance, 0.0, 0.0, velocityVariance);
    initialized = true;
    flags = 1u;
  } else {
    let prediction = transition(delta);
    let predictedPosition = kalmanPositionAdvance(KalmanPosition(origin, estimate.xy), estimate.zw, delta);
    origin = predictedPosition.high;
    estimate = vec4<f32>(predictedPosition.low, estimate.zw);
    uncertainty = prediction * uncertainty * transpose(prediction) + processCovariance(delta, noise);
    if (measured) {
      let innovationVariance = uncertainty[0][0] + measurementVariance;
      if (!finite(innovationVariance) || !(innovationVariance > 0.0)) { status[statusOffset + observation] = 4u; initialized = false; continue; }
      let gain = vec2<f32>(uncertainty[0][0], uncertainty[0][1]) / innovationVariance;
      let residual = kalmanPositionSubtract(KalmanPosition(position, vec2<f32>(0.0)), KalmanPosition(origin, estimate.xy));
      let updatedPosition = kalmanPositionAdd(KalmanPosition(origin, estimate.xy), kalmanPositionScale(residual, vec2<f32>(gain.x)));
      estimate = vec4<f32>(updatedPosition.low, estimate.zw + kalmanPositionValue(kalmanPositionScale(residual, vec2<f32>(gain.y))));
      origin = updatedPosition.high;
      // Joseph form preserves positive semidefiniteness under f32 rounding.
      let correction = mat2x2<f32>(1.0 - gain.x, -gain.y, 0.0, 1.0);
      uncertainty = correction * uncertainty * transpose(correction) + mat2x2<f32>(gain * gain.x, gain * gain.y) * measurementVariance;
    } else { flags = 2u; }
  }
  previousObservation = observation;
  let packed = packCovariance(uncertainty);
  let absolutePosition = estimate.xy + origin;
  if (!finite(absolutePosition.x) || !finite(absolutePosition.y) || !finite(estimate.x) || !finite(estimate.y) || !finite(estimate.z) || !finite(estimate.w) || !finite(packed.x) || !finite(packed.y) || !finite(packed.w)) {
    status[statusOffset + observation] = 4u; initialized = false; continue;
  }
  storeState(observation, estimate);
  origins[originsOffset + 4u * observation] = origin.x;
  origins[originsOffset + 4u * observation + 1u] = origin.y;
  storeCovariance(observation, packed);
  status[statusOffset + observation] = flags;
}`})];return t.output.smoothedState&&t.output.smoothedCovariance&&d.push(o(e,{id:`${r}-smooth`,operation:`GPUTrajectoryKalman`,variant:`smooth${c}`,invocationCount:t.trackOffsets.length-1,workgroupSize:32,bindings:[{name:`times`,view:t.timestamps,type:s.bindingType,access:`read`},{name:`offsets`,view:t.trackOffsets,type:`u32`,access:`read`},{name:`parameters`,view:i.parameters,type:`f32`,access:`read_write`},{name:`state`,view:t.output.filteredState,type:`f32`,access:`read`},{name:`covariance`,view:t.output.filteredCovariance,type:`f32`,access:`read`},{name:`status`,view:t.output.status,type:`u32`,access:`read_write`},{name:`smoothedState`,view:t.output.smoothedState,type:`f32`,access:`read_write`},{name:`smoothedCovariance`,view:t.output.smoothedCovariance,type:`f32`,access:`read_write`}],declarations:l+i.originSource+P(!0),body:`let start = min(offsets[offsetsOffset + index], OBSERVATION_COUNT);
let end = min(offsets[offsetsOffset + index + 1u], OBSERVATION_COUNT);
let noise = parameters[parametersOffset];
var observation = end;
loop {
  if (observation <= start) { break; }
  observation--;
  let estimate = loadState(observation);
  let uncertainty = unpackCovariance(loadCovariance(observation));
  storeSmoothedState(observation, estimate);
  storeSmoothedOrigin(observation, rowOrigin(observation));
  storeSmoothedCovariance(observation, packCovariance(uncertainty));
  if (observation + 1u >= end || (status[statusOffset + observation] & 4u) != 0u || (status[statusOffset + observation + 1u] & 5u) != 0u) { continue; }
  let elapsed = rowElapsed(observation + 1u, observation);
  let delta = ${s.deltaExpression};
  let prediction = transition(delta);
  let predictedCovariance = prediction * uncertainty * transpose(prediction) + processCovariance(delta, noise);
  let determinant = predictedCovariance[0][0] * predictedCovariance[1][1] - predictedCovariance[0][1] * predictedCovariance[1][0];
  // Singular deterministic velocity covariance has no inverse; its forward estimate remains valid.
  if (!(determinant > 0.0) || !finite(determinant)) { status[statusOffset + observation] |= 8u; continue; }
  let inverse = mat2x2<f32>(predictedCovariance[1][1], -predictedCovariance[0][1], -predictedCovariance[1][0], predictedCovariance[0][0]) * (1.0 / determinant);
  let gain = uncertainty * transpose(prediction) * inverse;
  let nextEstimate = loadSmoothedState(observation + 1u);
  let residualPosition = kalmanPositionSubtract(KalmanPosition(rowSmoothedOrigin(observation + 1u), nextEstimate.xy), kalmanPositionAdvance(KalmanPosition(rowOrigin(observation), estimate.xy), estimate.zw, delta));
  let residualVelocity = nextEstimate.zw - estimate.zw;
  let positionCorrection = kalmanPositionAdd(kalmanPositionScale(residualPosition, vec2<f32>(gain[0][0])), kalmanPositionProduct(residualVelocity, vec2<f32>(gain[1][0])));
  let correctedPosition = kalmanPositionAdd(KalmanPosition(rowOrigin(observation), estimate.xy), positionCorrection);
  let velocityCorrection = kalmanPositionAdd(kalmanPositionScale(residualPosition, vec2<f32>(gain[0][1])), kalmanPositionProduct(residualVelocity, vec2<f32>(gain[1][1])));
  let correctedState = vec4<f32>(correctedPosition.low, estimate.zw + kalmanPositionValue(velocityCorrection));
  let nextCovariance = unpackCovariance(loadSmoothedCovariance(observation + 1u));
  let correctedCovariance = packCovariance(uncertainty + gain * (nextCovariance - predictedCovariance) * transpose(gain));
  let absolutePosition = kalmanPositionValue(correctedPosition);
  if (!finite(absolutePosition.x) || !finite(absolutePosition.y) || !finite(correctedState.x) || !finite(correctedState.y) || !finite(correctedState.z) || !finite(correctedState.w) ||
      !finite(correctedCovariance.x) || !finite(correctedCovariance.y) || !finite(correctedCovariance.z) || !finite(correctedCovariance.w)) {
    status[statusOffset + observation] |= 8u;
    continue;
  }
  storeSmoothedState(observation, correctedState);
  storeSmoothedOrigin(observation, correctedPosition.high);
  storeSmoothedCovariance(observation, correctedCovariance);
}`})),d.push(O(e,r,t,a)),d}};function P(e){return[`state`,`covariance`,...e?[`smoothedState`,`smoothedCovariance`]:[]].map(t=>{let n=t[0].toUpperCase()+t.slice(1),r=`fn load${n}(row: u32) -> vec4<f32> { let offset = ${t}Offset + 4u * row; return vec4<f32>(${t}[offset], ${t}[offset + 1u], ${t}[offset + 2u], ${t}[offset + 3u]); }`;return e&&(t===`state`||t===`covariance`)?r:`${r}\nfn store${n}(row: u32, value: vec4<f32>) { let offset = ${t}Offset + 4u * row; ${t}[offset] = value.x; ${t}[offset + 1u] = value.y; ${t}[offset + 2u] = value.z; ${t}[offset + 3u] = value.w; }`}).join(`
`)}function F(e){let t=[];for(let n=0;n<e.length-1;n++)for(let r=e[n];r<e[n+1]-1;r++)t.push(r*2,(r+1)*2);return Uint32Array.from(t)}var I=S({parameters:T,caption:`Noisy fixes, forward Kalman estimate and smoothed track.`,createInputs:({random:e,world:t})=>{let n=w(t,{trackCount:8,minimumFixes:26,maximumFixes:36}),r=Float32Array.from({length:n.rowCount*2},()=>e()+e()-1);return{...n,unitNoise:r}},build(e,t){let n=e.allocate(`parameters`,`float32`,4),r=e.allocate(`noisy`,`float32x2`,t.rowCount),i=e.allocate(`filtered`,`float32x4`,t.rowCount),a=e.allocate(`filtered-covariance`,`float32x4`,t.rowCount),o=e.allocate(`smoothed`,`float32x4`,t.rowCount),s=e.allocate(`smoothed-covariance`,`float32x4`,t.rowCount),c=e.allocate(`status`,`uint32`,t.rowCount);return e.graph.add(new N({positions:r.view,timestamps:e.upload(`times`,`float32`,t.timestamps).view,trackOffsets:e.upload(`offsets`,`uint32`,t.trackOffsets).view,parameters:n.view,output:{filteredState:i.view,filteredCovariance:a.view,status:c.view,smoothedState:o.view,smoothedCovariance:s.view}})),{outputs:{noisy:r,filteredState:i,smoothedState:o,truth:e.upload(`truth`,`float32x4`,t.segments),edges:e.upload(`edges`,`uint32x2`,F(t.trackOffsets))},update:e=>{r.write(Float32Array.from(t.positions,(n,r)=>n+t.unitNoise[r]*e.noise)),n.write(Float32Array.of(e.accelerationDensity*1e-9,e.measurementVariance*1e-6,1e-5,1e3))}}},interaction:C(T,{kind:`pad`,hint:`model vs fixes`,x:{parameter:`accelerationDensity`,scale:`logarithmic`},y:{parameter:`measurementVariance`,scale:`logarithmic`},decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`q ${e.accelerationDensity}e-9 · r ${e.measurementVariance}e-6`})}),draw:({inputs:e,outputs:t})=>[{layer:`lines`,context:!0,segments:t.truth,count:e.segmentCount},{layer:`dots`,context:!0,positions:t.noisy,radius:3.5},{layer:`segments`,nodes:t.filteredState,edges:t.edges,color:[.45,.75,1,.45],radius:3.5},{layer:`segments`,nodes:t.smoothedState,edges:t.edges,color:[1,.78,.25,1],radius:1.8}]});export{I as default};