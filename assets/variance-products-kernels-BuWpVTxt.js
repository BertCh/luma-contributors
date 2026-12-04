import{b as e,s as t,u as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as r}from"./rounded-difference-wgsl-DgXXQtNj.js";import{n as i}from"./uint64-wgsl-j3I60ZlC.js";import{n as a,p as o,r as s}from"./wgsl-common-BKrfDSni.js";import{C as c,I as l,O as u,_ as d,j as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as m}from"./raster-grid-metadata-DO6MhI3g.js";import{n as h,r as g}from"./construction-snapshot-DoJVhTks.js";import{a as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as v}from"./gpu-prediction-utils-C-tbUrS-.js";import{r as y}from"./analysis-validation-error-CvcPbFHS.js";var b=`gpu-raster-gaussian-exceedance`,x=`gpu-raster-change-significance`,S=8388608;function C(e,t,{scale:n=1,offset:r=0,noDataValue:i=NaN}){let a=Math.fround(n),o=Math.fround(r),s=Math.fround(i);return y(e,Number.isFinite(a),`${t}.scale must be finite float32`),y(e,Number.isFinite(o),`${t}.offset must be finite float32`),y(e,Number.isNaN(i)||Number.isFinite(s),`${t}.noDataValue must be representable as float32 or NaN`),[a,o,s]}function w(e,t){let n=`gpu-variance-band-calibration`;return Float32Array.from(t===void 0?C(n,`first`,e):[...C(n,`first`,e),...C(n,`second`,t)])}function T(e){let t=Math.fround(e);return y(b,Number.isFinite(t),`threshold must be finite float32`),new Float32Array([t])}function E(e,t){y(e,t!=null,`grid must be given`);let n=h(t,[`width`,`height`,`pixelInterpretation`,`affine`]);y(e,Array.isArray(n.affine)&&n.affine.length===6,`grid affine must be six finite values`);let r={...n,affine:[...n.affine]},i=m(e,r);return u(e,`grid cellCount`,i,S),y(e,r.pixelInterpretation===`area`||r.pixelInterpretation===`point`,`grid.pixelInterpretation must be 'area' or 'point'`),{grid:r,cellCount:i}}function D(e,t,n,r,i,a=2**53-1){f(n,[r],{id:e,contributor:e},t),d(e,`${t}.length`,n.length,i,a)}function O(e,t,n,r){y(e,n!=null,`${t} must be a float32 buffer band`);let i=h(n,[`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`,`verticalDatum`]),a=i.storage&&h(i.storage,[`kind`,`values`]);y(e,i.format===`float32`&&a?.kind===`buffer`,`${t} must be a float32 buffer band`),D(e,`${t}.storage.values`,a.values,`float32`,r),i.validity!==void 0&&D(e,`${t}.validity`,i.validity,`uint32`,r);let[o,s,c]=C(e,t,i);return y(e,i.verticalDatum===void 0||typeof i.verticalDatum==`string`,`${t}.verticalDatum must be a string when supplied`),{values:a.values,validity:i.validity,scale:o,offset:s,noDataValue:c,verticalDatum:i.verticalDatum}}function k(e,t,n,r){let i=r*3;D(e,t,n,`float32`,i,i)}function A(e,t,n,r){return D(e,t,n,`uint32`,1,1),{view:n,incomplete:r}}function j(e,t,n,r,i){y(e,n!=null,`${t} must describe a variance estimate`);let a=n.kind;if(a===`local-kriging`){let{output:r,queryCount:a}=h(n,[`output`,`queryCount`]);d(e,`${t}.queryCount`,a,i,i,`grid cellCount`),y(e,r!=null,`${t}.output must contain values and status`);let o=h(r,[`values`,`status`]);return D(e,`${t}.output.values`,o.values,`float32x4`,i),D(e,`${t}.output.status`,o.status,`uint32`,i),{kriging:o,losses:[],views:{[`${t}.output.values`]:o.values,[`${t}.output.status`]:o.status}}}if(a===`bands`){let r=h(n,[`mean`,`variance`,`status`,`calibration`]),a=O(e,`${t}.mean`,r.mean,i),o=O(e,`${t}.variance`,r.variance,i);r.calibration!==void 0&&k(e,`${t}.calibration`,r.calibration,2);let s=r.status&&h(r.status,[`complete`,`candidateOverflow`,`overflow`]),c=[];return s?.complete!==void 0&&c.push(A(e,`${t}.status.complete`,s.complete,`not-complete`)),s?.candidateOverflow!==void 0&&c.push(A(e,`${t}.status.candidateOverflow`,s.candidateOverflow,`nonzero`)),s?.overflow!==void 0&&c.push(A(e,`${t}.status.overflow`,s.overflow,`nonzero`)),{bands:{mean:a,variance:o},losses:c,calibration:r.calibration,views:{[`${t}.mean.storage.values`]:a.values,[`${t}.mean.validity`]:a.validity,[`${t}.variance.storage.values`]:o.values,[`${t}.variance.validity`]:o.validity,[`${t}.status.complete`]:s?.complete,[`${t}.status.candidateOverflow`]:s?.candidateOverflow,[`${t}.status.overflow`]:s?.overflow,[`${t}.calibration`]:r.calibration}}}y(e,a===`splat-depth`,`${t}.kind must be 'bands', 'local-kriging' or 'splat-depth'`);let o=h(n,[`mean`,`variance`]);y(e,o.mean!=null,`${t}.mean must be an expected depth port`),y(e,o.variance!=null,`${t}.variance must be a depth variance port`);let s=[`cameraParameters`,`cameraKind`,`depthKind`,`splatDepth`],c=h(o.mean,[...s,`depth`,`validity`,`status`,`width`,`height`,`statistic`]),l=h(o.variance,[...s,`variance`,`validity`,`status`,`width`,`height`]);y(e,c.statistic===`expected`,`${t}.mean.statistic must be expected`),y(e,c.width===r.width&&c.height===r.height&&l.width===r.width&&l.height===r.height,`${t}.mean and ${t}.variance dimensions must match grid.width and grid.height`),y(e,s.every(e=>c[e]===l[e]),`${t}.mean and ${t}.variance must match cameraParameters, cameraKind, depthKind and splatDepth`);let u=h(c,s);D(e,`${t}.mean.cameraParameters`,u.cameraParameters,`float32`,24),D(e,`${t}.mean.depth`,c.depth,`float32`,i),D(e,`${t}.mean.validity`,c.validity,`uint32`,i),D(e,`${t}.variance.variance`,l.variance,`float32`,i),D(e,`${t}.variance.validity`,l.validity,`uint32`,i),y(e,c.status!=null,`${t}.mean.status must be given`),y(e,l.status!=null,`${t}.variance.status must be given`);let f=c.status.candidateOverflow,p=c.status.precisionCullCount,m=l.status.candidateOverflow,g=[A(e,`${t}.mean.status.candidateOverflow`,f,`nonzero`),A(e,`${t}.mean.status.precisionCullCount`,p,`nonzero`),A(e,`${t}.variance.status.candidateOverflow`,m,`nonzero`)];return{bands:{mean:{values:c.depth,validity:c.validity,scale:1,offset:0,noDataValue:NaN},variance:{values:l.variance,validity:l.validity,scale:1,offset:0,noDataValue:NaN}},sampling:u,losses:g,views:{[`${t}.mean.depth`]:c.depth,[`${t}.mean.validity`]:c.validity,[`${t}.mean.status.candidateOverflow`]:f,[`${t}.mean.status.precisionCullCount`]:p,[`${t}.variance.variance`]:l.variance,[`${t}.variance.validity`]:l.validity,[`${t}.variance.status.candidateOverflow`]:m}}}function M(e,t){y(e,t!=null,`output.status must be given`);let n=g(e,t,[`approximation`,`inputIncomplete`]);return D(e,`output.status.approximation`,n.approximation,`uint32`,1,1),D(e,`output.status.inputIncomplete`,n.inputIncomplete,`uint32`,1,1),n}function N(e,t,n,r){p(e,n,{...t,...r});let i=new Map,a=n[`output.validity`]?.buffer.graph;for(let[i,o]of Object.entries({...t,...r,...n}))o&&y(e,o.buffer.graph===a,`${i} must use the graph of output.validity`);for(let[t,r]of Object.entries(n)){if(!r)continue;let n=l(r);y(e,!i.has(n),`${t} must have a separate writable buffer from ${i.get(n)}`),i.set(n,t)}}function P(e,t,n,r,i,a){_(e,t,n),c(e.device,t,`packed estimate scratch`,r*Float32Array.BYTES_PER_ELEMENT,`reduce grid cellCount`),u(t,`packed estimate scratch bytes`,i*Float32Array.BYTES_PER_ELEMENT,e.device.limits.maxBufferSize,`maxBufferSize`),u(t,`storage binding count`,a,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`)}function F(e,t,r,i=!1){let a=`${e}Validity`,o=[{name:e,view:t.values,access:`read`,type:i?`u32`:`f32`}];t.validity&&o.push({name:a,view:t.validity,access:`read`,type:`u32`});let s=[`!isFiniteValue(rawValue)`,...t.validity?[`${a}[${a}Offset + row] == 0u`]:[],...r!==void 0||Number.isNaN(t.noDataValue)?[]:[`rawValue == ${n(t.noDataValue)}`]],c=t.scale===1&&t.offset===0?`rawValue`:`rawValue * ${n(t.scale)} + ${n(t.offset)}`;return{bindings:o,declarations:`
fn read_${e}(row: u32) -> f32 {
  ${i?`let rawBits = ${e}[${e}Offset + row];
  if (isSubnormalVarianceWord(rawBits)) { return getNaN(); }
  let rawValue = bitcast<f32>(rawBits);`:`let rawValue = ${e}[${e}Offset + row];`}
  if (${s.join(` || `)}) { return getNaN(); }
  ${r===void 0?`return ${c};`:`
  let calibrationOffset = bandCalibrationOffset + ${r}u;
  let scale = bandCalibration[calibrationOffset];
  let offset = bandCalibration[calibrationOffset + 1u];
  let noDataValue = bandCalibration[calibrationOffset + 2u];
  if (!isFiniteValue(scale) || !isFiniteValue(offset) ||
      (bitcast<u32>(noDataValue) & 0x7fffffffu) == 0x7f800000u) { return getNaN(); }
  if (isFiniteValue(noDataValue) && rawValue == noDataValue) { return getNaN(); }
  if (scale == 1.0 && offset == 0.0) { return rawValue; }
  return rawValue * scale + offset;`}
}`}}function I(e){let t=e.map(({view:e},t)=>({name:`sourceLoss${t}`,view:e,access:`read`,type:`u32`}));return{bindings:t,incomplete:e.map(({incomplete:e},n)=>{let r=t[n].name;return`${r}[${r}Offset] != ${+(e===`not-complete`)}u`}).join(` || `)||`false`}}function L(e){if(`kriging`in e){let{values:t,status:n}=e.kriging;return{bindings:[{name:`predictions`,view:t,access:`read`,type:`u32`},{name:`predictionStatus`,view:n,access:`read`,type:`u32`}],declarations:``,incomplete:`predictionStatus[predictionStatusOffset + index] != ${v.success}u ||
  isSubnormalVarianceWord(predictions[predictionsOffset + index * 4u + 1u])`,mean:`bitcast<f32>(predictions[predictionsOffset + index * 4u])`,variance:`bitcast<f32>(predictions[predictionsOffset + index * 4u + 1u])`}}let t=F(`meanValues`,e.bands.mean,e.calibration?0:void 0),n=F(`varianceValues`,e.bands.variance,e.calibration?3:void 0,!0),r=[...t.bindings,...n.bindings];return e.calibration&&r.push({name:`bandCalibration`,view:e.calibration,access:`read`,type:`f32`}),{bindings:r,declarations:t.declarations+n.declarations,incomplete:`false`,mean:`read_meanValues(index)`,variance:`read_varianceValues(index)`}}var R=`
${s}
${o}
fn isSubnormalVarianceWord(bits: u32) -> bool {
  let magnitude = bits & 0x7fffffffu;
  return magnitude != 0u && magnitude < 0x00800000u;
}

fn isUsableVariance(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  // Accept signed zeros and positive normals. Subnormal variance words are unsupported.
  return bits == 0u || bits == 0x80000000u || (bits >= 0x00800000u && bits < 0x7f800000u);
}
`,z=`
${a}
fn getVarianceTwoSidedNormalTail(standardized: f32) -> f32 {
  if (standardized == 0.0) { return 1.0; }
  // The normal tail at 15 is below the smallest binary32 subnormal; avoid squaring huge z.
  if (!(standardized < 15.0)) { return 0.0; }
  return clamp(erfcValue(standardized * 0.7071067811865476), 0.0, 1.0);
}

fn getVarianceSmallNormalTail(standardized: f32) -> f32 {
  return 0.5 * getVarianceTwoSidedNormalTail(standardized);
}
`,B=`
const MAXIMUM_FINITE_VARIANCE_BITS: u32 = 0x7f7fffffu;
fn hasChangeVarianceHeadroom(beforeVariance: f32, afterVariance: f32) -> bool {
  // With no positive covariance subtraction, either maximum marginal already exhausts the range.
  return bitcast<u32>(beforeVariance) != MAXIMUM_FINITE_VARIANCE_BITS &&
    bitcast<u32>(afterVariance) != MAXIMUM_FINITE_VARIANCE_BITS;
}

fn isUsableChangeVariance(value: f32) -> bool {
  // A multi-term sum can round to the maximum finite value even when the real sum overflows.
  return isUsableVariance(value) && bitcast<u32>(value) != MAXIMUM_FINITE_VARIANCE_BITS;
}
`,V=`
${i}
${r}

struct VarianceMagnitudeProduct {
  power: i32,
  words: vec2<u32>,
}

fn getVarianceSignificand(bits: u32) -> u32 {
  return (bits & 0x007fffffu) | select(0u, 0x00800000u, (bits & 0x7f800000u) != 0u);
}

fn getVarianceMagnitudeProduct(firstBits: u32, secondBits: u32) -> VarianceMagnitudeProduct {
  // Each nonzero significand is moved to [2^23, 2^24). The product's leading bit
  // is then 46 or 47, counting the high and low words from bit zero.
  let firstSignificand = getVarianceSignificand(firstBits);
  let secondSignificand = getVarianceSignificand(secondBits);
  let firstShift = countLeadingZeros(firstSignificand) - 8u;
  let secondShift = countLeadingZeros(secondSignificand) - 8u;
  let firstExponent = max((firstBits >> 23u) & 255u, 1u);
  let secondExponent = max((secondBits >> 23u) & 255u, 1u);
  let words = multiplyUint32Wide(firstSignificand << firstShift, secondSignificand << secondShift);
  let power = i32(firstExponent + secondExponent) - i32(firstShift + secondShift);
  if (words.x < 0x8000u) {
    return VarianceMagnitudeProduct(power - 1, shiftLeftUint64(words, 1u));
  }
  return VarianceMagnitudeProduct(power, words);
}

fn isVarianceCovarianceFeasible(beforeVariance: f32, afterVariance: f32, covarianceValue: f32) -> bool {
  let covarianceBits = bitcast<u32>(covarianceValue) & 0x7fffffffu;
  if (covarianceBits == 0u) { return true; }
  let beforeBits = bitcast<u32>(beforeVariance) & 0x7fffffffu;
  let afterBits = bitcast<u32>(afterVariance) & 0x7fffffffu;
  if (beforeBits == 0u || afterBits == 0u) { return false; }

  // Cov^2 <= Var(before) * Var(after) is necessary and sufficient for the two-by-two PSD case.
  let squaredCovariance = getVarianceMagnitudeProduct(covarianceBits, covarianceBits);
  let varianceProduct = getVarianceMagnitudeProduct(beforeBits, afterBits);
  if (squaredCovariance.power != varianceProduct.power) {
    return squaredCovariance.power < varianceProduct.power;
  }
  return isLessOrEqualUint64(squaredCovariance.words, varianceProduct.words);
}

fn getVarianceOfDifference(
  beforeVariance: f32, afterVariance: f32, covarianceValue: f32, runtimeZero: u32
) -> f32 {
  if (covarianceValue > 0.0) {
    // Center both variances on the covariance before adding. For nearby values each
    // difference is exact by Sterbenz's lemma. Materialize both rounded differences
    // so a compiler cannot regroup them into a lossy or overflowing sum.
    return getRoundedDifference(beforeVariance, covarianceValue, runtimeZero) +
      getRoundedDifference(afterVariance, covarianceValue, runtimeZero);
  }
  // All terms are nonnegative in this branch and overflow means the result is unrepresentable.
  return beforeVariance + afterVariance - 2.0 * covarianceValue;
}
`,H=64;function U(e,t){let n=e*2+Number(t),r=e*2,i=e=>Math.ceil(e/H)*H,a=i(n),o=i(a+r);return{beforeLength:n,afterLength:r,afterOffset:a,covarianceOffset:o,allocationLength:t?o+e:a+r}}function W(t,n,r){return e(t,`${n}-internal-estimates`,`float32`,r)}function G(e,n,r,i,a,o,s,c,l=!1){return t(e,{id:`${n}-pack-${i}`,operation:r,invocationCount:a,bindings:[...o.bindings,{name:`inputIncomplete`,view:c,access:`read`,type:`u32`},{name:`packedEstimate`,view:s,access:`read_write`,type:`f32`}],declarations:R+o.declarations,body:`
${l?`
if (index == 0u) { packedEstimate[packedEstimateOffset + 2u * INVOCATION_COUNT] = 0.0; }
`:``}
let packedIndex = packedEstimateOffset + index * 2u;
var outputMean = getNaN();
var outputVariance = getNaN();
if (inputIncomplete[inputIncompleteOffset] == 0u && !(${o.incomplete})) {
  let cellMean = ${o.mean};
  let cellVariance = ${o.variance};
  if (isFiniteValue(cellMean) && isUsableVariance(cellVariance)) {
    outputMean = cellMean;
    outputVariance = cellVariance;
  }
}
packedEstimate[packedIndex] = outputMean;
packedEstimate[packedIndex + 1u] = outputVariance;`})}function K(e,n,r,i,a,o,s){return t(e,{id:`${n}-pack-covariance`,operation:r,invocationCount:i,bindings:[...a.bindings,...s?[{name:`bandCalibration`,view:s,access:`read`,type:`f32`}]:[],{name:`packedCovariance`,view:o,access:`read_write`,type:`f32`}],declarations:R+a.declarations,body:`packedCovariance[packedCovarianceOffset + index] = read_covarianceValues(index);`})}function q(e,n,r,i,a){let o=I(a);return t(e,{id:`${n}-status`,operation:r,invocationCount:1,bindings:[...o.bindings,{name:`approximation`,view:i.approximation,access:`read_write`,type:`u32`},{name:`inputIncomplete`,view:i.inputIncomplete,access:`read_write`,type:`u32`}],body:`
approximation[approximationOffset] = 1u;
inputIncomplete[inputIncompleteOffset] = select(0u, 1u, ${o.incomplete});`})}export{w as C,T as S,k as _,K as a,x as b,q as c,F as d,L as f,M as g,P as h,z as i,U as l,j as m,V as n,G as o,O as p,R as r,W as s,B as t,E as u,N as v,b as x,D as y};