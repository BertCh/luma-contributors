import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{a as n,i as r,n as i,r as a,t as o}from"./raster-time-series-chunks-b-DvRSwvFB.js";import{T as s,_ as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as u}from"./raster-kernel-utils-DFXVd3el.js";import{c as d,d as f,f as p,h as m,l as h,m as g,p as _,r as v,t as y,u as b}from"./gpu-raster-streaming-accumulator-BVYYsgHi.js";import{n as x,r as S}from"./fixed-point-accumulator-UHrsJ1AF.js";import{m as C,r as w}from"./wgsl-common-BKrfDSni.js";import{n as T,t as E}from"./incomplete-gamma-wgsl-viF5CiZB.js";var D=`${w}
${C}
${T}
${E}
fn getConvergedRegularizedGammaTails(a: f32, x: f32) -> vec2<f32> {
  return getCenteredGammaTails(a, x);
}
`,O=`
fn isRasterClimateOriginalZero(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7fffffffu) == 0u;
}
fn isRasterClimateOriginalNegative(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  return (bits & 0x80000000u) != 0u && (bits & 0x7fffffffu) != 0u;
}
`,k=`
fn getRasterClimateShiftedRatio(value: f32, location: f32, scale: f32) -> f32 {
  let valueParts = frexp(value);
  let locationParts = frexp(location);
  let exponent = max(valueParts.exp, locationParts.exp);
  let difference = ldexp(valueParts.fract, valueParts.exp - exponent) -
    ldexp(locationParts.fract, locationParts.exp - exponent);
  return getScaledQuotient(difference, scale, 1.0, exponent);
}
`,A=100;function j(e,t){let n=`createGPURasterStandardizedIndexCalibrationEncodingPlan`;b(n,t,0,256),l(n,`location`,e.location??0);let r=Math.fround(e.location??0),i=d(n,`maximumValueMagnitude`,e.maximumValueMagnitude),a=e.maximumStreamSliceCount??y;return f(n,a),Object.freeze({kind:`raster-standardized-index-calibration`,chunkSliceCount:t,maximumStreamSliceCount:a,location:r,maximumValueMagnitude:i,sumUnitExponent:v(i,a),logarithmUnitExponent:v(A,a),momentUnitExponent:v(4*i**2,a)})}function M(e,n,r=new Float32Array(7)){let i=`getGPURasterStandardizedIndexCalibrationParameterValues`;p(i,r,7);let a=typeof n==`number`,o=a?j(e,n):e;a||h(i,o,`raster-standardized-index-calibration`,()=>j(o,o.chunkSliceCount));let s=typeof n==`number`?e:n;t(i,typeof s.reset==`boolean`,`reset must be boolean; received ${String(s.reset)}`),typeof n!=`number`&&_(i,o,s);let c=s.activeSliceCount??o.chunkSliceCount;return b(i,o.chunkSliceCount,c,256,o.maximumStreamSliceCount,s.reset),r.set([+!!s.reset,c,o.location,o.sumUnitExponent,o.logarithmUnitExponent,o.momentUnitExponent,o.maximumValueMagnitude]),r}function N(e,n){return t(e,n.zeroAtom===void 0||typeof n.zeroAtom==`boolean`,`zeroAtom must be boolean; received ${String(n.zeroAtom)}`),n.zeroAtom??!1}var P=class{id;props;chunkPlan;estimatedCommandNodeCount;slotCount;constructor(r){let a=N(r.id??`raster-standardized-index-calibration`,r);this.props={...r,zeroAtom:a,state:{...r.state}};let o=r.id??`raster-standardized-index-calibration`;this.id=o,s(o,r,{values:{required:!0,viewType:`either`,formats:[`float32`]},mask:{required:!1,viewType:`either`,formats:[`uint32`]},slotIndices:{required:!1,viewType:`data`,formats:[`uint32`]},parameters:{required:!0,viewType:`data`,formats:[`float32`]},"state.counts":{required:!0,viewType:`either`,formats:[`uint32`]},"state.moments":{required:!0,viewType:`either`,formats:[`uint32`]},fit:{required:!0,viewType:`either`,formats:[`float32`]}});let l=r.slotCount??1;this.slotCount=l,c(o,`cellCount`,r.cellCount),c(o,`chunkSliceCount`,r.chunkSliceCount,1,256),c(o,`slotCount`,l,1,366),e(o,`distribution`,r.distribution,[`gamma`,`fisk`]);let u=r.cellCount*r.chunkSliceCount,d=r.cellCount*l;c(o,`cellCount times chunkSliceCount`,u),c(o,`cellCount times slotCount`,d),t(o,r.values.length>=u&&(!r.mask||r.mask.length>=u),`values and mask must hold cellCount times chunkSliceCount entries`),t(o,l===1||!!r.slotIndices&&r.slotIndices.length>=r.chunkSliceCount,`slotIndices must hold one entry per chunk slice when slotCount exceeds 1`),t(o,r.parameters.length>=7,`parameters must hold 7 entries`),t(o,r.state.counts.length>=d*3&&r.state.moments.length>=d*9&&r.fit.length>=d*3,`state.counts needs three, state.moments nine and fit three entries per slot`),this.chunkPlan=i(this.id,r.cellCount,{values:{view:r.values,entriesPerCell:r.chunkSliceCount},mask:{view:r.mask,entriesPerCell:r.chunkSliceCount},"state.counts":{view:r.state.counts,entriesPerCell:(r.slotCount??1)*3},"state.moments":{view:r.state.moments,entriesPerCell:(r.slotCount??1)*9},fit:{view:r.fit,entriesPerCell:(r.slotCount??1)*3}}),this.estimatedCommandNodeCount=this.chunkPlan.estimatedCommandNodeCount,n(this.id,this.getInputs(),this.getOutputs(),this.chunkPlan)}getInputs(){let{values:e,mask:t,slotIndices:n,parameters:r}=this.props;return[e,r,...t?[t]:[],...(this.props.slotCount??1)>1&&n?[n]:[]]}getOutputs(){let{state:e,fit:t}=this.props;return[e.counts,e.moments,t]}getCommandNodes(e){let{props:t,id:n,slotCount:i}=this,{chunkSliceCount:s,values:c,mask:l,slotIndices:d,parameters:f,state:p,fit:h}=t,_=t.zeroAtom??!1;r(n,e,this.getInputs(),this.getOutputs());let v=t.distribution===`gamma`?`let mean = getFixedPointFloat(loadMoments(3u * entry), sumUnit) / f32(positiveCount);
    let logarithmMean = getFixedPointFloat(loadMoments(3u * entry + 1u), logarithmUnit) / f32(positiveCount);
    let logarithmGap = log(mean) - logarithmMean;
    let shape = (1.0 + sqrt(1.0 + 4.0 * logarithmGap / 3.0)) / (4.0 * logarithmGap);
    let scale = mean / shape;`:`let halfMomentExponent = momentUnit / 2;
    let scaledMoment = getFixedPointFloat(loadMoments(3u * entry + 2u), momentUnit - 2 * halfMomentExponent);
    let scaledMean = getFixedPointFloat(loadMoments(3u * entry), sumUnit - halfMomentExponent) / f32(positiveCount);
    let relativeDeviation = sqrt(max(scaledMoment, 0.0) / f32(positiveCount)) / scaledMean;
    let mean = ldexp(scaledMean, halfMomentExponent);
    let scale = mean / (1.0 + 0.5 * relativeDeviation * relativeDeviation);
    let shape = 3.141592653589793 / (1.7320508075688772 * relativeDeviation);`;return o(e,this.chunkPlan,{id:n,operation:`GPURasterStandardizedIndexCalibration`,invocationCount:t.cellCount,workgroupSize:64,bindings:[a(`values`,c),a(`parameters`,f),...l?[a(`mask`,l)]:[],...i>1&&d?[a(`slotIndices`,d)]:[],a(`counts`,p.counts,!0),a(`moments`,p.moments,!0),a(`fit`,h,!0)],declarations:`${u}\n${_?O:``}\n${S}\n${x}\n${g}\n${m(`moments`)}`,body:`if (parameters[parametersOffset] != 0.0) {
  for (var slot = 0u; slot < ${i}u; slot++) {
    let entry = index * ${i}u + slot;
    counts[countsOffset + 3u * entry] = 0u; counts[countsOffset + 3u * entry + 1u] = 0u; counts[countsOffset + 3u * entry + 2u] = 0u;
    for (var triple = 0u; triple < 3u; triple++) { storeMoments(3u * entry + triple, vec3<u32>(0u)); }
  }
}
let activeSliceCount = u32(clamp(parameters[parametersOffset + 1u], 0.0, ${s}.0));
let location = parameters[parametersOffset + 2u];
let sumUnit = i32(parameters[parametersOffset + 3u]);
let logarithmUnit = i32(parameters[parametersOffset + 4u]);
let momentUnit = i32(parameters[parametersOffset + 5u]);
let maximumMagnitude = parameters[parametersOffset + 6u];
for (var slice = 0u; slice < activeSliceCount; slice++) {
  let source = index * ${s}u + slice;
  let value = values[valuesOffset + source];
  if (!finite(value) ${l?`|| mask[maskOffset + source] == 0u`:``}) { continue; }
  let slot = ${i>1?`slotIndices[slotIndicesOffset + slice]`:`0u`};
  if (slot >= ${i}u) { continue; }
  let entry = index * ${i}u + slot;
  let positive = value - location;
  ${_?`if (isRasterClimateOriginalZero(value)) { counts[countsOffset + 3u * entry] += 1u; counts[countsOffset + 3u * entry + 1u] += 1u; continue; }`:``}
  if (positive > maximumMagnitude) { continue; }
  counts[countsOffset + 3u * entry] += 1u;
  if (!(positive > 0.0)) { continue; }
  let priorCount = counts[countsOffset + 3u * entry + 2u];
  counts[countsOffset + 3u * entry + 2u] = priorCount + 1u;
  let priorSum = loadMoments(3u * entry);
  let positiveWords = getRasterCalibrationObservation(value, location, sumUnit);
  let sum = addFixedPoint(priorSum, positiveWords);
  storeMoments(3u * entry, sum);
  storeMoments(3u * entry + 1u, addFixedPoint(loadMoments(3u * entry + 1u), quantizeFixedPoint(log(positive), logarithmUnit)));
  let momentIncrement = getRasterCalibrationMomentIncrement(priorSum, priorCount, positiveWords, sumUnit, momentUnit);
  storeMoments(3u * entry + 2u, addFixedPoint(loadMoments(3u * entry + 2u), momentIncrement));
}
for (var slot = 0u; slot < ${i}u; slot++) {
  let entry = index * ${i}u + slot;
  let nonMissing = counts[countsOffset + 3u * entry];
  let zeroCount = counts[countsOffset + 3u * entry + 1u];
  let positiveCount = counts[countsOffset + 3u * entry + 2u];
  var fittedShape = missing();
  var fittedScale = missing();
  if (positiveCount >= 2u) {
    ${v}
    if (shape > 0.0 && scale > 0.0 && finite(shape) && finite(scale)) { fittedShape = shape; fittedScale = scale; }
  }
  fit[fitOffset + 3u * entry] = fittedShape;
  fit[fitOffset + 3u * entry + 1u] = fittedScale;
  fit[fitOffset + 3u * entry + 2u] = select(0.0, f32(zeroCount) / f32(nonMissing), nonMissing > 0u);
}`})}};export{O as a,k as i,M as n,D as o,N as r,P as t};