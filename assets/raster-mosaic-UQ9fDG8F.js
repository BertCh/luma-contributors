import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./gpu-raster-DyQ7IG51.js";import{n}from"./temporal-context-xddVhAJD.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{D as o,N as s,O as c,_ as l,v as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as d,c as f,d as p,f as m,i as h,r as g}from"./raster-band-utils-CSuUYOxG.js";import{i as _,o as v,r as y}from"./raster-expansion-utils-Cvwnu3CN.js";import{r as b}from"./raster-storage-preflight-7PdhsIKy.js";import{t as x}from"./compensated-sum-wgsl-BN0GHFR_.js";import{a as S,n as C}from"./raster-grid-metadata-DO6MhI3g.js";import{s as w}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as T,t as E}from"./raster-kernel-utils-DFXVd3el.js";import{n as D}from"./define-run-CmSjKmXo.js";import{a as O}from"./inputs-whB07slW.js";import{B as k,a as A}from"./pointer-overlay-BrluZLp7.js";import{el as ee,tl as j}from"./entry-preview-BpX85BBF.js";import{i as M,n as te,t as N}from"./bands-B1XJ904f.js";import{i as P}from"./gestures-1xRYRQUE.js";var F=2**24,ne=4294967295,I={success:0,insufficientOverlap:1,singular:2,numericalFailure:3},L=`GPURasterMosaic`;function R(t,n,r={},i=new Float32Array(68)){let a=`raster-mosaic`,{width:o,height:s}=t,{featherWidth:c=0,targetDate:u=0,minimumOverlapCount:d=2,referenceSourceIndex:f=0,pixelBounds:p=[]}=r,m=Math.fround(c);l(a,`grid.width`,o,1,F),l(a,`grid.height`,s,1,F),l(a,`sources.length`,n,1,16),e(a,c>=0&&Number.isFinite(m)&&(c===0||m>0),`featherWidth must be a nonnegative finite float32 width without rounding a positive width to zero`),e(a,Number.isFinite(Math.fround(u)),`targetDate must be finite when encoded as float32`),l(a,`minimumOverlapCount`,d,2,F),l(a,`referenceSourceIndex`,f,0,n-1),l(a,`pixelBounds.length`,p.length,0,n),e(a,i.length>=68,`destination must hold at least 68 float32 values`);let h=Array.from({length:n},(t,n)=>{let r=p[n]??[0,0,o,s],[i,c,l,u]=r;return e(a,r.length===4&&[i,c,l,u].every(Number.isInteger)&&i>=0&&l>i&&l<=o&&c>=0&&u>c&&u<=s,`pixelBounds.${n} must be a nonempty integer rectangle within [0, 0, ${o}, ${s}]`),[i,c,l,u]});i.fill(0,0,68),i.set([m,u,d,f]);for(let[e,t]of h.entries())i.set(t,4+4*e);return i}var z=64,B=5;function re(e,t,n){let r=[Math.ceil(t/z)];for(c(e,`balance padded grid cellCount times source count times band count`,r[0]*z*n,4294967295);r[r.length-1]>1;)r.push(Math.ceil(r[r.length-1]/z));let i=n*B,a=i*r[0],o=i*(r[1]??0);return{tileCounts:r,firstBufferLength:a,secondBufferLength:o,anchorBufferLength:i,fitCount:n,scratchByteLengths:{"first balance tree buffer":a*4,"second balance tree buffer":o*4,"balance anchors":i*4},estimatedCommandNodeCount:3*r.length+3}}function ie(e,t,n,i,a,o,s,c,l){let{values:u,eligible:d}=n,{fitCount:f,tileCounts:p}=l,m=r(e,`${t}-balance-tree-first`,`uint32`,l.firstBufferLength),h=l.secondBufferLength?r(e,`${t}-balance-tree-second`,`uint32`,l.secondBufferLength):m,g=r(e,`${t}-balance-anchors`,`uint32`,l.anchorBufferLength),_=p.length%2==1?m:h,v=(e=!1)=>T(`coefficients`,a.coefficients,e),y=T(`parameters`,i),b=`${c}u`,x=`const INVALID_REFERENCE: u32 = ${s}u;
fn getReferenceSource() -> u32 {
  let reference = parameters[parametersOffset + 3u];
  if (finite(reference) && reference >= 0.0 && reference < f32(INVALID_REFERENCE) && floor(reference) == reference) {
    return u32(reference);
  }
  return INVALID_REFERENCE;
}`,S=`let sourceIndex = fit / ${b};
let bandIndex = fit % ${b};
let reference = getReferenceSource();`,C=`let sourceCell = sourceIndex * ${o}u + cell;
let referenceCell = reference * ${o}u + cell;
let bandOffset = bandIndex * ${s*o}u;`,D=I;return[...O(`anchor`),...O(`moments`),w(e,{id:`${t}-solve-balance`,operation:L,invocationCount:f,bindings:[T(`previous`,_),T(`anchors`,g),y,v(!0),T(`overlapCounts`,a.overlapCounts,!0),T(`fitStatus`,a.status,!0)],declarations:`${E}
${V}
${H(`previous`)}
${H(`anchors`)}
${x}
${q}`,body:`let fit = index;
${S}
let anchor = read_anchors(fit);
let moments = read_previous(fit);
var transform = vec2<f32>(1.0, 0.0);
var statusCode = ${D.success}u;
if (reference == INVALID_REFERENCE) {
  statusCode = ${D.numericalFailure}u;
} else if (sourceIndex != reference) {
  let minimum = parameters[parametersOffset + 2u];
  if (!finite(minimum) || minimum < 2.0 || minimum > ${F}.0 || floor(minimum) != minimum) {
    statusCode = ${D.numericalFailure}u;
  } else if (f32(anchor.count) < minimum) {
    statusCode = ${D.insufficientOverlap}u;
  } else if (moments.values.z <= 0.0) {
    statusCode = ${D.singular}u;
  } else {
    // Covariance and scatter share centered coordinates, but the two bands have separate scales.
    let predictorExponent = splitRadiometry(anchor.values.z).exponent;
    let responseExponent = splitRadiometry(anchor.values.w).exponent;
    let scatter = splitRadiometry(moments.values.z);
    let covariance = splitRadiometry(moments.values.w);
    let gainBits = encodeRadiometry(normalizeRadiometry(covariance.fraction / scatter.fraction,
      responseExponent - predictorExponent + covariance.exponent - scatter.exponent));
    let gainRoundedToZero = covariance.fraction != 0.0 && (gainBits & 0x7fffffffu) == 0u;
    if (gainBits != UNREPRESENTABLE_RADIOMETRY && !gainRoundedToZero) {
      let gain = bitcast<f32>(gainBits);
      let decrement = splitRadiometry(bitcast<f32>(gainBits ^ 0x80000000u));
      let anchorIntercept = radiometryMultiplyAdd(decrement, splitRadiometry(anchor.values.x),
        splitRadiometry(anchor.values.y));
      let meanPredictor = normalizeRadiometry(moments.values.x, predictorExponent);
      let meanResponse = normalizeRadiometry(moments.values.y, responseExponent);
      let meanIntercept = radiometryMultiplyAdd(decrement, meanPredictor, meanResponse);
      let offsetBits = encodeRadiometry(radiometryMultiplyAdd(
        splitRadiometry(1.0), anchorIntercept, meanIntercept));
      if (offsetBits != UNREPRESENTABLE_RADIOMETRY) { transform = vec2<f32>(gain, bitcast<f32>(offsetBits)); }
      else { statusCode = ${D.numericalFailure}u; }
    } else {
      statusCode = ${D.numericalFailure}u;
    }
  }
}
coefficients[coefficientsOffset + 2u * fit] = transform.x;
coefficients[coefficientsOffset + 2u * fit + 1u] = transform.y;
overlapCounts[overlapCountsOffset + fit] = anchor.count;
fitStatus[fitStatusOffset + fit] = statusCode;`}),...O(`residual`),w(e,{id:`${t}-publish-balance-residual`,operation:L,invocationCount:f,bindings:[T(`previous`,_),y,v(!0),T(`fitStatus`,a.status,!0),T(`residual`,a.residual,!0)],declarations:`${E}
${V}
${H(`previous`)}
${x}
${q}`,body:`let fit = index;
let sourceIndex = fit / ${b};
let reference = getReferenceSource();
var residualBits = UNREPRESENTABLE_RADIOMETRY;
if (sourceIndex == reference) {
  residualBits = 0u;
} else if (fitStatus[fitStatusOffset + fit] == ${D.success}u) {
  let record = read_previous(fit);
  if (record.count > 0u && record.values.w == 0.0) {
    let normalized = record.values.x * sqrt(clamp(record.values.z, 0.0, 1.0));
    residualBits = encodeRadiometry(normalizeRadiometry(normalized, i32(record.values.y)));
  }
  if (residualBits == UNREPRESENTABLE_RADIOMETRY) {
    coefficients[coefficientsOffset + 2u * fit] = 1.0;
    coefficients[coefficientsOffset + 2u * fit + 1u] = 0.0;
    fitStatus[fitStatusOffset + fit] = ${D.numericalFailure}u;
  }
}
residual[residualOffset + fit] = bitcast<f32>(residualBits);`}),w(e,{id:`${t}-apply-balance`,operation:L,invocationCount:o*s,bindings:[T(`packedValues`,u,!0),T(`eligible`,d,!0),v()],declarations:`${E}
${q}
${U}`,body:`let sourceIndex = index / ${o}u;
if (eligible[eligibleOffset + index] == 0u) { return; }
for (var bandIndex = 0u; bandIndex < ${b}; bandIndex++) {
  let valueIndex = packedValuesOffset + bandIndex * ${o*s}u + index;
  let transform = readTransform(sourceIndex * ${b} + bandIndex);
  let corrected = applyBalance(packedValues[valueIndex], transform);
  if (corrected == UNREPRESENTABLE_RADIOMETRY) { eligible[eligibleOffset + index] = 0u; }
  else { packedValues[valueIndex] = bitcast<f32>(corrected); }
}`})];function O(n){return p.map((r,i)=>{let s=i===0,c=i%2==0?h:m,l=n===`anchor`&&i===p.length-1?g:i%2==0?m:h,_=s?o:p[i-1],b=r*f;return w(e,{id:`${t}-balance-${n}-level-${i}`,operation:L,variant:n,invocationCount:b*z,workgroupSize:z,guardIndex:!1,bindings:[...s?[T(`packedValues`,u),T(`eligible`,d),y,...n===`moments`?[T(`anchors`,g)]:[],...n===`residual`?[v(),T(`fitStatus`,a.status)]:[]]:[T(`previous`,c)],T(`partials`,l,!0)],declarations:`${E}
${V}
var<workgroup> records: array<BalanceRecord, ${z}>;
${s?x:H(`previous`)}
${s&&n!==`anchor`?q:``}
${s&&n===`moments`?H(`anchors`):``}
${s&&n===`residual`?U:``}
${{anchor:W,moments:G,residual:K}[n]}`,body:`let fit = workgroupIndex / ${r}u;
let item = (workgroupIndex % ${r}u) * ${z}u + localInvocationIndex;
var record = BalanceRecord(0u, vec4<f32>(0.0));
if (fit < ${f}u && item < ${_}u) {
  ${s?k(n):`record = read_previous(fit * ${_}u + item);`}
}
records[localInvocationIndex] = record;
workgroupBarrier();
// Merge adjacent pairs. The earlier tile stays on the left throughout the tree.
for (var stride = 1u; stride < ${z}u; stride *= 2u) {
  let first = localInvocationIndex * (2u * stride);
  if (first < ${z}u) {
    records[first] = mergeRecords(records[first], records[first + stride]);
  }
  workgroupBarrier();
}
if (localInvocationIndex == 0u && workgroupIndex < ${b}u) {
  let total = records[0];
  let base = partialsOffset + workgroupIndex * ${B}u;
  let words = bitcast<vec4<u32>>(total.values);
  partials[base] = total.count;
  partials[base + 1u] = words.x;
  partials[base + 2u] = words.y;
  partials[base + 3u] = words.z;
  partials[base + 4u] = words.w;
}`})})}function k(e){let t={anchor:`let magnitude = bitcast<vec2<f32>>(bitcast<vec2<u32>>(pair) & vec2<u32>(0x7fffffffu));
    record = BalanceRecord(1u, vec4<f32>(pair, magnitude));`,moments:`if (sourceIndex != reference) {
      let anchor = read_anchors(fit);
      let predictorExponent = splitRadiometry(anchor.values.z).exponent;
      let responseExponent = splitRadiometry(anchor.values.w).exponent;
      let centered = vec2<f32>(
        rescaleRadiometry(pair.x, -predictorExponent) - rescaleRadiometry(anchor.values.x, -predictorExponent),
        rescaleRadiometry(pair.y, -responseExponent) - rescaleRadiometry(anchor.values.y, -responseExponent)
      );
      record = BalanceRecord(1u, vec4<f32>(centered, 0.0, 0.0));
    }`,residual:`if (sourceIndex != reference && fitStatus[fitStatusOffset + fit] == ${D.success}u) {
      let prediction = applyBalance(pair.x, readTransform(fit));
      record.count = 1u;
      if (prediction != UNREPRESENTABLE_RADIOMETRY) {
        let error = radiometryMultiplyAdd(splitRadiometry(-1.0), splitRadiometry(pair.y),
          splitRadiometry(bitcast<f32>(prediction)));
        record.values = vec4<f32>(abs(error.fraction), f32(error.exponent),
          select(1.0, 0.0, error.fraction == 0.0), 0.0);
      } else {
        record.values.w = 1.0;
      }
    }`};return`let cell = item;
  ${S}
  if (reference != INVALID_REFERENCE) {
    ${C}
    if (eligible[eligibleOffset + sourceCell] != 0u && eligible[eligibleOffset + referenceCell] != 0u) {
      let pair = vec2<f32>(packedValues[packedValuesOffset + bandOffset + sourceCell],
        packedValues[packedValuesOffset + bandOffset + referenceCell]);
      ${t[e]}
    }
  }`}}var V=`struct BalanceRecord { count: u32, values: vec4<f32> }`;function H(e){return`fn read_${e}(recordIndex: u32) -> BalanceRecord {
  let base = ${e}Offset + recordIndex * ${B}u;
  return BalanceRecord(${e}[base], bitcast<vec4<f32>>(
    vec4<u32>(${e}[base + 1u], ${e}[base + 2u], ${e}[base + 3u], ${e}[base + 4u])));
}`}var U=`fn readTransform(fit: u32) -> vec2<f32> {
  let base = coefficientsOffset + 2u * fit;
  return vec2<f32>(coefficients[base], coefficients[base + 1u]);
}
fn applyBalance(value: f32, transform: vec2<f32>) -> u32 {
  if (transform.x == 1.0 && (bitcast<u32>(transform.y) & 0x7fffffffu) == 0u) { return bitcast<u32>(value); }
  return encodeRadiometry(radiometryMultiplyAdd(
    splitRadiometry(transform.x), splitRadiometry(value), splitRadiometry(transform.y)));
}`,W=`fn mergeRecords(left: BalanceRecord, right: BalanceRecord) -> BalanceRecord {
  if (left.count == 0u) { return right; }
  if (right.count == 0u) { return left; }
  let magnitude = bitcast<vec2<f32>>(max(bitcast<vec2<u32>>(left.values.zw), bitcast<vec2<u32>>(right.values.zw)));
  return BalanceRecord(left.count + right.count, vec4<f32>(left.values.xy, magnitude));
}`,G=`fn mergeRecords(left: BalanceRecord, right: BalanceRecord) -> BalanceRecord {
  if (left.count == 0u) { return right; }
  if (right.count == 0u) { return left; }
  let count = left.count + right.count;
  let rightFraction = f32(right.count) / f32(count);
  let crossWeight = f32(left.count) * rightFraction;
  let difference = right.values.xy - left.values.xy;
  let means = left.values.xy + difference * rightFraction;
  let moments = left.values.zw + right.values.zw + (difference.x * difference) * crossWeight;
  return BalanceRecord(count, vec4<f32>(means, moments));
}`,K=`fn mergeRecords(left: BalanceRecord, right: BalanceRecord) -> BalanceRecord {
  if (left.count == 0u) { return right; }
  if (right.count == 0u) { return left; }
  let count = left.count + right.count;
  if (left.values.w != 0.0 || right.values.w != 0.0) {
    return BalanceRecord(count, vec4<f32>(0.0, 0.0, 0.0, 1.0));
  }
  let leftMagnitude = left.values.xy;
  let rightMagnitude = right.values.xy;
  if (leftMagnitude.x == 0.0 && rightMagnitude.x == 0.0) {
    return BalanceRecord(count, vec4<f32>(0.0));
  }
  let leftLarger = rightMagnitude.x == 0.0 ||
    (leftMagnitude.x != 0.0 && (leftMagnitude.y > rightMagnitude.y ||
      (leftMagnitude.y == rightMagnitude.y && leftMagnitude.x >= rightMagnitude.x)));
  let scale = select(rightMagnitude, leftMagnitude, leftLarger);
  let shifts = vec2<i32>(i32(leftMagnitude.y - scale.y), i32(rightMagnitude.y - scale.y));
  // A zero magnitude needs no scale. Skip magnitudes whose squares underflow at this scale.
  var ratios = vec2<f32>(0.0);
  if (leftMagnitude.x != 0.0 && shifts.x >= -63) { ratios.x = ldexp(leftMagnitude.x / scale.x, shifts.x); }
  if (rightMagnitude.x != 0.0 && shifts.y >= -63) { ratios.y = ldexp(rightMagnitude.x / scale.x, shifts.y); }
  let fractions = vec2<f32>(f32(left.count), f32(right.count)) / f32(count);
  let normalized = dot(fractions * ratios * ratios, vec2<f32>(left.values.z, right.values.z));
  return BalanceRecord(count, vec4<f32>(scale, normalized, 0.0));
}`,q=`
const UNREPRESENTABLE_RADIOMETRY: u32 = 0x7fc00000u;
struct ScaledRadiometry { fraction: f32, exponent: i32 }
fn splitRadiometry(value: f32) -> ScaledRadiometry {
  let bits = bitcast<u32>(value);
  let sign = bits & 0x80000000u;
  let biasedExponent = (bits >> 23u) & 255u;
  let fractionBits = bits & 0x7fffffu;
  if (biasedExponent != 0u) {
    return ScaledRadiometry(bitcast<f32>(sign | 0x3f000000u | fractionBits), i32(biasedExponent) - 126);
  }
  if (fractionBits == 0u) { return ScaledRadiometry(0.0, 0); }
  let leading = countLeadingZeros(fractionBits) - 8u;
  let normalized = (fractionBits << leading) & 0x7fffffu;
  return ScaledRadiometry(bitcast<f32>(sign | 0x3f000000u | normalized), -125 - i32(leading));
}
fn normalizeRadiometry(fraction: f32, exponent: i32) -> ScaledRadiometry {
  let parts = splitRadiometry(fraction);
  if (parts.fraction == 0.0) { return parts; }
  return ScaledRadiometry(parts.fraction, exponent + parts.exponent);
}
fn encodeRadiometry(value: ScaledRadiometry) -> u32 {
  let bits = bitcast<u32>(value.fraction);
  let sign = bits & 0x80000000u;
  let fractionBits = bits & 0x7fffffu;
  if (value.fraction == 0.0 || value.exponent < -149) { return sign; }
  if (value.exponent > 128) { return UNREPRESENTABLE_RADIOMETRY; }
  if (value.exponent >= -125) {
    return sign | (u32(value.exponent + 126) << 23u) | fractionBits;
  }
  let shift = u32(-125 - value.exponent);
  let significand = 0x800000u | fractionBits;
  let retained = significand >> shift;
  let remainder = significand & ((1u << shift) - 1u);
  let halfway = 1u << (shift - 1u);
  let roundUp = remainder > halfway || (remainder == halfway && (retained & 1u) != 0u);
  return sign | (retained + select(0u, 1u, roundUp));
}
fn rescaleRadiometry(value: f32, exponent: i32) -> f32 {
  let parts = splitRadiometry(value);
  return bitcast<f32>(encodeRadiometry(ScaledRadiometry(parts.fraction, parts.exponent + exponent)));
}
// Signed fractions are normal and have biased exponent 126. The guarded shifts keep them normal.
fn alignRadiometryFraction(fraction: f32, shift: i32) -> f32 {
  return bitcast<f32>(bitcast<u32>(fraction) - (u32(-shift) << 23u));
}
fn radiometryMultiplyAdd(first: ScaledRadiometry, second: ScaledRadiometry, addend: ScaledRadiometry) -> ScaledRadiometry {
  if (first.fraction == 0.0 || second.fraction == 0.0) { return addend; }
  let productExponent = first.exponent + second.exponent;
  if (addend.fraction == 0.0) {
    return normalizeRadiometry(first.fraction * second.fraction, productExponent);
  }
  let commonExponent = max(productExponent, addend.exponent);
  let productShift = productExponent - commonExponent;
  let addendShift = addend.exponent - commonExponent;
  if (productShift < -125) { return addend; }
  if (addendShift < -125) {
    return normalizeRadiometry(first.fraction * second.fraction, productExponent);
  }
  let fraction = fma(alignRadiometryFraction(first.fraction, productShift), second.fraction,
    alignRadiometryFraction(addend.fraction, addendShift));
  return normalizeRadiometry(fraction, commonExponent);
}
`,J=8,Y=`0x${ne.toString(16)}u`;function X(e){return e.storage.kind===`buffer`&&e.format===`float32`&&e.scale===void 0&&e.offset===void 0&&e.noDataValue===void 0}function ae(e,t,n){let r=t.sources.length,i=t.output.values.length,a=t.balance?re(e,n,r*i):void 0,o=t.sources.flatMap(e=>[...e.bands,...e.quality?[e.quality]:[],...e.edgeDistance?[e.edgeDistance]:[]]),s=o.filter(e=>!X(e)),c=s.length,l=s.filter(e=>e.storage.kind===`buffer`);return{cellCount:n,balance:a,conversion:{buffer:l.length>0,texture:s.some(e=>e.storage.kind===`texture`),bufferBindingCount:l.some(e=>e.validity)?4:3},scratchByteLengths:{"packed mosaic values":n*r*i*4,"packed mosaic eligibility":n*r*4,"packed mosaic quality and edge distance":n*r*8,"mosaic selected sources":n*4,...c?{"canonical band values and validity":n*4}:{},...a?.scratchByteLengths},estimatedCommandNodeCount:r+o.length+c*1+1+i+(a?.estimatedCommandNodeCount??0)}}function oe(e,t,n,r){let{buffer:i,texture:a,bufferBindingCount:o}=r.conversion;if(!i&&!a)return;let s=e.limits;c(t,`grid.width conversion workgroups`,Math.ceil(n.width/J),s.maxComputeWorkgroupsPerDimension,`maxComputeWorkgroupsPerDimension`),c(t,`grid.height conversion workgroups`,Math.ceil(n.height/J),s.maxComputeWorkgroupsPerDimension,`maxComputeWorkgroupsPerDimension`),c(t,`conversion workgroup width`,J,s.maxComputeWorkgroupSizeX),c(t,`conversion workgroup height`,J,s.maxComputeWorkgroupSizeY),c(t,`conversion workgroup invocations`,J**2,s.maxComputeInvocationsPerWorkgroup),i&&(c(t,`conversion workgroup storage bytes`,512,s.maxComputeWorkgroupStorageSize),c(t,`conversion storage bindings`,o,s.maxStorageBuffersPerShaderStage))}function se(e,t,n,i){let{grid:a,rule:o,output:s,parameters:c}=n,{cellCount:l}=i,u=n.sources.length,d=u*l,f=r(e,`${t}-values`,`float32`,d*s.values.length),p=r(e,`${t}-eligible`,`uint32`,d),m=r(e,`${t}-quality-and-edge-distance`,`float32`,d*2),g=r(e,`${t}-selected`,`uint32`,l),_=[];for(let[r,i]of n.sources.entries()){let n=`${t}-source-${r}`,o=4+r*4,s=r*l;_.push(w(e,{id:`${n}-initialize`,operation:L,invocationCount:l,bindings:[...i.mask?[T(`clearMask`,i.mask)]:[],T(`parameters`,c),T(`eligible`,p,!0),T(`auxiliary`,m,!0)],declarations:`${E}
fn isPixelEndpoint(value: f32, maximum: u32) -> bool {
  return finite(value) && value >= 0.0 && value <= f32(maximum) && floor(value) == value;
}`,body:`let column = index % ${a.width}u;
let row = index / ${a.width}u;
let observation = ${s}u + index;
var edgeDistance = 0.0;
var keep = false;
let bounds = parametersOffset + ${o}u;
let left = parameters[bounds];
let top = parameters[bounds + 1u];
let right = parameters[bounds + 2u];
let bottom = parameters[bounds + 3u];
if (isPixelEndpoint(left, ${a.width}u) && isPixelEndpoint(right, ${a.width}u) &&
    isPixelEndpoint(top, ${a.height}u) && isPixelEndpoint(bottom, ${a.height}u)) {
  if (column >= u32(left) && column < u32(right) && row >= u32(top) && row < u32(bottom)) {
    let horizontal = min(column - u32(left), u32(right) - 1u - column);
    let vertical = min(row - u32(top), u32(bottom) - 1u - row);
    edgeDistance = f32(min(horizontal, vertical)) + 0.5;
    keep = ${i.mask?`clearMask[clearMaskOffset + index] != 0u`:`true`};
  }
}
eligible[eligibleOffset + observation] = select(0u, 1u, keep);
auxiliary[auxiliaryOffset + 2u * observation] = 0.0;
auxiliary[auxiliaryOffset + 2u * observation + 1u] = edgeDistance;`}));for(let[e,t]of i.bands.entries()){let r=e*d+s;v(t,`${n}-band-${e}`,[T(`packedValues`,f,!0),T(`eligible`,p,!0)],`
packedValues[packedValuesOffset + ${r}u + index] = value;
if (!usable) { eligible[eligibleOffset + ${s}u + index] = 0u; }`)}i.quality&&v(i.quality,`${n}-quality`,[T(`auxiliary`,m,!0)],`auxiliary[auxiliaryOffset + 2u * (${s}u + index)] = select(missing(), value, usable);`),i.edgeDistance&&v(i.edgeDistance,`${n}-edge-distance`,[T(`auxiliary`,m,!0)],`let distanceBits = bitcast<u32>(value);
auxiliary[auxiliaryOffset + 2u * (${s}u + index) + 1u] =
  bitcast<f32>(select(0u, distanceBits, usable && distanceBits < 0x7f800000u));`)}n.balance&&s.balance&&i.balance&&_.push(...ie(e,t,{values:f,eligible:p},c,s.balance,l,u,s.values.length,i.balance)),_.push(w(e,{id:`${t}-select`,operation:L,variant:o.kind,invocationCount:l,bindings:[T(`eligible`,p),...o.kind===`highest-quality`?[T(`auxiliary`,m)]:[],...o.kind===`closest-date`?[{...T(`dates`,o.dates),type:`u32`},{...T(`parameters`,c),type:`u32`}]:[],...o.kind===`median`?[T(`packedValues`,f)]:[],T(`winners`,s.sourceIndex,!0),T(`validity`,s.validity,!0),T(`selected`,g,!0)],declarations:`${E}
${o.kind===`median`?Z(u,l,0):``}
${o.kind===`closest-date`?le:``}`,body:ue(o.kind,u,l)}));for(let[n,r]of s.values.entries()){let i=n*d;_.push(w(e,{id:`${t}-write-band-${n}`,operation:L,variant:o.kind,invocationCount:l,bindings:[T(`packedValues`,f),T(`auxiliary`,m),T(`winners`,s.sourceIndex),T(`selected`,g),T(`parameters`,c),T(`destination`,r,!0)],declarations:`${E}
${ce}
${x}
${o.kind===`median`?Z(u,l,i):``}
fn getBandValue(sourceIndex: u32, cell: u32) -> f32 {
  return packedValues[packedValuesOffset + ${i}u + sourceIndex * ${l}u + cell];
}
fn getClampedDistance(observation: u32, cell: u32, width: u32) -> u32 {
  let distance = auxiliary[auxiliaryOffset + 2u * (observation * ${l}u + cell) + 1u];
  return min(bitcast<u32>(distance), width);
}
fn getRelativeWeight(distance: u32, maximumDistance: u32) -> f32 {
  if (distance == maximumDistance) { return 1.0; }
  // Subnormal distances share the same unit, 2^-149. Divide the encoded integers.
  if (maximumDistance < 0x800000u) { return f32(distance) / f32(maximumDistance); }
  // Keep the divisor in WGSL's specified range by scaling the exponent of both terms.
  if (maximumDistance > 0x7e800000u) {
    if (distance < 0x01800000u) { return 0.0; }
    return bitcast<f32>(distance - 0x01000000u) / bitcast<f32>(maximumDistance - 0x01000000u);
  }
  return bitcast<f32>(distance) / bitcast<f32>(maximumDistance);
}
fn blendSignedValues(cell: u32, validSources: u32, width: u32, maximumDistance: u32, maximumMagnitude: u32) -> f32 {
  // At most 16 terms. Scale large values by an exact power of two to leave room for their sum.
  let scaleDown = maximumMagnitude >= 0x7d800000u; // 2^124
  let scale = select(1.0, 0.0625, scaleDown);
  var numerator = vec2<f32>(0.0);
  var denominator = vec2<f32>(0.0);
  for (var other = 0u; other < ${u}u; other++) {
    if ((validSources & (1u << other)) == 0u) { continue; }
    let weight = getRelativeWeight(getClampedDistance(other, cell, width), maximumDistance);
    let contribution = (getBandValue(other, cell) * scale) * weight;
    numerator = addCompensatedValue(numerator, contribution);
    denominator = addCompensatedValue(denominator, weight);
  }
  let limit = bitcast<f32>(maximumMagnitude) * scale;
  // The weighted mean cannot exceed the largest input magnitude. Enforce the bound before rescaling.
  let mean = clamp(getCompensated(numerator) / getCompensated(denominator), -limit, limit);
  return mean * select(1.0, 16.0, scaleDown);
}`,body:`let winner = winners[winnersOffset + index];
if (winner == ${Y}) { destination[destinationOffset + index] = missing(); return; }
let validSources = selected[selectedOffset + index];
${o.kind===`median`?`let pair = getMiddleValues(index, validSources); var value = interpolate(pair.x, pair.y, 0.5);`:`var value = getBandValue(winner, index);`}
let width = bitcast<u32>(parameters[parametersOffset]);
if (width > 0u && width < 0x7f800000u) {
  var maximumDistance = 0u;
  var greatestWeightSource = 0u;
  var withinFeatherWidth = false;
  var maximumMagnitude = 0u;
  var valueSigns = 0u;
  for (var other = 0u; other < ${u}u; other++) {
    if ((validSources & (1u << other)) == 0u) { continue; }
    let distance = getClampedDistance(other, index, width);
    withinFeatherWidth = withinFeatherWidth || distance < width;
    if (distance > maximumDistance) {
      maximumDistance = distance;
      greatestWeightSource = other;
    }
    if (distance > 0u) {
      let bits = bitcast<u32>(getBandValue(other, index));
      let magnitude = bits & 0x7fffffffu;
      if (magnitude > 0u) {
        maximumMagnitude = max(maximumMagnitude, magnitude);
        valueSigns = valueSigns | select(1u, 2u, bits >= 0x80000000u);
      }
    }
  }
  if (withinFeatherWidth && maximumDistance > 0u) {
    if (valueSigns == 3u) {
      // Opposing contributions can cancel. Preserve small terms until after the sum.
      value = blendSignedValues(index, validSources, width, maximumDistance, maximumMagnitude);
    } else {
      // With a single sign, the existing convex interpolation stays in range even near maxFloat32.
      // The largest clamped distance gives its source unit weight, keeping the sum away from zero.
      var weightSum = 1.0;
      value = getBandValue(greatestWeightSource, index);
      for (var other = 0u; other < ${u}u; other++) {
        if (other == greatestWeightSource || (validSources & (1u << other)) == 0u) { continue; }
        let weight = getRelativeWeight(getClampedDistance(other, index, width), maximumDistance);
        let contribution = getBandValue(other, index);
        weightSum += weight;
        value = interpolate(value, contribution, weight / weightSum);
      }
    }
  }
}
destination[destinationOffset + index] = value;`}))}return _;function v(t,n,r,i){let o=X(t)?t:(()=>{let r=h(e,n,t,a,!0);return _.push(...r.nodes),r.band})();_.push(w(e,{id:`${n}-pack`,operation:L,invocationCount:l,bindings:[T(`bandValues`,o.storage.values),...o.validity?[T(`bandValidity`,o.validity)]:[],...r],declarations:E,body:`let value = bandValues[bandValuesOffset + index];
let usable = finite(value)${o.validity?` && bandValidity[bandValidityOffset + index] != 0u`:``};
${i}`}))}}var ce=`// A convex combination without subtracting opposite extreme values.
fn interpolate(first: f32, second: f32, weight: f32) -> f32 {
  if (weight == 0.0) { return first; }
  if (weight == 1.0) { return second; }
  if ((first >= 0.0) == (second >= 0.0)) { return first + (second - first) * weight; }
  return first * (1.0 - weight) + second * weight;
}`,le=`
fn dateOrder(bits: u32) -> u32 {
  let magnitude = bits & 0x7fffffffu;
  if ((bits & 0x80000000u) != 0u) { return 0x80000000u - magnitude; }
  return 0x80000000u + magnitude;
}

// Base-2^24 digit of a binary32 magnitude expressed in units of 2^-149.
fn dateMagnitudeDigit(bits: u32, digit: u32, doubled: u32) -> u32 {
  let biasedExponent = (bits >> 23u) & 255u;
  let shift = max(1u, biasedExponent) - 1u + doubled;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, biasedExponent != 0u);
  let digitBit = digit * 24u;
  if (digitBit >= shift) {
    if (digitBit - shift < 24u) { return significand >> (digitBit - shift); }
  } else if (shift - digitBit < 24u) {
    return (significand << (shift - digitBit)) & 0xffffffu;
  }
  return 0u;
}

// Across the center compare candidate + incumbent with 2 * center. Add the positive and
// negative magnitudes separately, carrying upward; the highest distinct digit decides.
// Twelve 24-bit digits cover the full binary32 exponent range, including a doubled date.
fn compareDateMidpoint(candidate: u32, incumbent: u32, center: u32) -> i32 {
  let candidateNegative = candidate >= 0x80000000u;
  let incumbentNegative = incumbent >= 0x80000000u;
  let centerNegative = center < 0x80000000u; // Subtract the doubled center.
  var positiveCarry = 0u;
  var negativeCarry = 0u;
  var comparison = 0i;
  for (var digit = 0u; digit < 12u; digit++) {
    let candidateDigit = dateMagnitudeDigit(candidate, digit, 0u);
    let incumbentDigit = dateMagnitudeDigit(incumbent, digit, 0u);
    let centerDigit = dateMagnitudeDigit(center, digit, 1u);
    let positive = positiveCarry + select(candidateDigit, 0u, candidateNegative) +
      select(incumbentDigit, 0u, incumbentNegative) + select(centerDigit, 0u, centerNegative);
    let negative = negativeCarry + select(0u, candidateDigit, candidateNegative) +
      select(0u, incumbentDigit, incumbentNegative) + select(0u, centerDigit, centerNegative);
    // At most three 24-bit terms and a carry of two: the u32 sums cannot overflow.
    positiveCarry = positive >> 24u;
    negativeCarry = negative >> 24u;
    let positiveDigit = positive & 0xffffffu;
    let negativeDigit = negative & 0xffffffu;
    if (positiveDigit != negativeDigit) {
      comparison = select(-1i, 1i, positiveDigit > negativeDigit);
    }
  }
  return comparison;
}
fn isDateFinite(bits: u32) -> bool {
  return (bits & 0x7f800000u) != 0x7f800000u;
}
fn isCloser(candidateDate: u32, incumbentDate: u32, centerDate: u32) -> bool {
  let candidate = dateOrder(candidateDate);
  let incumbent = dateOrder(incumbentDate);
  let center = dateOrder(centerDate);
  if (candidate <= center && incumbent <= center) { return candidate > incumbent; }
  if (candidate >= center && incumbent >= center) { return candidate < incumbent; }
  let midpointOrder = compareDateMidpoint(candidateDate, incumbentDate, centerDate);
  if (candidate < incumbent) { return midpointOrder > 0i; }
  return midpointOrder < 0i;
}`;function Z(e,t,n){return`fn getMiddleValues(cell: u32, validSources: u32) -> vec2<f32> {
  var ordered: array<f32, ${e}>;
  var count = 0u;
  for (var observation = 0u; observation < ${e}u; observation++) {
    if ((validSources & (1u << observation)) == 0u) { continue; }
    let value = packedValues[packedValuesOffset + ${n}u + observation * ${t}u + cell];
    var position = count;
    for (var insertion = 0u; insertion < ${e}u; insertion++) {
      if (position == 0u) { break; }
      let previous = ordered[position - 1u];
      if (previous <= value) { break; }
      ordered[position] = previous;
      position--;
    }
    ordered[position] = value;
    count++;
  }
  return vec2<f32>(ordered[(count - 1u) / 2u], ordered[count / 2u]);
}`}function ue(e,t,n){return`var validSources = 0u;
var winner = ${Y};
var bestScore = ${e===`closest-date`?`0u`:`0.0`};
${e===`closest-date`?`let centerDate = parameters[parametersOffset + 1u];`:``}
for (var candidate = 0u; candidate < ${t}u; candidate++) {
  let observation = candidate * ${n}u + index;
  if (eligible[eligibleOffset + observation] == 0u) { continue; }
  ${e===`highest-quality`?`let score = auxiliary[auxiliaryOffset + 2u * observation]; if (!finite(score)) { continue; }`:e===`closest-date`?`let score = dates[datesOffset + candidate]; if (!isDateFinite(centerDate) || !isDateFinite(score)) { continue; }`:`let score = 0.0;`}
  validSources |= 1u << candidate;
  if (winner == ${Y} || ${e===`highest-quality`?`score > bestScore`:e===`closest-date`?`isCloser(score, bestScore, centerDate)`:`false`}) { winner = candidate; bestScore = score; }
}
${e===`median`?`if (validSources != 0u) {
  let pair = getMiddleValues(index, validSources);
  for (var candidate = 0u; candidate < ${t}u; candidate++) {
    if ((validSources & (1u << candidate)) == 0u) { continue; }
    let value = packedValues[packedValuesOffset + candidate * ${n}u + index];
    if (value == pair.x || value == pair.y) { winner = candidate; break; }
  }
}`:``}
winners[winnersOffset + index] = winner;
validity[validityOffset + index] = select(0u, 1u, winner != ${Y});
selected[selectedOffset + index] = validSources;`}var de={encodings:[`float32-relative`]},fe=class{id;estimatedCommandNodeCount;props;plan;inputViews;outputViews;bands;constructor(t){let r=t.sources,a=r.length,o={get id(){return t.id??`raster-mosaic`},contributor:`GPURasterMosaic`};l(o,`sources.length`,a,1,16);let d=Object.freeze(Array.from({length:a},(e,t)=>r[t])),f=o.id,p=i(t,[`grid`,`rule`,`parameters`,`balance`,`output`]);this.id=f;let h=C(p.grid),_=S(f,h);l(f,`grid cellCount`,_,1,F),e(f,h.pixelInterpretation===`area`||h.pixelInterpretation===`point`,`grid.pixelInterpretation must be area or point`);let b=pe(p.rule);e(f,[`first-valid`,`highest-quality`,`closest-date`,`median`].includes(b.kind),`rule.kind must be first-valid, highest-quality, closest-date or median`),b.kind===`closest-date`&&(e(f,!!b.temporalContext,`rule.temporalContext must declare a relative float32 date axis`),n(`${f} rule.temporalContext`,b.temporalContext,de),v(f,{"rule.dates":b.dates},{"rule.dates":[`float32`]}),s(f,`rule.dates`,b.dates,d.length));let x=he(f,p.output),w=x.values.length;l(f,`output.values.length`,w,1,16),c(f,`packed cellCount times source count times band count`,_*d.length*w,4294967295);let T=Object.freeze(d.map((e,t)=>ge(f,e,t,h,_,w,b.kind))),E=p.balance??!1;e(f,typeof E==`boolean`,`balance must be a boolean`),e(f,E===!!x.balance,`output.balance must be supplied exactly when balance is enabled`),v(f,{parameters:p.parameters,output:x},{parameters:[`float32`],"output.validity":[`uint32`],"output.sourceIndex":[`uint32`],...x.balance?{"output.balance.coefficients":[`float32`],"output.balance.overlapCounts":[`uint32`],"output.balance.residual":[`float32`],"output.balance.status":[`uint32`]}:{}}),y(p.parameters,68,f,`parameters`),y(x.validity,_,f,`output.validity`),y(x.sourceIndex,_,f,`output.sourceIndex`);for(let[e,t]of x.values.entries()){let n=`output.values.${e}`;v(f,{[n]:t},{[n]:[`float32`]}),y(t,_,f,n)}if(x.balance)for(let[e,t]of Object.entries(x.balance))s(f,`output.balance.${e}`,t,T.length*w*(e===`coefficients`?2:1));this.props=Object.freeze({...p,grid:h,sources:T,rule:b,balance:E,output:x}),this.bands=T.flatMap(e=>[...e.bands,...e.quality?[e.quality]:[],...e.edgeDistance?[e.edgeDistance]:[]]),this.inputViews=[p.parameters,...b.kind===`closest-date`?[b.dates]:[],...T.flatMap(e=>e.mask?[e.mask]:[]),...this.bands.flatMap(g)],this.outputViews=[...x.values,x.validity,x.sourceIndex,...Object.values(x.balance??{})],m(f,this.outputViews,this.inputViews),this.plan=ae(f,this.props,_),this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount,u(f,this.estimatedCommandNodeCount)}getCommandNodes(e){let t=[...this.inputViews,...this.outputViews];o(this.id,e,t);for(let t of this.bands)t.storage.kind===`texture`&&p(this.id,e,t,[]);return b(e,this.id,t,this.plan.scratchByteLengths),oe(e.device,this.id,this.props.grid,this.plan),se(e,this.id,this.props,this.plan)}};function pe(e){let t=i(e,[`kind`]);if(t.kind!==`closest-date`)return Object.freeze({kind:t.kind});let n=i(e,[`dates`,`temporalContext`]);if(!n.temporalContext)return Object.freeze({kind:t.kind,...n});let r=i(n.temporalContext,[`unit`,`epoch`,`encoding`,`axis`,`timeZone`]),a=r.axis&&me(r.axis);return Object.freeze({kind:t.kind,dates:n.dates,temporalContext:Object.freeze({...r,axis:a})})}function me(e){let{kind:t}=i(e,[`kind`]);if(t!==`regular`)return Object.freeze({kind:t});let{step:n}=i(e,[`step`]);return Object.freeze({kind:t,step:n&&typeof n==`object`?i(n,[`calendarUnit`,`interval`]):n})}function he(e,t){let n=i(t,[`values`,`validity`,`sourceIndex`,`balance`]),r=n.balance&&a(e,n.balance,[`coefficients`,`overlapCounts`,`residual`,`status`],`output.balance`);return Object.freeze({...n,values:Object.freeze([...n.values]),balance:r})}function ge(n,r,a,o,c,l,u){let p=`sources.${a}`,m=i(r,[`bands`,`mask`,`quality`,`edgeDistance`]),h=[...m.bands];e(n,h.length===l,`${p}.bands must contain ${l} bands to match output.values`),e(n,u!==`highest-quality`||!!m.quality,`${p}.quality must be supplied for the highest-quality rule`),m.mask&&(v(n,{[`${p}.mask`]:m.mask},{[`${p}.mask`]:[`uint32`]}),y(m.mask,c,n,`${p}.mask`));function g(r,i){let a=f(r);e(n,a.storage.kind===`buffer`||a.storage.kind===`texture`,`${i}.storage.kind must be buffer or texture`),_(n,i,a),a.validity&&s(n,`${i}.validity`,a.validity,c),a.storage.kind===`buffer`?(s(n,`${i}.storage.values`,a.storage.values,c),new t({id:`${n} ${i}`,metadata:o,bands:[a]})):d(`${n} ${i}`,a,o);for(let[t,r]of[[`scale`,a.scale],[`offset`,a.offset]])e(n,r===void 0||Number.isFinite(Math.fround(r)),`${i}.${t} must be finite when encoded as float32`);return Object.freeze(a)}return Object.freeze({...m,bands:Object.freeze(h.map((e,t)=>g(e,`${p}.bands.${t}`))),quality:u===`highest-quality`&&m.quality?g(m.quality,`${p}.quality`):void 0,edgeDistance:m.edgeDistance&&g(m.edgeDistance,`${p}.edgeDistance`)})}var Q=[{left:0,right:.57,gain:1,offset:0,cloud:[.36,.33],quality:.8},{left:.22,right:.8,gain:.9,offset:.25,cloud:[.65,.62],quality:.8},{left:.46,right:1,gain:1.2,offset:-.07,cloud:[.69,.36],quality:.9}],$=86400,_e=D({parameters:j,rebuildOn:[`rule`,`balance`],caption:`Near-infrared mosaic of three simulated acquisitions with cloud masks and exposure shifts.`,createInputs:({world:e})=>O(e,48),build(e,t,n){let{columns:r,rows:i,nearInfrared:a,red:o}=t,s=a.length,c=te(t),l=ee[n.rule],u=Q.map(({left:e,right:t})=>[Math.floor(e*r),0,Math.ceil(t*r),i]),d=Q.map((n,c)=>{let u=`source-${c}`,[d,f]=n.cloud,p=Uint32Array.from({length:s},(e,t)=>{let n=(t%r+.5)/r,a=(Math.floor(t/r)+.5)/i;return Number(((n-d)/.07)**2+((a-f)/.13)**2>=1)}),m=[a,o].map((r,i)=>M(e,t,`${u}-band-${i}`,r.map(e=>n.gain*e+n.offset)).band),h=l===`highest-quality`?M(e,t,`${u}-quality`,new Float32Array(s).fill(n.quality)).band:void 0;return{bands:m,mask:e.upload(`${u}-mask`,`uint32`,p).view,quality:h}}),f=l===`closest-date`?{kind:l,dates:e.upload(`dates`,`float32`,Float32Array.of(0,$,2*$)).view,temporalContext:{axis:{kind:`irregular`},encoding:`float32-relative`,epoch:0n,unit:`second`}}:{kind:l},p=e=>R(c,d.length,{pixelBounds:u,featherWidth:e,targetDate:$}),m=e.upload(`parameters`,`float32`,p(n.featherWidth)),h=e.allocate(`mosaic-nir`,`float32`,s),g=e.allocate(`mosaic-red`,`float32`,s),_=e.allocate(`validity`,`uint32`,s),v=e.allocate(`source-index`,`uint32`,s),y=d.length*d[0].bands.length,b=n.balance===1;return e.graph.add(new fe({grid:c,sources:d,rule:f,parameters:m.view,balance:b,output:{values:[h.view,g.view],validity:_.view,sourceIndex:v.view,balance:b?{coefficients:e.allocate(`coefficients`,`float32`,2*y).view,overlapCounts:e.allocate(`overlap-counts`,`uint32`,y).view,residual:e.allocate(`residual`,`float32`,y).view,status:e.allocate(`fit-status`,`uint32`,y).view}:void 0}})),{outputs:{nearInfraredOutput:h,sourceIndex:v},update:e=>m.write(p(e.featherWidth))}},interaction:A(j,{kind:`probe`,hint:`adjust seam feathering`,x:`featherWidth`,decorate(e,t,{inputs:n,outputs:r,world:i,peek:a}){let{column:o,row:s,index:c}=k(n.columns,n.rows,[0,0,i.width,i.height],t.x,t.y),l=a(r.sourceIndex)?.[c],u=l===void 0?``:l===4294967295?` · no data`:` · source ${l+1}`;return{glyphs:[P(n,i,o,s)],readout:`Feather ${e.featherWidth} px${u}`}}}),draw:({inputs:e,outputs:t})=>[N(e,t.nearInfraredOutput,{range:[0,.85]})]});export{_e as default};