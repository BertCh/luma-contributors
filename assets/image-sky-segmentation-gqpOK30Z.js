import{C as e,N as t,O as n,P as r,_ as i,j as a,v as o,w as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as l,g as u,n as d,r as f}from"./construction-snapshot-DoJVhTks.js";import{d as p,s as m,t as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as g,r as _}from"./wgsl-common-BKrfDSni.js";import{rt as v}from"./dist-DkmyNt-b.js";import{n as y,t as b}from"./gpu-convolution-BXEv7yJW.js";import{a as x,i as S,s as C}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as w}from"./gpu-reduction-3lRYdrui.js";import{n as T}from"./dense-solve-wgsl-TACaV1qx.js";import{t as E}from"./gpu-segmented-reduction-CKOHljCl.js";import{a as D,c as O,i as k,n as A,o as j,r as M,s as N,t as P}from"./u2netp-kernels-CKPzGMOC.js";import{r as F}from"./analysis-validation-error-CvcPbFHS.js";import{n as I}from"./safetensors-DOJLh7Eh.js";import{n as L}from"./define-run-CmSjKmXo.js";import{o as R,r as z,s as ee}from"./gestures-1xRYRQUE.js";import{gs as te}from"./entry-preview-BpX85BBF.js";var B=`
fn guideColour(pixel: u32, pixelCount: u32) -> vec3f {
  return vec3f(
    guide[guideOffset + pixel],
    guide[guideOffset + pixelCount + pixel],
    guide[guideOffset + 2u * pixelCount + pixel]
  );
}
`,V=`
override PIXEL_COUNT: u32;
`,H=`
let plane = index / PIXEL_COUNT;
let pixel = index % PIXEL_COUNT;
var value = getNaN();
if (guide[guideOffset + 3u * PIXEL_COUNT + pixel] != 0.0 && sourceIsValid(pixel)) {
  // Working around the guide midpoint bounds every colour product to a quarter.
  let colour = guideColour(pixel, PIXEL_COUNT) - vec3f(0.5);
  let signal = source[sourceOffset + pixel];
  if (isFiniteValue(signal)) {
    let scaledSignal = scaleSignal(signal);
    switch plane {
      case 0u: { value = colour.r; }
      case 1u: { value = colour.g; }
      case 2u: { value = colour.b; }
      case 3u: { value = scaledSignal; }
      case 4u: { value = colour.r * scaledSignal; }
      case 5u: { value = colour.g * scaledSignal; }
      case 6u: { value = colour.b * scaledSignal; }
      case 7u: { value = colour.r * colour.r; }
      case 8u: { value = colour.g * colour.g; }
      case 9u: { value = colour.b * colour.b; }
      case 10u: { value = colour.r * colour.g; }
      case 11u: { value = colour.r * colour.b; }
      default: { value = colour.g * colour.b; }
    }
  }
}
moments[momentsOffset + index] = value;
`,U=V+g+_+T(3)+`
fn moment(plane: u32, pixel: u32) -> f32 {
  return moments[momentsOffset + plane * PIXEL_COUNT + pixel];
}
`,W=`
var slope = vec3f(getNaN());
var intercept = getNaN();
let meanSignal = moment(3u, index);
let epsilon = parameters[parametersOffset];
if (isFiniteValue(meanSignal) && epsilon >= 1e-6 && epsilon <= 1e6) {
  let meanColour = vec3f(moment(0u, index), moment(1u, index), moment(2u, index));
  let meanProducts = vec3f(moment(4u, index), moment(5u, index), moment(6u, index));
  let squares = vec3f(moment(7u, index), moment(8u, index), moment(9u, index));
  // Products can round before window accumulation. A constant guide channel has
  // exactly zero covariance with the signal and all the other guide channels.
  let covariance = fma(-meanColour, vec3f(meanSignal), meanProducts);
  let variance = max(fma(-meanColour, meanColour, squares), vec3f(0.0)) + vec3f(epsilon);
  let redGreen = select(0.0, fma(-meanColour.r, meanColour.g, moment(10u, index)), redVaries && greenVaries);
  let redBlue = select(0.0, fma(-meanColour.r, meanColour.b, moment(11u, index)), redVaries && blueVaries);
  let greenBlue = select(0.0, fma(-meanColour.g, meanColour.b, moment(12u, index)), greenVaries && blueVaries);
  var matrix = array<f32, 9>(
    variance.r, redGreen, redBlue,
    redGreen, variance.g, greenBlue,
    redBlue, greenBlue, variance.b
  );
  var vector = array<f32, 3>(
    select(0.0, covariance.r, redVaries),
    select(0.0, covariance.g, greenVaries),
    select(0.0, covariance.b, blueVaries)
  );
  var factorization = factorDenseCholesky_3(&matrix, 3u, false, 0.0);
  if (solveDenseCholesky_3(&matrix, &factorization, &vector)) {
    let candidate = vec3f(vector[0], vector[1], vector[2]);
    let constantTerm = meanSignal - dot(candidate, meanColour);
    if (isFiniteValue(constantTerm)) {
      slope = candidate;
      intercept = constantTerm;
    }
  }
}
coefficients[coefficientsOffset + index] = slope.r;
coefficients[coefficientsOffset + PIXEL_COUNT + index] = slope.g;
coefficients[coefficientsOffset + 2u * PIXEL_COUNT + index] = slope.b;
coefficients[coefficientsOffset + 3u * PIXEL_COUNT + index] = intercept;
`,ne=`
fn predict(pixel: u32, pixelCount: u32) -> f32 {
  let slope = vec3f(
    coefficients[coefficientsOffset + pixel],
    coefficients[coefficientsOffset + pixelCount + pixel],
    coefficients[coefficientsOffset + 2u * pixelCount + pixel]
  );
  let intercept = coefficients[coefficientsOffset + 3u * pixelCount + pixel];
  return dot(slope, guideColour(pixel, pixelCount) - vec3f(0.5)) + intercept;
}
`,G=`
const GUIDED_MAGNITUDE_WORDS = 10u;
const GUIDED_SUM_WORDS = 11u;
struct GuidedSum {
  words: array<u32, 10>,
  count: u32,
}

fn addGuidedSums(left: GuidedSum, right: GuidedSum) -> GuidedSum {
  var result: GuidedSum;
  var carry = 0u;
  for (var word = 0u; word < GUIDED_MAGNITUDE_WORDS; word++) {
    let sum = left.words[word] + right.words[word];
    let total = sum + carry;
    carry = u32(sum < left.words[word] || total < sum);
    result.words[word] = total;
  }
  result.count = left.count + right.count;
  return result;
}

fn subtractGuidedSums(left: GuidedSum, right: GuidedSum) -> GuidedSum {
  var result: GuidedSum;
  var borrow = 0u;
  for (var word = 0u; word < GUIDED_MAGNITUDE_WORDS; word++) {
    let difference = left.words[word] - right.words[word];
    let total = difference - borrow;
    borrow = u32(left.words[word] < right.words[word] || difference < borrow);
    result.words[word] = total;
  }
  result.count = left.count - right.count;
  return result;
}
`,K=`
fn writeGuidedSum(index: u32, value: GuidedSum) {
  let first = resultOffset + index * GUIDED_SUM_WORDS;
  for (var word = 0u; word < GUIDED_MAGNITUDE_WORDS; word++) {
    result[first + word] = value.words[word];
  }
  result[first + GUIDED_MAGNITUDE_WORDS] = value.count;
}
`,re=`
fn readGuidedSum(index: u32) -> GuidedSum {
  let first = sourceOffset + index * GUIDED_SUM_WORDS;
  var value: GuidedSum;
  value.words[0] = source[first];
  value.words[1] = source[first + 1u];
  value.words[2] = source[first + 2u];
  value.words[3] = source[first + 3u];
  value.words[4] = source[first + 4u];
  value.words[5] = source[first + 5u];
  value.words[6] = source[first + 6u];
  value.words[7] = source[first + 7u];
  value.words[8] = source[first + 8u];
  value.words[9] = source[first + 9u];
  value.count = source[first + GUIDED_MAGNITUDE_WORDS];
  return value;
}
`,ie=G+K+g+`
override FIRST_SAMPLE: u32;
fn encodeGuidedSample(value: f32) -> GuidedSum {
  var result: GuidedSum;
  if (!isFiniteValue(value)) { return result; }
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 255u;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let shift = max(exponent, 1u) - 1u;
  let word = shift / 32u;
  let offset = shift % 32u;
  result.words[word] = significand << offset;
  if (offset != 0u) { result.words[word + 1u] = significand >> (32u - offset); }
  if ((bits >> 31u) != 0u) {
    var zero: GuidedSum;
    result = subtractGuidedSums(zero, result);
  }
  result.count = 1u;
  return result;
}
`,ae=G+re+K+`
override WIDTH: u32;
override HEIGHT: u32;
override VERTICAL: bool;
fn axisCoordinate(index: u32) -> u32 {
  return select(index % WIDTH, index / WIDTH % HEIGHT, VERTICAL);
}
fn axisStride() -> u32 { return select(1u, WIDTH, VERTICAL); }
fn axisLength() -> u32 { return select(WIDTH, HEIGHT, VERTICAL); }
`,oe=`
let coordinate = axisCoordinate(index);
let stride = axisStride();
let before = min(coordinate, RADIUS);
let after = min(axisLength() - 1u - coordinate, RADIUS);
let first = index - before * stride;
var total: GuidedSum;
for (var tap = 0u; tap < before + after + 1u; tap++) {
  total = addGuidedSums(total, readGuidedSum(first + tap * stride));
}
writeGuidedSum(index, total);
`,se=`
var total = readGuidedSum(index);
if (axisCoordinate(index) >= DISTANCE) {
  total = addGuidedSums(total, readGuidedSum(index - DISTANCE * axisStride()));
}
writeGuidedSum(index, total);
`,ce=`
let coordinate = axisCoordinate(index);
let stride = axisStride();
let right = min(axisLength() - 1u - coordinate, RADIUS);
var total = readGuidedSum(index + right * stride);
if (coordinate > RADIUS) {
  total = subtractGuidedSums(total, readGuidedSum(index - (RADIUS + 1u) * stride));
}
writeGuidedSum(index, total);
`,le=G+re+_+`
override FIRST_SAMPLE: u32;
fn guidedSumBit(value: GuidedSum, position: u32) -> u32 {
  return (value.words[position / 32u] >> (position % 32u)) & 1u;
}
fn guidedSumHasLowerBits(value: GuidedSum, position: u32) -> bool {
  let lastWord = position / 32u;
  for (var word = 0u; word < lastWord; word++) {
    if (value.words[word] != 0u) { return true; }
  }
  return (value.words[lastWord] & ((1u << (position % 32u)) - 1u)) != 0u;
}
fn guidedMean(total: GuidedSum) -> f32 {
  if (total.count == 0u) { return getNaN(); }
  let sign = total.words[9] & 0x80000000u;
  var magnitude = total;
  if (sign != 0u) {
    var zero: GuidedSum;
    magnitude = subtractGuidedSums(zero, total);
  }
  var leadingWord = 9u;
  while (leadingWord > 0u && magnitude.words[leadingWord] == 0u) { leadingWord--; }
  let leading = magnitude.words[leadingWord];
  if (leading == 0u) { return 0.0; }

  var position = leadingWord * 32u + firstLeadingBit(leading);
  var remainder = 0u;
  var significand = 0u;
  // At most 32 divisor bits and 24 significand bits are needed.
  loop {
    let doubled = (remainder << 1u) | guidedSumBit(magnitude, position);
    let quotientBit = (remainder >> 31u) != 0u || doubled >= total.count;
    remainder = doubled - select(0u, total.count, quotientBit);
    significand = (significand << 1u) | u32(quotientBit);
    if (significand >= 0x800000u || position == 0u) { break; }
    position--;
  }

  var nextBit = 0u;
  var sticky = false;
  if (position > 0u) {
    nextBit = guidedSumBit(magnitude, position - 1u);
    sticky = guidedSumHasLowerBits(magnitude, position - 1u);
  }
  let doubled = (remainder << 1u) | nextBit;
  if ((remainder >> 31u) != 0u || doubled > total.count ||
      (doubled == total.count && (sticky || (significand & 1u) != 0u))) {
    significand++;
  }
  if (significand == 0x1000000u) {
    significand >>= 1u;
    position++;
  }
  // At position zero the integer quotient can be subnormal or the first normal bin.
  if (significand < 0x800000u) { return bitcast<f32>(sign | significand); }
  let exponent = position + 1u;
  return bitcast<f32>(sign | (exponent << 23u) | (significand & 0x7fffffu));
}
`,ue=8388607,de=4294967295;function fe(e,t,n){F(e,!!n,`${t} must supply width and height`);let{width:r,height:a}=d(n,[`width`,`height`]);return i(e,`${t}.width`,r,1,ue),i(e,`${t}.height`,a,1,ue),{width:r,height:a,pixelCount:r*a}}function pe(e,t,r){F(e,t?.type===`webgpu`,`device must support WebGPU`);let{limits:i}=t;for(let t of[`maxComputeInvocationsPerWorkgroup`,`maxComputeWorkgroupSizeX`])n(e,`workgroup size`,256,i[t],`device.limits.${t}`);n(e,`storage bindings per pass`,r,i.maxStorageBuffersPerShaderStage,`device.limits.maxStorageBuffersPerShaderStage`),n(e,`workgroup scratch bytes`,1024,i.maxComputeWorkgroupStorageSize,`device.limits.maxComputeWorkgroupStorageSize`)}function q(e,t,r,i){n(e,`${r} dispatch workgroups`,i,t.limits.maxComputeWorkgroupsPerDimension**3,`device.limits.maxComputeWorkgroupsPerDimension cubed`)}function J(t,r,i,a){n(t,`${i} length`,a,de,`uint32 shader indexing`),e(r,t,i,4*a,`reduce raster or model dimensions`),n(t,`${i} buffer bytes`,4*a,r.limits.maxBufferSize,`device.limits.maxBufferSize`),q(t,r,i,Math.ceil(a/256))}function Y(r,i,o,s,c,l){a(s,[c],`${r} ${o}`,r);let d=s;t(r,o,d,l),F(r,(d.buffer.usage&v.STORAGE)!==0,`${o} buffer usage must include Buffer.STORAGE`),e(i,r,o,4*(d.length+u(d)),`reduce the bound view length`),n(r,`${o} buffer bytes`,d.buffer.byteLength,i.limits.maxBufferSize,`device.limits.maxBufferSize`)}function me(e,t,n,r,i,a){F(e,!!r,`${n} must supply a packed ${i} buffer band`);let{format:o,storage:s,validity:c,noDataValue:l,scale:u,offset:f}=d(r,[`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);F(e,o===i&&s?.kind===`buffer`,`${n} must be a packed ${i} buffer band`),F(e,l===void 0,`${n}.noDataValue must be omitted; use ${n}.validity`),F(e,u===void 0||u===1,`${n}.scale must be 1 or omitted`),F(e,f===void 0||f===0,`${n}.offset must be 0 or omitted`);let{values:p}=d(s,[`values`]);return Y(e,t,`${n}.storage.values`,p,i,a),c!==void 0&&Y(e,t,`${n}.validity`,c,`uint32`,a),{values:p,validity:c}}function he(e,t,n){if(n===void 0)return;F(e,typeof n==`object`&&!!n,`output.status must map complete to a scalar view`);let{complete:r}=f(e,n,[`complete`]);return r!==void 0&&Y(e,t,`output.status.complete`,r,`uint32`,1),r}var ge=8,_e=4;function ve(e,t,n,r,i){let{width:a,height:o}=n,s=a*o,c=[a,o].flatMap((e,t)=>{let n=Math.min(r,e-1);if(n===0)return[];let i=[];if(n>ge)for(let t=1;t<e;t*=2)i.push(t);return[{vertical:t===1,radius:n,scanDistances:i}]}),l=s*11,u=Math.floor(Math.min(t.limits.maxStorageBufferBindingSize,t.limits.maxBufferSize)/4),d=Math.max(1,Math.min(_e,i,Math.floor(Math.min(u,de)/l)));return c.length&&J(e,t,`guided filter window accumulator`,d*l),{width:a,height:o,pixelCount:s,planesPerBatch:d,planeCount:i,passes:c,commandNodeCount:c.length===0?0:Math.ceil(i/d)*(2+c.reduce((e,t)=>e+1+t.scanDistances.length,0))}}function ye(e,t,n,r,i){let{width:a,height:o,pixelCount:s,planesPerBatch:c,planeCount:u,passes:d}=n;if(!d.length)return r;let f=l(e,`${t}-means`,`float32`,r.length);for(let n=0;n<u;n+=c){let h=Math.min(c,u-n)*s,g=n*s,_=`${t}-planes-${n}`,v=l(e,`${_}-encoded`,`uint32`,h*11);i.push(m(e,{id:`${_}-encode`,operation:t,invocationCount:h,workgroupSize:256,constants:{FIRST_SAMPLE:g},declarations:ie,bindings:[p(`source`,r),p(`result`,v,`read_write`)],body:`writeGuidedSum(index, encodeGuidedSample(source[sourceOffset + FIRST_SAMPLE + index]));`}));let y=v;for(let{vertical:n,radius:r,scanDistances:s}of d){let c=`${_}-${n?`vertical`:`horizontal`}`,u={WIDTH:a,HEIGHT:o,VERTICAL:Number(n)};function d(n,r,a,o){let s=l(e,`${c}-${n}-sums`,`uint32`,y.length);i.push(m(e,{id:`${c}-${n}`,operation:t,invocationCount:h,workgroupSize:256,constants:{...u,[r]:a},declarations:ae+`override ${r}: u32;`,bindings:[p(`source`,y),p(`result`,s,`read_write`)],body:o})),y=s}for(let e of s)d(`prefix-${e}`,`DISTANCE`,e,se);d(`window`,`RADIUS`,r,s.length?ce:oe)}i.push(m(e,{id:`${_}-divide`,operation:t,invocationCount:h,workgroupSize:256,constants:{FIRST_SAMPLE:g},declarations:le,bindings:[p(`source`,y),p(`result`,f,`read_write`)],body:`result[resultOffset + FIRST_SAMPLE + index] = guidedMean(readGuidedSum(index));`}))}return f}var be=Math.fround(1e-6),xe=1e6;function Se(e=.001){return Ce(`raster-guided-filter`,e),Float32Array.of(e)}function Ce(e,t){c(e,`epsilon`,t,be,xe)}function we(e,t,n,r,a){let{width:o,height:s}=n;i(e,`radius`,r,0,Math.max(o,s)-1),Ce(e,a);let c=o*s;J(e,t,`guided filter moments`,13*c);let l=ve(e,t,n,r,13),u=ve(e,t,n,r,4),d=l.passes.flatMap(({vertical:e,radius:t})=>{let n=[];for(let r=0;r<t;){let i=Math.min(r+1,t-r);n.push({vertical:e,distance:i}),r+=i}return n});return{width:o,height:s,pixelCount:c,moments:l,coefficients:u,rangePasses:d,epsilon:a,commandNodeCount:2+l.commandNodeCount+u.commandNodeCount+(d.length?1+d.length:0)}}var Te=4096;function Ee(e,t,n,r,i,a,o,s){let{pixelCount:c}=n,u={PIXEL_COUNT:c},d=[],f=l(e,`${t}-moments`,`float32`,13*c);d.push(m(e,{id:`${t}-pack-moments`,operation:t,invocationCount:f.length,workgroupSize:256,constants:u,declarations:V+B+g+_+`fn sourceIsValid(pixel: u32) -> bool {
  return ${o?`validity[validityOffset + pixel] != 0u`:`true`};
}
fn scaleSignal(signal: f32) -> f32 {
  return ${s?`signal * select(1.0, 1.0 / f32(${Te}), signalScale[signalScaleOffset] != 0u)`:`signal`};
}`,bindings:[p(`guide`,r),p(`source`,i),...o?[p(`validity`,o)]:[],...s?[p(`signalScale`,s)]:[],p(`moments`,f,`read_write`)],body:H}));let h=n.rangePasses.length?De(e,t,n,f,d):void 0,v=ye(e,`${t}-moment`,n.moments,f,d),y=l(e,`${t}-coefficients`,`float32`,4*c);return d.push(m(e,{id:`${t}-solve-coefficients`,operation:t,invocationCount:c,workgroupSize:256,constants:u,declarations:U+(h?Oe:``),bindings:[p(`moments`,v),...h?[p(`ranges`,h)]:[],p(`parameters`,a),p(`coefficients`,y,`read_write`)],body:(h?`
let redVaries = guideVaries(index);
let greenVaries = guideVaries(PIXEL_COUNT + index);
let blueVaries = guideVaries(2u * PIXEL_COUNT + index);
`:`let redVaries = false; let greenVaries = false; let blueVaries = false;`)+W})),{nodes:d,coefficients:ye(e,`${t}-coefficient`,n.coefficients,y,d)}}function De(e,t,n,r,i){let{width:a,height:o,pixelCount:s,rangePasses:c}=n,u=l(e,`${t}-range-samples`,`float32`,6*s);i.push(m(e,{id:`${t}-pack-ranges`,operation:t,invocationCount:3*s,workgroupSize:256,declarations:g,bindings:[p(`moments`,r),p(`result`,u,`read_write`)],body:`
let colour = moments[momentsOffset + index];
let valid = isFiniteValue(colour);
result[resultOffset + 2u * index] = select(1.0, colour, valid);
result[resultOffset + 2u * index + 1u] = select(-1.0, colour, valid);
`}));for(let[n,{vertical:r,distance:d}]of c.entries()){let c=l(e,`${t}-range-${n}`,`float32`,u.length);i.push(m(e,{id:`${t}-expand-range-${n}`,operation:t,invocationCount:3*s,workgroupSize:256,declarations:ke,constants:{WIDTH:a,HEIGHT:o,VERTICAL:Number(r),DISTANCE:d},bindings:[p(`source`,u),p(`result`,c,`read_write`)],body:Ae})),u=c}return u}var Oe=`
fn guideVaries(i: u32) -> bool {
  return ranges[rangesOffset + 2u * i] < ranges[rangesOffset + 2u * i + 1u];
}
`,ke=`
override WIDTH: u32;
override HEIGHT: u32;
override VERTICAL: bool;
override DISTANCE: u32;
`,Ae=`
let position = select(index % WIDTH, index / WIDTH % HEIGHT, VERTICAL);
let last = select(WIDTH, HEIGHT, VERTICAL) - 1u;
let stride = select(1u, WIDTH, VERTICAL);
let left = index - min(position, DISTANCE) * stride;
let right = index + min(last - position, DISTANCE) * stride;
let centerWord = sourceOffset + 2u * index;
let leftWord = sourceOffset + 2u * left;
let rightWord = sourceOffset + 2u * right;
result[resultOffset + 2u * index] = min(source[centerWord], min(source[leftWord], source[rightWord]));
result[resultOffset + 2u * index + 1u] =
  max(source[centerWord + 1u], max(source[leftWord + 1u], source[rightWord + 1u]));
`;function je(e,t,n,r,i){if(!i)return[];let a=e.createDataView(n.buffer,{format:`uint32`,length:r,byteOffset:n.byteOffset}),o=l(e,`${t}-minimum-validity`,`uint32`,1);return[...new w({id:`${t}-reduce-validity`,input:a,output:o,operation:`min`}).getCommandNodes(e),m(e,{id:`${t}-publish-complete`,operation:t,invocationCount:1,workgroupSize:256,bindings:[p(`minimum`,o),p(`complete`,i,`read_write`)],body:`complete[completeOffset] = minimum[minimumOffset];`})]}var X=32;function Me(e,t,n,r,i,a){let o=[{inputWidth:i.width,inputHeight:i.height,outputWidth:a.width,outputHeight:i.height,vertical:!1},{inputWidth:a.width,inputHeight:i.height,outputWidth:a.width,outputHeight:a.height,vertical:!0}].flatMap(({inputWidth:i,inputHeight:a,outputWidth:o,outputHeight:s,vertical:c})=>{let l=c?a:i,u=c?s:o;if(l===u)return[];let d=r*o*s;J(e,t,`${n} ${c?`vertical`:`horizontal`} resize scratch`,d);let f=Math.min(l,Math.ceil(l/u)+1),p=[];for(let e=Math.ceil(f/X);e>1;e=Math.ceil(e/X))p.push(e);return p.length&&J(e,t,`${n} area resize partials`,d*p[0]),[{inputWidth:i,inputHeight:a,outputWidth:o,outputHeight:s,vertical:c,length:d,partialCounts:p}]});return{passes:o,commandNodeCount:o.reduce((e,t)=>e+1+t.partialCounts.length,0)}}function Z(e,t,n,r,i,a){let o=i;for(let i of r.passes){let r=`${t}-${n}-${i.vertical?`rows`:`columns`}`,{length:s,partialCounts:c}=i,u=c[0]??1,d={INPUT_WIDTH:i.inputWidth,INPUT_HEIGHT:i.inputHeight,OUTPUT_WIDTH:i.outputWidth,OUTPUT_HEIGHT:i.outputHeight,VERTICAL:Number(i.vertical)},f=c.length?l(e,`${r}-anchors`,`float32`,s):void 0,h=l(e,`${r}-samples`,`float32`,s*u);a.push(m(e,{id:r,operation:t,invocationCount:h.length,workgroupSize:256,declarations:Ne,constants:{...d,PARTIALS:u,TILE_TAPS:X},bindings:[p(`source`,o),...f?[p(`anchors`,f,`read_write`)]:[],p(`result`,h,`read_write`)],body:Pe(!!f)})),o=h;for(let[n,u]of c.entries()){let d=c[n+1]??1,h=d===1,g=l(e,`${r}-partials-${n}`,`float32`,s*d);a.push(m(e,{id:`${r}-reduce-${n}`,operation:t,invocationCount:g.length,workgroupSize:256,declarations:Fe+(h?`override SOURCE_SIZE: u32;`:``),constants:{...h?{SOURCE_SIZE:i.vertical?i.inputHeight:i.inputWidth}:{},INPUT_PARTIALS:u,OUTPUT_PARTIALS:d,TILE_TAPS:X},bindings:[p(`source`,o),...h?[p(`anchors`,f)]:[],p(`result`,g,`read_write`)],body:Ie+(h?`result[resultOffset + index] = anchors[anchorsOffset + index] + difference / f32(SOURCE_SIZE);`:`result[resultOffset + index] = difference;`)})),o=g}}return o}var Ne=`
override INPUT_WIDTH: u32;
override INPUT_HEIGHT: u32;
override OUTPUT_WIDTH: u32;
override OUTPUT_HEIGHT: u32;
override VERTICAL: bool;

fn resizeSourceSize() -> u32 { return select(INPUT_WIDTH, INPUT_HEIGHT, VERTICAL); }
fn resizeTargetSize() -> u32 { return select(OUTPUT_WIDTH, OUTPUT_HEIGHT, VERTICAL); }
fn resizeStride() -> u32 { return select(1u, INPUT_WIDTH, VERTICAL); }

fn resizeBase(sampleIndex: u32) -> u32 {
  let plane = sampleIndex / (OUTPUT_WIDTH * OUTPUT_HEIGHT);
  let column = sampleIndex % OUTPUT_WIDTH;
  let row = sampleIndex / OUTPUT_WIDTH % OUTPUT_HEIGHT;
  return plane * INPUT_WIDTH * INPUT_HEIGHT + select(row * INPUT_WIDTH, column, VERTICAL);
}

// Return the cell and remainder of coordinate * sourceSize / targetSize. Only the
// product with the fractional part can overflow. In the fallback, binary long
// division keeps each intermediate remainder below three times targetSize.
fn resizeStart(sampleIndex: u32) -> vec2u {
  let coordinate = select(sampleIndex % OUTPUT_WIDTH, sampleIndex / OUTPUT_WIDTH % OUTPUT_HEIGHT, VERTICAL);
  let targetSize = resizeTargetSize();
  let sourceSize = resizeSourceSize();
  let whole = coordinate * (sourceSize / targetSize);
  let fractional = sourceSize % targetSize;
  if (coordinate <= 0xffffffffu / max(fractional, 1u)) {
    let product = coordinate * fractional;
    return vec2u(whole + product / targetSize, product % targetSize);
  }
  var cell = 0u;
  var remainder = 0u;
  for (var bit = 1u << firstLeadingBit(coordinate); bit > 0u; bit >>= 1u) {
    let numerator = 2u * remainder + select(0u, fractional, (coordinate & bit) != 0u);
    cell = 2u * cell + numerator / targetSize;
    remainder = numerator % targetSize;
  }
  return vec2u(whole + cell, remainder);
}

override PARTIALS: u32;
override TILE_TAPS: u32;
`;function Pe(e){return`
let sampleIndex = index / PARTIALS;
let sourceSize = resizeSourceSize();
let targetSize = resizeTargetSize();
let base = sourceOffset + resizeBase(sampleIndex);
let stride = resizeStride();
let start = resizeStart(sampleIndex);
var value = 0.0;
if (sourceSize > targetSize) {
  // Footprint endpoints are in units of 1 / targetSize input cells.
  let endNumerator = start.y + sourceSize;
  let endCell = start.x + endNumerator / targetSize;
  let endRemainder = endNumerator % targetSize;
  let tileStart = start.x + index % PARTIALS * TILE_TAPS;
  let tileEnd = min(tileStart + TILE_TAPS, endCell + u32(endRemainder != 0u));
  let anchor = source[base + start.x * stride];
  // Every tile uses the same anchor. A constant footprint contributes an exact
  // zero at every reduction level. Normalize and add the anchor only at the end.
  var difference = 0.0;
  for (var tap = tileStart; tap < tileEnd; tap++) {
    let left = select(0u, start.y, tap == start.x);
    let right = select(targetSize, endRemainder, tap == endCell);
    difference += (source[base + tap * stride] - anchor) * f32(right - left);
  }
  ${e?`if (index % PARTIALS == 0u) { anchors[anchorsOffset + sampleIndex] = anchor; }
  value = difference;`:`value = anchor + difference / f32(sourceSize);`}
} else {
  let denominator = i32(2u * targetSize);
  var numerator = i32(2u * start.y + sourceSize) - i32(targetSize);
  var first = i32(start.x);
  if (numerator < 0) {
    first--;
    numerator += denominator;
  }
  value = source[base + u32(max(first, 0)) * stride];
  if (first >= 0 && u32(first + 1) < sourceSize && numerator > 0) {
    let second = source[base + u32(first + 1) * stride];
    value += (second - value) * (f32(numerator) / f32(denominator));
  }
}
result[resultOffset + index] = value;
`}var Fe=`
override INPUT_PARTIALS: u32;
override OUTPUT_PARTIALS: u32;
override TILE_TAPS: u32;
`,Ie=`
let sampleStart = index / OUTPUT_PARTIALS * INPUT_PARTIALS;
let first = index % OUTPUT_PARTIALS * TILE_TAPS;
let end = min(first + TILE_TAPS, INPUT_PARTIALS);
var difference = 0.0;
for (var tap = first; tap < end; tap++) {
  difference += source[sourceOffset + sampleStart + tap];
}
`,Le=512,Re=32,ze=64;function Be({width:e,height:t}){let n=Le/Math.max(e,t),r=e=>Math.max(ze,Math.round(e*n/Re)*Re);return{width:r(e),height:r(t)}}var Ve=`
let packed = image[imageOffset + index];
guide[guideOffset + index] = f32(packed & 255u) / 255.0;
guide[guideOffset + PIXEL_COUNT + index] = f32((packed >> 8u) & 255u) / 255.0;
guide[guideOffset + 2u * PIXEL_COUNT + index] = f32((packed >> 16u) & 255u) / 255.0;
guide[guideOffset + 3u * PIXEL_COUNT + index] = 1.0;
`,He=`
let colour = guideColour(index, PIXEL_COUNT);
let normalized = (colour - vec3f(0.485, 0.456, 0.406)) / vec3f(0.229, 0.224, 0.225);
normalizedRGB[normalizedRGBOffset + index] = normalized.r;
normalizedRGB[normalizedRGBOffset + PIXEL_COUNT + index] = normalized.g;
normalizedRGB[normalizedRGBOffset + 2u * PIXEL_COUNT + index] = normalized.b;
`,Ue=`
let column = index % WIDTH;
let row = index / WIDTH;
const RADIUS = 3u;
let firstColumn = column - min(column, RADIUS);
let lastColumn = min(WIDTH - 1u, column + RADIUS);
let firstRow = row - min(row, RADIUS);
let lastRow = min(HEIGHT - 1u, row + RADIUS);
let center = probability[probabilityOffset + index];
var lower = center;
var upper = center;
for (var sampleRow = firstRow; sampleRow <= lastRow; sampleRow++) {
  for (var sampleColumn = firstColumn; sampleColumn <= lastColumn; sampleColumn++) {
    let value = probability[probabilityOffset + sampleRow * WIDTH + sampleColumn];
    lower = min(lower, value);
    upper = max(upper, value);
  }
}
band[bandOffset + index] = f32((lower < 0.5 && upper > 0.5) || (center >= 0.05 && center <= 0.95));
`,We=`
let original = probability[probabilityOffset + index];
let weight = min(1.0, max(0.0, band[bandOffset + index]));
var filtered = original;
var usable = imageIsValid() && isFiniteValue(original);
if (weight > 0.0) {
  let predicted = predict(index, PIXEL_COUNT);
  usable = usable && isFiniteValue(predicted);
  filtered = mix(original, clamp(predicted, 0.0, 1.0), weight);
}
refined[refinedOffset + index] = select(getNaN(), filtered, usable);
validity[validityOffset + index] = u32(usable);
mask[maskOffset + index] = u32(usable && filtered >= 0.5);
`,Ge=`
let row = index % HEIGHT;
let column = index / HEIGHT;
var crossing = 0xffffffffu;
if (row > 0u) {
  let pixel = row * WIDTH + column;
  let above = refined[refinedOffset + pixel - WIDTH];
  let below = refined[refinedOffset + pixel];
  if (isFiniteValue(above) && isFiniteValue(below) && above >= 0.5 && below < 0.5) {
    crossing = row;
  }
}
candidates[candidatesOffset + index] = crossing;
`,Ke=`
let row = rows[rowsOffset + index];
var crossing = getNaN();
let found = row != 0xffffffffu;
if (found) {
  let pixel = row * WIDTH + index;
  let above = refined[refinedOffset + pixel - WIDTH];
  let below = refined[refinedOffset + pixel];
  crossing = f32(row) - 0.5 + (above - 0.5) / (above - below);
}
skyline[skylineOffset + index] = crossing;
skylineValidity[skylineValidityOffset + index] = u32(found);
`;function qe(e,t,n){try{return JSON.parse(n)}catch{F(e,!1,`${t} must contain valid JSON`);return}}function Je(e){let t=e&32768?-1:1,n=e>>>10&31,r=e&1023;return n===0?t*r*2**-24:n===31?r?NaN:t*(1/0):t*(1+r/1024)*2**(n-15)}function Ye(e,t){F(e,t instanceof ArrayBuffer||t instanceof Uint8Array,`weights must be an ArrayBuffer or Uint8Array containing safetensors`);let n;try{n=I(t)}catch(t){let n=t instanceof Error?t.message.replace(/^neural-safetensors /,``):String(t);F(e,!1,`weights safetensors ${n}`)}let{metadata:r}=n;F(e,r.layout===`rigi-u2netp-1`,`weights.__metadata__.layout must be rigi-u2netp-1`);let{input:i,output:a,program:o}=r;F(e,typeof i==`string`&&i.length>0&&typeof a==`string`&&a.length>0&&typeof o==`string`,`weights.__metadata__ must supply input, output and a JSON program`);let s=qe(e,`weights.__metadata__.program`,o);F(e,Array.isArray(s)&&s.length>0,`weights.__metadata__.program must supply at least one operation`);let c=new Map;for(let[t,{dtype:r,shape:i,data:a}]of n.tensors){let n=`weights tensor ${t}`;F(e,r===`F16`||r===`F32`,`${n} dtype must be F16 or F32`),F(e,i.length>0&&i.every(e=>e>0),`${n} shape must contain positive integer dimensions`);let o=r===`F16`?e=>Je(a.getUint16(2*e,!0)):e=>a.getFloat32(4*e,!0);c.set(t,{shape:i,read:o})}return{input:i,output:a,operations:s,tensors:c}}var Xe=2147483647;function Ze(e,t,r,a,s){let{input:c,output:l,operations:u,tensors:d}=Ye(e,a),{width:f,height:p}=r,m=(n,r)=>{let i=r.width*r.height*r.channels;return J(e,t,n,i),{...r,length:i}},h=new Map([[c,m(`model input`,{width:f,height:p,channels:3})]]),g=[],_=new Map,{maxStorageBuffersPerShaderStage:v}=t.limits;o(e,u.length+s);for(let[r,a]of u.entries()){let o=`weights program[${r}]`;F(e,Array.isArray(a)&&typeof a[1]==`string`&&a[1].length>0,`${o} must contain an operation and a nonempty destination name`);let[s,c,l,u,f,p]=a;F(e,!h.has(c),`${o} destination must be a unique tensor name`);function y(t){let n=typeof t==`string`?h.get(t):void 0;return F(e,n!==void 0,`${o} source must name an earlier tensor; received ${String(t)}`),n}let b,x;if(s===`cat`){F(e,a.length===3&&Array.isArray(l)&&l.length>=2,`${o} cat must supply at least two source tensors`),n(e,`${o} storage bindings`,l.length+1,v,`device.limits.maxStorageBuffersPerShaderStage`);let t=l.map(y),r=t[0];F(e,t.every(e=>e.width===r.width&&e.height===r.height),`${o} cat sources must have matching width and height`),b={...r,channels:t.reduce((e,t)=>e+t.channels,0)},x={kind:s,inputs:l}}else{F(e,typeof l==`string`,`${o} source must name an earlier tensor`);let r=y(l);switch(b=r,s){case`conv`:{F(e,a.length===6&&typeof u==`string`,`${o} conv must supply a weight prefix, dilation and padding`);let c=d.get(`${u}.w`),m=d.get(`${u}.b`);F(e,c!==void 0&&m!==void 0,`${o} conv must have tensors ${u}.w and ${u}.b`);let[h,g,v,y]=c.shape;F(e,c.shape.length===4&&g===r.channels&&(v===1||v===3)&&y===v&&m.shape.length===1&&m.shape[0]===h,`${o} conv requires OIHW square 1 or 3 taps, matching input channels and one bias per output channel`),i(e,`${o} dilation`,f,1,Math.floor((Xe-Math.max(r.width,r.height))/2)),F(e,p===(y===1?0:f),`${o} padding must center the dilated kernel`),b={...r,channels:h};let S=Math.ceil(r.width*r.height/8)*Math.ceil(h/8);n(e,`${o} tile invocations`,S*64,4294967295,`uint32 shader indexing`),q(e,t,o,S);let C=h*g*y*v;J(e,t,`${o} weights and bias`,C+h);let w=_.get(u);if(!w){w=new Float32Array(C+h);for(let t=0;t<w.length;t++){let n=t<C?c.read(t):m.read(t-C);F(e,Number.isFinite(n),`${o} weights and bias must contain only finite values`),w[t]=n}_.set(u,w)}x={kind:s,input:l,kernelSize:y,dilation:f,weights:w};break}case`pool`:F(e,a.length===3&&r.width>=2&&r.height>=2,`${o} pool requires one tensor with width and height at least 2`),b={...r,width:Math.floor(r.width/2),height:Math.floor(r.height/2)},x={kind:s,input:l};break;case`up`:case`add`:{F(e,a.length===4&&typeof u==`string`,`${o} ${s} must supply a second tensor name`);let t=y(u);s===`up`?(b={...r,width:t.width,height:t.height},x={kind:s,input:l}):(F(e,r.width===t.width&&r.height===t.height&&r.channels===t.channels,`${o} add requires identical tensor shapes`),x={kind:s,input:l,other:u});break}case`relu`:case`sigmoid`:F(e,a.length===3,`${o} ${s} requires one source tensor`),x={kind:s,input:l};break;default:F(e,!1,`${o} operation must be conv, relu, pool, up, cat, add or sigmoid`);return}}let S=m(`${o} activation`,b);h.set(c,S),g.push({...x,name:c,shape:S})}let y=g[g.length-1];F(e,y.name===l&&y.kind===`sigmoid`&&y.shape.channels===1&&y.shape.width===f&&y.shape.height===p,`weights.__metadata__.output must be the final one-channel sigmoid at modelSize`);let b=g.filter(e=>e.kind===`conv`).length,x=g.length+b+_.size;return o(e,x+s),{input:c,output:l,steps:g,shapes:h,commandNodeCount:x}}function Qe(e,t,n,r){let i=[],a=[],o=new Map([[n.input,r]]),s=new Map;for(let[r,c]of n.steps.entries()){let{shape:u}=c,d=`${t}-network-${r}-${c.kind}`,f=l(e,`${d}-activation`,`float32`,u.length),h=p(`result`,f,`read_write`),v,y=u.length,b=256,x=!0,S;if(c.kind===`cat`){let e=c.inputs.map(e=>o.get(e)),t=0,n=e.map((t,n)=>{let r=`result[resultOffset + index] = source${n}[source${n}Offset + index - START_${n}];`;return n===e.length-1?r:`if (index < START_${n+1}) { ${r} return; }`}),r={};for(let[n,i]of e.entries())r[`START_${n}`]=t,t+=i.length;v={declarations:Object.keys(r).map(e=>`override ${e}: u32;`).join(`
`),constants:r,bindings:[...e.map((e,t)=>p(`source${t}`,e)),h],body:n.join(`
`)}}else{let r=p(`source`,o.get(c.input)),a=n.shapes.get(c.input);switch(c.kind){case`conv`:{let n=s.get(c.weights);if(!n){let t=C(e,`${d}-weights`,c.weights);i.push(...t.nodes),n=t.parameters,s.set(c.weights,n)}b=64,x=!1,y=b*Math.ceil(u.width*u.height/8)*Math.ceil(u.channels/8),v={bindings:[r,p(`weights`,n),h],declarations:k,constants:{WIDTH:u.width,HEIGHT:u.height,INPUT_CHANNELS:a.channels,OUTPUT_CHANNELS:u.channels,KERNEL_SIZE:c.kernelSize,DILATION:c.dilation},body:M},S=m(e,{id:`${d}-bias`,operation:t,invocationCount:u.length,workgroupSize:256,bindings:[p(`weights`,n),h],declarations:A,constants:{PIXEL_COUNT:u.width*u.height,BIAS_START:c.weights.length-u.channels},body:P});break}case`pool`:case`up`:v={bindings:[r,h],declarations:O,constants:{INPUT_WIDTH:a.width,INPUT_HEIGHT:a.height,OUTPUT_WIDTH:u.width,OUTPUT_HEIGHT:u.height},body:c.kind===`pool`?D:j};break;case`relu`:v={bindings:[r,h],body:`result[resultOffset + index] = max(0.0, source[sourceOffset + index]);`};break;case`add`:v={bindings:[r,p(`other`,o.get(c.other)),h],body:`result[resultOffset + index] = source[sourceOffset + index] + other[otherOffset + index];`};break;case`sigmoid`:v={bindings:[r,h],declarations:g+_,body:N}}}a.push(m(e,{...v,id:d,operation:t,invocationCount:y,workgroupSize:b,guardIndex:x})),S&&a.push(S),o.set(c.name,f)}return{nodes:[...i,...a],probability:o.get(n.output)}}function $e(e,t){let{id:n,imageGrid:r,modelGrid:i,source:a,output:o,complete:s}=t,{width:c,height:u,pixelCount:d}=r,{parameters:f,nodes:v}=C(e,`${n}-parameters`,t.parameters??Float32Array.of(t.filter.epsilon)),y=(t,r)=>v.push(m(e,{...r,id:`${n}-${t}`,operation:n,workgroupSize:256})),x=(t,r)=>l(e,`${n}-${t}`,`float32`,r),S=(t,r)=>l(e,`${n}-${t}`,`uint32`,r),T=p,D=(e,t)=>p(e,t,`read_write`),O=x(`guide`,4*d);y(`unpack-image`,{invocationCount:d,declarations:`override PIXEL_COUNT: u32;`,constants:{PIXEL_COUNT:d},bindings:[T(`image`,a.values),D(`guide`,O)],body:Ve});let k=Z(e,n,`model-guide`,t.resize.guide,O,v),A=x(`model-input`,3*i.pixelCount);y(`normalize-model-input`,{invocationCount:i.pixelCount,declarations:`override PIXEL_COUNT: u32;`+B,constants:{PIXEL_COUNT:i.pixelCount},bindings:[T(`guide`,k),D(`normalizedRGB`,A)],body:He});let j=Qe(e,n,t.network,A);v.push(...j.nodes);let M=Ee(e,`${n}-guided`,t.filter,k,j.probability,f);v.push(...M.nodes);let N=x(`refinement-band`,i.pixelCount),P=`override WIDTH: u32; override HEIGHT: u32;`,F={WIDTH:i.width,HEIGHT:i.height};y(`refinement-band`,{invocationCount:N.length,declarations:P,constants:F,bindings:[T(`probability`,j.probability),D(`band`,N)],body:Ue});let I=x(`band-taps`,9),L=x(`band-sums`,N.length),R=x(`band-average`,N.length);v.push(h(e,{id:`${n}-fill-band-taps`,operation:n,view:I,type:`f32`,value:`1.0`})),v.push(...new b({id:`${n}-smooth-band`,input:N,output:L,kernel:I,width:i.width,height:i.height,kernelWidth:3,kernelHeight:3,strategy:`direct`,boundary:`zero`}).getCommandNodes(e)),y(`normalize-band`,{invocationCount:N.length,declarations:P,constants:F,bindings:[T(`band`,L),D(`average`,R)],body:`
let column = index % WIDTH;
let row = index / WIDTH;
let countAcross = 1u + u32(column > 0u) + u32(column + 1u < WIDTH);
let countDown = 1u + u32(row > 0u) + u32(row + 1u < HEIGHT);
average[averageOffset + index] = band[bandOffset + index] / f32(countAcross * countDown);
`});let z=Z(e,n,`resize-probability`,t.resize.probability,j.probability,v),ee=Z(e,n,`resize-coefficients`,t.resize.coefficients,M.coefficients,v),te=Z(e,n,`resize-band`,t.resize.probability,R,v),V=a.validity&&S(`minimum-image-validity`,1);if(a.validity&&V){let t=e.createDataView(a.validity.buffer,{format:`uint32`,length:d,byteOffset:a.validity.byteOffset});v.push(...new w({id:`${n}-reduce-image-validity`,input:t,output:V,operation:`min`}).getCommandNodes(e))}let H=V?[T(`minimumValidity`,V)]:[],U=`fn imageIsValid() -> bool {
  return ${V?`minimumValidity[minimumValidityOffset] != 0u`:`true`};
}`;y(`publish-pixels`,{invocationCount:d,declarations:`override PIXEL_COUNT: u32;`+B+ne+g+_+U,constants:{PIXEL_COUNT:d},bindings:[T(`probability`,z),T(`guide`,O),T(`coefficients`,ee),T(`band`,te),...H,D(`refined`,o.skyProbability),D(`validity`,o.validity),D(`mask`,o.skyMask)],body:We}),o.rawSkyProbability&&y(`publish-raw`,{invocationCount:d,declarations:U+g+_,bindings:[T(`probability`,z),...H,D(`raw`,o.rawSkyProbability)],body:`
let value = probability[probabilityOffset + index];
raw[rawOffset + index] = select(getNaN(), value, imageIsValid() && isFiniteValue(value));
`});let W=S(`crossing-candidates`,d),G=S(`column-offsets`,c+1),K=S(`first-crossing-rows`,c);return y(`crossing-candidates`,{invocationCount:d,declarations:P+g,constants:{WIDTH:c,HEIGHT:u},bindings:[T(`refined`,o.skyProbability),D(`candidates`,W)],body:Ge}),y(`column-offsets`,{invocationCount:c+1,declarations:`override HEIGHT: u32;`,constants:{HEIGHT:u},bindings:[D(`offsets`,G)],body:`offsets[offsetsOffset + index] = index * HEIGHT;`}),v.push(...new E({id:`${n}-first-crossing-per-column`,input:W,segmentOffsets:G,output:K,operation:`min`}).getCommandNodes(e)),y(`publish-skyline`,{invocationCount:c,declarations:`override WIDTH: u32;`+_,constants:{WIDTH:c},bindings:[T(`rows`,K),T(`refined`,o.skyProbability),D(`skyline`,o.skylineRow),D(`skylineValidity`,o.skylineValidity)],body:Ke}),v.push(...je(e,n,o.validity,d,s)),v}var et=class{id;estimatedCommandNodeCount;plan;constructor(e){this.plan=tt(e),this.id=this.plan.id,this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount}getCommandNodes(e){let{id:t,device:n,inputs:r,outputs:i}=this.plan;return F(t,e.device===n,`device must match the target graph device`),x(e,t,{...r,...i}),$e(e,this.plan)}};function tt(e){let{id:t=`image-sky-segmentation`,device:n,grid:i,image:a,weights:o,modelSize:c,radius:l,epsilon:u,parameters:f,output:p}=d(e,[`id`,`device`,`grid`,`image`,`weights`,`modelSize`,`radius`,`epsilon`,`parameters`,`output`]);pe(t,n,7);let m=fe(t,`grid`,i),h=fe(t,`modelSize`,c===void 0?Be(m):c),{width:g,pixelCount:_}=m;J(t,n,`grid RGB and validity scratch`,4*_),J(t,n,`modelSize RGB and validity scratch`,4*h.pixelCount);let v={guide:Me(t,n,`modelSize guide`,4,m,h),probability:Me(t,n,`grid probability`,1,h,m),coefficients:Me(t,n,`grid coefficients`,4,h,m)};J(t,n,`grid skyline segment offsets`,g+1),q(t,n,`grid skyline segments`,g);let b=y(n,{width:h.width,height:h.height,kernelWidth:3,kernelHeight:3,strategy:`direct`,boundary:`zero`});F(t,b.supported,`modelSize must fit band convolution limits: ${b.reason??`unsupported`}`);let x=me(t,n,`image`,a,`uint32`,_);x.validity&&pe(t,n,8),F(t,f===void 0||u===void 0,`parameters and epsilon are mutually exclusive`),f!==void 0&&Y(t,n,`parameters`,f,`float32`,1);let C=we(t,n,h,l??Math.min(3,Math.max(h.width,h.height)-1),u??.002);F(t,!!p,`output must supply probability, mask, validity and skyline views`);let w=d(p,[`skyProbability`,`rawSkyProbability`,`skyMask`,`validity`,`skylineRow`,`skylineValidity`,`status`]),T={};for(let[e,r,i]of[[`skyProbability`,`float32`,_],[`rawSkyProbability`,`float32`,_],[`skyMask`,`uint32`,_],[`validity`,`uint32`,_],[`skylineRow`,`float32`,g],[`skylineValidity`,`uint32`,g]]){let a=w[e];(e!==`rawSkyProbability`||a!==void 0)&&(Y(t,n,`output.${e}`,a,r,i),T[`output.${e}`]=a)}let E=he(t,n,w.status);T[`output.status.complete`]=E;let D={"image.storage.values":x.values,"image.validity":x.validity,parameters:f};S(t,T,{strictAlignedBindings:!0}),s(t,T,D),r(t,{"output.skylineRow":w.skylineRow,"output.skylineValidity":w.skylineValidity},{"output.skyProbability":w.skyProbability});let O=v.guide.commandNodeCount+v.coefficients.commandNodeCount+2*v.probability.commandNodeCount+4+2+5+C.commandNodeCount+Number(!f)+Number(!!w.rawSkyProbability)+(x.validity?6:0)+(E?7:0),k=Ze(t,n,h,o,O);return{id:t,device:n,imageGrid:m,modelGrid:h,resize:v,source:x,parameters:f,filter:C,network:k,output:w,complete:E,inputs:D,outputs:T,estimatedCommandNodeCount:O+k.commandNodeCount}}var Q={width:80,height:48},nt={width:40,height:24},rt={columns:Q.width,rows:Q.height},$=Q.width*Q.height;function it(e){let t=Float32Array.from({length:28},()=>(e()-.5)*.035);t[4]-=.48,t[22]+=1.35,t[27]-=.66;let n=t.byteLength-Float32Array.BYTES_PER_ELEMENT,r=new TextEncoder().encode(JSON.stringify({__metadata__:{layout:`rigi-u2netp-1`,input:`input`,output:`output`,program:JSON.stringify([[`conv`,`logit`,`input`,`sky`,1,1],[`sigmoid`,`output`,`logit`]])},"sky.w":{dtype:`F32`,shape:[1,3,3,3],data_offsets:[0,n]},"sky.b":{dtype:`F32`,shape:[1],data_offsets:[n,t.byteLength]}})),i=new Uint8Array(8+r.length+t.byteLength),a=new DataView(i.buffer);return a.setBigUint64(0,BigInt(r.length),!0),i.set(r,8),t.forEach((e,t)=>a.setFloat32(8+r.length+t*4,e,!0)),i}var at=L({parameters:te,rebuildOn:[`radius`],caption:`Synthetic ridge and refined sky probability with illustrative weights.`,createInputs({random:e}){let t=new Uint32Array($),n=new Float32Array(4*$);for(let r=0;r<Q.height;r++)for(let i=0;i<Q.width;i++){let a=i/Q.width,o=25+6*Math.sin(8*a)+3*Math.sin(23*a)+1.5*Math.sin(91*a),s=Math.max(0,Math.sin(16*a+.47*r)*Math.cos(.42*r)-.2),c=(e()-.5)*12,[l,u,d]=(r<o?[82+2*r+90*s,155+r+49*s,236-9*s]:[65+43*s,82+49*s,67+68*s]).map(e=>Math.round(Math.min(255,e+c))),f=r*Q.width+i;t[f]=255<<24|d<<16|u<<8|l,n.set([(l/255)**2.2,(u/255)**2.2,(d/255)**2.2,1],4*f)}return{image:t,colors:n,weights:it(e)}},build(e,{image:t,colors:n,weights:r},i){let a=e.upload(`rgba`,`uint32`,t),o=e.allocate(`regularization`,`float32`,1),s=e.allocate(`sky-probability`,`float32`,$),c=e.allocate(`skyline`,`float32`,Q.width);return e.graph.add(new et({device:e.device,grid:Q,modelSize:nt,image:{id:`photo`,format:`uint32`,storage:{kind:`buffer`,values:a.view}},weights:r,radius:i.radius,parameters:o.view,output:{skyProbability:s.view,skyMask:e.allocate(`sky-mask`,`uint32`,$).view,validity:e.allocate(`validity`,`uint32`,$).view,skylineRow:c.view,skylineValidity:e.allocate(`skyline-validity`,`uint32`,Q.width).view}})),{outputs:{probability:s,skyline:c,colors:e.upload(`image-colors`,`float32x4`,n)},update:e=>o.write(Se(e.epsilon))}},interaction:{kind:`swipe`,hint:`reveal sky probability`,rest:[.5,.5],resolve(e,{outputs:t,peek:n,world:r}){let i=z(rt,r,e),a=i.isInside?n(t.skyline)?.[i.column]:void 0;return ee(e,a!==void 0&&Number.isFinite(a)?`Skyline row ${a.toFixed(1)} px`:`Input / sky probability`)}},draw:({outputs:e,interaction:t,world:n})=>[{layer:`image`,context:!0,colors:e.colors,...rt,smoothing:!0},{layer:`raster`,values:e.probability,...rt,ramp:`sequential`,range:[0,1],smoothing:!0,clip:{side:`right`,x:R(t,n)}}]});export{at as default};