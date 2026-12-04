import{rt as e}from"./dist-DkmyNt-b.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{n,r}from"./construction-snapshot-DoJVhTks.js";import{a as i}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as a,D as o,N as s,O as c,_ as l,j as u,v as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as p,s as m,t as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as g}from"./gpu-neural-convolution-DS14Q7wQ.js";import{t as _}from"./gpu-neural-depthwise-convolution-CQUFR807.js";import{n as v,t as y}from"./gpu-tiled-inference-C72Ald1n.js";import"./wgsl-common-BKrfDSni.js";import{o as b}from"./palette-DV5vWmEG.js";import{n as x}from"./define-run-CmSjKmXo.js";import{gl as S,hl as C}from"./entry-preview-BpX85BBF.js";import{o as w,r as T,s as E}from"./gestures-1xRYRQUE.js";var D=`raster-cloud-mask`,O=Float32Array.BYTES_PER_ELEMENT,k=2048,A=32*1024**2;function j(e,n,r){t(e,n===2||n===3||n===4,`modelVersion must be 2, 3 or 4`),t(e,r===`regnety_004`||r===`edgenext_small`,`weights.encoder must be regnety_004 or edgenext_small`)}function M(e,t,n){l(e,`tileWidth`,t,32,k),l(e,`tileHeight`,n,32,k)}var N=`
fn mergeMoments(left: vec4<f32>, right: vec4<f32>) -> vec4<f32> {
  if (left.x == 0.0) { return right; }
  if (right.x == 0.0) { return left; }
  let count = left.x + right.x;
  // Store count, anchor, anchor-relative mean and centered sum of squares separately.
  let delta = (right.y - left.y) + (right.z - left.z);
  let fraction = right.x / count;
  return vec4<f32>(
    count, left.y, left.z + delta * fraction, left.w + right.w + delta * delta * left.x * fraction
  );
}`;function P(e){let{kernel:t,output:n}=e;if(t.kind!==`normal-moments`&&t.kind!==`spatial-mean`&&t.kind!==`covariance-moments`)return;let{first:r,sourceArea:i}=t,a=n.height,o;o=t.kind===`normal-moments`?r?`
      let address = group * SOURCE_AREA + position;
      if (tileValidity[tileValidityOffset + address] != 0u) {
        value = vec4<f32>(1.0, sourceValues[sourceValuesOffset + address], 0.0, 0.0);
      }`:`
      let address = group * 4u * SOURCE_AREA + position;
      value = vec4<f32>(sourceValues[sourceValuesOffset + address],
        sourceValues[sourceValuesOffset + address + SOURCE_AREA],
        sourceValues[sourceValuesOffset + address + 2u * SOURCE_AREA],
        sourceValues[sourceValuesOffset + address + 3u * SOURCE_AREA]);`:t.kind===`covariance-moments`?r?`
      let query = group / HEAD_WIDTH;
      let key = (query / HEAD_WIDTH) * HEAD_WIDTH + group % HEAD_WIDTH;
      let queryValue = sourceValues[sourceValuesOffset + query * SOURCE_AREA + position];
      let keyValue = sourceValues[sourceValuesOffset + (CHANNEL_COUNT + key) * SOURCE_AREA + position];
      value = vec4<f32>(queryValue * keyValue, queryValue * queryValue, keyValue * keyValue, 0.0);`:`
      let address = group * 3u * SOURCE_AREA + position;
      value = vec4<f32>(sourceValues[sourceValuesOffset + address],
        sourceValues[sourceValuesOffset + address + SOURCE_AREA],
        sourceValues[sourceValuesOffset + address + 2u * SOURCE_AREA], 0.0);`:`
      value.x = sourceValues[sourceValuesOffset + group * SOURCE_AREA + position]
        ${r?`/ f32(SOURCE_AREA)`:``};`;let s=t.kind===`normal-moments`?`mergeMoments(partials[localInvocationIndex], partials[localInvocationIndex + stride])`:`partials[localInvocationIndex] + partials[localInvocationIndex + stride]`,c={SOURCE_AREA:i,PARTIAL_COUNT:n.width,PARTIAL_WORDS:a,...t.kind===`covariance-moments`&&r?{HEAD_WIDTH:t.headWidth,CHANNEL_COUNT:n.channels/t.headWidth}:{}};return{workgroupSize:64,guardIndex:!1,invocationCount:n.channels*n.width*64,constants:c,declarations:`
${Object.keys(c).map(e=>`override ${e}: u32;`).join(`
`)}
var<workgroup> partials: array<vec4<f32>, 64>;
${t.kind===`normal-moments`?N:``}`,body:`
// All lanes in an excess dispatch group take this exit together, before any barrier.
if (workgroupIndex >= INVOCATION_COUNT / 64u) { return; }
let group = workgroupIndex / PARTIAL_COUNT;
let partialIndex = workgroupIndex % PARTIAL_COUNT;
let position = partialIndex * 64u + localInvocationIndex;
var value = vec4<f32>(0.0);
if (position < SOURCE_AREA) { ${o} }
partials[localInvocationIndex] = value;
workgroupBarrier();
for (var stride = 32u; stride > 0u; stride >>= 1u) {
  if (localInvocationIndex < stride) {
    partials[localInvocationIndex] = ${s};
  }
  workgroupBarrier();
}
if (localInvocationIndex == 0u) {
  let address = resultOffset + group * PARTIAL_WORDS * PARTIAL_COUNT + partialIndex;
  for (var word = 0u; word < PARTIAL_WORDS; word++) {
    result[address + word * PARTIAL_COUNT] = partials[0][word];
  }
}`}}function F(e,t,n){let{kernel:r,output:i,inputs:a}=e,[o]=a,s=i.width*i.height,c=`sourceValues[sourceValuesOffset + index]`,l=`otherValues[otherValuesOffset + index]`;switch(r.kind){case`normal-relative`:return`
let channel = index / ${r.area}u;
let anchor = otherValues[otherValuesOffset + channel * 4u + 1u];
result[resultOffset + index] = ${c} - anchor;`;case`normalize`:return`
  let channel = index / ${r.area}u;
  let statistics = otherValuesOffset + channel * 4u;
  let count = otherValues[statistics];
  let relativeMean = otherValues[statistics + 2u];
  let variance = otherValues[statistics + 3u] / max(count, 1.0);
  var normalized = 0.0;
  if (tileValidity[tileValidityOffset + index] != 0u && variance > 0.0) {
    normalized = (${c} - relativeMean) * inverseSqrt(variance);
  }
  result[resultOffset + index] = normalized;`;case`gate`:return`result[resultOffset + index] = ${c} * otherValues[otherValuesOffset + index / ${s}u];`;case`add`:return`result[resultOffset + index] = ${c} + ${l};`;case`scaled-add`:return`result[resultOffset + index] = ${c} + weights[weightsOffset + index / ${s}u] * ${l};`;case`relu`:return`result[resultOffset + index] = max(0.0, ${c});`;case`mish`:return`
let value = ${c};
let exponential = exp(-abs(value));
let softplus = max(value, 0.0) + select(log(1.0 + exponential), exponential, exponential < 0.0001);
result[resultOffset + index] = value * tanh(softplus);`;case`gelu`:return`
let value = ${c};
let magnitude = abs(value) * 0.7071067811865476;
let inverse = 1.0 / (1.0 + 0.3275911 * magnitude);
let polynomial = ((((1.061405429 * inverse - 1.453152027) * inverse + 1.421413741) * inverse
  - 0.284496736) * inverse + 0.254829592) * inverse;
let tail = 0.5 * polynomial * exp(-magnitude * magnitude);
result[resultOffset + index] = value * select(1.0 - tail, tail, value < 0.0);`;case`affine`:return`
let channel = index / ${s}u;
result[resultOffset + index] = ${c} * weights[weightsOffset + channel]
  + weights[weightsOffset + ${i.channels}u + channel];`;case`layer-relative`:return`
let anchor = sourceValues[sourceValuesOffset + index % ${s}u];
result[resultOffset + index] = ${c} - anchor;`;case`layer-norm`:return`
var sum = 0.0;
for (var channel = 0u; channel < ${i.channels}u; channel++) {
  sum += sourceValues[sourceValuesOffset + channel * ${s}u + index];
}
let mean = sum / ${i.channels}.0;
var sumSquared = 0.0;
for (var channel = 0u; channel < ${i.channels}u; channel++) {
  let centered = sourceValues[sourceValuesOffset + channel * ${s}u + index] - mean;
  sumSquared += centered * centered;
}
let inverse = inverseSqrt(sumSquared / ${i.channels}.0 + 0.000001);
for (var channel = 0u; channel < ${i.channels}u; channel++) {
  let address = channel * ${s}u + index;
  let centered = sourceValues[sourceValuesOffset + address] - mean;
  result[resultOffset + address] = (centered * inverse) * weights[weightsOffset + channel]
    + weights[weightsOffset + ${i.channels}u + channel];
}`;case`nearest`:return`
let channel = index / ${s}u;
let row = (index % ${s}u) / ${i.width}u;
let column = index % ${i.width}u;
let sourceRow = (row * ${o.height}u) / ${i.height}u;
let sourceColumn = (column * ${o.width}u) / ${i.width}u;
let address = (channel * ${o.height}u + sourceRow) * ${o.width}u + sourceColumn;
result[resultOffset + index] = sourceValues[sourceValuesOffset + address];`;case`shuffle`:return`
let channel = index / ${s}u;
let row = (index % ${s}u) / ${i.width}u;
let column = index % ${i.width}u;
let sourceChannel = channel * 4u + (row % 2u) * 2u + column % 2u;
let address = (sourceChannel * ${o.height}u + row / 2u) * ${o.width}u + column / 2u;
result[resultOffset + index] = sourceValues[sourceValuesOffset + address];`;case`slice`:return`result[resultOffset + index] = sourceValues[sourceValuesOffset + ${r.startChannel*s}u + index];`;case`concatenate`:return`
if (index < ${o.length}u) {
  result[resultOffset + index] = ${c};
} else {
  result[resultOffset + index] = otherValues[otherValuesOffset + index - ${o.length}u];
}`;case`fourier`:return`
let channel = index / ${s}u;
let frequency = (channel % 32u) / 2u;
let row = (index % ${s}u) / ${i.width}u;
let column = index % ${i.width}u;
let coordinate = select(f32(row + 1u) / (${i.height}.0 + 0.000001),
  f32(column + 1u) / (${i.width}.0 + 0.000001), channel >= 32u);
let angle = coordinate * 6.283185307179586 / pow(10000.0, f32(frequency) / 16.0);
result[resultOffset + index] = select(sin(angle), cos(angle), channel % 2u == 1u);`;case`covariance-softmax`:return`
let address = sourceValuesOffset + index * ${r.headWidth*3}u;
let temperature = weights[weightsOffset + index / ${r.headWidth}u];
var logits: array<f32, ${r.headWidth}>;
var maximum = -3.402823466e+38;
var finiteRow = isFiniteValue(temperature);
for (var key = 0u; key < ${r.headWidth}u; key++) {
  let pair = address + key * 3u;
  let dotProduct = sourceValues[pair];
  let querySquare = sourceValues[pair + 1u];
  let keySquare = sourceValues[pair + 2u];
  finiteRow = finiteRow && isFiniteValue(dotProduct) && isFiniteValue(querySquare)
    && isFiniteValue(keySquare);
  let queryNorm = max(0.000000000001, sqrt(querySquare));
  let keyNorm = max(0.000000000001, sqrt(keySquare));
  let logit = (dotProduct / queryNorm / keyNorm) * temperature;
  finiteRow = finiteRow && isFiniteValue(logit);
  logits[key] = logit;
  maximum = max(maximum, logit);
}
if (!finiteRow) {
  ${n?`atomicAnd(&tileComplete[tileCompleteOffset], 0u);`:``}
  for (var key = 0u; key < ${r.headWidth}u; key++) {
    result[resultOffset + index * ${r.headWidth}u + key] = 0.0;
  }
  return;
}
var denominator = 0.0;
for (var key = 0u; key < ${r.headWidth}u; key++) {
  denominator += exp(logits[key] - maximum);
}
for (var key = 0u; key < ${r.headWidth}u; key++) {
  result[resultOffset + index * ${r.headWidth}u + key] = exp(logits[key] - maximum) / denominator;
}`;case`covariance-apply`:return`
let query = index / ${s}u;
let pixel = index % ${s}u;
let firstKey = (query / ${r.headWidth}u) * ${r.headWidth}u;
var value = 0.0;
for (var key = 0u; key < ${r.headWidth}u; key++) {
  let valuesAddress = (${i.channels*2}u + firstKey + key) * ${s}u + pixel;
  let attention = otherValues[otherValuesOffset + query * ${r.headWidth}u + key];
  value += attention * sourceValues[sourceValuesOffset + valuesAddress];
}
result[resultOffset + index] = value;`;case`prediction`:return`
let pixel = index % ${s}u;
let supported = tileValidity[tileValidityOffset + pixel] != 0u ||
  tileValidity[tileValidityOffset + ${s}u + pixel] != 0u ||
  tileValidity[tileValidityOffset + ${s*2}u + pixel] != 0u;
var valid = supported ${n?`&& tileComplete[tileCompleteOffset] != 0u`:``};
${t?`
for (var band = 0u; band < 3u; band++) {
  let offset = tileStatisticsOffset + band * 4u;
  valid = valid && isFiniteValue(tileStatistics[offset + 1u])
    && isFiniteValue(tileStatistics[offset + 2u]) && isFiniteValue(tileStatistics[offset + 3u]);
}`:``}
let firstLogit = ${c};
${a.length===2?`let secondLogit = ${l};
valid = valid && isFiniteValue(secondLogit);
let logit = 0.5 * firstLogit + 0.5 * secondLogit;`:`let logit = firstLogit;`}
result[resultOffset + index] = select(getNaN(), logit, valid && isFiniteValue(firstLogit));`;default:return``}}function I(e,t,n,r,i,a,o,s,c){let{kernel:l,output:u}=n,d=l.kind===`normalize`||l.kind===`prediction`||l.kind===`normal-moments`&&l.first,f=[...r.map((e,t)=>p(t===0?`sourceValues`:`otherValues`,e)),...d?[p(`tileValidity`,a)]:[],...o?[p(`tileStatistics`,o)]:[],...s?[p(`weights`,s)]:[],...c?[p(`tileComplete`,c,l.kind===`covariance-softmax`?`atomic`:`read`)]:[],p(`result`,i,`read_write`)],h=P(n);return m(e,{id:t,operation:`GPURasterCloudMask`,variant:l.kind,bindings:f,...h??{invocationCount:l.kind===`layer-norm`?u.width*u.height:l.kind===`covariance-softmax`?u.channels:u.length,declarations:l.kind===`prediction`?`
// WGSL rejects NaN constants, so build one from a runtime bit pattern.
fn getNaN() -> f32 {
  var bits = 0x7fc00000u;
  return bitcast<f32>(bits);
}



fn isFiniteValueBits(bits: u32) -> bool { return (bits & 0x7f800000u) != 0x7f800000u; }

fn isFiniteValue(value: f32) -> bool { return isFiniteValueBits(bitcast<u32>(value)); }
`:l.kind===`covariance-softmax`?`

fn isFiniteValueBits(bits: u32) -> bool { return (bits & 0x7f800000u) != 0x7f800000u; }

fn isFiniteValue(value: f32) -> bool { return isFiniteValueBits(bitcast<u32>(value)); }
`:``,body:F(n,o!==void 0,c!==void 0)}})}var L=`
if (validity[validityOffset + index] == 0u) { return; }
var maximum = probabilities[probabilitiesOffset + index];
for (var channel = 1u; channel < 4u; channel++) {
  maximum = max(maximum, probabilities[probabilitiesOffset + channel * INVOCATION_COUNT + index]);
}
var denominator = 0.0;
for (var channel = 0u; channel < 4u; channel++) {
  let offset = probabilitiesOffset + channel * INVOCATION_COUNT + index;
  let exponential = exp(probabilities[offset] - maximum);
  probabilities[offset] = exponential;
  denominator += exponential;
}
for (var channel = 0u; channel < 4u; channel++) {
  let offset = probabilitiesOffset + channel * INVOCATION_COUNT + index;
  probabilities[offset] /= denominator;
}`;function R(e){return e.kind===`affine`?2*e.channels:e.shape.reduce((e,t)=>e*t,1)+(e.kind===`convolution`?e.shape[0]:0)}function z(e,t,n){let r=[],i={width:e,height:t,channels:3},a={...i,index:-1,length:e*t*3};function o(e,t,n,i){let a={...n,index:r.length,length:n.width*n.height*n.channels};return r.push({kernel:e,inputs:t,output:a,weight:i}),a}function s(e,t,n,r,i={}){let{stride:a=1,padding:s=Math.floor(r/2),groups:c=1,activation:l=`identity`,bias:u=!i.batchNorm,batchNorm:d,linear:f=!1}=i,p=e=>Math.floor((e+2*s-r)/a)+1;return o({kind:`convolution`,kernel:r,padding:s,stride:a,groups:c,activation:l},[e],{width:p(e.width),height:p(e.height),channels:n},{kind:`convolution`,name:t,bias:u,batchNorm:d,shape:f?[n,e.channels]:[n,e.channels/c,r,r]})}function c(e,t,n){let r=e===`layer-norm`?o({kind:`layer-relative`},[t],t):t;return o({kind:e},[r],r,{kind:`affine`,name:n,channels:t.channels,batchNorm:e===`affine`})}function l(e,t,n,r){return o({kind:e},[t,n],t,r)}function u(e,t){return e.width===t.width&&e.height===t.height?e:o({kind:`nearest`},[e],{width:t.width,height:t.height,channels:e.channels})}function d(e,t){return o({kind:`concatenate`},[e,t],{...e,channels:e.channels+t.channels})}function f(e,t,n){let r=s(e,t,n*4,1);return o({kind:`shuffle`},[o({kind:`mish`},[r],r)],{width:r.width*2,height:r.height*2,channels:n})}function p(e,t,n,r=0){let i=t.width*t.height,a=t,s=!0;do{let t=Math.ceil(i/64);a=o(e===`covariance-moments`?{kind:e,first:s,sourceArea:i,headWidth:r}:{kind:e,first:s,sourceArea:i},[a],{width:t,height:e===`spatial-mean`?1:e===`normal-moments`?4:3,channels:n}),i=t,s=!1}while(i>1);return a}let m=p(`normal-moments`,a,3),h=o({kind:`normal-relative`,area:e*t},[a,m],i),g=o({kind:`normalize`,area:e*t},[h,m],i);function _(e){let t=e===4?`encoder.model.stem`:`layers.0.0`,n=s(g,`${t}.conv`,32,3,{stride:2,activation:`relu`,batchNorm:`${t}.bn`}),r=[n],i=[48,104,208,440],a=[1,3,6,6];for(let[t,c]of i.entries()){let i=e===4?`encoder.model.s${t+1}`:`layers.0.${t+1}`;for(let e=0;e<a[t];e++){let t=`${i}.b${e+1}`,r=n,a=e===0?2:1,u=s(s(n,`${t}.conv1.conv`,c,1,{activation:`relu`,batchNorm:`${t}.conv1.bn`}),`${t}.conv2.conv`,c,3,{stride:a,groups:c/8,activation:`relu`,batchNorm:`${t}.conv2.bn`}),d=l(`add`,s(l(`gate`,u,s(s(p(`spatial-mean`,u,c),`${t}.se.fc1`,r.channels/4,1,{activation:`relu`}),`${t}.se.fc2`,c,1,{activation:`sigmoid`})),`${t}.conv3.conv`,c,1,{batchNorm:`${t}.conv3.bn`}),e===0?s(r,`${t}.downsample.conv`,c,1,{stride:a,batchNorm:`${t}.downsample.bn`}):r);n=o({kind:`relu`},[d],d)}r.push(n)}return r}function v(e){let t=e===4?`encoder.model.stem_0`:`layers.0.0.0`,n=e===4?`encoder.model.stem_1`:`layers.0.0.1`,r=s(g,t,48,4,{stride:4,padding:0});r=c(`layer-norm`,r,n);let i=r,a=[],u=[48,96,160,304],f=[3,3,9,3],m=[3,5,7,9],h=[2,2,3,4];for(let[t,n]of u.entries()){let i=e===4?`encoder.model.stages_${t}`:`layers.0.1.${t}`;t>0&&(r=c(`layer-norm`,r,`${i}.downsample.0`),r=s(r,`${i}.downsample.1`,n,2,{stride:2,padding:0}));for(let e=0;e<f[t];e++){let a=`${i}.blocks.${e}`,u=r;if(t>0&&e===f[t]-1){let e=h[t],i=Math.ceil(n/e),u,f;for(let t=0;t<e;t++){let c=t*i,p=o({kind:`slice`,startChannel:c},[r],{...r,channels:Math.min(i,n-c)});t<e-1&&(f&&(p=l(`add`,p,f)),f=s(p,`${a}.convs.${t}`,i,3,{groups:i}),p=f),u=u?d(u,p):p}if(r=u,t===1){let e=s(o({kind:`fourier`},[],{...r,channels:64}),`${a}.pos_embd.token_projection`,n,1);r=l(`add`,r,e)}let m=s(c(`layer-norm`,r,`${a}.norm_xca`),`${a}.xca.qkv`,n*3,1,{linear:!0}),g=n/8,_=p(`covariance-moments`,m,n*g,g),v=o({kind:`covariance-softmax`,headWidth:g},[_],{width:g,height:1,channels:n},{kind:`vector`,name:`${a}.xca.temperature`,shape:[8,1,1]}),y=s(o({kind:`covariance-apply`,headWidth:g},[m,v],r),`${a}.xca.proj`,n,1,{linear:!0});r=l(`scaled-add`,r,y,{kind:`vector`,name:`${a}.gamma_xca`,shape:[n]})}else r=s(r,`${a}.conv_dw`,n,m[t],{groups:n});r=c(`layer-norm`,r,`${a}.norm`),r=s(r,`${a}.mlp.fc1`,4*n,1,{linear:!0}),r=o({kind:`gelu`},[r],r),r=s(r,`${a}.mlp.fc2`,n,1,{linear:!0}),r=l(`scaled-add`,u,r,{kind:`vector`,name:`${a}.gamma`,shape:[n]})}a.push(r)}return{stem:i,features:a}}function y(n){let r=n.at(-1);for(let[a,o]of[256,128,64,32,16].entries()){let c=n[n.length-2-a],l=a===4?i:c??{width:Math.floor(e/2),height:Math.floor(t/2)};r=u(r,l),c&&(r=d(r,c));let f=`decoder.blocks.${a}`;r=s(r,`${f}.conv1.0`,o,3,{activation:`relu`,batchNorm:`${f}.conv1.1`}),r=s(r,`${f}.conv2.0`,o,3,{activation:`relu`,batchNorm:`${f}.conv2.1`})}return s(r,`segmentation_head.0`,4,3)}function b(e,t){let n=c(`affine`,e,`layers.1`);n=o({kind:`relu`},[n],n);function r(e,t,n){let r=s(e,t,n,3);return o({kind:`mish`},[r],r)}n=r(n,`layers.3.0.0`,2*e.channels),n=r(n,`layers.3.1.0`,e.channels);for(let[e,i]of t.entries()){let a=`layers.${4+e}`,s=d(u(f(n,`${a}.shuf.0.0`,Math.floor(n.channels/2)),i),c(`affine`,i,`${a}.bn`)),l=o({kind:`mish`},[s],s),p=e===t.length-1?Math.floor(s.channels/2):s.channels;n=r(l,`${a}.conv1.0`,p),n=r(n,`${a}.conv2.0`,p)}let a=4+t.length;n=u(f(n,`layers.${a}.0.0`,n.channels),i);let p=d(n,g);return n=r(p,`layers.${a+3}.convpath.0.0`,p.channels),n=s(n,`layers.${a+3}.convpath.1.0`,p.channels,3),n=l(`add`,n,p),n=o({kind:`mish`},[n],n),s(n,`layers.${a+4}.0`,4,1)}o({kind:`prediction`},[...n.map(({encoder:e,modelVersion:t})=>{if(e===`regnety_004`){let e=_(t);return t===4?y(e):b(e[4],e.slice(0,4).reverse())}let{stem:n,features:r}=v(t);return t===4?y([null,...r]):b(r[3],[n])}),m],{...i,channels:4});let x=r.map((e,t)=>t);for(let{inputs:e,output:t}of r)for(let n of e)n.index>=0&&(x[n.index]=t.index);let S=[],C=[];return{steps:r,scratchLengths:C,scratchSlots:r.slice(0,-1).map(({output:e})=>{let t=-1,n=1/0;for(let[r,i]of S.entries()){let a=Math.max(0,e.length-C[r]);i<e.index&&a<n&&(t=r,n=a)}return t===-1&&(t=C.length,C.push(0)),S[t]=x[e.index],C[t]=Math.max(C[t],e.length),t}),commandNodeCount:r.reduce((e,t)=>e+(t.kernel.kind===`convolution`?4:1),1)}}var B=256/O,V=4294967040;function H(e,t){let{modelVersion:n,encoder:r,maximumWeightBufferByteLength:i=A}=t;j(e,n,r),l(e,`maximumWeightBufferByteLength`,i,O,V);let a=Math.floor(i/O),o=z(32,32,[{modelVersion:n,encoder:r}]).steps.flatMap(e=>e.weight?[e.weight]:[]),s=[0];return{weights:o,layers:o.map(t=>{let n=R(t);l(e,`weights ${t.name} byteLength (maximumWeightBufferByteLength)`,n*O,O,i);let r=s.length-1,o=Math.ceil(s[r]/B)*B;return o+n>a&&(r++,o=0),s[r]=o+n,{name:t.name,bufferIndex:r,offset:o,length:n}}),bufferLengths:s}}function U(e){let{layers:t,bufferLengths:n}=H(D,e);return{layers:t,bufferLengths:n}}var W=[`tileCount`,`batchCount`,`budgetLimitedBatchCount`,`approximation`,`complete`],G=class{id;window;graphPartitionCount;estimatedCommandNodeCount;device;tiled;output;weights;finalPartition;constructor(i){let o=n(i,[`id`,`device`,`grid`,`tileWidth`,`tileHeight`,`halo`,`outputBounds`,`maximumTileBatchByteLength`,`graphPartition`,`input`,`modelVersion`,`weights`,`output`]),p=o.id??`raster-cloud-mask`,{device:m,modelVersion:h}=o,g=o.graphPartition;t(p,g===void 0||typeof g==`object`&&!!g,`graphPartition must supply an index and a correction view`);let _=g===void 0?void 0:n(g,[`index`,`correction`]);t(p,m?.type===`webgpu`,`device must be a WebGPU device`),t(p,h===2||h===3||h===4,`modelVersion must be 2, 3 or 4`),t(p,Array.isArray(o.input)&&o.input.length===3,`input must supply three packed bands in red, green and near-infrared order`),t(p,Array.isArray(o.weights),`weights must supply one or two encoders`),l(p,`weights.length`,o.weights.length,1,2),t(p,!!o.output,`output must supply probabilities, labels, validity, weightSum and status`),M(p,o.tileWidth,o.tileHeight);let b=v({id:p,grid:o.grid,tileWidth:o.tileWidth,tileHeight:o.tileHeight,halo:o.halo});t(p,b.tileWidth>=32&&b.tileHeight>=32,`grid.width and grid.height must each supply at least 32 pixels`);let x=Array.from(o.input,(e,r)=>{t(p,!!e,`input[${r}] must supply a float32 raster band`);let i=n(e,[`id`,`format`,`storage`,`noDataValue`,`scale`,`offset`,`validity`,`calibration`]);return{...i,noDataValue:i.noDataValue??0}}),S=n(o.output,[`probabilities`,`labels`,`validity`,`weightSum`,`status`]);t(p,!!S.labels,`output.labels must supply a packed uint32 class view`),t(p,!!S.probabilities,`output.probabilities must supply a packed float32 view`),t(p,S.status!==null&&typeof S.status==`object`,`output.status must supply five named uint32 scalars`);let C=Array.from(o.weights,(e,r)=>{t(p,!!e,`weights[${r}] must supply an encoder and buffers`);let i=n(e,[`encoder`,`buffers`,`maximumWeightBufferByteLength`]);return j(p,h,i.encoder),t(p,Array.isArray(i.buffers),`weights[${r}].buffers must supply an array of packed float32 shards`),{...i,buffers:Array.from(i.buffers)}});t(p,new Set(C.map(e=>e.encoder)).size===C.length,`weights must contain at most one model per encoder`);let w={},T=C.map(({encoder:n,buffers:r,maximumWeightBufferByteLength:i},a)=>{let o=H(p,{encoder:n,modelVersion:h,maximumWeightBufferByteLength:i});s(p,`weights[${a}].buffers`,r,o.bufferLengths.length);for(let[n,i]of o.bufferLengths.entries()){let o=`weights[${a}].buffers[${n}]`,l=r[n];u(l,[`float32`],`${p} ${o}`,p),s(p,o,l,i),t(p,!l.buffer.transient&&(l.buffer.usage&e.STORAGE)!==0,`${o} must be an imported buffer with STORAGE usage`),c(p,`${o} buffer byteLength`,l.buffer.byteLength,m.limits.maxBufferSize),w[o]=l}return{layers:o.layers,buffers:r}}),{outputGrid:E}=b.getWindow(o.outputBounds);u(S.probabilities,[`float32`],`${p} output.probabilities`,p),s(p,`output.probabilities`,S.probabilities,4*E.width*E.height),t(p,(S.probabilities.buffer.usage&e.STORAGE)!==0,`output.probabilities must include Buffer.STORAGE usage`);let D={...S,status:r(p,S.status,W)};f(p,{"output.probabilities":D.probabilities,"output.labels":D.labels,"output.validity":D.validity,"output.weightSum":D.weightSum,"output.status.complete":D.status.complete,"output.status.approximation":D.status.approximation,"output.status.tileCount":D.status.tileCount,"output.status.batchCount":D.status.batchCount,"output.status.budgetLimitedBatchCount":D.status.budgetLimitedBatchCount,"graphPartition.correction":_?.correction},w);let k=z(b.tileWidth,b.tileHeight,C.map(({encoder:e})=>({encoder:e,modelVersion:h})));c(p,`workgroup width`,64,m.limits.maxComputeWorkgroupSizeX),c(p,`workgroup invocation count`,64,m.limits.maxComputeInvocationsPerWorkgroup),c(p,`reduction workgroup storage bytes`,1024,m.limits.maxComputeWorkgroupStorageSize),c(p,`storage binding count`,5,m.limits.maxStorageBuffersPerShaderStage),c(p,`bind group count`,1,m.limits.maxBindGroups),c(p,`bindings per bind group`,5,m.limits.maxBindingsPerBindGroup);let A=[...k.scratchLengths.map(e=>e*O),O,O];for(let[e,t]of A.entries()){let n=`tile scratch[${e}]`;a(m,p,n,t,`reduce tileWidth or tileHeight`),c(p,`${n} byteLength`,t,m.limits.maxBufferSize)}let N=new y({grid:b.grid,id:p,tileWidth:o.tileWidth,tileHeight:o.tileHeight,halo:o.halo,input:x,outputBounds:o.outputBounds,blend:`linear`,maximumTileBatchByteLength:o.maximumTileBatchByteLength,graphPartition:_,output:{values:D.probabilities,labels:D.labels,validity:D.validity,weightSum:D.weightSum,status:D.status},model:{predictionChannelCount:4,receptiveFieldRadius:0,approximateTiling:!0,maximumCommandNodeCount:k.commandNodeCount+2,scratchByteLengths:A,addTileToGraph:(e,t)=>{e.add(K(e,t,k,T))}}}),P=(_?.index??0)===N.graphPartitionCount-1;t(p,N.graphPartitionCount===1||_!==void 0,`graphPartition must supply a shared correction view for ${N.graphPartitionCount} command graphs`);let F=N.estimatedCommandNodeCount;d(p,F),this.id=p,this.device=m,this.tiled=N,this.window=N.window,this.graphPartitionCount=N.graphPartitionCount,this.estimatedCommandNodeCount=F,this.output=D,this.weights=w,this.finalPartition=P}getCommandNodes(e){let{id:n,output:r}=this;t(n,e.device===this.device,`graph.device must match device`),o(n,e,Object.values(this.weights)),i(e,n,this.weights);let a=this.tiled.getCommandNodes(e),s=h(e,{id:`${n}-reset-completion`,operation:`GPURasterCloudMask`,view:r.status.complete,type:`u32`,value:`0u`});for(let e of a)e.dependsOn?.length||(e.dependsOn=[s.id]);if(!this.finalPartition)return[s,...a];let c=a[a.length-1],{width:l,height:u}=this.window.outputGrid,d=m(e,{id:`${n}-publish-probabilities`,operation:`GPURasterCloudMask`,variant:`softmax`,invocationCount:l*u,bindings:[p(`probabilities`,r.probabilities,`read_write`),p(`validity`,r.validity)],body:L});return d.dependsOn=c.dependsOn,c.dependsOn=[d.id],[s,...a.slice(0,-1),d,c]}};function K(e,t,n,r){let i=r.flatMap(({layers:e,buffers:t})=>e.map(e=>({...e,view:t[e.bufferIndex]})));function a(t,n,r){return e.createDataView(t.view.buffer,{format:`float32`,length:r,byteOffset:t.view.byteOffset+(t.offset+n)*O})}let o=t.scratch[t.scratch.length-2],s=t.scratch[t.scratch.length-1],c=[],l=[h(e,{id:`${t.id}-model-reset-completion`,operation:`GPURasterCloudMask`,view:s,type:`u32`,value:`1u`})],u=0;for(let{kernel:r,inputs:d,output:f,weight:h}of n.steps){let v=`${t.id}-model-${f.index}`,y=t.scratch[n.scratchSlots[f.index]],b=r.kind===`prediction`?t.prediction:e.createDataView(y.buffer,{format:`float32`,byteOffset:y.byteOffset,length:f.length}),x=d.map(e=>e.index<0?t.input:c[e.index]),S=h?i[u++]:void 0;if(r.kind===`convolution`&&h?.kind===`convolution`&&S){let[t]=d,n=f.channels,i=R(h)-n,c=r.groups===t.channels&&r.groups===n?_:g,u={id:v,device:e.device,shape:{batchSize:1,inputHeight:t.height,inputWidth:t.width,inputChannels:t.channels,outputChannels:n,kernelHeight:r.kernel,kernelWidth:r.kernel,paddingY:r.padding,paddingX:r.padding,strideY:r.stride,strideX:r.stride},groups:r.groups,input:x[0],weights:{format:`float32`,values:a(S,0,i)},bias:a(S,i,n),activation:r.activation,output:{values:b,status:{complete:o}}};l.push(...new c(u).getCommandNodes(e)),l.push(m(e,{id:`${v}-collect-completion`,operation:`GPURasterCloudMask`,variant:`collect-convolution-status`,invocationCount:1,bindings:[p(`layerComplete`,o),p(`tileComplete`,s,`read_write`)],body:`tileComplete[tileCompleteOffset] &= layerComplete[layerCompleteOffset];`}))}else{let n=r.kind===`prediction`?x.pop():void 0;l.push(I(e,v,{kernel:r,inputs:n?d.slice(0,-1):d,output:f,weight:h},x,b,t.validity,n,S?a(S,0,S.length):void 0,r.kind===`prediction`||r.kind===`covariance-softmax`?s:void 0))}c.push(b)}return l}var q={columns:48,rows:32},J=q.columns*q.rows,Y=C.map(({color:e})=>b(e)),X={modelVersion:4,encoder:`regnety_004`};function Z(){let{bufferLengths:e,layers:t}=U(X),n=e.map(e=>new Float32Array(e));function r(e){let{bufferIndex:r,offset:i,length:a}=t.find(t=>t.name===e);return n[r].subarray(i,i+a)}let i=r(`encoder.model.stem.conv`);i[4]=1,i[49]=-1,i[67]=1;for(let e=0;e<3;e++)r(`decoder.blocks.3.conv1.0`)[(e*96+64+e)*9+4]=1,r(`decoder.blocks.3.conv2.0`)[(e*32+e)*9+4]=1,r(`decoder.blocks.4.conv1.0`)[(e*32+e)*9+4]=1,r(`decoder.blocks.4.conv2.0`)[(e*16+e)*9+4]=1;let a=r(`segmentation_head.0`);return a[576]=.65,a[148]=2.3,a[310]=1.35,a[445]=1.5,n}var Q=x({parameters:S,rebuildOn:[`tileWidth`,`halo`],caption:`Synthetic imagery and cloud classes with deterministic illustrative weights.`,createInputs(){let e=new Float32Array(J),t=new Float32Array(J),n=new Float32Array(J);for(let r=0;r<J;r++){let i=r%q.columns,a=Math.floor(r/q.columns),o=.025*(Math.sin(.8*i+a)+Math.cos(.7*a-i)),s=Math.exp(-(((i-11)/10)**2+((a-10)/6)**2)),c=Math.exp(-(((i-26)/10)**2+((a-14)/5)**2)),l=Math.exp(-(((i-19)/11)**2+((a-23)/5)**2));e[r]=.26+o+.61*s+.24*c-.14*l,t[r]=.3+o+.25*s+.42*c-.17*l,n[r]=.56+o+.12*s-.44*l}return{red:e,green:t,nearInfrared:n,shards:Z()}},build(e,{red:t,green:n,nearInfrared:r,shards:i},a){let o=e.upload(`red`,`float32`,t),s=e.upload(`green`,`float32`,n),c=e.upload(`near-infrared`,`float32`,r),l=e.allocate(`labels`,`uint32`,J),u=e.allocate(`probabilities`,`float32`,4*J),d=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new G({device:e.device,grid:{width:q.columns,height:q.rows,affine:[10,0,0,0,-10,10*q.rows],pixelInterpretation:`area`},modelVersion:X.modelVersion,tileWidth:a.tileWidth,tileHeight:q.rows,halo:a.halo,maximumTileBatchByteLength:8*1024**2,weights:[{encoder:X.encoder,buffers:i.map((t,n)=>e.upload(`weights-${n}`,`float32`,t).view)}],input:[{id:`red`,format:`float32`,storage:{kind:`buffer`,values:o.view}},{id:`green`,format:`float32`,storage:{kind:`buffer`,values:s.view}},{id:`near-infrared`,format:`float32`,storage:{kind:`buffer`,values:c.view}}],output:{probabilities:u.view,labels:l.view,weightSum:e.allocate(`weight-sum`,`float32`,J).view,validity:e.allocate(`validity`,`uint32`,J).view,status:{complete:d(`complete`),approximation:d(`approximation`),tileCount:d(`tile-count`),batchCount:d(`batch-count`),budgetLimitedBatchCount:d(`budget-limited-batch-count`)}}})),{outputs:{redBand:o,labels:l,probabilities:u}}},interaction:{kind:`swipe`,hint:`reveal cloud classes`,rest:[.5,.5],resolve(e,{outputs:t,world:n,peek:r}){let{index:i}=T(q,n,e),a=r(t.labels)?.[i],o=r(t.probabilities),s=a===void 0?void 0:o?.[a*J+i];return E(e,a!==void 0&&s!==void 0?`${C[a].label} ${Math.round(100*s)}%`:`Red band / cloud classes`)}},draw:({outputs:e,interaction:t,world:n})=>[{layer:`raster`,...q,values:e.redBand,context:!0,ramp:`grey`,range:[0,1]},{layer:`raster`,...q,values:e.labels,ramp:`categorical`,range:[0,3],categories:Y,clip:{side:`right`,x:w(t,n)}}]});export{Q as default};