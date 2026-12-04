import{C as e,N as t,P as n,_ as r,i,j as a,v as o,w as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{rt as l}from"./dist-DkmyNt-b.js";import{d as u,g as d,n as f}from"./construction-snapshot-DoJVhTks.js";import{i as p,r as m}from"./analysis-validation-error-CvcPbFHS.js";import{i as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as g}from"./gpu-compaction-By9Qv3eQ.js";import{t as _}from"./gpu-reduction-3lRYdrui.js";import{t as v}from"./gpu-sort-DJW-ayr2.js";import{t as y}from"./gpu-similarity-search-PfFPTnbJ.js";import{a as b,d as x,s as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as C,s as w}from"./wgsl-common-BKrfDSni.js";import{n as T,t as E}from"./philox-random-CF1QEW4n.js";import{n as D}from"./define-run-CmSjKmXo.js";import{a as O}from"./pointer-overlay-BrluZLp7.js";import{Ts as k}from"./entry-preview-BpX85BBF.js";var A=4096,j=Object.freeze({stem:4,downsample:8,residual:24,pyramid:64,deep:128,keypoint:64});function M(e={},t=`image-feature-match`){let{detectionThreshold:n=.05,cosineThreshold:i=.82,inlierRadius:a=2,seed:o=0}=e;return c(t,`detectionThreshold`,n,0,1),c(t,`cosineThreshold`,i,-1,1),c(t,`inlierRadius`,a,0,512),r(t,`seed`,o,0,4294967295),new Float32Array([n,i,a,o&65535,o>>>16])}function N(e=j){let{stem:t,downsample:n,residual:r,pyramid:i,deep:a,keypoint:o}=e;function s(e,t,n,r,i=`relu`){return t.slice(1).map((a,o)=>({name:`${e}.${o}`,inputChannels:t[o],outputChannels:a,kernel:r[o],stride:n[o],activation:o===t.length-2?i:`relu`}))}return{skip:{name:`skip1.1`,inputChannels:1,outputChannels:r,kernel:1,stride:1,activation:`linear`},block1:s(`block1`,[1,t,n,n,r],[1,2,1,2],[3,3,3,3]),block2:s(`block2`,[r,r,r],[1,1],[3,3]),block3:s(`block3`,[r,i,i,64],[2,1,1],[3,3,1]),block4:s(`block4`,[64,i,i,64],[2,1,1],[3,3,3]),block5:s(`block5`,[64,a,a,a,64],[2,1,1,1],[3,3,3,1]),fusion:s(`block_fusion`,[64,i,i,64],[1,1,1],[3,3,1],`linear`),reliability:s(`heatmap_head`,[64,i,i,1],[1,1,1],[1,1,1],`sigmoid`),keypoints:s(`keypoint_head`,[64,o,o,o,65],[1,1,1,1],[1,1,1,1],`linear`)}}function P(e){return[e.outputChannels,e.inputChannels,e.kernel,e.kernel]}function F(e){return e.outputChannels*(e.inputChannels*e.kernel**2+1)}function I(e=j){let t={};return{shardLengths:Object.values(N(e)).map((e,n)=>{let r=0;for(let i of Array.isArray(e)?e:[e])t[i.name]={shard:n,offset:r,shape:P(i)},r+=F(i);return r}),layers:t}}var L=x,R=E.imageFeatureMatchAffineHypothesis.id,z=9,B=256,ee=511,V=`
fn firstPoint(pairIndex: u32) -> vec2<f32> {
  let row = compacted[compactedOffset + pairIndex];
  let base = firstOffset + 2u * row;
  return vec2<f32>(first[base], first[base + 1u]);
}
fn secondPoint(pairIndex: u32) -> vec2<f32> {
  let row = compacted[compactedOffset + pairIndex];
  let base = secondOffset + 2u * forward[forwardOffset + row];
  return vec2<f32>(second[base], second[base + 1u]);
}
`,H=`
fn affineParametersAreValid() -> bool {
  let radius = parameters[parametersOffset + 2u];
  let seedLow = parameters[parametersOffset + 3u];
  let seedHigh = parameters[parametersOffset + 4u];
  return radius >= 0.0 && radius <= 512.0 &&
    seedLow >= 0.0 && seedLow <= 65535.0 && floor(seedLow) == seedLow &&
    seedHigh >= 0.0 && seedHigh <= 65535.0 && floor(seedHigh) == seedHigh;
}
`;function U(e,t){let{id:n,maximumIterations:r,keypointCount:i,parameters:a,compacted:o,matchCount:s,forward:c,first:l,second:d,output:f}=t,p=[];function m(t,r){p.push(S(e,{...r,id:`${n}-affine-${t}`,operation:`GPUImageFeatureMatch`}))}let h=u(e,`${n}-affine-models`,`float32`,r*7),g=u(e,`${n}-affine-votes`,`uint32`,r),v=u(e,`${n}-affine-ranks`,`uint32`,r),y=u(e,`${n}-affine-winner`,`uint32`,1),x=[L(`compacted`,o),L(`matchCount`,s),L(`forward`,c),L(`first`,l),L(`second`,d),L(`parameters`,a)];m(`propose`,{bindings:[...x,L(`models`,h,`read_write`)],invocationCount:r,declarations:T+V+H,body:`
let base = modelsOffset + index * 7u;
models[base + 6u] = 0.0;
let count = matchCount[matchCountOffset];
if (count < 3u || !affineParametersAreValid()) { return; }
let seed = u32(parameters[parametersOffset + 3u]) | (u32(parameters[parametersOffset + 4u]) << 16u);
let draws = philox4x32(vec4<u32>(index, 0u, 0u, 0u), vec2<u32>(seed, ${R}u));
let anchor = draws.x % count;
let secondDraw = draws.y % (count - 1u);
let secondRow = secondDraw + select(0u, 1u, secondDraw >= anchor);
let lower = min(anchor, secondRow);
let upper = max(anchor, secondRow);
let thirdDraw = draws.z % (count - 2u);
let thirdShifted = thirdDraw + select(0u, 1u, thirdDraw >= lower);
let thirdRow = thirdShifted + select(0u, 1u, thirdShifted >= upper);
let firstAnchor = firstPoint(anchor);
let secondAnchor = secondPoint(anchor);
let firstEdge = firstPoint(secondRow) - firstAnchor;
let secondEdge = firstPoint(thirdRow) - firstAnchor;
let firstTarget = secondPoint(secondRow) - secondAnchor;
let secondTarget = secondPoint(thirdRow) - secondAnchor;
let determinant = firstEdge.x * secondEdge.y - firstEdge.y * secondEdge.x;
let sourceScale = max(dot(firstEdge, firstEdge), dot(secondEdge, secondEdge));
let targetDeterminant = firstTarget.x * secondTarget.y - firstTarget.y * secondTarget.x;
let targetScale = max(dot(firstTarget, firstTarget), dot(secondTarget, secondTarget));
if (abs(determinant) <= 1e-6 * sourceScale || abs(targetDeterminant) <= 1e-6 * targetScale) { return; }
let column = (secondEdge.y * firstTarget - firstEdge.y * secondTarget) / determinant;
let row = (firstEdge.x * secondTarget - secondEdge.x * firstTarget) / determinant;
let translation = secondAnchor - firstAnchor.x * column - firstAnchor.y * row;
models[base] = column.x;
models[base + 1u] = row.x;
models[base + 2u] = translation.x;
models[base + 3u] = column.y;
models[base + 4u] = row.y;
models[base + 5u] = translation.y;
models[base + 6u] = 1.0;`}),m(`clear-votes`,{bindings:[L(`votes`,g,`read_write`)],invocationCount:r,body:`votes[votesOffset + index] = 0u;`});let C=b(e,{id:`${n}-affine-dispatch-votes`,operation:`GPUImageFeatureMatch`,count:s,maximumItemCount:i,workgroupSize:B,invocationsPerItem:r});return p.push(C.updateNode),m(`vote`,{bindings:[...x,L(`models`,h),L(`votes`,g,`atomic`)],invocationCount:r*i,workgroupSize:B,condition:C.condition,extraResources:[{buffer:C.condition.buffer,usage:`indirect`}],declarations:V,body:`
let hypothesis = index % ${r}u;
let pairIndex = index / ${r}u;
let base = modelsOffset + hypothesis * 7u;
if (pairIndex >= matchCount[matchCountOffset] || models[base + 6u] == 0.0) { return; }
let source = firstPoint(pairIndex);
let targetPoint = secondPoint(pairIndex);
let difference = vec2<f32>(
  dot(source, vec2<f32>(models[base], models[base + 1u])) + models[base + 2u],
  dot(source, vec2<f32>(models[base + 3u], models[base + 4u])) + models[base + 5u]) - targetPoint;
let radius = parameters[parametersOffset + 2u];
if (dot(difference, difference) <= radius * radius) {
  atomicAdd(&votes[votesOffset + hypothesis], 1u);
}`}),m(`rank`,{bindings:[L(`votes`,g),L(`ranks`,v,`read_write`)],invocationCount:r,body:`
let count = votes[votesOffset + index];
ranks[ranksOffset + index] = select(0u, (count << ${z}u) |
  (${ee}u - index), count >= 3u);`}),p.push(...new _({id:`${n}-affine-best-consensus`,input:v,output:y,operation:`max`}).getCommandNodes(e)),m(`publish-fit`,{bindings:[L(`winner`,y),L(`models`,h),L(`coefficients`,f.coefficients,`read_write`),L(`inliers`,f.inlierCount,`read_write`),L(`validity`,f.validity,`read_write`)],invocationCount:1,declarations:w,body:`
let rank = winner[winnerOffset];
let valid = rank != 0u;
let selected = ${ee}u - (rank & ${ee}u);
validity[validityOffset] = select(0u, 1u, valid);
inliers[inliersOffset] = rank >> ${z}u;
for (var component = 0u; component < 6u; component++) {
  var value = getQuietNaN();
  if (valid) { value = models[modelsOffset + selected * 7u + component]; }
  coefficients[coefficientsOffset + component] = value;
}`}),m(`publish-status`,{bindings:[L(`matchCount`,s),L(`parameters`,a),L(`winner`,y),L(`iterationCount`,f.status.iterationCount,`read_write`),L(`converged`,f.status.converged,`read_write`),L(`iterationLimitReached`,f.status.iterationLimitReached,`read_write`),L(`approximation`,f.status.approximation,`read_write`)],invocationCount:1,declarations:H,body:`
let attempted = matchCount[matchCountOffset] >= 3u && affineParametersAreValid();
iterationCount[iterationCountOffset] = select(0u, ${r}u, attempted);
converged[convergedOffset] = 0u;
iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, attempted);
approximation[approximationOffset] = select(0u, 1u, winner[winnerOffset] != 0u);`}),p}function te(e){return`
rows[rowsOffset + index] = index;
let rightRow = forward[forwardOffset + index];
let threshold = parameters[parametersOffset + 1u];
var accept = false;
if (rightRow < ${e}u && threshold >= -1.0 && threshold <= 1.0 &&
    backward[backwardOffset + rightRow] == index) {
  var score = clamp(scores[scoresOffset + index], -1.0, 1.0);
  // Rounding the two square roots can make identical descriptors score below one.
  if (threshold == 1.0 && score < threshold) {
    let firstStart = firstDescriptorsOffset + index * 64u;
    let secondStart = secondDescriptorsOffset + rightRow * 64u;
    var identical = true;
    for (var component = 0u; component < 64u; component++) {
      if (firstDescriptors[firstStart + component] != secondDescriptors[secondStart + component]) {
        identical = false;
        break;
      }
    }
    if (identical) {
      score = 1.0;
      scores[scoresOffset + index] = score;
    }
  }
  accept = score >= threshold;
}
flags[flagsOffset + index] = select(0u, 1u, accept);`}var W=`
if (index >= matchCount[matchCountOffset]) { return; }
let row = compacted[compactedOffset + index];
leftRows[leftRowsOffset + index] = row;
rightRows[rightRowsOffset + index] = forward[forwardOffset + row];
scores[scoresOffset + index] = clamp(sourceScores[sourceScoresOffset + row], -1.0, 1.0);`,ne=`
override INPUT_WIDTH: u32;
override INPUT_HEIGHT: u32;
override INPUT_CHANNELS: u32;
override OUTPUT_WIDTH: u32;
override OUTPUT_CHANNELS: u32;
override FILTER_SIZE: u32;
override STRIDE: u32;
override WEIGHT_START: u32;
override ACTIVATION: u32;
`,re=`
let channel = index % OUTPUT_CHANNELS;
let pixel = index / OUTPUT_CHANNELS;
let padding = vec2<i32>(i32(FILTER_SIZE / 2u));
let origin = vec2<i32>(vec2<u32>(pixel % OUTPUT_WIDTH, pixel / OUTPUT_WIDTH) * STRIDE) - padding;
let filterWords = INPUT_CHANNELS * FILTER_SIZE * FILTER_SIZE;
let weightBase = weightsOffset + WEIGHT_START;
var result = weights[weightBase + OUTPUT_CHANNELS * filterWords + channel];
for (var filterRow = 0u; filterRow < FILTER_SIZE; filterRow++) {
  for (var filterColumn = 0u; filterColumn < FILTER_SIZE; filterColumn++) {
    let imagePosition = origin + vec2<i32>(i32(filterColumn), i32(filterRow));
    if (any(imagePosition < vec2<i32>(0)) ||
        any(imagePosition >= vec2<i32>(i32(INPUT_WIDTH), i32(INPUT_HEIGHT)))) { continue; }
    let sourceBase = sourceOffset +
      (u32(imagePosition.y) * INPUT_WIDTH + u32(imagePosition.x)) * INPUT_CHANNELS;
    for (var inputChannel = 0u; inputChannel < INPUT_CHANNELS; inputChannel++) {
      let filterIndex = channel * filterWords +
        (inputChannel * FILTER_SIZE + filterRow) * FILTER_SIZE + filterColumn;
      result += source[sourceBase + inputChannel] * weights[weightBase + filterIndex];
    }
  }
}
switch ACTIVATION {
  case 1u: { result = max(result, 0.0); }
  case 2u: { result = 1.0 / (1.0 + exp(-result)); }
  default: {}
}
destination[destinationOffset + index] = result;
`;function G(e,t,n,r){return{INPUT_WIDTH:e.width,INPUT_HEIGHT:e.height,INPUT_CHANNELS:e.channels,OUTPUT_WIDTH:t.width,OUTPUT_CHANNELS:t.channels,FILTER_SIZE:n.kernel,STRIDE:n.stride,WEIGHT_START:r,ACTIVATION:{linear:0,relu:1,sigmoid:2}[n.activation]}}function ie(e,{width:t,height:n,channels:r},i){return`
fn read_${e}(position: vec2<i32>, channel: u32) -> f32 {
  let maximum = vec2<i32>(${t-1}, ${n-1});
  ${i===`zero`?`if (any(position < vec2<i32>(0)) || any(position > maximum)) { return 0.0; } let location = position;`:`let location = clamp(position, vec2<i32>(0), maximum);`}
  return ${e}[${e}Offset + (u32(location.y) * ${t}u + u32(location.x)) * ${r}u + channel];
}
fn sample_${e}(position: vec2<f32>, channel: u32) -> f32 {
  let origin = vec2<i32>(floor(position));
  let fraction = position - vec2<f32>(origin);
  let top = mix(read_${e}(origin, channel), read_${e}(origin + vec2<i32>(1, 0), channel), fraction.x);
  let bottom = mix(read_${e}(origin + vec2<i32>(0, 1), channel),
    read_${e}(origin + vec2<i32>(1, 1), channel), fraction.x);
  return mix(top, bottom, fraction.y);
}
`}function ae(e,t){return`(vec2<f32>(position) + vec2<f32>(0.5)) *
    (vec2<f32>(${e.width}, ${e.height}) / vec2<f32>(${t.width}, ${t.height})) - vec2<f32>(0.5)`}function K(e,t){return`vec2<f32>(position) * (vec2<f32>(${e/8}, ${t/8}) /
    vec2<f32>(${e-1}, ${t-1})) - vec2<f32>(0.5)`}function oe(e){let t=e/8;return`
let base = logitsOffset + index * 65u;
var largest = logits[base];
for (var channel = 1u; channel < 65u; channel++) {
  largest = max(largest, logits[base + channel]);
}
var denominator = 0.0;
for (var channel = 0u; channel < 65u; channel++) {
  denominator += exp(logits[base + channel] - largest);
}
let cellOrigin = (index / ${t}u) * 8u * ${e}u + (index % ${t}u) * 8u;
for (var channel = 0u; channel < 64u; channel++) {
  let row = cellOrigin + (channel / 8u) * ${e}u + channel % 8u;
  heatmap[heatmapOffset + row] = exp(logits[base + channel] - largest) / denominator;
}
`}function se(e,t){return`
let position = vec2<i32>(i32(index % ${e}u), i32(index / ${e}u));
let probability = heatmap[heatmapOffset + index];
let threshold = parameters[parametersOffset];
var accepted = invalidCount[invalidCountOffset] == 0u &&
  threshold >= 0.0 && threshold <= 1.0 && probability > threshold;
if (accepted) {
  for (var deltaRow = -2; deltaRow <= 2; deltaRow++) {
    for (var deltaColumn = -2; deltaColumn <= 2; deltaColumn++) {
      let neighbour = position + vec2<i32>(deltaColumn, deltaRow);
      if (all(neighbour >= vec2<i32>(0)) &&
          all(neighbour < vec2<i32>(${e}, ${t}))) {
        let neighbourRow = u32(neighbour.y) * ${e}u + u32(neighbour.x);
        accepted = accepted && heatmap[heatmapOffset + neighbourRow] <= probability;
      }
    }
  }
}
let score = probability * sample_reliability(${K(e,t)}, 0u);
accepted = accepted && score > 0.0 && score <= 1.0;
// Positive floats have monotonically increasing unsigned bit patterns.
keys[keysOffset + index] = select(0xffffffffu, ~bitcast<u32>(score), accepted);
flags[flagsOffset + index] = select(0u, 1u, accepted);
rows[rowsOffset + index] = index;
`}var ce=`
let base = index * 64u;
var maxMagnitude = 0.0;
var allFinite = true;
for (var channel = 0u; channel < 64u; channel++) {
  let component = source[sourceOffset + base + channel];
  allFinite = allFinite && isFiniteValue(component);
  maxMagnitude = max(maxMagnitude, abs(component));
}
if (!allFinite) {
  for (var channel = 0u; channel < 64u; channel++) {
    destination[destinationOffset + base + channel] = getQuietNaN();
  }
  return;
}
// Use a power-of-two prescale for very large inputs so reciprocals of the scale stay normal.
let prescale = select(1.0, 0.25, maxMagnitude > 1e30);
let scale = max(maxMagnitude * prescale, 1e-12);
var normSquared = 0.0;
for (var channel = 0u; channel < 64u; channel++) {
  let scaled = (source[sourceOffset + base + channel] * prescale) / scale;
  normSquared += scaled * scaled;
}
let norm = max(sqrt(normSquared), 1e-12 / scale);
for (var channel = 0u; channel < 64u; channel++) {
  let scaled = (source[sourceOffset + base + channel] * prescale) / scale;
  destination[destinationOffset + base + channel] = scaled / norm;
}
`;function le(e,t,n,r){return`
validity[validityOffset + index] = 0u;
if (index >= ${e*t}u) { return; }
let key = sortedKeys[sortedKeysOffset + index];
if (key == 0xffffffffu) { return; }
let row = sortedRows[sortedRowsOffset + index];
let position = vec2<u32>(row % ${e}u, row / ${e}u);
let original = ${ae({width:n,height:r},{width:e,height:t})};
coordinates[coordinatesOffset + 2u * index] = original.x;
coordinates[coordinatesOffset + 2u * index + 1u] = original.y;
scores[scoresOffset + index] = bitcast<f32>(~key);
var components: array<f32, 64>;
// Bilinear interpolation of the normalized dense field bounds each finite component by one.
var normSquared = 0.0;
for (var channel = 0u; channel < 64u; channel++) {
  let component = sample_source(${K(e,t)}, channel);
  components[channel] = component;
  normSquared += component * component;
}
let usable = normSquared > 1e-24 && isFiniteValue(normSquared);
validity[validityOffset + index] = select(0u, 1u, usable);
let norm = select(1.0, sqrt(normSquared), usable);
for (var channel = 0u; channel < 64u; channel++) {
  descriptors[descriptorsOffset + index * 64u + channel] =
    select(0.0, components[channel] / norm, usable);
}
`}var q=`GPUImageFeatureMatch`,J=x;function ue(t,n,r){let{id:a,architecture:o,weights:s,parameters:c,keypointCount:l,output:d}=n;m(a,t===n.graph,`input and output views must belong to the target graph`),e(t.device,a,`largest planned storage binding`,n.largestStorageBindingByteLength,`use smaller images, fewer keypoints or additional weight shards`);let f=[],p=(e,n)=>{f.push(S(t,{id:`${a}-${e}`,operation:q,...n}))},h=(e,n,r)=>u(t,`${a}-${e}`,n,r),b=(e,t)=>h(e,`float32`,t),x=(e,t)=>h(e,`uint32`,t),T=(e,t,n,r=1)=>({width:t,height:n,channels:r,view:b(e,t*n*r)});function E(e,n,r){f.push(...new _({id:`${a}-${e}`,input:n,output:r,operation:`sum`}).getCommandNodes(t))}function D(e,t,n){p(e,{bindings:[J(`source`,t),J(`destination`,n,`read_write`)],invocationCount:1,body:`destination[destinationOffset] = source[sourceOffset];`})}function O(e,t,n){p(e,{bindings:[J(`source`,t.view),J(`destination`,n.view,`read_write`)],invocationCount:n.view.length,declarations:ie(`source`,t,`clamp`),body:`
let position = vec2<u32>(index % ${n.width}u, index / ${n.width}u);
destination[destinationOffset + index] = sample_source(${ae(t,n)}, 0u);`})}function k(e,t,n){let r=`${e}-${n.name}`,i=T(r,t.width/n.stride,t.height/n.stride,n.outputChannels),a=s.layers[n.name];return p(r,{bindings:[J(`source`,t.view),J(`weights`,s.shards[a.shard]),J(`destination`,i.view,`read_write`)],invocationCount:i.view.length,declarations:ne,constants:G(t,i,n,a.offset),body:re}),i}function A(e,n,i){let{width:s,height:u,sourceWidth:d,sourceHeight:m,bands:h}=n,g=s*u,_=s/8,y=u/8,S=_*y,D=(t,n)=>p(`${e}-${t}`,n);function A(t,n){r&&f.push(...r(e,t,n))}let j=T(`${e}-grey`,d,m),M=x(`${e}-invalid-flags`,j.view.length),N=i.status.invalidCount??x(`${e}-invalid-count`,1),P=h.map((e,t)=>`band${t}`),F=h.flatMap(({validity:e},t)=>e?[J(`mask${t}`,e)]:[]);D(`grayscale`,{bindings:[...h.map(({values:e},t)=>J(P[t],e)),...F,J(`grey`,j.view,`read_write`),J(`invalid`,M,`read_write`)],invocationCount:j.view.length,declarations:C,body:`
${P.map((e,t)=>`let sample${t} = ${e}[${e}Offset + index];`).join(`
`)}
let accepted = ${h.flatMap(({validity:e},t)=>[`(isFiniteValue(sample${t}) && sample${t} >= 0.0 && sample${t} <= 1.0)`,...e?[`mask${t}[mask${t}Offset + index] != 0u`]:[]]).join(` && `)};
invalid[invalidOffset + index] = select(1u, 0u, accepted);
grey[greyOffset + index] = select(0.0,
  (${h.map((e,t)=>`sample${t}`).join(` + `)}) / ${h.length}.0, accepted);`}),E(`${e}-reduce-invalid`,M,N);let I=j;(s!==d||u!==m)&&(I=T(`${e}-resized`,s,u),O(`${e}-resize`,j,I));let L=b(`${e}-intensity-sum`,1),R=b(`${e}-deviations`,g),z=b(`${e}-deviation-sum`,1),B=T(`${e}-normalized`,s,u);E(`${e}-sum-intensity`,I.view,L);let ee=`let centered = source[sourceOffset + index] - total[totalOffset] / ${g}.0;`;D(`square-deviations`,{bindings:[J(`source`,I.view),J(`total`,L),J(`deviations`,R,`read_write`)],invocationCount:g,body:`${ee} deviations[deviationsOffset + index] = centered * centered;`}),E(`${e}-sum-deviations`,R,z),D(`instance-normalization`,{bindings:[J(`source`,I.view),J(`total`,L),J(`variance`,z),J(`destination`,B.view,`read_write`)],invocationCount:g,body:`${ee} destination[destinationOffset + index] = centered * inverseSqrt(variance[varianceOffset] / ${g}.0 + 1e-5);`}),A(`normalized`,B.view);let V=T(`${e}-pooled`,s/4,u/4);D(`pool-skip`,{bindings:[J(`source`,B.view),J(`destination`,V.view,`read_write`)],invocationCount:V.view.length,body:`
let anchor = (index / ${V.width}u) * 4u * ${s}u + (index % ${V.width}u) * 4u;
var total = 0.0;
for (var row = 0u; row < 4u; row++) {
  for (var column = 0u; column < 4u; column++) {
    total += source[sourceOffset + anchor + row * ${s}u + column];
  }
}
destination[destinationOffset + index] = total / 16.0;`});let H=(t,n)=>n.reduce((t,n)=>k(e,t,n),t),U=k(e,V,o.skip),te=H(B,o.block1),W=T(`${e}-residual`,U.width,U.height,U.channels);D(`add-skip`,{bindings:[J(`source`,te.view),J(`skip`,U.view),J(`destination`,W.view,`read_write`)],invocationCount:W.view.length,body:`destination[destinationOffset + index] = source[sourceOffset + index] + skip[skipOffset + index];`}),A(`residual`,W.view);let ne=H(W,o.block2),re=H(ne,o.block3),G=H(re,o.block4),K=H(G,o.block5);A(`block2`,ne.view),A(`block3`,re.view),A(`block4`,G.view),A(`block5`,K.view);let q=T(`${e}-pyramid`,_,y,re.channels);D(`add-pyramid`,{bindings:[J(`fine`,re.view),J(`middle`,G.view),J(`coarse`,K.view),J(`destination`,q.view,`read_write`)],invocationCount:q.view.length,declarations:ie(`middle`,G,`clamp`)+ie(`coarse`,K,`clamp`),body:`
let channel = index % ${q.channels}u;
let pixel = index / ${q.channels}u;
let position = vec2<u32>(pixel % ${_}u, pixel / ${_}u);
destination[destinationOffset + index] = fine[fineOffset + index] +
  sample_middle(${ae(G,q)}, channel) +
  sample_coarse(${ae(K,q)}, channel);`}),A(`pyramid`,q.view);let ue=H(q,o.fusion),de=H(ue,o.reliability);A(`descriptors`,ue.view),A(`reliability`,de.view);let Y=T(`${e}-unfolded`,_,y,64);D(`unfold-cells`,{bindings:[J(`source`,B.view),J(`destination`,Y.view,`read_write`)],invocationCount:Y.view.length,body:`
let cell = index / 64u;
let channel = index % 64u;
let column = (cell % ${_}u) * 8u + channel % 8u;
let row = (cell / ${_}u) * 8u + channel / 8u;
destination[destinationOffset + index] = source[sourceOffset + row * ${s}u + column];`});let fe=H(Y,o.keypoints);A(`logits`,fe.view);let pe=b(`${e}-heatmap`,g);D(`spatial-softmax`,{bindings:[J(`logits`,fe.view),J(`heatmap`,pe,`read_write`)],invocationCount:S,body:oe(s)}),A(`heatmap`,pe);let X=T(`${e}-unit-descriptors`,_,y,64);D(`normalize-descriptor-map`,{bindings:[J(`source`,ue.view),J(`destination`,X.view,`read_write`)],invocationCount:S,declarations:C+w,body:ce}),A(`unit-descriptors`,X.view);let me=x(`${e}-keys`,g),he=x(`${e}-rows`,g),ge=x(`${e}-candidate-flags`,g),_e=x(`${e}-sorted-keys`,g),ve=x(`${e}-sorted-rows`,g);return D(`nms-and-rank-keys`,{bindings:[J(`heatmap`,pe),J(`reliability`,de.view),J(`invalidCount`,N),J(`parameters`,c),J(`keys`,me,`read_write`),J(`rows`,he,`read_write`),J(`flags`,ge,`read_write`)],invocationCount:g,declarations:ie(`reliability`,de,`zero`),body:se(s,u)}),E(`${e}-required-keypoints`,ge,i.status.requiredCount),f.push(...new v({id:`${a}-${e}-sort-keypoints`,keys:me,values:he,outputKeys:_e,outputValues:ve,algorithm:`bitonic`,direction:`ascending`}).getCommandNodes(t)),D(`sample-top-keypoints`,{bindings:[J(`sortedKeys`,_e),J(`sortedRows`,ve),J(`source`,X.view),J(`coordinates`,i.coordinates,`read_write`),J(`scores`,i.scores,`read_write`),J(`descriptors`,i.descriptors,`read_write`),J(`validity`,i.validity,`read_write`)],invocationCount:l,declarations:C+ie(`source`,X,`zero`),body:le(s,u,d,m)}),D(`publish-keypoint-counts`,{bindings:[J(`required`,i.status.requiredCount),J(`count`,i.status.count,`read_write`),J(`overflow`,i.status.overflow,`read_write`)],invocationCount:1,body:`
let total = required[requiredOffset];
count[countOffset] = min(${l}u, total);
overflow[overflowOffset] = select(0u, 1u, total > ${l}u);`}),N}let j=A(`first`,n.first,d.first),M=A(`second`,n.second,d.second);function N(e,n,r){let o=x(`${e}-ids`,l),s=b(`${e}-scores`,l),c=x(`${e}-counts`,l),u=e=>({dimensions:64,rowCount:l,chunks:[{values:e.descriptors,rowCount:l,rowStride:64,sourceRowOffset:0,byteOffset:e.descriptors.byteOffset,validity:e.validity}]}),d=new y({id:`${a}-${e}`,queries:u(r),dataset:u(n),outputIds:o,outputScores:s,resultCounts:c,k:1,metric:`cosine`});return f.push(...i(t,()=>d.addToGraph(t))),{outputIds:o,outputScores:s}}let P=N(`first-to-second`,d.second,d.first),F=N(`second-to-first`,d.first,d.second),I=x(`match-rows`,l),L=x(`match-flags`,l),R=x(`compacted-matches`,l),z=x(`match-count`,1);p(`select-mutual-matches`,{bindings:[J(`forward`,P.outputIds),J(`backward`,F.outputIds),J(`scores`,P.outputScores,`read_write`),J(`firstDescriptors`,d.first.descriptors),J(`secondDescriptors`,d.second.descriptors),J(`parameters`,c),J(`rows`,I,`read_write`),J(`flags`,L,`read_write`)],invocationCount:l,body:te(l)}),f.push(...new g({id:`${a}-compact-matches`,input:I,flags:L,output:R,count:z}).getCommandNodes(t));let B=d.matches;return p(`publish-matches`,{bindings:[J(`matchCount`,z),J(`compacted`,R),J(`forward`,P.outputIds),J(`sourceScores`,P.outputScores),J(`leftRows`,B.leftRows,`read_write`),J(`rightRows`,B.rightRows,`read_write`),J(`scores`,B.scores,`read_write`)],invocationCount:B.capacity,body:W}),D(`publish-required-matches`,z,B.status.requiredCount),p(`publish-match-counts`,{bindings:[J(`required`,z),J(`count`,B.status.count,`read_write`),J(`overflow`,B.status.overflow,`read_write`)],invocationCount:1,body:`
let total = required[requiredOffset];
count[countOffset] = min(${B.capacity}u, total);
overflow[overflowOffset] = select(0u, 1u, total > ${B.capacity}u);`}),B.status.complete&&p(`publish-completeness`,{bindings:[J(`overflow`,B.status.overflow),J(`invalidFirst`,j),J(`invalidSecond`,M),J(`parameters`,c),J(`complete`,B.status.complete,`read_write`)],invocationCount:1,body:`
let detection = parameters[parametersOffset];
let cosine = parameters[parametersOffset + 1u];
complete[completeOffset] = select(0u, 1u, invalidFirst[invalidFirstOffset] == 0u &&
  invalidSecond[invalidSecondOffset] == 0u && overflow[overflowOffset] == 0u &&
  detection >= 0.0 && detection <= 1.0 && cosine >= -1.0 && cosine <= 1.0);`}),d.affine&&f.push(...U(t,{id:a,maximumIterations:n.maximumIterations,keypointCount:l,parameters:c,compacted:R,matchCount:z,forward:P.outputIds,first:d.first.coordinates,second:d.second.coordinates,output:d.affine})),f}var de=class{id;estimatedCommandNodeCount;estimatedPeakActivationByteLength;plan;constructor(e){this.plan=_e(e),this.id=this.plan.id,this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount,this.estimatedPeakActivationByteLength=this.plan.estimatedPeakActivationByteLength}getCommandNodes(e){return ue(e,this.plan)}},Y=[`count`,`requiredCount`,`overflow`],fe=[...Y,`invalidCount`],pe=[...Y,`complete`],X=[`iterationCount`,`converged`,`iterationLimitReached`,`approximation`],me=[`stem`,`downsample`,`residual`,`pyramid`,`deep`,`keypoint`],he=192,ge=4;function _e(t){let i=f(t,[`id`,`first`,`second`,`weights`,`channels`,`keypointCount`,`maximumIterations`,`parameters`,`output`]),{id:a,keypointCount:c,maximumIterations:u,channels:g,architecture:_}=ve(i);m(a,!!i.output,`output must supply first, second and matches`);let v=f(i.output,[`first`,`second`,`matches`,`affine`]);m(a,!!v.affine==u>0,`output.affine and maximumIterations must be supplied together`);let y=Se(a,`first`,i.first),b=Se(a,`second`,i.second);ye(a,`parameters`,i.parameters,`float32`,5);let x={parameters:i.parameters};for(let[e,t]of[[`first`,y],[`second`,b]])t.bands.forEach((t,n)=>{x[`${e}.bands[${n}].values`]=t.values,x[`${e}.bands[${n}].validity`]=t.validity});let S=Ce(a,i.weights,Object.values(_).flat());S.shards.forEach((e,t)=>{x[`weights.shards[${t}]`]=e});let C={};function w(e,t,n,r){ye(a,e,t,n,r),C[e]=t}function T(e,t){m(a,!!t,`${e} must supply keypoint output views`);let r=f(t,[`coordinates`,`scores`,`descriptors`,`validity`,`status`]),i=be(a,`${e}.status`,r.status,fe);w(`${e}.coordinates`,r.coordinates,`float32`,c*2),w(`${e}.scores`,r.scores,`float32`,c),w(`${e}.descriptors`,r.descriptors,`float32`,c*64),w(`${e}.validity`,r.validity,`uint32`,c);for(let t of fe)i[t]!==void 0&&w(`${e}.status.${t}`,i[t],`uint32`,1);return n(a,{[`${e}.status.count`]:i.count,[`${e}.status.overflow`]:i.overflow},{[`${e}.status.requiredCount`]:i.requiredCount}),{...r,status:i}}function E(e){m(a,!!e,`output.matches must supply match output views`);let t=f(e,[`leftRows`,`rightRows`,`scores`,`status`]),n=be(a,`output.matches.status`,t.status,pe),i=t.leftRows?.length;r(a,`output.matches.leftRows length`,i,1,c),w(`output.matches.leftRows`,t.leftRows,`uint32`,i),w(`output.matches.rightRows`,t.rightRows,`uint32`,i),w(`output.matches.scores`,t.scores,`float32`,i);for(let e of pe)n[e]!==void 0&&w(`output.matches.status.${e}`,n[e],`uint32`,1);return{...t,status:n,capacity:i}}function D(e){let t=f(e,[`coefficients`,`inlierCount`,`validity`,`status`]),n=be(a,`output.affine.status`,t.status,X);w(`output.affine.coefficients`,t.coefficients,`float32`,6),w(`output.affine.inlierCount`,t.inlierCount,`uint32`,1),w(`output.affine.validity`,t.validity,`uint32`,1);for(let e of X)w(`output.affine.status.${e}`,n[e],`uint32`,1);return{...t,status:n}}let O={first:T(`output.first`,v.first),second:T(`output.second`,v.second),matches:E(v.matches),affine:v.affine&&D(v.affine)};h(a,C),s(a,C,x),n(a,{"output.matches.status.complete":O.matches.status.complete},{"output.matches.status.overflow":O.matches.status.overflow,"output.first.status.invalidCount":O.first.status.invalidCount,"output.second.status.invalidCount":O.second.status.invalidCount});let k=i.parameters.buffer.graph;m(a,k instanceof p,`parameters must belong to a GPUCommandGraph`);let{device:A}=k;m(a,A.limits.maxStorageBuffersPerShaderStage>=8,`device.maxStorageBuffersPerShaderStage must be at least 8`),m(a,Math.min(A.limits.maxComputeInvocationsPerWorkgroup,A.limits.maxComputeWorkgroupSizeX)>=256,`device workgroup X and invocation limits must both be at least 256`);let j=0;for(let[e,t]of Object.entries({...x,...C}))t&&(m(a,t.buffer.graph===k,`${e} must belong to the parameters graph`),m(a,(t.buffer.usage&l.STORAGE)!==0,`${e} buffer usage must include Buffer.STORAGE`),N(e,(t.length+d(t))*4),M(e,t.buffer.byteLength));function M(e,t){m(a,t<=A.limits.maxBufferSize,`${e} buffer bytes must be at most device.maxBufferSize (${A.limits.maxBufferSize})`)}function N(t,n){e(A,a,t,n,`use smaller views or additional weight shards`),m(a,n/4<=4294967295,`${t} must be addressable by 32-bit WGSL indices`),j=Math.max(j,n)}let P=0,F=0;for(let[e,t]of[[`first`,y],[`second`,b]]){let n=t.width*t.height,r=t.sourceWidth*t.sourceHeight,i=n/64,a=[r,r,n,n,n,n/16,n/16*g.residual,i*64,i*64,i*64,n],o=Math.ceil(Math.log2(n)),s=2**o;P+=o*(o+1)/2+ge;let c=[n,n,n,n,n,s,s,s,s],l=[...a,...c],u={skip:n/16,block1:n,block2:n/16,block3:n/16,block4:i,block5:n/256,fusion:i,reliability:i,keypoints:i};for(let t of Object.keys(u)){let n=u[t],r=_[t];for(let t of Array.isArray(r)?r:[r]){n/=t.stride**2;let r=n*t.outputChannels;N(`${e} activation ${t.name}`,r*4),M(`${e} activation ${t.name}`,r*4),F+=r}}l.forEach((t,n)=>{N(`${e} activation scratch[${n}]`,t*4),M(`${e} activation scratch[${n}]`,t*4),F+=t})}let I=4*Math.max(c,u*7,3);N(`matching and affine scratch`,I),M(`matching and affine scratch`,I);let L=c*32+u*10+256,R=4*(F+L),z=104+P+he;return o(a,z),{id:a,graph:k,keypointCount:c,maximumIterations:u,parameters:i.parameters,architecture:_,weights:S,first:y,second:b,output:O,estimatedCommandNodeCount:z,estimatedPeakActivationByteLength:R,largestStorageBindingByteLength:j}}function ve(e){let t=f(e,[`id`,`keypointCount`,`maximumIterations`,`channels`]),n=t.id??`image-feature-match`,i=t.keypointCount??4096;r(n,`keypointCount`,i,1,A);let a=t.maximumIterations??0;t.maximumIterations!==void 0&&r(n,`maximumIterations`,a,1,256);let o=f(t.channels??j,me);for(let e of me)r(n,`channels.${e}`,o[e],1,4294967295);return{id:n,keypointCount:i,maximumIterations:a,channels:o,architecture:N(o)}}function ye(e,n,r,i,o){a(r,[i],`${e} ${n}`,e),t(e,n,r,o)}function be(e,t,n,r){m(e,!!n,`${t} must supply ${r.join(`, `)} scalar views`);for(let i of Object.keys(n))m(e,r.some(e=>e===i),`${t}.${i} must be one of ${r.join(`, `)}`);let i=f(n,r);for(let n of r)n!==`invalidCount`&&n!==`complete`&&m(e,!!i[n],`${t}.${String(n)} must supply one uint32 row`);return i}function xe(e,t,n){m(e,!!n,`${t}.grid must declare width and height`);let{width:i,height:a}=f(n,[`width`,`height`]);return r(e,`${t}.grid.width`,i,32,512),r(e,`${t}.grid.height`,a,32,512),{width:i,height:a}}function Se(e,t,n){m(e,!!n,`${t} must supply a grid and bands`);let{grid:r,bands:i}=f(n,[`grid`,`bands`]),{width:a,height:o}=xe(e,t,r);return m(e,Array.isArray(i)&&(i.length===1||i.length===3),`${t}.bands must contain one grayscale or three RGB bands`),{bands:Array.from(i,(n,r)=>{let i=`${t}.bands[${r}]`;m(e,!!n,`${i} must be a float32 buffer band`);let{format:s,storage:c,validity:l,noDataValue:u,scale:d,offset:p}=f(n,[`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);m(e,s===`float32`&&c?.kind===`buffer`,`${i} must be a float32 buffer band`),m(e,u===void 0,`${i}.noDataValue must be undefined; supply validity flags`),m(e,(d===void 0||d===1)&&(p===void 0||p===0),`${i}.scale and offset must be identity (1 and 0)`);let{values:h}=f(c,[`values`]);return ye(e,`${i}.values`,h,`float32`,a*o),l!==void 0&&ye(e,`${i}.validity`,l,`uint32`,a*o),{values:h,validity:l}}),sourceWidth:a,sourceHeight:o,width:Math.floor(a/32)*32,height:Math.floor(o/32)*32}}function Ce(e,t,n){m(e,!!t,`weights must supply shards and layout`);let{shards:r,layout:i}=f(t,[`shards`,`layout`]),a=we(e,r,i,n),o=Array.from(r);return o.forEach((t,n)=>{ye(e,`weights.shards[${n}]`,t,`float32`,a.shardLengths[n])}),{shards:o,layers:a.layers}}function we(e,t,n,i){m(e,!!n,`weights.layout must supply shardLengths and layers`);let{shardLengths:a,layers:o}=f(n,[`shardLengths`,`layers`]);m(e,Array.isArray(t)&&Array.isArray(a)&&t.length===a.length,`weights.shards length must equal weights.layout.shardLengths length`),r(e,`weights.shards length`,t.length,1,i.length),m(e,!!o&&Object.keys(o).length===i.length,`weights.layout.layers must contain exactly ${i.length} XFeat convolution layers`);let s=[...a],c=s.map((t,n)=>(r(e,`weights.layout.shardLengths[${n}]`,t,1,4294967295),[])),l=Object.fromEntries(i.map(t=>{let n=`weights.layout.layers[${t.name}]`,i=o[t.name];m(e,!!(i&&Object.hasOwn(o,t.name)),`${n} must exist`);let{shard:a,offset:l,shape:u}=f(i,[`shard`,`offset`,`shape`]),d=P(t);m(e,Array.isArray(u)&&u.length===d.length&&d.every((e,t)=>e===u[t]),`${n}.shape must be [${d.join(`, `)}]`),r(e,`${n}.shard`,a,0,s.length-1);let p=F(t);return m(e,Number.isSafeInteger(p)&&p<=s[a],`${n} needs ${p} coefficients and biases; shard capacity is ${s[a]}`),r(e,`${n}.offset`,l,0,s[a]-p),c[a].push({offset:l,end:l+p,name:n}),[t.name,{shard:a,offset:l,shape:d}]}));return c.forEach((t,n)=>{let r=0;for(let n of t.sort((e,t)=>e.offset-t.offset))m(e,n.offset===r,`${n.name}.offset must equal ${r} for packed, disjoint layers`),r=n.end;m(e,r===s[n],`weights.layout.shardLengths[${n}] must equal the packed extent ${r}`)}),{shardLengths:s,layers:l}}var Z={width:64,height:64},Te=Z.width+6,Q=Te+Z.width,$=32,Ee={stem:2,downsample:3,residual:4,pyramid:5,deep:6,keypoint:7};function De(e){let t=Math.imul(e^e>>>16,2146121005);return t=Math.imul(t^t>>>15,2221713035),(t^t>>>16)>>>0}function Oe(e){let t=0,n=e.shardLengths.map(e=>{let n=t;return t+=e,n}),r=e.shardLengths.map(e=>new Float32Array(e));for(let{shard:t,offset:i,shape:a}of Object.values(e.layers)){let[e,o,s]=a,c=o*s**2,l=e*c,u=1.6/Math.sqrt(c);for(let a=0;a<l+e;a++){let e=(De(n[t]+i+a)&65535)/32768-1;r[t][i+a]=e*(a<l?u:.2)}}return r}function ke(e,t){return Float32Array.from({length:Z.width*Z.height},(n,r)=>{let i=r%Z.width-e,a=Math.floor(r/Z.width)-t;return i<0||i>=Z.width||a<0||a>=Z.height?.5:((De(i*719+a*93251)&255)+3*(De(Math.floor(i/5)*631+Math.floor(a/5)*56807+47)&255)+(7*i+13*a&127))/1152})}var Ae=D({parameters:k,caption:`Mutual XFeat links on translated textures with illustrative weights.`,createInputs:({world:e})=>({world:e,first:ke(0,0),second:ke(8,-8)}),build(e,t){let n=(t,n)=>({grid:Z,bands:[{id:t,format:`float32`,storage:{kind:`buffer`,values:e.upload(t,`float32`,n).view}}]}),r=new Float32Array(Q*Z.height).fill(NaN);for(let e=0;e<Z.height;e++){let n=e*Z.width,i=n+Z.width;r.set(t.first.subarray(n,i),e*Q),r.set(t.second.subarray(n,i),e*Q+Te)}let i=t=>({count:e.allocate(`${t}-count`,`uint32`,1),requiredCount:e.allocate(`${t}-required`,`uint32`,1).view,overflow:e.allocate(`${t}-overflow`,`uint32`,1).view}),a=t=>{let n=e.allocate(`${t}-pixels`,`float32`,64),{count:r,...a}=i(t);return{coordinates:n,views:{coordinates:n.view,scores:e.allocate(`${t}-scores`,`float32`,$).view,descriptors:e.allocate(`${t}-descriptors`,`float32`,64*$).view,validity:e.allocate(`${t}-validity`,`uint32`,$).view,status:{...a,count:r.view}}}},o=a(`first`),s=a(`second`),c=e.allocate(`left-rows`,`uint32`,$),l=e.allocate(`right-rows`,`uint32`,$),{count:u,...d}=i(`matches`),f=e.allocate(`thresholds`,`float32`,5),p=I(Ee),m=Oe(p).map((t,n)=>e.upload(`weights-${n}`,`float32`,t).view);return e.graph.add(new de({first:n(`first`,t.first),second:n(`second`,t.second),channels:Ee,keypointCount:$,weights:{shards:m,layout:p},parameters:f.view,output:{first:o.views,second:s.views,matches:{leftRows:c.view,rightRows:l.view,scores:e.allocate(`cosine`,`float32`,$).view,status:{...d,count:u.view}}}})),{outputs:{display:e.upload(`image-pair`,`float32`,r),first:o.coordinates,second:s.coordinates,leftRows:c,rightRows:l,count:u},update:({detectionThreshold:e,cosineThreshold:t})=>f.write(M({detectionThreshold:e,cosineThreshold:t}))}},async afterRun({inputs:{world:e},outputs:t,upload:n,read:r}){let[i,a,o,s,c]=await Promise.all([r(t.count),r(t.leftRows),r(t.rightRows),r(t.first),r(t.second)]),[l]=new Uint32Array(i.buffer,i.byteOffset,1);if(l===0)return null;let u=new Uint32Array(a.buffer,a.byteOffset,l),d=new Uint32Array(o.buffer,o.byteOffset,l),f=new Float32Array(s.buffer,s.byteOffset,64),p=new Float32Array(c.buffer,c.byteOffset,64),m=new Float32Array(4*l);for(let t=0;t<l;t++){let n=2*u[t],r=2*d[t];m[4*t]=(f[n]+.5)/Q*e.width,m[4*t+1]=(1-(f[n+1]+.5)/Z.height)*e.height,m[4*t+2]=(p[r]+Te+.5)/Q*e.width,m[4*t+3]=(1-(p[r+1]+.5)/Z.height)*e.height}return n(`match-links`,`float32x4`,m)},interaction:O(k,{kind:`pad`,hint:`filter feature matches`,x:`detectionThreshold`,y:`cosineThreshold`,decorate:({detectionThreshold:e,cosineThreshold:t},n)=>({glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:`Detection ${e.toFixed(3)} · cosine ${t.toFixed(3)}`})}),draw:({outputs:e,extra:t})=>[{layer:`raster`,context:!0,values:e.display,columns:Q,rows:Z.height,ramp:`grey`,range:[0,1]},...t?[{layer:`lines`,segments:t}]:[]]});export{Ae as default};