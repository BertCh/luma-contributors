import{d as e,s as t,t as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r}from"./analysis-validation-error-CvcPbFHS.js";import{rt as i}from"./dist-DkmyNt-b.js";import{d as a,g as o,n as s,r as c}from"./construction-snapshot-DoJVhTks.js";import{b as l}from"./spatial-context-DmS4L1rK.js";import{C as u,D as d,N as f,O as p,_ as m,j as h,v as g,w as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as v}from"./gpu-matmul-BAxBjl_e.js";import{t as y}from"./gpu-segmented-reduction-CKOHljCl.js";import{p as b,s as x}from"./wgsl-common-BKrfDSni.js";import{t as S}from"./gpu-neural-convolution-DS14Q7wQ.js";import{t as C}from"./gpu-neural-depthwise-convolution-CQUFR807.js";import{t as w}from"./gpu-neural-mat-mul-BDyfHU_6.js";import{t as T}from"./gpu-neural-residual-layer-norm-BeTu_mkH.js";import{c as E,i as ee,o as D,r as O}from"./optical-flow-kernels-DA4fDvyS.js";import{n as k}from"./define-run-CmSjKmXo.js";import{So as A}from"./entry-preview-BpX85BBF.js";var j=4096,M=`resnet_torch.initial_conv`,te=[64,128,256,256],ne=[1,2,2,1],N=`torch_cost_volume_track_mods`,P=`torch_pips_mixer`;function re(e,t){return`resnet_torch.block_groups.${e}.blocks.${t}`}function ie(e){return`extra_convs.blocks.${e}`}function ae(e){return`${P}.blocks.${e}`}function F(){let e={},t=0;function n(n,r){e[n]=r,t+=r.reduce((e,t)=>e*t,1)}function r(e,t,r=!0){n(`${e}.weight`,t),r&&n(`${e}.bias`,[t[0]])}r(M,[64,3,7,7],!1);let i=64;for(let[e,t]of te.entries())for(let n of[0,1]){let a=re(e,n);n===0&&r(`${a}.proj_conv`,[t,i,1,1],!1),r(`${a}.bn_0`,[i]),r(`${a}.conv_0`,[t,i,3,3],!1),r(`${a}.bn_1`,[t]),r(`${a}.conv_1`,[t,t,3,3],!1),i=t}for(let e=0;e<5;e++){let t=ie(e);r(`${t}.layer_norm`,[256]),r(`${t}.conv`,[1024,256,3,3]),r(`${t}.conv_1`,[256,1024,3,3])}r(`${N}.hid1`,[16,1,3,3]),r(`${N}.hid2`,[1,16,3,3]),r(`${N}.hid3`,[32,16,3,3]),r(`${N}.hid4`,[16,32]),r(`${N}.occ_out`,[2,16]),r(`${P}.linear`,[512,535]);for(let e=0;e<12;e++){let t=ae(e);r(`${t}.layer_norm`,[512],!1),r(`${t}.mlp1_up`,[2048,1,3]),r(`${t}.mlp1_up_1`,[2048,1,3]),r(`${t}.layer_norm_1`,[512],!1),r(`${t}.conv_channels_mixer.mlp2_up`,[2048,512]),r(`${t}.conv_channels_mixer.mlp2_down`,[512,2048])}return r(`${P}.layer_norm`,[512],!1),r(`${P}.linear_1`,[388,512]),{elementCount:t,tensors:e}}var oe=`
${b}
fn activateBootsTapirGelu(value: f32) -> f32 {
  if (!isFiniteValue(value)) { return value; }
  // The inner tanh rounds to +/-1 by |value| = 8. Bound its argument so a
  // backend's exponential implementation cannot overflow on mixer activations.
  let bounded = clamp(value, -8.0, 8.0);
  let argument = 0.7978845608 * bounded * (1.0 + 0.044715 * bounded * bounded);
  if (value >= 8.0) { return value; }
  if (value <= -8.0) { return 0.0; }
  return 0.5 * value * (1.0 + tanh(argument));
}
`,se=e=>`
let start = videoOffset + index * 3u;
let color = vec3<f32>(video[start], video[start + 1u], video[start + 2u]);
let valid = isFiniteValue(color.x) && isFiniteValue(color.y) && isFiniteValue(color.z) &&
  all(abs(color) <= vec3<f32>(1.0)) ${e?`&& mask[maskOffset + index] != 0u`:``};
if (!valid) { atomicOr(&frameState[frameStateOffset], 1u); }
let result = select(vec3<f32>(0.0), color, valid);
let outputStart = destinationOffset + index * 3u;
destination[outputStart] = result.x;
destination[outputStart + 1u] = result.y;
destination[outputStart + 2u] = result.z;
`;function ce(e,t,n){return`
let start = queriesOffset + index * 3u;
let frame = queries[start];
let y = queries[start + 1u];
let x = queries[start + 2u];
let valid = isFiniteValue(frame) && frame == floor(frame) &&
  frame >= 0.0 && frame < ${n}.0 &&
  isFiniteValue(x) && x >= 0.0 && x < ${e}.0 &&
  isFiniteValue(y) && y >= 0.0 && y < ${t}.0;
let outputStart = destinationOffset + index * 4u;
destination[outputStart] = select(0.0, frame, valid);
destination[outputStart + 1u] = select(0.5, x, valid);
destination[outputStart + 2u] = select(0.5, y, valid);
destination[outputStart + 3u] = select(0.0, 1.0, valid);
`}function le(e,t,n){return`
const FEATURE_SIZE = vec2<i32>(${e}, ${t});

fn readFeature(plane: u32, point: vec2<i32>) -> f32 {
  if (any(point < vec2<i32>(0)) || any(point >= FEATURE_SIZE)) { return 0.0; }
  return source[sourceOffset + (plane * ${t}u + u32(point.y)) * ${e}u + u32(point.x)];
}

fn interpolateFeature(frame: u32, channel: u32, point: vec2<f32>) -> f32 {
  if (!isFiniteValue(point.x) || !isFiniteValue(point.y) ||
      any(point <= vec2<f32>(-1.0)) || any(point >= vec2<f32>(FEATURE_SIZE))) { return 0.0; }
  let plane = frame * ${n}u + channel;
  let corner = vec2<i32>(floor(point));
  let fraction = fract(point);
  let upper = mix(readFeature(plane, corner), readFeature(plane, corner + vec2<i32>(1, 0)), fraction.x);
  let lower = mix(readFeature(plane, corner + vec2<i32>(0, 1)),
    readFeature(plane, corner + vec2<i32>(1, 1)), fraction.x);
  return mix(upper, lower, fraction.y);
}
`}function ue(e,t,n,r,i){return`
let query = preparedQueriesOffset + (index / ${n}u) * 4u;
let frame = u32(preparedQueries[query]);
let point = vec2<f32>(preparedQueries[query + 1u], preparedQueries[query + 2u]);
let coordinate = point * vec2<f32>(${e}.0 / ${r}.0, ${t}.0 / ${i}.0) - 0.5;
let clamped = clamp(coordinate, vec2<f32>(0.0), vec2<f32>(FEATURE_SIZE - vec2<i32>(1)));
destination[destinationOffset + index] = interpolateFeature(frame, index % ${n}u, clamped);
`}function de(e,t,n,r,i,a,o,s){let c=s?`row * 388u + ${o===0?4:132}u`:`(row / ${r}u) * ${n}u`;return`
let row = index / 49u;
let frame = row % ${r}u;
let patchIndex = index % 49u;
let previous = stateOffset + row * ${s?388:4}u;
let point = vec2<f32>(state[previous], state[previous + 1u]);
let offset = vec2<f32>(f32(patchIndex % 7u), f32(patchIndex / 7u)) - 3.0;
let coordinate = point * vec2<f32>(${e}.0 / ${i}.0, ${t}.0 / ${a}.0)
  - 0.5 + offset;
let descriptor = descriptorsOffset + ${c};
var cost = 0.0;
// A fixed 128- or 256-channel feature vector, independent of clip/query shape.
for (var channel = 0u; channel < ${n}u; channel++) {
  cost = fma(interpolateFeature(frame, channel, coordinate), descriptors[descriptor + channel], cost);
}
destination[destinationOffset + index] = cost;
`}function I(e,t){let n=Math.ceil(e/64);return{declarations:`
${b}
var<workgroup> indices: array<u32, 64>;
var<workgroup> scores: array<f32, 64>;
fn chooseRight(leftIndex: u32, leftScore: f32, rightIndex: u32, rightScore: f32) -> bool {
  if (rightIndex == 0xffffffffu) { return false; }
  if (leftIndex == 0xffffffffu) { return true; }
  let leftFinite = isFiniteValue(leftScore);
  let rightFinite = isFiniteValue(rightScore);
  if (leftFinite != rightFinite) { return !rightFinite; }
  if (!leftFinite || leftScore == rightScore) { return rightIndex < leftIndex; }
  return rightScore > leftScore;
}
`,body:`
let groupCount = INVOCATION_COUNT / 64u;
if (workgroupIndex >= groupCount) { return; }
let lane = localInvocationIndex;
let row = ${t?`workgroupIndex`:`workgroupIndex / ${n}u`};
var pixel = 0xffffffffu;
${t?`
if (lane < ${n}u) {
  pixel = partials[partialsOffset + row * ${n}u + lane];
}`:`
let candidate = (workgroupIndex % ${n}u) * 64u + lane;
if (candidate < ${e}u) { pixel = candidate; }`}
var score = 0.0;
if (pixel != 0xffffffffu) { score = scoresIn[scoresInOffset + row * ${e}u + pixel]; }
indices[lane] = pixel;
scores[lane] = score;
workgroupBarrier();
for (var span = 32u; span > 0u; span /= 2u) {
  if (lane < span && chooseRight(indices[lane], scores[lane], indices[lane + span], scores[lane + span])) {
    indices[lane] = indices[lane + span];
    scores[lane] = scores[lane + span];
  }
  workgroupBarrier();
}
if (lane == 0u) { destination[destinationOffset + workgroupIndex] = indices[0]; }
`}}function fe(e,t,n,r,i){return`
let winner = peaks[peaksOffset + index];
let probabilityStart = probabilitiesOffset + index * ${e*t}u;
let peakProbability = probabilities[probabilityStart + winner];
var position = vec2<f32>(getQuietNaN());
if (isFiniteValue(peakProbability)) {
  let peak = vec2<i32>(i32(winner % ${e}u), i32(winner / ${e}u));
  var weightedPosition = vec2<f32>(0.0);
  var mass = 0.0;
  // The strict radius-five disk contains at most 69 pixels and always includes the peak.
  for (var deltaY = -4; deltaY <= 4; deltaY++) {
    for (var deltaX = -4; deltaX <= 4; deltaX++) {
      let pixel = peak + vec2<i32>(deltaX, deltaY);
      if (deltaX * deltaX + deltaY * deltaY < 25 && all(pixel >= vec2<i32>(0)) &&
          all(pixel < vec2<i32>(${e}, ${t}))) {
        let weight = probabilities[probabilityStart + u32(pixel.y) * ${e}u + u32(pixel.x)];
        weightedPosition += (vec2<f32>(pixel) + 0.5) * weight;
        mass += weight;
      }
    }
  }
  position = (weightedPosition / max(mass, 1e-12)) *
    vec2<f32>(${r}.0 / ${e}.0, ${i}.0 / ${t}.0);
  let query = preparedQueriesOffset + index / ${n}u * 4u;
  if (u32(preparedQueries[query]) == index % ${n}u) {
    position = vec2<f32>(preparedQueries[query + 1u], preparedQueries[query + 2u]);
  }
}
let outputStart = destinationOffset + index * 4u;
destination[outputStart] = position.x;
destination[outputStart + 1u] = position.y;
destination[outputStart + 2u] = logits[logitsOffset + index * 2u];
destination[outputStart + 3u] = logits[logitsOffset + index * 2u + 1u];
`}var pe=`
${b}
${x}
`,me=(e,t)=>`
let row = resultOffset + index * 4u;
let values = vec4<f32>(result[row], result[row + 1u], result[row + 2u], result[row + 3u]) / ${t}.0;
let valid = frameState[frameStateOffset] == 0u &&
  preparedQueries[preparedQueriesOffset + index / ${e}u * 4u + 3u] == 1.0 &&
  isFiniteValue(values.x) && isFiniteValue(values.y) && isFiniteValue(values.z) && isFiniteValue(values.w);
let published = select(vec4<f32>(getQuietNaN()), values, valid);
positions[positionsOffset + index * 2u] = published.x;
positions[positionsOffset + index * 2u + 1u] = published.y;
occlusion[occlusionOffset + index] = published.z;
expectedDistance[expectedDistanceOffset + index] = published.w;
validity[validityOffset + index] = select(0u, 1u, valid);
if (!valid) { atomicAnd(&complete[completeOffset], 0u); }
`,L=e,R=64;function he(e,n,r,i,o,s){let c=a(e,`${n}-offsets`,`uint32`,o.length+1);r.push(t(e,{id:`${n}-offsets`,operation:n,bindings:[L(`offsets`,c,`read_write`)],invocationCount:c.length,body:`offsets[offsetsOffset + index] = index * ${s}u;`}),...new y({id:n,input:i,output:o,segmentOffsets:c,operation:`sum`}).getCommandNodes(e))}function ge(e,n,r){let{width:i,height:o,frameCount:s,videoWidth:c,videoHeight:l,scores:u,logits:d,preparedQueries:f,destination:p}=r,m=p.length/4,h=i*o,g=Math.ceil(h/R),_=[],v=(t,r)=>a(e,`${n}-${t}`,`float32`,r);function y(r,i){_.push(t(e,{...i,id:`${n}-${r}`,operation:n,workgroupSize:R}))}function b(t,r,i){let o=a(e,`${n}-${t}-tiles`,`uint32`,m*g),s=L(`scoresIn`,r);y(`${t}-tiles`,{bindings:[s,L(`destination`,o,`read_write`)],invocationCount:m*g*R,guardIndex:!1,...I(h,!1)}),y(t,{bindings:[s,L(`partials`,o),L(`destination`,i,`read_write`)],invocationCount:m*R,guardIndex:!1,...I(h,!0)})}let x=v(`scaled`,u.length);y(`scale`,{bindings:[L(`scoresIn`,u),L(`scaled`,x,`read_write`)],invocationCount:u.length,body:`scaled[scaledOffset + index] = scoresIn[scoresInOffset + index] * 20.0;`});let S=a(e,`${n}-maxima`,`uint32`,m);b(`find-maxima`,x,S);let C=v(`exponentials`,u.length);y(`exponentials`,{bindings:[L(`scaled`,x),L(`maxima`,S),L(`exponentials`,C,`read_write`)],invocationCount:u.length,declarations:pe,body:`
let row = index / ${h}u;
let winningIndex = maxima[maximaOffset + row];
let maximumScore = scaled[scaledOffset + row * ${h}u + winningIndex];
var value = getQuietNaN();
if (isFiniteValue(maximumScore)) { value = exp(scaled[scaledOffset + index] - maximumScore); }
exponentials[exponentialsOffset + index] = value;
`});let w=v(`normalizers`,m);he(e,`${n}-softmax-sums`,_,C,w,h);let T=v(`probabilities`,u.length);y(`probabilities`,{bindings:[L(`exponentials`,C),L(`normalizers`,w),L(`probabilities`,T,`read_write`)],invocationCount:u.length,body:`
let row = index / ${h}u;
probabilities[probabilitiesOffset + index] = exponentials[exponentialsOffset + index] /
  normalizers[normalizersOffset + row];
`});let E=a(e,`${n}-peaks`,`uint32`,m);return b(`find-peaks`,T,E),y(`initialize-trajectories`,{bindings:[L(`probabilities`,T),L(`preparedQueries`,f),L(`peaks`,E),L(`logits`,d),L(`destination`,p,`read_write`)],invocationCount:m,declarations:pe,body:fe(i,o,s,c,l)}),_}function _e(e){let{device:t,id:n,frameCount:r,rowCount:i,pixelCount:a,initialGrid:o,refinementGrids:s,iterationCount:c}=e,{limits:l}=t;function d(e,r){u(t,n,e,4*r,`reduce the clip, model grid or query count`),p(n,`${e} buffer bytes`,4*r,l.maxBufferSize,`maxBufferSize`)}p(n,`workgroup width`,256,l.maxComputeWorkgroupSizeX,`maxComputeWorkgroupSizeX`),p(n,`matrix tile height`,16,l.maxComputeWorkgroupSizeY,`maxComputeWorkgroupSizeY`),p(n,`workgroup invocations`,256,l.maxComputeInvocationsPerWorkgroup,`maxComputeInvocationsPerWorkgroup`),p(n,`storage buffers per shader`,8,l.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),d(`normalized video scratch`,a*3);for(let{width:e,height:t}of[o,...s.slice(0,Math.ceil(c/4))])d(`backbone activation scratch`,r*Math.max((e+6)*(t+6)*3,e/2*(t/2)*64,(e/2+2)*(t/2+2)*64,(e/4+2)*(t/4+2)*128,e/8*(t/8)*1024));d(`initial cost head scratch`,i*16*(o.width/8+2)*(o.height/8+2)),c>0&&d(`mixer activation scratch`,i*2048)}function ve(e,i){let{id:o,device:s,grid:c,frameCount:l,queryCount:u,rowCount:f,pixelCount:p,video:m,mask:h,queries:g,weights:_,output:y,initialGrid:x,refinementGrids:k,iterationCount:A,requiredIterations:j}=i;r(o,e.device===s,`graph.device must match device`),d(o,e,i.views),_e(i);let F=[],I=(t,n)=>a(e,`${o}-${t}`,`float32`,n),fe=(t,n)=>a(e,`${o}-${t}`,`uint32`,n),ve=t=>F.push(...t.getCommandNodes(e));function z(n,r){F.push(t(e,{...r,id:`${o}-${n}`,operation:o,workgroupSize:r.workgroupSize??R}))}function B(t,r,i,a){F.push(n(e,{id:`${o}-${t}`,operation:o,view:r,type:i,value:a}))}function V(e,t,n,r,i){return{width:t,height:n,channels:r,batch:i,values:I(e,t*n*r*i)}}let ye=fe(`neural-complete`,1),H=e=>({values:e,status:{complete:ye}}),U=fe(`frame-state`,4),W=L(`frameState`,U);function G(e){ve(e),z(`${e.id.slice(o.length+1)}-record-stage-failure`,{bindings:[L(`stageComplete`,ye),L(`frameState`,U,`atomic`)],invocationCount:1,body:`if (stageComplete[stageCompleteOffset] == 0u) { atomicOr(&frameState[frameStateOffset], 2u); }`})}function K(e,t){let n=I(e,t.length);return z(e,{bindings:[L(`source`,t),L(`destination`,n,`read_write`)],invocationCount:t.length,declarations:oe,body:`destination[destinationOffset + index] = activateBootsTapirGelu(source[sourceOffset + index]);`}),n}let q=I(`layer-norm-epsilon`,1);B(`reset-frame`,U,`u32`,`0u`),B(`set-epsilon`,q,`f32`,`0.00001`);let J=I(`prepared-video`,p*3),be=[L(`video`,m),L(`destination`,J,`read_write`),L(`frameState`,U,`atomic`)];h&&be.push(L(`mask`,h)),z(`prepare-video`,{bindings:be,invocationCount:p,declarations:b,body:se(!!h)});let Y=I(`prepared-queries`,u*4),xe=L(`preparedQueries`,Y);z(`prepare-queries`,{bindings:[L(`queries`,g),L(`destination`,Y,`read_write`)],invocationCount:u,declarations:b,body:ce(c.width,c.height,l)});function X(e,t,n,r,i,a=1,c=0,l=`identity`,u){let d=V(e,1+Math.floor((n.width+2*c-i)/a),1+Math.floor((n.height+2*c-i)/a),r,n.batch);return G(new S({id:`${o}-${e}`,device:s,shape:{batchSize:n.batch,inputChannels:n.channels,outputChannels:r,inputHeight:n.height,inputWidth:n.width,kernelHeight:i,kernelWidth:i,strideY:a,strideX:a,paddingY:c,paddingX:c},input:n.values,weights:{format:`float32`,values:_[`${t}.weight`]},bias:_[`${t}.bias`],activation:l,residual:u,output:H(d.values)})),d}function Se(e,t){let{width:n,height:r,channels:i,batch:a,values:o}=t,s=V(e,n+2,r+2,i,a);return z(e,{bindings:[L(`source`,o),L(`destination`,s.values,`read_write`)],invocationCount:s.values.length,body:`
let x = index % ${s.width}u;
let y = index / ${s.width}u % ${s.height}u;
let plane = index / ${s.width*s.height}u;
var value = 0.0;
if (x < ${n}u && y < ${r}u) {
  value = source[sourceOffset + (plane * ${r}u + y) * ${n}u + x];
}
destination[destinationOffset + index] = value;
`}),s}function Ce(e,t,n){let{width:r,height:i,channels:a,batch:o,values:s}=n,c=r*i,l=o*a,u=Math.ceil(c/R),d=I(`${e}-partials`,l*u*3),f=I(`${e}-moments`,l*2),p=V(e,r,i,a,o),m=`const PIXELS = ${c}u; ${D}`;return z(`${e}-partials`,{bindings:[L(`source`,s),L(`destination`,d,`read_write`)],invocationCount:l*u*R,guardIndex:!1,declarations:m,body:`
if (workgroupIndex >= INVOCATION_COUNT / ${R}u) { return; }
let plane = workgroupIndex / ${u}u;
let pixel = workgroupIndex % ${u}u * ${R}u + localInvocationIndex;
let first = sourceOffset + plane * PIXELS;
var summary = vec3<f32>(0.0);
if (pixel < PIXELS) {
  summary = vec3<f32>(source[first + pixel] - source[first], 0.0, 1.0);
}
reduceMoments(summary, localInvocationIndex);
if (localInvocationIndex == 0u) {
  let start = destinationOffset + workgroupIndex * 3u;
  destination[start] = sharedMoments[0].x;
  destination[start + 1u] = sharedMoments[0].y;
  destination[start + 2u] = sharedMoments[0].z;
}
`}),z(`${e}-moments`,{bindings:[L(`source`,d),L(`destination`,f,`read_write`)],invocationCount:l*R,guardIndex:!1,declarations:m,body:`
if (workgroupIndex >= INVOCATION_COUNT / ${R}u) { return; }
var summary = vec3<f32>(0.0);
// Each lane consumes at most 16 tile summaries at the largest admitted resolution.
for (var tile = localInvocationIndex; tile < ${u}u; tile += ${R}u) {
  let start = sourceOffset + (workgroupIndex * ${u}u + tile) * 3u;
  summary = mergeMoments(summary, vec3<f32>(source[start], source[start + 1u], source[start + 2u]));
}
reduceMoments(summary, localInvocationIndex);
if (localInvocationIndex == 0u) {
  let start = destinationOffset + workgroupIndex * 2u;
  destination[start] = sharedMoments[0].x;
  destination[start + 1u] = inverseSqrt(sharedMoments[0].y + 0.00001);
}
`}),z(e,{bindings:[L(`source`,s),L(`moments`,f),L(`scale`,_[`${t}.weight`]),L(`shift`,_[`${t}.bias`]),W,L(`destination`,p.values,`read_write`)],invocationCount:s.length,declarations:E,body:`
let plane = index / ${c}u;
let channel = plane % ${a}u;
let start = momentsOffset + plane * 2u;
let relative = getRaftRoundedValue(source[sourceOffset + index] -
  source[sourceOffset + plane * ${c}u], frameState[frameStateOffset + 3u]);
let centered = relative - moments[start];
let normalized = centered * moments[start + 1u];
destination[destinationOffset + index] = max(0.0, normalized * scale[scaleOffset + channel] + shift[shiftOffset + channel]);
`}),p}function we(e,t,n,r,i){let a=I(e,r*i);return G(new T({id:`${o}-${e}`,device:s,rowCount:r,width:i,input:n,parameters:q,scale:_[`${t}.weight`],shift:_[`${t}.bias`],output:H(a)})),a}function Te(e,t){let{width:n,height:r,channels:i,values:a}=t,o=n*r,s=I(e,a.length);return z(e,{bindings:[L(`source`,a),L(`destination`,s,`read_write`)],invocationCount:s.length,body:`
let row = index / ${i}u;
let plane = (row / ${o}u) * ${i}u + index % ${i}u;
destination[destinationOffset + index] = source[sourceOffset + plane * ${o}u + row % ${o}u];
`}),s}function Ee(e,t,n,r,i,a){let o=n*r,s=V(e,n,r,i,a);return z(e,{bindings:[L(`source`,t),L(`destination`,s.values,`read_write`)],invocationCount:t.length,body:`
let plane = index / ${o}u;
let row = (plane / ${i}u) * ${o}u + index % ${o}u;
destination[destinationOffset + index] = source[sourceOffset + row * ${i}u + plane % ${i}u];
`}),s}function De(e,t){let{width:n,height:r,channels:i,batch:a,values:o}=t,s=n*r,c=I(`${e}-sizes`,s*a),l=V(e,n,r,i,a);return z(`${e}-sizes`,{bindings:[L(`source`,o),L(`destination`,c,`read_write`)],invocationCount:c.length,body:`
let base = sourceOffset + index / ${s}u * ${s*i}u + index % ${s}u;
var squaredNorm = 0.0;
// Fixed checkpoint channel width.
for (var channel = 0u; channel < ${i}u; channel++) {
  let value = source[base + channel * ${s}u];
  squaredNorm = fma(value, value, squaredNorm);
}
destination[destinationOffset + index] = inverseSqrt(max(squaredNorm, 0.000000000001));
`}),z(e,{bindings:[L(`source`,o),L(`sizes`,c),L(`destination`,l.values,`read_write`)],invocationCount:l.values.length,body:`
let row = index / ${s*i}u * ${s}u + index % ${s}u;
destination[destinationOffset + index] = source[sourceOffset + index] * sizes[sizesOffset + row];
`}),l}function Oe(e,t){let{width:n,height:r}=t,i=V(`${e}-resize`,n+6,r+6,3,l);z(`${e}-resize`,{bindings:[L(`source`,J),L(`destination`,i.values,`read_write`)],invocationCount:i.values.length,declarations:`
fn readColor(frame: u32, channel: u32, point: vec2<i32>) -> f32 {
  let pixel = clamp(point, vec2<i32>(0), vec2<i32>(${c.width-1}, ${c.height-1}));
  let row = (frame * ${c.height}u + u32(pixel.y)) * ${c.width}u + u32(pixel.x);
  return source[sourceOffset + row * 3u + channel];
}
`,body:`
let x = i32(index % ${i.width}u) - 2;
let y = i32(index / ${i.width}u % ${i.height}u) - 2;
let plane = index / ${i.width*i.height}u;
var value = 0.0;
if (x >= 0 && x < ${n} && y >= 0 && y < ${r}) {
  let frame = plane / 3u;
  let channel = plane % 3u;
  let point = (vec2<f32>(f32(x), f32(y)) + 0.5) *
    vec2<f32>(${c.width}.0 / ${n}.0, ${c.height}.0 / ${r}.0) - 0.5;
  let corner = vec2<i32>(floor(point));
  let fraction = fract(point);
  let upper = mix(readColor(frame, channel, corner), readColor(frame, channel, corner + vec2<i32>(1, 0)), fraction.x);
  let lower = mix(readColor(frame, channel, corner + vec2<i32>(0, 1)),
    readColor(frame, channel, corner + vec2<i32>(1, 1)), fraction.x);
  value = mix(upper, lower, fraction.y);
}
destination[destinationOffset + index] = value;
`});let a=X(`${e}-stem`,M,i,64,7,2),o=a;for(let[t,n]of te.entries()){for(let r of[0,1]){let i=re(t,r),o=`${e}-group-${t}-block-${r}`,s=r===0?ne[t]:1,c=Ce(`${o}-norm-0`,`${i}.bn_0`,a),l=r===0?X(`${o}-projection`,`${i}.proj_conv`,c,n,1,s):a,u=s===2?Se(`${o}-pad`,c):c,d=X(`${o}-first`,`${i}.conv_0`,u,n,3,s,+(s===1)),f=Ce(`${o}-norm-1`,`${i}.bn_1`,d);a=X(`${o}-second`,`${i}.conv_1`,f,n,3,1,1,`identity`,l.values)}t===1&&(o=a)}for(let t=0;t<5;t++){let n=ie(t),r=`${e}-extra-${t}`,i=Te(`${r}-channels-last`,a),o=we(`${r}-norm`,`${n}.layer_norm`,i,a.width*a.height*l,256),s=Ee(`${r}-channels-first`,o,a.width,a.height,256,l),c=X(`${r}-expand`,`${n}.conv`,s,1024,3,1,1);a=X(`${r}-project`,`${n}.conv_1`,{...c,values:K(`${r}-gelu`,c.values)},256,3,1,1,`identity`,s.values)}return{high:De(`${e}-high`,o),low:De(`${e}-low`,a)}}function ke(e,t){let{width:n,height:r,channels:i,values:a}=t,o=I(e,u*i);return z(e,{bindings:[L(`source`,a),xe,L(`destination`,o,`read_write`)],invocationCount:o.length,declarations:b+le(n,r,i),body:ue(n,r,i,c.width,c.height)}),o}function Z(e,t,n,r,i,a=`identity`,c){let l=I(e,f*i);return G(new w({id:`${o}-${e}`,device:s,rowCount:f,innerWidth:r,columnCount:i,left:n,right:{format:`float32`,values:_[`${t}.weight`]},transposeRight:!0,bias:_[`${t}.bias`],activation:a,residual:c,output:H(l)})),l}function Ae(t,n){let{width:r,height:i,channels:a,values:s}=t,d=r*i,p=I(`cost-keys`,s.length);z(`cost-keys`,{bindings:[L(`source`,s),L(`destination`,p,`read_write`)],invocationCount:p.length,body:`
let channel = index / ${l*d}u;
let frame = index / ${d}u % ${l}u;
destination[destinationOffset + index] = source[sourceOffset + (frame * ${a}u + channel) * ${d}u + index % ${d}u];
`});let m=V(`initial-cost`,r,i,1,f);ve(new v({id:`${o}-cost-matmul`,left:n,right:p,output:m.values,m:u,k:a,n:l*d}));let h=X(`cost-hidden`,`${N}.hid1`,m,16,3,1,1,`relu`),g=X(`cost-position`,`${N}.hid2`,h,1,3,1,1),_=Se(`cost-occ-pad`,h),y=X(`cost-occ-conv`,`${N}.hid3`,_,32,3,2,0,`relu`),b=I(`cost-occ-pool`,f*32),x=I(`cost-occ-sums`,b.length),S=y.width*y.height;he(e,`${o}-cost-occ-sums`,F,y.values,x,S),z(`cost-occ-pool`,{bindings:[L(`sums`,x),L(`destination`,b,`read_write`)],invocationCount:b.length,body:`destination[destinationOffset + index] = sums[sumsOffset + index] / ${S}.0;`});let C=Z(`cost-occ-linear`,`${N}.hid4`,b,32,16,`relu`),w=Z(`cost-logits`,`${N}.occ_out`,C,16,2),T=I(`initial-trajectories`,f*4);return F.push(...ge(e,`${o}-heatmap`,{width:r,height:i,frameCount:l,videoWidth:c.width,videoHeight:c.height,scores:g.values,logits:w,preparedQueries:Y,destination:T})),T}function je(e,t){let{width:n,height:r,channels:i,batch:a,values:o}=t,s=V(e,n/2,r/2,i,a);return z(e,{bindings:[L(`sourceVolume`,o),L(`destination`,s.values,`read_write`),W],invocationCount:s.values.length,declarations:ee,constants:{LEVEL_WIDTH:s.width,LEVEL_HEIGHT:s.height,SOURCE_WIDTH:n,SOURCE_HEIGHT:r},body:O}),s}function Me(e,t,n,r){let i=V(e,l,1,r,u);return G(new C({id:`${o}-${e}`,device:s,shape:{batchSize:u,inputChannels:n.channels,outputChannels:r,inputHeight:1,inputWidth:l,kernelHeight:1,kernelWidth:3,paddingX:1},input:n.values,weights:{format:`float32`,values:_[`${t}.weight`]},bias:_[`${t}.bias`],output:H(i.values)})),i}function Ne(e,t){let n=Z(`${e}-input-projection`,`${P}.linear`,t,535,512);for(let t=0;t<12;t++){let r=ae(t),i=`${e}-block-${t}`,a=we(`${i}-norm`,`${r}.layer_norm`,n,f,512),o=Ee(`${i}-pack-time`,a,l,1,512,u),s=Me(`${i}-time-up`,`${r}.mlp1_up`,o,2048),c=Me(`${i}-time-filter`,`${r}.mlp1_up_1`,{...s,values:K(`${i}-time-gelu`,s.values)},2048),d=I(`${i}-time-residual`,f*512);z(`${i}-time-residual`,{bindings:[L(`source`,c.values),L(`residual`,n),L(`destination`,d,`read_write`)],invocationCount:d.length,body:`
let query = index / ${l*512}u;
let frame = index / 512u % ${l}u;
let channel = index % 512u;
let first = sourceOffset + ((query * 512u + channel) * 4u) * ${l}u + frame;
destination[destinationOffset + index] =
  source[first] + source[first + ${l}u] +
  source[first + ${2*l}u] + source[first + ${3*l}u] +
  residual[residualOffset + index];
`});let p=we(`${i}-channel-norm`,`${r}.layer_norm_1`,d,f,512),m=Z(`${i}-channel-up`,`${r}.conv_channels_mixer.mlp2_up`,p,512,2048);n=Z(`${i}-channel-down`,`${r}.conv_channels_mixer.mlp2_down`,K(`${i}-channel-gelu`,m),2048,512,`identity`,d)}let r=we(`${e}-final-norm`,`${P}.layer_norm`,n,f,512);return Z(`${e}-delta`,`${P}.linear_1`,r,512,388)}function Pe(e,t,n,r,i,a,o){let s=n.map(({width:t,height:n,channels:s,values:u},d)=>{let p=I(`${e}-patch-${d}`,f*49);return z(`${e}-patch-${d}`,{bindings:[L(`source`,u),L(`state`,a),L(`descriptors`,o?a:d===0?r:i),L(`destination`,p,`read_write`)],invocationCount:p.length,declarations:b+le(t,n,s),body:de(t,n,s,l,c.width,c.height,d,o)}),p}),u=I(`${e}-mixer-input`,f*535);z(`${e}-mixer-input`,{bindings:[L(`state`,a),L(`highQuery`,r),L(`lowQuery`,i),L(`highPatch`,s[0]),L(`lowPatch`,s[1]),L(`pooledPatch`,s[2]),L(`destination`,u,`read_write`)],invocationCount:u.length,body:`
let row = index / 535u;
let channel = index % 535u;
let origin = stateOffset + row * ${o?388:4}u;
let query = row / ${l}u;
var value = 0.0;
if (channel >= 388u) {
  let patchIndex = channel - 388u;
  let start = row * 49u;
  if (patchIndex < 49u) { value = highPatch[highPatchOffset + start + patchIndex]; }
  else if (patchIndex < 98u) { value = lowPatch[lowPatchOffset + start + patchIndex - 49u]; }
  else { value = pooledPatch[pooledPatchOffset + start + patchIndex - 98u]; }
} else if (channel >= 2u) {
  ${o?`value = state[origin + channel];`:`
  if (channel < 4u) { value = state[origin + channel]; }
  else if (channel < 132u) {
    value = highQuery[highQueryOffset + query * 128u + channel - 4u];
  } else {
    value = lowQuery[lowQueryOffset + query * 256u +
      channel - 132u];
  }`}
}
destination[destinationOffset + index] = value;
`});let d=Ne(e,u),p=I(`${e}-state`,f*388);return z(`${e}-update`,{bindings:[L(`state`,a),L(`mixerInput`,u),L(`delta`,d),L(`destination`,p,`read_write`)],invocationCount:p.length,body:`
let row = index / 388u;
let channel = index % 388u;
var change = delta[deltaOffset + index];
var previous = mixerInput[mixerInputOffset + row * 535u + channel];
if (channel < 2u) {
  change *= select(${c.height}.0 / ${t.height}.0, ${c.width}.0 / ${t.width}.0, channel == 0u);
  previous = state[stateOffset + row * ${o?388:4}u + channel];
}
destination[destinationOffset + index] = previous + change;
`}),p}let Fe=x,Ie=Oe(`initial-features`,x),Le=ke(`initial-low-query`,Ie.low),Re=Ae(Ie.low,Le),Q,ze=0,Be=A,$=Re;for(let[e,t]of k.entries()){if(Be===0)break;let n=`level-${e}`;(Fe.width!==t.width||Fe.height!==t.height)&&(Fe=t,Ie=Oe(`${n}-features`,t));let{high:r,low:i}=Ie,a=ke(`${n}-high-query`,r),o=ke(`${n}-low-query`,i),s=[r,i,je(`${n}-pool`,i)];if(ze>0){let e=I(`${n}-reset`,f*4);z(`${n}-reset`,{bindings:[L(`state`,$),L(`initial`,Re),L(`destination`,e,`read_write`)],invocationCount:e.length,body:`
let row = index / 4u;
let channel = index % 4u;
var value = initial[initialOffset + index];
if (channel < 2u) { value = state[stateOffset + row * 388u + channel]; }
destination[destinationOffset + index] = value;
`}),$=e}let c=Math.min(Be,4);for(let e=0;e<c;e++)$=Pe(`${n}-round-${e}`,t,s,a,o,$,e>0);let l=I(`${n}-sum`,f*4),u=[L(`state`,$),L(`destination`,l,`read_write`)];Q&&u.push(L(`earlier`,Q)),z(`${n}-sum`,{bindings:u,invocationCount:l.length,body:`
let row = index / 4u;
let channel = index % 4u;
destination[destinationOffset + index] = state[stateOffset + row * 388u + channel]
  ${Q?`+ earlier[earlierOffset + index]`:``};
`}),Q=l,ze++,Be-=c}return B(`initialize-complete`,y.status.complete,`u32`,A===j?`1u`:`0u`),z(`publish-trajectories`,{bindings:[L(`result`,Q??Re),xe,W,L(`positions`,y.positions,`read_write`),L(`occlusion`,y.occlusion,`read_write`),L(`expectedDistance`,y.expectedDistance,`read_write`),L(`validity`,y.validity,`read_write`),L(`complete`,y.status.complete,`atomic`)],invocationCount:f,declarations:pe,body:me(l,Math.max(1,ze))}),B(`publish-iteration-count`,y.status.iterationCount,`u32`,`${A}u`),B(`publish-iteration-limit`,y.status.iterationLimitReached,`u32`,A<j?`1u`:`0u`),F}var z=[`complete`,`iterationCount`,`iterationLimitReached`],B=[`positions`,`occlusion`,`expectedDistance`,`validity`,`status`],V=4294967039,ye=class{id;estimatedCommandNodeCount;plan;constructor(e){this.plan=U(e),this.id=this.plan.id,this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount}getCommandNodes(e){return ve(e,this.plan)}};function H(e){let{id:t=`video-point-tracking`,device:n,grid:i,initialGrid:a,refinementGrids:o,frameCount:c,queryCount:u,maximumIterations:d,spatialContext:f}=s(e,[`id`,`device`,`grid`,`initialGrid`,`refinementGrids`,`frameCount`,`queryCount`,`maximumIterations`,`spatialContext`]);r(t,n?.type===`webgpu`,`device must be a WebGPU device`);let p=l(`${t} spatialContext`,f??{coordinateSpace:`planar`,metric:`none`},{coordinateSpaces:[`planar`],metrics:[`none`]});r(t,p.frame===void 0&&p.datum===void 0,`spatialContext must describe raster coordinates without a frame or datum`),m(t,`frameCount`,c,1,64),m(t,`queryCount`,u,1,256);function h(e,n,i){r(t,!!n,`${e} must supply width and height`);let a=s(n,[`width`,`height`]);for(let n of[`width`,`height`]){let o=a[n];m(t,`${e}.${n}`,o,i?16:1,i?512:j),i&&r(t,o%16==0,`${e}.${n} must be a multiple of 16`)}return a}let g=h(`grid`,i,!1),_=h(`initialGrid`,a??{width:256,height:256},!0),v=o??[_];r(t,Array.isArray(v),`refinementGrids must be a grid array`),m(t,`refinementGrids.length`,v.length,1,3);let y=Array.from(v,(e,t)=>h(`refinementGrids[${t}]`,e,!0)),b=4*y.length,x=d??b;return m(t,`maximumIterations`,x,0,b),{id:t,device:n,grid:g,initialGrid:_,refinementGrids:y,frameCount:c,queryCount:u,rowCount:c*u,pixelCount:c*g.width*g.height,requiredIterations:b,iterationCount:x}}function U(e){let t=H(e),{id:n,device:a,rowCount:l,pixelCount:d,queryCount:v,iterationCount:y}=t,{video:b,mask:x,queries:S,weights:C,output:w}=s(e,[`video`,`mask`,`queries`,`weights`,`output`]);function T(e,t,s,c){h(t,[s],`${n} ${e}`,n),f(n,e,t,c),r(n,(t.buffer.usage&i.STORAGE)!==0,`${e} buffer usage must include Buffer.STORAGE`);let l=o(t),d=t.byteOffset-4*l;return r(n,d%a.limits.minStorageBufferOffsetAlignment===0,`${e} binding offset must be aligned to ${a.limits.minStorageBufferOffsetAlignment} bytes`),p(n,`${e} buffer bytes`,t.buffer.byteLength,a.limits.maxBufferSize,`maxBufferSize`),m(n,`${e} addressable words`,l+t.length,1,V),u(a,n,e,4*(l+t.length),`reduce the view length`),t}let E={video:T(`video`,b,`float32`,d*3),mask:x===void 0?void 0:T(`mask`,x,`uint32`,d),queries:T(`queries`,S,`float32`,v*3)};r(n,!!C,`weights must supply the BootsTAPIR v2 tensor views`);let ee=Object.fromEntries(Object.entries(F().tensors).map(([e,t])=>[e,T(`weights.${e}`,C[e],`float32`,t.reduce((e,t)=>e*t,1))]));r(n,!!w,`output must supply positions, occlusion, expectedDistance, validity and status`);let D=s(w,B);r(n,!!D.status,`output.status must supply the three status views`);let O=c(n,D.status,z),k={positions:T(`output.positions`,D.positions,`float32`,l*2),occlusion:T(`output.occlusion`,D.occlusion,`float32`,l),expectedDistance:T(`output.expectedDistance`,D.expectedDistance,`float32`,l),validity:T(`output.validity`,D.validity,`uint32`,l),status:{complete:T(`output.status.complete`,O.complete,`uint32`,1),iterationCount:T(`output.status.iterationCount`,O.iterationCount,`uint32`,1),iterationLimitReached:T(`output.status.iterationLimitReached`,O.iterationLimitReached,`uint32`,1)}},A={"output.positions":k.positions,"output.occlusion":k.occlusion,"output.expectedDistance":k.expectedDistance,"output.validity":k.validity,"output.status.complete":k.status.complete,"output.status.iterationCount":k.status.iterationCount,"output.status.iterationLimitReached":k.status.iterationLimitReached},j=Object.fromEntries(Object.entries(ee).map(([e,t])=>[`weights.${e}`,t]));_(n,A,{...E,...j});for(let[e,t]of Object.entries(A))_(n,{[e]:t},Object.fromEntries(Object.entries(A).filter(([t])=>e!==t)));let M=96+320*(1+Math.ceil(y/4))+384*y;return g(n,M),{...t,...E,weights:ee,output:k,estimatedCommandNodeCount:M,views:[...Object.values(E),...Object.values(j),...Object.values(A)]}}var W={width:32,height:16},G={width:16,height:16},K=3,q=W.width*K,J=[0,5.5,9.5,2,10.5,21.5,1,3.5,24.5],be=[J[2]/q,J[1]/W.height];function Y(e){let t=Object.entries(F().tensors).map(([e,t])=>({name:e,length:t.reduce((e,t)=>e*t,1)})),n=e.allocate(`zero-weights`,`float32`,Math.max(...t.map(e=>e.length))),r={"resnet_torch.initial_conv.weight":[[24,1],[220,1]],"torch_cost_volume_track_mods.hid1.bias":[[0,2]],"torch_cost_volume_track_mods.hid1.weight":[[4,1]],"torch_cost_volume_track_mods.hid2.weight":[[4,.125]],"torch_cost_volume_track_mods.hid3.weight":[[4,1]],"torch_cost_volume_track_mods.hid4.weight":[[0,1]],"torch_cost_volume_track_mods.occ_out.weight":[[0,.25],[16,-.5]],"torch_pips_mixer.linear_1.bias":[[0,.75],[1,.6],[2,.25],[3,-.2]]};for(let[e,t]of[64,64,128,256].entries()){let n=`resnet_torch.block_groups.${e}.blocks.0`;r[`${n}.bn_0.weight`]=[[0,1],[1,1]],r[`${n}.bn_0.bias`]=[[0,1.1],[1,1.1],[2,.25]],r[`${n}.proj_conv.weight`]=[[0,1],[t+1,1],[2*(t+1),1]]}for(let e=0;e<5;e++){let t=`extra_convs.blocks.${e}.layer_norm`;r[`${t}.weight`]=[[0,1],[1,1],[2,1]],r[`${t}.bias`]=[[2,.3]]}return Object.fromEntries(t.map(({name:t,length:i})=>{let a=r[t];if(a){let n=new Float32Array(i);for(let[e,t]of a)n[e]=t;return[t,e.upload(t,`float32`,n).view]}return[t,e.graph.createDataView(n.view.buffer,{format:`float32`,length:i})]}))}var xe=k({parameters:A,rebuildOn:[`maximumIterations`,`queryCount`],caption:`Three synthetic RGB frames with tracks from deterministic illustrative weights.`,createInputs:({world:e})=>{let t=new Float32Array(q*W.height*3),n=new Float32Array(q*W.height*3);for(let e=0;e<K;e++)for(let r=0;r<W.height;r++)for(let i=0;i<W.width;i++){let a=Math.exp(-((i-9-5*e)**2+(r-6-e)**2)/28),o=(13*i+9*r+i*r+31*e)%73/72,s=[.08+.67*a,.13+.24*o,.22+.23*o],c=(e*W.height+r)*W.width+i;t.set(s.map(e=>2*e-1),3*c);let l=e*W.width+i;n.set(i===0&&e>0?[.03,.03,.04]:s,3*(r*q+l))}return{video:t,strip:n,queries:Float32Array.from(J),worldWidth:e.width}},build(e,n,{maximumIterations:r,queryCount:i}){let a=i*K,o=e.allocate(`queries`,`float32`,i*3),s=e.allocate(`positions`,`float32`,a*2),c=e.allocate(`occlusion`,`float32`,a),l=e.allocate(`expected-distance`,`float32`,a),u=e.allocate(`validity`,`uint32`,a),d=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new ye({device:e.device,grid:W,initialGrid:G,frameCount:K,queryCount:i,maximumIterations:r,video:e.upload(`video`,`float32`,n.video).view,queries:o.view,weights:Y(e),output:{positions:s.view,occlusion:c.view,expectedDistance:l.view,validity:u.view,status:{complete:d(`complete`),iterationCount:d(`iteration-count`),iterationLimitReached:d(`iteration-limit-reached`)}}}));let f=e.allocate(`track-nodes`,`float32x2`,a),p=e.allocate(`track-visibility`,`float32`,a),m=new Uint32Array(2*i*2);for(let e=0;e<i;e++)for(let t=0;t<2;t++){let n=e*K+t;m.set([n,n+1],2*(e*2+t))}return e.graph.add({getCommandNodes:e=>[t(e,{id:`draw-video-tracks`,operation:`draw-video-tracks`,bindings:[{name:`positions`,view:s.view,type:`f32`,access:`read`},{name:`occlusion`,view:c.view,type:`f32`,access:`read`},{name:`distanceLogits`,view:l.view,type:`f32`,access:`read`},{name:`validity`,view:u.view,type:`u32`,access:`read`},{name:`nodes`,view:f.view,type:`f32`,access:`read_write`},{name:`visibility`,view:p.view,type:`f32`,access:`read_write`}],invocationCount:a,body:`let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let frame = f32(index % ${K}u);
  let inFrame = validity[validityOffset + index] == 1u && x >= 0.0 && x < ${W.width}.0 && y >= 0.0 && y < ${W.height}.0;
  // WGSL rejects NaN in constant expressions.
  var missingBits = 0x7fc00000u;
  let missing = bitcast<f32>(missingBits);
  nodes[nodesOffset + index * 2u] = select(missing, (frame * ${W.width}.0 + x) * ${n.worldWidth.toFixed(8)} / ${q}.0, inFrame);
  nodes[nodesOffset + index * 2u + 1u] = select(missing, 1.0 - y / ${W.height}.0, inFrame);
  visibility[visibilityOffset + index] = 1.0 / (1.0 + exp(occlusion[occlusionOffset + index])) / (1.0 + exp(distanceLogits[distanceLogitsOffset + index]));`})]}),{outputs:{strip:e.upload(`frame-strip`,`float32x3`,n.strip),nodes:f,edges:e.upload(`track-edges`,`uint32x2`,m),visibility:p},update:()=>o.write(n.queries.subarray(0,i*3))}},interaction:{kind:`place`,hint:`place a query`,rest:be,resolve(e,{inputs:t,world:n}){let r=Math.min(q-1,Math.floor(e.unitX*q)),i=Math.min(W.height-1,Math.floor(e.unitY*W.height)),a=Math.floor(r/W.width),o=r%W.width+.5,s=i+.5,c=a!==t.queries[0]||s!==t.queries[1]||o!==t.queries[2];return c&&t.queries.set([a,s,o]),{rerun:c,glyphs:[{shape:`crosshair`,at:[(r+.5)/q*n.width,1-s/W.height]}],readout:`Query frame ${a} · ${o}, ${s} px`}}},draw:({outputs:e})=>[{layer:`image`,context:!0,colors:e.strip,columns:q,rows:W.height,smoothing:!0},{layer:`segments`,nodes:e.nodes,edges:e.edges,radius:4,color:[.97,.89,.57,.92]},{layer:`dots`,positions:e.nodes,values:e.visibility,range:[0,.5],radius:4}]});export{xe as default};