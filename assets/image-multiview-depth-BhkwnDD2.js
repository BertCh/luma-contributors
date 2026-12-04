import{d as e,g as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{r as i}from"./analysis-validation-error-CvcPbFHS.js";import{C as a,D as o,N as s,O as c,_ as l,j as u,p as d,v as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{rt as m}from"./dist-DkmyNt-b.js";import{a as h,i as g,s as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as v,s as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as b}from"./gpu-neural-convolution-DS14Q7wQ.js";import{t as x}from"./gpu-neural-flash-attention-BQWmPz17.js";import{t as S}from"./gpu-neural-mat-mul-BDyfHU_6.js";import{t as C}from"./gpu-neural-residual-layer-norm-BeTu_mkH.js";import{r as w,t as T}from"./monocular-depth-kernels-Cm3NJTax.js";import{t as E}from"./raster-kernel-utils-DFXVd3el.js";import{n as D}from"./define-run-CmSjKmXo.js";import{o as O,s as k}from"./embedding-lF-kgM64.js";import{xs as A}from"./entry-preview-BpX85BBF.js";var j=`image-multiview-depth`,M=8388608,N=1073741824,P=4294967039,F=Float32Array.BYTES_PER_ELEMENT,I={width:384,headCount:6,positionGridSize:37,projectionWidths:[48,96,192,384],fusionWidth:64,predictionWidth:32},ee=[5,7,9,11],L=`model.backbone.pretrained`,R=`model.head`,z=`model.cam_dec`,B=`model.cam_enc`;function V(e,t,r){l(e,`viewCount`,r,1,8),i(e,typeof t==`object`&&!!t,`grid must supply width and height`);let{width:a,height:o}=n(t,[`width`,`height`]);for(let[t,n]of Object.entries({width:a,height:o}))l(e,`grid.${t}`,n,14,518),i(e,n%14==0,`grid.${t} must be a multiple of 14`);return{width:a,height:o}}function te(e,t,n,r=!1){let{width:a,headCount:o,positionGridSize:s,projectionWidths:c,fusionWidth:u,predictionWidth:d}=t,f=n/F,p=256/F;l(e,`maximumShardBytes`,n,256,N),i(e,n%256==0,`maximumShardBytes must be a multiple of 256`);let m=[],h=[0];function g(t,...r){let i=r.reduce((e,t)=>e*t,1);l(e,`weights tensor ${t} byteLength`,i*F,1,n);let a=h.length-1,o=Math.ceil(h[a]/p)*p;o+i>f&&(h.push(0),a++,o=0),m.push({name:t,shape:r,shard:a,offset:o,length:i}),h[a]=o+i}function _(e,t){g(`${e}.weight`,t),g(`${e}.bias`,t)}function v(e,t,n){g(`${e}.weight`,n,t),g(`${e}.bias`,n)}function y(e,t,n,r,i=!0){g(`${e}.weight`,n,t,r,r),i&&g(`${e}.bias`,n)}let b=L,x=R,S=`${x}.scratch`,C=z;y(`${b}.patch_embed.proj`,3,a,14),g(`${b}.cls_token`,1,1,a),g(`${b}.pos_embed`,1,s**2+1,a),g(`${b}.camera_token`,1,2,a);for(let e=0;e<12;e++){let t=`${b}.blocks.${e}`;_(`${t}.norm1`,a),v(`${t}.attn.qkv`,a,3*a),e>=4&&(_(`${t}.attn.q_norm`,a/o),_(`${t}.attn.k_norm`,a/o)),v(`${t}.attn.proj`,a,a),g(`${t}.ls1.gamma`,a),_(`${t}.norm2`,a),v(`${t}.mlp.fc1`,a,4*a),v(`${t}.mlp.fc2`,4*a,a),g(`${t}.ls2.gamma`,a)}_(`${b}.norm`,a),_(`${x}.norm`,a*2);for(let[e,t]of c.entries()){if(y(`${x}.projects.${e}`,a*2,t,1),e!==2){let n=[4,2,1,3][e];y(`${x}.resize_layers.${e}`,t,t,n)}y(`${S}.layer${e+1}_rn`,t,u,3,!1);let n=`${S}.refinenet${e+1}`;for(let t of e===3?[2]:[1,2])y(`${n}.resConfUnit${t}.conv1`,u,u,3),y(`${n}.resConfUnit${t}.conv2`,u,u,3);y(`${n}.out_conv`,u,u,1)}if(y(`${S}.output_conv1`,u,u/2,3),y(`${S}.output_conv2.0`,u/2,d,3),y(`${S}.output_conv2.2`,d,2,1),v(`${C}.backbone.0`,a*2,a*2),v(`${C}.backbone.2`,a*2,a*2),v(`${C}.fc_t`,a*2,3),v(`${C}.fc_qvec`,a*2,4),v(`${C}.fc_fov.0`,a*2,2),r){h.push(0);let e=B;v(`${e}.pose_branch.fc1`,9,a/2),v(`${e}.pose_branch.fc2`,a/2,a),_(`${e}.token_norm`,a);for(let t=0;t<4;t++){let n=`${e}.trunk.${t}`;_(`${n}.norm1`,a),v(`${n}.attn.qkv`,a,3*a),v(`${n}.attn.proj`,a,a),g(`${n}.ls1.gamma`,a),_(`${n}.norm2`,a),v(`${n}.mlp.fc1`,a,4*a),v(`${n}.mlp.fc2`,4*a,a),g(`${n}.ls2.gamma`,a)}_(`${e}.trunk_norm`,a)}return{tensors:m,shardLengths:h}}function H(e=M,t=!1){return te(j,I,e,t)}var U=1e-4,ne=4294967295;function W(e,t,r,a,o){i(e,typeof t==`object`&&!!t,`cameraConditioning must supply intrinsics and extrinsics`);let{intrinsics:c,extrinsics:u,extrinsicDirection:f=`world-to-camera`,mask:p}=n(t,[`intrinsics`,`extrinsics`,`extrinsicDirection`,`mask`]);i(e,f===`world-to-camera`||f===`camera-to-world`,`cameraConditioning.extrinsicDirection must be world-to-camera or camera-to-world`),i(e,Array.isArray(c)||d(c)===`Float32Array`,`cameraConditioning.intrinsics must be a number array or Float32Array`),i(e,Array.isArray(u)||d(u)===`Float32Array`,`cameraConditioning.extrinsics must be a number array or Float32Array`),s(e,`cameraConditioning.intrinsics`,c,r*9),s(e,`cameraConditioning.extrinsics`,u,r*12),p!==void 0&&(i(e,Array.isArray(p)||d(p)===`Uint32Array`,`cameraConditioning.mask must be a number array or Uint32Array`),s(e,`cameraConditioning.mask`,p,r));let m={intrinsics:Array.from(c),extrinsics:Array.from(u),extrinsicDirection:f,mask:p===void 0?void 0:Array.from(p)},h=[],g=Array.from({length:r},(t,n)=>{let r=m.mask===void 0?1:m.mask[n];if(l(e,`cameraConditioning.mask[${n}]`,r,0,4294967295),r===0)return ne;let s=`cameraConditioning.intrinsics[${n}]`,c=n*9,u=m.intrinsics.slice(c,c+9);i(e,u.every(re),`${s} must contain finite float32 values`);let[d,,,,p]=u;i(e,Math.fround(d)>0&&Math.fround(p)>0,`${s} focal lengths must be positive in float32`),i(e,u[1]===0&&u[3]===0&&u[6]===0&&u[7]===0&&u[8]===1,`${s} must be zero-skew with homogeneous row [0, 0, 1]`);let g=`cameraConditioning.extrinsics[${n}]`,_=n*12,v=m.extrinsics.slice(_,_+12);i(e,v.every(re),`${g} must contain finite float32 values`);let y=[v.slice(0,3),v.slice(4,7),v.slice(8,11)];ie(e,g,y);let b=[v[3],v[7],v[11]],x=f===`world-to-camera`,S=x?y.map((e,t)=>y.map(e=>e[t])):y,C=x?S.map(e=>-G(e,b)):b;i(e,C.every(re),`${g} camera center must be finite in float32`);let w=h.length/9;return h.push(...C,...ae(S),2*Math.atan2(o/2,p),2*Math.atan2(a/2,d)),w});return{snapshot:m,poses:Float32Array.from(h),slots:g}}function re(e){return Number.isFinite(e)&&Number.isFinite(Math.fround(e))}function G(e,t){return e[0]*t[0]+e[1]*t[1]+e[2]*t[2]}function ie(e,t,n){let[r,a,o]=n,s=[r[1]*a[2]-r[2]*a[1],r[2]*a[0]-r[0]*a[2],r[0]*a[1]-r[1]*a[0]];i(e,n.every(e=>Math.abs(G(e,e)-1)<=U)&&Math.abs(G(r,a))<=U&&Math.abs(G(r,o))<=U&&Math.abs(G(a,o))<=U&&Math.abs(G(s,o)-1)<=U,`${t} rotation must be orthonormal with determinant +1 within ${U}`)}function ae(e){let t=Math.fround,[n,r,i]=e.map(e=>e.map(t)),a=[t(t(1+n[0])+r[1])+i[2],t(t(1+n[0])-r[1])-i[2],t(t(1-n[0])+r[1])-i[2],t(t(1-n[0])-r[1])+i[2]].map(e=>t(Math.sqrt(Math.max(0,t(e))))),o=a.indexOf(Math.max(...a)),s=a[o],c=t(2*Math.max(s,t(.1))),l=t(s*s),u=t(n[1]+r[0]),d=t(n[2]+i[0]),f=t(r[2]+i[1]),p=t(r[0]-n[1]),m=t(n[2]-i[0]),h=t(i[1]-r[2]),g=[[h,m,p,l],[l,u,d,h],[u,l,f,m],[d,f,l,p]][o].map(e=>t(e/c));return g[3]<0?g.map(e=>-e):g}function oe(e,t,n,r){let i=e===r&&t===r?`source[sourceOffset + token * CHANNELS + channel]`:`sampleBicubic((vec2f(f32(patchIndex % ${e}u), f32(patchIndex / ${e}u)) + vec2f(0.5)) *
        vec2f(${r}.0 / (${e}.0 + 0.1), ${r}.0 / (${t}.0 + 0.1)) - vec2f(0.5),
        vec2u(${r}u), CHANNELS, channel, sourceOffset + CHANNELS)`;return{declarations:T,body:`
const CHANNELS = ${n}u;
let channel = index % CHANNELS;
let row = index / CHANNELS;
let token = row % ${e*t+1}u;
let viewIndex = row / ${e*t+1}u;
if (token == 0u) {
  destination[destinationOffset + index] = classToken[classTokenOffset + channel] + source[sourceOffset + channel];
  return;
}
let patchIndex = token - 1u;
let patchValue = patches[patchesOffset + (viewIndex * CHANNELS + channel) * ${e*t}u + patchIndex];
destination[destinationOffset + index] = patchValue + ${i};`}}function se(e,t,n){return`
let base = sourceOffset + index * ${t*n}u;
let start = destinationOffset + index * 3u;
destination[start] = 0.0;
destination[start + 1u] = 0.0;
destination[start + 2u] = 0.0;
var squared = 0.0;
var sum = 0.0;
for (var channel = 0u; channel < ${n}u; channel++) {
  let value = source[base + channel];
  squared += value * value;
  sum += value;
}
// Zero direction and accumulation overflow both make the scene unusable.
if (!(squared > 0.0) || !finite(squared) || !finite(sum)) {
  atomicOr(&invalid[invalidOffset], 1u);
  return;
}
let magnitude = sqrt(squared);
var similarities = 0.0;
for (var other = 0u; other < ${e}u; other++) {
  if (other == index) { continue; }
  let otherBase = sourceOffset + other * ${t*n}u;
  var dotProduct = 0.0;
  var otherSquared = 0.0;
  for (var channel = 0u; channel < ${n}u; channel++) {
    let value = source[otherBase + channel];
    dotProduct += value * source[base + channel];
    otherSquared += value * value;
  }
  let divisor = magnitude * sqrt(otherSquared);
  if (!(divisor > 0.0) || !finite(divisor) || !finite(dotProduct)) {
    atomicOr(&invalid[invalidOffset], 1u);
    return;
  }
  similarities += dotProduct / divisor;
}
var variance = 0.0;
let mean = sum / (magnitude * ${n}.0);
for (var channel = 0u; channel < ${n}u; channel++) {
  let centered = source[base + channel] / magnitude - mean;
  variance += centered * centered;
}
if (!finite(similarities) || !finite(variance)) {
  atomicOr(&invalid[invalidOffset], 1u);
  return;
}
destination[start] = similarities / ${e-1}.0;
destination[start + 1u] = magnitude;
destination[start + 2u] = variance / ${n-1}.0;`}function ce(e){return`
var minimum = vec3f(3.402823466e+38);
var maximum = -minimum;
for (var viewIndex = 0u; viewIndex < ${e}u; viewIndex++) {
  let start = sourceOffset + viewIndex * 3u;
  let metrics = vec3f(source[start], source[start + 1u], source[start + 2u]);
  minimum = min(minimum, metrics);
  maximum = max(maximum, metrics);
}
var best = 4.0;
var reference = 0u;
for (var viewIndex = 0u; viewIndex < ${e}u; viewIndex++) {
  let start = sourceOffset + viewIndex * 3u;
  let metrics = vec3f(source[start], source[start + 1u], source[start + 2u]);
  let score = dot(abs((metrics - minimum) / (maximum - minimum + vec3f(1e-8)) - vec3f(0.5)), vec3f(1.0));
  if (!finite(score)) {
    atomicOr(&invalid[invalidOffset], 1u);
    break;
  }
  if (score < best) {
    best = score;
    reference = viewIndex;
  }
}
destination[destinationOffset] = reference;`}function le(e,t,n,r,i){let a=n/2,o=n/4;return`
let channel = index % ${n}u;
let token = (index / ${n}u) % ${r}u % ${t}u;
if (token == 0u) {
  destination[destinationOffset + index] = source[sourceOffset + index];
  return;
}
let axisChannel = channel % ${a}u;
let first = axisChannel < ${o}u;
let partner = select(index - ${o}u, index + ${o}u, first);
let spatial = channel < ${a}u;
let coordinate = ${i?`1.0`:`1.0 + f32(select((token - 1u) % ${e}u, (token - 1u) / ${e}u, spatial))`};
let angle = coordinate * pow(100.0, -f32(axisChannel % ${o}u) / ${o}.0);
let value = source[sourceOffset + index];
let other = source[sourceOffset + partner];
destination[destinationOffset + index] = value * cos(angle) + select(other, -other, first) * sin(angle);`}function ue(e,t,n,r){let i=Math.hypot(r,1);return`
let planeSize = ${e*t}u;
let channel = (index / planeSize) % ${n}u;
let pixel = index % planeSize;
let x = f32(pixel % ${e}u);
let y = f32(pixel / ${e}u);
let horizontal = (2.0 * x + 1.0 - ${e}.0) / ${e}.0 * ${r/i};
let vertical = (2.0 * y + 1.0 - ${t}.0) / ${t}.0 * ${1/i};
let axisChannel = channel % ${n/2}u;
let coordinate = select(vertical, horizontal, channel < ${n/2}u);
let angle = coordinate * pow(100.0, -f32(axisChannel % ${n/4}u) / ${n/4}.0);
let encoding = select(cos(angle), sin(angle), axisChannel < ${n/4}u);
destination[destinationOffset + index] = source[sourceOffset + index] + 0.1 * encoding;`}function de(e,t,n,r){return`
let pixel = index % ${n*r}u;
let plane = index / ${n*r}u;
let start = sourceOffset + plane * ${e*t}u;
let position = vec2f(f32(pixel % ${n}u), f32(pixel / ${n}u));
let last = vec2u(${e-1}u, ${t-1}u);
let coordinate = min(vec2f(last), position * vec2f(last) /
  vec2f(${Math.max(n-1,1)}.0, ${Math.max(r-1,1)}.0));
let first = vec2u(floor(coordinate));
let second = min(first + vec2u(1u), last);
let fraction = coordinate - vec2f(first);
let top = mix(source[start + first.y * ${e}u + first.x],
              source[start + first.y * ${e}u + second.x], fraction.x);
let bottom = mix(source[start + second.y * ${e}u + first.x],
                 source[start + second.y * ${e}u + second.x], fraction.x);
destination[destinationOffset + index] = mix(top, bottom, fraction.y);`}function fe(e,t){return{declarations:E,body:`
let translationBase = translationOffset + index * 3u;
let quaternionBase = quaternionOffset + index * 4u;
let fieldBase = fieldOfViewOffset + index * 2u;
let center = vec3f(translation[translationBase], translation[translationBase + 1u],
                   translation[translationBase + 2u]);
let vector = vec4f(quaternion[quaternionBase], quaternion[quaternionBase + 1u],
                   quaternion[quaternionBase + 2u], quaternion[quaternionBase + 3u]);
let vertical = fieldOfView[fieldBase];
let horizontal = fieldOfView[fieldBase + 1u];
let magnitude = max(max(abs(vector.x), abs(vector.y)), max(abs(vector.z), abs(vector.w)));
if (!(magnitude > 0.0) || !finite(magnitude) ||
    !finite(center.x) || !finite(center.y) || !finite(center.z) ||
    !finite(vector.x) || !finite(vector.y) || !finite(vector.z) || !finite(vector.w) ||
    !finite(vertical) || !finite(horizontal)) {
  atomicOr(&invalid[invalidOffset], 1u);
  return;
}
let scaled = vector / magnitude;
let unit = scaled * inverseSqrt(dot(scaled, scaled));
let x = unit.x;
let y = unit.y;
let z = unit.z;
let w = unit.w;
// These are the columns of R_c2w, and hence the rows of R_w2c.
let first = vec3f(1.0 - 2.0 * (y*y + z*z), 2.0 * (x*y + z*w), 2.0 * (x*z - y*w));
let second = vec3f(2.0 * (x*y - z*w), 1.0 - 2.0 * (x*x + z*z), 2.0 * (y*z + x*w));
let third = vec3f(2.0 * (x*z + y*w), 2.0 * (y*z - x*w), 1.0 - 2.0 * (x*x + y*y));
let shift = -vec3f(dot(first, center), dot(second, center), dot(third, center));
let focalLengthX = (${e}.0 * 0.5) / max(tan(horizontal * 0.5), 1e-6);
let focalLengthY = (${t}.0 * 0.5) / max(tan(vertical * 0.5), 1e-6);
if (!finite(shift.x) || !finite(shift.y) || !finite(shift.z) || !finite(focalLengthX) || !finite(focalLengthY)) {
  atomicOr(&invalid[invalidOffset], 1u);
  return;
}
let poseBase = posesOffset + index * 12u;
poses[poseBase] = first.x;
poses[poseBase + 1u] = first.y;
poses[poseBase + 2u] = first.z;
poses[poseBase + 3u] = shift.x;
poses[poseBase + 4u] = second.x;
poses[poseBase + 5u] = second.y;
poses[poseBase + 6u] = second.z;
poses[poseBase + 7u] = shift.y;
poses[poseBase + 8u] = third.x;
poses[poseBase + 9u] = third.y;
poses[poseBase + 10u] = third.z;
poses[poseBase + 11u] = shift.z;
let intrinsicBase = calibrationOffset + index * 9u;
calibration[intrinsicBase] = focalLengthX;
calibration[intrinsicBase + 1u] = 0.0;
calibration[intrinsicBase + 2u] = ${e}.0 * 0.5;
calibration[intrinsicBase + 3u] = 0.0;
calibration[intrinsicBase + 4u] = focalLengthY;
calibration[intrinsicBase + 5u] = ${t}.0 * 0.5;
calibration[intrinsicBase + 6u] = 0.0;
calibration[intrinsicBase + 7u] = 0.0;
calibration[intrinsicBase + 8u] = 1.0;`}}var pe=16384,me=16,he=4,ge=33554432,K=(e,t)=>[e,t],q=(e,t)=>[e,t,`read_write`],_e=[`invalid`,`invalid`,`atomic`];function ve(e){let{id:t,device:n,width:r,height:i,viewCount:a,model:o,masks:s,publishValidity:c,referenceViewStrategy:u,maximumAttentionSummaryBytes:d=ge,cameraConditioning:f}=e,{width:p,headCount:m,positionGridSize:h,projectionWidths:g,fusionWidth:_,predictionWidth:v}=o,y=r/14,b=i/14,x=y*b,S=x+1,C=a*S,T=p/m,D=r*i,O=[],k=new Map,A=new Map;function j(e,t,n=`float32`){return k.set(e,{name:e,length:t,format:n}),e}function M(e,t,n,r){O.push({name:e,kind:`kernel`,invocationCount:t,bindings:n,kernel:typeof r==`string`?{body:r}:r})}function N(e,t,n,r,i=[]){let a=j(e,n);return M(e,n,[K(`source`,t),q(`destination`,a),...i],r),a}function P(e,t,n,r,i,a,o){let s=j(e,r*a);return O.push({name:e,kind:`matmul`,source:n,weight:`${t}.weight`,bias:`${t}.bias`,destination:s,rows:r,inner:i,columns:a,activation:o}),s}function I(e,t,n,r,i,a=`headEpsilon`){let o=j(e,r*i);return O.push({name:e,kind:`normalize`,source:n,scale:`${t}.weight`,shift:`${t}.bias`,destination:o,epsilon:a,rows:r,columns:i}),o}function V(e,t,n,r,i=C){return N(e,t,i*p,`
destination[destinationOffset + index] = residual[residualOffset + index] +
  source[sourceOffset + index] * scale[scaleOffset + index % ${p}u];`,[K(`residual`,n),K(`scale`,r)])}function te(e,t,n,r,i){let a=p/r,o=j(`${e}-query`,i*p),s=j(`${e}-key`,i*p),c=j(`${e}-value`,i*p);return M(`${e}-split-heads`,i*p,[K(`source`,t),q(`query`,o),q(`keys`,s),q(`values`,c)],`
let channel = index % ${a}u;
let token = (index / ${a}u) % ${n}u;
let head = (index / ${a*n}u) % ${r}u;
let batch = index / ${a*n*r}u;
let start = sourceOffset + (batch * ${n}u + token) * ${3*p}u + head * ${a}u + channel;
query[queryOffset + index] = source[start];
keys[keysOffset + index] = source[start + ${p}u];
values[valuesOffset + index] = source[start + ${2*p}u];`),{query:o,key:s,value:c}}function H(e,t,n,r){let i=p/r;return`
let channel = index % ${i}u;
let token = (index / ${i}u) % ${t}u + ${n}u;
let head = (index / ${i*t}u) % ${r}u;
let batch = index / ${i*t*r}u;
let row = batch * ${e}u + token;
destination[destinationOffset + row * ${p}u + head * ${i}u + channel] = source[sourceOffset + index];`}function U(e,t,n){let r=j(e,n);return M(r,n,[K(`source`,t),q(`destination`,r)],{declarations:w,body:`destination[destinationOffset + index] = gelu(source[sourceOffset + index]);`}),r}function ne(e){let t=B,n=p/16,r=P(`camera-pose-embed`,`${t}.pose_branch.fc1`,`cameraPoseParameters`,e,9,p/2),i=P(`camera-pose-project`,`${t}.pose_branch.fc2`,U(`camera-pose-gelu`,r,e*p/2),e,p/2,p),a=I(`camera-token-norm`,`${t}.token_norm`,i,e,p);A.set(a,a);for(let r=0;r<4;r++){let i=`camera-encoder-block-${r}`,o=`${t}.trunk.${r}`,s=I(`${i}-norm1`,`${o}.norm1`,a,e,p),{query:c,key:l,value:u}=te(i,P(`${i}-qkv`,`${o}.attn.qkv`,s,e,p,3*p),e,16,e),d=j(`${i}-attention`,e*p);O.push({name:d,kind:`attention`,query:c,key:l,value:u,destination:d,shape:{batchSize:1,headCount:16,queryCount:e,keyCount:e,queryWidth:n,valueWidth:n},invocationCount:16*e*64,mergePasses:0});let f=N(`${i}-join`,d,e*p,H(e,e,0,16));r===0&&A.set(f,f);let m=V(`${i}-attention-residual`,P(`${i}-proj`,`${o}.attn.proj`,f,e,p,p),a,`${o}.ls1.gamma`,e),h=P(`${i}-mlp-expand`,`${o}.mlp.fc1`,I(`${i}-norm2`,`${o}.norm2`,m,e,p),e,p,4*p),g=U(`${i}-gelu`,h,e*4*p);a=V(`${i}-output`,P(`${i}-mlp-contract`,`${o}.mlp.fc2`,g,e,4*p,p),m,`${o}.ls2.gamma`,e)}let o=I(`camera-encoder-tokens`,`${t}.trunk_norm`,a,e,p);return A.set(o,o),o}function W(e,t,n,r,i,o={}){let{stride:s=1,padding:c=Math.floor(i/2),bias:l=!0,activation:u,residual:d}=o,f={batchSize:a,inputChannels:n.channels,outputChannels:r,inputHeight:n.height,inputWidth:n.width,kernelHeight:i,kernelWidth:i,strideX:s,strideY:s,paddingX:c,paddingY:c},p=1+Math.floor((n.width+2*c-i)/s),m=1+Math.floor((n.height+2*c-i)/s),h=j(e,a*r*p*m);return O.push({name:e,kind:`convolution`,source:n.storage,weight:`${t}.weight`,bias:l?`${t}.bias`:void 0,destination:h,shape:f,activation:u,residual:d}),{storage:h,width:p,height:m,channels:r}}function re(e,t,n,r){let{channels:i,width:o,height:s}=n,c=o*s,l=c*r**2,u=o*r,d=s*r,f=i*r**2,p=N(`${e}-patch-major`,n.storage,a*c*i,`
let channel = index % ${i}u;
let patchIndex = (index / ${i}u) % ${c}u;
let viewIndex = index / ${i*c}u;
destination[destinationOffset + index] = source[sourceOffset + (viewIndex * ${i}u + channel) * ${c}u + patchIndex];`),m=j(`${e}-tiles`,a*c*f);return O.push({name:m,kind:`matmul`,source:p,weight:`${t}.weight`,destination:m,rows:a*c,inner:i,columns:f}),{storage:N(e,m,a*i*l,`
let pixel = index % ${l}u;
let channel = (index / ${l}u) % ${i}u;
let viewIndex = index / ${l*i}u;
let x = pixel % ${u}u;
let y = pixel / ${u}u;
let patchIndex = viewIndex * ${c}u + (y / ${r}u) * ${o}u + x / ${r}u;
let tap = (y % ${r}u) * ${r}u + x % ${r}u;
destination[destinationOffset + index] =
  source[sourceOffset + patchIndex * ${f}u + channel * ${r**2}u + tap] + bias[biasOffset + channel];`,[K(`bias`,`${t}.bias`)]),width:u,height:d,channels:i}}function G(e,t){let n=N(e,t.storage,a*t.width*t.height*t.channels,ue(t.width,t.height,t.channels,r/i));return{...t,storage:n}}function ie(e,t,n){if(n.width===t.width&&n.height===t.height)return t;let r=N(e,t.storage,a*n.width*n.height*t.channels,de(t.width,t.height,n.width,n.height));return{...n,channels:t.channels,storage:r}}function ae(e,t,n){let r=W(`${e}-conv1`,`${t}.conv1`,((e,t)=>({...t,storage:N(e,t.storage,a*t.width*t.height*t.channels,`destination[destinationOffset + index] = max(source[sourceOffset + index], 0.0);`)}))(`${e}-relu1`,n),n.channels,3,{activation:`relu`});return W(e,`${t}.conv2`,r,n.channels,3,{residual:n.storage})}j(`invalid`,1,`uint32`),j(`stageComplete`,1,`uint32`),j(`blockEpsilon`,1),j(`headEpsilon`,1),M(`initialize`,1,[q(`invalid`,`invalid`),q(`blockEpsilon`,`blockEpsilon`),q(`headEpsilon`,`headEpsilon`)],`
invalid[invalidOffset] = 0u;
blockEpsilon[blockEpsilonOffset] = 1e-6;
headEpsilon[headEpsilonOffset] = 1e-5;`);let pe=[`red`,`green`,`blue`],ve=j(`normalized-image`,a*D*3);M(`normalize-image`,a*D,[...pe.map(e=>K(e,e)),...pe.flatMap((e,t)=>s[t]?[K(`${e}Mask`,`${e}Mask`)]:[]),q(`destination`,ve),_e],{declarations:E,body:`
let viewIndex = index / ${D}u;
let pixel = index % ${D}u;
let start = destinationOffset + viewIndex * ${D*3}u + pixel;
${pe.map((e,t)=>`
let ${e}Value = ${e}[${e}Offset + index];
let ${e}Valid = finite(${e}Value) && ${e}Value >= 0.0 && ${e}Value <= 1.0
  ${s[t]?`&& ${e}Mask[${e}MaskOffset + index] != 0u`:``};
destination[start + ${t*D}u] = (select(0.0, ${e}Value, ${e}Valid) - ${[.485,.456,.406][t]}) / ${[.229,.224,.225][t]};`).join(``)}
if (!(redValid && greenValid && blueValid)) { atomicOr(&invalid[invalidOffset], 1u); }`});let J=L,ye=W(`patch-projection`,`${J}.patch_embed.proj`,{storage:ve,width:r,height:i,channels:3},p,14,{stride:14,padding:0}),Y=j(`input-tokens`,C*p);M(Y,C*p,[K(`source`,`${J}.pos_embed`),K(`classToken`,`${J}.cls_token`),K(`patches`,ye.storage),q(`destination`,Y)],oe(y,b,p,h)),A.set(`input-tokens`,Y);let be=Y,xe=[],Se=Y,X=!f&&a>=3&&u===`saddle-balanced`;for(let e=0;e<12;e++){let r=`block-${e}`,i=`${J}.blocks.${e}`;if(X&&e===3){let e=j(`reference-metrics`,a*3);M(e,a,[K(`source`,Y),q(`destination`,e),_e],{declarations:E,body:se(a,S,p)}),j(`reference-index`,1,`uint32`),M(`reference-index`,1,[K(`source`,e),q(`destination`,`reference-index`),_e],{declarations:E,body:ce(a)})}if(e===4){if(f){let{slots:e,poseCount:t}=f,n=ne(t),r=j(`camera-token-injection`,C*p);M(r,C*p,[K(`source`,Y),q(`destination`,r),K(`cameraWeight`,`${J}.camera_token`),K(`encoded`,n)],{declarations:`const cameraSlots = array<u32, ${a}>(${e.map(e=>`${e}u`).join(`, `)});`,body:`
let row = index / ${p}u;
let channel = index % ${p}u;
let viewIndex = row / ${S}u;
if (row % ${S}u != 0u) {
  destination[destinationOffset + index] = source[sourceOffset + index];
} else {
  let slot = cameraSlots[viewIndex];
  if (slot < ${t}u) {
    destination[destinationOffset + index] = encoded[encodedOffset + slot * ${p}u + channel];
  } else {
    let token = select(1u, 0u, viewIndex == 0u);
    destination[destinationOffset + index] = cameraWeight[cameraWeightOffset + token * ${p}u + channel];
  }
}`}),Y=r}else Y=N(`camera-token-injection`,Y,C*p,`
let row = index / ${p}u;
let channel = index % ${p}u;
let viewIndex = row / ${S}u;
let reference = ${X?`referenceView[referenceViewOffset]`:`0u`};
if (row % ${S}u == 0u) {
  let token = select(1u, 0u, viewIndex == reference);
  destination[destinationOffset + index] = cameraWeight[cameraWeightOffset + token * ${p}u + channel];
} else {
  destination[destinationOffset + index] = source[sourceOffset + index];
}`,[K(`cameraWeight`,`${J}.camera_token`),...X?[K(`referenceView`,`reference-index`)]:[]]);A.set(`camera-token-injection`,Y)}let o=e>=4&&e%2==1,s=o?1:a,c=o?C:S,u=I(`${r}-norm1`,`${i}.norm1`,Y,C,p,`blockEpsilon`),h=te(r,P(`${r}-qkv`,`${i}.attn.qkv`,u,C,p,3*p),c,m,C),{query:g,key:_}=h,{value:v}=h;if(e>=4){let t=le(y,S,T,c,o),n=I(`${r}-query-norm`,`${i}.attn.q_norm`,g,C*m,T);e===4&&A.set(`${r}-query-norm`,n),g=N(`${r}-rotary-query`,n,C*p,t),_=N(`${r}-rotary-key`,I(`${r}-key-norm`,`${i}.attn.k_norm`,_,C*m,T),C*p,t),A.set(`${r}-rotary-query`,g)}let b=j(`${r}-attended`,C*p),w=n.limits,D=Math.ceil(c/me),k=Math.ceil(Math.log2(D)),L=T+he,R=s*m*D*L*F,z=Math.min(d,w.maxStorageBufferBindingSize,w.maxBufferSize),B=Math.min(c,D===1?c:Math.floor(z/R));l(t,`attention query stripe size`,B,1,c);for(let e=0;e<c;e+=B){let t=Math.min(B,c-e),n=`${r}-attention-${e}`,i=t===c?g:N(`${n}-queries`,g,s*m*t*T,`
let head = index / ${t*T}u;
let withinHead = index % ${t*T}u;
destination[destinationOffset + index] = source[sourceOffset + head * ${c*T}u + ${e*T}u + withinHead];`),a=j(n,s*m*t*T),o={batchSize:s,headCount:m,queryCount:t,keyCount:c,queryWidth:T,valueWidth:T},l=s*m*t,u=Math.max(l*D*64,l*Math.ceil(D/2)*L);O.push({name:n,kind:`attention`,query:i,key:_,value:v,destination:a,shape:o,invocationCount:u,mergePasses:k}),M(e+t===c?b:`${n}-join`,s*m*t*T,[K(`source`,a),q(`destination`,b)],H(c,t,e,m))}A.set(`${r}-attended`,b),Y=V(`${r}-attention-residual`,P(`${r}-attention-projection`,`${i}.attn.proj`,b,C,p,p),Y,`${i}.ls1.gamma`);let W=P(`${r}-mlp-expand`,`${i}.mlp.fc1`,I(`${r}-norm2`,`${i}.norm2`,Y,C,p,`blockEpsilon`),C,p,4*p),re=U(`${r}-gelu`,W,C*4*p);if(Y=V(`${r}-output`,P(`${r}-mlp-contract`,`${i}.mlp.fc2`,re,C,4*p,p),Y,`${i}.ls2.gamma`),o||(be=Y),ee.some(t=>t===e)){let t=I(`tap-${e}-normalized`,`${J}.norm`,Y,C,p),n=N(`tap-${e}`,be,a*x*2*p,`
let channel = index % ${2*p}u;
let patchIndex = index / ${2*p}u;
let row = (patchIndex / ${x}u) * ${S}u + patchIndex % ${x}u + 1u;
if (channel < ${p}u) {
  destination[destinationOffset + index] = source[sourceOffset + row * ${p}u + channel];
} else {
  destination[destinationOffset + index] = current[currentOffset + row * ${p}u + channel - ${p}u];
}`,[K(`current`,t)]);xe.push(n),A.set(`tap-${e}`,n),e===ee[ee.length-1]&&(Se=N(`camera-features`,be,a*2*p,`
let channel = index % ${2*p}u;
let base = (index / ${2*p}u) * ${S*p}u;
if (channel < ${p}u) {
  destination[destinationOffset + index] = source[sourceOffset + base + channel];
} else {
  destination[destinationOffset + index] = current[currentOffset + base + channel - ${p}u];
}`,[K(`current`,Y)]),A.set(`camera-features`,Se))}}let Z=R,Ce=`${Z}.scratch`,Q=xe.map((e,t)=>{let n=`reassemble-${t}`,r=I(`${n}-norm`,`${Z}.norm`,e,a*x,2*p),i=N(`${n}-planes`,r,a*x*2*p,`
let patchIndex = index % ${x}u;
let channel = (index / ${x}u) % ${2*p}u;
let viewIndex = index / ${x*2*p}u;
destination[destinationOffset + index] = source[sourceOffset + (viewIndex * ${x}u + patchIndex) * ${2*p}u + channel];`),o=G(`${n}-uv`,W(`${n}-project`,`${Z}.projects.${t}`,{storage:i,width:y,height:b,channels:2*p},g[t],1));t<=1&&(o=re(`${n}-transpose`,`${Z}.resize_layers.${t}`,o,t===0?4:2)),t===3&&(o=W(`${n}-stride`,`${Z}.resize_layers.3`,o,g[t],3,{stride:2}));let s=W(n,`${Ce}.layer${t+1}_rn`,o,_,3,{bias:!1});return A.set(n,s.storage),s}),$=Q[3];for(let e=3;e>=0;e--){let t=`fusion-${e}`,n=`${Ce}.refinenet${e+1}`;if(e<3){let r=ae(`${t}-skip`,`${n}.resConfUnit1`,Q[e]),i=N(`${t}-merge`,$.storage,a*$.width*$.height*_,`destination[destinationOffset + index] = source[sourceOffset + index] + skip[skipOffset + index];`,[K(`skip`,r.storage)]);$={...$,storage:i}}let r=ae(`${t}-main`,`${n}.resConfUnit2`,$),i=e>0?Q[e-1]:{width:r.width*2,height:r.height*2};$=W(t,`${n}.out_conv`,ie(`${t}-resize`,r,i),_,1),A.set(t,$.storage)}let we=G(`depth-uv`,ie(`depth-resize`,W(`depth-neck`,`${Ce}.output_conv1`,$,_/2,3),{width:r,height:i})),Te=W(`depth-logits`,`${Ce}.output_conv2.2`,W(`depth-refine`,`${Ce}.output_conv2.0`,we,v,3,{activation:`relu`}),2,1);A.set(`depth-logits`,Te.storage);let Ee=z,De=P(`camera-layer-2`,`${Ee}.backbone.2`,P(`camera-layer-1`,`${Ee}.backbone.0`,Se,a,p*2,p*2,`relu`),a,p*2,p*2,`relu`),Oe=P(`camera-translation`,`${Ee}.fc_t`,De,a,p*2,3),ke=P(`camera-quaternion`,`${Ee}.fc_qvec`,De,a,p*2,4),Ae=P(`camera-fov`,`${Ee}.fc_fov.0`,De,a,p*2,2,`relu`),je=j(`estimated-poses`,a*12),Me=j(`estimated-calibration`,a*9);M(`camera-calibration`,a,[K(`translation`,Oe),K(`quaternion`,ke),K(`fieldOfView`,Ae),q(`poses`,je),q(`calibration`,Me),_e],fe(r,i));let Ne=j(`estimated-depth`,a*D),Pe=j(`estimated-confidence`,a*D);M(`activate-depth`,a*D,[K(`source`,Te.storage),q(`depth`,Ne),q(`confidence`,Pe),_e],{declarations:E,body:`
let viewIndex = index / ${D}u;
let start = sourceOffset + viewIndex * ${D*2}u + index % ${D}u;
let distance = exp(source[start]);
let certainty = exp(source[start + ${D}u]) + 1.0;
depth[depthOffset + index] = distance;
confidence[confidenceOffset + index] = certainty;
if (!finite(distance) || !(distance > 0.0) || !finite(certainty)) {
  atomicOr(&invalid[invalidOffset], 1u);
}`}),M(`publish-raster`,a*D,[K(`depth`,Ne),K(`confidence`,Pe),K(`invalid`,`invalid`),q(`depthResult`,`depth`),q(`confidenceResult`,`confidence`),...c?[q(`validity`,`validity`)]:[],q(`complete`,`complete`)],{declarations:E,body:`
let valid = invalid[invalidOffset] == 0u;
depthResult[depthResultOffset + index] = select(missing(), depth[depthOffset + index], valid);
confidenceResult[confidenceResultOffset + index] = select(missing(), confidence[confidenceOffset + index], valid);
${c?`validity[validityOffset + index] = u32(valid);`:``}
if (index == 0u) { complete[completeOffset] = u32(valid); }`});for(let[e,t,n]of[[`extrinsics`,je,12],[`intrinsics`,Me,9]])M(`publish-${e}`,a*n,[K(`source`,t),K(`invalid`,`invalid`),q(`destination`,e)],{declarations:E,body:`
var result = missing();
if (invalid[invalidOffset] == 0u) { result = source[sourceOffset + index]; }
destination[destinationOffset + index] = result;`});return{steps:O,activations:k,captures:A}}function J(t,n,r){let{id:a,device:s,views:c,layout:l,buffers:u,plan:d,cameraPoses:f}=n;i(a,t.device===s,`device must match the target graph device`),h(t,a,c),o(a,t,u);let p=new Map,m=[];if(f){let e=_(t,`${a}-camera-pose-encoding`,f);p.set(`cameraPoseParameters`,e.parameters),m.push(...e.nodes)}for(let[e,t]of Object.entries(c))t&&p.set(e,t);for(let{name:n,format:r,length:i}of d.activations.values())p.set(n,e(t,`${a}-${n}-storage`,r,i));for(let{name:e,shard:n,offset:r,length:i}of l.tensors){let a=u[n];p.set(e,t.createDataView(a.buffer,{format:`float32`,byteOffset:a.byteOffset+r*F,length:i}))}let g=e=>p.get(e),w=e=>g(e),T=g(`stageComplete`),E=g(`invalid`),D=new Map([...d.captures].map(([e,t])=>[t,e]));for(let e of d.steps){let n=`${a}-${e.name}`;if(e.kind===`kernel`)m.push(y(t,{id:n,operation:`GPUImageMultiviewDepth`,...e.kernel,workgroupSize:64,invocationCount:e.invocationCount,bindings:e.bindings.map(([e,t,n])=>v(e,g(t),n))}));else{let r={id:n,device:s,output:{values:w(e.destination),status:{complete:T}}};switch(e.kind){case`matmul`:m.push(...new S({...r,rowCount:e.rows,innerWidth:e.inner,columnCount:e.columns,left:w(e.source),right:{format:`float32`,values:w(e.weight)},transposeRight:e.bias!==void 0,bias:e.bias?w(e.bias):void 0,activation:e.activation}).getCommandNodes(t));break;case`convolution`:m.push(...new b({...r,shape:e.shape,input:w(e.source),weights:{format:`float32`,values:w(e.weight)},bias:e.bias?w(e.bias):void 0,activation:e.activation,residual:e.residual?w(e.residual):void 0}).getCommandNodes(t));break;case`normalize`:m.push(...new C({...r,rowCount:e.rows,width:e.columns,input:w(e.source),scale:w(e.scale),shift:w(e.shift),parameters:w(e.epsilon)}).getCommandNodes(t));break;case`attention`:m.push(...new x({...r,...e.shape,query:w(e.query),key:w(e.key),inputValues:w(e.value)}).getCommandNodes(t))}m.push(y(t,{id:`${n}-scene-completeness`,operation:`GPUImageMultiviewDepth`,invocationCount:1,workgroupSize:64,bindings:[v(`stageComplete`,T),v(`invalid`,E,`atomic`)],body:`if (stageComplete[stageCompleteOffset] == 0u) { atomicOr(&invalid[invalidOffset], 1u); }`}))}let i=D.get(e.name);r&&i&&m.push(...r(i,w(e.name)))}return m}var ye=class{id;estimatedCommandNodeCount;plan;constructor(e){this.plan=Se(e),this.id=this.plan.id,this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount}getCommandNodes(e){return J(e,this.plan)}};function Y(e){let{id:t=j,device:r,grid:a,viewCount:o,referenceViewStrategy:s=`saddle-balanced`}=n(e,[`id`,`device`,`grid`,`viewCount`,`referenceViewStrategy`]);i(t,r?.type===`webgpu`,`device must support WebGPU compute`);let{width:c,height:l}=V(t,a,o);return i(t,s===`first`||s===`saddle-balanced`,`referenceViewStrategy must be first or saddle-balanced`),{id:t,device:r,width:c,height:l,viewCount:o,referenceViewStrategy:s}}function be(e,t,n){return i(e,typeof t==`object`&&!!t,`output.status must supply complete`),r(e,t,[`complete`],`output.status`,n).complete}function xe(e,t,n){i(e,t===void 0||n>0,`cameraPoseParameters requires cameraConditioning with at least one enabled view`)}function Se(e,r=I,a){let{id:o,device:l,width:u,height:d,viewCount:f,referenceViewStrategy:m}=Y(e),{image:h,weights:_,output:v,cameraConditioning:y,cameraPoseParameters:b}=n(e,[`image`,`weights`,`output`,`cameraConditioning`,`cameraPoseParameters`]),x=y===void 0?void 0:W(o,y,f,u,d),S=u*d*f,C={},w=x?.poses.length??0;xe(o,b,w),b!==void 0&&(C.cameraPoseParameters=Z(o,l,`cameraPoseParameters`,b,`float32`,w));let T=[`red`,`green`,`blue`];i(o,Array.isArray(h)&&h.length===T.length,`image must contain three RGB float32 buffer bands`);let E=T.map((e,t)=>{let r=h[t],a=`image[${t}]`;i(o,!!r,`${a} must be a float32 buffer band`);let{format:s,storage:c,scale:u,offset:d,noDataValue:f,validity:p}=n(r,[`format`,`storage`,`scale`,`offset`,`noDataValue`,`validity`]);return i(o,s===`float32`&&c?.kind===`buffer`,`${a} must be a float32 buffer band`),i(o,f===void 0,`${a}.noDataValue must be undefined; use validity`),i(o,(u===void 0||u===1)&&(d===void 0||d===0),`${a}.scale and offset must be identity (1 and 0)`),C[e]=Z(o,l,`${a}.storage.values`,c.values,`float32`,S),p!==void 0&&(C[`${e}Mask`]=Z(o,l,`${a}.validity`,p,`uint32`,S)),p!==void 0});i(o,!!v,`output must supply depth, confidence, extrinsics, intrinsics and status.complete`);let{depth:D,confidence:O,validity:k,extrinsics:A,intrinsics:j,status:M}=n(v,[`depth`,`confidence`,`validity`,`extrinsics`,`intrinsics`,`status`]),N=be(o,M,`views`),P={depth:Z(o,l,`output.depth`,D,`float32`,S),confidence:Z(o,l,`output.confidence`,O,`float32`,S),validity:k===void 0?void 0:Z(o,l,`output.validity`,k,`uint32`,S),extrinsics:Z(o,l,`output.extrinsics`,A,`float32`,f*12),intrinsics:Z(o,l,`output.intrinsics`,j,`float32`,f*9),complete:Z(o,l,`output.status.complete`,N,`uint32`,1)},ee={"output.depth":P.depth,"output.confidence":P.confidence,"output.validity":P.validity,"output.status.complete":P.complete},L={...ee,"output.extrinsics":P.extrinsics,"output.intrinsics":P.intrinsics};g(o,L,{separateDispatches:!0}),g(o,ee,{strictAlignedBindings:!0});let R=_&&n(_,[`buffers`,`maximumShardBytes`]);i(o,Array.isArray(R?.buffers),`weights.buffers must be an array of packed float32 shards`);let z=te(o,r,R.maximumShardBytes??8388608,x!==void 0),B=[...R.buffers];s(o,`weights.buffers`,B,z.shardLengths.length);let V={};for(let[e,n]of z.shardLengths.entries()){let r=`weights.buffers[${e}]`,a=Z(o,l,r,B[e],`float32`,n,!1);i(o,t(a)===0,`${r}.byteOffset must be 256-byte aligned`),V[r]=a}for(let e of z.tensors){let t=B[e.shard],n=`weights tensor ${e.name}`,r=t.byteOffset+e.offset*F;i(o,r%l.limits.minStorageBufferOffsetAlignment===0,`${n} binding offset must be a multiple of ${l.limits.minStorageBufferOffsetAlignment}`),X(o,l,n,e.length*F)}p(o,L,{...C,...V});let H=b===void 0&&w>0?x?.poses:void 0;H&&(X(o,l,`cameraConditioning pose parameters`,H.byteLength),c(o,`cameraConditioning pose parameter byteLength`,H.byteLength,l.limits.maxBufferSize,`maxBufferSize`));let U=ve({id:o,device:l,width:u,height:d,viewCount:f,model:r,masks:E,publishValidity:k!==void 0,referenceViewStrategy:m,maximumAttentionSummaryBytes:a,cameraConditioning:x&&w>0?{slots:x.slots,poseCount:w/9}:void 0}),ne=Ce(o,l,U,H!==void 0);return{id:o,device:l,buffers:B,layout:z,plan:U,cameraPoses:H,views:{...C,...P},estimatedCommandNodeCount:ne}}function X(e,t,n,r){l(e,`${n} addressable elements`,r/F,1,P),a(t,e,n,r,`reduce viewCount or grid dimensions`)}function Z(e,n,r,a,o,l,d=!0){if(u(a,[o],`${e} ${r}`,e),s(e,r,a,l),i(e,(a.buffer.usage&m.STORAGE)!==0,`${r} buffer usage must include Buffer.STORAGE`),c(e,`${r} buffer byteLength`,a.buffer.byteLength,n.limits.maxBufferSize,`maxBufferSize`),c(e,`${r} byte range end`,a.byteOffset+a.length*F,a.buffer.byteLength,`buffer byteLength`),d){let o=t(a)*F,s=n.limits.minStorageBufferOffsetAlignment;i(e,(a.byteOffset-o)%s===0,`${r} binding offset must be a multiple of ${s}`),X(e,n,r,o+a.length*F)}return a}function Ce(e,t,n,r){let{limits:i}=t,a=(t,n,r)=>c(e,t,n,i[r],String(r));a(`workgroupSize.x`,64,`maxComputeWorkgroupSizeX`),a(`workgroupSize.z`,1,`maxComputeWorkgroupSizeZ`),a(`workgroup invocations`,64,`maxComputeInvocationsPerWorkgroup`),a(`bind groups`,1,`maxBindGroups`),a(`workgroup storage bytes`,pe,`maxComputeWorkgroupStorageSize`);for(let{name:r,length:i}of n.activations.values()){let n=i*F;X(e,t,`${r} activation`,n),a(`${r} activation byteLength`,n,`maxBufferSize`)}let o=Number(r);for(let t of n.steps){let r,s,l=64;if(t.kind===`kernel`)r=t.invocationCount,s=t.bindings.length,o++;else if(t.kind===`attention`)r=Math.max(t.invocationCount,n.activations.get(t.destination).length),s=4,o+=4+t.mergePasses;else if(t.kind===`normalize`)r=Math.max(t.rows*64,t.rows*t.columns),s=4,o+=5;else{if(t.kind===`matmul`&&!t.bias)l=256,a(`${t.name} workgroupSize.y`,16,`maxComputeWorkgroupSizeY`),a(`${t.name} workgroup invocations`,l,`maxComputeInvocationsPerWorkgroup`),r=Math.ceil(t.rows/16)*Math.ceil(t.columns/16)*l,s=3;else{let e=n.activations.get(t.destination),i=t.kind===`matmul`?t.rows:t.shape.outputChannels,a=t.kind===`matmul`?1:t.shape.batchSize,o=e.length/(i*a);r=Math.max(e.length,Math.ceil(i/16)*Math.ceil(o/16)*a*l),s=3+Number(!!t.bias)+Number(t.kind===`convolution`&&!!t.residual)}o+=4}c(e,`${t.name} dispatch invocations`,r,P);let u=i.maxComputeWorkgroupsPerDimension;c(e,`${t.name} dispatch workgroups`,Math.ceil(r/l),Math.min(u**3,2**53-1),`maxComputeWorkgroupsPerDimension cubed`),a(`${t.name} storage bindings`,s,`maxStorageBuffersPerShaderStage`),a(`${t.name} bindings per group`,s,`maxBindingsPerBindGroup`)}return f(e,o),o}var Q=14;function $(e){let{tensors:t,shardLengths:n}=H(),r={"model.cam_dec.fc_qvec.bias":[.2,-.4,.7,.9],"model.cam_dec.fc_t.bias":[1,2,3],"model.cam_dec.fc_fov.0.bias":[1.1,.7],"model.head.scratch.output_conv2.2.bias":[-.2,.3]},i=19237;return n.map((n,a)=>{let o=new Float32Array(n);for(let e of t){if(e.shard!==a)continue;let{name:t,shape:n,offset:s}=e,c=e.length/n[0],l=t.endsWith(`.gamma`)?.85:Number(t.endsWith(`.weight`)&&n.length===1),u=n.length===1?.2:1.1/Math.sqrt(c);for(let t=s;t<s+e.length;t++)i^=i<<13,i^=i>>>17,i^=i<<5,o[t]=l+((i>>>0)/2**32-.5)*u;r[t]&&o.set(r[t],s)}return e.upload(`weights-${a}`,`float32`,o).view})}var we=D({parameters:A,rebuildOn:[`grid.width`,`viewCount`],caption:`Synthetic RGB views, stacked top to bottom. Illustrative weights.`,createInputs:()=>null,build(e,t,n){let r=n[`grid.width`],i=n.viewCount,a=r*Q,o=a*i,s=new Float32Array(o*4),c=(t,n)=>{let i=Float32Array.from({length:o},(e,t)=>{let i=Math.floor(t/a),o=(t%r+.5)/r,c=(Math.floor(t%a/r)+.5)/Q,l=Math.hypot(o-.32-.15*i,c-.45),u=Math.max(0,1-l*3.5),d=.13+.23*o+.14*c+(.43-.14*n)*u;return s[4*t+n]=d,s[4*t+3]=1,d}),{view:c}=e.upload(t,`float32`,i);return{id:t,format:`float32`,storage:{kind:`buffer`,values:c}}},l=[c(`red`,0),c(`green`,1),c(`blue`,2)],u=e.allocate(`depth`,`float32`,o),d=e.allocate(`confidence`,`float32`,o),f=e.allocate(`intrinsics`,`float32`,i*9);return e.graph.add(new ye({device:e.device,grid:{width:r,height:Q},viewCount:i,image:l,weights:{buffers:$(e)},output:{depth:u.view,confidence:d.view,extrinsics:e.allocate(`extrinsics`,`float32`,i*12).view,intrinsics:f.view,status:{complete:e.allocate(`complete`,`uint32`,1).view}}})),{outputs:{raster:{columns:r,rows:Q*i},colors:e.upload(`rgb`,`float32x4`,s),depth:u,confidence:d,intrinsics:f}}},interaction:{kind:`probe`,hint:`probe view depth`,rest:[.5,.5],resolve(e,{world:t,outputs:n,peek:r}){let{raster:i}=n,{index:a}=O(i,t,e.x,e.y),o=Math.floor(a/(i.columns*Q)),s=r(n.depth)?.[a],c=r(n.confidence)?.[a],l=r(n.intrinsics)?.[o*9],u=`View ${o+1}`;return{glyphs:[k(i,t,a)],readout:s===void 0?`${u} · relative Z`:Number.isFinite(s)?`${u} · Z ${s.toFixed(3)} · conf ${c?.toFixed(2)??`…`} · fx ${l?.toFixed(1)??`…`} px`:`${u} · invalid depth`}}},draw:({outputs:e})=>[{layer:`image`,context:!0,colors:e.colors,...e.raster},{layer:`raster`,values:e.depth,...e.raster,ramp:`sequential`}]});export{we as default};