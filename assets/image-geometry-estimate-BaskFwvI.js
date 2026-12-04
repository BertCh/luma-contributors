import{C as e,D as t,N as n,O as r,_ as i,j as a,v as o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as c}from"./analysis-validation-error-CvcPbFHS.js";import{d as l,g as u,n as d}from"./construction-snapshot-DoJVhTks.js";import{rt as f}from"./dist-DkmyNt-b.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as h,i as ee,o as g,r as _,t as v}from"./monocular-depth-kernels-Cm3NJTax.js";import{a as y,c as te,d as b,i as x,l as ne,n as S,o as C,r as w,s as re,t as ie,u as T}from"./image-geometry-kernels-D4eIIcb4.js";import{t as E}from"./gpu-matmul-BAxBjl_e.js";import{d as D,s as O}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as k}from"./raster-kernel-utils-DFXVd3el.js";import{n as A}from"./define-run-CmSjKmXo.js";import{o as j,s as M}from"./embedding-lF-kgM64.js";import{ws as N}from"./entry-preview-BpX85BBF.js";var P=1040,F=24,I=8,L=1e-10,R=1e-4;function ae(e,t,n){let r=`vec2f(${e}.0, ${t}.0) / length(vec2f(${e}.0, ${t}.0))`;return{invocationCount:64,cooperative:!0,declarations:`
${S}
${w}
${x}
${C}
const LANES = 64u;
const SAMPLE_AXIS = 64u;
const SAMPLE_COUNT = SAMPLE_AXIS * SAMPLE_AXIS;
const IMAGE_SIZE = vec2u(${e}u, ${t}u);
const COARSE_INTERVALS = ${F}u;
const INTERVAL_SUBDIVISIONS = ${I}u;
const REFINEMENT_ROUNDS = ${n}u;
const COST_LIMIT = 3.402823e38;
var<workgroup> partial: array<vec4f, LANES>;
var<workgroup> cameraImageFlags: u32;

fn getPixel(sample: u32) -> u32 {
  let column = sample % SAMPLE_AXIS;
  let row = sample / SAMPLE_AXIS;
  let x = column * IMAGE_SIZE.x / SAMPLE_AXIS;
  let y = row * IMAGE_SIZE.y / SAMPLE_AXIS;
  return y * IMAGE_SIZE.x + x;
}

fn getPoint(pixel: u32) -> vec3f {
  let base = pointsOffset + 4u * pixel;
  return vec3f(points[base], points[base + 1u], points[base + 2u]);
}

fn keepPoint(pixel: u32, point: vec3f) -> bool {
  let maskLogit = points[pointsOffset + 4u * pixel + 3u];
  return finiteVector(point) && point.z > 0.0 && keepImageGeometryMask(maskLogit);
}

fn reduceCamera(value: vec4f, lane: u32, extrema: bool) -> vec4f {
  partial[lane] = value;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      let left = partial[lane];
      let right = partial[lane + stride];
      if (extrema) {
        partial[lane] = vec4f(min(left.x, right.x), max(left.yz, right.yz), left.w + right.w);
      } else {
        partial[lane] = left + right;
      }
    }
    workgroupBarrier();
  }
  let result = workgroupUniformLoad(&partial[0]);
  workgroupBarrier();
  return result;
}

fn evaluateCamera(lane: u32, logDistance: f32, minDepth: f32,
    depthMagnitude: f32, lateralMagnitude: f32, compareProjectionGain: bool) -> vec2f {
  let distance = exp(logDistance);
  var moments = vec2f(0.0);
  for (var sample = lane; sample < SAMPLE_COUNT; sample += LANES) {
    let pixel = getPixel(sample);
    let point = getPoint(pixel);
    if (keepPoint(pixel, point)) {
      let q = (point.xy / lateralMagnitude) / ((point.z - minDepth) / depthMagnitude + distance);
      let uv = viewPlane(pixel, IMAGE_SIZE, ${r});
      moments += vec2f(dot(q, q), dot(q, uv));
    }
  }
  let totals = reduceCamera(vec4f(moments, 0.0, 0.0), lane, false);
  if (totals.x <= 0.0 || !finite(totals.x) || totals.y <= 0.0 || !finite(totals.y)) {
    return vec2f(COST_LIMIT, 0.0);
  }
  let focal = totals.y / totals.x;
  if (compareProjectionGain) {
    // The residual sum is sum(dot(uv, uv)) - focal * totals.y. Removing the
    // constant distinguishes weak feasible peaks.
    return vec2f(-focal * totals.y, focal);
  }
  // Direct residuals retain precision when a strong fit drives the cost close to zero.
  var cost = 0.0;
  for (var sample = lane; sample < SAMPLE_COUNT; sample += LANES) {
    let pixel = getPixel(sample);
    let point = getPoint(pixel);
    if (keepPoint(pixel, point)) {
      let q = (point.xy / lateralMagnitude) / ((point.z - minDepth) / depthMagnitude + distance);
      let residual = focal * q - viewPlane(pixel, IMAGE_SIZE, ${r});
      cost += dot(residual, residual);
    }
  }
  let totalCost = reduceCamera(vec4f(cost, 0.0, 0.0, 0.0), lane, false).x;
  return vec2f(select(COST_LIMIT, totalCost, finite(totalCost)), focal);
}

// With q = xy / depth the two Jacobian columns are q and a scalar times q / depth.
// Scaling the inverse depth by distance bounds it by one. The weighted, centered
// second pass measures the independent direction without subtracting large moments.
fn cameraHasRank(lane: u32, distance: f32, minDepth: f32,
    depthMagnitude: f32, lateralMagnitude: f32) -> bool {
  var moments = vec3f(0.0);
  for (var sample = lane; sample < SAMPLE_COUNT; sample += LANES) {
    let pixel = getPixel(sample);
    let point = getPoint(pixel);
    if (keepPoint(pixel, point)) {
      let denominator = (point.z - minDepth) / depthMagnitude + distance;
      let q = (point.xy / lateralMagnitude) / denominator;
      let weight = dot(q, q);
      let inverseDepth = distance / denominator;
      moments += vec3f(weight, weight * inverseDepth, weight * inverseDepth * inverseDepth);
    }
  }
  let totals = reduceCamera(vec4f(moments, 0.0), lane, false);
  if (totals.x <= 0.0 || totals.z <= 0.0 || !finiteVector(totals.xyz)) { return false; }
  let mean = totals.y / totals.x;
  var variance = 0.0;
  for (var sample = lane; sample < SAMPLE_COUNT; sample += LANES) {
    let pixel = getPixel(sample);
    let point = getPoint(pixel);
    if (keepPoint(pixel, point)) {
      let denominator = (point.z - minDepth) / depthMagnitude + distance;
      let q = (point.xy / lateralMagnitude) / denominator;
      let centered = distance / denominator - mean;
      variance += dot(q, q) * centered * centered;
    }
  }
  let independent = reduceCamera(vec4f(variance, 0.0, 0.0, 0.0), lane, false).x;
  return finite(independent) && independent > ${L} * totals.z;
}
`,body:`
let lane = localInvocationIndex;
if (lane == 0u) {
  cameraImageFlags = imageFlags[imageFlagsOffset];
}
if (workgroupUniformLoad(&cameraImageFlags) != 0u) {
  if (lane == 0u) {
    for (var component = 0u; component < 7u; component++) {
      destination[destinationOffset + component] = 0.0;
    }
  }
  return;
}
var range = vec4f(COST_LIMIT, 0.0, 0.0, 0.0);
for (var sample = lane; sample < SAMPLE_COUNT; sample += LANES) {
  let pixel = getPixel(sample);
  let point = getPoint(pixel);
  if (keepPoint(pixel, point)) {
    range = vec4f(min(range.x, point.z), max(range.y, point.z),
      max(range.z, max(abs(point.x), abs(point.y))), range.w + 1.0);
  }
}
range = reduceCamera(range, lane, true);
var result = vec4f(0.0);
var atBoundary = false;
var iterationCount = 0u;
var nearestFittedDepth = 0.0;
if (range.w >= 2.0 && range.z > 0.0 && range.x < range.y) {
  let minDepth = range.x;
  // Search positive depth relative to the nearest sample. Log spacing covers both near and far.
  let start = log(0.000001);
  let end = log(128.0);
  let step = (end - start) / f32(COARSE_INTERVALS);
  var best = vec2f(COST_LIMIT, 0.0);
  var bestLogDistance = start;
  for (var probe = 0u; probe <= COARSE_INTERVALS; probe++) {
    let logDistance = select(start + f32(probe) * step, end, probe == COARSE_INTERVALS);
    let score = evaluateCamera(lane, logDistance, minDepth, range.y, range.z, false);
    if (score.x < best.x) {
      best = score;
      bestLogDistance = logDistance;
    }
  }
  var bracketStep = step;
  // A positive-focal interval can lie strictly between two infeasible coarse probes.
  let needsFallback = best.x == COST_LIMIT;
  if (needsFallback) {
    bracketStep = step / f32(INTERVAL_SUBDIVISIONS);
    for (var probe = 1u; probe < COARSE_INTERVALS * INTERVAL_SUBDIVISIONS; probe++) {
      if (probe % INTERVAL_SUBDIVISIONS == 0u) { continue; }
      let logDistance = start + f32(probe) * bracketStep;
      let score = evaluateCamera(lane, logDistance, minDepth, range.y, range.z, true);
      if (score.x < best.x) {
        best = score;
        bestLogDistance = logDistance;
      }
    }
  }
  var lower = max(start, bestLogDistance - bracketStep);
  var upper = min(end, bestLogDistance + bracketStep);
  for (var round = 0u; round < REFINEMENT_ROUNDS; round++) {
    if (best.x == COST_LIMIT || upper - lower <= ${R}) { break; }
    iterationCount++;
    let left = mix(lower, upper, 1.0 / 3.0);
    let right = mix(lower, upper, 2.0 / 3.0);
    let leftScore = evaluateCamera(lane, left, minDepth, range.y, range.z, needsFallback);
    let rightScore = evaluateCamera(lane, right, minDepth, range.y, range.z, needsFallback);
    if (leftScore.x < best.x) {
      best = leftScore;
      bestLogDistance = left;
    }
    if (rightScore.x < best.x) {
      best = rightScore;
      bestLogDistance = right;
    }
    if (leftScore.x == COST_LIMIT && rightScore.x == COST_LIMIT) {
      // Keep the known feasible seed even if both refinement probes miss its interval.
      lower = min(left, bestLogDistance);
      upper = max(right, bestLogDistance);
    } else if (leftScore.x <= rightScore.x) { upper = right; }
    else { lower = left; }
  }
  if (best.x < COST_LIMIT) {
    let distance = exp(bestLogDistance);
    if (cameraHasRank(lane, distance, minDepth, range.y, range.z)) {
      let focal = multiplyImageGeometryRatio(best.y, range.y, range.z);
      let fittedDepth = distance * range.y;
      if (focal > 0.0 && finite(focal) && fittedDepth > 0.0 && finite(fittedDepth)) {
        let toleranceReached = upper - lower <= ${R};
        atBoundary = toleranceReached && (bestLogDistance <= start + ${R} ||
          bestLogDistance >= end - ${R});
        let limitReached = !toleranceReached && iterationCount == REFINEMENT_ROUNDS;
        result = vec4f(focal, minDepth, 1.0, select(0.0, 1.0, limitReached));
        nearestFittedDepth = fittedDepth;
      }
    }
  }
}
if (lane == 0u) {
  for (var component = 0u; component < 4u; component++) {
    destination[destinationOffset + component] = result[component];
  }
  destination[destinationOffset + 4u] = select(0.0, 1.0, atBoundary);
  destination[destinationOffset + 5u] = f32(iterationCount);
  destination[destinationOffset + 6u] = nearestFittedDepth;
}
`}}var z=1024,B=1200,V=3600,H=16777216,oe=`image-geometry-estimate`,U=4294967295,se=14,ce=[`points_head`,`normal_head`,`mask_head`],le={embeddingWidth:2048,blockCount:48,feedForwardWidth:8192,positionGridSize:128,scaleHiddenWidth:2048,decoderWidth:1024},W=Object.freeze({embeddingWidth:384,headCount:6,blockCount:12,feedForwardWidth:1536,positionGridSize:37,featureBlocks:Object.freeze([5,11]),decoderWidths:Object.freeze([384,256,128,64,32]),scaleHiddenWidth:384});function G(e,t){c(e,t!==null,`model must supply encoder, decoder and scale dimensions`);let n=d(t,[`embeddingWidth`,`headCount`,`blockCount`,`feedForwardWidth`,`positionGridSize`,`scaleHiddenWidth`,`featureBlocks`,`decoderWidths`]),r=le,{embeddingWidth:a,headCount:o,blockCount:s,feedForwardWidth:l,positionGridSize:u,scaleHiddenWidth:f}=n;i(e,`model.embeddingWidth`,a,1,r.embeddingWidth),i(e,`model.headCount`,o,1,a),c(e,a%o===0,`model.headCount must divide model.embeddingWidth`),i(e,`model.blockCount`,s,2,r.blockCount),i(e,`model.feedForwardWidth`,l,1,r.feedForwardWidth),i(e,`model.positionGridSize`,u,1,r.positionGridSize),i(e,`model.scaleHiddenWidth`,f,1,r.scaleHiddenWidth),c(e,Array.isArray(n.featureBlocks)&&n.featureBlocks.length===2,`model.featureBlocks must contain two block indices`);let[p,m]=n.featureBlocks;i(e,`model.featureBlocks[0]`,p,0,s-2),i(e,`model.featureBlocks[1]`,m,p+1,s-1),c(e,Array.isArray(n.decoderWidths)&&n.decoderWidths.length===5,`model.decoderWidths must contain five positive widths`);let[h,ee,g,_,v]=n.decoderWidths,y=[h,ee,g,_,v];for(let[t,n]of y.entries())i(e,`model.decoderWidths[${t}]`,n,1,r.decoderWidth);return{...n,featureBlocks:[p,m],decoderWidths:y}}function ue(e){let{embeddingWidth:t,blockCount:n,feedForwardWidth:r,positionGridSize:i,decoderWidths:a,scaleHiddenWidth:o}=e,s=`encoder.backbone`,c={"encoder.image_mean":[1,3,1,1],"encoder.image_std":[1,3,1,1],[`${s}.cls_token`]:[1,1,t],[`${s}.mask_token`]:[1,t],[`${s}.pos_embed`]:[1,1+i**2,t]},l=(e,t,n)=>{c[`${e}.weight`]=t,c[`${e}.bias`]=[n]},u=(e,t,n)=>l(e,[t,n],n),d=(e,t,n,r)=>l(e,[n,t,r,r],n);u(`${s}.patch_embed.proj`,3*se**2,t),l(`${s}.norm`,[t],t);for(let e=0;e<n;e++){let n=`${s}.blocks.${e}`;l(`${n}.norm1`,[t],t),l(`${n}.norm2`,[t],t),c[`${n}.ls1.gamma`]=[t],c[`${n}.ls2.gamma`]=[t],u(`${n}.attn.qkv`,t,3*t),u(`${n}.attn.proj`,t,t),u(`${n}.mlp.fc1`,t,r),u(`${n}.mlp.fc2`,r,t)}u(`encoder.output_projections.0`,t,a[0]),u(`encoder.output_projections.1`,t,a[0]),u(`scale_head.0`,t,o),u(`scale_head.2`,o,o),u(`scale_head.4`,o,1);for(let e of[`neck`,...ce]){for(let[t,n]of a.entries()){let r=e===`neck`?t===0?a[0]+2:2:n;if(d(`${e}.input_blocks.${t}`,r,n,1),t>=1&&t<=3){let r=`${e}.res_blocks.${t}.0.layers`;d(`${r}.2`,n,n,3),d(`${r}.5`,n,n,3)}if(t<3){let r=a[t+1];l(`${e}.resamplers.${t}.0`,[n,r,2,2],r),d(`${e}.resamplers.${t}.1`,r,r,3)}t===3&&d(`${e}.resamplers.3.1`,n,a[4],3)}e!==`neck`&&d(`${e}.output_blocks.4`,a[4],e===`mask_head`?1:3,1)}return c}function de(e){return e.reduce((e,t)=>e*t,1)}function K(e=W,t=H){let n=oe;i(n,`maximumShardBytes`,t,256,U*4);let r=ue(G(n,e)),a={},o=[],s=0;for(let e of Object.keys(r).sort()){let c=r[e],l=de(c)*4;i(n,`weights.layout.tensors.${e} byteLength`,l,1,t);let u=Math.ceil(s/256)*256;u+l>t&&(o.push(s/4),u=0),a[e]={buffer:o.length,offset:u/4,shape:c},s=u+l}return o.push(s/4),{tensors:a,bufferLengths:o}}function fe(e,n,r){let{id:i,device:a,steps:o,views:s,buffers:u,layout:d,activations:f}=n;c(i,e.device===a,`device must match the target graph device`),p(e,i,s),t(i,e,u);let m=new Map(f.map(t=>[t,l(e,`${i}-${t.name}-buffer`,t.format,t.length)])),h=new Map,ee=s,g=t=>{if(typeof t!=`string`)return m.get(t);let n=ee[t]??h.get(t);if(n)return n;let{buffer:r,offset:i,length:a}=d.tensors[t],o=u[r],s=e.createDataView(o.buffer,{format:`float32`,byteOffset:o.byteOffset+i*4,length:a});return h.set(t,s),s},_=[];for(let t of o){let n=`${i}-${t.name}`;if(`matrix`in t){let{source:r,weights:i,destination:a,rows:o,inner:s,columns:c}=t.matrix;_.push(...new E({id:n,left:g(r),right:g(i),output:g(a),m:o,k:s,n:c}).getCommandNodes(e));continue}let{cooperative:a,workgroupSize:o=64,...s}=t.kernel;_.push(O(e,{id:n,operation:`GPUImageGeometryEstimate`,...s,workgroupSize:o,guardIndex:!a,bindings:t.bindings.map(({name:e,storage:t,access:n})=>D(e,g(t),n))})),r&&t.capture&&_.push(...r(t.name,g(t.capture)))}return _}var pe=[`red`,`green`,`blue`];function me(e){return`matrix`in e?[e.matrix.source,e.matrix.weights,e.matrix.destination]:e.bindings.map(e=>e.storage)}function he(e){let{width:t,height:n,patchWidth:r,patchHeight:i,model:a,masks:o,maximumIterations:s}=e,{embeddingWidth:c,decoderWidths:l,headCount:u,blockCount:d,feedForwardWidth:f,positionGridSize:p,featureBlocks:m,scaleHiddenWidth:h}=a,x=[],S=`encoder.backbone`,w=se,E=3*w**2,D=r*i,O=D+1,A=t*n,j=r*w,M=i*w,N=`vec2f(${t}.0, ${n}.0) / length(vec2f(${t}.0, ${n}.0))`,P=(e,t,n=`float32`)=>({name:e,length:t,format:n}),F=(e,t,n)=>({width:t.width,height:t.height,channels:n,data:P(e,t.width*t.height*n)}),I=(e,t)=>({name:e,storage:t}),L=(e,t)=>({name:e,storage:t,access:`read_write`}),R=(e,t)=>({name:e,storage:t,access:`atomic`}),z=(e,t,n,r)=>{x.push({name:e,kernel:t,bindings:n,capture:r})},B=(e,t,n,r,i=!1)=>z(e.name,{invocationCount:e.length,body:n,declarations:r},[...t,L(`destination`,e)],i?e:void 0),V=(e,t,n,r,i,a,o={})=>{let s=P(`${e}-product`,r*a),c=P(e,s.length);x.push({name:s.name,matrix:{source:n,weights:`${t}.weight`,destination:s,rows:r,inner:i,columns:a}});let l=[I(`source`,s),I(`bias`,`${t}.bias`)],u=`value`;return o.activation===`gelu`&&(u=`gelu(value)`),o.activation===`relu`&&(u=`select(value, 0.0, value < 0.0)`),o.residual&&o.gain&&(l.push(I(`residual`,o.residual),I(`gain`,o.gain)),u=`residual[residualOffset + index] + gain[gainOffset + channel] * value`),B(c,l,`
let channel = index % ${a}u;
let value = source[sourceOffset + index] + bias[biasOffset + channel];
destination[destinationOffset + index] = ${u};`,o.activation===`gelu`?_:void 0,o.capture),c},H=(e,t,n,r,i=0)=>{let a=P(e,r*c);return z(e,{invocationCount:r,body:g(c,i)},[I(`source`,n),I(`gain`,`${t}.weight`),I(`shift`,`${t}.bias`),L(`destination`,a)],a),a},oe=(e,t,n,r=!1)=>{let i=P(e,t.length);return B(i,[I(`source`,t),I(`skip`,n)],`
destination[destinationOffset + index] = source[sourceOffset + index] + skip[skipOffset + index];`,void 0,r),i},U=P(`flags`,1,`uint32`),le=P(`output-flags`,1,`uint32`);z(`reset`,{invocationCount:1,body:`imageFlags[imageFlagsOffset] = 0u; outputFlags[outputFlagsOffset] = 0u;`},[L(`imageFlags`,U),L(`outputFlags`,le)]);let W=P(`rgb`,A*3);B(W,[...pe.map(e=>I(e,e)),...pe.flatMap((e,t)=>o[t]?[I(`${e}Mask`,`${e}Mask`)]:[]),R(`flags`,U)],`
let pixel = index / 3u;
var value = 0.0;
var present = true;
switch index % 3u {
  ${pe.map((e,t)=>`case ${t}u: {
    value = ${e}[${e}Offset + pixel];
    ${o[t]?`present = ${e}Mask[${e}MaskOffset + pixel] != 0u;`:``}
  }`).join(`
`)}
  default: {}
}
let valid = present && finite(value) && value >= 0.0 && value <= 1.0;
if (!valid) { atomicOr(&flags[flagsOffset], 1u); }
destination[destinationOffset + index] = select(0.0, value, valid);`,k);let G=W;t!==j&&(G=P(`horizontal-image-resize`,j*n*3),B(G,[I(`source`,W)],`
let column = (index / 3u) % ${j}u;
let row = index / ${j*3}u;
let center = sourceCenter(column, ${t}u, ${j}u);
let radius = triangleRadius(${t}u, ${j}u);
let range = triangleRange(center, radius, ${t}u);
var total = 0.0;
var value = 0.0;
for (var sample = range.x; sample <= range.y; sample++) {
  let weight = triangleWeight(sample, center, radius);
  value += weight * source[sourceOffset + (row * ${t}u + u32(sample)) * 3u + index % 3u];
  total += weight;
}
destination[destinationOffset + index] = value / total;`,y));let ue=P(`patches`,D*E);B(ue,[I(`source`,G),I(`means`,`encoder.image_mean`),I(`deviations`,`encoder.image_std`)],`
let patchIndex = index / ${E}u;
let component = index % ${E}u;
let channel = component / ${w**2}u;
let x = patchIndex % ${r}u * ${w}u + component % ${w}u;
let y = patchIndex / ${r}u * ${w}u + component / ${w}u % ${w}u;
${n===M?`let value = source[sourceOffset + (y * ${j}u + x) * 3u + channel];`:`
let center = sourceCenter(y, ${n}u, ${M}u);
let radius = triangleRadius(${n}u, ${M}u);
let range = triangleRange(center, radius, ${n}u);
var total = 0.0;
var sum = 0.0;
for (var sample = range.x; sample <= range.y; sample++) {
  let weight = triangleWeight(sample, center, radius);
  sum += weight * source[sourceOffset + (u32(sample) * ${j}u + x) * 3u + channel];
  total += weight;
}
let value = sum / total;`}
destination[destinationOffset + index] = (value - means[meansOffset + channel]) / deviations[deviationsOffset + channel];`,n===M?void 0:y,!0);let de=V(`patch-embedding`,`${S}.patch_embed.proj`,ue,D,E,c,{capture:!0}),K=P(`positioned-tokens`,O*c),fe=r===p&&i===p;B(K,[I(`embedded`,de),I(`classToken`,`${S}.cls_token`),I(`source`,`${S}.pos_embed`)],`
let token = index / ${c}u;
let channel = index % ${c}u;
var value = classToken[classTokenOffset + channel] + source[sourceOffset + channel];
if (token != 0u) {
  let patchIndex = token - 1u;
  ${fe?`let position = source[sourceOffset + index];`:`
  let coordinate = (vec2f(f32(patchIndex % ${r}u), f32(patchIndex / ${r}u)) + vec2f(0.5)) *
      ${p}.0 / vec2f(${r+.1}, ${i+.1}) - vec2f(0.5);
  let position = sampleBicubic(coordinate, vec2u(${p}u), ${c}u,
    channel, sourceOffset + ${c}u);`}
  value = embedded[embeddedOffset + patchIndex * ${c}u + channel] + position;
}
destination[destinationOffset + index] = value;`,fe?void 0:v,!0);let me=[],he=K;for(let e=0;e<=m[1]&&e<d;e++){let t=`block-${e}`,n=`${S}.blocks.${e}`,r=H(`${t}-norm1`,`${n}.norm1`,K,O),i=V(`${t}-qkv`,`${n}.attn.qkv`,r,O,c,3*c,{capture:!0}),a=P(`${t}-attention`,O*c);z(a.name,{...ee(O,c,u),invocationCount:O*u*64,workgroupSize:64,cooperative:!0},[I(`projections`,i),L(`destination`,a)],a);let o=V(`${t}-attention-residual`,`${n}.attn.proj`,a,O,c,c,{residual:K,gain:`${n}.ls1.gamma`}),s=H(`${t}-norm2`,`${n}.norm2`,o,O),d=V(`${t}-gelu`,`${n}.mlp.fc1`,s,O,c,f,{activation:`gelu`});K=V(`${t}-output`,`${n}.mlp.fc2`,d,O,f,c,{residual:o,gain:`${n}.ls2.gamma`,capture:!0});let p=m.indexOf(e);if(p!==-1){let e=H(`tap-${p}`,`${S}.norm`,K,D,1);me.push(V(`feature-${p}`,`encoder.output_projections.${p}`,e,D,c,l[0],{capture:!0})),he=K}}let q=V(`scale-logit`,`scale_head.4`,V(`scale-hidden-1`,`scale_head.2`,V(`scale-hidden-0`,`scale_head.0`,H(`class-normalization`,`${S}.norm`,he,1),1,c,h,{activation:`relu`}),1,h,h,{activation:`relu`}),1,h,1,{capture:!0}),J=(e,t,n,r,i,a={})=>{let o=a.resize?2:1,s=F(e,{width:n.width*o,height:n.height*o},r);return z(e,re(n,s,i,!!a.resize,!!a.rectify),[I(`source`,n.data),I(`weights`,`${t}.weight`),I(`bias`,`${t}.bias`),L(`destination`,s.data)],a.capture?s.data:void 0),s},ge=(e,t,n,r)=>{let i=F(e,{width:n.width*2,height:n.height*2},r);return B(i.data,[I(`source`,n.data),I(`weights`,`${t}.weight`),I(`bias`,`${t}.bias`)],b(n,r)),i},Y=l.map((e,t)=>({width:r*2**t,height:i*2**t,channels:e})).map((e,t)=>{let n=t===0?l[0]:0,r=F(`neck-input-${t}`,e,n+2),i=t===0?[I(`first`,me[0]),I(`second`,me[1])]:[];return B(r.data,i,`
let channel = index % ${r.channels}u;
let pixel = index / ${r.channels}u;
var value = 0.0;
${t===0?`if (channel < ${n}u) {
  let featureIndex = pixel * ${n}u + channel;
  value = first[firstOffset + featureIndex] + second[secondOffset + featureIndex];
} else `:``}
{
  let uv = viewPlane(pixel, vec2u(${e.width}u, ${e.height}u), ${N});
  value = uv[channel - ${n}u];
}
destination[destinationOffset + index] = value;`,C,t===0),r}),_e=(e,t)=>{let n,r=[];for(let[i,a]of t.entries()){let t=l[i],o=`${e}-level-${i}`,s=J(`${o}-project`,`${e}.input_blocks.${i}`,a,t,1);if(n&&(s={...s,data:oe(`${o}-fuse`,s.data,n.data)}),i>=1&&i<=3){let n=`${e}.res_blocks.${i}.0.layers`,r=J(`${o}-residual-0`,`${n}.2`,s,t,3,{rectify:!0}),a=J(`${o}-residual-1`,`${n}.5`,r,t,3,{rectify:!0});s={...s,data:oe(`${o}-output`,s.data,a.data,!0)}}if(r.push(s),i<4){let t=l[i+1],r=`${e}.resamplers.${i}`,a=i<3?ge(`${o}-transpose`,`${r}.0`,s,t):s;n=J(`${o}-upsample`,`${r}.1`,a,t,3,{resize:i===3})}}return r},ve=_e(`neck`,Y),[ye,be,xe]=ce.map(e=>{let r=_e(e,ve)[4],i=e===`mask_head`?1:3,a=J(`${e}-logits`,`${e}.output_blocks.4`,r,i,1,{capture:!0}),o=F(`${e}-resized`,{width:t,height:n},i);return B(o.data,[I(`source`,a.data)],`
let pixel = index / ${i}u;
let coordinate = (vec2f(f32(pixel % ${t}u), f32(pixel / ${t}u)) + vec2f(0.5)) *
  vec2f(${a.width}.0, ${a.height}.0) / vec2f(${t}.0, ${n}.0) - vec2f(0.5);
destination[destinationOffset + index] = sampleLinear(coordinate, vec2u(${a.width}u, ${a.height}u),
  ${i}u, index % ${i}u);`,ie,!0),o}),X=F(`affine-points`,{width:t,height:n},4);z(X.data.name,{invocationCount:A,body:T()},[I(`source`,ye.data),I(`maskLogits`,xe.data),L(`destination`,X.data)],X.data);let Z=P(`camera-fit`,7);z(Z.name,ae(t,n,s),[I(`points`,X.data),I(`imageFlags`,U),L(`destination`,Z)],Z);let Q=P(`availability`,A,`uint32`);return z(`publish-points`,ne(t,n),[I(`points`,X.data),I(`normalLogits`,be.data),I(`camera`,Z),I(`scale`,q),I(`imageFlags`,U),L(`pointMap`,`pointMap`),L(`depth`,`depth`),L(`availability`,Q)]),z(`publish-normals`,te(A),[I(`source`,be.data),I(`availability`,Q),L(`normals`,`normals`),L(`validity`,`validity`),R(`flags`,le)]),z(`publish-camera`,{invocationCount:1,declarations:k,body:`
let valid = camera[cameraOffset + 2u] == 1.0 && imageFlags[imageFlagsOffset] == 0u;
let focal = select(1.0, camera[cameraOffset], valid);
let angles = 2.0 * atan2(${N}, vec2f(focal)) * 57.29577951308232;
fov[fovOffset] = select(missing(), angles.x, valid);
fov[fovOffset + 1u] = select(missing(), angles.y, valid);
let settled = valid && camera[cameraOffset + 3u] == 0.0 && camera[cameraOffset + 4u] == 0.0;
complete[completeOffset] = u32(settled && flags[flagsOffset] == 1u);
converged[convergedOffset] = u32(settled);
approximation[approximationOffset] = u32(valid);
iterationLimitReached[iterationLimitReachedOffset] = u32(valid && camera[cameraOffset + 3u] != 0.0);`},[I(`camera`,Z),I(`flags`,le),I(`imageFlags`,U),L(`fov`,`fieldOfView`),L(`complete`,`complete`),L(`approximation`,`approximation`),L(`converged`,`converged`),L(`iterationLimitReached`,`iterationLimitReached`)]),z(`publish-camera-diagnostics`,{invocationCount:1,body:`
cameraBoundary[cameraBoundaryOffset] = u32(camera[cameraOffset + 4u] != 0.0);
iterationCount[iterationCountOffset] = u32(camera[cameraOffset + 5u]);`},[I(`camera`,Z),L(`cameraBoundary`,`cameraBoundary`),L(`iterationCount`,`iterationCount`)]),{steps:x,tokenCount:O}}var q=16,J=q**2,ge=4096,Y=[`complete`,`approximation`,`converged`,`iterationLimitReached`,`iterationCount`],_e=class{id;estimatedCommandNodeCount;weightByteLength;peakActivationByteLength;largestStorageBindingByteLength;plan;commandNodes=new WeakMap;constructor(e){this.plan=X(e);let{id:t,steps:n,weightByteLength:r,peakActivationByteLength:i,largestStorageBindingByteLength:a}=this.plan;this.id=t,this.estimatedCommandNodeCount=n.length,this.weightByteLength=r,this.peakActivationByteLength=i,this.largestStorageBindingByteLength=a}getCommandNodes(e){let t=this.commandNodes.get(e);if(t)return t;let n=Object.freeze(fe(e,this.plan));return this.commandNodes.set(e,n),n}};function ve(e){let t=Math.floor(e);return Math.max(1,e-t===.5?t+t%2:Math.round(e))}function ye(e){let{id:t=oe,device:n,grid:r,model:a=W,tokenBudget:o=B,maximumIterations:s=28}=d(e,[`id`,`device`,`grid`,`model`,`tokenBudget`,`maximumIterations`]);c(t,n?.type===`webgpu`,`device must support WebGPU compute`),c(t,!!r,`grid must supply width and height`);let{width:l,height:u}=d(r,[`width`,`height`]);i(t,`grid.width`,l,1,z),i(t,`grid.height`,u,1,z),i(t,`tokenBudget`,o,1,V),i(t,`maximumIterations`,s,0,64);let f=ve(Math.sqrt(l/u*o)),p=ve(Math.sqrt(u/l*o));return i(t,`tokenBudget rounded patch count`,f*p,1,ge),{id:t,device:n,width:l,height:u,patchWidth:f,patchHeight:p,tokenBudget:o,maximumIterations:s,model:G(t,a)}}function be(e,t){c(e,!!t,`output.status must supply complete, approximation, converged, iterationLimitReached and iterationCount`);for(let n of Object.keys(t))c(e,Y.some(e=>e===n),`output.status.${n} must be one of ${Y.join(`, `)}`);let n=d(t,Y);for(let t of Y)c(e,n[t]!==void 0&&n[t]!==null,`output.status.${t} must be supplied`);return n}function xe(e,t,n){c(e,t!=null,`weights.layout must supply bufferLengths and tensors`);let{bufferLengths:r,tensors:a}=d(t,[`bufferLengths`,`tensors`]);c(e,Array.isArray(r)&&r.length>0,`weights.layout.bufferLengths must contain at least one shard length`);let o=[...r];for(let[t,n]of o.entries())i(e,`weights.layout.bufferLengths[${t}]`,n,1,U);let s=ue(n);c(e,!!a&&Object.keys(a).length===Object.keys(s).length,`weights.layout.tensors must contain exactly ${Object.keys(s).length} checkpoint tensors`);let l={},u=o.map(()=>[]);for(let[t,n]of Object.entries(s)){let r=`weights.layout.tensors.${t}`,s=a[t];c(e,!!s,`${r} must be supplied`);let{buffer:f,offset:p,shape:m}=d(s,[`buffer`,`offset`,`shape`]);i(e,`${r}.buffer`,f,0,o.length-1),c(e,Array.isArray(m)&&m.length===n.length&&n.every((e,t)=>m[t]===e),`${r}.shape must equal [${n.join(`, `)}]`);let h=de(n);i(e,`${r}.offset`,p,0,o[f]-h),c(e,p*4%256==0,`${r}.offset must start at a 256-byte boundary`),l[t]={buffer:f,offset:p,length:h,shape:n},u[f].push({name:t,offset:p,length:h})}for(let[t,n]of u.entries()){c(e,n.length>0,`weights.layout.bufferLengths[${t}] must describe a used shard`),n.sort((e,t)=>e.offset-t.offset);let r=0;for(let{name:t,offset:i,length:a}of n)c(e,i>=r,`weights.layout.tensors.${t}.offset must follow the previous tensor range`),r=i+a}return{bufferLengths:o,tensors:l}}function X(t){let a=ye(t),{id:l,device:p,model:ee,width:g,height:_}=a,{image:v,weights:y,output:te}=d(t,[`image`,`weights`,`output`]),b=g*_,x={};c(l,Array.isArray(v)&&v.length===3,`image must supply three RGB buffer bands`);let ne=pe.map((e,t)=>{let n=v[t],r=`image[${t}]`;c(l,!!n,`${r} must supply a float32 buffer band`);let{format:i,storage:a,validity:o,scale:s,offset:u,noDataValue:f}=d(n,[`format`,`storage`,`validity`,`scale`,`offset`,`noDataValue`]);return c(l,i===`float32`&&a?.kind===`buffer`,`${r} must supply a float32 buffer band`),c(l,(s===void 0||s===1)&&(u===void 0||u===0)&&f===void 0,`${r} must have scale 1, offset 0 and encode no-data through validity`),x[e]=Z(l,`${r}.storage.values`,a.values,`float32`,b),o!==void 0&&(x[`${e}Mask`]=Z(l,`${r}.validity`,o,`uint32`,b)),o!==void 0});c(l,!!te,`output must supply pointMap, normals, depth, validity, fieldOfView, cameraBoundary and status`);let S=d(te,[`pointMap`,`normals`,`depth`,`validity`,`fieldOfView`,`cameraBoundary`,`status`]),C=be(l,S.status),w={pointMap:Z(l,`output.pointMap`,S.pointMap,`float32x3`,b),normals:Z(l,`output.normals`,S.normals,`float32x3`,b),depth:Z(l,`output.depth`,S.depth,`float32`,b),validity:Z(l,`output.validity`,S.validity,`uint32`,b),fieldOfView:Z(l,`output.fieldOfView`,S.fieldOfView,`float32x2`,1),cameraBoundary:Z(l,`output.cameraBoundary`,S.cameraBoundary,`uint32`,1),iterationCount:Z(l,`output.status.iterationCount`,C.iterationCount,`uint32`,1),complete:Z(l,`output.status.complete`,C.complete,`uint32`,1),approximation:Z(l,`output.status.approximation`,C.approximation,`uint32`,1),converged:Z(l,`output.status.converged`,C.converged,`uint32`,1),iterationLimitReached:Z(l,`output.status.iterationLimitReached`,C.iterationLimitReached,`uint32`,1)},{buffers:re,layout:ie}=y?d(y,[`buffers`,`layout`]):{};c(l,Array.isArray(re),`weights.buffers must supply an array of float32 shard views`);let T=xe(l,ie,ee);n(l,`weights.buffers`,re,T.bufferLengths.length);let E=T.bufferLengths.map((e,t)=>{let n=`weights.buffers[${t}]`,r=Z(l,n,re[t],`float32`,e);return c(l,u(r)===0,`${n}.byteOffset must be 256-byte aligned`),r}),D=Object.fromEntries(E.map((e,t)=>[`weights.buffers[${t}]`,e]));m(l,D,{strictAlignedBindings:!0}),m(l,w,{strictAlignedBindings:!0}),s(l,w,{...x,...D});let O={...x,...w},{limits:k}=p,A=(e,t,n)=>r(l,e,t,k[n],String(n)),j=0,M=(t,n)=>{i(l,`${t} addressable elements`,n/4,1,U),e(p,l,t,n,`reduce the input or model dimensions`),j=Math.max(j,n)};for(let[e,t]of Object.entries({...O,...D}))c(l,(t.buffer.usage&f.STORAGE)!==0,`${e} buffer usage must include Buffer.STORAGE`),A(`${e} buffer bytes`,t.buffer.byteLength,`maxBufferSize`),r(l,`${e} byte range end`,t.byteOffset+t.length*t.rowByteLength,t.buffer.byteLength,`buffer byteLength`);for(let[e,t]of Object.entries(O))M(e,u(t)*4+t.length*t.rowByteLength);for(let[e,t]of Object.entries(T.tensors))M(`weights.layout.tensors.${e}`,t.length*4);let N=E.reduce((e,t)=>e+t.length*4,0);r(l,`weights total shard bytes`,N,k.maxBufferSize*E.length,`shard count × maxBufferSize`);let{steps:F,tokenCount:I}=he({...a,masks:ne});o(l,F.length),A(`matrix tile invocations`,J,`maxComputeInvocationsPerWorkgroup`),A(`kernel workgroup size X`,64,`maxComputeWorkgroupSizeX`),A(`matrix workgroup size Y`,q,`maxComputeWorkgroupSizeY`),A(`matrix workgroup bytes`,2*J*4,`maxComputeWorkgroupStorageSize`),A(`convolution workgroup bytes`,512,`maxComputeWorkgroupStorageSize`),A(`camera workgroup bytes`,P,`maxComputeWorkgroupStorageSize`),A(`attention workgroup bytes`,h(I),`maxComputeWorkgroupStorageSize`);let L=new Map;for(let[e,t]of F.entries()){let n=`matrix`in t?Math.ceil(t.matrix.rows/q)*Math.ceil(t.matrix.columns/q)*J:t.kernel.invocationCount,a=`matrix`in t?J:t.kernel.workgroupSize??64;i(l,`${t.name} dispatch invocations`,n,1,U),r(l,`${t.name} dispatch workgroups`,Math.ceil(n/a),k.maxComputeWorkgroupsPerDimension**3,`maxComputeWorkgroupsPerDimension cubed`),A(`${t.name} storage bindings`,`matrix`in t?3:t.bindings.length,`maxStorageBuffersPerShaderStage`);for(let n of me(t)){if(typeof n==`string`)continue;let t=L.get(n);if(t){t.last=e;continue}let r=n.length*4;M(`${n.name} activation`,r),A(`${n.name} activation bytes`,r,`maxBufferSize`),L.set(n,{first:e,last:e})}}let R=new Float64Array(F.length+1);for(let[e,{first:t,last:n}]of L){let r=e.length*4;R[t]+=r,R[n+1]-=r}let ae=0,z=0;for(let e of R)ae+=e,z=Math.max(z,ae);return A(`peak logical activation bytes`,z,`maxBufferSize`),{id:l,device:p,steps:F,buffers:E,views:O,layout:T,activations:[...L.keys()],weightByteLength:N,peakActivationByteLength:z,largestStorageBindingByteLength:j}}function Z(e,t,r,i,o){return a(r,[i],`${e} ${t}`,e),n(e,t,r,o),r}var Q={width:43,height:19},Se={columns:Q.width,rows:Q.height},$=Q.width*Q.height,Ce={embeddingWidth:8,headCount:2,blockCount:2,feedForwardWidth:13,positionGridSize:3,featureBlocks:[0,1],decoderWidths:[6,5,4,3,4],scaleHiddenWidth:5};function we(e,t){let n=e.bufferLengths.map(e=>new Float32Array(e)),r=t=>{let{buffer:r,offset:i,shape:a}=e.tensors[t],o=a.reduce((e,t)=>e*t,1);return n[r].subarray(i,i+o)};for(let[n,{shape:i}]of Object.entries(e.tensors)){let e=r(n),a=/\.norm[12]?\.weight$/.test(n),o=n.endsWith(`.gamma`),s=n.endsWith(`.weight`)&&i.length>1,c=n.includes(`.resamplers.`)&&n.endsWith(`.0.weight`),l=i.length===2||c?i[0]:e.length/i[0],u=a?1:o?.625:0,d=s?.47/Math.sqrt(l):o?.375:.045;for(let n=0;n<e.length;n++)e[n]=u+(2*t()-1)*d}r(`encoder.image_mean`).set([.485,.456,.406]),r(`encoder.image_std`).set([.229,.224,.225]),r(`scale_head.4.bias`).set([.27]),r(`neck.input_blocks.4.weight`).set([1,0,0,1,.4,-.2,-.1,.3]),r(`neck.input_blocks.4.bias`).fill(0),r(`neck.resamplers.3.1.bias`).fill(0);for(let e of[`points_head`,`mask_head`]){let n=r(`${e}.input_blocks.4.weight`);for(let e=0;e<n.length;e++)n[e]=+(e%5==0)+(2*t()-1)*.01;r(`${e}.input_blocks.4.bias`).fill(0),r(`${e}.resamplers.3.1.bias`).fill(0)}return r(`points_head.output_blocks.4.weight`).set([1.1,0,.01,0,0,1.1,0,-.01,.4,-.22,.15,0]),r(`points_head.output_blocks.4.bias`).set([0,0,.05]),r(`mask_head.output_blocks.4.weight`).set([.6,.15,0,0]),r(`mask_head.output_blocks.4.bias`).set([.18]),n}var Te=A({parameters:N,rebuildOn:[`tokenBudget`,`maximumIterations`],caption:`Camera-space depth on synthetic RGB with illustrative weights.`,createInputs({random:e}){let t=K(Ce,24576);return{layout:t,buffers:we(t,e)}},build(e,{layout:t,buffers:n},r){let i=new Float32Array(4*$),a=(t,n,r,a,o)=>{let s=Float32Array.from({length:$},(e,t)=>{let s=t%Q.width,c=Math.floor(t/Q.width),l=(r*s+a*c+o)%79/78;return i[4*t+n]=l,i[4*t+3]=1,l});return{id:t,format:`float32`,storage:{kind:`buffer`,values:e.upload(t,`float32`,s).view}}},o=[a(`red`,0,17,7,5),a(`green`,1,9,19,2),a(`blue`,2,3,29,37)],s=n.map((t,n)=>e.upload(`weights-${n}`,`float32`,t).view),c=e.allocate(`depth`,`float32`,$),l=e.allocate(`field-of-view`,`float32x2`,1),u=t=>e.allocate(t,`uint32`,1);return e.graph.add(new _e({device:e.device,grid:Q,model:Ce,tokenBudget:r.tokenBudget,maximumIterations:r.maximumIterations,image:o,weights:{layout:t,buffers:s},output:{pointMap:e.allocate(`points`,`float32x3`,$).view,depth:c.view,normals:e.allocate(`normals`,`float32x3`,$).view,validity:e.allocate(`validity`,`uint32`,$).view,fieldOfView:l.view,cameraBoundary:u(`camera-boundary`).view,status:{complete:u(`complete`).view,approximation:u(`approximation`).view,converged:u(`converged`).view,iterationCount:u(`iteration-count`).view,iterationLimitReached:u(`iteration-limit`).view}}})),{outputs:{depth:c,fieldOfView:l,colors:e.upload(`rgb`,`float32x4`,i)}}},interaction:{kind:`probe`,hint:`probe pixel depth`,rest:[.5,.5],resolve(e,{world:t,outputs:n,peek:r}){let{index:i}=j(Se,t,e.x,e.y),a=r(n.depth)?.[i],o=r(n.fieldOfView)?.[0],s=`Depth and camera field of view`;return a!==void 0&&(s=Number.isFinite(a)?`Depth ${a.toFixed(2)}`:`Masked or unavailable depth`),o!==void 0&&Number.isFinite(o)&&(s+=` · HFOV ${o.toFixed(1)}°`),{glyphs:[M(Se,t,i)],readout:s}}},draw:({outputs:e})=>[{layer:`image`,context:!0,colors:e.colors,...Se},{layer:`raster`,values:e.depth,...Se,ramp:`sequential`,range:[1,2.5],bands:12,smoothing:!0}]});export{Te as default};