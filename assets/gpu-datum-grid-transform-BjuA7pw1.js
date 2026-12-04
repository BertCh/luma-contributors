import{o as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{i as n,t as r}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{g as i,m as a,n as o,y as s}from"./construction-snapshot-DoJVhTks.js";import{s as c,u as l,w as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as d}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{N as f,O as p,_ as m,j as h,u as g,v as _,w as v,x as y}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as b,i as x,n as S,o as C,r as w}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as T,t as E}from"./graph-chunk-groups-Dy8Uitqd.js";var D=256,O=16777216,k=1431655701,A=1024,j={success:0,invalid:1,noCoverage:2,nodata:4,inverseExhausted:8},M=5e-9,N=[`id`,`positions`,`positionsLow`,`samples`,`mask`,`grids`,`epochParameters`,`operation`,`direction`,`sourceVerticalReference`,`targetVerticalReference`,`heightUnitMeters`,`maximumIterations`,`tolerance`,`output`],P=[`positions`,`positionsLow`,`status`];function F(e,n,r){return t(e,Array.isArray(r)&&r.length===2&&Object.hasOwn(r,0)&&Object.hasOwn(r,1),`${n} must have length 2 with both components present`),Object.freeze([r[0],r[1]])}function I(e,n,r){for(let[t,i]of r.origin.entries())y(e,`${n}.origin[${t}]`,i);for(let[i,a]of r.spacing.entries())y(e,`${n}.spacing[${i}]`,a),t(e,Math.fround(a)!==0,`${n}.spacing[${i}] must be nonzero in float32`)}function L(e,t){let n=t===0?e.width:e.height;return e.origin[t]+(n-1)*e.spacing[t]}function R(e,t,n){for(let r of[0,1])y(e,`${t} extent endpoint[${r}]`,L(n,r))}function z(e){return`vec2f(${Array.from(u(e),l).join(`, `)})`}var B=`${d}
fn datumSplitDifference(first: vec2f, second: vec2f) -> f32 {
  let highDifference = first.x - second.x;
  let lowDifference = first.y - second.y;
  let rounded = highDifference + lowDifference;
  // The final addition is exact when the two differences nearly cancel. The separate
  // subtractions can still lose bits, including a low-word bit at adjacent high words.
  if (abs(rounded) <= 0.5 * max(abs(highDifference), abs(lowDifference))) {
    let highError = getAdditionRoundingError(first.x, -second.x, highDifference);
    let lowError = getAdditionRoundingError(first.y, -second.y, lowDifference);
    return fma(1.0, rounded, highError + lowError);
  }
  return rounded;
}`,V=`
fn datumEpochWordBits(words: vec2f) -> vec2u {
  let bits = bitcast<vec2u>(words);
  // Treat both signs of zero as the same encoded word. Compare other words bit for bit.
  return select(bits, vec2u(0u), (bits & vec2u(0x7fffffffu)) == vec2u(0u));
}`;function H(e){return`let targetEpochWords = vec2f(epochParameters[epochParametersOffset], epochParameters[epochParametersOffset + 1u]);
    if (!datumFinite(targetEpochWords.x) || !datumFinite(targetEpochWords.y)) {
      return GridSample(vec3f(0.0), ${j.invalid}u);
    }
    let referenceEpochWords = ${z(e)};
    let sameEpoch = all(datumEpochWordBits(targetEpochWords) == datumEpochWordBits(referenceEpochWords));
    let elapsedYears = datumSplitDifference(targetEpochWords, referenceEpochWords);
    if (!datumFinite(elapsedYears)) {
      return GridSample(vec3f(0.0), ${j.invalid}u);
    }`}function U(e){return`
    if (!sameEpoch) {
      let rateCorners = localCorners + vec4u(${e}u);
      for (var rateCornerIndex = 0u; rateCornerIndex < 4u; rateCornerIndex++) {
        let rateRow = rateCorners[rateCornerIndex];
        let rate = loadDatumSample(rateRow);
        if (validity[validityOffset + rateRow] == 0u || !datumFinite(rate.x) || !datumFinite(rate.y) || !datumFinite(rate.z)) {
          return GridSample(vec3f(0.0), ${j.nodata}u);
        }
      }
      let rate = mix(mix(loadDatumSample(rateCorners.x), loadDatumSample(rateCorners.y), fraction.x), mix(loadDatumSample(rateCorners.z), loadDatumSample(rateCorners.w), fraction.x), fraction.y);
      shift = fma(rate, vec3f(elapsedYears), shift);
      if (!datumFinite(shift.x) || !datumFinite(shift.y) || !datumFinite(shift.z)) {
        return GridSample(vec3f(0.0), ${j.invalid}u);
      }
    }
  `}function W(e){let t=(t,n)=>{let r=e.origin[t],i=L(e,t),a=`vec2f(position.${n}, low.${n})`;return`datumSplitDifference(${a}, ${z(Math.min(r,i))}) >= 0.0 &&
      datumSplitDifference(${a}, ${z(Math.max(r,i))}) <= 0.0`};return`${t(0,`x`)} &&
      ${t(1,`y`)}`}function G(e){let t=`mix(mix(loadDatumSample(corners.x), loadDatumSample(corners.y), fraction.x), mix(loadDatumSample(corners.z), loadDatumSample(corners.w), fraction.x), fraction.y)`,n=e.velocity?`${H(e.velocity.referenceEpoch)}\n    `:``,r=e.velocity?`let corner = row * ${e.width}u + column;
    let localCorners = vec4u(corner, corner + 1u, corner + ${e.width}u, corner + ${e.width+1}u);
    let corners = localCorners + vec4u(${e.sampleOffset}u);`:`let corner = ${e.sampleOffset}u + row * ${e.width}u + column;
    let corners = vec4u(corner, corner + 1u, corner + ${e.width}u, corner + ${e.width+1}u);`,i=e.velocity?`var shift = ${t};${U(e.velocity.sampleOffset)}return GridSample(shift, 0u);`:`return GridSample(${t}, 0u);`,a=e.resident===!1?`return GridSample(vec3f(0.0), 16u);`:`${n}let coordinate = clamp(rawCoordinate, vec2f(0.0), vec2f(${e.width-1}, ${e.height-1}));
    let column = min(u32(coordinate.x), ${e.width-2}u);
    let row = min(u32(coordinate.y), ${e.height-2}u);
    ${r}
    for (var slot = 0u; slot < 4u; slot++) {
      let shift = loadDatumSample(corners[slot]);
      if (validity[validityOffset + corners[slot]] == 0u || !datumFinite(shift.x) || !datumFinite(shift.y) || !datumFinite(shift.z)) { return GridSample(vec3f(0.0), ${j.nodata}u); }
    }
    let fraction = coordinate - vec2f(f32(column), f32(row));
    ${i}`,o=`
  let highDifference = fma(position, vec2f(1.0), -vec2f(${e.origin.map(e=>l(e)).join(`,`)}));
  let lowDifference = fma(low, vec2f(1.0), -vec2f(${e.origin.map(e=>l(e-Math.fround(e))).join(`,`)}));
  if (!datumFinite(lowDifference.x) || !datumFinite(lowDifference.y) || !datumFinite(highDifference.x) || !datumFinite(highDifference.y)) { return GridSample(vec3f(0.0), ${j.invalid}u); }
  let rawCoordinate = (highDifference + lowDifference) / vec2f(${e.spacing.map(l).join(`,`)});`;return e.resident===void 0?`{${o}
  // A tiny grid-coordinate margin absorbs f32 quotient error at closed outer boundaries.
  if (all(rawCoordinate >= vec2f(-1e-5)) && all(rawCoordinate <= vec2f(${e.width-1}, ${e.height-1}) + vec2f(1e-5))) {
    ${a}
  }
}`:`{
  if (${W(e)}) {
    ${e.resident?o:``}
    ${a}
  }
}`}var K=class{id;estimatedCommandNodeCount;chunkPlan;mask;props;constructor(e){let n=o(e,N);this.id=n.id??`datum-grid-transform`,t(this.id,n.operation===`horizontal`||n.operation===`vertical`||n.operation===`combined`,`operation received ${String(n.operation)}; accepted values are horizontal, vertical, combined`),t(this.id,n.direction===void 0||n.direction===`forward`||n.direction===`inverse`,`direction received ${String(n.direction)}; accepted values are forward, inverse`);let r=Object.freeze({...n,output:o(n.output,P),grids:Object.freeze(n.grids.map((e,n)=>{let r=o(e,[`width`,`height`,`sampleOffset`,`origin`,`spacing`,`velocity`,`resident`]);return t(this.id,r.velocity===void 0||r.velocity!==null&&typeof r.velocity==`object`,`grids[${n}].velocity must be a velocity descriptor when given`),Object.freeze({...r,origin:F(this.id,`grids[${n}].origin`,r.origin),spacing:F(this.id,`grids[${n}].spacing`,r.spacing),...r.velocity===void 0?{}:{velocity:o(r.velocity,[`sampleOffset`,`referenceEpoch`])}})}))});this.props=r;let{mask:i}=r;t(this.id,i!==void 0,`mask must be given`),this.mask=i,t(this.id,!!r.positionsLow==!!r.output.positionsLow,`positionsLow and output.positionsLow must be given together`),r.positionsLow&&(f(this.id,`positionsLow`,r.positionsLow,r.positions.length),f(this.id,`output.positionsLow`,r.output.positionsLow,r.positions.length)),h(r.samples,[`float32x3`],`${this.id} samples`),h(this.mask,[`uint32`],`${this.id} mask`),t(this.id,!!r.epochParameters===r.grids.some(e=>e.velocity!==void 0),`epochParameters must be given exactly when grids contain velocity planes`),r.epochParameters&&(h(r.epochParameters,[`float32`],`${this.id} epochParameters`),m(this.id,`epochParameters.length`,r.epochParameters.length,2,2));for(let[e,t,n]of[[`positions`,r.positions,`float32x3`],[`positionsLow`,r.positionsLow,`float32x3`],[`output.positions`,r.output.positions,`float32x3`],[`output.positionsLow`,r.output.positionsLow,`float32x3`],[`output.status`,r.output.status,`uint32`]])for(let r of t?g(t):[])s(r,[n],`${this.id} ${e}`);f(this.id,`output.positions`,r.output.positions,r.positions.length),f(this.id,`output.status`,r.output.status,r.positions.length),f(this.id,`mask`,this.mask,r.samples.length),m(this.id,`samples.length`,r.samples.length,0,k);for(let[e,n]of r.grids.entries()){let i=`grids[${e}]`;m(this.id,`${i}.width`,n.width,2),m(this.id,`${i}.height`,n.height,2),t(this.id,n.resident===void 0||typeof n.resident==`boolean`,`${i}.resident must be a boolean when given`),n.resident!==!1&&(m(this.id,`${i}.sampleOffset`,n.sampleOffset,0),p(this.id,`${i} sampleOffset + width * height`,n.sampleOffset+n.width*n.height,r.samples.length)),I(this.id,i,n),n.resident!==void 0&&R(this.id,i,n),n.velocity&&(y(this.id,`${i}.velocity.referenceEpoch`,n.velocity.referenceEpoch),n.resident!==!1&&(m(this.id,`${i}.velocity.sampleOffset`,n.velocity.sampleOffset,0),p(this.id,`${i} velocity.sampleOffset + width * height`,n.velocity.sampleOffset+n.width*n.height,r.samples.length)))}y(this.id,`heightUnitMeters`,r.heightUnitMeters??1),t(this.id,Math.fround(r.heightUnitMeters??1)>0,`heightUnitMeters must be positive in float32`),y(this.id,`tolerance`,r.tolerance??M),t(this.id,Math.fround(r.tolerance??M)>0,`tolerance must be positive in float32`),m(this.id,`maximumIterations`,r.maximumIterations??16,1,A),r.operation!==`horizontal`&&t(this.id,!!r.sourceVerticalReference&&!!r.targetVerticalReference,`${r.operation} operation requires sourceVerticalReference and targetVerticalReference`),this.chunkPlan=w(this.id,{positions:r.positions,positionsLow:r.positionsLow,"output.positions":r.output.positions,"output.positionsLow":r.output.positionsLow,"output.status":r.output.status}),x(this.id,r.output),this.estimatedCommandNodeCount=1+this.chunkPlan.nonemptyChunkCount,_(this.id,this.estimatedCommandNodeCount),v(this.id,Object.values(r.output),[r.positions,...r.positionsLow?[r.positionsLow]:[],r.samples,this.mask,...r.epochParameters?[r.epochParameters]:[]])}getCommandNodes(t){let{props:o,id:s}=this;if(C(t,s,this.chunkPlan),b(t,s,{samples:o.samples,mask:this.mask,epochParameters:o.epochParameters}),this.chunkPlan.nonemptyChunkCount===0)return[];let u=[o.positions,o.positionsLow,...Object.values(o.output)].some(e=>e&&!(`buffer`in e)),d=o.operation!==`vertical`,f=o.operation!==`horizontal`,p=o.direction===`inverse`,m={id:s,operation:`GPUDatumGridTransform`,variant:`${o.operation}-${o.direction??`forward`}${o.epochParameters?`-epoch`:``}`,invocationCount:o.positions.length,bindings:[{name:`positions`,view:g(o.positions)[0],type:`f32`,access:`read`},...o.positionsLow?[{name:`positionsLow`,view:g(o.positionsLow)[0],type:`f32`,access:`read`},{name:`outputLow`,view:g(o.output.positionsLow)[0],type:`f32`,access:`read_write`}]:[],{name:`samples`,view:o.samples,type:`f32`,access:`read`},{name:`validity`,view:this.mask,type:`u32`,access:`read`},...o.epochParameters?[{name:`epochParameters`,view:o.epochParameters,type:`f32`,access:`read`}]:[],{name:`output`,view:g(o.output.positions)[0],type:`f32`,access:`read_write`},{name:`status`,view:g(o.output.status)[0],type:`u32`,access:`read_write`}],declarations:`struct GridSample { shift: vec3f, status: u32 }
fn datumFinite(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }
// Compare the residual against the latitude limits before adding it to the high word.
// Summing first rounds sub-ulp excursions beyond either pole back onto the valid boundary.
fn datumLatitudeValid(high: f32, low: f32) -> bool { return low <= 90.0 - high && low >= -90.0 - high; }
// Residual limit of the inverse: the tolerance, but never less than four f32 spacings of the
// terms the residual is formed from (4 * 2^-23 of the largest), below which it is rounding.
fn datumInverseLimit(displacement: vec2f, shift: vec2f, low: vec2f) -> f32 {
  let magnitude = max(max(abs(displacement), abs(shift)), abs(low));
  return max(${l(o.tolerance??M)}, 4.8e-7 * max(magnitude.x, magnitude.y));
}
fn loadDatumSample(row: u32) -> vec3f { let offset = samplesOffset + row * 3u; return vec3f(samples[offset], samples[offset + 1u], samples[offset + 2u]); }
${o.epochParameters||o.grids.some(e=>e.resident!==void 0)?B:``}
${o.epochParameters?V:``}
fn sampleDatum(position: vec2f, low: vec2f) -> GridSample {
${o.grids.map(G).join(`
`)}
  return GridSample(vec3f(0.0), ${j.noCoverage}u);
}`,body:`let offset = positionsOffset + index * 3u;
let source = vec3f(positions[offset], positions[offset + 1u], positions[offset + 2u]);
let sourceLow = ${o.positionsLow?`vec3f(positionsLow[positionsLowOffset + index * 3u], positionsLow[positionsLowOffset + index * 3u + 1u], positionsLow[positionsLowOffset + index * 3u + 2u])`:`vec3f(0.0)`};
var displacement = sourceLow;
var result = source;
var failure = 0u;
if (!datumFinite(source.x) || !datumFinite(source.y) || !datumFinite(source.z) || !datumFinite(sourceLow.x) || !datumFinite(sourceLow.y) || !datumFinite(sourceLow.z) || !datumLatitudeValid(source.y, sourceLow.y)) { failure = ${j.invalid}u; }
if (failure == 0u) {
  var sampled = sampleDatum(source.xy, displacement.xy);
  failure = sampled.status;
  ${p&&d?`var converged = false;
  for (var iteration = 0u; iteration < ${o.maximumIterations??16}u && failure == 0u; iteration++) {
    let residual = displacement.xy + sampled.shift.xy - sourceLow.xy;
    if (!datumFinite(residual.x) || !datumFinite(residual.y)) { failure = ${j.invalid}u; break; }
    // The first residual is the grid shift at the input, not an error of the estimate: always
    // take one update before testing, or every shift below the tolerance is skipped.
    if (iteration > 0u && max(abs(residual.x), abs(residual.y)) <= datumInverseLimit(displacement.xy, sampled.shift.xy, sourceLow.xy)) { converged = true; break; }
    displacement = vec3f(displacement.xy - residual, displacement.z);
    sampled = sampleDatum(source.xy, displacement.xy);
    failure = sampled.status;
  }
  if (!converged && failure == 0u) {
    let residual = displacement.xy + sampled.shift.xy - sourceLow.xy;
    if (!datumFinite(residual.x) || !datumFinite(residual.y)) { failure = ${j.invalid}u; }
    else if (max(abs(residual.x), abs(residual.y)) > datumInverseLimit(displacement.xy, sampled.shift.xy, sourceLow.xy)) { failure = ${j.inverseExhausted}u; }
  }`:d?`displacement = vec3f(sourceLow.xy + sampled.shift.xy, sourceLow.z);`:``}
  ${f?`displacement.z = sourceLow.z + ${p?`-`:``}sampled.shift.z / ${l(o.heightUnitMeters??1)};`:``}
}
result = source + displacement;
var resultLow = displacement;
if (failure == 0u && (!datumFinite(result.x) || !datumFinite(result.y) || !datumFinite(result.z) || !datumLatitudeValid(source.y, displacement.y))) { failure = ${j.invalid}u; }
${o.output.positionsLow?`if (failure == 0u) { result = source; }`:``}
if (failure != 0u) { result = vec3f(bitcast<f32>(0x7fc00000u | (index & 0u))); resultLow = result; }
output[outputOffset + index * 3u] = result.x;
output[outputOffset + index * 3u + 1u] = result.y;
output[outputOffset + index * 3u + 2u] = result.z;
${o.output.positionsLow?`outputLow[outputLowOffset + index * 3u] = resultLow.x; outputLow[outputLowOffset + index * 3u + 1u] = resultLow.y; outputLow[outputLowOffset + index * 3u + 2u] = resultLow.z;`:``}
status[statusOffset + index] = failure;`};if(!u)return[c(t,m)];let h=e=>m.bindings.map(t=>({...t,view:t.name===`samples`||t.name===`validity`||t.name===`epochParameters`?t.view:e.views[t.name===`output`?`output.positions`:t.name===`outputLow`?`output.positionsLow`:t.name===`status`?`output.status`:t.name]}));if(o.epochParameters)return T(t,s,m.bindings.length,D),this.chunkPlan.chunks.filter(e=>e.length>0).map(e=>E(t,{id:`${s}-chunk-${e.chunkIndex}`,operation:`GPUDatumGridTransform`,variant:m.variant,pipelineId:`datum-grid-transform-epoch-chunk`,bindings:h(e),workgroupSize:D,invocationCount:e.length,rowBase:e.rowBase,totalLength:this.chunkPlan.totalLength,declarations:m.declarations,body:m.body}));let _=this.chunkPlan.chunks.map(e=>r(s,e.length,D,t.device.limits.maxComputeWorkgroupsPerDimension)),v=`
@group(0) @binding(0) var<storage, read> chunkParameters: array<u32>;
${m.bindings.map((e,t)=>`@group(0) @binding(${t+1}) var<storage, ${e.access}> ${e.name}: array<${e.type}>;`).join(`
`)}
const samplesOffset: u32 = ${i(o.samples)}u;
const validityOffset: u32 = ${i(this.mask)}u;
${m.declarations}
@compute @workgroup_size(${D})
fn main(@builtin(workgroup_id) workgroupId: vec3u,
        @builtin(num_workgroups) workgroupCount: vec3u,
        @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${m.bindings.map(e=>`_ = &${e.name};`).join(`
  `)}
  let workgroupIndex = (workgroupId.z * workgroupCount.y + workgroupId.y) * workgroupCount.x + workgroupId.x;
  if (workgroupIndex >= ${O}u) { return; }
  let index = workgroupIndex * ${D}u + localInvocationIndex;
  let rowCount = chunkParameters[1];
  if (index >= rowCount) { return; }
  ${m.bindings.filter(e=>e.name!==`samples`&&e.name!==`validity`).map(e=>`let ${e.name}Offset = arrayLength(&${e.name}) - ${e.view.rowByteLength/4}u * rowCount;`).join(`
  `)}
  ${m.body}
}`,y=Object.freeze({entryPoint:`main`,workgroupSize:Object.freeze([D,1,1]),bindings:Object.freeze([Object.freeze({name:`chunkParameters`,group:0,location:0,type:`read-only-storage`}),...m.bindings.map((e,t)=>Object.freeze({name:e.name,group:0,location:t+1,type:e.access===`read`?`read-only-storage`:`storage`}))]),source:v}),{slots:x,nodes:w}=S(t,{id:`${s}-chunks`,plan:this.chunkPlan});return[...w,...this.chunkPlan.chunks.filter(e=>e.length>0).map(t=>{let r=x[t.chunkIndex],i=h(t);return e({id:`${s}-chunk-${t.chunkIndex}`,kernel:y,workload:{operation:`GPUDatumGridTransform`,variant:`${o.operation}-${o.direction??`forward`}`,commandCount:1,maximumInvocationCount:t.length,maximumWorkgroupCount:_[t.chunkIndex].x*_[t.chunkIndex].y*_[t.chunkIndex].z},resources:[{buffer:r,usage:`storage-read`},...i.map(e=>({buffer:e.view,usage:e.access===`read`?`storage-read`:`storage-read-write`}))],compile:({device:e})=>{let o=new n(e,{id:`datum-grid-transform-chunk`,source:y.source,shaderLayout:{bindings:[...y.bindings]}});return{encode:({computePass:e,getBuffer:n})=>o.dispatch(e,{bindings:{chunkParameters:a(r,n),...Object.fromEntries(i.map(e=>[e.name,a(e.view,n)]))},..._[t.chunkIndex]}),destroy:()=>o.destroy()}}})})]}};export{R as a,I as i,j as n,F as r,K as t};