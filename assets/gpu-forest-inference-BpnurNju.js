import{t as e}from"./dataframe-constructor-contracts-CI-L3HK3.js";import{i as t,t as n}from"./graph-chunk-groups-Dy8Uitqd.js";import{d as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{f as a,l as o,r as s}from"./analysis-validation-error-CvcPbFHS.js";import{C as c,N as l,O as u,_ as d,g as f,j as p,u as m,v as h,w as g,x as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as v,i as y,o as b,r as x}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as S,h as C,i as w,p as T,r as E}from"./wgsl-common-BKrfDSni.js";var D=`GPUForestInference`,O=1024,k=1048576,A=5e9,j=4294967295;function M(e){return d(D,`outputCount`,e,1,32),e+1}function N(e,t){let n=e.baseScores,r=M(n.length);s(D,t===void 0||t.length>=r,`parameter target length must be at least ${r}`);let i=e.sigmoid??1;_(D,`sigmoid`,i),s(D,Math.fround(i)>0,`sigmoid must be greater than 0 as float32`);let a=new Float32Array(r);a[0]=i;for(let e=0;e<r-1;e++){let t=n[e];_(D,`baseScores[${e}]`,t),a[e+1]=t}return t===void 0?a:(t.set(a),t)}function P(e,t){d(e,`featureCount`,t.featureCount,1,256),d(e,`treeCount`,t.treeCount,1,O),d(e,`nodeCount`,t.nodeCount,1,k),d(e,`outputCount`,t.outputCount,1,32),d(e,`maximumDepth`,t.maximumDepth,0,64),s(e,t.task===`regression`||t.task===`classification`,`task must be regression or classification`),s(e,[`identity`,`sigmoid`,`softmax`].includes(t.transform),`transform must be identity, sigmoid or softmax`),s(e,t.task===`classification`?t.outputCount>=1:t.outputCount===1&&t.transform===`identity`,`outputCount must be at least 1 for classification or 1 with identity for regression`),s(e,t.transform!==`sigmoid`||t.outputCount===2,`sigmoid outputCount must equal 2`)}var F=`GPUForestInference`,I=256,L=4294967295,R=[`id`,`model`,`nodes`,`trees`,`leafValues`,`parameters`,`rowCount`,`mask`,`output`,`features`,`featureLayout`,`rasterStack`],z=class{id;props;estimatedCommandNodeCount;chunkPlan;rasterChunks;constructor(t){let n=t,r=e(t.id??F,n,R);this.id=r.id??F,this.props=r;let{id:i}=this,{model:c,output:_,rowCount:v,rasterStack:b}=r;P(i,c),d(i,`rowCount`,v,0,j),s(i,!!r.features!=!!b,`exactly one of features or rasterStack must be supplied`),s(i,!b||r.featureLayout===void 0,`featureLayout requires features and must be omitted with rasterStack`),s(i,r.featureLayout===void 0||[`row-major`,`feature-major`].includes(r.featureLayout),`featureLayout must be row-major or feature-major`),!f(r.features)&&!f(_.predictions)&&u(i,`rowCount * treeCount * (maximumDepth + outputCount + 1) work`,v*c.treeCount*(c.maximumDepth+c.outputCount+1),A);let S=(e,t,n,r)=>{p(t,[n],`${i} ${e}`),l(i,e,t,r)};S(`nodes`,r.nodes,`uint32`,c.nodeCount*6),S(`trees`,r.trees,`uint32`,c.treeCount*4),S(`leafValues`,r.leafValues,`float32`,c.nodeCount*c.outputCount),S(`parameters`,r.parameters,`float32`,M(c.outputCount));let C=[[`predictions`,_.predictions,1,`float32`],[`validity`,_.validity,1,`uint32`],[`features`,r.features,c.featureCount,`float32`],[`mask`,r.mask,1,`uint32`],[`scores`,_.scores,c.outputCount,`float32`],[`leafIndices`,_.leafIndices,c.treeCount,`uint32`]],w=Object.fromEntries(C.map(([e,t,n,r])=>{if(!t)return[e,void 0];l(i,e,t,v*n);let c=m(t).map(t=>(p(t,[r],`${i} ${e}`),d(i,`${e} chunk elements`,t.length,0,L),s(i,t.length%n===0,`${e} chunks must contain whole rows of ${n} elements`),new o(t.buffer,{...t,length:t.length/n})));return[e,new a({id:`${i}-${e}-rows`,name:e,format:t.format,length:v,valueLength:v,stride:1,byteStride:4,rowByteLength:4,data:c})]}));this.chunkPlan=x(i,w);for(let e of this.chunkPlan.chunks)u(i,`chunk ${e.chunkIndex} rowCount * treeCount * (maximumDepth + outputCount + 1) work`,e.length*c.treeCount*(c.maximumDepth+c.outputCount+1),A),b&&u(i,`chunk ${e.chunkIndex} packed raster feature elements`,e.length*c.featureCount,L),u(i,`chunk ${e.chunkIndex} scratch elements`,e.length*(c.outputCount+2),L);b&&(d(i,`rasterStack.bands.length`,b.bands.length,1,16),s(i,b.bands.length===c.featureCount,`rasterStack.bands.length must equal featureCount`),d(i,`grid.width`,b.grid.width,1,j),d(i,`grid.height`,b.grid.height,1,j),s(i,b.grid.width*b.grid.height===v,`grid.width * grid.height must equal rowCount`),b.bands.forEach((e,t)=>{s(i,e.format===`float32`&&e.storage.kind===`buffer`,`rasterStack.bands[${t}] must be a float32 buffer band`),s(i,(e.scale??1)===1&&(e.offset??0)===0&&e.noDataValue===void 0,`rasterStack.bands[${t}] must be calibrated (scale 1, offset 0, noDataValue undefined); supply validity`),S(`rasterStack.bands[${t}].values`,e.storage.values,`float32`,v),e.validity&&S(`rasterStack.bands[${t}].validity`,e.validity,`uint32`,v)}));{let e=_,t=[[_.predictions,_.validity,_.scores]];y(i,e,{separateDispatches:!0});for(let n of t)y(i,Object.fromEntries(n.map((t,n)=>[Object.entries(e).find(([,e])=>e===t)?.[0]??String(n),t])))}g(i,Object.values(_),this.getInputViews()),this.rasterChunks=this.chunkPlan.chunks.map(e=>b?.bands.map(t=>{let n=t.storage.kind===`buffer`?t.storage.values:void 0;return s(i,n!==void 0,`rasterStack bands must use buffer values`),{values:new o(n.buffer,{...n,byteOffset:n.byteOffset+e.rowBase*4,length:e.length}),validity:t.validity?new o(t.validity.buffer,{...t.validity,byteOffset:t.validity.byteOffset+e.rowBase*4,length:e.length}):void 0}})??[]),this.estimatedCommandNodeCount=this.chunkPlan.nonemptyChunkCount*(2+(b?.bands.length??0)),h(i,this.estimatedCommandNodeCount)}getInputViews(){let e=this.props;return[e.nodes,e.trees,e.leafValues,e.parameters,e.features,e.mask,...e.rasterStack?.bands.flatMap(e=>[e.storage.kind===`buffer`?e.storage.values:void 0,e.validity])??[]].filter(e=>!!e)}getCommandNodes(e){let{props:a,id:o,chunkPlan:s}=this,{model:l,output:d}=a;v(e,o,{nodes:a.nodes,trees:a.trees,leafValues:a.leafValues,parameters:a.parameters,features:a.features,mask:a.mask,...d,...Object.fromEntries(this.rasterChunks.flatMap((e,t)=>e.flatMap((e,n)=>[[`band ${n} chunk ${t}`,e.values],[`band validity ${n} chunk ${t}`,e.validity]])))}),a.rasterStack&&b(e,o,s);let f=s.chunks.reduce((e,t)=>Math.max(e,t.length),1);t(e,o,6+Number(!!a.mask)+Number(!!d.leafIndices),I);for(let t of s.chunks)t.length>0&&i(o,t.length,I,e.device.limits.maxComputeWorkgroupsPerDimension);for(let[t,n]of[[`scratch`,f*(l.outputCount+2)],[`packed raster features`,a.rasterStack?f*l.featureCount:0]])c(e.device,o,t,n*4,`split rows into smaller chunks`),u(o,`${t} buffer byteLength (${n*Float32Array.BYTES_PER_ELEMENT})`,n*Float32Array.BYTES_PER_ELEMENT,e.device.limits.maxBufferSize);let p=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),h=(e,t,n)=>({name:e,view:t,type:n,access:`read_write`}),g=[];if(s.nonemptyChunkCount===0)return g;let _=r(e,`${o}-scratch`,`float32`,f*(l.outputCount+2)),y=a.rasterStack?r(e,`${o}-features`,`float32`,f*l.featureCount):void 0,x=a.features?m(a.features):void 0,D=a.mask?m(a.mask):void 0,O=m(d.predictions),k=m(d.validity),A=d.scores?m(d.scores):void 0,j=d.leafIndices?m(d.leafIndices):void 0;for(let t of s.chunks){if(t.length===0)continue;let r=x?.[t.chunkIndex]??e.createDataView(y.buffer,{format:`float32`,length:t.length*l.featureCount}),i=e.createDataView(_.buffer,{format:`float32`,length:t.length*(l.outputCount+2)});this.rasterChunks[t.chunkIndex].forEach((i,a)=>{let s=e.createDataView(r.buffer,{format:`float32`,byteOffset:a*t.length*4,length:t.length}),c=[p(`bandValues`,i.values,`f32`),...i.validity?[p(`bandValidity`,i.validity,`u32`)]:[],h(`features`,s,`f32`)];g.push(n(e,{id:`${o}-pack-${a}-chunk-${t.chunkIndex}`,operation:F,variant:`pack-band`,invocationCount:t.length,workgroupSize:I,bindings:c,declarations:E,body:`if (index >= getChunkParameter(1u)) { return; }
let bandValuesBase = arrayLength(&bandValues) - getChunkParameter(1u);
let featuresBase = arrayLength(&features) - getChunkParameter(1u);
var value = bandValues[bandValuesBase + index];
${i.validity?`let bandValidityBase = arrayLength(&bandValidity) - getChunkParameter(1u); if (bandValidity[bandValidityBase + index] == 0u) { value = getNaN(); }`:``}
features[featuresBase + index] = value;`}))});let s=a.rasterStack||a.featureLayout===`feature-major`?`feature * batchRowCount + index`:`index * ${l.featureCount}u + feature`;g.push(n(e,{id:`${o}-infer-chunk-${t.chunkIndex}`,operation:F,variant:`infer`,invocationCount:t.length,workgroupSize:I,bindings:[p(`features`,r,`f32`),p(`modelNodes`,a.nodes,`u32`),p(`modelTrees`,a.trees,`u32`),p(`leafValues`,a.leafValues,`f32`),p(`parameters`,a.parameters,`f32`),...a.mask?[p(`rowMask`,D[t.chunkIndex],`u32`)]:[],h(`scratch`,i,`f32`),...d.leafIndices?[h(`leafIndices`,j[t.chunkIndex],`u32`)]:[]],declarations:`${E}
${C}
${T}
${w}
${S}`,body:`let batchRowCount = arrayLength(&scratch) / ${l.outputCount+2}u;
if (index >= batchRowCount) { return; }
let featuresBase = arrayLength(&features) - batchRowCount * ${l.featureCount}u;
${a.mask?`let rowMaskBase = arrayLength(&rowMask) - batchRowCount;`:``}
${d.leafIndices?`let leafIndicesBase = arrayLength(&leafIndices) - batchRowCount * ${l.treeCount}u;`:``}
let nullValue = getNaN();
var valid = ${a.mask?`rowMask[rowMaskBase + index] != 0u`:`true`};
var scores: array<f32, ${l.outputCount}>;
for (var channel = 0u; channel < ${l.outputCount}u; channel++) {
  scores[channel] = parameters[parametersOffset + 1u + channel];
}
for (var treeIndex = 0u; treeIndex < ${l.treeCount}u; treeIndex++) {
  ${d.leafIndices?`leafIndices[leafIndicesBase + index * ${l.treeCount}u + treeIndex] = 0xffffffffu;`:``}
  if (!valid) { continue; }
  let treeOffset = modelTreesOffset + treeIndex * 4u;
  let root = modelTrees[treeOffset];
  let end = modelTrees[treeOffset + 1u];
  let weight = bitcast<f32>(modelTrees[treeOffset + 2u]);
  var node = root;
  var foundLeaf = false;
  for (var depth = 0u; depth <= ${l.maximumDepth}u; depth++) {
    if (node < root || node >= end || node >= ${l.nodeCount}u) { break; }
    let nodeOffset = modelNodesOffset + node * 6u;
    let feature = modelNodes[nodeOffset];
    if (feature == 0xffffffffu) {
      for (var channel = 0u; channel < ${l.outputCount}u; channel++) {
        scores[channel] += weight * leafValues[leafValuesOffset + node * ${l.outputCount}u + channel];
      }
      ${d.leafIndices?`leafIndices[leafIndicesBase + index * ${l.treeCount}u + treeIndex] = modelNodes[nodeOffset + 5u];`:``}
      foundLeaf = true;
      break;
    }
    if (feature >= ${l.featureCount}u) { break; }
    var value = features[featuresBase + ${s}];
    let flags = modelNodes[nodeOffset + 4u];
    if (isNanValue(value) && (flags & 8u) != 0u) { value = 0.0; }
    var goLeft = false;
    if (isNanValue(value) || ((flags & 4u) != 0u && abs(value) <= 1e-35)) {
      if ((flags & 2u) == 0u) { break; }
      goLeft = (flags & 1u) != 0u;
    } else {
      if (!isFiniteValue(value)) { break; }
      let threshold = bitcast<f32>(modelNodes[nodeOffset + 3u]);
      if (isNanValue(threshold)) { break; }
      if ((flags & 16u) != 0u) {
        // Match the training bin boundary comparison, including signed zero and subnormal words.
        let key = getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(value));
        let thresholdKey = getZeroNormalizedOrderedKeyFromBits(modelNodes[nodeOffset + 3u]);
        goLeft = key < thresholdKey;
      } else {
        goLeft = value <= threshold;
      }
    }
    node = select(modelNodes[nodeOffset + 2u], modelNodes[nodeOffset + 1u], goLeft);
  }
  valid = foundLeaf;
}
for (var channel = 0u; channel < ${l.outputCount}u; channel++) { valid = valid && isFiniteValue(scores[channel]); }
${l.transform===`sigmoid`?`let multiplier = parameters[parametersOffset];
valid = valid && isFiniteValue(multiplier) && multiplier > 0.0;
let margin = scores[1] * multiplier;
// Stable expit avoids overflowing exp for large negative margins.
let exponential = exp(-abs(margin));
scores[1] = select(exponential / (1.0 + exponential), 1.0 / (1.0 + exponential), margin >= 0.0);
scores[0] = 1.0 - scores[1];`:``}
${l.transform===`softmax`?`var maximumScore = scores[0];
for (var channel = 1u; channel < ${l.outputCount}u; channel++) { maximumScore = max(maximumScore, scores[channel]); }
var total = 0.0;
for (var channel = 0u; channel < ${l.outputCount}u; channel++) { scores[channel] = exp(scores[channel] - maximumScore); total += scores[channel]; }
for (var channel = 0u; channel < ${l.outputCount}u; channel++) { scores[channel] /= total; }`:``}
var prediction = scores[0];
${l.task===`classification`?`var bestClass = 0u;
for (var channel = 1u; channel < ${l.outputCount}u; channel++) { if (scores[channel] > scores[bestClass]) { bestClass = channel; } }
prediction = f32(bestClass);`:``}
let rowOffset = scratchOffset + index * ${l.outputCount+2}u;
for (var channel = 0u; channel < ${l.outputCount}u; channel++) { scratch[rowOffset + channel] = select(nullValue, scores[channel], valid); }
scratch[rowOffset + ${l.outputCount}u] = select(nullValue, prediction, valid);
scratch[rowOffset + ${l.outputCount+1}u] = select(0.0, 1.0, valid);
${d.leafIndices?`if (!valid) {
  for (var treeIndex = 0u; treeIndex < ${l.treeCount}u; treeIndex++) { leafIndices[leafIndicesBase + index * ${l.treeCount}u + treeIndex] = 0xffffffffu; }
}`:``}`})),g.push(n(e,{id:`${o}-publish-chunk-${t.chunkIndex}`,operation:F,variant:`publish`,invocationCount:t.length,workgroupSize:I,bindings:[p(`scratch`,i,`f32`),h(`predictions`,O[t.chunkIndex],`f32`),h(`validity`,k[t.chunkIndex],`u32`),...d.scores?[h(`scores`,A[t.chunkIndex],`f32`)]:[]],body:`let batchRowCount = arrayLength(&scratch) / ${l.outputCount+2}u;
if (index >= batchRowCount) { return; }
let predictionsBase = arrayLength(&predictions) - batchRowCount;
let validityBase = arrayLength(&validity) - batchRowCount;
${d.scores?`let scoresBase = arrayLength(&scores) - batchRowCount * ${l.outputCount}u;`:``}
let rowOffset = scratchOffset + index * ${l.outputCount+2}u;
predictions[predictionsBase + index] = scratch[rowOffset + ${l.outputCount}u];
validity[validityBase + index] = u32(scratch[rowOffset + ${l.outputCount+1}u]);
${d.scores?`for (var channel = 0u; channel < ${l.outputCount}u; channel++) { scores[scoresBase + index * ${l.outputCount}u + channel] = scratch[rowOffset + channel]; }`:``}`}))}return g}};export{N as a,M as i,k as n,P as o,O as r,z as t};