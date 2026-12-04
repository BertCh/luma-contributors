import{d as e,f as t,g as n,h as r,m as i,v as a,y as o}from"./construction-snapshot-DoJVhTks.js";import{rt as s}from"./dist-DkmyNt-b.js";import{f as c}from"./analysis-validation-error-CvcPbFHS.js";import{t as l}from"./gpu-group-aggregation-DVEv2MBW.js";import{i as u,n as d,t as f}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{_ as p,i as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as h,c as g,l as _}from"./raster-embedding-common-D8pfdFa1.js";import{n as v}from"./define-run-CmSjKmXo.js";import{o as y,r as b,s as x}from"./embedding-lF-kgM64.js";import{Xo as S}from"./entry-preview-BpX85BBF.js";var C=4294967295,w=256;function T(e,t){let n=f(t.id,t.elementCount,64,t.maxComputeWorkgroupsPerDimension??e.device.limits.maxComputeWorkgroupsPerDimension);e.addComputePass({id:t.id,resources:t.resources,compile:({device:e})=>{let r=new u(e,{id:t.id,source:t.source,shaderLayout:{bindings:Object.keys(t.bindings).map((e,t)=>({name:e,type:`storage`,group:0,location:t}))}});return{encode:({computePass:e,getBuffer:a})=>{let o={};for(let[e,n]of Object.entries(t.bindings))o[e]=i(n,a);let s=o;r.dispatch(e,{bindings:s,x:n.x,y:n.y,z:n.z})},destroy:()=>r.destroy()}}})}function E(e,t,n){return f(e,t,64,n)}function D(e){return d(e,64)}function O(e,t){if(!Number.isSafeInteger(e.dimensions)||e.dimensions<1||e.dimensions>C)throw Error(`${t} dimensions must be a positive uint32 integer`);if(!Number.isSafeInteger(e.rowCount)||e.rowCount<0||e.rowCount>C)throw Error(`${t} row count must be a non-negative uint32 integer`);if(!Array.isArray(e.chunks))throw Error(`${t} chunks must preserve an ordered array of embedding allocations`);let n=0;for(let[r,i]of e.chunks.entries()){let s=`${t} chunk ${r}`;if(o(i.values,[`float32`],`${s} flat values`),!Number.isSafeInteger(i.rowCount)||i.rowCount<0)throw Error(`${s} row count must be a non-negative safe integer`);if(!Number.isSafeInteger(i.rowStride)||i.rowStride<e.dimensions)throw Error(`${s} row stride must contain every embedding dimension`);if(!Number.isSafeInteger(i.byteOffset)||i.byteOffset<0||i.byteOffset%Float32Array.BYTES_PER_ELEMENT!==0||i.byteOffset!==i.values.byteOffset)throw Error(`${s} byte offset must match its aligned flat float32 view`);if(!Number.isSafeInteger(i.sourceRowOffset)||i.sourceRowOffset<0||i.sourceRowOffset+i.rowCount>C)throw Error(`${s} source rows must fit below the reserved invalid uint32 ID`);let c=i.rowCount===0?0:(i.rowCount-1)*i.rowStride+e.dimensions;if(!Number.isSafeInteger(c)||c>i.values.length||i.byteOffset+c*Float32Array.BYTES_PER_ELEMENT>i.values.buffer.byteLength)throw Error(`${s} rows exceed their declared packed flat float32 view`);for(let[e,t]of[[`source-row IDs`,i.sourceRowIds],[`validity flags`,i.validity]])if(t&&(a(t,`${s} ${e}`),t.length<i.rowCount))throw Error(`${s} ${e} must contain one value per source row`);if(n+=i.rowCount,!Number.isSafeInteger(n)||n>C)throw Error(`${t} total chunk row count must fit in uint32`)}if(n!==e.rowCount)throw Error(`${t} row count must match the sum of its source chunk rows`)}function k(e,t,n){let r=t instanceof c?t.data:[t];for(let e of r)a(e,n);if(t instanceof c){if(t.data.length!==e.chunks.length||t.data.some((t,n)=>t.length!==e.chunks[n].rowCount))throw Error(`${n} must preserve the embedding matrix chunk topology`)}else if(t.length!==e.rowCount)throw Error(`${n} must contain one value per embedding row`)}function A(e,t,n,r){return e.createDataView(t.buffer,{format:`uint32`,length:r,byteOffset:t.byteOffset+n*Uint32Array.BYTES_PER_ELEMENT})}function j(e,t,n){return A(e,t instanceof c?t.data[n.chunkIndex]:t,t instanceof c?n.chunkRowOffset:n.logicalRowOffset,n.rowCount)}function M(e,t,n=2**53-1){if(O(t,`GPU embedding matrix`),!Number.isSafeInteger(n)||n<1)throw Error(`GPU embedding tile row count must be a positive integer`);let i=e.device.limits.maxStorageBufferBindingSize,a=t.dimensions*Float32Array.BYTES_PER_ELEMENT,o=Math.floor((i-(w-Uint32Array.BYTES_PER_ELEMENT))/Uint32Array.BYTES_PER_ELEMENT);if(o<1)throw Error(`GPU embedding row metadata exceeds maxStorageBufferBindingSize`);let s=[],c=0;for(let[l,u]of t.chunks.entries()){let d=0;for(;d<u.rowCount;){let f=u.values.byteOffset+d*u.rowStride*Float32Array.BYTES_PER_ELEMENT,p=i-f%256;if(p<a)throw Error(`GPU embedding row exceeds maxStorageBufferBindingSize`);let m=Math.floor((p-a)/(u.rowStride*Float32Array.BYTES_PER_ELEMENT))+1,h=Math.min(u.rowCount-d,n,m,o),g=e.createDataView(u.values.buffer,{format:`float32`,length:(h-1)*u.rowStride+t.dimensions,byteOffset:f});if(r(g).size>i)throw Error(`GPU embedding tile exceeds maxStorageBufferBindingSize`);s.push({chunk:u,chunkIndex:l,chunkRowOffset:d,logicalRowOffset:c+d,sourceRowOffset:u.sourceRowOffset+d,rowCount:h,values:g,...u.sourceRowIds?{sourceRowIds:A(e,u.sourceRowIds,d,h)}:{},...u.validity?{validity:A(e,u.validity,d,h)}:{}}),d+=h}c+=u.rowCount}return s}var N=4294967295,P=10,F=class{id;dataset;clusterCount;centroids;labels;counts;status;maxIterations;seed;registered=!1;constructor(e){if(this.id=e.id??`gpu-k-means`,this.dataset=e.dataset,this.clusterCount=e.clusterCount,this.centroids=e.centroids,this.labels=e.labels,this.counts=e.counts,this.status=e.status,this.maxIterations=e.maxIterations??P,this.seed=e.seed??`evenly-spaced`,O(this.dataset,`${this.id} dataset`),!Number.isSafeInteger(this.clusterCount)||this.clusterCount<1||this.clusterCount>N||!Number.isSafeInteger(this.clusterCount*this.dataset.dimensions)||this.clusterCount*this.dataset.dimensions>N)throw Error(`${this.id} cluster count and centroid component count must fit in uint32`);if(!Number.isSafeInteger(this.maxIterations)||this.maxIterations<1)throw Error(`${this.id} maxIterations must be a positive integer`);if(this.seed!==`evenly-spaced`)throw Error(`${this.id} seed strategy must be evenly-spaced`);if(!Number.isSafeInteger(this.dataset.rowCount)||this.dataset.rowCount>N)throw Error(`${this.id} dataset row count must fit in uint32`);if(o(this.centroids,[`float32`],`${this.id} centroids`),k(this.dataset,this.labels,`${this.id} labels`),a(this.counts,`${this.id} counts`),this.centroids.length<this.clusterCount*this.dataset.dimensions)throw Error(`${this.id} centroids must contain clusterCount * dimensions values`);if(this.counts.length!==this.clusterCount)throw Error(`${this.id} counts must contain exactly clusterCount values`);if(this.status&&(a(this.status,`${this.id} status`),this.status.length<3))throw Error(`${this.id} status must contain iteration, change, and convergence values`);I(this)}addToGraph(t){if(this.registered)throw Error(`${this.id} clustering has already been added to a command graph`);let n=this.dataset.chunks.flatMap(e=>[e.values,...e.validity?[e.validity]:[],...e.sourceRowIds?[e.sourceRowIds]:[]]),r=this.labels instanceof c?this.labels.data:[this.labels],i=[this.centroids,this.counts,...r,...this.status?[this.status]:[]];if([...n,...i].some(e=>e.buffer.graph!==t))throw Error(`${this.id} inputs and outputs must belong to the target graph`);let a=M(t,this.dataset),o=this.clusterCount*this.dataset.dimensions,s=this.status??e(t,`${this.id}-status`,`uint32`,3),u=e(t,`${this.id}-seed-distances`,`uint32`,this.clusterCount),d=e(t,`${this.id}-seed-rows`,`uint32`,this.clusterCount),f=e(t,`${this.id}-centroid-sums`,`float32`,o);L(t,this,s,u,d);for(let[e,n]of a.entries()){let r=j(t,this.labels,n);R(t,`${this.id}-labels-tile-${e}`,r),z(t,this,n,e,u,d),B(t,this,n,e,d)}for(let e=0;e<this.maxIterations;e++){let n=`${this.id}-iteration-${e}`;V(t,n,s);for(let[e,r]of a.entries())H(t,this,r,j(t,this.labels,r),s,`${n}-assign-tile-${e}`);t.add(new l({id:`${n}-counts`,keys:this.labels,output:this.counts})),U(t,`${n}-clear-sums`,f,s);for(let[e,r]of a.entries())W(t,this,r,j(t,this.labels,r),f,s,`${n}-sum-tile-${e}`);G(t,this,f,s,`${n}-centroids`),K(t,`${n}-status`,s)}this.registered=!0}};function I(e){let n=e.labels instanceof c?e.labels.data:[e.labels],r=[e.centroids,e.counts,...e.status?[e.status]:[]];for(let t=0;t<r.length;t++)for(let n=t+1;n<r.length;n++)if(r[t].buffer===r[n].buffer)throw Error(`${e.id} writable outputs must use separate graph buffers`);if(n.some(e=>r.some(t=>e.buffer===t.buffer)))throw Error(`${e.id} labels and aggregate outputs must use separate graph buffers`);let i=e.dataset.chunks.flatMap(e=>[e.values,...e.validity?[e.validity]:[],...e.sourceRowIds?[e.sourceRowIds]:[]]);for(let a of[...r,...n])if(i.some(e=>t(e,a)))throw Error(`${e.id} writable outputs must not overlap source embedding data`)}function L(e,t,r,i,a){let o=t.clusterCount*t.dataset.dimensions,s=Math.max(o,t.clusterCount,3),c=`
@group(0) @binding(0) var<storage, read_write> centroidValues: array<f32>;
@group(0) @binding(1) var<storage, read_write> convergenceState: array<u32>;
@group(0) @binding(2) var<storage, read_write> seedDistances: array<u32>;
@group(0) @binding(3) var<storage, read_write> seedRows: array<u32>;
@compute @workgroup_size(64) fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${D(E(t.id,s,e.device.limits.maxComputeWorkgroupsPerDimension))}
  if (index < ${o}u) {
    centroidValues[${n(t.centroids)}u + index] = 0.0;
  }
  if (index < ${t.clusterCount}u) {
    seedDistances[${n(i)}u + index] = 0xffffffffu;
    seedRows[${n(a)}u + index] = 0xffffffffu;
  }
  if (index < 3u) {
    convergenceState[${n(r)}u + index] =
      select(0u, ${t.dataset.rowCount===0?`1u`:`0u`}, index == 2u);
  }
}`;T(e,{id:`${t.id}-initialize`,source:c,resources:[{buffer:t.centroids,usage:`storage-write`},{buffer:r,usage:`storage-write`},{buffer:i,usage:`storage-write`},{buffer:a,usage:`storage-write`}],bindings:{centroidValues:t.centroids,convergenceState:r,seedDistances:i,seedRows:a},elementCount:s})}function R(e,t,r){T(e,{id:t,source:`
@group(0) @binding(0) var<storage, read_write> clusterLabels: array<u32>;
@compute @workgroup_size(64) fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${D(E(t,r.length,e.device.limits.maxComputeWorkgroupsPerDimension))}
  if (index < ${r.length}u) {
    clusterLabels[${n(r)}u + index] = 0xffffffffu;
  }
}`,resources:[{buffer:r,usage:`storage-write`}],bindings:{clusterLabels:r},elementCount:r.length})}function z(e,t,r,i,a,o){let s=E(t.id,t.clusterCount,e.device.limits.maxComputeWorkgroupsPerDimension),c=3,l=r.validity?`@group(0) @binding(${c++}) var<storage, read> rowValidity: array<u32>;`:``,u=r.sourceRowIds?`@group(0) @binding(${c++}) var<storage, read> sourceRowIds: array<u32>;`:``,d=r.validity?`if (rowValidity[${n(r.validity)}u + row] == 0u) { continue; }`:``,f=r.sourceRowIds?`if (sourceRowIds[${n(r.sourceRowIds)}u + row] == 0xffffffffu) { continue; }`:``,p=`
@group(0) @binding(0) var<storage, read> embeddingValues: array<f32>;
@group(0) @binding(1) var<storage, read_write> seedDistances: array<u32>;
@group(0) @binding(2) var<storage, read_write> seedRows: array<u32>;
${l}
${u}
@compute @workgroup_size(64) fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${D(s)}
  if (index >= ${t.clusterCount}u) { return; }
  let targetRow = min(
    u32(floor(f32(index) * f32(${t.dataset.rowCount}u) / f32(${t.clusterCount}u))),
    ${t.dataset.rowCount-1}u
  );
  var bestDistance = seedDistances[${n(a)}u + index];
  var bestRow = seedRows[${n(o)}u + index];
  for (var row = 0u; row < ${r.rowCount}u; row++) {
    ${d}
    ${f}
    var finiteRow = true;
    for (var dimension = 0u; dimension < ${t.dataset.dimensions}u; dimension++) {
      let value = embeddingValues[
        ${n(r.values)}u + row * ${r.chunk.rowStride}u + dimension
      ];
      if (!(value == value && abs(value) <= 3.402823466e+38)) { finiteRow = false; break; }
    }
    if (!finiteRow) { continue; }
    let logicalRow = ${r.logicalRowOffset}u + row;
    let cyclicDistance = select(
      logicalRow - targetRow,
      ${t.dataset.rowCount}u - targetRow + logicalRow,
      logicalRow < targetRow
    );
    if (cyclicDistance < bestDistance) {
      bestDistance = cyclicDistance;
      bestRow = logicalRow;
    }
  }
  seedDistances[${n(a)}u + index] = bestDistance;
  seedRows[${n(o)}u + index] = bestRow;
}`;T(e,{id:`${t.id}-seed-select-tile-${i}`,source:p,resources:[{buffer:r.values,usage:`storage-read`},{buffer:a,usage:`storage-read-write`},{buffer:o,usage:`storage-read-write`},...r.validity?[{buffer:r.validity,usage:`storage-read`}]:[],...r.sourceRowIds?[{buffer:r.sourceRowIds,usage:`storage-read`}]:[]],bindings:{embeddingValues:r.values,seedDistances:a,seedRows:o,...r.validity?{rowValidity:r.validity}:{},...r.sourceRowIds?{sourceRowIds:r.sourceRowIds}:{}},elementCount:t.clusterCount})}function B(e,t,r,i,a){let o=t.clusterCount*t.dataset.dimensions,s=`
@group(0) @binding(0) var<storage, read> embeddingValues: array<f32>;
@group(0) @binding(1) var<storage, read> seedRows: array<u32>;
@group(0) @binding(2) var<storage, read_write> centroidValues: array<f32>;
@compute @workgroup_size(64) fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${D(E(t.id,o,e.device.limits.maxComputeWorkgroupsPerDimension))}
  if (index >= ${o}u) { return; }
  let clusterIndex = index / ${t.dataset.dimensions}u;
  let sourceRow = seedRows[${n(a)}u + clusterIndex];
  if (sourceRow < ${r.logicalRowOffset}u ||
      sourceRow >= ${r.logicalRowOffset+r.rowCount}u) { return; }
  let tileRow = sourceRow - ${r.logicalRowOffset}u;
  let dimension = index % ${t.dataset.dimensions}u;
  centroidValues[${n(t.centroids)}u + index] =
    embeddingValues[${n(r.values)}u + tileRow * ${r.chunk.rowStride}u + dimension];
}`;T(e,{id:`${t.id}-seed-copy-tile-${i}`,source:s,resources:[{buffer:r.values,usage:`storage-read`},{buffer:a,usage:`storage-read`},{buffer:t.centroids,usage:`storage-write`}],bindings:{embeddingValues:r.values,seedRows:a,centroidValues:t.centroids},elementCount:o})}function V(e,t,r){let i=`
@group(0) @binding(0) var<storage, read_write> convergenceState: array<u32>;
@compute @workgroup_size(64) fn main(
  @builtin(global_invocation_id) globalInvocationId: vec3<u32>
) {
  if (globalInvocationId.x == 0u &&
      convergenceState[${n(r)}u + 2u] == 0u) {
    convergenceState[${n(r)}u + 1u] = 0u;
  }
}`;T(e,{id:`${t}-reset-changes`,source:i,resources:[{buffer:r,usage:`storage-read-write`}],bindings:{convergenceState:r},elementCount:1})}function H(e,t,r,i,a,o){let s=E(o,r.rowCount,e.device.limits.maxComputeWorkgroupsPerDimension),c=4,l=r.validity?`@group(0) @binding(${c++}) var<storage, read> rowValidity: array<u32>;`:``,u=r.sourceRowIds?`@group(0) @binding(${c++}) var<storage, read> sourceRowIds: array<u32>;`:``,d=r.validity?`if (rowValidity[${n(r.validity)}u + index] == 0u) { return; }`:``,f=r.sourceRowIds?`if (sourceRowIds[${n(r.sourceRowIds)}u + index] == 0xffffffffu) { return; }`:``;T(e,{id:o,source:`
@group(0) @binding(0) var<storage, read> embeddingValues: array<f32>;
@group(0) @binding(1) var<storage, read> centroidValues: array<f32>;
@group(0) @binding(2) var<storage, read_write> clusterLabels: array<u32>;
@group(0) @binding(3) var<storage, read_write> convergenceState: array<atomic<u32>>;
${l}
${u}
@compute @workgroup_size(64) fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${D(s)}
  if (index >= ${r.rowCount}u ||
      atomicLoad(&convergenceState[${n(a)}u + 2u]) != 0u) { return; }
  ${d}
  ${f}
  var bestDistance = 3.402823466e+38;
  var bestCluster = 0xffffffffu;
  for (var clusterIndex = 0u; clusterIndex < ${t.clusterCount}u; clusterIndex++) {
    var distance = 0.0;
    var finiteRow = true;
    for (var dimension = 0u; dimension < ${t.dataset.dimensions}u; dimension++) {
      let sourceValue = embeddingValues[
        ${n(r.values)}u + index * ${r.chunk.rowStride}u + dimension
      ];
      let centroidValue = centroidValues[
        ${n(t.centroids)}u +
        clusterIndex * ${t.dataset.dimensions}u + dimension
      ];
      if (!(sourceValue == sourceValue && abs(sourceValue) <= 3.402823466e+38) ||
          !(centroidValue == centroidValue && abs(centroidValue) <= 3.402823466e+38)) {
        finiteRow = false;
        break;
      }
      let difference = sourceValue - centroidValue;
      distance += difference * difference;
    }
    if (finiteRow && (bestCluster == 0xffffffffu || distance < bestDistance)) {
      bestDistance = distance;
      bestCluster = clusterIndex;
    }
  }
  let previous = clusterLabels[${n(i)}u + index];
  clusterLabels[${n(i)}u + index] = bestCluster;
  if (previous != bestCluster) {
    atomicAdd(&convergenceState[${n(a)}u + 1u], 1u);
  }
}`,resources:[{buffer:r.values,usage:`storage-read`},{buffer:t.centroids,usage:`storage-read`},{buffer:i,usage:`storage-read-write`},{buffer:a,usage:`storage-read-write`},...r.validity?[{buffer:r.validity,usage:`storage-read`}]:[],...r.sourceRowIds?[{buffer:r.sourceRowIds,usage:`storage-read`}]:[]],bindings:{embeddingValues:r.values,centroidValues:t.centroids,clusterLabels:i,convergenceState:a,...r.validity?{rowValidity:r.validity}:{},...r.sourceRowIds?{sourceRowIds:r.sourceRowIds}:{}},elementCount:r.rowCount})}function U(e,t,r,i){T(e,{id:t,source:`
@group(0) @binding(0) var<storage, read_write> centroidSums: array<f32>;
@group(0) @binding(1) var<storage, read> convergenceState: array<u32>;
@compute @workgroup_size(64) fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${D(E(t,r.length,e.device.limits.maxComputeWorkgroupsPerDimension))}
  if (index < ${r.length}u &&
      convergenceState[${n(i)}u + 2u] == 0u) {
    centroidSums[${n(r)}u + index] = 0.0;
  }
}`,resources:[{buffer:r,usage:`storage-write`},{buffer:i,usage:`storage-read`}],bindings:{centroidSums:r,convergenceState:i},elementCount:r.length})}function W(e,t,r,i,a,o,s){let c=t.clusterCount*t.dataset.dimensions;T(e,{id:s,source:`
@group(0) @binding(0) var<storage, read> embeddingValues: array<f32>;
@group(0) @binding(1) var<storage, read> clusterLabels: array<u32>;
@group(0) @binding(2) var<storage, read_write> centroidSums: array<f32>;
@group(0) @binding(3) var<storage, read> convergenceState: array<u32>;
@group(0) @binding(4) var<storage, read> clusterCounts: array<u32>;
@compute @workgroup_size(64) fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${D(E(s,c,e.device.limits.maxComputeWorkgroupsPerDimension))}
  if (index >= ${c}u ||
      convergenceState[${n(o)}u + 2u] != 0u) { return; }
  let clusterIndex = index / ${t.dataset.dimensions}u;
  let dimension = index % ${t.dataset.dimensions}u;
  let clusterCount = clusterCounts[${n(t.counts)}u + clusterIndex];
  var total = centroidSums[${n(a)}u + index];
  for (var row = 0u; row < ${r.rowCount}u; row++) {
    if (clusterLabels[${n(i)}u + row] == clusterIndex) {
      total += embeddingValues[
        ${n(r.values)}u + row * ${r.chunk.rowStride}u + dimension
      ] / f32(clusterCount);
    }
  }
  centroidSums[${n(a)}u + index] = total;
}`,resources:[{buffer:r.values,usage:`storage-read`},{buffer:i,usage:`storage-read`},{buffer:a,usage:`storage-read-write`},{buffer:o,usage:`storage-read`},{buffer:t.counts,usage:`storage-read`}],bindings:{embeddingValues:r.values,clusterLabels:i,centroidSums:a,convergenceState:o,clusterCounts:t.counts},elementCount:c})}function G(e,t,r,i,a){let o=t.clusterCount*t.dataset.dimensions;T(e,{id:a,source:`
@group(0) @binding(0) var<storage, read> centroidSums: array<f32>;
@group(0) @binding(1) var<storage, read> clusterCounts: array<u32>;
@group(0) @binding(2) var<storage, read_write> centroidValues: array<f32>;
@group(0) @binding(3) var<storage, read> convergenceState: array<u32>;
@compute @workgroup_size(64) fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${D(E(a,o,e.device.limits.maxComputeWorkgroupsPerDimension))}
  if (index >= ${o}u ||
      convergenceState[${n(i)}u + 2u] != 0u) { return; }
  let clusterIndex = index / ${t.dataset.dimensions}u;
  let count = clusterCounts[${n(t.counts)}u + clusterIndex];
  if (count != 0u) {
    centroidValues[${n(t.centroids)}u + index] =
      centroidSums[${n(r)}u + index];
  }
}`,resources:[{buffer:r,usage:`storage-read`},{buffer:t.counts,usage:`storage-read`},{buffer:t.centroids,usage:`storage-write`},{buffer:i,usage:`storage-read`}],bindings:{centroidSums:r,clusterCounts:t.counts,centroidValues:t.centroids,convergenceState:i},elementCount:o})}function K(e,t,r){T(e,{id:t,source:`
@group(0) @binding(0) var<storage, read_write> convergenceState: array<u32>;
@compute @workgroup_size(64) fn main(
  @builtin(global_invocation_id) globalInvocationId: vec3<u32>
) {
  if (globalInvocationId.x != 0u ||
      convergenceState[${n(r)}u + 2u] != 0u) { return; }
  convergenceState[${n(r)}u] += 1u;
  if (convergenceState[${n(r)}u + 1u] == 0u) {
    convergenceState[${n(r)}u + 2u] = 1u;
  }
}`,resources:[{buffer:r,usage:`storage-read-write`}],bindings:{convergenceState:r},elementCount:1})}var q=class{props;id;clustering;results=new WeakMap;commandNodes=new WeakMap;constructor(e){this.props=e,e={...e,output:{...e.output}},this.props=e;let t=e.id??`raster-embedding-kmeans`;this.id=t;let{pixelCount:n,dimensions:r,output:i}=e;g(t,n,r),_(t,`vectors`,e.vectors,n,r,e.mask),p(t,`clusterCount`,e.clusterCount),p(t,`maximumIterations`,e.maximumIterations??10,1,64),this.clustering=new F({id:t,dataset:h(e.vectors,n,r,e.mask),clusterCount:e.clusterCount,centroids:i.centroids,labels:i.labels,counts:i.counts,status:i.status,maxIterations:e.maximumIterations})}getResult(e){return this.getCommandNodes(e),this.results.get(e)}getCommandNodes(t){let n=this.commandNodes.get(t);if(n)return n;let{props:r}=this,i=r.output.status??e(t,`${this.id}-status`,`uint32`,3,s.STORAGE|s.COPY_SRC),a=r.output.status?this.clustering:new F({id:this.id,dataset:h(r.vectors,r.pixelCount,r.dimensions,r.mask),clusterCount:r.clusterCount,centroids:r.output.centroids,labels:r.output.labels,counts:r.output.counts,status:i,maxIterations:r.maximumIterations}),o=Object.freeze(m(t,()=>a.addToGraph(t)));return this.results.set(t,Object.freeze({...r.output,status:i})),this.commandNodes.set(t,o),o}},J=[1,2,4,16],Y=[[0,0,0,0],[1,1,1,.3]],X=3,Z=v({parameters:S,rebuildOn:[`clusterCount`,`maximumIterations`],caption:`Clusters found from the vectors alone, colored by mean NIR; point to lighten one. Six Sentinel-2 bands stand in for a learned embedding.`,createInputs:async({aspect:e})=>({...await b(e),focus:{cluster:-1,build:-1},orderedBuild:-1}),build(e,t,n){let r=Math.round(n.clusterCount),i=e.upload(`vectors`,`float32`,t.vectors),a=e.allocate(`labels`,`uint32`,t.pixelCount),o=e.allocate(`counts`,`uint32`,r),s=e.allocate(`status`,`uint32`,3),c=e.allocate(`centroids`,`float32`,r*6);return e.graph.add(new q({pixelCount:t.pixelCount,dimensions:6,vectors:i.view,clusterCount:r,maximumIterations:J[Math.round(n.maximumIterations)],output:{labels:a.view,centroids:c.view,counts:o.view,status:s.view}})),{outputs:{labels:a,counts:o,status:s,centroids:c,mask:e.allocate(`focus-mask`,`uint32`,t.pixelCount),ordered:e.allocate(`ordered-labels`,`uint32`,t.pixelCount)}}},interaction:{kind:`probe`,hint:`point at a cluster`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,world:r,peek:i,build:a}){let{index:o}=y(t,r,e.x,e.y),s=i(n.labels),c=i(n.counts),l=i(n.status),u=i(n.centroids);if(s&&u&&a!==t.orderedBuild){t.orderedBuild=a;let e=u.length/6,r=Array.from({length:e},(e,t)=>t).sort((e,t)=>u[e*6+X]-u[t*6+X]),i=new Uint32Array(e);r.forEach((e,t)=>{i[e]=t}),n.ordered.write(Uint32Array.from(s,t=>t<e?i[t]:t))}let d=s?s[o]:-1;s&&(d!==t.focus.cluster||a!==t.focus.build)&&(t.focus={cluster:d,build:a},n.mask.write(Uint32Array.from(s,e=>+(e===d))));let f=c&&d>=0?c[d]:0,p=c?c.length:0;return{spotlight:null,focus:d,glyphs:[x(t,r,o)],readout:`${(100*f/t.pixelCount).toFixed(0)}% of pixels · cluster of ${p} · ${l&&l[2]?`converged`:`stopped`} in ${l?l[0]:`-`}`}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,values:t.ordered,columns:e.columns,rows:e.rows},{layer:`raster`,values:t.mask,columns:e.columns,rows:e.rows,categories:Y}]});export{Z as default};