import{i as e,n as t,t as n}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{t as r}from"./assemble-compute-kernel-_4y0peFs.js";import{d as i,f as a,g as o,h as s,m as c,v as l,y as u}from"./construction-snapshot-DoJVhTks.js";import{t as d}from"./gpu-hash-index-BL0cJYFK.js";var f=64,p=4294967295,m=256,h=Uint32Array.BYTES_PER_ELEMENT,g=16,_=class{id;dataset;queries;outputIds;outputScores;resultCounts;candidateCounts;k;metric;filterMask;candidateIds;queryFilterMask;excludeSelf;tileSize;registered=!1;constructor(e){this.id=e.id??`gpu-similarity-search`,this.dataset=e.dataset,this.queries=e.queries,this.outputIds=e.outputIds,this.outputScores=e.outputScores,this.resultCounts=e.resultCounts,this.candidateCounts=e.candidateCounts,this.k=e.k,this.metric=e.metric??`squared-euclidean`,this.filterMask=e.filterMask,this.candidateIds=e.candidateIds,this.queryFilterMask=e.queryFilterMask,this.excludeSelf=e.excludeSelf??!1,this.tileSize=e.tileSize??p,v(this)}addToGraph(e){if(this.registered)throw Error(`${this.id} similarity search has already been added to a command graph`);if(S(this,e),this.queries.rowCount===0){this.registered=!0;return}let t=j(this.dataset),n=T(e,this,t);for(let[t,r]of n.entries())P(e,this,r,t);if(this.dataset.rowCount===0||this.k===0&&!this.candidateCounts){this.registered=!0;return}let r=N(e,this),a=w(e,this);for(let[o,s]of a.entries()){let a=i(e,`${this.id}-eligible-source-ids-${o}`,`uint32`,s.rowCount);F(e,this,s,o,a,r);for(let[r,i]of n.entries()){let n=this.queryFilterMask?k(e,this.queryFilterMask,i,s,t):void 0;i.candidateCounts&&I(e,this,s,i,o,r,a,n,t),this.k>0&&L(e,this,s,i,o,r,a,n,t)}}this.registered=!0}};function v(e){if(!Number.isSafeInteger(e.dataset.dimensions)||e.dataset.dimensions<1||e.dataset.dimensions!==e.queries.dimensions)throw Error(`${e.id} dataset and query embedding dimensions must match`);if(!Number.isSafeInteger(e.k)||e.k<0||e.k>p||!Number.isSafeInteger(e.k*e.queries.rowCount)||e.k*e.queries.rowCount>p)throw Error(`${e.id} result count and query-major output length must fit into uint32`);if(![`squared-euclidean`,`inner-product`,`cosine`].includes(e.metric))throw Error(`${e.id} metric must be squared-euclidean, inner-product, or cosine`);if(!Number.isSafeInteger(e.tileSize)||e.tileSize<1)throw Error(`${e.id} tileSize must be a positive safe integer`);y(e.dataset,`${e.id} dataset`),y(e.queries,`${e.id} queries`),l(e.outputIds,`${e.id} output IDs`),u(e.outputScores,[`float32`],`${e.id} output scores`),l(e.resultCounts,`${e.id} result counts`);let t=e.queries.rowCount*e.k;if(e.outputIds.length<t||e.outputScores.length<t)throw Error(`${e.id} result destinations must contain queryCount * k values`);if(e.resultCounts.length<e.queries.rowCount)throw Error(`${e.id} result counts must contain one value per query`);if(e.candidateCounts&&(l(e.candidateCounts,`${e.id} candidate counts`),e.candidateCounts.length<e.queries.rowCount))throw Error(`${e.id} candidate counts must contain one value per query`);e.candidateIds&&l(e.candidateIds,`${e.id} candidate IDs`);let n=j(e.dataset);if(e.filterMask&&b(e,n),e.queryFilterMask&&(l(e.queryFilterMask,`${e.id} query filter mask`),!Number.isSafeInteger(n*e.queries.rowCount)||e.queryFilterMask.length<n*e.queries.rowCount))throw Error(`${e.id} query filter mask must contain query-major source flags`);x(e)}function y(e,t){if(!Number.isSafeInteger(e.rowCount)||e.rowCount<0)throw Error(`${t} row count must be a non-negative safe integer`);let n=0;for(let r of e.chunks){if(u(r.values,[`float32`],`${t} flat values`),!Number.isSafeInteger(r.rowCount)||r.rowCount<0||!Number.isSafeInteger(r.rowStride)||r.rowStride<e.dimensions||r.byteOffset!==r.values.byteOffset||!Number.isSafeInteger(r.sourceRowOffset)||r.sourceRowOffset<0||r.sourceRowOffset+r.rowCount>p||r.rowCount>0&&r.values.length<(r.rowCount-1)*r.rowStride+e.dimensions)throw Error(`${t} chunk must preserve aligned, bounded float32 embedding rows`);for(let e of[r.sourceRowIds,r.validity])if(e&&(l(e,`${t} row metadata`),e.length<r.rowCount))throw Error(`${t} row metadata must align with its source chunk`);n+=r.rowCount}if(n!==e.rowCount||n>p)throw Error(`${t} row count must match its chunk rows and fit into uint32`)}function b(e,t){let n=e.filterMask;if(n){if(M(n)){if(n.data.length!==e.dataset.chunks.length||n.data.some((t,n)=>t.length!==e.dataset.chunks[n].rowCount))throw Error(`${e.id} filter mask must preserve the dataset chunk topology`);for(let t of n.data)l(t,`${e.id} filter mask`)}else if(l(n,`${e.id} filter mask`),n.length<t)throw Error(`${e.id} filter mask must contain source-aligned selection flags`)}}function x(e){let t=[...e.dataset.chunks.flatMap(C),...e.queries.chunks.flatMap(C),...e.filterMask?M(e.filterMask)?e.filterMask.data:[e.filterMask]:[],...e.candidateIds?[e.candidateIds]:[],...e.queryFilterMask?[e.queryFilterMask]:[]],n=[e.outputIds,e.outputScores,e.resultCounts,...e.candidateCounts?[e.candidateCounts]:[]];for(let[r,i]of n.entries())if(t.some(e=>a(e,i))||n.slice(0,r).some(e=>a(e,i)))throw Error(`${e.id} writable outputs must not overlap source or destination data`)}function S(e,t){if([...e.dataset.chunks.flatMap(C),...e.queries.chunks.flatMap(C),e.outputIds,e.outputScores,e.resultCounts,...e.candidateCounts?[e.candidateCounts]:[],...e.candidateIds?[e.candidateIds]:[],...e.queryFilterMask?[e.queryFilterMask]:[],...e.filterMask?M(e.filterMask)?e.filterMask.data:[e.filterMask]:[]].some(e=>e.buffer.graph!==t))throw Error(`${e.id} inputs and outputs must belong to their target command graph`)}function C(e){return[e.values,...e.sourceRowIds?[e.sourceRowIds]:[],...e.validity?[e.validity]:[]]}function w(e,t){let n=e.device.limits.maxStorageBufferBindingSize,r=[];for(let[i,a]of t.dataset.chunks.entries()){let o=0;for(;o<a.rowCount;){let s=Math.min(a.rowCount-o,t.tileSize,A(a,o,t.dataset.dimensions,n),Math.max(1,Math.floor((n-m+1)/h))),c=E(e,a,o,s,t.dataset.dimensions),l={chunk:a,chunkIndex:i,chunkRowOffset:o,sourceRowOffset:a.sourceRowOffset+o,rowCount:s,values:c,...a.sourceRowIds?{sourceRowIds:D(e,a.sourceRowIds,o,s)}:{},...a.validity?{validity:D(e,a.validity,o,s)}:{}},u=O(e,t.filterMask,l);u&&(l.filterMask=u),r.push(l),o+=s}}return r}function T(e,t,n){let r=e.device.limits.maxStorageBufferBindingSize,a=Math.max(1,Math.floor((r-m+1)/(Math.max(t.k,1)*h))),o=t.queryFilterMask?Math.max(1,Math.floor((r-m+1)/(Math.max(n,1)*h))):p,s=Math.min(a,o),c=[],l=0;for(let n of t.queries.chunks){let a=0;for(;a<n.rowCount;){let o=Math.min(n.rowCount-a,s,A(n,a,t.queries.dimensions,r)),u=l+a,d=u*t.k,f={logicalRowOffset:u,rowCount:o,values:E(e,n,a,o,t.queries.dimensions),rowStride:n.rowStride,sourceRowOffset:n.sourceRowOffset+a,rowMetadata:i(e,`${t.id}-query-metadata-${c.length}`,`uint32`,o),outputIds:D(e,t.outputIds,d,o*t.k),outputScores:D(e,t.outputScores,d,o*t.k),resultCounts:D(e,t.resultCounts,u,o),...t.candidateCounts?{candidateCounts:D(e,t.candidateCounts,u,o)}:{},...n.sourceRowIds?{sourceRowIds:D(e,n.sourceRowIds,a,o)}:{},...n.validity?{validity:D(e,n.validity,a,o)}:{}};c.push(f),a+=o}l+=n.rowCount}return c}function E(e,t,n,r,i){return e.createDataView(t.values.buffer,{format:`float32`,length:r===0?0:(r-1)*t.rowStride+i,byteOffset:t.byteOffset+n*t.rowStride*Float32Array.BYTES_PER_ELEMENT})}function D(e,t,n,r){return e.createDataView(t.buffer,{format:t.format,length:r,byteOffset:t.byteOffset+n*h})}function O(e,t,n){if(t)return M(t)?D(e,t.data[n.chunkIndex],n.chunkRowOffset,n.rowCount):D(e,t,n.sourceRowOffset,n.rowCount)}function k(e,t,n,r,i){let a=D(e,t,n.logicalRowOffset*i+r.sourceRowOffset,(n.rowCount-1)*i+r.rowCount);if(s(a).size>e.device.limits.maxStorageBufferBindingSize)throw Error(`GPU embedding query filter tile exceeds maxStorageBufferBindingSize`);return a}function A(e,t,n,r){let i=(e.byteOffset+t*e.rowStride*h)%m,a=n*h,o=r-i;if(o<a)throw Error(`GPU embedding row exceeds maxStorageBufferBindingSize`);return Math.floor((o-a)/(e.rowStride*h))+1}function j(e){return e.chunks.reduce((e,t)=>Math.max(e,t.sourceRowOffset+t.rowCount),0)}function M(e){return Array.isArray(e.data)}function N(e,t){if(!t.candidateIds)return;let n=e.device.limits.maxStorageBufferBindingSize;if(s(t.candidateIds).size>n)throw Error(`${t.id} candidate IDs exceed maxStorageBufferBindingSize`);if(t.candidateIds.length<=g)return;let r=2,a=t.candidateIds.length*2;for(;r<a;)r*=2;if(r*h>n)throw Error(`${t.id} candidate-ID membership exceeds maxStorageBufferBindingSize; use a source-aligned filter mask`);let o=i(e,`${t.id}-candidate-index-keys`,`uint32`,r),c=i(e,`${t.id}-candidate-index-values`,`uint32`,r),l=i(e,`${t.id}-candidate-index-statistics`,`uint32`,6);return e.add(new d({id:`${t.id}-candidate-index`,keys:t.candidateIds,tableKeys:o,tableValues:c,statistics:l})),{keys:o,statistics:l,capacity:r}}function P(e,t,n,r){let i=`${t.id}-initialize-query-tile-${r}`,a={queryValues:n.values,queryMetadata:n.rowMetadata,outputIds:n.outputIds,outputScores:n.outputScores,resultCounts:n.resultCounts,...n.candidateCounts?{candidateCounts:n.candidateCounts}:{},...n.validity?{queryValidity:n.validity}:{},...n.sourceRowIds?{querySourceIds:n.sourceRowIds}:{}};R(e,i,`
${B(t,n.rowCount)}
const QUERY_OFFSET: u32 = ${o(n.values)}u;
const QUERY_STRIDE: u32 = ${n.rowStride}u;
const QUERY_SOURCE_OFFSET: u32 = ${n.sourceRowOffset}u;
const QUERY_METADATA_OFFSET: u32 = ${o(n.rowMetadata)}u;
const OUTPUT_ID_OFFSET: u32 = ${o(n.outputIds)}u;
const OUTPUT_SCORE_OFFSET: u32 = ${o(n.outputScores)}u;
const RESULT_COUNT_OFFSET: u32 = ${o(n.resultCounts)}u;
${n.candidateCounts?`const CANDIDATE_COUNT_OFFSET: u32 = ${o(n.candidateCounts)}u;`:``}
${n.validity?`const QUERY_VALIDITY_OFFSET: u32 = ${o(n.validity)}u;`:``}
${n.sourceRowIds?`const QUERY_SOURCE_ID_OFFSET: u32 = ${o(n.sourceRowIds)}u;`:``}
@group(0) @binding(auto) var<storage, read> queryValues: array<f32>;
@group(0) @binding(auto) var<storage, read_write> queryMetadata: array<u32>;
@group(0) @binding(auto) var<storage, read_write> outputIds: array<u32>;
@group(0) @binding(auto) var<storage, read_write> outputScores: array<u32>;
@group(0) @binding(auto) var<storage, read_write> resultCounts: array<u32>;
${n.candidateCounts?`@group(0) @binding(auto) var<storage, read_write> candidateCounts: array<u32>;`:``}
${n.validity?`@group(0) @binding(auto) var<storage, read> queryValidity: array<u32>;`:``}
${n.sourceRowIds?`@group(0) @binding(auto) var<storage, read> querySourceIds: array<u32>;`:``}

${V()}

@compute @workgroup_size(${f})
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${z(i,n.rowCount,e)}
  if (index >= QUERY_COUNT) { return; }
  var valid = ${n.validity?`queryValidity[QUERY_VALIDITY_OFFSET + index] != 0u`:`true`};
  for (var dimension = 0u; dimension < DIMENSIONS; dimension++) {
    if (!isFiniteFloat(queryValues[QUERY_OFFSET + index * QUERY_STRIDE + dimension])) {
      valid = false;
    }
  }
  let sourceId = ${n.sourceRowIds?`querySourceIds[QUERY_SOURCE_ID_OFFSET + index]`:`QUERY_SOURCE_OFFSET + index`};
  queryMetadata[QUERY_METADATA_OFFSET + index] = select(INVALID_ID, sourceId, valid && sourceId != INVALID_ID);
  resultCounts[RESULT_COUNT_OFFSET + index] = 0u;
  ${n.candidateCounts?`candidateCounts[CANDIDATE_COUNT_OFFSET + index] = 0u;`:``}
  for (var resultIndex = 0u; resultIndex < MAX_RESULTS; resultIndex++) {
    let outputIndex = index * MAX_RESULTS + resultIndex;
    outputIds[OUTPUT_ID_OFFSET + outputIndex] = INVALID_ID;
    outputScores[OUTPUT_SCORE_OFFSET + outputIndex] = ${t.metric===`squared-euclidean`?`0x7f800000u`:`0xff800000u`};
  }
}`,a,n.rowCount,new Set([`queryValues`,`queryValidity`,`querySourceIds`]))}function F(e,t,n,r,i,a){let s=`${t.id}-prepare-dataset-tile-${r}`,c={datasetValues:n.values,eligibleSourceIds:i,...n.sourceRowIds?{sourceRowIds:n.sourceRowIds}:{},...n.validity?{sourceValidity:n.validity}:{},...n.filterMask?{selectionMask:n.filterMask}:{},...a?{candidateIndexKeys:a.keys,candidateIndexStatistics:a.statistics,candidateIds:t.candidateIds}:t.candidateIds?{candidateIds:t.candidateIds}:{}};R(e,s,`
${B(t,n.rowCount)}
const ROW_COUNT: u32 = ${n.rowCount}u;
const DATASET_OFFSET: u32 = ${o(n.values)}u;
const DATASET_STRIDE: u32 = ${n.chunk.rowStride}u;
const SOURCE_ROW_OFFSET: u32 = ${n.sourceRowOffset}u;
const ELIGIBLE_OFFSET: u32 = ${o(i)}u;
${n.sourceRowIds?`const SOURCE_ID_OFFSET: u32 = ${o(n.sourceRowIds)}u;`:``}
${n.validity?`const VALIDITY_OFFSET: u32 = ${o(n.validity)}u;`:``}
${n.filterMask?`const SELECTION_OFFSET: u32 = ${o(n.filterMask)}u;`:``}
${a?`const CANDIDATE_INDEX_OFFSET: u32 = ${o(a.keys)}u;\nconst CANDIDATE_INDEX_MASK: u32 = ${a.capacity-1}u;\nconst CANDIDATE_INDEX_CAPACITY: u32 = ${a.capacity}u;\nconst CANDIDATE_STATISTICS_OFFSET: u32 = ${o(a.statistics)}u;\nconst CANDIDATE_ID_OFFSET: u32 = ${o(t.candidateIds)}u;\nconst CANDIDATE_ID_COUNT: u32 = ${t.candidateIds.length}u;`:t.candidateIds?`const CANDIDATE_ID_OFFSET: u32 = ${o(t.candidateIds)}u;\nconst CANDIDATE_ID_COUNT: u32 = ${t.candidateIds.length}u;`:``}
@group(0) @binding(auto) var<storage, read> datasetValues: array<f32>;
@group(0) @binding(auto) var<storage, read_write> eligibleSourceIds: array<u32>;
${n.sourceRowIds?`@group(0) @binding(auto) var<storage, read> sourceRowIds: array<u32>;`:``}
${n.validity?`@group(0) @binding(auto) var<storage, read> sourceValidity: array<u32>;`:``}
${n.filterMask?`@group(0) @binding(auto) var<storage, read> selectionMask: array<u32>;`:``}
${a?`@group(0) @binding(auto) var<storage, read> candidateIndexKeys: array<u32>;
@group(0) @binding(auto) var<storage, read> candidateIndexStatistics: array<u32>;
@group(0) @binding(auto) var<storage, read> candidateIds: array<u32>;`:t.candidateIds?`@group(0) @binding(auto) var<storage, read> candidateIds: array<u32>;`:``}

${V()}
${a?`fn hashCandidateKey(key: u32) -> u32 {
  var value = key;
  value = (value ^ (value >> 16u)) * 0x7feb352du;
  value = (value ^ (value >> 15u)) * 0x846ca68bu;
  return value ^ (value >> 16u);
}`:``}

@compute @workgroup_size(${f})
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${z(s,n.rowCount,e)}
  if (index >= ROW_COUNT) { return; }
  let sourceId = ${n.sourceRowIds?`sourceRowIds[SOURCE_ID_OFFSET + index]`:`SOURCE_ROW_OFFSET + index`};
  var eligible = sourceId != INVALID_ID;
  ${n.validity?`eligible = eligible && sourceValidity[VALIDITY_OFFSET + index] != 0u;`:``}
  ${n.filterMask?`eligible = eligible && selectionMask[SELECTION_OFFSET + index] != 0u;`:``}
  for (var dimension = 0u; dimension < DIMENSIONS; dimension++) {
    if (!isFiniteFloat(datasetValues[DATASET_OFFSET + index * DATASET_STRIDE + dimension])) {
      eligible = false;
    }
  }
  ${a?`var allowed = false;
  if (candidateIndexStatistics[CANDIDATE_STATISTICS_OFFSET + 2u] == 0u) {
    let firstSlot = hashCandidateKey(sourceId) & CANDIDATE_INDEX_MASK;
    for (var probe = 0u; probe < CANDIDATE_INDEX_CAPACITY; probe++) {
      let stored = candidateIndexKeys[CANDIDATE_INDEX_OFFSET + ((firstSlot + probe) & CANDIDATE_INDEX_MASK)];
      if (stored == INVALID_ID) { break; }
      if (stored == sourceId) { allowed = true; break; }
    }
  } else {
    for (var candidateIndex = 0u; candidateIndex < CANDIDATE_ID_COUNT; candidateIndex++) {
      allowed = allowed || candidateIds[CANDIDATE_ID_OFFSET + candidateIndex] == sourceId;
    }
  }
  eligible = eligible && allowed;`:t.candidateIds?`var allowed = false;
  for (var candidateIndex = 0u; candidateIndex < CANDIDATE_ID_COUNT; candidateIndex++) {
    allowed = allowed || candidateIds[CANDIDATE_ID_OFFSET + candidateIndex] == sourceId;
  }
  eligible = eligible && allowed;`:``}
  eligibleSourceIds[ELIGIBLE_OFFSET + index] = select(INVALID_ID, sourceId, eligible);
}`,c,n.rowCount,new Set(Object.keys(c).filter(e=>e!==`eligibleSourceIds`)))}function I(e,t,n,r,i,a,s,c,l){if(!r.candidateCounts)return;let u=`${t.id}-count-candidates-${i}-${a}`,d={eligibleSourceIds:s,queryMetadata:r.rowMetadata,candidateCounts:r.candidateCounts,...c?{queryFilterMask:c}:{}};R(e,u,`
${B(t,r.rowCount)}
const ROW_COUNT: u32 = ${n.rowCount}u;
const ELIGIBLE_OFFSET: u32 = ${o(s)}u;
const QUERY_METADATA_OFFSET: u32 = ${o(r.rowMetadata)}u;
const CANDIDATE_COUNT_OFFSET: u32 = ${o(r.candidateCounts)}u;
${c?`const QUERY_FILTER_OFFSET: u32 = ${o(c)}u;\nconst SOURCE_SPAN: u32 = ${l}u;`:``}
@group(0) @binding(auto) var<storage, read> eligibleSourceIds: array<u32>;
@group(0) @binding(auto) var<storage, read> queryMetadata: array<u32>;
@group(0) @binding(auto) var<storage, read_write> candidateCounts: array<u32>;
${c?`@group(0) @binding(auto) var<storage, read> queryFilterMask: array<u32>;`:``}

@compute @workgroup_size(${f})
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${z(u,r.rowCount,e)}
  if (index >= QUERY_COUNT) { return; }
  let querySourceId = queryMetadata[QUERY_METADATA_OFFSET + index];
  if (querySourceId == INVALID_ID) { return; }
  var count = candidateCounts[CANDIDATE_COUNT_OFFSET + index];
  for (var candidateIndex = 0u; candidateIndex < ROW_COUNT; candidateIndex++) {
    let sourceId = eligibleSourceIds[ELIGIBLE_OFFSET + candidateIndex];
    var accepted = sourceId != INVALID_ID;
    ${t.excludeSelf?`accepted = accepted && sourceId != querySourceId;`:``}
    ${c?`accepted = accepted && queryFilterMask[QUERY_FILTER_OFFSET + index * SOURCE_SPAN + candidateIndex] != 0u;`:``}
    if (accepted) { count++; }
  }
  candidateCounts[CANDIDATE_COUNT_OFFSET + index] = count;
}`,d,r.rowCount,new Set([`eligibleSourceIds`,`queryMetadata`,`queryFilterMask`]))}function L(e,t,n,r,i,a,s,c,l){let u=`${t.id}-search-dataset-${i}-queries-${a}`,d={queryValues:r.values,datasetValues:n.values,eligibleSourceIds:s,queryMetadata:r.rowMetadata,outputIds:r.outputIds,outputScores:r.outputScores,resultCounts:r.resultCounts,...c?{queryFilterMask:c}:{}};R(e,u,`
${B(t,r.rowCount)}
const ROW_COUNT: u32 = ${n.rowCount}u;
const QUERY_OFFSET: u32 = ${o(r.values)}u;
const QUERY_STRIDE: u32 = ${r.rowStride}u;
const DATASET_OFFSET: u32 = ${o(n.values)}u;
const DATASET_STRIDE: u32 = ${n.chunk.rowStride}u;
const ELIGIBLE_OFFSET: u32 = ${o(s)}u;
const QUERY_METADATA_OFFSET: u32 = ${o(r.rowMetadata)}u;
const OUTPUT_ID_OFFSET: u32 = ${o(r.outputIds)}u;
const OUTPUT_SCORE_OFFSET: u32 = ${o(r.outputScores)}u;
const RESULT_COUNT_OFFSET: u32 = ${o(r.resultCounts)}u;
${c?`const QUERY_FILTER_OFFSET: u32 = ${o(c)}u;\nconst SOURCE_SPAN: u32 = ${l}u;`:``}
@group(0) @binding(auto) var<storage, read> queryValues: array<f32>;
@group(0) @binding(auto) var<storage, read> datasetValues: array<f32>;
@group(0) @binding(auto) var<storage, read> eligibleSourceIds: array<u32>;
@group(0) @binding(auto) var<storage, read> queryMetadata: array<u32>;
@group(0) @binding(auto) var<storage, read_write> outputIds: array<u32>;
@group(0) @binding(auto) var<storage, read_write> outputScores: array<f32>;
@group(0) @binding(auto) var<storage, read_write> resultCounts: array<u32>;
${c?`@group(0) @binding(auto) var<storage, read> queryFilterMask: array<u32>;`:``}

${V()}

struct CandidateScore {
  value: f32,
  valid: bool
}

fn candidateScore(queryIndex: u32, candidateIndex: u32) -> CandidateScore {
  var dotProduct = 0.0;
  var queryNorm = 0.0;
  var candidateNorm = 0.0;
  var squaredDistance = 0.0;
  var queryScale = 0.0;
  var candidateScale = 0.0;
  ${t.metric===`inner-product`?`var hasPositiveInfiniteProduct = false;
  var hasNegativeInfiniteProduct = false;`:``}
  for (var dimension = 0u; dimension < DIMENSIONS; dimension++) {
    let queryValue = queryValues[QUERY_OFFSET + queryIndex * QUERY_STRIDE + dimension];
    let candidateValue = datasetValues[DATASET_OFFSET + candidateIndex * DATASET_STRIDE + dimension];
    ${t.metric===`squared-euclidean`?`let delta = queryValue - candidateValue;
    squaredDistance += delta * delta;`:t.metric===`inner-product`?`let componentProduct = queryValue * candidateValue;
    let componentProductBits = bitcast<u32>(componentProduct);
    if ((componentProductBits & 0x7fffffffu) == 0x7f800000u) {
      hasNegativeInfiniteProduct = hasNegativeInfiniteProduct || (componentProductBits & 0x80000000u) != 0u;
      hasPositiveInfiniteProduct = hasPositiveInfiniteProduct || (componentProductBits & 0x80000000u) == 0u;
    }
    dotProduct += componentProduct;`:`queryScale = max(queryScale, abs(queryValue));
    candidateScale = max(candidateScale, abs(candidateValue));`}
  }
  ${t.metric===`squared-euclidean`?`return CandidateScore(squaredDistance, true);`:t.metric===`inner-product`?`return CandidateScore(dotProduct, !(hasPositiveInfiniteProduct && hasNegativeInfiniteProduct));`:`if (queryScale == 0.0 && candidateScale == 0.0) { return CandidateScore(1.0, true); }
  if (queryScale == 0.0 || candidateScale == 0.0) { return CandidateScore(0.0, true); }
  // Clamp divisors so reciprocal-lowering GPU backends never flush them to zero.
  let minimumDivisor = bitcast<f32>(0x00800000u);
  let maximumDivisor = bitcast<f32>(0x7e800000u);
  let queryDivisor = clamp(queryScale, minimumDivisor, maximumDivisor);
  let candidateDivisor = clamp(candidateScale, minimumDivisor, maximumDivisor);
  for (var dimension = 0u; dimension < DIMENSIONS; dimension++) {
    let normalizedQuery = queryValues[QUERY_OFFSET + queryIndex * QUERY_STRIDE + dimension] / queryDivisor;
    let normalizedCandidate = datasetValues[DATASET_OFFSET + candidateIndex * DATASET_STRIDE + dimension] / candidateDivisor;
    dotProduct += normalizedQuery * normalizedCandidate;
    queryNorm += normalizedQuery * normalizedQuery;
    candidateNorm += normalizedCandidate * normalizedCandidate;
  }
  return CandidateScore(dotProduct / (sqrt(queryNorm) * sqrt(candidateNorm)), true);`}
}

fn isBetter(score: f32, sourceId: u32, previousScore: f32, previousId: u32) -> bool {
  if (previousId == INVALID_ID) { return true; }
  if (score == previousScore) { return sourceId < previousId; }
  return score ${t.metric===`squared-euclidean`?`<`:`>`} previousScore;
}

@compute @workgroup_size(${f})
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${z(u,r.rowCount,e)}
  if (index >= QUERY_COUNT) { return; }
  let querySourceId = queryMetadata[QUERY_METADATA_OFFSET + index];
  if (querySourceId == INVALID_ID) { return; }
  let queryResultOffset = index * MAX_RESULTS;
  var resultCount = resultCounts[RESULT_COUNT_OFFSET + index];
  for (var candidateIndex = 0u; candidateIndex < ROW_COUNT; candidateIndex++) {
    let sourceId = eligibleSourceIds[ELIGIBLE_OFFSET + candidateIndex];
    if (sourceId == INVALID_ID) { continue; }
    ${t.excludeSelf?`if (sourceId == querySourceId) { continue; }`:``}
    ${c?`if (queryFilterMask[QUERY_FILTER_OFFSET + index * SOURCE_SPAN + candidateIndex] == 0u) { continue; }`:``}
    let candidateScoreResult = candidateScore(index, candidateIndex);
    if (!candidateScoreResult.valid) { continue; }
    let score = candidateScoreResult.value;
    // Finite source values may legitimately overflow a Float32 distance or inner product.
    if ((bitcast<u32>(score) & 0x7fffffffu) > 0x7f800000u) { continue; }

    var insertionIndex = min(resultCount, MAX_RESULTS);
    for (var resultIndex = 0u; resultIndex < resultCount; resultIndex++) {
      let currentId = outputIds[OUTPUT_ID_OFFSET + queryResultOffset + resultIndex];
      let currentScore = outputScores[OUTPUT_SCORE_OFFSET + queryResultOffset + resultIndex];
      if (isBetter(score, sourceId, currentScore, currentId)) {
        insertionIndex = resultIndex;
        break;
      }
    }
    if (insertionIndex >= MAX_RESULTS) { continue; }
    var destinationIndex = min(resultCount, MAX_RESULTS - 1u);
    while (destinationIndex > insertionIndex) {
      let destination = queryResultOffset + destinationIndex;
      let previous = destination - 1u;
      outputIds[OUTPUT_ID_OFFSET + destination] = outputIds[OUTPUT_ID_OFFSET + previous];
      outputScores[OUTPUT_SCORE_OFFSET + destination] = outputScores[OUTPUT_SCORE_OFFSET + previous];
      destinationIndex--;
    }
    outputIds[OUTPUT_ID_OFFSET + queryResultOffset + insertionIndex] = sourceId;
    outputScores[OUTPUT_SCORE_OFFSET + queryResultOffset + insertionIndex] = score;
    resultCount = min(resultCount + 1u, MAX_RESULTS);
  }
  resultCounts[RESULT_COUNT_OFFSET + index] = resultCount;
}`,d,r.rowCount,new Set([`queryValues`,`datasetValues`,`eligibleSourceIds`,`queryMetadata`,`queryFilterMask`]))}function R(t,i,a,o,l,u){let d=Object.entries(o).map(([e,t])=>({buffer:t,usage:u.has(e)?`storage-read`:`storage-read-write`})),p=n(i,l,f,t.device.limits.maxComputeWorkgroupsPerDimension);t.addComputePass({id:i,resources:d,compile:({device:t})=>{let n=new e(t,r(t,{id:i,source:a,shaderLayout:{bindings:Object.keys(o).map((e,t)=>({name:e,type:`storage`,group:0,location:t}))}}));return{encode:({computePass:e,getBuffer:r})=>{let a={};for(let[e,n]of Object.entries(o)){if(s(n).size>t.limits.maxStorageBufferBindingSize)throw Error(`${i} storage binding exceeds maxStorageBufferBindingSize`);a[e]=c(n,r)}let l=a;n.dispatch(e,{bindings:l,x:p.x,y:p.y,z:p.z})},destroy:()=>n.destroy()}}})}function z(e,r,i){let a=n(e,r,f,i.device.limits.maxComputeWorkgroupsPerDimension);return t(a,f)}function B(e,t){return`const INVALID_ID: u32 = 0xffffffffu;
const DIMENSIONS: u32 = ${e.dataset.dimensions}u;
const QUERY_COUNT: u32 = ${t}u;
const MAX_RESULTS: u32 = ${e.k}u;`}function V(){return`fn isFiniteFloat(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}`}export{_ as t};