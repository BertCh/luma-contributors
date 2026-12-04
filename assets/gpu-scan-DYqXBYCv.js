import{n as e}from"./gpu-command-dispatch-metadata-DJKMHSaj.js";import{f as t,o as n}from"./analysis-validation-error-CvcPbFHS.js";import{i as r,n as i,t as a}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{d as o,g as s,m as c,v as l}from"./construction-snapshot-DoJVhTks.js";import{t as u}from"./graph-vector-view-utils-yrbf6rx_.js";import{t as d}from"./gpu-subgroup-utils-QYBHgloD.js";var f=256,p=64;function m(e,t=!1){return t?`portable`:d(e,{requiresSubgroupId:!0})}var h=class{id;input;output;mode;segmentFlags;constructor(e){if(this.id=e.id??`gpu-scan`,this.input=e.input,this.output=e.output,this.mode=e.mode??`exclusive`,this.segmentFlags=e.segmentFlags,x(this.input,`${this.id} input`),x(this.output,`${this.id} output`),this.output.length<this.input.length)throw Error(`${this.id} output must contain at least input.length rows`);if(this.output instanceof t&&this.output.length!==this.input.length)throw Error(`${this.id} vector output length must equal input length`);if(this.segmentFlags){if(x(this.segmentFlags,`${this.id} segmentFlags`),this.segmentFlags.length<this.input.length)throw Error(`${this.id} segmentFlags must contain at least input.length rows`);if(this.segmentFlags instanceof t&&this.segmentFlags.length!==this.input.length)throw Error(`${this.id} vector segmentFlags length must equal input length`);let e=new Set(S(this.output).map(e=>e.buffer));if(S(this.segmentFlags).some(t=>e.has(t.buffer)))throw Error(`${this.id} segmentFlags and output must use separate buffers`)}}getCommandNodes(e){let t=[];return t.push(...g(this,e,e.device.limits.maxComputeWorkgroupsPerDimension)),t}};function g(e,t,n){let r=[];C(t,e.input,e.id),C(t,e.output,e.id),e.segmentFlags&&C(t,e.segmentFlags,e.id);let i=_(t,e.output,e.input.length),a=e.segmentFlags?_(t,e.segmentFlags,e.input.length):void 0,o=a?u(t,[e.input,i,a]):u(t,[e.input,i]);return r.push(...v(t,{id:e.id,inputChunks:o.map(e=>e[0]),outputChunks:o.map(e=>e[1]),segmentFlagChunks:a?o.map(e=>e[2]):void 0,isVector:o.length>1,mode:e.mode},n)),r}function _(e,n,r){return n.length===r||n instanceof t?n:e.createDataView(n.buffer,{format:n.format,length:r,byteOffset:n.byteOffset,byteStride:n.byteStride,rowByteLength:n.rowByteLength})}function v(e,t,n){let r=[],i=t.inputChunks,a=t.outputChunks,s=t.segmentFlagChunks,c=i.map((e,t)=>({chunkIndex:t,input:e,output:a[t],segmentFlags:s?.[t]})).filter(e=>e.input.length>0);if(c.length===0)return r;if(c.length===1){let i=c[0];return r.push(...y(e,{id:t.isVector?`${t.id}-chunk-${i.chunkIndex}`:t.id,input:i.input,output:i.output,mode:t.mode,segmentFlags:i.segmentFlags,maxComputeWorkgroupsPerDimension:n})),r}let l=o(e,`${t.id}-chunk-totals`,`uint32`,c.length),u=o(e,`${t.id}-chunk-offsets`,`uint32`,c.length),d=s?o(e,`${t.id}-chunk-segment-flags`,`uint32`,c.length):void 0,f=s?c.map(n=>o(e,`${t.id}-chunk-${n.chunkIndex}-segment-prefixes`,`uint32`,n.input.length)):void 0;for(let[i,a]of c.entries())r.push(...y(e,{id:`${t.id}-chunk-${a.chunkIndex}`,input:a.input,output:a.output,mode:t.mode,segmentFlags:a.segmentFlags,outputSegmentPrefixes:f?.[i],finalSum:b(e,l,i),finalSegmentFlag:d?b(e,d,i):void 0,maxComputeWorkgroupsPerDimension:n}));r.push(...y(e,{id:`${t.id}-chunk-carries`,input:l,output:u,mode:`exclusive`,segmentFlags:d,segmentSummaryInput:!!d,maxComputeWorkgroupsPerDimension:n}));for(let[i,a]of c.entries())r.push(...D(e,{id:`${t.id}-chunk-${a.chunkIndex}-add-carry`,output:a.output,offsets:u,length:a.output.length,offsetIndex:i,segmentPrefixes:f?.[i],dispatchLayout:O(a.output.length,n)}));return r}function y(e,t){let n=[];if(t.input.length===0)return n;let r=[],i=t.input,a=t.output,s=t.segmentFlags,c=t.input.length,l=0;for(;;){let u=Math.ceil(c/f),d,p;u>1&&(d=o(e,`${t.id}-level-${l}-block-sums`,`uint32`,u),s&&(p=o(e,`${t.id}-level-${l}-block-segment-flags`,`uint32`,u)));let m=s?l===0&&t.outputSegmentPrefixes?t.outputSegmentPrefixes:u>1||l>0?o(e,`${t.id}-level-${l}-segment-prefixes`,`uint32`,c):void 0:void 0;if(n.push(...w(e,{id:`${t.id}-level-${l}-scan`,input:i,output:a,mode:l===0?t.mode:`exclusive`,segmentFlags:s,segmentSummaryInput:!!s&&(l>0||t.segmentSummaryInput),segmentPrefixes:m,blockSums:d,blockSegmentFlags:p,finalSum:d?void 0:t.finalSum,finalSegmentFlag:d?void 0:t.finalSegmentFlag,length:c,blockCount:u,dispatchLayout:O(c,t.maxComputeWorkgroupsPerDimension)})),r.push({output:a,length:c,segmentPrefixes:m}),!d)break;let h=o(e,`${t.id}-level-${l}-block-offsets`,`uint32`,u);r[r.length-1].blockOffsets=h,i=d,a=h,s=p,c=u,l++}for(let i=r.length-2;i>=0;i--){let a=r[i],o=r[i+1];n.push(...D(e,{id:`${t.id}-level-${i}-add-offsets`,output:a.output,offsets:a.blockOffsets,length:a.length,segmentPrefixes:a.segmentPrefixes,offsetSegmentPrefixes:o.segmentPrefixes,dispatchLayout:O(a.length,t.maxComputeWorkgroupsPerDimension)}))}return n}function b(e,t,n){return e.createDataView(t.buffer,{format:`uint32`,length:1,byteOffset:t.byteOffset+n*t.rowByteLength})}function x(e,n){let r=e instanceof t?e.data:[e];for(let e of r)l(e,n)}function S(e){return e instanceof t?e.data:[e]}function C(e,n,r){if((n instanceof t?n.data:[n]).some(t=>t.buffer.graph!==e))throw Error(`${r} views must belong to the target graph`)}function w(t,i){let a=[],o=i.blockSums??i.finalSum,l=i.blockSegmentFlags??i.finalSegmentFlag,u=o?`@group(0) @binding(2) var<storage, read_write> sumValues: array<u32>;`:``,d=i.segmentFlags?`@group(0) @binding(3) var<storage, read> segmentFlags: array<u32>;`:``,p=i.segmentPrefixes?`@group(0) @binding(4) var<storage, read_write> segmentPrefixes: array<u32>;`:``,m=l?`@group(0) @binding(5) var<storage, read_write> summarySegmentFlags: array<u32>;`:``,h=i.blockSums?`sumValues[SUM_OFFSET + workgroupIndex] = scratch[255u];`:i.finalSum?`sumValues[SUM_OFFSET] = scratch[255u];`:``,g=i.blockSegmentFlags?`summarySegmentFlags[SUMMARY_SEGMENT_FLAGS_OFFSET + workgroupIndex] = segmentScratch[255u];`:i.finalSegmentFlag?`summarySegmentFlags[SUMMARY_SEGMENT_FLAGS_OFFSET] = segmentScratch[255u];`:``,_=i.segmentFlags?`segmentFlags[SEGMENT_FLAGS_OFFSET + index]`:`0u`,v=i.segmentFlags?`if (lane >= stride) {
      scratch[lane] = select(addend + scratch[lane], scratch[lane], segmentScratch[lane] != 0u);
      segmentScratch[lane] = addendSegment | segmentScratch[lane];
    }`:`if (lane >= stride) {
      scratch[lane] = scratch[lane] + addend;
    }`,y=i.mode===`inclusive`?`scratch[lane]`:`scratch[lane] - inputValue`,b=i.segmentFlags&&i.mode===`exclusive`?`var scannedOutput = 0u;
    if (lane > 0u) {
      scannedOutput = scratch[lane - 1u];
    }
    ${i.segmentSummaryInput?``:`if (inputSegmentFlag != 0u) { scannedOutput = 0u; }`}
    outputValues[OUTPUT_OFFSET + index] = scannedOutput;`:`outputValues[OUTPUT_OFFSET + index] = ${y};`,x=i.segmentPrefixes?i.segmentSummaryInput?`var segmentPrefix = 0u;
    if (lane > 0u) {
      segmentPrefix = segmentScratch[lane - 1u];
    }
    segmentPrefixes[SEGMENT_PREFIXES_OFFSET + index] = segmentPrefix;`:`segmentPrefixes[SEGMENT_PREFIXES_OFFSET + index] = segmentScratch[lane];`:``,S=`
const ELEMENT_COUNT: u32 = ${i.length}u;
const BLOCK_COUNT: u32 = ${i.blockCount}u;
const INPUT_OFFSET: u32 = ${s(i.input)}u;
const OUTPUT_OFFSET: u32 = ${s(i.output)}u;
${o?`const SUM_OFFSET: u32 = ${s(o)}u;`:``}
${i.segmentFlags?`const SEGMENT_FLAGS_OFFSET: u32 = ${s(i.segmentFlags)}u;`:``}
${i.segmentPrefixes?`const SEGMENT_PREFIXES_OFFSET: u32 = ${s(i.segmentPrefixes)}u;`:``}
${l?`const SUMMARY_SEGMENT_FLAGS_OFFSET: u32 = ${s(l)}u;`:``}
@group(0) @binding(0) var<storage, read> inputValues: array<u32>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<u32>;
${u}
${d}
${p}
${m}
var<workgroup> scratch: array<u32, ${f}>;
${i.segmentFlags?`var<workgroup> segmentScratch: array<u32, ${f}>;`:``}

@compute @workgroup_size(${f}) fn main(
  @builtin(local_invocation_index) localInvocationIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  ${k(i.dispatchLayout)}
  if (workgroupIndex >= BLOCK_COUNT) { return; }
  let lane = localInvocationIndex;
  var inputValue = 0u;
  var inputSegmentFlag = 0u;
  if (index < ELEMENT_COUNT) {
    inputValue = inputValues[INPUT_OFFSET + index];
    inputSegmentFlag = ${_};
  }
  scratch[lane] = inputValue;
  ${i.segmentFlags?`segmentScratch[lane] = inputSegmentFlag;`:``}
  workgroupBarrier();

  for (var stride = 1u; stride < ${f}u; stride = stride * 2u) {
    var addend = 0u;
    ${i.segmentFlags?`var addendSegment = 0u;`:``}
    if (lane >= stride) {
      addend = scratch[lane - stride];
      ${i.segmentFlags?`addendSegment = segmentScratch[lane - stride];`:``}
    }
    workgroupBarrier();
    ${v}
    workgroupBarrier();
  }

  if (lane == 255u) {
    ${h}
    ${g}
  }
  if (index < ELEMENT_COUNT) {
    ${b}
    ${x}
  }
}`,C=T(t,!!i.segmentFlags,i.length),w=C===`subgroups`?E(i,o,u):S,D={bindings:[{name:`inputValues`,type:`storage`,group:0,location:0},{name:`outputValues`,type:`storage`,group:0,location:1},...o?[{name:`sumValues`,type:`storage`,group:0,location:2}]:[],...i.segmentFlags?[{name:`segmentFlags`,type:`storage`,group:0,location:3}]:[],...i.segmentPrefixes?[{name:`segmentPrefixes`,type:`storage`,group:0,location:4}]:[],...l?[{name:`summarySegmentFlags`,type:`storage`,group:0,location:5}]:[]]};return a.push(n({id:i.id,kernel:{entryPoint:`main`,workgroupSize:[f,1,1],bindings:D.bindings,source:w},workload:{operation:`GPUScan`,variant:C,commandCount:1,maximumWorkgroupCount:i.dispatchLayout.x*i.dispatchLayout.y*i.dispatchLayout.z,maximumInvocationCount:i.dispatchLayout.x*i.dispatchLayout.y*i.dispatchLayout.z*f,readByteLength:i.length*Uint32Array.BYTES_PER_ELEMENT,writeByteLength:i.length*Uint32Array.BYTES_PER_ELEMENT+i.blockCount*Uint32Array.BYTES_PER_ELEMENT},resources:[{buffer:i.input,usage:`storage-read`},{buffer:i.output,usage:`storage-write`},...o?[{buffer:o,usage:`storage-write`}]:[],...i.segmentFlags?[{buffer:i.segmentFlags,usage:`storage-read`}]:[],...i.segmentPrefixes?[{buffer:i.segmentPrefixes,usage:`storage-write`}]:[],...l?[{buffer:l,usage:`storage-write`}]:[]],compile:({device:e})=>{let t=new r(e,{id:i.id,source:w,shaderLayout:D});return{encode:({computePass:e,getBuffer:n})=>{let r={inputValues:c(i.input,n),outputValues:c(i.output,n)};o&&(r.sumValues=c(o,n)),i.segmentFlags&&(r.segmentFlags=c(i.segmentFlags,n)),i.segmentPrefixes&&(r.segmentPrefixes=c(i.segmentPrefixes,n)),l&&(r.summarySegmentFlags=c(l,n)),t.dispatch(e,{bindings:r,x:i.dispatchLayout.x,y:i.dispatchLayout.y,z:i.dispatchLayout.z})},destroy:()=>t.destroy()}}})),a.map(t=>e(t,[i.dispatchLayout.x,i.dispatchLayout.y,i.dispatchLayout.z]))}function T(e,t,n){let r=m(e.device,t);if(!e.autotuner||t)return r;let i=r===`subgroups`?`portable`:`subgroups`;return e.autotuner.selectKernel({operation:`GPUScan`,workloadSize:n,candidates:[{id:r},{id:i,supported:i===`portable`||m(e.device,!1)===`subgroups`}]}).variant}function E(e,t,n){let r=e.mode===`inclusive`?`blockPrefix`:`blockPrefix - inputValue`,i=e.blockSums?`sumValues[SUM_OFFSET + workgroupIndex] = blockPrefix;`:e.finalSum?`sumValues[SUM_OFFSET] = blockPrefix;`:``,a=Math.floor(4294967295/f)+1;return`
enable subgroups;
requires subgroup_id;

const ELEMENT_COUNT: u32 = ${e.length}u;
const BLOCK_COUNT: u32 = ${e.blockCount}u;
const INPUT_OFFSET: u32 = ${s(e.input)}u;
const OUTPUT_OFFSET: u32 = ${s(e.output)}u;
${t?`const SUM_OFFSET: u32 = ${s(t)}u;`:``}
@group(0) @binding(0) var<storage, read> inputValues: array<u32>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<u32>;
${n}
var<workgroup> subgroupOffsets: array<u32, ${p}>;

@compute @workgroup_size(${f}) fn main(
  @builtin(subgroup_invocation_id) subgroupInvocationId: u32,
  @builtin(subgroup_size) subgroupSize: u32,
  @builtin(subgroup_id) subgroupId: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  let workgroupIndex = (workgroupId.z * ${e.dispatchLayout.y}u + workgroupId.y) * ${e.dispatchLayout.x}u + workgroupId.x;
  if (workgroupIndex >= ${a}u || workgroupIndex >= BLOCK_COUNT) { return; }
  let lane = subgroupId * subgroupSize + subgroupInvocationId;
  let index = workgroupIndex * ${f}u + lane;
  var inputValue = 0u;
  if (index < ELEMENT_COUNT) {
    inputValue = inputValues[INPUT_OFFSET + index];
  }

  let subgroupPrefix = subgroupInclusiveAdd(inputValue);
  if (subgroupInvocationId == subgroupSize - 1u) {
    subgroupOffsets[subgroupId] = subgroupPrefix;
  }
  workgroupBarrier();

  let subgroupCount = ${f}u / subgroupSize;
  if (lane == 0u) {
    var runningOffset = 0u;
    for (var subgroupIndex = 0u; subgroupIndex < subgroupCount; subgroupIndex++) {
      let subgroupSum = subgroupOffsets[subgroupIndex];
      subgroupOffsets[subgroupIndex] = runningOffset;
      runningOffset = runningOffset + subgroupSum;
    }
  }
  workgroupBarrier();

  let blockPrefix = subgroupOffsets[subgroupId] + subgroupPrefix;
  if (lane == 255u) {
    ${i}
  }
  if (index < ELEMENT_COUNT) {
    outputValues[OUTPUT_OFFSET + index] = ${r};
  }
}`}function D(t,i){let a=[],o=i.offsetIndex===void 0?`index / ${f}u`:`${i.offsetIndex}u`,l=`
const ELEMENT_COUNT: u32 = ${i.length}u;
const OUTPUT_OFFSET: u32 = ${s(i.output)}u;
const OFFSETS_OFFSET: u32 = ${s(i.offsets)}u;
${i.segmentPrefixes?`const SEGMENT_PREFIXES_OFFSET: u32 = ${s(i.segmentPrefixes)}u;`:``}
${i.offsetSegmentPrefixes?`const OFFSET_SEGMENT_PREFIXES_OFFSET: u32 = ${s(i.offsetSegmentPrefixes)}u;`:``}
@group(0) @binding(0) var<storage, read_write> outputValues: array<u32>;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
${i.segmentPrefixes?`@group(0) @binding(2) var<storage, ${i.offsetSegmentPrefixes?`read_write`:`read`}> segmentPrefixes: array<u32>;`:``}
${i.offsetSegmentPrefixes?`@group(0) @binding(3) var<storage, read> offsetSegmentPrefixes: array<u32>;`:``}

@compute @workgroup_size(${f}) fn main(
  @builtin(local_invocation_index) localInvocationIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  ${k(i.dispatchLayout)}
  if (index < ELEMENT_COUNT) {
    ${i.offsetSegmentPrefixes?`let offsetSegmentPrefix = offsetSegmentPrefixes[OFFSET_SEGMENT_PREFIXES_OFFSET + ${o}];`:``}
    ${i.segmentPrefixes?`let segmentPrefix = segmentPrefixes[SEGMENT_PREFIXES_OFFSET + index];
    if (segmentPrefix == 0u) {`:``}
      outputValues[OUTPUT_OFFSET + index] = outputValues[OUTPUT_OFFSET + index] + offsets[OFFSETS_OFFSET + ${o}];
    ${i.segmentPrefixes?`}`:``}
    ${i.segmentPrefixes&&i.offsetSegmentPrefixes?`segmentPrefixes[SEGMENT_PREFIXES_OFFSET + index] = segmentPrefix | offsetSegmentPrefix;`:``}
  }
}`,u={bindings:[{name:`outputValues`,type:`storage`,group:0,location:0},{name:`offsets`,type:`storage`,group:0,location:1},...i.segmentPrefixes?[{name:`segmentPrefixes`,type:`storage`,group:0,location:2}]:[],...i.offsetSegmentPrefixes?[{name:`offsetSegmentPrefixes`,type:`storage`,group:0,location:3}]:[]]};return a.push(n({id:i.id,kernel:{entryPoint:`main`,workgroupSize:[f,1,1],bindings:u.bindings,source:l},workload:{operation:`GPUScan`,commandCount:1,maximumWorkgroupCount:i.dispatchLayout.x*i.dispatchLayout.y*i.dispatchLayout.z,maximumInvocationCount:i.dispatchLayout.x*i.dispatchLayout.y*i.dispatchLayout.z*f,readByteLength:i.length*Uint32Array.BYTES_PER_ELEMENT*2,writeByteLength:i.length*Uint32Array.BYTES_PER_ELEMENT},resources:[{buffer:i.output,usage:`storage-read-write`},{buffer:i.offsets,usage:`storage-read`},...i.segmentPrefixes?[{buffer:i.segmentPrefixes,usage:i.offsetSegmentPrefixes?`storage-read-write`:`storage-read`}]:[],...i.offsetSegmentPrefixes?[{buffer:i.offsetSegmentPrefixes,usage:`storage-read`}]:[]],compile:({device:e})=>{let t=new r(e,{id:i.id,source:l,shaderLayout:u});return{encode:({computePass:e,getBuffer:n})=>{let r={outputValues:c(i.output,n),offsets:c(i.offsets,n)};i.segmentPrefixes&&(r.segmentPrefixes=c(i.segmentPrefixes,n)),i.offsetSegmentPrefixes&&(r.offsetSegmentPrefixes=c(i.offsetSegmentPrefixes,n)),t.dispatch(e,{bindings:r,x:i.dispatchLayout.x,y:i.dispatchLayout.y,z:i.dispatchLayout.z})},destroy:()=>t.destroy()}}})),a.map(t=>e(t,[i.dispatchLayout.x,i.dispatchLayout.y,i.dispatchLayout.z]))}function O(e,t){return a(`GPUScan`,e,f,t)}function k(e){return i(e,f)}export{g as n,h as t};