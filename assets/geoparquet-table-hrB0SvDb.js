import{rt as e}from"./dist-DkmyNt-b.js";import{f as t,o as n,p as r,r as i}from"./analysis-validation-error-CvcPbFHS.js";import{i as a,n as o,t as s}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{d as c,f as l,g as u,m as d,n as f,p,v as m}from"./construction-snapshot-DoJVhTks.js";import{n as h,t as g}from"./graph-vector-view-utils-yrbf6rx_.js";import{t as _}from"./gpu-scan-DYqXBYCv.js";import{t as v}from"./gpu-uint32-gather-BYA6opaB.js";import{t as y}from"./gpu-uint64-scan--vn3YvRq.js";import{C as b,I as x,M as ee,N as S,_ as C,i as w,j as te,v as ne}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as re}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as ie}from"./gpu-flag-offsets-CldO7WWq.js";import{C as ae,d as T,s as E,t as oe}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as D}from"./define-run-CmSjKmXo.js";import{M as O,N as k}from"./pointer-overlay-BrluZLp7.js";import{Vh as A}from"./entry-preview-BpX85BBF.js";var j=256,M=class{id;props;constructor(e){this.id=e.id??`gpu-byte-range-gather`,this.props=Object.freeze({...e,id:this.id});for(let[t,n]of Object.entries({source:e.source,sourceOffsets:e.sourceOffsets,lengths:e.lengths,outputOffsets:e.outputOffsets,output:e.output}))for(let e of h(n))m(e,`${this.id} ${t}`);if(e.sourceOffsets.length!==e.lengths.length||e.lengths.length!==e.outputOffsets.length)throw Error(`${this.id} metadata views must have matching lengths`);for(let[t,n]of Object.entries({sourceByteLength:e.sourceByteLength,outputByteCapacity:e.outputByteCapacity}))if(!Number.isSafeInteger(n)||n<0||n>4294967295)throw Error(`${this.id} ${t} must be a non-negative uint32`);if(e.source.length*4<e.sourceByteLength||e.output.length*4<e.outputByteCapacity)throw Error(`${this.id} byte capacity exceeds its packed view`);let t=new Set([e.source,e.sourceOffsets,e.lengths,e.outputOffsets].flatMap(e=>h(e).map(e=>e.buffer))),n=h(e.output);for(let[e,r]of n.entries()){if(t.has(r.buffer))throw Error(`${this.id} output must use separate buffers from source and metadata`);if(n.slice(0,e).some(e=>l(e,r)))throw Error(`${this.id} output chunks must not overlap`)}}getCommandNodes(e){let t=[],n=this.props;for(let t of[n.source,n.sourceOffsets,n.lengths,n.outputOffsets,n.output])if(h(t).some(t=>t.buffer.graph!==e))throw Error(`${this.id} views must belong to the target graph`);if(n.outputByteCapacity===0||n.lengths.length===0)return t;let i=g(e,[n.sourceOffsets,n.lengths,n.outputOffsets]),a=p(e,n.source,Math.ceil(n.sourceByteLength/4)),o=r(h(a)).filter(e=>e.length),s=p(e,n.output,Math.ceil(n.outputByteCapacity/4)),c=r(h(s)).filter(e=>e.length);for(let[r,a]of c.entries()){let s=o.length?o:[void 0],l=o.length?i:[void 0];for(let[i,o]of l.entries())for(let[u,d]of s.entries()){let f=c.length*l.length*s.length===1?this.id:`${this.id}-output-${r}-ranges-${i}-source-${u}`;t.push(N(e,{id:f,source:d?.data,sourceByteOffset:(d?.offset??0)*4,sourceByteLength:n.sourceByteLength,ranges:o,output:a.data,outputByteOffset:a.offset*4,outputByteCapacity:n.outputByteCapacity,initialize:i===0&&u===0}))}}return t}};function N(e,t){let r=s(`GPUByteRangeGather`,t.output.length,j,e.device.limits.maxComputeWorkgroupsPerDimension),i=t.source&&t.ranges?[{name:`sourceWords`,view:t.source},{name:`sourceOffsets`,view:t.ranges[0]},{name:`lengths`,view:t.ranges[1]},{name:`outputOffsets`,view:t.ranges[2]}]:[];return n({id:t.id,workload:{operation:`GPUByteRangeGather`,commandCount:1,maximumWorkgroupCount:r.x*r.y*r.z,maximumInvocationCount:r.x*r.y*r.z*j,readByteLength:i.reduce((e,t)=>e+t.view.length*4,0)+(t.initialize?0:t.output.length*4),writeByteLength:t.output.length*4},resources:[...i.map(e=>({buffer:e.view,usage:`storage-read`})),{buffer:t.output,usage:t.initialize?`storage-write`:`storage-read-write`}],compile:({device:e})=>{let n=new a(e,{id:t.id,source:se(t,r),shaderLayout:{bindings:[{name:`outputWords`,type:`storage`,group:0,location:0},...i.map((e,t)=>({name:e.name,type:`read-only-storage`,group:0,location:t+1}))]}});return{encode:({computePass:e,getBuffer:a})=>{let o={outputWords:d(t.output,a)};for(let e of i)o[e.name]=d(e.view,a);n.dispatch(e,{bindings:o,x:r.x,y:r.y,z:r.z})},destroy:()=>n.destroy()}}})}function se(e,t){let{source:n,ranges:r,output:i}=e;return`
const WORD_COUNT: u32 = ${i.length}u;
const OUTPUT_BYTE_CAPACITY: u32 = ${e.outputByteCapacity}u;
const OUTPUT_BYTE_OFFSET: u32 = ${e.outputByteOffset}u;
const OUTPUT_OFFSET: u32 = ${u(i)}u;
@group(0) @binding(0) var<storage, read_write> outputWords: array<u32>;
${n&&r?`
const VALUE_COUNT: u32 = ${r[0].length}u;
const SOURCE_BYTE_LENGTH: u32 = ${e.sourceByteLength}u;
const SOURCE_BYTE_OFFSET: u32 = ${e.sourceByteOffset}u;
const SOURCE_CHUNK_LENGTH: u32 = ${Math.min(n.length*4,e.sourceByteLength-e.sourceByteOffset)}u;
const SOURCE_OFFSET: u32 = ${u(n)}u;
const SOURCE_RANGE_OFFSET: u32 = ${u(r[0])}u;
const LENGTH_OFFSET: u32 = ${u(r[1])}u;
const OUTPUT_RANGE_OFFSET: u32 = ${u(r[2])}u;
@group(0) @binding(1) var<storage, read> sourceWords: array<u32>;
@group(0) @binding(2) var<storage, read> sourceOffsets: array<u32>;
@group(0) @binding(3) var<storage, read> lengths: array<u32>;
@group(0) @binding(4) var<storage, read> outputOffsets: array<u32>;

fn readByte(byteIndex: u32) -> u32 {
  var lower = 0u;
  var upper = VALUE_COUNT;
  while (lower < upper) {
    let middle = lower + (upper - lower) / 2u;
    if (outputOffsets[OUTPUT_RANGE_OFFSET + middle] <= byteIndex) {
      lower = middle + 1u;
    } else {
      upper = middle;
    }
  }
  if (lower == 0u) {
    return 0u;
  }
  let rangeIndex = lower - 1u;
  let relative = byteIndex - outputOffsets[OUTPUT_RANGE_OFFSET + rangeIndex];
  let start = sourceOffsets[SOURCE_RANGE_OFFSET + rangeIndex];
  // Check subtraction bounds before adding GPU-provided offsets, so overflow cannot wrap.
  if (relative >= lengths[LENGTH_OFFSET + rangeIndex] || start >= SOURCE_BYTE_LENGTH) {
    return 0u;
  }
  if (relative >= SOURCE_BYTE_LENGTH - start) {
    return 0u;
  }
  let sourceByteIndex = start + relative;
  if (sourceByteIndex < SOURCE_BYTE_OFFSET) {
    return 0u;
  }
  let localByteIndex = sourceByteIndex - SOURCE_BYTE_OFFSET;
  if (localByteIndex >= SOURCE_CHUNK_LENGTH) {
    return 0u;
  }
  let word = sourceWords[SOURCE_OFFSET + localByteIndex / 4u];
  return (word >> ((localByteIndex & 3u) * 8u)) & 255u;
}
`:``}
@compute @workgroup_size(${j})
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${o(t,j)}
  if (index >= WORD_COUNT) {
    return;
  }
  var word = ${e.initialize?`0u`:`outputWords[OUTPUT_OFFSET + index]`};
${n&&r?`
  let byteBase = OUTPUT_BYTE_OFFSET + index * 4u;
  for (var lane = 0u; lane < 4u; lane++) {
    let byteIndex = byteBase + lane;
    if (byteIndex < OUTPUT_BYTE_CAPACITY) {
      word |= readByte(byteIndex) << (lane * 8u);
    }
  }
`:``}
  outputWords[OUTPUT_OFFSET + index] = word;
}`}function ce(e){if(e.length%4!=0)throw Error(`LZ byte spans must contain four words per record`);let t=[],n=0,r=0,i=0,a=0;for(let o=0;o<e.length;o+=4){let s=e[o],c=e[o+1],l=e[o+2],u=e[o+3];if(u===0){t.push(s,c,l,0,0);continue}let d=le(t,s-u,c,u);d?(t.push(s,c,d.literalSourceOffset,d.literalPeriod,0),n++,i+=c):(t.push(s,c,0,0,u),r++,a+=c)}return Object.freeze({descriptors:Uint32Array.from(t),descriptorCount:t.length/5,directCopyCount:n,recursiveCopyCount:r,directCopyByteLength:i,recursiveCopyByteLength:a})}function le(e,t,n,r){let i=ue(e,t);if(i<0)return;let a=i*5,o=e[a],s=e[a+1],c=e[a+2],l=e[a+3];if(e[a+4]!==0)return;let u=t-o;if(!(u+Math.min(n,r)>s)){if(l===0)return{literalSourceOffset:c+u,literalPeriod:n>r?r:0};if(!(u%l!==0||n>r&&r%l!==0))return{literalSourceOffset:c,literalPeriod:l}}}function ue(e,t){let n=0,r=e.length/5;for(;n<r;){let i=n+Math.floor((r-n)/2);e[i*5]<=t?n=i+1:r=i}let i=n-1;if(i<0)return-1;let a=i*5;return t<e[a]+e[a+1]?i:-1}var de=class{id;props;constructor(e){this.id=e.id??`gpu-lz-byte-decompressor`,this.props=Object.freeze({...e,id:this.id}),me(this.props)}getCommandNodes(e){let t=[],n=this.props;for(let t of[n.input,n.descriptors,n.output])if(t.buffer.graph!==e)throw Error(`${this.id} views must belong to the target graph`);if(n.outputByteLength===0)return t;he(e.device,this.id);let r=Math.ceil(n.outputByteLength/4),i=s(`GPULZByteDecompressor`,r,256,e.device.limits.maxComputeWorkgroupsPerDimension);return t.push(...pe(e,n,i)),t}};function fe(e,t){let n=Math.ceil(e.outputByteLength/4);return`const OUTPUT_BYTE_LENGTH: u32 = ${e.outputByteLength}u;
const OUTPUT_WORD_COUNT: u32 = ${n}u;
const DESCRIPTOR_COUNT: u32 = ${e.descriptorCount}u;
const INPUT_OFFSET: u32 = ${u(e.input)}u;
const DESCRIPTOR_OFFSET: u32 = ${u(e.descriptors)}u;
const OUTPUT_OFFSET: u32 = ${u(e.output)}u;
@group(0) @binding(0) var<storage, read> inputWords: array<u32>;
@group(0) @binding(1) var<storage, read> descriptors: array<u32>;
@group(0) @binding(2) var<storage, read_write> outputWords: array<u32>;
fn readInputByte(byteIndex: u32) -> u32 {
  let word = inputWords[INPUT_OFFSET + byteIndex / 4u];
  return (word >> ((byteIndex & 3u) * 8u)) & 255u;
}
fn findDescriptor(outputByteIndex: u32) -> u32 {
  var lowerDescriptorIndex = 0u;
  var upperDescriptorIndex = DESCRIPTOR_COUNT;
  while (lowerDescriptorIndex < upperDescriptorIndex) {
    let middleDescriptorIndex = lowerDescriptorIndex +
      (upperDescriptorIndex - lowerDescriptorIndex) / 2u;
    let descriptorOutputOffset = descriptors[DESCRIPTOR_OFFSET + middleDescriptorIndex * 5u];
    if (descriptorOutputOffset <= outputByteIndex) {
      lowerDescriptorIndex = middleDescriptorIndex + 1u;
    } else {
      upperDescriptorIndex = middleDescriptorIndex;
    }
  }
  return lowerDescriptorIndex - 1u;
}
fn resolveLiteralByte(outputByteIndex: u32, initialDescriptorIndex: u32) -> u32 {
  var sourceOutputByteIndex = outputByteIndex;
  var sourceDescriptorIndex = initialDescriptorIndex;
  for (var depth = 0u; depth < DESCRIPTOR_COUNT; depth++) {
    let descriptorIndex = DESCRIPTOR_OFFSET + sourceDescriptorIndex * 5u;
    let descriptorOutputOffset = descriptors[descriptorIndex];
    let literalSourceOffset = descriptors[descriptorIndex + 2u];
    let literalPeriod = descriptors[descriptorIndex + 3u];
    let matchOffset = descriptors[descriptorIndex + 4u];
    var relativeByteIndex = sourceOutputByteIndex - descriptorOutputOffset;
    if (matchOffset == 0u) {
      if (literalPeriod != 0u) {
        relativeByteIndex %= literalPeriod;
      }
      return readInputByte(literalSourceOffset + relativeByteIndex);
    }
    sourceOutputByteIndex = descriptorOutputOffset - matchOffset + relativeByteIndex % matchOffset;
    sourceDescriptorIndex = findDescriptor(sourceOutputByteIndex);
  }
  return 0u;
}
@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${o(t,256)}
  let outputWordIndex = index;
  if (outputWordIndex >= OUTPUT_WORD_COUNT) { return; }
  var outputWord = 0u;
  var descriptorIndex = findDescriptor(outputWordIndex * 4u);
  for (var byteLane = 0u; byteLane < 4u; byteLane++) {
    let outputByteIndex = outputWordIndex * 4u + byteLane;
    if (outputByteIndex < OUTPUT_BYTE_LENGTH) {
      if (descriptorIndex + 1u < DESCRIPTOR_COUNT &&
          descriptors[DESCRIPTOR_OFFSET + (descriptorIndex + 1u) * 5u] <= outputByteIndex) {
        descriptorIndex += 1u;
      }
      outputWord |= resolveLiteralByte(outputByteIndex, descriptorIndex) << (byteLane * 8u);
    }
  }
  outputWords[OUTPUT_OFFSET + outputWordIndex] = outputWord;
}`}function pe(e,t,r){let i=[],o=fe(t,r),s=Math.ceil(t.outputByteLength/4),c=Math.ceil(s/256);return i.push(n({id:t.id??`gpu-lz-byte-decompressor`,workload:{operation:`GPULZByteDecompressor`,commandCount:1,maximumWorkgroupCount:c,maximumInvocationCount:c*256,readByteLength:t.inputByteLength+t.descriptorCount*5*Uint32Array.BYTES_PER_ELEMENT,writeByteLength:t.outputByteLength},resources:[{buffer:t.input,usage:`storage-read`},{buffer:t.descriptors,usage:`storage-read`},{buffer:t.output,usage:`storage-write`}],compile:({device:e})=>{let n=new a(e,{id:t.id,source:o,shaderLayout:{bindings:[{name:`inputWords`,type:`read-only-storage`,group:0,location:0},{name:`descriptors`,type:`read-only-storage`,group:0,location:1},{name:`outputWords`,type:`storage`,group:0,location:2}]}});return{encode:({computePass:e,getBuffer:i})=>{let a={inputWords:d(t.input,i),descriptors:d(t.descriptors,i),outputWords:d(t.output,i)};n.dispatch(e,{bindings:a,x:r.x,y:r.y,z:r.z})},destroy:()=>n.destroy()}}})),i}function me(e){m(e.input,`${e.id} input`),m(e.descriptors,`${e.id} descriptors`),m(e.output,`${e.id} output`);for(let[t,n]of Object.entries({inputByteLength:e.inputByteLength,outputByteLength:e.outputByteLength,descriptorCount:e.descriptorCount}))if(!Number.isSafeInteger(n)||n<0||n>4294967295)throw Error(`${e.id} ${t} must be a non-negative uint32`);if(e.outputByteLength>0&&e.descriptorCount===0)throw Error(`${e.id} requires descriptors for non-empty output`);if(e.input.length*4<e.inputByteLength)throw Error(`${e.id} input is shorter than inputByteLength`);if(e.descriptors.length<e.descriptorCount*5)throw Error(`${e.id} descriptors is shorter than descriptorCount`);if(e.output.length*4<e.outputByteLength)throw Error(`${e.id} output is shorter than outputByteLength`);if(e.output.buffer===e.input.buffer||e.output.buffer===e.descriptors.buffer)throw Error(`${e.id} output must use a separate buffer`)}function he(e,t){if(e.type!==`webgpu`||e.limits.maxComputeInvocationsPerWorkgroup<256||e.limits.maxComputeWorkgroupSizeX<256)throw Error(`${t} requires WebGPU with 256-invocation compute workgroups`)}var ge=class{id;props;stats;constructor(e){this.id=e.id??`gpu-lz-byte-batch-decompressor`,this.props=Object.freeze({...e,id:this.id}),be(this.props);let t=Math.ceil(e.maximumOutputWordCount/256);this.stats=Object.freeze({jobCount:e.jobCount,outputByteLength:e.outputByteLength,maximumOutputWordCount:e.maximumOutputWordCount,workgroupsPerJob:t,dispatchedWorkgroupCount:t*e.jobCount})}getCommandNodes(e){let t=[];for(let[t,n]of Object.entries({upload:this.props.upload,jobs:this.props.jobs,output:this.props.output}))if(n.buffer.graph!==e)throw Error(`${this.id} ${t} belongs to a different GPUCommandGraph`);if(this.props.jobCount===0)return t;let n=ye(this.props,e.device);return t.push(...ve(e,this,n)),t}};function _e(e,t){let n=e.props.jobs.byteOffset/Uint32Array.BYTES_PER_ELEMENT;return`const JOB_COUNT: u32 = ${e.props.jobCount}u;
const JOB_WORD_OFFSET: u32 = ${n}u;
const DISPATCH_X: u32 = ${t.x}u;

@group(0) @binding(0) var<storage, read> uploadWords: array<u32>;
@group(0) @binding(1) var<storage, read_write> outputWords: array<u32>;

fn readUploadedByte(byteIndex: u32) -> u32 {
  let word = uploadWords[byteIndex / 4u];
  return (word >> ((byteIndex & 3u) * 8u)) & 255u;
}

fn findDescriptor(jobOffset: u32, outputByteIndex: u32) -> u32 {
  let descriptorWordOffset = uploadWords[jobOffset + 1u];
  let descriptorCount = uploadWords[jobOffset + 4u];
  var lowerDescriptorIndex = 0u;
  var upperDescriptorIndex = descriptorCount;
  while (lowerDescriptorIndex < upperDescriptorIndex) {
    let middleDescriptorIndex = lowerDescriptorIndex +
      (upperDescriptorIndex - lowerDescriptorIndex) / 2u;
    let descriptorOutputOffset =
      uploadWords[descriptorWordOffset + middleDescriptorIndex * 5u];
    if (descriptorOutputOffset <= outputByteIndex) {
      lowerDescriptorIndex = middleDescriptorIndex + 1u;
    } else {
      upperDescriptorIndex = middleDescriptorIndex;
    }
  }
  return lowerDescriptorIndex - 1u;
}

fn resolveLiteralByte(jobOffset: u32, outputByteIndex: u32, initialDescriptorIndex: u32) -> u32 {
  let inputByteOffset = uploadWords[jobOffset];
  let descriptorWordOffset = uploadWords[jobOffset + 1u];
  let descriptorCount = uploadWords[jobOffset + 4u];
  var sourceOutputByteIndex = outputByteIndex;
  var sourceDescriptorIndex = initialDescriptorIndex;
  for (var depth = 0u; depth < descriptorCount; depth++) {
    let descriptorIndex = descriptorWordOffset + sourceDescriptorIndex * 5u;
    let descriptorOutputOffset = uploadWords[descriptorIndex];
    let literalSourceOffset = uploadWords[descriptorIndex + 2u];
    let literalPeriod = uploadWords[descriptorIndex + 3u];
    let matchOffset = uploadWords[descriptorIndex + 4u];
    var relativeByteIndex = sourceOutputByteIndex - descriptorOutputOffset;
    if (matchOffset == 0u) {
      if (literalPeriod != 0u) {
        relativeByteIndex %= literalPeriod;
      }
      return readUploadedByte(inputByteOffset + literalSourceOffset + relativeByteIndex);
    }
    sourceOutputByteIndex = descriptorOutputOffset - matchOffset + relativeByteIndex % matchOffset;
    sourceDescriptorIndex = findDescriptor(jobOffset, sourceOutputByteIndex);
  }
  return 0u;
}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  let jobIndex = workgroupId.y;
  if (jobIndex >= JOB_COUNT) { return; }
  let jobOffset = JOB_WORD_OFFSET + jobIndex * 8u;
  let outputByteOffset = uploadWords[jobOffset + 2u];
  let outputByteLength = uploadWords[jobOffset + 3u];
  let outputWordIndex =
    ((workgroupId.z * DISPATCH_X + workgroupId.x) * 256u) +
    localInvocationIndex;
  let outputWordCount = (outputByteLength + 3u) / 4u;
  if (outputWordIndex >= outputWordCount) { return; }

  var outputWord = 0u;
  let outputByteBase = outputWordIndex * 4u;
  var descriptorIndex = findDescriptor(jobOffset, outputByteBase);
  for (var byteLane = 0u; byteLane < 4u; byteLane++) {
    let outputByteIndex = outputByteBase + byteLane;
    if (outputByteIndex < outputByteLength) {
      let descriptorWordOffset = uploadWords[jobOffset + 1u];
      let descriptorCount = uploadWords[jobOffset + 4u];
      if (descriptorIndex + 1u < descriptorCount &&
          uploadWords[descriptorWordOffset + (descriptorIndex + 1u) * 5u] <= outputByteIndex) {
        descriptorIndex += 1u;
      }
      outputWord |= resolveLiteralByte(jobOffset, outputByteIndex, descriptorIndex) <<
        (byteLane * 8u);
    }
  }
  outputWords[(outputByteOffset / 4u) + outputWordIndex] = outputWord;
}`}function ve(e,t,r){let i=[],o=_e(t,r);return i.push(n({id:t.id,workload:{operation:`GPULZByteBatchDecompressor`,commandCount:1,maximumWorkgroupCount:t.stats.dispatchedWorkgroupCount,maximumInvocationCount:t.stats.dispatchedWorkgroupCount*256,readByteLength:t.props.upload.length*Uint32Array.BYTES_PER_ELEMENT,writeByteLength:t.props.outputByteLength},resources:[{buffer:t.props.upload,usage:`storage-read`},{buffer:t.props.output,usage:`storage-write`}],compile:({device:e})=>{let n=new a(e,{id:t.id,source:o,shaderLayout:{bindings:[{name:`uploadWords`,type:`read-only-storage`,group:0,location:0},{name:`outputWords`,type:`storage`,group:0,location:1}]}});return{encode:({computePass:e,getBuffer:i})=>{let a={uploadWords:d(t.props.upload,i),outputWords:d(t.props.output,i)};n.dispatch(e,{bindings:a,x:r.x,y:r.y,z:r.z})},destroy:()=>n.destroy()}}})),i}function ye(e,t){if(t.type!==`webgpu`||t.limits.maxComputeInvocationsPerWorkgroup<256||t.limits.maxComputeWorkgroupSizeX<256)throw Error(`${e.id} requires WebGPU with 256-invocation compute workgroups`);let n=t.limits.maxComputeWorkgroupsPerDimension,r=Math.ceil(e.maximumOutputWordCount/256),i=Math.min(r,n),a=Math.ceil(r/n);if(e.jobCount>n||a>n)throw Error(`${e.id} batch exceeds WebGPU dispatch dimensions`);return Object.freeze({x:i,y:e.jobCount,z:a})}function be(e){m(e.upload,`${e.id} upload`),m(e.jobs,`${e.id} jobs`),m(e.output,`${e.id} output`);for(let[t,n]of Object.entries({jobCount:e.jobCount,outputByteLength:e.outputByteLength,maximumOutputWordCount:e.maximumOutputWordCount}))if(!Number.isSafeInteger(n)||n<0||n>4294967295)throw Error(`${e.id} ${t} must be a non-negative uint32`);if(e.jobCount>0&&e.maximumOutputWordCount===0)throw Error(`${e.id} non-empty jobs require output words`);if(e.upload.byteOffset!==0)throw Error(`${e.id} upload must begin at byte offset zero`);if(e.jobs.buffer!==e.upload.buffer)throw Error(`${e.id} jobs must be stored inside upload`);if(e.output.buffer===e.upload.buffer)throw Error(`${e.id} output must use a separate buffer`);if(e.jobs.length<e.jobCount*8)throw Error(`${e.id} jobs view is shorter than jobCount`);if(e.output.length*Uint32Array.BYTES_PER_ELEMENT<e.outputByteLength)throw Error(`${e.id} output is shorter than outputByteLength`)}var P=256,xe=class{id;props;constructor(e){this.id=e.id??`gpu-segment-offsets`,this.props=Object.freeze({...e,id:this.id}),Ee(this.props)}getCommandNodes(e){let t=[];for(let t of[...F(this.props.elementFlags),...F(this.props.elementOffsets),...F(this.props.segmentStartFlags),...F(this.props.segmentIndices),this.props.segmentOffsets,this.props.segmentCount])if(t.buffer.graph!==e)throw Error(`${this.id} views must belong to the target graph`);if(this.props.elementFlags.length===0)return t.push(...Se(e,this.props)),t;let n=this.props.elementFlags.length,r=p(e,this.props.elementOffsets,n),i=p(e,this.props.segmentStartFlags,n),a=p(e,this.props.segmentIndices,n);t.push(...new _({id:`${this.id}-segment-indices`,input:i,output:a,mode:`exclusive`}).getCommandNodes(e));let o=g(e,[this.props.elementFlags,r,i,a]);for(let[n,r]of o.entries())t.push(...Ce(e,{...this.props,id:`${this.id}-chunk-${n}`,elementFlags:r[0],elementOffsets:r[1],segmentStartFlags:r[2],segmentIndices:r[3]}));let s=o[o.length-1];return t.push(...we(e,{...this.props,elementFlags:s[0],elementOffsets:s[1],segmentStartFlags:s[2],segmentIndices:s[3]})),t}};function Se(e,t){let n=[],r=`const SEGMENT_OFFSETS_OFFSET: u32 = ${u(t.segmentOffsets)}u;
const SEGMENT_COUNT_OFFSET: u32 = ${u(t.segmentCount)}u;
@group(0) @binding(0) var<storage, read_write> segmentOffsets: array<u32>;
@group(0) @binding(1) var<storage, read_write> segmentCount: array<u32>;
@compute @workgroup_size(${P})
fn main(@builtin(local_invocation_index) localInvocationIndex: u32) {
  if (localInvocationIndex > 0u) { return; }
  segmentOffsets[SEGMENT_OFFSETS_OFFSET] = 0u;
  segmentCount[SEGMENT_COUNT_OFFSET] = 0u;
}`;return n.push(...Te(e,`${t.id}-empty`,`GPUSegmentOffsetsEmpty`,r,1,[{name:`segmentOffsets`,view:t.segmentOffsets,usage:`storage-write`},{name:`segmentCount`,view:t.segmentCount,usage:`storage-write`}])),n}function Ce(e,t){let n=[],r=t.elementFlags.length,i=`const LENGTH: u32 = ${r}u;
const ELEMENT_OFFSET: u32 = ${u(t.elementOffsets)}u;
const SEGMENT_START_OFFSET: u32 = ${u(t.segmentStartFlags)}u;
const SEGMENT_INDEX_OFFSET: u32 = ${u(t.segmentIndices)}u;
const SEGMENT_OFFSETS_OFFSET: u32 = ${u(t.segmentOffsets)}u;
@group(0) @binding(0) var<storage, read> segmentStartFlags: array<u32>;
@group(0) @binding(1) var<storage, read> segmentIndices: array<u32>;
@group(0) @binding(2) var<storage, read> elementOffsets: array<u32>;
@group(0) @binding(3) var<storage, read_write> segmentOffsets: array<u32>;
@compute @workgroup_size(${P})
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${o(s(`GPUSegmentOffsetsPublish`,r,P,e.device.limits.maxComputeWorkgroupsPerDimension),P)}
  if (index >= LENGTH) { return; }
  if (segmentStartFlags[SEGMENT_START_OFFSET + index] != 0u) {
    segmentOffsets[SEGMENT_OFFSETS_OFFSET + segmentIndices[SEGMENT_INDEX_OFFSET + index]] =
      elementOffsets[ELEMENT_OFFSET + index];
  }
}`;return n.push(...Te(e,`${t.id}-publish`,`GPUSegmentOffsetsPublish`,i,r,[{name:`segmentStartFlags`,view:t.segmentStartFlags,usage:`storage-read`},{name:`segmentIndices`,view:t.segmentIndices,usage:`storage-read`},{name:`elementOffsets`,view:t.elementOffsets,usage:`storage-read`},{name:`segmentOffsets`,view:t.segmentOffsets,usage:`storage-write`}])),n}function we(e,t){let n=[],r=I(t.elementFlags),i=I(t.elementOffsets),a=I(t.segmentStartFlags),o=I(t.segmentIndices),s=`const LAST_INDEX: u32 = ${r.length-1}u;
const ELEMENT_FLAG_OFFSET: u32 = ${u(r)}u;
const ELEMENT_OFFSET: u32 = ${u(i)}u;
const SEGMENT_START_OFFSET: u32 = ${u(a)}u;
const SEGMENT_INDEX_OFFSET: u32 = ${u(o)}u;
const SEGMENT_OFFSETS_OFFSET: u32 = ${u(t.segmentOffsets)}u;
const SEGMENT_COUNT_OFFSET: u32 = ${u(t.segmentCount)}u;
@group(0) @binding(0) var<storage, read> elementFlags: array<u32>;
@group(0) @binding(1) var<storage, read> elementOffsets: array<u32>;
@group(0) @binding(2) var<storage, read> segmentStartFlags: array<u32>;
@group(0) @binding(3) var<storage, read> segmentIndices: array<u32>;
@group(0) @binding(4) var<storage, read_write> segmentOffsets: array<u32>;
@group(0) @binding(5) var<storage, read_write> segmentCount: array<u32>;
@compute @workgroup_size(${P})
fn main(@builtin(local_invocation_index) localInvocationIndex: u32) {
  if (localInvocationIndex > 0u) { return; }
  let count = segmentIndices[SEGMENT_INDEX_OFFSET + LAST_INDEX] +
    segmentStartFlags[SEGMENT_START_OFFSET + LAST_INDEX];
  let elementCount = elementOffsets[ELEMENT_OFFSET + LAST_INDEX] +
    elementFlags[ELEMENT_FLAG_OFFSET + LAST_INDEX];
  segmentOffsets[SEGMENT_OFFSETS_OFFSET + count] = elementCount;
  segmentCount[SEGMENT_COUNT_OFFSET] = count;
}`;return n.push(...Te(e,`${t.id}-count`,`GPUSegmentOffsetsCount`,s,1,[{name:`elementFlags`,view:r,usage:`storage-read`},{name:`elementOffsets`,view:i,usage:`storage-read`},{name:`segmentStartFlags`,view:a,usage:`storage-read`},{name:`segmentIndices`,view:o,usage:`storage-read`},{name:`segmentOffsets`,view:t.segmentOffsets,usage:`storage-write`},{name:`segmentCount`,view:t.segmentCount,usage:`storage-write`}])),n}function Te(e,t,r,i,o,c){let l=[],u=s(r,o,P,e.device.limits.maxComputeWorkgroupsPerDimension),f=Math.ceil(o/P);return l.push(n({id:t,workload:{operation:r,commandCount:1,maximumWorkgroupCount:f,maximumInvocationCount:f*P,readByteLength:c.filter(e=>e.usage===`storage-read`).length*o*4,writeByteLength:c.filter(e=>e.usage===`storage-write`).length*o*4},resources:c.map(e=>({buffer:e.view,usage:e.usage})),compile:({device:e})=>{let n=new a(e,{id:t,source:i,shaderLayout:{bindings:c.map((e,t)=>({name:e.name,type:e.usage===`storage-read`?`read-only-storage`:`storage`,group:0,location:t}))}});return{encode:({computePass:e,getBuffer:t})=>{let r={};for(let e of c)r[e.name]=d(e.view,t);n.dispatch(e,{bindings:r,x:u.x,y:u.y,z:u.z})},destroy:()=>n.destroy()}}})),l}function Ee(e){let t=e.elementFlags.length;for(let[t,n]of Object.entries({elementFlags:e.elementFlags,elementOffsets:e.elementOffsets,segmentStartFlags:e.segmentStartFlags,segmentIndices:e.segmentIndices}))for(let r of F(n))m(r,`${e.id} ${t}`);m(e.segmentOffsets,`${e.id} segmentOffsets`),m(e.segmentCount,`${e.id} segmentCount`);for(let n of[e.elementOffsets,e.segmentStartFlags,e.segmentIndices])if(n.length<t)throw Error(`${e.id} slot-aligned views must cover every element flag`);if(e.segmentOffsets.length<t+1||e.segmentCount.length<1)throw Error(`${e.id} result views are too short`)}function F(e){return e instanceof t?e.data:[e]}function I(e){let t=F(e);for(let e=t.length-1;e>=0;e--)if(t[e].length>0)return t[e];throw Error(`Non-empty GPUSegmentOffsets input requires a non-empty chunk`)}function De(e,t){switch(e){case`INT32`:case`FLOAT`:return 4;case`INT64`:case`DOUBLE`:return 8;case`INT96`:return 12;case`FIXED_LEN_BYTE_ARRAY`:if(!Number.isSafeInteger(t)||Number(t)<=0)throw Error(`FIXED_LEN_BYTE_ARRAY requires a positive integer typeLength`);return Number(t);case`BOOLEAN`:case`BYTE_ARRAY`:return null}}function Oe(e){let t=[],n=0,r=0;for(;n<e.length;){let i=e[n++],a=ke(e,n,i>>>4),o=a.length;n=a.nextByteOffset;let s=n;if(n+o>e.length)throw Error(`LZ4_RAW literal payload is truncated`);if(n+=o,n===e.length){o>0&&t.push(r,o,s,0),r=Ae(r,o);break}if(n+2>e.length)throw Error(`LZ4_RAW match offset is truncated`);let c=e[n]|e[n+1]<<8;if(n+=2,c===0||c>r+o)throw Error(`LZ4_RAW match offset is outside the decoded prefix`);let l=ke(e,n,i&15),u=l.length+4;n=l.nextByteOffset,o>0&&t.push(r,o,s,0),t.push(r+o,u,0,c),r=Ae(r,o+u)}return Object.freeze({...ce(t),compressedByteLength:e.length,outputByteLength:r})}function ke(e,t,n){let r=n;if(n!==15)return{length:r,nextByteOffset:t};for(;;){if(t>=e.length)throw Error(`LZ4_RAW extended length is truncated`);let n=e[t++];if(r+=n,!Number.isSafeInteger(r)||r>4294967295)throw Error(`LZ4_RAW extended length exceeds uint32`);if(n!==255)return{length:r,nextByteOffset:t}}}function Ae(e,t){let n=e+t;if(!Number.isSafeInteger(n)||n>4294967295)throw Error(`LZ4_RAW output byte length exceeds uint32`);return n}function je(e){let t=Me(e,0),n=t.value,r=t.nextByteOffset,i=0,a=[];for(;r<e.length;){let t=e[r++],o=t&3;if(o===0){let o=Ne(e,r,t>>>2);r=o.nextByteOffset;let s=o.length;if(r+s>e.length)throw Error(`Snappy literal payload is truncated`);Fe(a,i,s,r,0),r+=s,i=Ie(i,s,n);continue}let s=Pe(e,r,t,o);if(r=s.nextByteOffset,s.matchOffset===0||s.matchOffset>i)throw Error(`Snappy copy offset is outside the decoded prefix`);Fe(a,i,s.length,0,s.matchOffset),i=Ie(i,s.length,n)}if(i!==n)throw Error(`Snappy decoded length does not match the preamble`);return Object.freeze({...ce(a),compressedByteLength:e.length,outputByteLength:n})}function Me(e,t){let n=0,r=1;for(let i=0;i<5;i++){if(t>=e.length)throw Error(`Snappy uncompressed length is truncated`);let i=e[t++];if(n+=(i&127)*r,!(i&128)){if(!Number.isSafeInteger(n)||n>4294967295)throw Error(`Snappy uncompressed length exceeds uint32`);return{value:n,nextByteOffset:t}}r*=128}throw Error(`Snappy uncompressed length exceeds five bytes`)}function Ne(e,t,n){if(n<60)return{length:n+1,nextByteOffset:t};let r=n-59;if(t+r>e.length)throw Error(`Snappy literal length is truncated`);let i=0,a=1;for(let n=0;n<r;n++)i+=e[t++]*a,a*=256;return{length:i+1,nextByteOffset:t}}function Pe(e,t,n,r){if(r===1){if(t>=e.length)throw Error(`Snappy one-byte copy offset is truncated`);return{length:4+(n>>>2&7),matchOffset:(n&224)<<3|e[t],nextByteOffset:t+1}}let i=r===2?2:4;if(t+i>e.length)throw Error(`Snappy copy offset is truncated`);let a=0,o=1;for(let n=0;n<i;n++)a+=e[t++]*o,o*=256;return{length:1+(n>>>2),matchOffset:a,nextByteOffset:t}}function Fe(e,t,n,r,i){n>0&&e.push(t,n,r,i)}function Ie(e,t,n){let r=e+t;if(!Number.isSafeInteger(r)||r>n)throw Error(`Snappy elements exceed the declared uncompressed length`);return r}function L(e){let t=0,n=R(e,t),r=Re(n.value,`block size`);t=n.nextByteOffset;let i=R(e,t),a=Re(i.value,`mini-block count`);t=i.nextByteOffset;let o=R(e,t),s=Re(o.value,`value count`);t=o.nextByteOffset;let c=Le(e,t),l=ze(c.value,`first value`);if(t=c.nextByteOffset,r===0||r%128!=0)throw Error(`Parquet delta block size must be a positive multiple of 128`);if(a===0||r%a!==0)throw Error(`Parquet delta mini-block count must divide the block size`);let u=r/a;if(u%32!=0)throw Error(`Parquet delta mini-block value count must be a multiple of 32`);if(s===0)throw Error(`Parquet delta value count must be positive`);let d=[],f=1;for(;f<s;){let n=Le(e,t),r=ze(n.value,`minimum delta`);if(t=n.nextByteOffset,t+a>e.length)throw Error(`Parquet delta mini-block widths are truncated`);let i=e.subarray(t,t+a);t+=a;for(let n of i){let i=Math.min(u,s-f);if(i===0)continue;if(n>32)throw Error(`Parquet INT32 delta mini-block bit width exceeds 32`);let a=u*n/8;if(t+a>e.length)throw Error(`Parquet delta mini-block payload is truncated`);d.push(f,i,t,n,r>>>0),f+=i,t+=a}}return Object.freeze({blockSize:r,miniBlockCount:a,valuesPerMiniBlock:u,valueCount:s,firstValue:l,miniBlockDescriptors:Uint32Array.from(d),descriptorCount:d.length/5,bytesConsumed:t})}function R(e,t){let n=0n;for(let r=0;r<10;r++){if(t>=e.length)throw Error(`Parquet delta varint is truncated`);let i=e[t++];if(n|=BigInt(i&127)<<BigInt(r*7),!(i&128))return{value:n,nextByteOffset:t}}throw Error(`Parquet delta varint exceeds ten bytes`)}function Le(e,t){let n=R(e,t);return{value:n.value>>1n^-(n.value&1n),nextByteOffset:n.nextByteOffset}}function Re(e,t){if(e<0n||e>4294967295n)throw Error(`Parquet delta ${t} exceeds uint32`);return Number(e)}function ze(e,t){if(e<-2147483648n||e>2147483647n)throw Error(`Parquet delta ${t} exceeds INT32`);return Number(e)}function Be(e){let t=0,n=z(e,t),r=He(n.value,`block size`);t=n.nextByteOffset;let i=z(e,t),a=He(i.value,`mini-block count`);t=i.nextByteOffset;let o=z(e,t),s=He(o.value,`value count`);t=o.nextByteOffset;let c=Ve(e,t);if(Ue(c.value,`first value`),t=c.nextByteOffset,r===0||r%128!=0)throw Error(`Parquet delta block size must be a positive multiple of 128`);if(a===0||r%a!==0)throw Error(`Parquet delta mini-block count must divide the block size`);let l=r/a;if(l%32!=0)throw Error(`Parquet delta mini-block value count must be a multiple of 32`);if(s===0)throw Error(`Parquet delta value count must be positive`);let u=[],d=1;for(;d<s;){let n=Ve(e,t);if(Ue(n.value,`minimum delta`),t=n.nextByteOffset,t+a>e.length)throw Error(`Parquet delta mini-block widths are truncated`);let r=e.subarray(t,t+a);t+=a;let i=We(n.value);for(let n of r){let r=Math.min(l,s-d);if(r===0)continue;if(n>64)throw Error(`Parquet INT64 delta mini-block bit width exceeds 64`);let a=l*n/8;if(t+a>e.length)throw Error(`Parquet delta mini-block payload is truncated`);u.push(d,r,t,n,i.low,i.high),d+=r,t+=a}}let f=We(c.value);return Object.freeze({blockSize:r,miniBlockCount:a,valuesPerMiniBlock:l,valueCount:s,firstValueLow:f.low,firstValueHigh:f.high,miniBlockDescriptors:Uint32Array.from(u),descriptorCount:u.length/6,bytesConsumed:t})}function z(e,t){let n=0n;for(let r=0;r<10;r++){if(t>=e.length)throw Error(`Parquet delta varint is truncated`);let i=e[t++];if(n|=BigInt(i&127)<<BigInt(r*7),!(i&128))return{value:n,nextByteOffset:t}}throw Error(`Parquet delta varint exceeds ten bytes`)}function Ve(e,t){let n=z(e,t);return{value:n.value>>1n^-(n.value&1n),nextByteOffset:n.nextByteOffset}}function He(e,t){if(e<0n||e>4294967295n)throw Error(`Parquet delta ${t} exceeds uint32`);return Number(e)}function Ue(e,t){if(e<-9223372036854775808n||e>9223372036854775807n)throw Error(`Parquet delta ${t} exceeds INT64`)}function We(e){let t=BigInt.asUintN(64,e);return{low:Number(t&4294967295n),high:Number(t>>32n)}}function Ge(e){let t=L(e);return Object.freeze({lengthPlan:t,payloadByteOffset:t.bytesConsumed,payloadByteLength:e.length-t.bytesConsumed})}function Ke(e){let t=L(e),n=qe(L(e.subarray(t.bytesConsumed)),t.bytesConsumed);if(t.valueCount!==n.valueCount)throw Error(`Parquet delta byte-array prefix and suffix counts must match`);return Object.freeze({prefixLengthPlan:t,suffixLengthPlan:n,suffixDataByteOffset:n.bytesConsumed,suffixDataByteLength:e.length-n.bytesConsumed})}function qe(e,t){let n=e.miniBlockDescriptors.slice();for(let e=0;e<n.length;e+=5){let r=e+2,i=n[r]+t;if(i>4294967295)throw Error(`Parquet delta byte-array payload offset exceeds uint32`);n[r]=i}let r=e.bytesConsumed+t;if(r>4294967295)throw Error(`Parquet delta byte-array encoded length exceeds uint32`);return Object.freeze({...e,miniBlockDescriptors:n,bytesConsumed:r})}function Je(e,t){if(!Number.isSafeInteger(t)||t<0||t>4294967295)throw Error(`Parquet PLAIN BYTE_ARRAY valueCount must be a non-negative uint32`);let n=new Uint32Array(t),r=new Uint32Array(t),i=new Uint32Array(t),a=0,o=0;for(let s=0;s<t;s++){if(a+4>e.length)throw Error(`Parquet PLAIN BYTE_ARRAY length prefix is truncated`);let t=Ye(e,a);if(a+=4,a+t>e.length)throw Error(`Parquet PLAIN BYTE_ARRAY value is truncated`);if(n[s]=a,r[s]=t,i[s]=o,o+=t,o>4294967295)throw Error(`Parquet PLAIN BYTE_ARRAY output length exceeds uint32`);a+=t}return Object.freeze({sourceOffsets:n,valueLengths:r,valueOffsets:i,valueCount:t,bytesConsumed:a,outputByteLength:o})}function Ye(e,t){return(e[t]|e[t+1]<<8|e[t+2]<<16|e[t+3]<<24)>>>0}function Xe(e,t,n){Qe(t),$e(n);let r=[],i=0,a=0;for(;a<n;){let o=Ze(e,i);i=o.nextByteOffset;let s=o.value%2==1,c=Math.floor(o.value/2);if(c===0)throw Error(`Parquet hybrid run header has a zero run length`);let l=s?c*8:c,u=s?c*t:Math.ceil(t/8);if(!Number.isSafeInteger(u)||i+u>e.length)throw Error(`Parquet hybrid run payload is truncated`);let d=Math.min(l,n-a);r.push(a,d,i,+!!s),a+=d,i+=u}return Object.freeze({runDescriptors:Uint32Array.from(r),runCount:r.length/4,valueCount:n,bytesConsumed:i})}function Ze(e,t){let n=0;for(let r=0;r<5;r++){if(t>=e.length)throw Error(`Parquet hybrid run header is truncated`);let i=e[t++];if(n+=(i&127)*2**(r*7),n>4294967295)throw Error(`Parquet hybrid run header exceeds uint32`);if(!(i&128))return{value:n,nextByteOffset:t}}throw Error(`Parquet hybrid run header exceeds five bytes`)}function Qe(e){if(!Number.isSafeInteger(e)||e<0||e>32)throw Error(`Parquet hybrid bitWidth must be an integer from 0 through 32`)}function $e(e){if(!Number.isSafeInteger(e)||e<0||e>4294967295)throw Error(`Parquet hybrid valueCount must be a non-negative uint32`)}function et(e,t){if(e.length===0)throw Error(`Parquet dictionary index bit width is missing`);let n=e[0],r=Xe(e.subarray(1),n,t),i=rt(r,1,r.bytesConsumed+1);return Object.freeze({bitWidth:n,runPlan:i,bytesConsumed:i.bytesConsumed})}function tt(e,t,n){if(e.length<4)throw Error(`Parquet length-prefixed hybrid stream header is truncated`);let r=it(e,0);if(r>e.length-4)throw Error(`Parquet length-prefixed hybrid stream payload is truncated`);return rt(Xe(e.subarray(4,4+r),t,n),4,r+4)}function nt(e,t,n){at(t),ot(n);let r=Math.ceil(n/8)*t;if(r>e.length)throw Error(`Parquet BIT_PACKED payload is truncated`);return Object.freeze({bitWidth:t,valueCount:n,bytesConsumed:r})}function rt(e,t,n){let r=e.runDescriptors.slice();for(let e=0;e<r.length;e+=4)r[e+2]+=t;return Object.freeze({...e,runDescriptors:r,bytesConsumed:n})}function it(e,t){return(e[t]|e[t+1]<<8|e[t+2]<<16|e[t+3]<<24)>>>0}function at(e){if(!Number.isSafeInteger(e)||e<0||e>32)throw Error(`Parquet BIT_PACKED bitWidth must be an integer from 0 through 32`)}function ot(e){if(!Number.isSafeInteger(e)||e<0||e>4294967295)throw Error(`Parquet BIT_PACKED valueCount must be a non-negative uint32`)}function st(e,t={}){if(e.shape!==`parquet-encoded-pages`)throw Error(`Expected a loaders.gl parquet-encoded-pages batch`);let n=t.minimumGPUByteLength??0;U(n,`minimumGPUByteLength`);let r=new Set(t.compressionCodecs??[`SNAPPY`,`LZ4_RAW`]),i=new kt,a=[],o=[],s=[];for(let c=0;c<e.columns.length;c++){let l=e.columns[c];if(St(l),o[c]=void 0,s[c]=void 0,l.dictionary)try{o[c]=lt(l,l.dictionary,r,i)}catch(e){let t=e;if(!t.reason)throw e;s[c]=t}for(let e=0;e<l.pages.length;e++){let u=l.pages[e];Ct(l,u,e);let d;try{d=ut(l,u,c,e,n,r,t.getPageOutputByteLength,i,o[c],s[c])}catch(n){let r=n?.reason;if(t.requireGPU||!r)throw n;d=Ot(l,u,c,e,r,n instanceof Error?n.message:String(n))}if(t.requireGPU&&d.mode===`cpu-fallback`)throw Error(d.detail);a.push(d)}}let c=a.filter(e=>e.mode===`gpu`).length,l=ct(a,i);return Object.freeze({shape:`gpu-parquet-page-batch-plan`,source:e,uploadData:i.finish(),dictionaries:Object.freeze(o),pages:Object.freeze(a),lzByteStreamSplitBatch:l,gpuPageCount:c,cpuFallbackPageCount:a.length-c})}function ct(e,t){let n=[],r=[],i=[],a=0,o=0;for(let t=0;t<e.length;t++){let s=e[t];if(s.mode!==`gpu`||!s.compression||s.values.kind!==`byte-stream-split`||s.values.decodedByteLength===0)continue;if(s.compression.outputByteLength!==s.values.decodedByteLength)throw Error(`Compressed BYTE_STREAM_SPLIT byte lengths do not match`);let c=Math.ceil(a/4)*4,l=c+s.values.decodedByteLength;if(!Number.isSafeInteger(l)||l>4294967295)throw Error(`Batched Parquet BYTE_STREAM_SPLIT output exceeds uint32`);let u=Object.freeze({byteOffset:c,byteLength:s.values.decodedByteLength});n.push(t),r.push(u),i.push(s.compression.input.byteOffset,s.compression.descriptors.byteOffset/4,c,s.values.decodedByteLength,s.compression.descriptorCount,s.values.valueCount,s.values.byteWidth,0),a=l,o=Math.max(o,Math.ceil(s.values.decodedByteLength/4))}if(n.length!==0)return Object.freeze({jobs:t.add(Uint32Array.from(i),`batched byte-stream-split jobs`),pageIndices:Object.freeze(n),outputs:Object.freeze(r),outputByteLength:Math.ceil(a/4)*4,maximumOutputWordCount:o})}function lt(e,t,n,r){if(t.encoding!==`PLAIN`)throw W(`unsupported-encoding`,`Parquet dictionary encoding ${t.encoding} is not supported`);let i=Tt(e.physicalType),a=t.compressionState===`compressed`?t.data:B(t,t.values)??t.data,o=r.add(a,`dictionary values`),s=ft(e,t,a,o,t.uncompressedByteLength,n,r);if(i===`BYTE_ARRAY`){if(s)throw W(`compressed-control-stream`,`Compressed PLAIN BYTE_ARRAY dictionary lengths require CPU decompression before GPU planning`);let e=Je(a,t.valueCount);return Object.freeze({kind:`byte-array`,valueCount:t.valueCount,decodedByteLength:e.outputByteLength,encodedValues:o,plainPlan:e,sourceOffsets:r.add(e.sourceOffsets,`dictionary source offsets`),valueLengths:r.add(e.valueLengths,`dictionary value lengths`),valueOffsets:r.add(e.valueOffsets,`dictionary value offsets`)})}let c=De(i,e.typeLength);if(c===null)throw W(`unsupported-physical-type`,`Parquet ${i} dictionary has no fixed-width GPU layout`);let l=H(t.valueCount,c,`dictionary decoded byte length`);if(!s&&a.byteLength!==l)throw Error(`PLAIN dictionary has ${a.byteLength} bytes; expected ${l}`);if(s&&s.outputByteLength!==l)throw Error(`Compressed dictionary declares ${s.outputByteLength} decoded bytes; expected ${l}`);return Object.freeze({kind:`fixed`,valueCount:t.valueCount,byteWidth:c,decodedByteLength:l,encodedValues:o,compression:s})}function ut(e,t,n,r,i,a,o,s,c,l){let u=Tt(e.physicalType),d=dt(e,t);if(d.encodedValues.byteLength<i)return Ot(e,t,n,r,`below-gpu-threshold`,`Parquet page has ${d.encodedValues.byteLength} encoded value bytes below the ${i} byte GPU threshold`);let f=mt(t,d.repetitionLevels,t.repetitionLevelEncoding,e.maxRepetitionLevel,s,`${e.path.join(`.`)}-${t.pageOrdinal}-repetition`),p=mt(t,d.definitionLevels,t.definitionLevelEncoding,e.maxDefinitionLevel,s,`${e.path.join(`.`)}-${t.pageOrdinal}-definition`),m=ht(e,t,p),h=s.add(d.encodedValues,`values`),g=ft(e,t,d.encodedValues,h,d.decodedValuesByteLength,a,s),_=pt(e,t,d.encodedValues,u,m,d.decodedValuesByteLength,!!g,o,s,c,l);return Object.freeze({mode:`gpu`,columnIndex:n,pageIndex:r,path:Object.freeze([...e.path]),pageType:t.type,pageOrdinal:t.pageOrdinal,physicalType:u,valueCount:t.valueCount,physicalValueCount:m,compression:g,encodedValues:h,values:_,repetitionLevels:f,definitionLevels:p})}function dt(e,t){if(t.compressionState===`decompressed`){if(!t.values)throw Error(`Decompressed Parquet data page is missing its values section`);return{repetitionLevels:B(t,t.repetitionLevels),definitionLevels:B(t,t.definitionLevels),encodedValues:B(t,t.values),decodedValuesByteLength:t.values.byteLength}}if(t.type===`data-v1`){if(e.maxDefinitionLevel!==0||e.maxRepetitionLevel!==0)throw W(`compressed-v1-level-framing`,`Compressed Parquet V1 pages do not expose level/value boundaries before decompression`);return{encodedValues:t.data,decodedValuesByteLength:t.uncompressedByteLength}}if(t.type!==`data-v2`||!t.values)throw Error(`Compressed Parquet page is missing a GPU-addressable values section`);let n=(t.repetitionLevels?.byteLength??0)+(t.definitionLevels?.byteLength??0),r=t.uncompressedByteLength-n;if(r<0)throw Error(`Parquet V2 uncompressed values byte length is negative`);return{repetitionLevels:B(t,t.repetitionLevels),definitionLevels:B(t,t.definitionLevels),encodedValues:B(t,t.values),decodedValuesByteLength:r}}function ft(e,t,n,r,i,a,o){if(t.compressionState!==`decompressed`){if(!a.has(t.compression))throw W(`unsupported-compression`,`Parquet compression ${t.compression} is not enabled for GPU decoding`);if(t.compression===`SNAPPY`){let e=je(n);if(e.outputByteLength!==i)throw Error(`Snappy output length ${e.outputByteLength} does not match Parquet metadata ${i}`);return Object.freeze({codec:`SNAPPY`,input:r,descriptors:o.add(e.descriptors,`snappy descriptors`),descriptorCount:e.descriptorCount,directCopyCount:e.directCopyCount,recursiveCopyCount:e.recursiveCopyCount,directCopyByteLength:e.directCopyByteLength,recursiveCopyByteLength:e.recursiveCopyByteLength,outputByteLength:i})}if(t.compression===`LZ4_RAW`){let e=Oe(n);if(e.outputByteLength!==i)throw Error(`LZ4_RAW output length ${e.outputByteLength} does not match Parquet metadata ${i}`);return Object.freeze({codec:`LZ4_RAW`,input:r,descriptors:o.add(e.descriptors,`lz4 descriptors`),descriptorCount:e.descriptorCount,directCopyCount:e.directCopyCount,recursiveCopyCount:e.recursiveCopyCount,directCopyByteLength:e.directCopyByteLength,recursiveCopyByteLength:e.recursiveCopyByteLength,outputByteLength:i})}throw W(`unsupported-compression`,`Parquet compression ${e.compression} has no GPU planner`)}}function pt(e,t,n,r,i,a,o,s,c,l,u){let d=Et(t.encoding);if(d===`PLAIN`){if(r===`BOOLEAN`){let e=Math.ceil(i/8);if(a!==e)throw Error(`PLAIN BOOLEAN payload has ${a} decoded bytes; expected ${e}`);return Object.freeze({kind:`plain-boolean`,valueCount:i,decodedByteLength:i*Uint32Array.BYTES_PER_ELEMENT})}if(r===`BYTE_ARRAY`){if(o)throw W(`compressed-control-stream`,`Compressed PLAIN BYTE_ARRAY length prefixes require CPU decompression before GPU planning`);let e=Je(n,i);return Object.freeze({kind:`plain-byte-array`,valueCount:i,decodedByteLength:e.outputByteLength,plainPlan:e,sourceOffsets:c.add(e.sourceOffsets,`plain source offsets`),valueLengths:c.add(e.valueLengths,`plain value lengths`),valueOffsets:c.add(e.valueOffsets,`plain value offsets`)})}let t=De(r,e.typeLength);if(t===null)throw W(`unsupported-physical-type`,`PLAIN ${r} does not have an automatic GPU output layout`);let s=H(i,t,`PLAIN decoded byte length`);if(a!==s)throw Error(`PLAIN ${r} payload has ${a} decoded bytes; expected ${s}`);return Object.freeze({kind:`plain-fixed`,valueCount:i,byteWidth:t,decodedByteLength:s})}if(d===`BYTE_STREAM_SPLIT`){let t=De(r,e.typeLength);if(t===null||r===`INT96`)throw W(`unsupported-physical-type`,`BYTE_STREAM_SPLIT does not support ${r}`);let n=H(i,t,`BYTE_STREAM_SPLIT decoded byte length`);if(a!==n)throw Error(`BYTE_STREAM_SPLIT payload has ${a} decoded bytes; expected ${n}`);return Object.freeze({kind:`byte-stream-split`,valueCount:i,byteWidth:t,decodedByteLength:n})}if(d===`DELTA_BYTE_ARRAY`&&r===`BYTE_ARRAY`&&i===0)return Object.freeze({kind:`empty-byte-array`,valueCount:0,decodedByteLength:0});if(o)throw W(`compressed-control-stream`,`Compressed ${d} control headers require CPU decompression before GPU planning`);if(d===`RLE`&&r===`BOOLEAN`){let e=tt(n,1,i);return Object.freeze({kind:`rle-boolean`,valueCount:i,decodedByteLength:H(i,4,`RLE BOOLEAN output`),runPlan:e,runDescriptors:c.add(e.runDescriptors,`boolean RLE descriptors`)})}if(d===`DELTA_BINARY_PACKED`&&r===`INT32`){let e=L(n);return V(e.valueCount,i,d),Object.freeze({kind:`delta-binary-packed-int32`,valueCount:i,decodedByteLength:H(i,4,`INT32 delta output`),deltaPlan:e,miniBlockDescriptors:c.add(e.miniBlockDescriptors,`int32 delta descriptors`)})}if(d===`DELTA_BINARY_PACKED`&&r===`INT64`){let e=Be(n);return V(e.valueCount,i,d),Object.freeze({kind:`delta-binary-packed-int64`,valueCount:i,decodedByteLength:H(i,8,`INT64 delta output`),deltaPlan:e,miniBlockDescriptors:c.add(e.miniBlockDescriptors,`int64 delta descriptors`)})}if(d===`DELTA_LENGTH_BYTE_ARRAY`&&r===`BYTE_ARRAY`){let e=Ge(n);return V(e.lengthPlan.valueCount,i,d),Object.freeze({kind:`delta-length-byte-array`,valueCount:i,decodedByteLength:e.payloadByteLength,deltaPlan:e,miniBlockDescriptors:c.add(e.lengthPlan.miniBlockDescriptors,`delta length descriptors`),payload:c.add(n.subarray(e.payloadByteOffset),`delta length byte-array payload`)})}if(d===`DELTA_BYTE_ARRAY`&&r===`BYTE_ARRAY`){let r=s?.(e,t);if(r===void 0)throw W(`missing-output-capacity`,`DELTA_BYTE_ARRAY requires an exact decoded byte length from getPageOutputByteLength`);U(r,`DELTA_BYTE_ARRAY output byte length`);let a=Ke(n);return V(a.prefixLengthPlan.valueCount,i,d),Object.freeze({kind:`delta-byte-array`,valueCount:i,decodedByteLength:r,deltaPlan:a,prefixMiniBlockDescriptors:c.add(a.prefixLengthPlan.miniBlockDescriptors,`delta byte-array prefix descriptors`),suffixMiniBlockDescriptors:c.add(a.suffixLengthPlan.miniBlockDescriptors,`delta byte-array suffix descriptors`)})}if(d===`RLE_DICTIONARY`||d===`PLAIN_DICTIONARY`){if(!l)throw u??W(`missing-dictionary`,`Dictionary-encoded Parquet data page has no usable dictionary page`);let e=et(n,i),t=l.kind===`fixed`?H(i,l.byteWidth,`dictionary decoded byte length`):_t(n,e,l);return Object.freeze({kind:l.kind===`fixed`?`dictionary-fixed`:`dictionary-byte-array`,valueCount:i,decodedByteLength:t,dictionary:l,indicesPlan:e,runDescriptors:c.add(e.runPlan.runDescriptors,`dictionary index descriptors`)})}throw W(`unsupported-encoding`,`Parquet encoding ${t.encoding} is not supported by the automatic page adapter`)}function mt(e,t,n,r,i,a){if(r===0)return;if(!t)throw Error(`Parquet ${a} level section is missing`);let o=Dt(r),s=i.add(t,`${a} bytes`);if(n===`RLE`){let n=Xe(t,o,e.valueCount);return Object.freeze({encoding:`RLE`,bitWidth:o,valueCount:e.valueCount,input:s,runPlan:n,runDescriptors:i.add(n.runDescriptors,`${a} descriptors`)})}if(n===`BIT_PACKED`)return Object.freeze({encoding:`BIT_PACKED`,bitWidth:o,valueCount:e.valueCount,input:s,bitPackedPlan:nt(t,o,e.valueCount)});throw Error(`Unsupported Parquet ${a} level encoding ${n}`)}function ht(e,t,n){if(t.nonNullValueCount!==void 0){if(U(t.nonNullValueCount,`nonNullValueCount`),t.nonNullValueCount>t.valueCount)throw Error(`Parquet nonNullValueCount exceeds valueCount`);return t.nonNullValueCount}if(e.maxDefinitionLevel===0)return t.valueCount;if(!n)throw Error(`Parquet nullable page has no definition-level plan`);return n.encoding===`BIT_PACKED`?yt(B(t,t.definitionLevels),n.bitWidth,t.valueCount,e.maxDefinitionLevel):gt(B(t,t.definitionLevels),n,e.maxDefinitionLevel)}function gt(e,t,n){let r=t.runPlan.runDescriptors,i=0;for(let a=0;a<r.length;a+=4){let o=r[a+1],s=r[a+2];if(r[a+3]!==1)bt(e,s,t.bitWidth)===n&&(i+=o);else for(let r=0;r<o;r++)xt(e,s,r,t.bitWidth)===n&&i++}return i}function _t(e,t,n){let r=0,i=t.runPlan.runDescriptors;for(let a=0;a<i.length;a+=4){let o=i[a+1],s=i[a+2];if(i[a+3]!==1){let i=bt(e,s,t.bitWidth);r=vt(r,n,i,o)}else for(let i=0;i<o;i++){let a=xt(e,s,i,t.bitWidth);r=vt(r,n,a,1)}}return r}function vt(e,t,n,r){if(n>=t.valueCount)throw Error(`Parquet dictionary index ${n} is out of range`);let i=e+t.plainPlan.valueLengths[n]*r;if(!Number.isSafeInteger(i)||i>4294967295)throw Error(`Parquet dictionary byte-array output length exceeds uint32`);return i}function yt(e,t,n,r){let i=0;for(let a=0;a<n;a++){let n=0;for(let r=0;r<t;r++){let i=a*t+r,o=e[i>>3]>>7-(i&7)&1;n|=o<<t-1-r}n===r&&i++}return i}function bt(e,t,n){let r=0,i=Math.ceil(n/8);for(let n=0;n<i;n++)r|=e[t+n]<<n*8;return n===32?r>>>0:r&2**n-1}function xt(e,t,n,r){if(r===0)return 0;let i=n*r,a=0;for(let n=0;n<r;n++){let r=i+n,o=e[t+(r>>3)]>>(r&7)&1;a|=o<<n}return a>>>0}function St(e){if(e.path.length===0)throw Error(`Parquet encoded column path must not be empty`);U(e.valueCount,`${e.path.join(`.`)} valueCount`),U(e.maxDefinitionLevel,`${e.path.join(`.`)} maxDefinitionLevel`),U(e.maxRepetitionLevel,`${e.path.join(`.`)} maxRepetitionLevel`);let t=0;for(let n of e.pages)if(t+=n.valueCount,!Number.isSafeInteger(t)||t>4294967295)throw Error(`Parquet column ${e.path.join(`.`)} page value count exceeds uint32`);if(t!==e.valueCount)throw Error(`Parquet column ${e.path.join(`.`)} declares ${e.valueCount} values but its pages declare ${t}`);if(e.dictionary&&(Ct(e,e.dictionary,-1),e.dictionary.type!==`dictionary`||e.dictionary.pageOrdinal!==-1))throw Error(`Parquet dictionary page must use type dictionary and pageOrdinal -1`)}function Ct(e,t,n){if(U(t.valueCount,`Parquet page valueCount`),U(t.compressedByteLength,`Parquet compressedByteLength`),U(t.uncompressedByteLength,`Parquet uncompressedByteLength`),t.compression!==e.compression)throw Error(`Parquet page compression ${t.compression} does not match column compression ${e.compression}`);if(t.type!==`dictionary`&&t.pageOrdinal!==n)throw Error(`Parquet data page ordinal ${t.pageOrdinal} is not the expected ${n}`);let r=t.compressionState===`compressed`?t.compressedByteLength:t.uncompressedByteLength;if(t.data.byteLength!==r)throw Error(`Parquet ${t.compressionState} page has ${t.data.byteLength} bytes; expected ${r}`);wt(t,t.repetitionLevels,`repetitionLevels`),wt(t,t.definitionLevels,`definitionLevels`),wt(t,t.values,`values`)}function wt(e,t,n){if(t&&(U(t.byteOffset,`${n}.byteOffset`),U(t.byteLength,`${n}.byteLength`),t.byteOffset+t.byteLength>e.data.byteLength))throw Error(`Parquet ${n} section extends beyond the page body`)}function B(e,t){if(t)return e.data.subarray(t.byteOffset,t.byteOffset+t.byteLength)}function Tt(e){switch(e){case`BOOLEAN`:case`INT32`:case`INT64`:case`INT96`:case`FLOAT`:case`DOUBLE`:case`BYTE_ARRAY`:case`FIXED_LEN_BYTE_ARRAY`:return e;default:throw W(`unsupported-physical-type`,`Unsupported Parquet physical type ${e}`)}}function Et(e){return e===`RLE_DICTIONARY`||e===`PLAIN_DICTIONARY`?e:e.toUpperCase()}function Dt(e){return e===0?0:32-Math.clz32(e)}function V(e,t,n){if(e!==t)throw Error(`${n} declares ${e} values; expected ${t}`)}function H(e,t,n){let r=e*t;if(!Number.isSafeInteger(r)||r>4294967295)throw Error(`${n} exceeds uint32`);return r}function U(e,t){if(!Number.isSafeInteger(e)||e<0||e>4294967295)throw Error(`${t} must be a non-negative uint32`)}function Ot(e,t,n,r,i,a){return Object.freeze({mode:`cpu-fallback`,columnIndex:n,pageIndex:r,path:Object.freeze([...e.path]),pageOrdinal:t.pageOrdinal,reason:i,detail:a,page:t})}function W(e,t){let n=Error(t);return n.reason=e,n}var kt=class{chunks=[];byteLength=0;add(e,t){if(e.byteLength>4294967295)throw Error(`Parquet ${t} upload exceeds uint32`);let n=Math.ceil(this.byteLength/4)*4,r=n+e.byteLength;if(!Number.isSafeInteger(r)||r>4294967295)throw Error(`Parquet batched upload exceeds uint32`);let i=Object.freeze({byteOffset:n,byteLength:e.byteLength});return this.chunks.push({section:i,bytes:new Uint8Array(e.buffer,e.byteOffset,e.byteLength)}),this.byteLength=r,i}finish(){let e=new Uint8Array(Math.ceil(this.byteLength/4)*4);for(let t of this.chunks)e.set(t.bytes,t.section.byteOffset);return e}},At=class{id;props;constructor(e){this.id=e.id??`gpu-lz4-raw`,this.props=Object.freeze({...e,id:this.id})}addToGraph(e){e.add(new de(jt(this.props)))}};function jt(e){return{id:e.id,input:e.input,descriptors:e.descriptors,output:e.output,inputByteLength:e.compressedByteLength,outputByteLength:e.outputByteLength,descriptorCount:e.descriptorCount}}var Mt=class{id;props;constructor(e){this.id=e.id??`gpu-snappy`,this.props=Object.freeze({...e,id:this.id})}addToGraph(e){let t=this.props;e.add(new de({id:t.id,input:t.input,descriptors:t.descriptors,output:t.output,inputByteLength:t.compressedByteLength,outputByteLength:t.outputByteLength,descriptorCount:t.descriptorCount}))}},Nt=class{id;props;constructor(e){this.id=e.id??`gpu-parquet-bit-packed`,this.props=Object.freeze({...e,id:this.id}),It(this.props)}addToGraph(e){let t=this.props;for(let n of[t.input,t.output])if(n.buffer.graph!==e)throw Error(`${this.id} views must belong to the target graph`);t.valueCount!==0&&(Lt(e.device,this.id),Ft(e,t,s(`GPUParquetBitPackedDecoder`,t.valueCount,256,e.device.limits.maxComputeWorkgroupsPerDimension)))}};function Pt(e,t){return`const ENCODED_BYTE_LENGTH: u32 = ${e.encodedByteLength}u;
const VALUE_COUNT: u32 = ${e.valueCount}u;
const BIT_WIDTH: u32 = ${e.bitWidth}u;
const INPUT_OFFSET: u32 = ${u(e.input)}u;
const OUTPUT_OFFSET: u32 = ${u(e.output)}u;
@group(0) @binding(0) var<storage, read> inputWords: array<u32>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<u32>;
fn readEncodedByte(encodedByteIndex: u32) -> u32 {
  if (encodedByteIndex >= ENCODED_BYTE_LENGTH) { return 0u; }
  let word = inputWords[INPUT_OFFSET + encodedByteIndex / 4u];
  return (word >> ((encodedByteIndex & 3u) * 8u)) & 255u;
}
@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${o(t,256)}
  let valueIndex = index;
  if (valueIndex >= VALUE_COUNT) { return; }
  var value = 0u;
  for (var valueBitIndex = 0u; valueBitIndex < BIT_WIDTH; valueBitIndex++) {
    let sourceBitIndex = valueIndex * BIT_WIDTH + valueBitIndex;
    let sourceByte = readEncodedByte(sourceBitIndex / 8u);
    let bit = (sourceByte >> (7u - (sourceBitIndex & 7u))) & 1u;
    value |= bit << (BIT_WIDTH - 1u - valueBitIndex);
  }
  outputValues[OUTPUT_OFFSET + valueIndex] = value;
}`}function Ft(e,t,n){let r=Pt(t,n),i=Math.ceil(t.valueCount/256);e.addComputePass({id:t.id??`gpu-parquet-bit-packed`,workload:{operation:`GPUParquetBitPackedDecoder`,commandCount:1,maximumWorkgroupCount:i,maximumInvocationCount:i*256,readByteLength:t.encodedByteLength,writeByteLength:t.valueCount*Uint32Array.BYTES_PER_ELEMENT},resources:[{buffer:t.input,usage:`storage-read`},{buffer:t.output,usage:`storage-write`}],compile:({device:e})=>{let i=new a(e,{id:t.id,source:r,shaderLayout:{bindings:[{name:`inputWords`,type:`read-only-storage`,group:0,location:0},{name:`outputValues`,type:`storage`,group:0,location:1}]}});return{encode:({computePass:e,getBuffer:r})=>{let a={inputWords:d(t.input,r),outputValues:d(t.output,r)};i.dispatch(e,{bindings:a,x:n.x,y:n.y,z:n.z})},destroy:()=>i.destroy()}}})}function It(e){if(m(e.input,`${e.id} input`),m(e.output,`${e.id} output`),!Number.isSafeInteger(e.bitWidth)||e.bitWidth<0||e.bitWidth>32)throw Error(`${e.id} bitWidth must be an integer from 0 through 32`);if(!Number.isSafeInteger(e.valueCount)||e.valueCount<0)throw Error(`${e.id} valueCount must be a non-negative integer`);if(!Number.isSafeInteger(e.encodedByteLength)||e.encodedByteLength<0)throw Error(`${e.id} encodedByteLength must be a non-negative integer`);if(e.input.length*4<e.encodedByteLength)throw Error(`${e.id} input is shorter than encodedByteLength`);if(e.output.length<e.valueCount)throw Error(`${e.id} output is shorter than valueCount`);if(e.output.buffer===e.input.buffer)throw Error(`${e.id} input and output must use separate buffers`)}function Lt(e,t){if(e.type!==`webgpu`||e.limits.maxComputeInvocationsPerWorkgroup<256||e.limits.maxComputeWorkgroupSizeX<256)throw Error(`${t} requires WebGPU with 256-invocation compute workgroups`)}var Rt=class{id;props;constructor(e){if(this.id=e.id??`gpu-parquet-byte-array-dictionary`,this.props=Object.freeze({...e,id:this.id}),e.outputLengths.length<e.indices.length||e.outputOffsets.length<e.indices.length)throw Error(`${this.id} output metadata must contain at least indices.length rows`)}addToGraph(e){let t=c(e,`${this.id}-source-offsets`,`uint32`,this.props.indices.length);e.add(new v({id:`${this.id}-lengths`,source:this.props.dictionaryLengths,indices:this.props.indices,output:this.props.outputLengths})),e.add(new v({id:`${this.id}-source-offsets`,source:this.props.dictionaryOffsets,indices:this.props.indices,output:t})),e.add(new _({id:`${this.id}-output-offsets`,input:this.props.outputLengths,output:this.props.outputOffsets,mode:`exclusive`})),e.add(new M({id:`${this.id}-bytes`,source:this.props.dictionary,sourceOffsets:t,lengths:this.props.outputLengths,outputOffsets:this.props.outputOffsets,output:this.props.output,sourceByteLength:this.props.dictionaryByteLength,outputByteCapacity:this.props.outputByteCapacity}))}},zt=class{id;props;stats;constructor(e){this.id=e.id??`gpu-parquet-byte-stream-split-batch`,this.props=Object.freeze({...e,id:this.id}),Ut(this.props);let t=Math.ceil(e.maximumOutputWordCount/256);this.stats=Object.freeze({jobCount:e.jobCount,outputByteLength:e.outputByteLength,maximumOutputWordCount:e.maximumOutputWordCount,workgroupsPerJob:t,dispatchedWorkgroupCount:t*e.jobCount})}addToGraph(e){for(let[t,n]of Object.entries({input:this.props.input,jobs:this.props.jobs,output:this.props.output}))if(n.buffer.graph!==e)throw Error(`${this.id} ${t} belongs to a different GPUCommandGraph`);if(this.props.jobCount===0)return;let t=Ht(this.props,e.device);Vt(e,this,t)}};function Bt(e,t){return`const JOB_COUNT: u32 = ${e.props.jobCount}u;
const JOB_WORD_OFFSET: u32 = ${u(e.props.jobs)}u;
const DISPATCH_X: u32 = ${t.x}u;

@group(0) @binding(0) var<storage, read> inputWords: array<u32>;
@group(0) @binding(1) var<storage, read> jobs: array<u32>;
@group(0) @binding(2) var<storage, read_write> outputWords: array<u32>;

fn readEncodedByte(byteIndex: u32) -> u32 {
  let word = inputWords[byteIndex / 4u];
  return (word >> ((byteIndex & 3u) * 8u)) & 255u;
}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  let jobIndex = workgroupId.y;
  if (jobIndex >= JOB_COUNT) { return; }
  let jobOffset = JOB_WORD_OFFSET + jobIndex * 8u;
  let outputByteOffset = jobs[jobOffset + 2u];
  let outputByteLength = jobs[jobOffset + 3u];
  let valueCount = jobs[jobOffset + 5u];
  let byteWidth = jobs[jobOffset + 6u];
  let outputWordIndex =
    ((workgroupId.z * DISPATCH_X + workgroupId.x) *
      256u) + localInvocationIndex;
  let outputWordCount = (outputByteLength + 3u) / 4u;
  if (outputWordIndex >= outputWordCount) { return; }

  let decodedByteBase = outputWordIndex * 4u;
  var decodedWord = 0u;
  for (var byteLane = 0u; byteLane < 4u; byteLane++) {
    let decodedByteIndex = decodedByteBase + byteLane;
    if (decodedByteIndex < outputByteLength) {
      let valueIndex = decodedByteIndex / byteWidth;
      let byteIndexWithinValue = decodedByteIndex - valueIndex * byteWidth;
      let encodedByteIndex = byteIndexWithinValue * valueCount + valueIndex;
      decodedWord |= readEncodedByte(outputByteOffset + encodedByteIndex) << (byteLane * 8u);
    }
  }
  outputWords[(outputByteOffset / 4u) + outputWordIndex] = decodedWord;
}`}function Vt(e,t,n){let r=Bt(t,n);e.addComputePass({id:t.id,workload:{operation:`GPUParquetByteStreamSplitBatchDecoder`,commandCount:1,maximumWorkgroupCount:t.stats.dispatchedWorkgroupCount,maximumInvocationCount:t.stats.dispatchedWorkgroupCount*256,readByteLength:t.props.outputByteLength,writeByteLength:t.props.outputByteLength},resources:[{buffer:t.props.input,usage:`storage-read`},{buffer:t.props.jobs,usage:`storage-read`},{buffer:t.props.output,usage:`storage-write`}],compile:({device:e})=>{let i=new a(e,{id:t.id,source:r,shaderLayout:{bindings:[{name:`inputWords`,type:`read-only-storage`,group:0,location:0},{name:`jobs`,type:`read-only-storage`,group:0,location:1},{name:`outputWords`,type:`storage`,group:0,location:2}]}});return{encode:({computePass:e,getBuffer:r})=>{let a={inputWords:d(t.props.input,r),jobs:d(t.props.jobs,r),outputWords:d(t.props.output,r)};i.dispatch(e,{bindings:a,x:n.x,y:n.y,z:n.z})},destroy:()=>i.destroy()}}})}function Ht(e,t){if(t.type!==`webgpu`||t.limits.maxComputeInvocationsPerWorkgroup<256||t.limits.maxComputeWorkgroupSizeX<256)throw Error(`${e.id} requires WebGPU with 256-invocation compute workgroups`);let n=t.limits.maxComputeWorkgroupsPerDimension,r=Math.ceil(e.maximumOutputWordCount/256),i=Math.min(r,n),a=Math.ceil(r/n);if(e.jobCount>n||a>n)throw Error(`${e.id} batch exceeds WebGPU dispatch dimensions`);return Object.freeze({x:i,y:e.jobCount,z:a})}function Ut(e){m(e.input,`${e.id} input`),m(e.jobs,`${e.id} jobs`),m(e.output,`${e.id} output`);for(let[t,n]of Object.entries({jobCount:e.jobCount,outputByteLength:e.outputByteLength,maximumOutputWordCount:e.maximumOutputWordCount}))if(!Number.isSafeInteger(n)||n<0||n>4294967295)throw Error(`${e.id} ${t} must be a non-negative uint32`);if(e.jobCount>0&&e.maximumOutputWordCount===0)throw Error(`${e.id} non-empty jobs require output words`);if(e.input.buffer===e.output.buffer)throw Error(`${e.id} input and output must use separate buffers`);if(e.jobs.length<e.jobCount*8)throw Error(`${e.id} jobs view is shorter than jobCount`);if(e.input.length*Uint32Array.BYTES_PER_ELEMENT<e.outputByteLength)throw Error(`${e.id} input is shorter than outputByteLength`);if(e.output.length*Uint32Array.BYTES_PER_ELEMENT<e.outputByteLength)throw Error(`${e.id} output is shorter than outputByteLength`)}var Wt=class{id;input;output;valueCount;byteWidth;stats;constructor(e){if(this.id=e.id??`gpu-parquet-byte-stream-split`,this.input=e.input,this.output=e.output,this.valueCount=e.valueCount,this.byteWidth=e.byteWidth,this.stats=Gt(e.valueCount,e.byteWidth),m(this.input,`${this.id} input`),m(this.output,`${this.id} output`),this.input.length<this.stats.wordCount)throw Error(`${this.id} input is shorter than the encoded byte payload`);if(this.output.length<this.stats.wordCount)throw Error(`${this.id} output is shorter than the decoded byte payload`);if(this.input.buffer===this.output.buffer)throw Error(`${this.id} input and output must use separate buffers`)}addToGraph(e){if(Yt(e,this.input,`${this.id} input`),Yt(e,this.output,`${this.id} output`),this.stats.wordCount===0)return;Xt(e.device,this.id);let t=s(`GPUParquetByteStreamSplitDecoder`,this.stats.wordCount,256,e.device.limits.maxComputeWorkgroupsPerDimension);qt(e,this,t)}};function Gt(e,t){Jt(`valueCount`,e,!0),Jt(`byteWidth`,t,!1);let n=e*t;if(!Number.isSafeInteger(n)||n>4294967295)throw Error(`GPU Parquet byte length must fit in a uint32 index range`);let r=Math.ceil(n/Uint32Array.BYTES_PER_ELEMENT);return Object.freeze({valueCount:e,byteWidth:t,byteLength:n,wordCount:r,workgroupCount:Math.ceil(r/256),workgroupSize:256})}function Kt(e,t){return`const VALUE_COUNT: u32 = ${e.stats.valueCount}u;
const BYTE_WIDTH: u32 = ${e.stats.byteWidth}u;
const BYTE_LENGTH: u32 = ${e.stats.byteLength}u;
const WORD_COUNT: u32 = ${e.stats.wordCount}u;
const INPUT_OFFSET: u32 = ${u(e.input)}u;
const OUTPUT_OFFSET: u32 = ${u(e.output)}u;

@group(0) @binding(0) var<storage, read> inputWords: array<u32>;
@group(0) @binding(1) var<storage, read_write> outputWords: array<u32>;

fn readEncodedByte(encodedByteIndex: u32) -> u32 {
  let encodedWord = inputWords[INPUT_OFFSET + encodedByteIndex / 4u];
  let encodedByteShift = (encodedByteIndex & 3u) * 8u;
  return (encodedWord >> encodedByteShift) & 255u;
}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${o(t,256)}
  let outputWordIndex = index;
  if (outputWordIndex >= WORD_COUNT) { return; }
  let decodedByteBase = outputWordIndex * 4u;
  var decodedWord = 0u;
  for (var byteLane = 0u; byteLane < 4u; byteLane++) {
    let decodedByteIndex = decodedByteBase + byteLane;
    if (decodedByteIndex < BYTE_LENGTH) {
      let valueIndex = decodedByteIndex / BYTE_WIDTH;
      let byteIndexWithinValue = decodedByteIndex - valueIndex * BYTE_WIDTH;
      let encodedByteIndex = byteIndexWithinValue * VALUE_COUNT + valueIndex;
      decodedWord |= readEncodedByte(encodedByteIndex) << (byteLane * 8u);
    }
  }
  outputWords[OUTPUT_OFFSET + outputWordIndex] = decodedWord;
}`}function qt(e,t,n){let r=Kt(t,n);e.addComputePass({id:t.id,workload:{operation:`GPUParquetByteStreamSplitDecoder`,commandCount:1,maximumWorkgroupCount:t.stats.workgroupCount,maximumInvocationCount:t.stats.workgroupCount*256,readByteLength:t.stats.byteLength,writeByteLength:t.stats.byteLength},resources:[{buffer:t.input,usage:`storage-read`},{buffer:t.output,usage:`storage-write`}],compile:({device:e})=>{let i=new a(e,{id:t.id,source:r,shaderLayout:{bindings:[{name:`inputWords`,type:`read-only-storage`,group:0,location:0},{name:`outputWords`,type:`storage`,group:0,location:1}]}});return{encode:({computePass:e,getBuffer:r})=>{let a={inputWords:d(t.input,r),outputWords:d(t.output,r)};i.dispatch(e,{bindings:a,x:n.x,y:n.y,z:n.z})},destroy:()=>i.destroy()}}})}function Jt(e,t,n){if(!Number.isSafeInteger(t)||t<+!n||t>4294967295)throw Error(`GPU Parquet ${e} must be a ${n?`non-negative`:`positive`} uint32`)}function Yt(e,t,n){if(t.buffer.graph!==e)throw Error(`${n} belongs to a different GPUCommandGraph`)}function Xt(e,t){if(e.type!==`webgpu`||e.limits.maxComputeInvocationsPerWorkgroup<256||e.limits.maxComputeWorkgroupSizeX<256)throw Error(`${t} requires WebGPU with 256-invocation compute workgroups`)}var Zt=class{id;input;miniBlockDescriptors;outputDeltas;encodedByteLength;valueCount;descriptorCount;firstValue;constructor(e){this.id=e.id??`gpu-parquet-delta-binary-packed-unpack`,this.input=e.input,this.miniBlockDescriptors=e.miniBlockDescriptors,this.outputDeltas=e.outputDeltas,this.encodedByteLength=e.encodedByteLength,this.valueCount=e.valueCount,this.descriptorCount=e.descriptorCount,this.firstValue=e.firstValue,en(this)}addToGraph(e){tn(e,this.input,`${this.id} input`),tn(e,this.miniBlockDescriptors,`${this.id} miniBlockDescriptors`),tn(e,this.outputDeltas,`${this.id} outputDeltas`),nn(e.device,this.id);let t=s(`GPUParquetDeltaBinaryPackedUnpacker`,this.valueCount,256,e.device.limits.maxComputeWorkgroupsPerDimension);$t(e,this,t)}};function Qt(e,t){return`const ENCODED_BYTE_LENGTH: u32 = ${e.encodedByteLength}u;
const VALUE_COUNT: u32 = ${e.valueCount}u;
const DESCRIPTOR_COUNT: u32 = ${e.descriptorCount}u;
const FIRST_VALUE: u32 = ${e.firstValue>>>0}u;
const INPUT_OFFSET: u32 = ${u(e.input)}u;
const DESCRIPTOR_OFFSET: u32 = ${u(e.miniBlockDescriptors)}u;
const OUTPUT_OFFSET: u32 = ${u(e.outputDeltas)}u;

@group(0) @binding(0) var<storage, read> inputWords: array<u32>;
@group(0) @binding(1) var<storage, read> descriptors: array<u32>;
@group(0) @binding(2) var<storage, read_write> outputDeltas: array<u32>;

fn readEncodedByte(encodedByteIndex: u32) -> u32 {
  if (encodedByteIndex >= ENCODED_BYTE_LENGTH) { return 0u; }
  let encodedWord = inputWords[INPUT_OFFSET + encodedByteIndex / 4u];
  return (encodedWord >> ((encodedByteIndex & 3u) * 8u)) & 255u;
}

fn readBitPackedValue(payloadByteOffset: u32, valueIndex: u32, bitWidth: u32) -> u32 {
  let bitOffset = valueIndex * bitWidth;
  let firstByteOffset = payloadByteOffset + bitOffset / 8u;
  let bitShift = bitOffset & 7u;
  var packedValue = 0u;
  for (var byteIndex = 0u; byteIndex < 4u; byteIndex++) {
    packedValue |= readEncodedByte(firstByteOffset + byteIndex) << (byteIndex * 8u);
  }
  var value = packedValue >> bitShift;
  if (bitShift != 0u) {
    value |= readEncodedByte(firstByteOffset + 4u) << (32u - bitShift);
  }
  if (bitWidth == 32u) { return value; }
  return value & ((1u << bitWidth) - 1u);
}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${o(t,256)}
  let outputIndex = index;
  if (outputIndex >= VALUE_COUNT) { return; }
  if (outputIndex == 0u) {
    outputDeltas[OUTPUT_OFFSET] = FIRST_VALUE;
    return;
  }
  var lowerDescriptorIndex = 0u;
  var upperDescriptorIndex = DESCRIPTOR_COUNT;
  while (lowerDescriptorIndex < upperDescriptorIndex) {
    let middleDescriptorIndex = lowerDescriptorIndex +
      (upperDescriptorIndex - lowerDescriptorIndex) / 2u;
    let descriptorOutputOffset = descriptors[DESCRIPTOR_OFFSET + middleDescriptorIndex * 5u];
    if (descriptorOutputOffset <= outputIndex) {
      lowerDescriptorIndex = middleDescriptorIndex + 1u;
    } else {
      upperDescriptorIndex = middleDescriptorIndex;
    }
  }
  let descriptorIndex = DESCRIPTOR_OFFSET + (lowerDescriptorIndex - 1u) * 5u;
  let descriptorOutputOffset = descriptors[descriptorIndex];
  let payloadByteOffset = descriptors[descriptorIndex + 2u];
  let bitWidth = descriptors[descriptorIndex + 3u];
  let minimumDelta = descriptors[descriptorIndex + 4u];
  let adjustedDelta = readBitPackedValue(
    payloadByteOffset,
    outputIndex - descriptorOutputOffset,
    bitWidth
  );
  outputDeltas[OUTPUT_OFFSET + outputIndex] = minimumDelta + adjustedDelta;
}`}function $t(e,t,n){let r=Qt(t,n),i=Math.ceil(t.valueCount/256);e.addComputePass({id:t.id,workload:{operation:`GPUParquetDeltaBinaryPackedUnpacker`,commandCount:1,maximumWorkgroupCount:i,maximumInvocationCount:i*256,readByteLength:t.encodedByteLength+t.descriptorCount*5*Uint32Array.BYTES_PER_ELEMENT,writeByteLength:t.valueCount*Uint32Array.BYTES_PER_ELEMENT},resources:[{buffer:t.input,usage:`storage-read`},{buffer:t.miniBlockDescriptors,usage:`storage-read`},{buffer:t.outputDeltas,usage:`storage-write`}],compile:({device:e})=>{let i=new a(e,{id:t.id,source:r,shaderLayout:{bindings:[{name:`inputWords`,type:`read-only-storage`,group:0,location:0},{name:`descriptors`,type:`read-only-storage`,group:0,location:1},{name:`outputDeltas`,type:`storage`,group:0,location:2}]}});return{encode:({computePass:e,getBuffer:r})=>{let a={inputWords:d(t.input,r),descriptors:d(t.miniBlockDescriptors,r),outputDeltas:d(t.outputDeltas,r)};i.dispatch(e,{bindings:a,x:n.x,y:n.y,z:n.z})},destroy:()=>i.destroy()}}})}function en(e){if(m(e.input,`${e.id} input`),m(e.miniBlockDescriptors,`${e.id} miniBlockDescriptors`),m(e.outputDeltas,`${e.id} outputDeltas`),!Number.isSafeInteger(e.valueCount)||e.valueCount<1||e.valueCount>4294967295)throw Error(`${e.id} valueCount must be a positive uint32`);if(!Number.isSafeInteger(e.descriptorCount)||e.descriptorCount<0||e.descriptorCount>4294967295)throw Error(`${e.id} descriptorCount must be a non-negative uint32`);if(e.valueCount>1&&e.descriptorCount===0)throw Error(`${e.id} requires descriptors for multiple values`);if(!Number.isSafeInteger(e.firstValue)||e.firstValue<-2147483648||e.firstValue>2147483647)throw Error(`${e.id} firstValue must be INT32`);if(!Number.isSafeInteger(e.encodedByteLength)||e.encodedByteLength<0||e.encodedByteLength>4294967295)throw Error(`${e.id} encodedByteLength must be a non-negative uint32`);if(e.input.length<Math.ceil(e.encodedByteLength/4))throw Error(`${e.id} input is shorter than encodedByteLength`);if(e.miniBlockDescriptors.length<e.descriptorCount*5)throw Error(`${e.id} miniBlockDescriptors is shorter than descriptorCount`);if(e.outputDeltas.length<e.valueCount)throw Error(`${e.id} outputDeltas is shorter than valueCount`);if(e.outputDeltas.buffer===e.input.buffer||e.outputDeltas.buffer===e.miniBlockDescriptors.buffer)throw Error(`${e.id} outputDeltas must use a separate buffer`)}function tn(e,t,n){if(t.buffer.graph!==e)throw Error(`${n} belongs to a different GPUCommandGraph`)}function nn(e,t){if(e.type!==`webgpu`||e.limits.maxComputeInvocationsPerWorkgroup<256||e.limits.maxComputeWorkgroupSizeX<256)throw Error(`${t} requires WebGPU with 256-invocation compute workgroups`)}var G=class{id;props;constructor(e){this.id=e.id??`gpu-parquet-delta-binary-packed`,this.props=Object.freeze({...e,id:this.id})}addToGraph(e){let t=c(e,`${this.id}-deltas`,`uint32`,this.props.valueCount);new Zt({id:`${this.id}-unpack`,input:this.props.input,miniBlockDescriptors:this.props.miniBlockDescriptors,outputDeltas:t,encodedByteLength:this.props.encodedByteLength,valueCount:this.props.valueCount,descriptorCount:this.props.descriptorCount,firstValue:this.props.firstValue}).addToGraph(e),e.add(new _({id:`${this.id}-scan`,input:t,output:this.props.output,mode:`inclusive`}))}},K=256,rn=class{id;props;constructor(e){this.id=e.id??`gpu-parquet-delta-binary-packed-int64-unpack`,this.props=Object.freeze({...e,id:this.id}),sn(this.props)}addToGraph(e){let t=this.props;for(let n of[t.input,t.miniBlockDescriptors,t.outputDeltaLow,t.outputDeltaHigh])if(n.buffer.graph!==e)throw Error(`${this.id} views must belong to the target graph`);cn(e.device,this.id),on(e,t,s(`GPUParquetDeltaBinaryPackedInt64Unpacker`,t.valueCount,K,e.device.limits.maxComputeWorkgroupsPerDimension))}};function an(e,t){return`const ENCODED_BYTE_LENGTH: u32 = ${e.encodedByteLength}u;
const VALUE_COUNT: u32 = ${e.valueCount}u;
const DESCRIPTOR_COUNT: u32 = ${e.descriptorCount}u;
const FIRST_VALUE_LOW: u32 = ${e.firstValueLow}u;
const FIRST_VALUE_HIGH: u32 = ${e.firstValueHigh}u;
const INPUT_OFFSET: u32 = ${u(e.input)}u;
const DESCRIPTOR_OFFSET: u32 = ${u(e.miniBlockDescriptors)}u;
const OUTPUT_LOW_OFFSET: u32 = ${u(e.outputDeltaLow)}u;
const OUTPUT_HIGH_OFFSET: u32 = ${u(e.outputDeltaHigh)}u;
@group(0) @binding(0) var<storage, read> inputWords: array<u32>;
@group(0) @binding(1) var<storage, read> descriptors: array<u32>;
@group(0) @binding(2) var<storage, read_write> outputLow: array<u32>;
@group(0) @binding(3) var<storage, read_write> outputHigh: array<u32>;
fn readEncodedByte(byteIndex: u32) -> u32 {
  if (byteIndex >= ENCODED_BYTE_LENGTH) { return 0u; }
  let word = inputWords[INPUT_OFFSET + byteIndex / 4u];
  return (word >> ((byteIndex & 3u) * 8u)) & 255u;
}
@compute @workgroup_size(${K})
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${o(t,K)}
  let outputIndex = index;
  if (outputIndex >= VALUE_COUNT) { return; }
  if (outputIndex == 0u) {
    outputLow[OUTPUT_LOW_OFFSET] = FIRST_VALUE_LOW;
    outputHigh[OUTPUT_HIGH_OFFSET] = FIRST_VALUE_HIGH;
    return;
  }
  var lowerDescriptorIndex = 0u;
  var upperDescriptorIndex = DESCRIPTOR_COUNT;
  while (lowerDescriptorIndex < upperDescriptorIndex) {
    let middleDescriptorIndex = lowerDescriptorIndex +
      (upperDescriptorIndex - lowerDescriptorIndex) / 2u;
    let descriptorOutputOffset = descriptors[DESCRIPTOR_OFFSET + middleDescriptorIndex * 6u];
    if (descriptorOutputOffset <= outputIndex) {
      lowerDescriptorIndex = middleDescriptorIndex + 1u;
    } else {
      upperDescriptorIndex = middleDescriptorIndex;
    }
  }
  let descriptorIndex = DESCRIPTOR_OFFSET + (lowerDescriptorIndex - 1u) * 6u;
  let descriptorOutputOffset = descriptors[descriptorIndex];
  let payloadByteOffset = descriptors[descriptorIndex + 2u];
  let bitWidth = descriptors[descriptorIndex + 3u];
  let minimumLow = descriptors[descriptorIndex + 4u];
  let minimumHigh = descriptors[descriptorIndex + 5u];
  let valueIndexWithinBlock = outputIndex - descriptorOutputOffset;
  let wholeBytesPerValue = bitWidth / 8u;
  let remainingBitsPerValue = bitWidth & 7u;
  let remainingBitProduct = (valueIndexWithinBlock & 7u) * remainingBitsPerValue;
  let firstByteIndex = payloadByteOffset + valueIndexWithinBlock * wholeBytesPerValue +
    (valueIndexWithinBlock / 8u) * remainingBitsPerValue + remainingBitProduct / 8u;
  let firstBitWithinByte = remainingBitProduct & 7u;
  var adjustedLow = 0u;
  var adjustedHigh = 0u;
  for (var bitIndex = 0u; bitIndex < 64u; bitIndex++) {
    if (bitIndex < bitWidth) {
      let relativeBitIndex = firstBitWithinByte + bitIndex;
      let bit = (readEncodedByte(firstByteIndex + relativeBitIndex / 8u) >>
        (relativeBitIndex & 7u)) & 1u;
      if (bitIndex < 32u) {
        adjustedLow |= bit << bitIndex;
      } else {
        adjustedHigh |= bit << (bitIndex - 32u);
      }
    }
  }
  let deltaLow = adjustedLow + minimumLow;
  let carry = select(0u, 1u, deltaLow < adjustedLow);
  outputLow[OUTPUT_LOW_OFFSET + outputIndex] = deltaLow;
  outputHigh[OUTPUT_HIGH_OFFSET + outputIndex] = adjustedHigh + minimumHigh + carry;
}`}function on(e,t,n){let r=an(t,n),i=Math.ceil(t.valueCount/K);e.addComputePass({id:t.id??`gpu-parquet-delta-binary-packed-int64-unpack`,workload:{operation:`GPUParquetDeltaBinaryPackedInt64Unpacker`,commandCount:1,maximumWorkgroupCount:i,maximumInvocationCount:i*K,readByteLength:t.encodedByteLength+t.descriptorCount*6*Uint32Array.BYTES_PER_ELEMENT,writeByteLength:t.valueCount*2*Uint32Array.BYTES_PER_ELEMENT},resources:[{buffer:t.input,usage:`storage-read`},{buffer:t.miniBlockDescriptors,usage:`storage-read`},{buffer:t.outputDeltaLow,usage:`storage-write`},{buffer:t.outputDeltaHigh,usage:`storage-write`}],compile:({device:e})=>{let i=new a(e,{id:t.id,source:r,shaderLayout:{bindings:[{name:`inputWords`,type:`read-only-storage`,group:0,location:0},{name:`descriptors`,type:`read-only-storage`,group:0,location:1},{name:`outputLow`,type:`storage`,group:0,location:2},{name:`outputHigh`,type:`storage`,group:0,location:3}]}});return{encode:({computePass:e,getBuffer:r})=>{let a={inputWords:d(t.input,r),descriptors:d(t.miniBlockDescriptors,r),outputLow:d(t.outputDeltaLow,r),outputHigh:d(t.outputDeltaHigh,r)};i.dispatch(e,{bindings:a,x:n.x,y:n.y,z:n.z})},destroy:()=>i.destroy()}}})}function sn(e){for(let[t,n]of Object.entries({input:e.input,miniBlockDescriptors:e.miniBlockDescriptors,outputDeltaLow:e.outputDeltaLow,outputDeltaHigh:e.outputDeltaHigh}))m(n,`${e.id} ${t}`);for(let[t,n]of Object.entries({encodedByteLength:e.encodedByteLength,valueCount:e.valueCount,descriptorCount:e.descriptorCount,firstValueLow:e.firstValueLow,firstValueHigh:e.firstValueHigh}))if(!Number.isSafeInteger(n)||n<0||n>4294967295)throw Error(`${e.id} ${t} must be a non-negative uint32`);if(e.valueCount===0||e.valueCount>1&&e.descriptorCount===0)throw Error(`${e.id} requires values and matching descriptors`);if(e.input.length*4<e.encodedByteLength)throw Error(`${e.id} input is shorter than encodedByteLength`);if(e.miniBlockDescriptors.length<e.descriptorCount*6)throw Error(`${e.id} miniBlockDescriptors is shorter than descriptorCount`);if(e.outputDeltaLow.length<e.valueCount||e.outputDeltaHigh.length<e.valueCount)throw Error(`${e.id} outputs are shorter than valueCount`)}function cn(e,t){if(e.type!==`webgpu`||e.limits.maxComputeInvocationsPerWorkgroup<K||e.limits.maxComputeWorkgroupSizeX<K)throw Error(`${t} requires WebGPU with 256-invocation compute workgroups`)}var ln=class{id;props;constructor(e){this.id=e.id??`gpu-parquet-delta-binary-packed-int64`,this.props=Object.freeze({...e,id:this.id})}addToGraph(e){let t=this.props,n=c(e,`${this.id}-delta-low`,`uint32`,t.valueCount),r=c(e,`${this.id}-delta-high`,`uint32`,t.valueCount);new rn({...t,id:`${this.id}-unpack`,outputDeltaLow:n,outputDeltaHigh:r}).addToGraph(e),e.add(new y({id:`${this.id}-scan`,inputLow:n,inputHigh:r,outputLow:t.outputLow,outputHigh:t.outputHigh}))}},un=class{id;props;constructor(e){this.id=e.id??`gpu-parquet-delta-length-byte-array`,this.props=Object.freeze({...e,id:this.id})}addToGraph(e){new G({id:`${this.id}-lengths`,input:this.props.input,miniBlockDescriptors:this.props.miniBlockDescriptors,output:this.props.lengths,encodedByteLength:this.props.encodedByteLength,valueCount:this.props.valueCount,descriptorCount:this.props.descriptorCount,firstValue:this.props.firstValue}).addToGraph(e),e.add(new _({id:`${this.id}-offsets`,input:this.props.lengths,output:this.props.offsets,mode:`exclusive`}))}},dn=class{id;props;constructor(e){this.id=e.id??`gpu-parquet-delta-byte-array`,this.props=Object.freeze({...e,id:this.id}),gn(this.props)}addToGraph(e){if(_n(e,this.props,this.id),this.props.valueCount===0)return;vn(e.device,this.id),new G({id:`${this.id}-prefix-lengths`,input:this.props.input,miniBlockDescriptors:this.props.prefixMiniBlockDescriptors,output:this.props.prefixLengths,encodedByteLength:this.props.encodedByteLength,valueCount:this.props.valueCount,descriptorCount:this.props.prefixDescriptorCount,firstValue:this.props.firstPrefixLength}).addToGraph(e),new G({id:`${this.id}-suffix-lengths`,input:this.props.input,miniBlockDescriptors:this.props.suffixMiniBlockDescriptors,output:this.props.suffixLengths,encodedByteLength:this.props.encodedByteLength,valueCount:this.props.valueCount,descriptorCount:this.props.suffixDescriptorCount,firstValue:this.props.firstSuffixLength}).addToGraph(e);let t=this.props.valueLengths,n=c(e,`${this.id}-suffix-offsets`,`uint32`,this.props.valueCount);pn(e,this,t),e.add(new _({id:`${this.id}-value-offsets`,input:t,output:this.props.valueOffsets,mode:`exclusive`})),e.add(new _({id:`${this.id}-suffix-offsets`,input:this.props.suffixLengths,output:n,mode:`exclusive`})),this.props.outputByteCapacity>0&&mn(e,this,t,n)}};function fn(e,t,n,r){let i=e.props;return`const VALUE_COUNT: u32 = ${i.valueCount}u;
const ENCODED_BYTE_LENGTH: u32 = ${i.encodedByteLength}u;
const SUFFIX_DATA_BYTE_OFFSET: u32 = ${i.suffixDataByteOffset}u;
const SUFFIX_DATA_BYTE_LENGTH: u32 = ${i.suffixDataByteLength}u;
const OUTPUT_BYTE_CAPACITY: u32 = ${i.outputByteCapacity}u;
const INPUT_OFFSET: u32 = ${u(i.input)}u;
const PREFIX_LENGTH_OFFSET: u32 = ${u(i.prefixLengths)}u;
const SUFFIX_LENGTH_OFFSET: u32 = ${u(i.suffixLengths)}u;
const VALUE_LENGTH_OFFSET: u32 = ${u(t)}u;
const VALUE_OFFSET_OFFSET: u32 = ${u(i.valueOffsets)}u;
const SUFFIX_OFFSET_OFFSET: u32 = ${u(n)}u;
const OUTPUT_OFFSET: u32 = ${u(i.output)}u;

@group(0) @binding(0) var<storage, read> inputWords: array<u32>;
@group(0) @binding(1) var<storage, read> prefixLengths: array<u32>;
@group(0) @binding(2) var<storage, read> suffixLengths: array<u32>;
@group(0) @binding(3) var<storage, read> valueLengths: array<u32>;
@group(0) @binding(4) var<storage, read> valueOffsets: array<u32>;
@group(0) @binding(5) var<storage, read> suffixOffsets: array<u32>;
@group(0) @binding(6) var<storage, read_write> outputWords: array<u32>;

fn readInputByte(byteIndex: u32) -> u32 {
  if (byteIndex >= ENCODED_BYTE_LENGTH) { return 0u; }
  let word = inputWords[INPUT_OFFSET + byteIndex / 4u];
  return (word >> ((byteIndex & 3u) * 8u)) & 255u;
}

fn findValueRow(byteIndex: u32) -> u32 {
  var lower = 0u;
  var upper = VALUE_COUNT;
  while (lower < upper) {
    let middle = lower + (upper - lower) / 2u;
    if (valueOffsets[VALUE_OFFSET_OFFSET + middle] <= byteIndex) {
      lower = middle + 1u;
    } else {
      upper = middle;
    }
  }
  return lower - 1u;
}

fn resolveOutputByte(byteIndex: u32, totalByteLength: u32) -> u32 {
  if (byteIndex >= totalByteLength) { return 0u; }
  var row = findValueRow(byteIndex);
  let position = byteIndex - valueOffsets[VALUE_OFFSET_OFFSET + row];
  for (var depth = 0u; depth < VALUE_COUNT; depth++) {
    let prefixLength = prefixLengths[PREFIX_LENGTH_OFFSET + row];
    if (position >= prefixLength) {
      let suffixIndex = position - prefixLength;
      let suffixLength = suffixLengths[SUFFIX_LENGTH_OFFSET + row];
      if (suffixIndex >= suffixLength) { return 0u; }
      let sourceByteIndex = SUFFIX_DATA_BYTE_OFFSET +
        suffixOffsets[SUFFIX_OFFSET_OFFSET + row] + suffixIndex;
      if (sourceByteIndex - SUFFIX_DATA_BYTE_OFFSET >= SUFFIX_DATA_BYTE_LENGTH) { return 0u; }
      return readInputByte(sourceByteIndex);
    }
    if (row == 0u) { return 0u; }
    row -= 1u;
  }
  return 0u;
}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${o(r,256)}
  let outputWordIndex = index;
  let outputByteIndex = outputWordIndex * 4u;
  if (outputByteIndex >= OUTPUT_BYTE_CAPACITY) { return; }
  let finalRow = VALUE_COUNT - 1u;
  let totalByteLength = valueOffsets[VALUE_OFFSET_OFFSET + finalRow] +
    valueLengths[VALUE_LENGTH_OFFSET + finalRow];
  var outputWord = 0u;
  for (var byteInWord = 0u; byteInWord < 4u; byteInWord++) {
    let byteIndex = outputByteIndex + byteInWord;
    if (byteIndex < OUTPUT_BYTE_CAPACITY) {
      outputWord |= resolveOutputByte(byteIndex, totalByteLength) << (byteInWord * 8u);
    }
  }
  outputWords[OUTPUT_OFFSET + outputWordIndex] = outputWord;
}`}function pn(e,t,n){let r=t.props,i=s(`GPUParquetDeltaByteArrayDecoder.lengths`,r.valueCount,256,e.device.limits.maxComputeWorkgroupsPerDimension),a=`const VALUE_COUNT: u32 = ${r.valueCount}u;
const PREFIX_OFFSET: u32 = ${u(r.prefixLengths)}u;
const SUFFIX_OFFSET: u32 = ${u(r.suffixLengths)}u;
const OUTPUT_OFFSET: u32 = ${u(n)}u;
@group(0) @binding(0) var<storage, read> prefixLengths: array<u32>;
@group(0) @binding(1) var<storage, read> suffixLengths: array<u32>;
@group(0) @binding(2) var<storage, read_write> valueLengths: array<u32>;
@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${o(i,256)}
  if (index >= VALUE_COUNT) { return; }
  valueLengths[OUTPUT_OFFSET + index] =
    prefixLengths[PREFIX_OFFSET + index] + suffixLengths[SUFFIX_OFFSET + index];
}`;hn(e,{id:`${t.id}-value-lengths`,operation:`GPUParquetDeltaByteArrayDecoder.lengths`,source:a,dispatchLayout:i,length:r.valueCount,bindings:[[`prefixLengths`,r.prefixLengths,`storage-read`],[`suffixLengths`,r.suffixLengths,`storage-read`],[`valueLengths`,n,`storage-write`]]})}function mn(e,t,n,r){let i=Math.ceil(t.props.outputByteCapacity/4),a=s(`GPUParquetDeltaByteArrayDecoder.reconstruct`,i,256,e.device.limits.maxComputeWorkgroupsPerDimension),o=fn(t,n,r,a);hn(e,{id:`${t.id}-reconstruct`,operation:`GPUParquetDeltaByteArrayDecoder.reconstruct`,source:o,dispatchLayout:a,length:i,bindings:[[`inputWords`,t.props.input,`storage-read`],[`prefixLengths`,t.props.prefixLengths,`storage-read`],[`suffixLengths`,t.props.suffixLengths,`storage-read`],[`valueLengths`,n,`storage-read`],[`valueOffsets`,t.props.valueOffsets,`storage-read`],[`suffixOffsets`,r,`storage-read`],[`outputWords`,t.props.output,`storage-write`]]})}function hn(e,t){let n=Math.ceil(t.length/256);e.addComputePass({id:t.id,workload:{operation:t.operation,commandCount:1,maximumWorkgroupCount:n,maximumInvocationCount:n*256,readByteLength:t.bindings.filter(e=>e[2]===`storage-read`).reduce((e,t)=>e+t[1].length*4,0),writeByteLength:t.bindings.filter(e=>e[2]===`storage-write`).reduce((e,t)=>e+t[1].length*4,0)},resources:t.bindings.map(e=>({buffer:e[1],usage:e[2]})),compile:({device:e})=>{let n=new a(e,{id:t.id,source:t.source,shaderLayout:{bindings:t.bindings.map((e,t)=>({name:e[0],type:e[2]===`storage-read`?`read-only-storage`:`storage`,group:0,location:t}))}});return{encode:({computePass:e,getBuffer:r})=>{let i={};for(let e of t.bindings)i[e[0]]=d(e[1],r);let a=i;n.dispatch(e,{bindings:a,x:t.dispatchLayout.x,y:t.dispatchLayout.y,z:t.dispatchLayout.z})},destroy:()=>n.destroy()}}})}function gn(e){for(let[t,n]of Object.entries({input:e.input,prefixMiniBlockDescriptors:e.prefixMiniBlockDescriptors,suffixMiniBlockDescriptors:e.suffixMiniBlockDescriptors,prefixLengths:e.prefixLengths,suffixLengths:e.suffixLengths,valueLengths:e.valueLengths,valueOffsets:e.valueOffsets,output:e.output}))m(n,`${e.id} ${t}`);for(let[t,n]of Object.entries({encodedByteLength:e.encodedByteLength,suffixDataByteOffset:e.suffixDataByteOffset,suffixDataByteLength:e.suffixDataByteLength,outputByteCapacity:e.outputByteCapacity,valueCount:e.valueCount,prefixDescriptorCount:e.prefixDescriptorCount,suffixDescriptorCount:e.suffixDescriptorCount}))if(!Number.isSafeInteger(n)||n<0||n>4294967295)throw Error(`${e.id} ${t} must be a non-negative uint32`);if(e.valueCount===0)throw Error(`${e.id} valueCount must be positive`);if(e.input.length*4<e.encodedByteLength)throw Error(`${e.id} input is shorter than encodedByteLength`);if(e.suffixDataByteOffset+e.suffixDataByteLength>e.encodedByteLength)throw Error(`${e.id} suffix data exceeds encodedByteLength`);for(let[t,n]of Object.entries({prefixLengths:e.prefixLengths,suffixLengths:e.suffixLengths,valueLengths:e.valueLengths,valueOffsets:e.valueOffsets}))if(n.length<e.valueCount)throw Error(`${e.id} ${t} is shorter than valueCount`);if(e.output.length*4<e.outputByteCapacity)throw Error(`${e.id} output is shorter than outputByteCapacity`);let t=[e.prefixLengths.buffer,e.suffixLengths.buffer,e.valueLengths.buffer,e.valueOffsets.buffer,e.output.buffer];if(new Set(t).size!==t.length)throw Error(`${e.id} writable views must use separate buffers`);if(t.includes(e.input.buffer))throw Error(`${e.id} input and writable views must use separate buffers`)}function _n(e,t,n){for(let r of[t.input,t.prefixMiniBlockDescriptors,t.suffixMiniBlockDescriptors,t.prefixLengths,t.suffixLengths,t.valueLengths,t.valueOffsets,t.output])if(r.buffer.graph!==e)throw Error(`${n} views must belong to the target GPUCommandGraph`)}function vn(e,t){if(e.type!==`webgpu`||e.limits.maxComputeInvocationsPerWorkgroup<256||e.limits.maxComputeWorkgroupSizeX<256)throw Error(`${t} requires WebGPU with 256-invocation compute workgroups`)}var yn=class{id;input;output;valueCount;constructor(e){if(this.id=e.id??`gpu-parquet-plain-boolean`,this.input=e.input,this.output=e.output,this.valueCount=e.valueCount,m(this.input,`${this.id} input`),m(this.output,`${this.id} output`),!Number.isSafeInteger(this.valueCount)||this.valueCount<0||this.valueCount>4294967295)throw Error(`${this.id} valueCount must be a non-negative uint32`);if(this.input.length<Math.ceil(this.valueCount/32))throw Error(`${this.id} input is shorter than the packed boolean payload`);if(this.output.length<this.valueCount)throw Error(`${this.id} output is shorter than valueCount`);if(this.input.buffer===this.output.buffer)throw Error(`${this.id} input and output must use separate buffers`)}addToGraph(e){if(Sn(e,this.input,`${this.id} input`),Sn(e,this.output,`${this.id} output`),this.valueCount===0)return;Cn(e.device,this.id);let t=s(`GPUParquetPlainBooleanDecoder`,this.valueCount,256,e.device.limits.maxComputeWorkgroupsPerDimension);xn(e,this,t)}};function bn(e,t){return`const VALUE_COUNT: u32 = ${e.valueCount}u;
const INPUT_OFFSET: u32 = ${u(e.input)}u;
const OUTPUT_OFFSET: u32 = ${u(e.output)}u;

@group(0) @binding(0) var<storage, read> inputWords: array<u32>;
@group(0) @binding(1) var<storage, read_write> outputValues: array<u32>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${o(t,256)}
  let valueIndex = index;
  if (valueIndex >= VALUE_COUNT) { return; }
  let inputWord = inputWords[INPUT_OFFSET + valueIndex / 32u];
  outputValues[OUTPUT_OFFSET + valueIndex] = (inputWord >> (valueIndex & 31u)) & 1u;
}`}function xn(e,t,n){let r=bn(t,n),i=Math.ceil(t.valueCount/256);e.addComputePass({id:t.id,workload:{operation:`GPUParquetPlainBooleanDecoder`,commandCount:1,maximumWorkgroupCount:i,maximumInvocationCount:i*256,readByteLength:Math.ceil(t.valueCount/8),writeByteLength:t.valueCount*Uint32Array.BYTES_PER_ELEMENT},resources:[{buffer:t.input,usage:`storage-read`},{buffer:t.output,usage:`storage-write`}],compile:({device:e})=>{let i=new a(e,{id:t.id,source:r,shaderLayout:{bindings:[{name:`inputWords`,type:`read-only-storage`,group:0,location:0},{name:`outputValues`,type:`storage`,group:0,location:1}]}});return{encode:({computePass:e,getBuffer:r})=>{let a={inputWords:d(t.input,r),outputValues:d(t.output,r)};i.dispatch(e,{bindings:a,x:n.x,y:n.y,z:n.z})},destroy:()=>i.destroy()}}})}function Sn(e,t,n){if(t.buffer.graph!==e)throw Error(`${n} belongs to a different GPUCommandGraph`)}function Cn(e,t){if(e.type!==`webgpu`||e.limits.maxComputeInvocationsPerWorkgroup<256||e.limits.maxComputeWorkgroupSizeX<256)throw Error(`${t} requires WebGPU with 256-invocation compute workgroups`)}var wn=class{id;props;constructor(e){this.id=e.id??`gpu-parquet-plain-byte-array`,this.props=Object.freeze({...e,id:this.id})}addToGraph(e){e.add(new M({id:this.id,source:this.props.input,sourceOffsets:this.props.sourceOffsets,lengths:this.props.valueLengths,outputOffsets:this.props.valueOffsets,output:this.props.output,sourceByteLength:this.props.encodedByteLength,outputByteCapacity:this.props.outputByteLength}))}},q=class{id;input;runDescriptors;output;encodedByteLength;valueCount;runCount;bitWidth;constructor(e){this.id=e.id??`gpu-parquet-rle-bit-packed`,this.input=e.input,this.runDescriptors=e.runDescriptors,this.output=e.output,this.encodedByteLength=e.encodedByteLength,this.valueCount=e.valueCount,this.runCount=e.runCount,this.bitWidth=e.bitWidth,Dn(this)}addToGraph(e){if(On(e,this.input,`${this.id} input`),On(e,this.runDescriptors,`${this.id} runDescriptors`),On(e,this.output,`${this.id} output`),this.valueCount===0)return;kn(e.device,this.id);let t=s(`GPUParquetRleBitPackedDecoder`,this.valueCount,256,e.device.limits.maxComputeWorkgroupsPerDimension);En(e,this,t)}};function Tn(e,t){let n=e.bitWidth===32?4294967295:2**e.bitWidth-1;return`const ENCODED_BYTE_LENGTH: u32 = ${e.encodedByteLength}u;
const VALUE_COUNT: u32 = ${e.valueCount}u;
const RUN_COUNT: u32 = ${e.runCount}u;
const BIT_WIDTH: u32 = ${e.bitWidth}u;
const VALUE_MASK: u32 = ${n}u;
const INPUT_OFFSET: u32 = ${u(e.input)}u;
const DESCRIPTOR_OFFSET: u32 = ${u(e.runDescriptors)}u;
const OUTPUT_OFFSET: u32 = ${u(e.output)}u;

@group(0) @binding(0) var<storage, read> inputWords: array<u32>;
@group(0) @binding(1) var<storage, read> descriptors: array<u32>;
@group(0) @binding(2) var<storage, read_write> outputValues: array<u32>;

fn readEncodedByte(encodedByteIndex: u32) -> u32 {
  if (encodedByteIndex >= ENCODED_BYTE_LENGTH) { return 0u; }
  let encodedWord = inputWords[INPUT_OFFSET + encodedByteIndex / 4u];
  return (encodedWord >> ((encodedByteIndex & 3u) * 8u)) & 255u;
}

fn readRunValue(payloadByteOffset: u32) -> u32 {
  var value = 0u;
  let byteCount = (BIT_WIDTH + 7u) / 8u;
  for (var byteIndex = 0u; byteIndex < 4u; byteIndex++) {
    if (byteIndex < byteCount) {
      value |= readEncodedByte(payloadByteOffset + byteIndex) << (byteIndex * 8u);
    }
  }
  return value & VALUE_MASK;
}

fn readBitPackedValue(payloadByteOffset: u32, valueIndexWithinRun: u32) -> u32 {
  let bitOffset = valueIndexWithinRun * BIT_WIDTH;
  let firstByteOffset = payloadByteOffset + bitOffset / 8u;
  let bitShift = bitOffset & 7u;
  var packedValue = 0u;
  for (var byteIndex = 0u; byteIndex < 4u; byteIndex++) {
    packedValue |= readEncodedByte(firstByteOffset + byteIndex) << (byteIndex * 8u);
  }
  var value = packedValue >> bitShift;
  if (bitShift != 0u) {
    value |= readEncodedByte(firstByteOffset + 4u) << (32u - bitShift);
  }
  return value & VALUE_MASK;
}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${o(t,256)}
  let outputIndex = index;
  if (outputIndex >= VALUE_COUNT) { return; }

  var lowerRunIndex = 0u;
  var upperRunIndex = RUN_COUNT;
  while (lowerRunIndex < upperRunIndex) {
    let middleRunIndex = lowerRunIndex + (upperRunIndex - lowerRunIndex) / 2u;
    let runOutputOffset = descriptors[DESCRIPTOR_OFFSET + middleRunIndex * 4u];
    if (runOutputOffset <= outputIndex) {
      lowerRunIndex = middleRunIndex + 1u;
    } else {
      upperRunIndex = middleRunIndex;
    }
  }
  let runIndex = lowerRunIndex - 1u;
  let descriptorIndex = DESCRIPTOR_OFFSET + runIndex * 4u;
  let runOutputOffset = descriptors[descriptorIndex];
  let payloadByteOffset = descriptors[descriptorIndex + 2u];
  let runKind = descriptors[descriptorIndex + 3u];
  let valueIndexWithinRun = outputIndex - runOutputOffset;
  var value = readRunValue(payloadByteOffset);
  if (runKind == 1u) {
    value = readBitPackedValue(payloadByteOffset, valueIndexWithinRun);
  }
  outputValues[OUTPUT_OFFSET + outputIndex] = value;
}`}function En(e,t,n){let r=Tn(t,n);e.addComputePass({id:t.id,workload:{operation:`GPUParquetRleBitPackedDecoder`,commandCount:1,maximumWorkgroupCount:Math.ceil(t.valueCount/256),maximumInvocationCount:Math.ceil(t.valueCount/256)*256,readByteLength:t.encodedByteLength+t.runCount*4*Uint32Array.BYTES_PER_ELEMENT,writeByteLength:t.valueCount*Uint32Array.BYTES_PER_ELEMENT},resources:[{buffer:t.input,usage:`storage-read`},{buffer:t.runDescriptors,usage:`storage-read`},{buffer:t.output,usage:`storage-write`}],compile:({device:e})=>{let i=new a(e,{id:t.id,source:r,shaderLayout:{bindings:[{name:`inputWords`,type:`read-only-storage`,group:0,location:0},{name:`descriptors`,type:`read-only-storage`,group:0,location:1},{name:`outputValues`,type:`storage`,group:0,location:2}]}});return{encode:({computePass:e,getBuffer:r})=>{let a={inputWords:d(t.input,r),descriptors:d(t.runDescriptors,r),outputValues:d(t.output,r)};i.dispatch(e,{bindings:a,x:n.x,y:n.y,z:n.z})},destroy:()=>i.destroy()}}})}function Dn(e){if(m(e.input,`${e.id} input`),m(e.runDescriptors,`${e.id} runDescriptors`),m(e.output,`${e.id} output`),!Number.isSafeInteger(e.bitWidth)||e.bitWidth<0||e.bitWidth>32)throw Error(`${e.id} bitWidth must be an integer from 0 through 32`);if(!Number.isSafeInteger(e.valueCount)||e.valueCount<0)throw Error(`${e.id} valueCount must be a non-negative integer`);if(!Number.isSafeInteger(e.runCount)||e.runCount<0)throw Error(`${e.id} runCount must be a non-negative integer`);if(e.valueCount>0&&e.runCount===0)throw Error(`${e.id} requires at least one run for non-empty output`);if(!Number.isSafeInteger(e.encodedByteLength)||e.encodedByteLength<0)throw Error(`${e.id} encodedByteLength must be a non-negative integer`);if(e.input.length<Math.ceil(e.encodedByteLength/4))throw Error(`${e.id} input is shorter than encodedByteLength`);if(e.runDescriptors.length<e.runCount*4)throw Error(`${e.id} runDescriptors is shorter than runCount`);if(e.output.length<e.valueCount)throw Error(`${e.id} output is shorter than valueCount`);if(e.output.buffer===e.input.buffer||e.output.buffer===e.runDescriptors.buffer)throw Error(`${e.id} output must use a separate buffer`)}function On(e,t,n){if(t.buffer.graph!==e)throw Error(`${n} belongs to a different GPUCommandGraph`)}function kn(e,t){if(e.type!==`webgpu`||e.limits.maxComputeInvocationsPerWorkgroup<256||e.limits.maxComputeWorkgroupSizeX<256)throw Error(`${t} requires WebGPU with 256-invocation compute workgroups`)}var An=class{id;dictionary;indices;output;stats;constructor(e){if(this.id=e.id??`gpu-parquet-dictionary`,this.dictionary=e.dictionary,this.indices=e.indices,this.output=e.output,this.stats=jn(e.valueCount,e.dictionaryValueCount,e.byteWidth),m(this.dictionary,`${this.id} dictionary`),m(this.indices,`${this.id} indices`),m(this.output,`${this.id} output`),this.dictionary.length<Math.ceil(this.stats.dictionaryByteLength/4))throw Error(`${this.id} dictionary is shorter than dictionaryValueCount * byteWidth`);if(this.indices.length<this.stats.valueCount)throw Error(`${this.id} indices is shorter than valueCount`);if(this.output.length<this.stats.outputWordCount)throw Error(`${this.id} output is shorter than valueCount * byteWidth`);if(this.output.buffer===this.dictionary.buffer||this.output.buffer===this.indices.buffer)throw Error(`${this.id} output must use a separate buffer`)}addToGraph(e){if(Fn(e,this.dictionary,`${this.id} dictionary`),Fn(e,this.indices,`${this.id} indices`),Fn(e,this.output,`${this.id} output`),this.stats.outputWordCount===0)return;In(e.device,this.id);let t=s(`GPUParquetDictionaryDecoder`,this.stats.outputWordCount,256,e.device.limits.maxComputeWorkgroupsPerDimension);Nn(e,this,t)}};function jn(e,t,n){Pn(`valueCount`,e,!0),Pn(`dictionaryValueCount`,t,!0),Pn(`byteWidth`,n,!1);let r=t*n,i=e*n;if(!Number.isSafeInteger(r)||r>4294967295||!Number.isSafeInteger(i)||i>4294967295)throw Error(`GPU Parquet dictionary byte lengths must fit in a uint32 index range`);let a=Math.ceil(i/4);return Object.freeze({valueCount:e,dictionaryValueCount:t,byteWidth:n,dictionaryByteLength:r,outputByteLength:i,outputWordCount:a,workgroupCount:Math.ceil(a/256)})}function Mn(e,t){let{stats:n}=e;return`const DICTIONARY_VALUE_COUNT: u32 = ${n.dictionaryValueCount}u;
const BYTE_WIDTH: u32 = ${n.byteWidth}u;
const OUTPUT_BYTE_LENGTH: u32 = ${n.outputByteLength}u;
const OUTPUT_WORD_COUNT: u32 = ${n.outputWordCount}u;
const DICTIONARY_OFFSET: u32 = ${u(e.dictionary)}u;
const INDEX_OFFSET: u32 = ${u(e.indices)}u;
const OUTPUT_OFFSET: u32 = ${u(e.output)}u;

@group(0) @binding(0) var<storage, read> dictionaryWords: array<u32>;
@group(0) @binding(1) var<storage, read> dictionaryIndices: array<u32>;
@group(0) @binding(2) var<storage, read_write> outputWords: array<u32>;

fn readDictionaryByte(dictionaryByteIndex: u32) -> u32 {
  let dictionaryWord = dictionaryWords[DICTIONARY_OFFSET + dictionaryByteIndex / 4u];
  return (dictionaryWord >> ((dictionaryByteIndex & 3u) * 8u)) & 255u;
}

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${o(t,256)}
  let outputWordIndex = index;
  if (outputWordIndex >= OUTPUT_WORD_COUNT) { return; }
  let outputByteBase = outputWordIndex * 4u;
  var outputWord = 0u;
  for (var byteLane = 0u; byteLane < 4u; byteLane++) {
    let outputByteIndex = outputByteBase + byteLane;
    if (outputByteIndex < OUTPUT_BYTE_LENGTH) {
      let valueIndex = outputByteIndex / BYTE_WIDTH;
      let byteIndexWithinValue = outputByteIndex - valueIndex * BYTE_WIDTH;
      let dictionaryIndex = dictionaryIndices[INDEX_OFFSET + valueIndex];
      if (dictionaryIndex < DICTIONARY_VALUE_COUNT) {
        let dictionaryByteIndex = dictionaryIndex * BYTE_WIDTH + byteIndexWithinValue;
        outputWord |= readDictionaryByte(dictionaryByteIndex) << (byteLane * 8u);
      }
    }
  }
  outputWords[OUTPUT_OFFSET + outputWordIndex] = outputWord;
}`}function Nn(e,t,n){let r=Mn(t,n);e.addComputePass({id:t.id,workload:{operation:`GPUParquetDictionaryDecoder`,commandCount:1,maximumWorkgroupCount:t.stats.workgroupCount,maximumInvocationCount:t.stats.workgroupCount*256,readByteLength:t.stats.dictionaryByteLength+t.stats.valueCount*Uint32Array.BYTES_PER_ELEMENT,writeByteLength:t.stats.outputByteLength},resources:[{buffer:t.dictionary,usage:`storage-read`},{buffer:t.indices,usage:`storage-read`},{buffer:t.output,usage:`storage-write`}],compile:({device:e})=>{let i=new a(e,{id:t.id,source:r,shaderLayout:{bindings:[{name:`dictionaryWords`,type:`read-only-storage`,group:0,location:0},{name:`dictionaryIndices`,type:`read-only-storage`,group:0,location:1},{name:`outputWords`,type:`storage`,group:0,location:2}]}});return{encode:({computePass:e,getBuffer:r})=>{let a={dictionaryWords:d(t.dictionary,r),dictionaryIndices:d(t.indices,r),outputWords:d(t.output,r)};i.dispatch(e,{bindings:a,x:n.x,y:n.y,z:n.z})},destroy:()=>i.destroy()}}})}function Pn(e,t,n){if(!Number.isSafeInteger(t)||t<+!n||t>4294967295)throw Error(`GPU Parquet ${e} must be a ${n?`non-negative`:`positive`} uint32`)}function Fn(e,t,n){if(t.buffer.graph!==e)throw Error(`${n} belongs to a different GPUCommandGraph`)}function In(e,t){if(e.type!==`webgpu`||e.limits.maxComputeInvocationsPerWorkgroup<256||e.limits.maxComputeWorkgroupSizeX<256)throw Error(`${t} requires WebGPU with 256-invocation compute workgroups`)}var Ln=class{id;props;constructor(e){this.id=e.id??`gpu-parquet-rle-dictionary`,this.props=Object.freeze({...e,id:this.id})}addToGraph(e){let t=c(e,`${this.id}-indices`,`uint32`,this.props.valueCount);new q({id:`${this.id}-indices`,input:this.props.input,runDescriptors:this.props.runDescriptors,output:t,encodedByteLength:this.props.encodedByteLength,valueCount:this.props.valueCount,runCount:this.props.runCount,bitWidth:this.props.bitWidth}).addToGraph(e),new An({id:`${this.id}-gather`,dictionary:this.props.dictionary,indices:t,output:this.props.output,valueCount:this.props.valueCount,dictionaryValueCount:this.props.dictionaryValueCount,byteWidth:this.props.byteWidth}).addToGraph(e)}};function Rn(t,n){let r=n.uploadData.byteLength>0?n.uploadData:new Uint32Array(1);return t.createBuffer({id:`gpu-parquet-page-batch-input`,data:r,usage:e.STORAGE|e.COPY_DST|e.COPY_SRC})}function zn(t,n,r){let i=t.importBuffer({id:`${t.id}-parquet-page-batch-input`,byteLength:Math.max(n.uploadData.byteLength,4),usage:e.STORAGE|e.COPY_DST|e.COPY_SRC},r),a=new Map;for(let e=0;e<n.dictionaries.length;e++){let r=n.dictionaries[e];r&&a.set(r,Un(t,i,r,e))}let o=n.lzByteStreamSplitBatch&&Bn(t.device,n.uploadData.byteLength,n.lzByteStreamSplitBatch)?Vn(t,i,n.uploadData.byteLength,n.lzByteStreamSplitBatch):new Map,s=n.pages.map((e,n)=>e.mode===`cpu-fallback`?e:Hn(t,i,e,a,o.get(n)));return Object.freeze({inputBuffer:r,pages:Object.freeze(s)})}function Bn(e,t,n){let r=e.limits.maxStorageBufferBindingSize;return t<=r&&n.outputByteLength<=r&&n.pageIndices.length<=e.limits.maxComputeWorkgroupsPerDimension}function Vn(t,n,r,i){let a=t.createDataView(n,{format:`uint32`,length:Math.ceil(r/Uint32Array.BYTES_PER_ELEMENT)}),o=J(t,n,i.jobs),s=Y(t,`${t.id}-parquet-lz-byte-stream-split-input`,i.outputByteLength),c=Y(t,`${t.id}-parquet-lz-byte-stream-split-output`,i.outputByteLength,e.STORAGE|e.COPY_SRC);t.add(new ge({id:`${t.id}-parquet-lz-byte-batch`,upload:a,jobs:o,output:s,jobCount:i.pageIndices.length,outputByteLength:i.outputByteLength,maximumOutputWordCount:i.maximumOutputWordCount})),new zt({id:`${t.id}-parquet-byte-stream-split-batch`,input:s,jobs:o,output:c,jobCount:i.pageIndices.length,outputByteLength:i.outputByteLength,maximumOutputWordCount:i.maximumOutputWordCount}).addToGraph(t);let l=new Map;for(let e=0;e<i.pageIndices.length;e++){let n=i.outputs[e];l.set(i.pageIndices[e],t.createDataView(c.buffer,{format:`uint32`,length:Math.ceil(n.byteLength/Uint32Array.BYTES_PER_ELEMENT),byteOffset:n.byteOffset}))}return l}function Hn(e,t,n,r,i){let a=`parquet-${n.columnIndex}-${n.pageOrdinal}`,o=J(e,t,n.encodedValues),s=i??(n.compression?Wn(e,t,n.compression,a):o),c=n.repetitionLevels?Gn(e,t,n.repetitionLevels,`${a}-repetition`):void 0,l=n.definitionLevels?Gn(e,t,n.definitionLevels,`${a}-definition`):void 0,u=i?Object.freeze({layout:`packed-bytes`,values:i,valueCount:n.values.valueCount,byteLength:n.values.decodedByteLength}):Kn(e,t,s,n.values,a,r);return Object.freeze({mode:`gpu`,plan:n,values:u,repetitionLevels:c,definitionLevels:l})}function Un(e,t,n,r){let i=`parquet-${r}-dictionary`,a=J(e,t,n.encodedValues),o=n.kind===`fixed`&&n.compression?Wn(e,t,n.compression,i):a;if(n.kind===`fixed`)return Object.freeze({plan:n,values:o});let s=Y(e,`${i}-values`,n.decodedByteLength),c=J(e,t,n.valueLengths),l=J(e,t,n.valueOffsets);return new wn({id:i,input:o,sourceOffsets:J(e,t,n.sourceOffsets),valueLengths:c,valueOffsets:l,output:s,encodedByteLength:n.encodedValues.byteLength,outputByteLength:n.decodedByteLength}).addToGraph(e),Object.freeze({plan:n,values:s,lengths:c,offsets:l})}function Wn(t,n,r,i){let a=J(t,n,r.input),o=J(t,n,r.descriptors),s=Y(t,`${i}-${r.codec.toLowerCase()}-output`,r.outputByteLength,e.STORAGE|e.COPY_SRC);return r.codec===`SNAPPY`?new Mt({id:`${i}-snappy`,input:a,descriptors:o,output:s,compressedByteLength:r.input.byteLength,outputByteLength:r.outputByteLength,descriptorCount:r.descriptorCount}).addToGraph(t):new At({id:`${i}-lz4-raw`,input:a,descriptors:o,output:s,compressedByteLength:r.input.byteLength,outputByteLength:r.outputByteLength,descriptorCount:r.descriptorCount}).addToGraph(t),s}function Gn(e,t,n,r){let i=J(e,t,n.input),a=X(e,`${r}-output`,n.valueCount);return n.encoding===`RLE`?new q({id:r,input:i,runDescriptors:J(e,t,n.runDescriptors),output:a,encodedByteLength:n.input.byteLength,valueCount:n.valueCount,runCount:n.runPlan.runCount,bitWidth:n.bitWidth}).addToGraph(e):new Nt({id:r,input:i,output:a,encodedByteLength:n.input.byteLength,valueCount:n.valueCount,bitWidth:n.bitWidth}).addToGraph(e),a}function Kn(t,n,r,i,a,o){switch(i.kind){case`plain-fixed`:return Object.freeze({layout:`packed-bytes`,values:r,valueCount:i.valueCount,byteLength:i.decodedByteLength});case`byte-stream-split`:{let n=Y(t,`${a}-values`,i.decodedByteLength,e.STORAGE|e.COPY_SRC);return new Wt({id:`${a}-byte-stream-split`,input:r,output:n,valueCount:i.valueCount,byteWidth:i.byteWidth}).addToGraph(t),Object.freeze({layout:`packed-bytes`,values:n,valueCount:i.valueCount,byteLength:i.decodedByteLength})}case`plain-boolean`:{let e=X(t,`${a}-values`,i.valueCount);return new yn({id:`${a}-plain-boolean`,input:r,output:e,valueCount:i.valueCount}).addToGraph(t),Object.freeze({layout:`uint32`,values:e,valueCount:i.valueCount,byteLength:i.decodedByteLength})}case`empty-byte-array`:return Object.freeze({layout:`byte-array`,values:r,lengths:X(t,`${a}-lengths`,0),offsets:X(t,`${a}-offsets`,0),valueCount:0,byteLength:0});case`rle-boolean`:{let e=X(t,`${a}-values`,i.valueCount);return new q({id:`${a}-rle-boolean`,input:r,runDescriptors:J(t,n,i.runDescriptors),output:e,encodedByteLength:r.length*4,valueCount:i.valueCount,runCount:i.runPlan.runCount,bitWidth:1}).addToGraph(t),Object.freeze({layout:`uint32`,values:e,valueCount:i.valueCount,byteLength:i.decodedByteLength})}case`plain-byte-array`:{let o=Y(t,`${a}-values`,i.decodedByteLength,e.STORAGE|e.COPY_SRC),s=J(t,n,i.valueLengths),c=J(t,n,i.valueOffsets);return new wn({id:`${a}-plain-byte-array`,input:r,sourceOffsets:J(t,n,i.sourceOffsets),valueLengths:s,valueOffsets:c,output:o,encodedByteLength:r.length*4,outputByteLength:i.decodedByteLength}).addToGraph(t),Object.freeze({layout:`byte-array`,values:o,lengths:s,offsets:c,valueCount:i.valueCount,byteLength:i.decodedByteLength})}case`delta-binary-packed-int32`:{let e=X(t,`${a}-values`,i.valueCount);return new G({id:`${a}-delta-int32`,input:r,miniBlockDescriptors:J(t,n,i.miniBlockDescriptors),output:e,encodedByteLength:r.length*4,valueCount:i.valueCount,descriptorCount:i.deltaPlan.descriptorCount,firstValue:i.deltaPlan.firstValue}).addToGraph(t),Object.freeze({layout:`uint32`,values:e,valueCount:i.valueCount,byteLength:i.decodedByteLength})}case`delta-binary-packed-int64`:{let e=X(t,`${a}-values-low`,i.valueCount),o=X(t,`${a}-values-high`,i.valueCount);return new ln({id:`${a}-delta-int64`,input:r,miniBlockDescriptors:J(t,n,i.miniBlockDescriptors),outputLow:e,outputHigh:o,encodedByteLength:r.length*4,valueCount:i.valueCount,descriptorCount:i.deltaPlan.descriptorCount,firstValueLow:i.deltaPlan.firstValueLow,firstValueHigh:i.deltaPlan.firstValueHigh}).addToGraph(t),Object.freeze({layout:`split-uint64`,low:e,high:o,valueCount:i.valueCount,byteLength:i.decodedByteLength})}case`delta-length-byte-array`:{let e=X(t,`${a}-lengths`,i.valueCount),o=X(t,`${a}-offsets`,i.valueCount);return new un({id:`${a}-delta-length-byte-array`,input:r,miniBlockDescriptors:J(t,n,i.miniBlockDescriptors),lengths:e,offsets:o,encodedByteLength:r.length*4,valueCount:i.valueCount,descriptorCount:i.deltaPlan.lengthPlan.descriptorCount,firstValue:i.deltaPlan.lengthPlan.firstValue}).addToGraph(t),Object.freeze({layout:`byte-array`,values:J(t,n,i.payload),lengths:e,offsets:o,valueCount:i.valueCount,byteLength:i.decodedByteLength})}case`delta-byte-array`:{let o=X(t,`${a}-prefix-lengths`,i.valueCount),s=X(t,`${a}-suffix-lengths`,i.valueCount),c=X(t,`${a}-lengths`,i.valueCount),l=X(t,`${a}-offsets`,i.valueCount),u=Y(t,`${a}-values`,i.decodedByteLength,e.STORAGE|e.COPY_SRC);return new dn({id:`${a}-delta-byte-array`,input:r,prefixMiniBlockDescriptors:J(t,n,i.prefixMiniBlockDescriptors),suffixMiniBlockDescriptors:J(t,n,i.suffixMiniBlockDescriptors),prefixLengths:o,suffixLengths:s,valueLengths:c,valueOffsets:l,output:u,encodedByteLength:r.length*4,suffixDataByteOffset:i.deltaPlan.suffixDataByteOffset,suffixDataByteLength:i.deltaPlan.suffixDataByteLength,outputByteCapacity:i.decodedByteLength,valueCount:i.valueCount,prefixDescriptorCount:i.deltaPlan.prefixLengthPlan.descriptorCount,suffixDescriptorCount:i.deltaPlan.suffixLengthPlan.descriptorCount,firstPrefixLength:i.deltaPlan.prefixLengthPlan.firstValue,firstSuffixLength:i.deltaPlan.suffixLengthPlan.firstValue}).addToGraph(t),Object.freeze({layout:`byte-array`,values:u,lengths:c,offsets:l,valueCount:i.valueCount,byteLength:i.decodedByteLength})}case`dictionary-fixed`:{let s=o.get(i.dictionary);if(!s||s.plan.kind!==`fixed`)throw Error(`${a} fixed dictionary graph resource is missing`);let c=Y(t,`${a}-values`,i.decodedByteLength,e.STORAGE|e.COPY_SRC);return new Ln({id:`${a}-dictionary`,input:r,runDescriptors:J(t,n,i.runDescriptors),dictionary:s.values,output:c,encodedByteLength:r.length*4,valueCount:i.valueCount,runCount:i.indicesPlan.runPlan.runCount,bitWidth:i.indicesPlan.bitWidth,dictionaryValueCount:s.plan.valueCount,byteWidth:s.plan.byteWidth}).addToGraph(t),Object.freeze({layout:`packed-bytes`,values:c,valueCount:i.valueCount,byteLength:i.decodedByteLength})}case`dictionary-byte-array`:{let s=o.get(i.dictionary);if(!s||s.plan.kind!==`byte-array`||!s.lengths||!s.offsets)throw Error(`${a} byte-array dictionary graph resource is missing`);let l=c(t,`${a}-indices`,`uint32`,i.valueCount);new q({id:`${a}-dictionary-indices`,input:r,runDescriptors:J(t,n,i.runDescriptors),output:l,encodedByteLength:r.length*4,valueCount:i.valueCount,runCount:i.indicesPlan.runPlan.runCount,bitWidth:i.indicesPlan.bitWidth}).addToGraph(t);let u=Y(t,`${a}-values`,i.decodedByteLength,e.STORAGE|e.COPY_SRC),d=X(t,`${a}-lengths`,i.valueCount),f=X(t,`${a}-offsets`,i.valueCount);return new Rt({id:`${a}-dictionary`,dictionary:s.values,dictionaryLengths:s.lengths,dictionaryOffsets:s.offsets,indices:l,outputLengths:d,outputOffsets:f,output:u,dictionaryByteLength:s.plan.decodedByteLength,outputByteCapacity:i.decodedByteLength}).addToGraph(t),Object.freeze({layout:`byte-array`,values:u,lengths:d,offsets:f,valueCount:i.valueCount,byteLength:i.decodedByteLength})}}}function J(e,t,n){return e.createDataView(t,{format:`uint32`,length:Math.ceil(n.byteLength/Uint32Array.BYTES_PER_ELEMENT),byteOffset:n.byteOffset})}function Y(t,n,r,i=e.STORAGE){return c(t,n,`uint32`,Math.ceil(r/Uint32Array.BYTES_PER_ELEMENT),i)}function X(t,n,r){return c(t,n,`uint32`,r,e.STORAGE|e.COPY_SRC)}function qn(e,t,n,r){let i=c(e,`${t}-failed`,`uint32`,1),a=c(e,`${t}-empty-values`,`uint32`,1);e.add(oe(e,{id:`${t}-clear`,operation:`GPUGeoParquetTable`,view:i,type:`u32`,value:`0u`}));let o=0,s=r.values.format===`sint32`?`i32`:`f32`;for(let[l,u]of n.entries()){let n=u.plan.valueCount,d=o,f=`${t}-page-${l}`;if(o+=n,n===0)continue;let{definitionLevels:p,values:m}=u,h=p?c(e,`${f}-indices`,`uint32`,n):void 0,g=p?c(e,`${f}-physical-count`,`uint32`,1):void 0;p&&h&&g&&e.add(new ie({id:`${f}-physical-scan`,flags:p,offsets:h,count:g})),e.add(E(e,{id:`${f}-align`,operation:`GPUGeoParquetTable`,variant:`row-aligned-scalar`,bindings:[T(`words`,m.values.length===0?a:m.values),...p&&h&&g?[T(`definitionLevels`,p),T(`physicalIndices`,h),T(`observed`,g)]:[],T(`alignedValues`,r.values,`read_write`),T(`validity`,r.validity,`read_write`),T(`failed`,i,`atomic`)],invocationCount:n,declarations:`override ROW_START: u32;
override PHYSICAL_COUNT: u32;`,constants:{ROW_START:d,PHYSICAL_COUNT:m.valueCount},body:`
  let row = ROW_START + index;
  let physicalIndex = ${p?`physicalIndices[physicalIndicesOffset + index]`:`index`};
  let present = ${p?`definitionLevels[definitionLevelsOffset + index] == 1u`:`true`};
  let countsAgree = ${p?`observed[observedOffset] == PHYSICAL_COUNT`:`true`};
  if (!countsAgree || (present && physicalIndex >= PHYSICAL_COUNT)) {
    atomicStore(&failed[failedOffset], 1u);
  }
  let accepted = countsAgree && present && physicalIndex < PHYSICAL_COUNT;
  var word = 0u;
  if (accepted) { word = words[wordsOffset + physicalIndex]; }
  alignedValues[alignedValuesOffset + row] = bitcast<${s}>(word);
  validity[validityOffset + row] = select(0u, 1u, accepted);`}))}e.add(E(e,{id:`${t}-complete`,operation:`GPUGeoParquetTable`,bindings:[T(`failed`,i),T(`complete`,r.complete,`read_write`)],invocationCount:1,body:`complete[completeOffset] = select(0u, 1u, failed[failedOffset] == 0u);`}))}var Jn=[`point`,`linestring`,`polygon`,`multipoint`,`multilinestring`,`multipolygon`],Yn=new Map([[`Point`,`points`],[`MultiPoint`,`points`],[`LineString`,`lines`],[`MultiLineString`,`lines`],[`Polygon`,`polygons`],[`MultiPolygon`,`polygons`]]);function Z(e){return typeof e==`object`&&!!e&&!Array.isArray(e)}function Xn(e){if(typeof e==`object`&&e){for(let t of Object.values(e))Xn(t);Object.freeze(e)}return e}function Zn(e,t,n=`GPUGeoParquetTable`){let r;try{i(n,typeof e==`string`,`geo must be a JSON object string`),r=JSON.parse(e)}catch{i(n,!1,`geo must be a JSON object string`)}i(n,Z(r),`geo must be a JSON object string`);let{version:a,primary_column:o,columns:s}=r;i(n,typeof a==`string`&&/^1\.\d+\.\d+$/.test(a),`geo.version must be a GeoParquet 1.x release`),i(n,typeof o==`string`&&o.length>0&&Z(s)&&Object.hasOwn(s,o),`geo.primary_column must name an entry in geo.columns`);let c=t===void 0?o:t;i(n,typeof c==`string`&&c.length>0&&Object.hasOwn(s,c),`geometryColumn must name an entry in geo.columns`);let l=s[c];i(n,Z(l),`geo.columns entry must be an object`);let{encoding:u,geometry_types:d,crs:f,edges:p,epoch:m}=l,h=Jn.find(e=>e===u);return i(n,u===`WKB`||h!==void 0,`geo.columns encoding must be WKB or one of the six native GeoArrow encodings`),i(n,Array.isArray(d)&&d.every(e=>typeof e==`string`),`geo.columns geometry_types must be an array of strings`),i(n,f==null||Z(f),`geo.columns crs must be omitted, null, or a PROJJSON object`),i(n,p===void 0||p===`planar`||p===`spherical`,`geo.columns edges must be planar or spherical`),i(n,m===void 0||typeof m==`number`&&Number.isFinite(m),`geo.columns epoch must be a finite decimal year`),Object.freeze({version:a,columnName:c,encoding:u===`WKB`?u:h,geometryTypes:Object.freeze([...d]),crs:f===void 0?`OGC:CRS84`:Xn(f),edges:p??`planar`,epoch:m})}function Qn(e,t,n){let r=t.encoding;if(r!==`WKB`){let t=$n(r);i(e,n===t,`output.geometry.kind must be ${t}`)}i(e,t.geometryTypes.every(e=>Yn.get(e)===n),`geo.columns geometry_types must declare only XY types in output.geometry.kind (${n})`)}function $n(e){return e===`point`||e===`multipoint`?`points`:e===`linestring`||e===`multilinestring`?`lines`:`polygons`}var er=8192,tr=`
fn isNan64(words: vec2u) -> bool {
  return (words.x & 0x7fffffffu) > 0x7ff00000u ||
    ((words.x & 0x7fffffffu) == 0x7ff00000u && words.y != 0u);
}

fn narrowCoordinate(words: vec2u) -> u32 {
  return sub_fp64u32_to_f32_bits(words, vec2u(0u));
}

fn isFinite32(bits: u32) -> bool {
  return (bits & 0x7f800000u) != 0x7f800000u;
}
`;function nr(e,t){return`
${tr}

const SINGLE_TYPE: u32 = ${e===`points`?1:e===`lines`?2:3}u;
const MAXIMUM_WKB_BYTES: u32 = ${er}u;

struct GeometryWalk {
  cursor: u32,
  end: u32,
  vertexBase: u32,
  partBase: u32,
  polygonBase: u32,
  vertexCount: u32,
  partCount: u32,
  polygonCount: u32,
  accepted: bool,
}

fn readByte(byteIndex: u32) -> u32 {
  let word = payload[payloadOffset + byteIndex / 4u];
  return (word >> ((byteIndex % 4u) * 8u)) & 255u;
}

fn readWord(byteIndex: u32, littleEndian: bool) -> u32 {
  let first = readByte(byteIndex);
  let second = readByte(byteIndex + 1u);
  let third = readByte(byteIndex + 2u);
  let fourth = readByte(byteIndex + 3u);
  return select(
    (first << 24u) | (second << 16u) | (third << 8u) | fourth,
    first | (second << 8u) | (third << 16u) | (fourth << 24u),
    littleEndian
  );
}

fn readDouble(byteIndex: u32, littleEndian: bool) -> vec2u {
  let first = readWord(byteIndex, littleEndian);
  let second = readWord(byteIndex + 4u, littleEndian);
  return select(vec2u(first, second), vec2u(second, first), littleEndian);
}

// Canonicalize the signs of binary64 zeros for a linear ring closure comparison.
fn canonicalDouble(words: vec2u) -> vec2u {
  return select(words, vec2u(0u), (words.x & 0x7fffffffu) == 0u && words.y == 0u);
}

fn readCount(walk: ptr<function, GeometryWalk>, littleEndian: bool, minimumBytes: u32) -> u32 {
  if ((*walk).end - (*walk).cursor < 4u) {
    (*walk).accepted = false;
    return 0u;
  }
  let count = readWord((*walk).cursor, littleEndian);
  (*walk).cursor += 4u;
  if (count > ((*walk).end - (*walk).cursor) / minimumBytes) {
    (*walk).accepted = false;
    return 0u;
  }
  return count;
}

fn readPosition(
  walk: ptr<function, GeometryWalk>, littleEndian: bool, allowEmpty: bool
) -> bool {
  let byteIndex = (*walk).cursor;
  if ((*walk).end - byteIndex < 16u) { return false; }
  let sourceX = readDouble(byteIndex, littleEndian);
  let sourceY = readDouble(byteIndex + 8u, littleEndian);
  (*walk).cursor += 16u;
  if (allowEmpty && isNan64(sourceX) && isNan64(sourceY)) { return true; }
  let roundedX = narrowCoordinate(sourceX);
  let roundedY = narrowCoordinate(sourceY);
  if (!isFinite32(roundedX) || !isFinite32(roundedY)) { return false; }
  ${t?`let word = positionsOffset + 2u * ((*walk).vertexBase + (*walk).vertexCount);
  positions[word] = bitcast<f32>(roundedX);
  positions[word + 1u] = bitcast<f32>(roundedY);`:``}
  (*walk).vertexCount += 1u;
  return true;
}

fn readPart(walk: ptr<function, GeometryWalk>, littleEndian: bool, isRing: bool) -> bool {
  let vertexCount = readCount(walk, littleEndian, 16u);
  if (!(*walk).accepted || (isRing && vertexCount < 4u) ||
      (!isRing && vertexCount == 1u)) { return false; }
  if (isRing) {
    let first = (*walk).cursor;
    let last = first + 16u * (vertexCount - 1u);
    if (any(canonicalDouble(readDouble(first, littleEndian)) !=
            canonicalDouble(readDouble(last, littleEndian))) ||
        any(canonicalDouble(readDouble(first + 8u, littleEndian)) !=
            canonicalDouble(readDouble(last + 8u, littleEndian)))) { return false; }
  }
  ${t&&e!==`points`?`partOffsets[partOffsetsOffset + (*walk).partBase + (*walk).partCount] =
    (*walk).vertexBase + (*walk).vertexCount;`:``}
  (*walk).partCount += 1u;
  for (var vertexIndex = 0u; vertexIndex < vertexCount; vertexIndex++) {
    if (!readPosition(walk, littleEndian, false)) { return false; }
  }
  return true;
}

fn readSingle(walk: ptr<function, GeometryWalk>, littleEndian: bool, topLevel: bool) -> bool {
  ${e===`points`?`return readPosition(walk, littleEndian, topLevel);`:e===`lines`?`return readPart(walk, littleEndian, false);`:`
  let ringCount = readCount(walk, littleEndian, 4u);
  if (!(*walk).accepted) { return false; }
  ${t&&e===`polygons`?`polygonOffsets[polygonOffsetsOffset + (*walk).polygonBase + (*walk).polygonCount] =
    (*walk).partBase + (*walk).partCount;`:``}
  (*walk).polygonCount += 1u;
  for (var ringIndex = 0u; ringIndex < ringCount; ringIndex++) {
    if (!readPart(walk, littleEndian, true)) { return false; }
  }
  return true;`}
}

fn readHeader(walk: ptr<function, GeometryWalk>) -> vec2u {
  let byteIndex = (*walk).cursor;
  if ((*walk).end - byteIndex < 5u) { return vec2u(0u); }
  let order = readByte(byteIndex);
  if (order > 1u) { return vec2u(0u); }
  (*walk).cursor += 5u;
  return vec2u(readWord(byteIndex + 1u, order == 1u), order);
}

fn walkGeometry(walk: ptr<function, GeometryWalk>) -> bool {
  let header = readHeader(walk);
  if (header.x == SINGLE_TYPE) {
    return readSingle(walk, header.y == 1u, true) && (*walk).cursor == (*walk).end;
  }
  if (header.x != SINGLE_TYPE + 3u) { return false; }
  // A child includes its own byte order and type; nine bytes is a lower bound.
  let childCount = readCount(walk, header.y == 1u, 9u);
  if (!(*walk).accepted) { return false; }
  for (var childIndex = 0u; childIndex < childCount; childIndex++) {
    let child = readHeader(walk);
    if (child.x != SINGLE_TYPE || !readSingle(walk, child.y == 1u, false)) { return false; }
  }
  return (*walk).cursor == (*walk).end;
}
`}function rr(e){switch(e){case`point`:return 0;case`linestring`:case`multipoint`:return 1;case`polygon`:case`multilinestring`:return 2;case`multipolygon`:return 3}}function ir(e,t){let n=[{definition:0,repetition:0}];(e===`linestring`||e===`polygon`)&&n.push({definition:t,repetition:0});for(let r=1;r<rr(e);r++)n.push({definition:t+r,repetition:r});return n}function ar(e,t,n,r,i,a,o,s){let l=rr(i),u=a+l,d=n.pages.reduce((e,t)=>e+t.plan.valueCount,0),{status:f,geometry:p}=s,m=p.kind===`points`?p.positionCapacity:p.positions,h=c(e,`${t}-native-levels`,`uint32x3`,d),g=c(e,`${t}-native-coordinates`,`float32x2`,d),_=c(e,`${t}-native-row-failures`,`uint32`,o),v=c(e,`${t}-native-layout-failure`,`uint32`,1),y=c(e,`${t}-native-slot-failures`,`uint32`,d),b=c(e,`${t}-empty-native-binding`,`uint32`,1),x=(n,r)=>e.add(E(e,{id:`${t}-${n}`,operation:`GPUGeoParquetTable`,...r})),ee=(n,r)=>e.add(oe(e,{id:`${t}-${n}`,operation:`GPUGeoParquetTable`,view:r,type:`u32`,value:`0u`})),S=(n,r)=>({flags:c(e,`${t}-${n}-flags`,`uint32`,r),indices:c(e,`${t}-${n}-indices`,`uint32`,r),count:c(e,`${t}-${n}-count`,`uint32`,1)}),C=(n,r)=>e.add(new ie({id:`${t}-${n}-scan`,flags:r.flags,offsets:r.indices,count:r.count})),w=S(`native-vertices`,d),te=(e,{pages:t,hasOffsetIndex:n})=>{let r=0;return t.map((i,a)=>{let o=r,s=i.plan.valueCount;r+=s;let c=n||o===0||i.plan.pageType===`data-v2`||t[a-1]?.plan.pageType===`data-v2`,l=`internal-native-${e}-physical-${a}`,d=S(l,s);return x(`${l}-flags`,{bindings:[T(`definitions`,i.definitionLevels??b),T(`physicalFlags`,d.flags,`read_write`)],invocationCount:s,declarations:`override MAXIMUM_DEFINITION: u32;`,constants:{MAXIMUM_DEFINITION:u},body:`
  var present = true;
  if (MAXIMUM_DEFINITION != 0u) {
    present = definitions[definitionsOffset + index] == MAXIMUM_DEFINITION;
  }
  physicalFlags[physicalFlagsOffset + index] = select(0u, 1u, present);`}),C(l,d),{page:i,slotStart:o,slotEnd:r,mustStartRow:c,physical:d}})},ne=te(`x`,n),re=te(`y`,r),D=[],O=0,k=0;for(;O<ne.length&&k<re.length;){let e=ne[O],t=re[k],n=Math.max(e.slotStart,t.slotStart),r=Math.min(e.slotEnd,t.slotEnd);D.push({xSpan:e,ySpan:t,slotStart:n,length:r-n}),e.slotEnd===r&&O++,t.slotEnd===r&&k++}for(let[e,{xSpan:t,ySpan:n,slotStart:r,length:i}]of D.entries())x(`native-pack-levels-${e}`,{bindings:[T(`xDefinitions`,t.page.definitionLevels??b),T(`yDefinitions`,n.page.definitionLevels??b),T(`xRepetitions`,t.page.repetitionLevels??b),T(`yRepetitions`,n.page.repetitionLevels??b),T(`xObservedCount`,t.physical.count),T(`yObservedCount`,n.physical.count),T(`levels`,h,`read_write`)],invocationCount:i,declarations:`
override MAXIMUM_DEFINITION: u32;
override MAXIMUM_REPETITION: u32;
override SLOT_START: u32;
override X_LOCAL_START: u32;
override Y_LOCAL_START: u32;
override X_MUST_START_ROW: u32;
override Y_MUST_START_ROW: u32;
override X_PHYSICAL_COUNT: u32;
override Y_PHYSICAL_COUNT: u32;
`,constants:{MAXIMUM_DEFINITION:u,MAXIMUM_REPETITION:l,SLOT_START:r,X_LOCAL_START:r-t.slotStart,Y_LOCAL_START:r-n.slotStart,X_MUST_START_ROW:+!!t.mustStartRow,Y_MUST_START_ROW:+!!n.mustStartRow,X_PHYSICAL_COUNT:t.page.values.valueCount,Y_PHYSICAL_COUNT:n.page.values.valueCount},body:`
  let xIndex = X_LOCAL_START + index;
  let yIndex = Y_LOCAL_START + index;
  var definition = 0u;
  var otherDefinition = 0u;
  var repetition = 0u;
  var otherRepetition = 0u;
  if (MAXIMUM_DEFINITION != 0u) {
    definition = xDefinitions[xDefinitionsOffset + xIndex];
    otherDefinition = yDefinitions[yDefinitionsOffset + yIndex];
  }
  if (MAXIMUM_REPETITION != 0u) {
    repetition = xRepetitions[xRepetitionsOffset + xIndex];
    otherRepetition = yRepetitions[yRepetitionsOffset + yIndex];
  }
  let badSlot = definition != otherDefinition || repetition != otherRepetition ||
    definition > MAXIMUM_DEFINITION;
  let badLayout = (repetition == 0u) != (otherRepetition == 0u) ||
    repetition > MAXIMUM_REPETITION || otherRepetition > MAXIMUM_REPETITION ||
    (X_MUST_START_ROW != 0u && xIndex == 0u && repetition != 0u) ||
    (Y_MUST_START_ROW != 0u && yIndex == 0u && otherRepetition != 0u) ||
    xObservedCount[xObservedCountOffset] != X_PHYSICAL_COUNT ||
    yObservedCount[yObservedCountOffset] != Y_PHYSICAL_COUNT;
  let word = levelsOffset + 3u * (SLOT_START + index);
  levels[word] = definition;
  levels[word + 1u] = repetition;
  levels[word + 2u] = select(0u, 1u, badSlot) | select(0u, 2u, badLayout);`});for(let[e,{xSpan:t,ySpan:n,slotStart:r,length:o}]of D.entries()){let s=t.page.values,c=n.page.values;x(`native-check-coordinates-${e}`,{modules:[ae],bindings:[T(`levels`,h),T(`xPhysicalIndices`,t.physical.indices),T(`yPhysicalIndices`,n.physical.indices),T(`wordsX`,s.valueCount?s.values:b),T(`wordsY`,c.valueCount?c.values:b),T(`coordinates`,g,`read_write`),T(`vertexFlags`,w.flags,`read_write`),T(`slotFailures`,y,`read_write`)],invocationCount:o,declarations:tr+`
override MAXIMUM_DEFINITION: u32;
override ROOT_DEFINITION: u32;
override SLOT_START: u32;
override X_LOCAL_START: u32;
override Y_LOCAL_START: u32;
override X_PHYSICAL_COUNT: u32;
override Y_PHYSICAL_COUNT: u32;
override ALLOW_EMPTY: u32;
`,constants:{MAXIMUM_DEFINITION:u,ROOT_DEFINITION:a,SLOT_START:r,X_LOCAL_START:r-t.slotStart,Y_LOCAL_START:r-n.slotStart,X_PHYSICAL_COUNT:s.valueCount,Y_PHYSICAL_COUNT:c.valueCount,ALLOW_EMPTY:+(i===`point`)},body:`
  let slot = SLOT_START + index;
  let levelWord = levelsOffset + 3u * slot;
  let definition = levels[levelWord];
  let repetition = levels[levelWord + 1u];
  var failures = levels[levelWord + 2u];
  // Repetition depth d continues the d-th list from the previous slot, possibly on a V1 page.
  if (repetition != 0u && slot != 0u && (failures & 2u) == 0u) {
    let requiredDefinition = ROOT_DEFINITION + repetition;
    if (definition < requiredDefinition || levels[levelWord - 3u] < requiredDefinition) {
      failures |= 1u;
    }
  }
  var hasVertex = 0u;
  if (definition == MAXIMUM_DEFINITION && failures == 0u) {
    let xPhysicalIndex = xPhysicalIndices[xPhysicalIndicesOffset + X_LOCAL_START + index];
    let yPhysicalIndex = yPhysicalIndices[yPhysicalIndicesOffset + Y_LOCAL_START + index];
    if (xPhysicalIndex < X_PHYSICAL_COUNT && yPhysicalIndex < Y_PHYSICAL_COUNT) {
      let wordX = wordsXOffset + 2u * xPhysicalIndex;
      let wordY = wordsYOffset + 2u * yPhysicalIndex;
      let sourceX = vec2u(wordsX[wordX + 1u], wordsX[wordX]);
      let sourceY = vec2u(wordsY[wordY + 1u], wordsY[wordY]);
      let emptyPoint = isNan64(sourceX) && isNan64(sourceY);
      if (ALLOW_EMPTY == 0u || !emptyPoint) {
        let roundedX = narrowCoordinate(sourceX);
        let roundedY = narrowCoordinate(sourceY);
        if (isFinite32(roundedX) && isFinite32(roundedY)) {
          hasVertex = 1u;
          coordinates[coordinatesOffset + 2u * slot] = bitcast<f32>(roundedX);
          coordinates[coordinatesOffset + 2u * slot + 1u] = bitcast<f32>(roundedY);
        } else {
          failures |= 1u;
        }
      }
    } else {
      failures |= 2u;
    }
  }
  vertexFlags[vertexFlagsOffset + slot] = hasVertex;
  slotFailures[slotFailuresOffset + slot] = failures;`})}C(`native-vertices`,w);let A=ir(i,a).map((n,r)=>{let i=S(`native-depth-${r}`,d);x(`native-container-starts-${r}`,{bindings:[T(`levels`,h),T(`starts`,i.flags,`read_write`)],invocationCount:d,declarations:`override MINIMUM_DEFINITION: u32;
override MAXIMUM_REPETITION: u32;`,constants:{MINIMUM_DEFINITION:n.definition,MAXIMUM_REPETITION:n.repetition},body:`
  let word = levelsOffset + 3u * index;
  starts[startsOffset + index] = select(0u, 1u,
    levels[word] >= MINIMUM_DEFINITION && levels[word + 1u] <= MAXIMUM_REPETITION);`});let a=c(e,`${t}-native-list-offsets-${r}`,`uint32`,d+1);return{...i,offsets:a}});ee(`clear-native-layout-failure`,v);for(let n=A.length-1;n>=0;n--){let r=A[n],i=A[n+1]??w;e.add(new xe({id:`${t}-native-offsets-${n}`,segmentStartFlags:r.flags,segmentIndices:r.indices,segmentCount:r.count,segmentOffsets:r.offsets,elementFlags:i.flags,elementOffsets:i.indices})),x(`native-check-terminal-${n}`,{bindings:[T(`listOffsets`,r.offsets),T(`parentCount`,r.count),T(`childCount`,i.count),T(`layoutFailure`,v,`atomic`)],invocationCount:1,body:`
  let terminal = listOffsets[listOffsetsOffset + parentCount[parentCountOffset]];
  if (terminal != childCount[childCountOffset]) {
    atomicStore(&layoutFailure[layoutFailureOffset], 1u);
  }`})}let j=A[0];ee(`clear-native-row-failures`,_),x(`native-attribute-failures-to-rows`,{bindings:[T(`slotFailures`,y),T(`rootStarts`,j.flags),T(`rootIndices`,j.indices),T(`rowsWithFailures`,_,`atomic`),T(`layoutFailure`,v,`atomic`)],invocationCount:d,declarations:`override ROW_COUNT: u32;`,constants:{ROW_COUNT:o},body:`
  let failures = slotFailures[slotFailuresOffset + index];
  if (failures == 0u) { return; }
  let rootsSeen = rootIndices[rootIndicesOffset + index] + rootStarts[rootStartsOffset + index];
  if ((failures & 2u) != 0u || rootsSeen == 0u || rootsSeen > ROW_COUNT) {
    atomicStore(&layoutFailure[layoutFailureOffset], 1u);
  } else {
    atomicStore(&rowsWithFailures[rowsWithFailuresOffset + rootsSeen - 1u], 1u);
  }`});let M=c(e,`${t}-native-rejected-count`,`uint32`,1);C(`native-rejected-rows`,{flags:_,indices:c(e,`${t}-native-rejected-indices`,`uint32`,o),count:M}),x(`native-status`,{bindings:[T(`rowFailures`,M),T(`layoutFailure`,v),T(`rootCount`,j.count),T(`liveVertices`,w.count),T(`complete`,f.complete,`read_write`),T(`layoutInvalid`,f.layoutInvalid,`read_write`),T(`invalidCount`,f.invalidCount,`read_write`),T(`vertexCount`,f.vertexCount,`read_write`)],invocationCount:1,declarations:`override ROW_COUNT: u32;`,constants:{ROW_COUNT:o},body:`
  let brokenLayout = layoutFailure[layoutFailureOffset] != 0u ||
    rootCount[rootCountOffset] != ROW_COUNT;
  let failures = rowFailures[rowFailuresOffset];
  let succeeded = !brokenLayout && failures == 0u;
  layoutInvalid[layoutInvalidOffset] = select(0u, 1u, brokenLayout);
  invalidCount[invalidCountOffset] = select(failures, 0u, brokenLayout);
  complete[completeOffset] = select(0u, 1u, succeeded);
  vertexCount[vertexCountOffset] = select(0u, liveVertices[liveVerticesOffset], succeeded);`}),ee(`clear-native-validity`,s.validity),x(`native-validity`,{bindings:[T(`complete`,f.complete),T(`levels`,h),T(`starts`,j.flags),T(`rowIndices`,j.indices),T(`validity`,s.validity,`read_write`)],invocationCount:d,declarations:`override ROOT_DEFINITION: u32;`,constants:{ROOT_DEFINITION:a},body:`
  if (complete[completeOffset] != 0u && starts[startsOffset + index] != 0u) {
    let row = rowIndices[rowIndicesOffset + index];
    validity[validityOffset + row] = select(0u, 1u, levels[levelsOffset + 3u * index] >= ROOT_DEFINITION);
  }`}),x(`native-source-rows`,{bindings:[T(`sourceFeatureRows`,s.sourceFeatureRows,`read_write`)],invocationCount:o,body:`sourceFeatureRows[sourceFeatureRowsOffset + index] = index;`}),x(`native-positions`,{bindings:[T(`complete`,f.complete),T(`vertexFlags`,w.flags),T(`vertexIndices`,w.indices),T(`coordinates`,g),T(`positions`,m,`read_write`)],invocationCount:d,body:`
  if (complete[completeOffset] != 0u && vertexFlags[vertexFlagsOffset + index] != 0u) {
    let vertex = vertexIndices[vertexIndicesOffset + index];
    positions[positionsOffset + 2u * vertex] = coordinates[coordinatesOffset + 2u * index];
    positions[positionsOffset + 2u * vertex + 1u] = coordinates[coordinatesOffset + 2u * index + 1u];
  }`});function N(e,t,n){let r=A[e];x(`native-publish-offsets-${e}`,{bindings:[T(`complete`,f.complete),T(`offsets`,r.offsets),T(`rows`,r.count),T(`destination`,t,`read_write`),...n?[T(`outputCount`,n,`read_write`)]:[]],invocationCount:t.length,body:`
  let succeeded = complete[completeOffset] != 0u;
  let liveRows = select(0u, rows[rowsOffset], succeeded);
  ${n?`if (index == 0u) { outputCount[outputCountOffset] = liveRows; }`:``}
  var offset = 0u;
  if (succeeded) {
    offset = offsets[offsetsOffset + min(index, liveRows)];
  }
  destination[destinationOffset + index] = offset;`})}N(0,p.featureOffsets),p.kind===`lines`&&`lineCount`in f&&N(1,p.lineOffsets,f.lineCount),p.kind===`polygons`&&`polygonCount`in f&&(N(1,p.polygonOffsets,f.polygonCount),N(2,p.ringOffsets,f.ringCount))}var or=4;function sr(e,t,n,r,i){let{geometry:a,status:o}=i,s=or*r+1,l=c(e,`${t}-counts`,`uint32`,s),u=c(e,`${t}-prefix`,`uint32`,s),d=c(e,`${t}-empty-wkb-binding`,`uint32`,1);e.add(oe(e,{id:`${t}-clear-counts`,operation:`GPUGeoParquetTable`,view:l,type:`u32`,value:`0u`}));let f=0,p=n.map((n,r)=>{let i=f;f+=n.plan.valueCount;let a=`${t}-wkb-${r}`,{definitionLevels:o,values:s}=n,l=[T(`payload`,s.values.length?s.values:d),T(`valueLengths`,s.lengths.length?s.lengths:d),T(`valueOffsets`,s.offsets.length?s.offsets:d)];if(o&&n.plan.valueCount>0){let t=c(e,`${a}-physical-offsets`,`uint32`,o.length);e.add(new _({id:`${a}-physical-scan`,input:o,output:t}));let n=c(e,`${a}-row-lookup`,`uint32`,o.length);e.add(E(e,{id:`${a}-row-lookup`,operation:`GPUGeoParquetTable`,bindings:[T(`definitionLevels`,o),T(`physicalOffsets`,t),T(`rowLookup`,n,`read_write`)],invocationCount:o.length,declarations:`override LAST_ROW: u32;
override PHYSICAL_COUNT: u32;`,constants:{LAST_ROW:o.length-1,PHYSICAL_COUNT:s.valueCount},body:`
  let level = definitionLevels[definitionLevelsOffset + index];
  let observed = physicalOffsets[physicalOffsetsOffset + LAST_ROW] +
    definitionLevels[definitionLevelsOffset + LAST_ROW];
  if (observed != PHYSICAL_COUNT) {
    rowLookup[rowLookupOffset + index] = 0xfffffffeu;
    return;
  }
  rowLookup[rowLookupOffset + index] = select(
    select(0xfffffffeu, 0xffffffffu, level == 0u),
    physicalOffsets[physicalOffsetsOffset + index],
    level == 1u
  );`})),l.push(T(`rowLookup`,n))}return{page:n,pageId:a,rowStart:i,bindings:l}});for(let{page:t,pageId:n,rowStart:o,bindings:s}of p)t.plan.valueCount!==0&&e.add(E(e,{id:`${n}-classify`,operation:`GPUGeoParquetTable`,variant:`bounded-wkb-classify`,modules:[ae],bindings:[...s,T(`counts`,l,`read_write`),T(`validity`,i.validity,`read_write`)],invocationCount:t.plan.valueCount,declarations:cr+nr(a.kind,!1),constants:dr(t,o,r),body:fr(t,!1)+`
  let accepted = walk.accepted && walkGeometry(&walk);
  let missing = physicalIndex == 0xffffffffu;
  validity[validityOffset + row] = select(0u, 1u, accepted);
  counts[countsOffset + row] = select(0u, walk.vertexCount, accepted);
  counts[countsOffset + ROW_COUNT + row] = select(0u, walk.partCount, accepted);
  counts[countsOffset + 2u * ROW_COUNT + row] = select(0u, walk.polygonCount, accepted);
  counts[countsOffset + 3u * ROW_COUNT + row] = select(1u, 0u, accepted || missing);`}));e.add(new _({id:`${t}-geometry-scan`,input:l,output:u}));let m=(n,i,a,o)=>e.add(E(e,{id:`${t}-${n}`,operation:`GPUGeoParquetTable`,bindings:[T(`prefix`,u),...i],invocationCount:a,declarations:ur,constants:{ROW_COUNT:r},body:o})),h=a.kind===`points`?0:a.kind===`lines`?1:2;m(`feature-offsets`,[T(`featureOffsets`,a.featureOffsets,`read_write`)],r+1,`
  featureOffsets[featureOffsetsOffset + index] = prefixAt(${h}u, index);`),r>0&&e.add(E(e,{id:`${t}-source-rows`,operation:`GPUGeoParquetTable`,bindings:[T(`sourceFeatureRows`,i.sourceFeatureRows,`read_write`)],invocationCount:r,body:`sourceFeatureRows[sourceFeatureRowsOffset + index] = index;`})),m(`status`,[T(`vertexCount`,o.vertexCount,`read_write`),T(`invalidCount`,o.invalidCount,`read_write`),T(`layoutInvalid`,o.layoutInvalid,`read_write`),T(`complete`,o.complete,`read_write`)],1,`
  let invalidRows = prefixAt(3u, ROW_COUNT);
  vertexCount[vertexCountOffset] = prefixAt(0u, ROW_COUNT);
  invalidCount[invalidCountOffset] = invalidRows;
  layoutInvalid[layoutInvalidOffset] = 0u;
  complete[completeOffset] = select(0u, 1u, invalidRows == 0u);`);let g=a.kind===`lines`?a.lineOffsets:a.kind===`polygons`?a.ringOffsets:void 0,v=`lineCount`in o?o.lineCount:`ringCount`in o?o.ringCount:void 0;g&&v&&m(`part-terminal`,[T(`partOffsets`,g,`read_write`),T(`partCount`,v,`read_write`)],g.length,`
  let partTotal = prefixAt(1u, ROW_COUNT);
  if (index == 0u) { partCount[partCountOffset] = partTotal; }
  if (index >= partTotal) {
    partOffsets[partOffsetsOffset + index] = prefixAt(0u, ROW_COUNT);
  }`),a.kind===`polygons`&&`polygonCount`in o&&m(`polygon-terminal`,[T(`polygonOffsets`,a.polygonOffsets,`read_write`),T(`polygonCount`,o.polygonCount,`read_write`)],a.polygonOffsets.length,`
  let polygonTotal = prefixAt(2u, ROW_COUNT);
  if (index == 0u) { polygonCount[polygonCountOffset] = polygonTotal; }
  if (index >= polygonTotal) {
    polygonOffsets[polygonOffsetsOffset + index] = prefixAt(1u, ROW_COUNT);
  }`);for(let{page:t,pageId:n,rowStart:i,bindings:o}of p){if(t.values.valueCount===0)continue;let s=[...o,T(`prefix`,u),T(`positions`,a.kind===`points`?a.positionCapacity:a.positions,`read_write`)];g&&s.push(T(`partOffsets`,g,`read_write`)),a.kind===`polygons`&&s.push(T(`polygonOffsets`,a.polygonOffsets,`read_write`)),e.add(E(e,{id:`${n}-scatter`,operation:`GPUGeoParquetTable`,variant:`bounded-wkb-scatter`,modules:[ae],bindings:s,invocationCount:t.plan.valueCount,declarations:cr+lr+nr(a.kind,!0),constants:dr(t,i,r),body:fr(t,!0)+`
  if (walk.accepted && prefixAt(3u, row) == prefixAt(3u, row + 1u)) {
    _ = walkGeometry(&walk);
  }`}))}}var cr=`
override ROW_COUNT: u32;
override PAGE_ROW_START: u32;
override PAGE_PHYSICAL_COUNT: u32;
override PAGE_BYTE_LENGTH: u32;
`,lr=`
fn prefixAt(axis: u32, row: u32) -> u32 {
  let axisStart = prefixOffset + axis * ROW_COUNT;
  return prefix[axisStart + row] - prefix[axisStart];
}
`,ur=`override ROW_COUNT: u32;
`+lr;function dr(e,t,n){return{ROW_COUNT:n,PAGE_ROW_START:t,PAGE_PHYSICAL_COUNT:e.values.valueCount,PAGE_BYTE_LENGTH:e.values.byteLength}}function fr(e,t){return`
  let row = PAGE_ROW_START + index;
  let physicalIndex = ${e.definitionLevels?`rowLookup[rowLookupOffset + index]`:`index`};
  var walk = GeometryWalk(0u, 0u,
    ${t?`prefixAt(0u, row), prefixAt(1u, row), prefixAt(2u, row)`:`0u, 0u, 0u`},
    0u, 0u, 0u, false);
  if (physicalIndex < PAGE_PHYSICAL_COUNT) {
    let byteStart = valueOffsets[valueOffsetsOffset + physicalIndex];
    let byteLength = valueLengths[valueLengthsOffset + physicalIndex];
    if (byteStart <= PAGE_BYTE_LENGTH && byteLength >= 5u && byteLength <= MAXIMUM_WKB_BYTES &&
        byteLength <= PAGE_BYTE_LENGTH - byteStart) {
      walk.cursor = byteStart;
      walk.end = byteStart + byteLength;
      walk.accepted = true;
    }
  }`}var pr=32,mr=1048576,Q=67108864,hr=192,gr=48,_r=class{id;estimatedCommandNodeCount;metadata;output;rowCount;pageBatch;inputBuffer;nativeOffsetIndex;columnLayout;scalarColumns;outputViews;attributePages=new WeakMap;constructor(t){let n=f(t,[`id`,`pageBatch`,`inputBuffer`,`geo`,`geometryColumn`,`rowCount`,`nativeOffsetIndex`,`output`]);this.id=n.id??`GPUGeoParquetTable`;let r=this.id;this.metadata=Zn(n.geo,n.geometryColumn,r),this.rowCount=n.rowCount,C(r,`rowCount`,this.rowCount,0,mr),this.pageBatch=n.pageBatch,this.inputBuffer=n.inputBuffer;let{pageBatch:a,inputBuffer:o}=this;vr(r,a);let s=e.STORAGE|e.COPY_SRC|e.COPY_DST;i(r,!!o&&o.byteLength>=Math.max(4,a.uploadData.byteLength)&&(o.usage&s)===s,`inputBuffer must be the pageBatch upload with STORAGE, COPY_SRC and COPY_DST and at least ${Math.max(4,a.uploadData.byteLength)} bytes`);let c=yr(r,a);this.columnLayout=Sr(r,this.metadata,a,c,this.rowCount);let l=n.nativeOffsetIndex,u=l!==void 0&&l?.x,d=l!==void 0&&l?.y;i(r,typeof u==`boolean`&&typeof d==`boolean`,`nativeOffsetIndex.x and nativeOffsetIndex.y must both be boolean when supplied`),this.nativeOffsetIndex={x:u,y:d},this.output=Cr(r,n.output),Qn(r,this.metadata,this.output.geometry.kind),this.scalarColumns=Object.entries(this.output.attributes??{}).map(([e,t])=>({columnIndex:xr(r,e,t.values?.format,a,c,this.rowCount),output:t})),this.outputViews=Tr(r,this.output,this.rowCount,this.columnLayout);for(let[e,t]of Object.entries(this.outputViews))i(r,x(t)!==o,`${e} must use storage separate from inputBuffer`);this.estimatedCommandNodeCount=br(r,a)}getDecodedAttributePages(e){let t=this.attributePages.get(e);return i(this.id,t!==void 0,`graph must first add this table`),t}getCommandNodes(e){let{id:t,output:n,rowCount:r,columnLayout:a}=this;i(t,e.device===this.inputBuffer.device,`inputBuffer must belong to the graph device`),re(e,t,this.outputViews);let o=a.encoding===`WKB`?(4*r+1)*4:Math.max(a.slotCount*12,(a.slotCount+1)*4);b(e.device,t,`rowCount scratch`,o,`use a smaller row group`),b(e.device,t,`pageBatch upload`,Math.max(4,this.pageBatch.uploadData.byteLength),`use a smaller page batch`);for(let n of this.pageBatch.pages)n.mode===`gpu`&&b(e.device,t,`pageBatch decoded page`,Math.max(4,Math.ceil(n.values.decodedByteLength/4)*4),`use smaller pages`);let s=[],c=w(e,()=>{let i=zn(e,this.pageBatch,this.inputBuffer).pages.filter(e=>e.mode===`gpu`),o=e=>i.filter(t=>t.plan.columnIndex===e&&t.plan.valueCount>0&&t.values.layout===`packed-bytes`);if(a.encoding===`WKB`){let o=i.filter(e=>e.plan.columnIndex===a.columnIndex&&e.values.layout===`byte-array`);sr(e,t,o,r,n),s=i.filter(e=>e.plan.columnIndex!==a.columnIndex)}else a.slotCount===0?sr(e,t,[],r,n):ar(e,t,{pages:o(a.xColumn),hasOffsetIndex:this.nativeOffsetIndex.x},{pages:o(a.yColumn),hasOffsetIndex:this.nativeOffsetIndex.y},a.encoding,a.rootDefinition,r,n),s=i.filter(e=>e.plan.columnIndex!==a.xColumn&&e.plan.columnIndex!==a.yColumn);for(let{columnIndex:n,output:r}of this.scalarColumns)qn(e,`${t}-attribute-${n}`,o(n),r)});return C(t,`pageBatch command node count`,c.length,0,this.estimatedCommandNodeCount),this.attributePages.set(e,Object.freeze(s)),c}};function vr(e,t){i(e,t?.shape===`gpu-parquet-page-batch-plan`,`pageBatch must be produced by planGPUParquetEncodedPageBatch`),C(e,`pageBatch.pages.length`,t.pages.length,0,pr),C(e,`pageBatch.source.columns.length`,t.source.columns.length,1,pr),C(e,`pageBatch.uploadData.byteLength`,t.uploadData.byteLength,0,Q)}function yr(e,t){let n=[],r=0;for(let a of t.pages)i(e,a.mode===`gpu`,`pageBatch.pages must all support GPU decoding; ${a.path.join(`.`)} page ${a.pageOrdinal}${a.mode===`cpu-fallback`?` requires CPU fallback (${a.reason})`:``}`),C(e,`pageBatch page valueCount`,a.valueCount,0,mr),C(e,`pageBatch page decodedByteLength`,a.values.decodedByteLength,0,Q),r+=a.values.decodedByteLength,n.push(a);return C(e,`pageBatch total decoded bytes`,r,0,Q),n}function br(e,t){let n=gr+hr*(t.pages.length+t.source.columns.length);return ne(e,n),n}function $(e,t,n,r){let a=n.source.columns[t],o=r.filter(e=>e.columnIndex===t);return i(e,o.reduce((e,t)=>e+t.valueCount,0)===a.valueCount,`pageBatch planned slot count for ${a.path.join(`.`)} must equal the captured column valueCount`),i(e,o.length===a.pages.length&&o.every((e,t)=>e.pageIndex===t&&e.pageOrdinal===t&&e.path.length===a.path.length&&e.path.every((e,t)=>e===a.path[t])&&e.physicalType===a.physicalType&&e.values.valueCount===e.physicalValueCount&&!!e.definitionLevels==a.maxDefinitionLevel>0&&!!e.repetitionLevels==a.maxRepetitionLevel>0),`pageBatch planned paths and level streams for ${a.path.join(`.`)} must match the captured column schema`),o}function xr(e,t,n,r,a,o){let s=r.source.columns.findIndex(e=>e.path.length===1&&e.path[0]===t),c=r.source.columns[s],l=`output.attributes.${t}`;i(e,!!c&&(c.physicalType===`INT32`&&n===`sint32`||c.physicalType===`FLOAT`&&n===`float32`)&&c.maxRepetitionLevel===0&&(c.maxDefinitionLevel===0||c.maxDefinitionLevel===1),`${l} requires a top-level required or optional INT32 (sint32) or FLOAT (float32) column`),i(e,c.valueCount===o,`${l} valueCount must equal rowCount`);let u=$(e,s,r,a);return i(e,u.every(e=>(e.values.kind===`plain-fixed`||e.values.kind===`byte-stream-split`)&&e.values.decodedByteLength===4*e.physicalValueCount&&(c.maxDefinitionLevel!==0||e.valueCount===e.physicalValueCount)),`${l} requires packed scalar pages with PLAIN or BYTE_STREAM_SPLIT encoding`),s}function Sr(e,t,n,r,a){let o=n.source.columns.flatMap((e,n)=>e.path[0]===t.columnName?[{column:e,index:n}]:[]);if(t.encoding===`WKB`){let t=o[0];i(e,o.length===1&&t.column.path.length===1&&t.column.physicalType===`BYTE_ARRAY`&&t.column.maxRepetitionLevel===0&&(t.column.maxDefinitionLevel===0||t.column.maxDefinitionLevel===1),`geometryColumn must be a top-level required or optional BYTE_ARRAY for WKB`),i(e,t.column.valueCount===a,`rowCount must equal the WKB column valueCount`);let s=$(e,t.index,n,r);return i(e,s.every(e=>e.values.kind===`empty-byte-array`||e.values.kind===`plain-byte-array`||e.values.kind===`delta-length-byte-array`||e.values.kind===`delta-byte-array`||e.values.kind===`dictionary-byte-array`),`pageBatch selected WKB pages must expose packed byte arrays`),i(e,t.column.maxDefinitionLevel!==0||s.every(e=>e.valueCount===e.physicalValueCount),`pageBatch required WKB pages must provide one physical value per row`),{encoding:`WKB`,columnIndex:t.index,decodedBytes:s.reduce((e,t)=>e+t.values.decodedByteLength,0)}}let s=o.find(e=>e.column.path.at(-1)===`x`),c=o.find(e=>e.column.path.at(-1)===`y`),l=rr(t.encoding);i(e,o.length===2&&s!==void 0&&c!==void 0&&s.column.path.length===2+2*l&&c.column.path.length===s.column.path.length&&s.column.path.slice(0,-1).every((e,t)=>e===c.column.path[t])&&s.column.physicalType===`DOUBLE`&&c.column.physicalType===`DOUBLE`,`geometryColumn native encoding must contain exactly the x and y DOUBLE leaves in standard LIST groups`);let u=s.column.maxDefinitionLevel-l;i(e,s.column.maxRepetitionLevel===l&&c.column.maxRepetitionLevel===l&&(u===0||u===1)&&c.column.maxDefinitionLevel===s.column.maxDefinitionLevel,`geometryColumn native levels must match the encoding depth with only the outer geometry optional`);let d=$(e,s.index,n,r),f=$(e,c.index,n,r),p=s.column.valueCount;i(e,c.column.valueCount===p,`pageBatch native x and y column slot counts must match within the row group`),C(e,`geometryColumn native slot count`,p,0,mr),i(e,a<=p&&(a!==0||p===0)&&(l!==0||a===p),`rowCount must fit the native slot count, and equal it for Point or an empty group`);for(let t of[...d,...f])i(e,(t.values.kind===`plain-fixed`||t.values.kind===`byte-stream-split`)&&t.values.decodedByteLength===8*t.physicalValueCount,`pageBatch native coordinate pages must expose packed DOUBLE words with PLAIN or BYTE_STREAM_SPLIT encoding`);let m=d.reduce((e,t)=>e+t.physicalValueCount,0);i(e,f.reduce((e,t)=>e+t.physicalValueCount,0)===m,`pageBatch native x and y physical value counts must match within the row group`);let h=new Map,g=0,_=0;for(let e of d)g+=e.valueCount,_+=e.physicalValueCount,h.set(g,_);let v=0,y=0;for(let t of f){v+=t.valueCount,y+=t.physicalValueCount;let n=h.get(v);i(e,n===void 0||n===y,`pageBatch native x and y cumulative physical value counts must match at shared slot boundary ${v}`)}return{encoding:t.encoding,xColumn:s.index,yColumn:c.index,rootDefinition:u,slotCount:p,physicalCount:m}}function Cr(e,t){i(e,!!(t?.geometry&&t.status),`output requires geometry and status`);let{geometry:n,status:r,validity:a,sourceFeatureRows:o,attributes:s}=t;i(e,n.kind===`points`||n.kind===`lines`||n.kind===`polygons`,`output.geometry.kind must be points, lines or polygons`),i(e,!(`sourceIds`in n)||n.sourceIds===void 0,`output.geometry.sourceIds has no writer; use output.sourceFeatureRows`);let c=[`complete`,`invalidCount`,`layoutInvalid`,`vertexCount`];n.kind===`lines`&&c.push(`lineCount`),n.kind===`polygons`&&c.push(`ringCount`,`polygonCount`),ee(e,r,c,e=>`output.status.${String(e)} has no writer`);let l={validity:a,sourceFeatureRows:o,attributes:s&&Object.freeze(Object.fromEntries(Object.entries(s).map(([e,t])=>[e,Object.freeze({values:t.values,validity:t.validity,complete:t.complete})]))),geometry:{featureOffsets:n.featureOffsets},status:{complete:r.complete,invalidCount:r.invalidCount,layoutInvalid:r.layoutInvalid,vertexCount:r.vertexCount}};return n.kind===`points`?Object.freeze({...l,geometry:Object.freeze({...l.geometry,kind:`points`,positionCapacity:n.positionCapacity}),status:Object.freeze(l.status)}):n.kind===`lines`?(i(e,`lineCount`in r,`output.status.lineCount is required for lines`),Object.freeze({...l,geometry:Object.freeze({...l.geometry,kind:`lines`,positions:n.positions,lineOffsets:n.lineOffsets}),status:Object.freeze({...l.status,lineCount:r.lineCount})})):(i(e,`polygonCount`in r&&`ringCount`in r,`output.status.polygonCount and output.status.ringCount are required for polygons`),Object.freeze({...l,geometry:Object.freeze({...l.geometry,kind:`polygons`,positions:n.positions,ringOffsets:n.ringOffsets,polygonOffsets:n.polygonOffsets}),status:Object.freeze({...l.status,polygonCount:r.polygonCount,ringCount:r.ringCount})}))}function wr(e){return e.encoding===`WKB`?{positions:Math.max(1,Math.floor(e.decodedBytes/16)),lineOffsets:Math.floor(e.decodedBytes/9)+1,polygonOffsets:Math.floor(e.decodedBytes/9)+1,ringOffsets:Math.floor(e.decodedBytes/4)+1}:{positions:Math.max(1,e.physicalCount),lineOffsets:e.slotCount+1,polygonOffsets:e.slotCount+1,ringOffsets:e.slotCount+1}}function Tr(e,t,n,r){let{geometry:a,status:o}=t,s={},c=(t,n,r,i,a=!0)=>{let o=`output.${t}`;te(n,[r],{id:e,contributor:`GPUGeoParquetTable`},o),a?S(e,o,n,i):C(e,`${o}.length`,n.length,i,Q/4),s[o]=n},l=wr(r);a.kind===`points`?c(`geometry.positionCapacity`,a.positionCapacity,`float32x2`,l.positions,!1):c(`geometry.positions`,a.positions,`float32x2`,l.positions,!1),c(`geometry.featureOffsets`,a.featureOffsets,`uint32`,n+1),c(`sourceFeatureRows`,t.sourceFeatureRows,`uint32`,n),c(`validity`,t.validity,`uint32`,n),a.kind===`lines`&&c(`geometry.lineOffsets`,a.lineOffsets,`uint32`,l.lineOffsets,!1);for(let[e,r]of Object.entries(t.attributes??{}))c(`attributes.${e}.values`,r.values,r.values.format,n),c(`attributes.${e}.validity`,r.validity,`uint32`,n),c(`attributes.${e}.complete`,r.complete,`uint32`,1);a.kind===`polygons`&&(c(`geometry.polygonOffsets`,a.polygonOffsets,`uint32`,l.polygonOffsets,!1),c(`geometry.ringOffsets`,a.ringOffsets,`uint32`,l.ringOffsets,!1));for(let[e,t]of Object.entries(o))c(`status.${e}`,t,`uint32`,1);let u=new Set;for(let[t,n]of Object.entries(s)){let r=x(n);i(e,!u.has(r),`${t} must use a distinct output buffer`),u.add(r)}return Object.freeze(s)}var Er=[`observed`,`aligned`],Dr=[.5,.5],Or={encoding:`WKB`,geometry_types:[`Point`],crs:null},kr=JSON.stringify({version:`1.1.0`,primary_column:`observed`,columns:{observed:Or,aligned:Or}}),Ar=e=>.52+.2*Math.sin(e*2*Math.PI);function jr(e,t,n){let r=new Uint8Array(2*t),i=new Uint8Array(r.length+25*t),a=new DataView(i.buffer),o=0;for(let i=0;i<t;i++){let s=i%7!=3;if(r.set([2,Number(s)],i*2),!s)continue;let c=i/(t-1),l=n*(.08+.84*c),u=e===`observed`?.16*Math.sin(i*2.4):0,d=r.length+o*25;a.setUint32(d,21,!0),a.setUint8(d+4,1),a.setUint32(d+5,1,!0),a.setFloat64(d+9,l,!0),a.setFloat64(d+17,Ar(c)+u,!0),o++}i.set(r);let s=o*25,c=r.length+s;return{shape:`parquet-encoded-pages`,rowGroup:{},projectedColumns:[e],filterColumns:[],columns:[{path:[e],physicalType:`BYTE_ARRAY`,maxDefinitionLevel:1,maxRepetitionLevel:0,compression:`UNCOMPRESSED`,valueCount:t,pages:[{type:`data-v2`,pageOrdinal:0,valueCount:t,nonNullValueCount:o,data:i.subarray(0,c),encoding:`PLAIN`,compression:`UNCOMPRESSED`,compressionState:`decompressed`,compressedByteLength:c,uncompressedByteLength:c,definitionLevelEncoding:`RLE`,definitionLevels:{byteOffset:0,byteLength:r.length},values:{byteOffset:r.length,byteLength:s}}]}]}}var Mr=D({parameters:A,rebuildOn:[`geometryColumn`,`rowCount`],caption:`Synthetic survey. Switch WKB columns and hover a decoded point to find its source row.`,createInputs:({world:e})=>({width:e.width}),build(e,{width:t},n){let r=n.rowCount,i=Er[n.geometryColumn],a=st(jr(i,r,t),{requireGPU:!0}),o=e.own(Rn(e.device,a)),s=e.allocate(`decoded-xy`,`float32x2`,2*r),c=e.allocate(`feature-offsets`,`uint32`,r+1),l=e.allocate(`source-feature-rows`,`uint32`,r),u=e.allocate(`vertex-count`,`uint32`,1),d=e.allocate(`complete`,`uint32`,1);e.graph.add(new _r({pageBatch:a,inputBuffer:o,geo:kr,geometryColumn:i,rowCount:r,output:{geometry:{kind:`points`,positionCapacity:s.view,featureOffsets:c.view},validity:e.allocate(`validity`,`uint32`,r).view,sourceFeatureRows:l.view,status:{complete:d.view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,layoutInvalid:e.allocate(`layout-invalid`,`uint32`,1).view,vertexCount:u.view}}}));let f=Float32Array.from(Array.from({length:32},(e,n)=>{let r=n/32,i=(n+1)/32;return[t*(.08+.84*r),Ar(r),t*(.08+.84*i),Ar(i)]}).flat());return{outputs:{center:e.upload(`survey-centerline`,`float32x4`,f),positions:s,featureOffsets:c,sourceFeatureRows:l,vertexCount:u,complete:d,probe:{coordinates:null,index:null,previous:-1}}}},interaction:{kind:`probe`,hint:`inspect source row`,rest:Dr,resolve(e,{outputs:t,peek:n,values:r}){let i=n(t.positions),a=n(t.featureOffsets),o=n(t.sourceFeatureRows),s=n(t.vertexCount)?.[0];if(n(t.complete)?.[0]!==1||!i||!a||!o||!s)return{};let{probe:c}=t;if(c.coordinates!==i&&(c.coordinates=i,c.index=k(i,s),c.previous=-1),!c.index)return{};let l=e.unitX===Dr[0]&&e.unitY===Dr[1],u=O(c.index,e.x,e.y,l?-1:c.previous);c.previous=u;let d=a.findIndex((e,t)=>t<a.length-1&&e<=u&&a[t+1]>u);return d<0?{}:{glyphs:[{shape:`ring`,at:[i[2*u],i[2*u+1]],radius:.025}],readout:`${Er[r.geometryColumn]} · row ${o[d]} · ${s}/${r.rowCount} points`}}},async afterRun({outputs:e}){let t=await e.vertexCount.buffer.readAsync(0,4);return{positions:e.positions,count:new DataView(t.buffer,t.byteOffset,t.byteLength).getUint32(0,!0)}},draw:({outputs:e,extra:t})=>[{layer:`lines`,context:!0,segments:e.center,radius:1},{layer:`dots`,positions:e.positions,count:t?.positions===e.positions?t.count:0,radius:9.5}]});export{Mr as default};