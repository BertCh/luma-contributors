import{t as e}from"./graph-vector-view-utils-yrbf6rx_.js";import{n as t}from"./gpu-command-dispatch-metadata-DJKMHSaj.js";import{f as n,o as r}from"./analysis-validation-error-CvcPbFHS.js";import{i,n as a,t as o}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{d as s,g as c,m as l,v as u,y as d}from"./construction-snapshot-DoJVhTks.js";import{n as f,r as p,t as m}from"./gpu-subgroup-utils-QYBHgloD.js";var h=256,g=256,_=16,v=Uint32Array.BYTES_PER_ELEMENT,y=h,b=16,x=1<<20,S=Math.floor(4294967295/h),C=16384,w=4*y*v,T=8192,E=16777215,D=class{id;keys;values;output;mask;operation;meanPartitionSize;maxMeanScratchBytes;maxReductionScratchBytes;constructor(e){this.id=e.id??`gpu-group-aggregation`,this.keys=e.keys,this.values=e.values,this.output=e.output,this.mask=e.mask,this.operation=e.operation??`count`;let t=e.maxMeanScratchBytes;if(this.maxMeanScratchBytes=t,this.maxReductionScratchBytes=e.maxReductionScratchBytes,this.maxReductionScratchBytes!==void 0&&(!Number.isSafeInteger(this.maxReductionScratchBytes)||this.maxReductionScratchBytes<4))throw Error(`${this.id} reduction scratch budget requires at least four bytes`);if(t!==void 0&&(!Number.isSafeInteger(t)||t<4))throw Error(`${this.id} mean scratch budget requires at least four bytes`);this.meanPartitionSize=Math.min(this.output.length,Math.floor((t??1/0)/4));for(let[e,t]of A(this.keys).entries())O(t,`uint32`,`${this.id} keys chunk ${e}`);if(this.output.length===0)throw Error(`${this.id} output must contain at least one group`);if(![`count`,`sum`,`min`,`max`,`mean`].includes(this.operation))throw Error(`${this.id} operation must be count, sum, min, max, or mean`);if(this.operation===`count`){if(u(this.output,`${this.id} count output`),this.values)throw Error(`${this.id} count operation must not provide values`)}else{if(d(this.output,[`float32`],`${this.id} statistic output`),!this.values)throw Error(`${this.id} ${this.operation} operation requires values`);for(let[e,t]of j(this.values).entries())O(t,`float32`,`${this.id} values chunk ${e}`);if(M(this.keys,this.values,`${this.id} keys and values`),this.operation===`mean`&&this.keys.length>4294967295)throw Error(`${this.id} mean input length must fit in uint32 group counts`)}if(A(this.keys).some(e=>e.buffer===this.output.buffer))throw Error(`${this.id} keys and output must use separate buffers`);if(this.values&&j(this.values).some(e=>e.buffer===this.output.buffer))throw Error(`${this.id} values and output must use separate buffers`);if(this.mask){for(let[e,t]of A(this.mask).entries())if(O(t,`uint32`,`${this.id} mask chunk ${e}`),t.buffer===this.output.buffer)throw Error(`${this.id} mask and output must use separate buffers`);M(this.keys,this.mask,`${this.id} keys and mask`)}}getCommandNodes(t){let r=[],i=A(this.keys),a=this.mask?A(this.mask):void 0,o=this.values?j(this.values):void 0;if(i.some(e=>e.buffer.graph!==t)||a?.some(e=>e.buffer.graph!==t)||o?.some(e=>e.buffer.graph!==t)||this.output.buffer.graph!==t)throw Error(`${this.id} views must belong to the target graph`);if(this.values){let n=e(t,[this.keys,this.values,this.mask??this.keys]);i=n.map(([e])=>e),o=n.map(([,e])=>e),a=this.mask?n.map(([,,e])=>e):void 0}else if(this.mask){let n=e(t,[this.keys,this.mask]);i=n.map(([e])=>e),a=n.map(([,e])=>e)}if(this.operation===`count`){let e=this.output;r.push(...N(t,this.id,e));let o=e.length<=g?`local`:`global`;for(let s=0;s<i.length;s++){let c=i[s];c.length!==0&&r.push(...P(t,{id:this.keys instanceof n||i.length>1?`${this.id}-chunk-${s}-${o}`:`${this.id}-${o}`,keys:c,output:e,mask:a?.[s],dispatchLayout:G(c.length,t.device.limits.maxComputeWorkgroupsPerDimension)}))}return r}let s=this.output,c=this.operation;if(c===`sum`||c===`mean`)return r.push(...V(t,{id:this.id,vectorInput:this.keys instanceof n||i.length>1,keyChunks:i,valueChunks:o,maskChunks:a,output:s,operation:c,maxMeanScratchBytes:this.maxMeanScratchBytes,maxReductionScratchBytes:this.maxReductionScratchBytes,partitionSize:c===`mean`?this.meanPartitionSize:s.length})),r;r.push(...F(t,this.id,s,c));for(let e=0;e<i.length;e++){let l=i[e];l.length!==0&&r.push(...I(t,{id:this.keys instanceof n||i.length>1?`${this.id}-chunk-${e}`:this.id,keys:l,values:o[e],mask:a?.[e],output:s,operation:c,dispatchLayout:G(l.length,t.device.limits.maxComputeWorkgroupsPerDimension)}))}return r.push(...L(t,this.id,s,c)),r}};function O(e,t,n){if(e.format!==t||e.rowByteLength!==v||e.byteStride<v||e.byteStride%v!==0||e.byteOffset%v!==0)throw Error(`${n} must be a uint32-aligned scalar ${t} GPU data view`)}function k(e){return e.byteStride/v}function A(e){return e instanceof n?e.data:[e]}function j(e){return e instanceof n?e.data:[e]}function M(e,t,n){if(e.length!==t.length)throw Error(`${n} lengths must match`)}function N(e,t,n){let r=[],i=G(n.length,e.device.limits.maxComputeWorkgroupsPerDimension),o=`
const GROUP_COUNT: u32 = ${n.length}u;
const OUTPUT_OFFSET: u32 = ${c(n)}u;
@group(0) @binding(0) var<storage, read_write> outputCounts: array<atomic<u32>>;

@compute @workgroup_size(${h})
fn main(
  @builtin(local_invocation_index) localInvocationIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  ${a(i,h)}
  if (index < GROUP_COUNT) {
    atomicStore(&outputCounts[OUTPUT_OFFSET + index], 0u);
  }
}`;return r.push(...K(e,{id:`${t}-clear`,source:o,resources:[{buffer:n,usage:`storage-write`}],bindings:{outputCounts:n},dispatchSize:i})),r}function P(e,t){let n=[],r=t.output.length<=g,i=r&&t.output.length<=_&&m(e.device)===`subgroups`,a=t.mask?`@group(0) @binding(1) var<storage, read> selectionMask: array<u32>;`:``,o=t.mask?2:1,s=t.mask?`selectionMask[${c(t.mask)}u + index * ${k(t.mask)}u] != 0u`:`true`,l=i?p(`accepted`,`groupIndex`,`localCounts`,t.output.length):`  if (accepted) { atomicAdd(&localCounts[groupIndex], 1u); }`,u=r?`${l}
  workgroupBarrier();
  if (lane < GROUP_COUNT) {
    atomicAdd(&outputCounts[OUTPUT_OFFSET + lane], atomicLoad(&localCounts[lane]));
  }`:`if (accepted) { atomicAdd(&outputCounts[OUTPUT_OFFSET + groupIndex], 1u); }`,d=`
${i?`enable subgroups;`:``}
const ELEMENT_COUNT: u32 = ${t.keys.length}u;
const GROUP_COUNT: u32 = ${t.output.length}u;
const KEYS_OFFSET: u32 = ${c(t.keys)}u;
const KEYS_STRIDE: u32 = ${k(t.keys)}u;
const OUTPUT_OFFSET: u32 = ${c(t.output)}u;
@group(0) @binding(0) var<storage, read> groupKeys: array<u32>;
${a}
@group(0) @binding(${o}) var<storage, read_write> outputCounts: array<atomic<u32>>;
${r?`var<workgroup> localCounts: array<atomic<u32>, ${t.output.length}>;`:``}
${i?f():``}

@compute @workgroup_size(${h}) fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_id) localId: vec3<u32>${i?`,
  @builtin(subgroup_invocation_id) subgroupInvocationId: u32`:``}
) {
  let workgroupIndex = (workgroupId.z * ${t.dispatchLayout.y}u + workgroupId.y) * ${t.dispatchLayout.x}u + workgroupId.x;
  let index = workgroupIndex * ${h}u + localId.x;
  let lane = localId.x;
  ${r?`if (lane < GROUP_COUNT) { atomicStore(&localCounts[lane], 0u); }
  workgroupBarrier();`:``}
  var accepted = false;
  var groupIndex = 0u;
  if (index < ELEMENT_COUNT && ${s}) {
    groupIndex = groupKeys[KEYS_OFFSET + index * KEYS_STRIDE];
    accepted = groupIndex < GROUP_COUNT;
  }
  ${u}
}`,v=[{buffer:t.keys,usage:`storage-read`},...t.mask?[{buffer:t.mask,usage:`storage-read`}]:[],{buffer:t.output,usage:`storage-read-write`}];return n.push(...K(e,{id:t.id,source:d,resources:v,bindings:{groupKeys:t.keys,...t.mask?{selectionMask:t.mask}:{},outputCounts:t.output},dispatchSize:t.dispatchLayout})),n}function F(e,t,n,r){let i=G(n.length,e.device.limits.maxComputeWorkgroupsPerDimension),o=r===`min`?`0xffffffffu`:`0u`,s=`
const GROUP_COUNT: u32 = ${n.length}u;
const OUTPUT_OFFSET: u32 = ${c(n)}u;
@group(0) @binding(0) var<storage, read_write> outputValues: array<atomic<u32>>;
@compute @workgroup_size(${h}) fn main(
  @builtin(local_invocation_index) localInvocationIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  ${a(i,h)}
  if (index < GROUP_COUNT) {
    atomicStore(&outputValues[OUTPUT_OFFSET + index], ${o});
  }
}`;return K(e,{id:`${t}-initialize`,source:s,resources:[{buffer:n,usage:`storage-write`}],bindings:{outputValues:n},dispatchSize:i})}function I(e,t){let n=[],r=t.output.length<=_&&m(e.device)===`subgroups`,i=t.mask?`@group(0) @binding(2) var<storage, read> selectionMask: array<u32>;`:``,a=t.mask?3:2,o=t.mask?`selectionMask[${c(t.mask)}u + index * ${k(t.mask)}u] != 0u`:`true`,s=r?B(t.operation,t.output.length):`  if (accepted) {
    ${z(t.operation,`groupIndex`)}
  }`,l=`
${r?`enable subgroups;`:``}
const ELEMENT_COUNT: u32 = ${t.keys.length}u;
const GROUP_COUNT: u32 = ${t.output.length}u;
const KEYS_OFFSET: u32 = ${c(t.keys)}u;
const VALUES_OFFSET: u32 = ${c(t.values)}u;
const KEYS_STRIDE: u32 = ${k(t.keys)}u;
const VALUES_STRIDE: u32 = ${k(t.values)}u;
const OUTPUT_OFFSET: u32 = ${c(t.output)}u;
@group(0) @binding(0) var<storage, read> groupKeys: array<u32>;
@group(0) @binding(1) var<storage, read> inputValues: array<f32>;
${i}
@group(0) @binding(${a}) var<storage, read_write> outputValues: array<atomic<u32>>;

${R}
${r?f():``}

@compute @workgroup_size(${h}) fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_id) localId: vec3<u32>${r?`,
  @builtin(subgroup_invocation_id) subgroupInvocationId: u32`:``}
) {
  let workgroupIndex = (workgroupId.z * ${t.dispatchLayout.y}u + workgroupId.y) * ${t.dispatchLayout.x}u + workgroupId.x;
  let index = workgroupIndex * ${h}u + localId.x;
  var accepted = false;
  var groupIndex = 0u;
  var value = 0.0;
  if (index < ELEMENT_COUNT && ${o}) {
    groupIndex = groupKeys[KEYS_OFFSET + index * KEYS_STRIDE];
    value = inputValues[VALUES_OFFSET + index * VALUES_STRIDE];
    let finiteValue = value == value && abs(value) <= 3.402823466e+38;
    accepted = groupIndex < GROUP_COUNT && finiteValue;
  }
${s}
}`,u=[{buffer:t.keys,usage:`storage-read`},{buffer:t.values,usage:`storage-read`},...t.mask?[{buffer:t.mask,usage:`storage-read`}]:[],{buffer:t.output,usage:`storage-read-write`}];return n.push(...K(e,{id:`${t.id}-${t.operation}`,source:l,resources:u,bindings:{groupKeys:t.keys,inputValues:t.values,...t.mask?{selectionMask:t.mask}:{},outputValues:t.output},dispatchSize:t.dispatchLayout})),n}function L(e,t,n,r){let i=G(n.length,e.device.limits.maxComputeWorkgroupsPerDimension),o=`
const GROUP_COUNT: u32 = ${n.length}u;
const OUTPUT_OFFSET: u32 = ${c(n)}u;
@group(0) @binding(0) var<storage, read_write> outputValues: array<u32>;
fn decodeOrderedFloat(value: u32) -> f32 {
  let bits = select(~value, value ^ 0x80000000u, (value & 0x80000000u) != 0u);
  return bitcast<f32>(bits);
}
@compute @workgroup_size(${h}) fn main(
  @builtin(local_invocation_index) localInvocationIndex: u32,
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  ${a(i,h)}
  if (index < GROUP_COUNT) {
    let orderedValue = outputValues[OUTPUT_OFFSET + index];
    if (orderedValue == ${r===`min`?`0xffffffffu`:`0u`}) {
      outputValues[OUTPUT_OFFSET + index] = 0x7fc00000u;
    } else {
      outputValues[OUTPUT_OFFSET + index] = bitcast<u32>(decodeOrderedFloat(orderedValue));
    }
  }
}`;return K(e,{id:`${t}-finalize`,source:o,resources:[{buffer:n,usage:`storage-read-write`}],bindings:{outputValues:n},dispatchSize:i})}var R=`fn encodeOrderedFloat(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}`;function z(e,t,n=`encodeOrderedFloat(value)`){return`${e===`min`?`atomicMin`:`atomicMax`}(&outputValues[OUTPUT_OFFSET + ${t}], ${n});`}function B(e,t){return`
  var subgroupPending = accepted;
  for (var subgroupGroup = 0u; subgroupGroup < ${t}u; subgroupGroup++) {
    let pendingBallot = subgroupBallot(subgroupPending);
    let hasPending = any(pendingBallot != vec4<u32>(0u));
    let leaderInvocation = getFirstBallotLane(pendingBallot);
    let leaderKey = subgroupShuffle(groupIndex, leaderInvocation);
    let matchingKey = hasPending && subgroupPending && groupIndex == leaderKey;
    let selectedValue = select(${e===`min`?`0xffffffffu`:`0u`}, encodeOrderedFloat(value), matchingKey);
    let aggregatedValue = ${e===`min`?`subgroupMin`:`subgroupMax`}(selectedValue);
    if (hasPending && subgroupInvocationId == leaderInvocation) {
      ${z(e,`leaderKey`,`aggregatedValue`)}
    }
    subgroupPending = subgroupPending && !matchingKey;
  }`}function V(e,t){let{limits:n}=e.device,r=t.keyChunks.map(e=>e.length),i=t.operation===`mean`?2:1,a=Math.min(t.maxReductionScratchBytes===void 0?1/0:Math.min(n.maxStorageBufferBindingSize,n.maxBufferSize),(t.maxReductionScratchBytes??1/0)/i,t.operation===`mean`?t.maxMeanScratchBytes??1/0:1/0),o=t.partitionSize;if(t.maxReductionScratchBytes!==void 0){let e=r.reduce((e,t)=>Math.max(e,Math.ceil(t/(y*S))),1);if(o=Math.min(o,E,Math.floor(a/(e*v))),o<1)throw Error(`${t.id} reduction scratch budget cannot fit one group`)}let c=H(r,o,t.operation,n.maxComputeWorkgroupStorageSize||C,a);if(o>E||c.partialCount*v>Math.min(n.maxStorageBufferBindingSize,n.maxBufferSize,a))throw Error(`${t.id} sum partials exceed device limits`);let l=s(e,`${t.id}-partial-sums`,`float32`,c.partialCount),u=t.operation===`mean`?s(e,`${t.id}-partial-counts`,`uint32`,c.partialCount):void 0,d=[];for(let n=0;n<t.output.length;n+=o){let r=Math.min(o,t.output.length-n),i=r===t.output.length?t.output:e.createDataView(t.output.buffer,{format:`float32`,length:r,byteOffset:t.output.byteOffset+n*v}),a=r===t.output.length?t.id:`${t.id}-partition-${n}`,s=0;for(let i=0;i<t.keyChunks.length;i++){let o=t.keyChunks[i];if(o.length===0)continue;let f=Math.ceil(o.length/c.rowsPerWorkgroup);d.push(...U(e,{id:t.vectorInput?`${a}-chunk-${i}-${t.operation}`:`${a}-${t.operation}`,keys:o,values:t.valueChunks[i],mask:t.maskChunks?.[i],partialSums:l,partialCounts:u,firstGroup:n,groupCount:r,accumulateInWorkgroup:c.accumulateInWorkgroup&&s<c.columnCount,rowsPerWorkgroup:c.rowsPerWorkgroup,rowBlockCount:f,rowBlockOffset:s,columnCount:c.columnCount})),s+=f}d.push(...W(e,{id:`${a}-finalize`,partialSums:l,partialCounts:u,output:i,columnCount:c.columnCount}))}return d}function H(e,t,n,r,i=1/0){let a=Math.max(1,Math.floor(Math.min(x,i/v)/t)),o=e.reduce((e,t)=>Math.max(e,t),0),s=Math.ceil(o/y),c=Math.max(1,Math.min(s,S,Math.max(b,Math.ceil(s/a))))*y,l=e.reduce((e,t)=>e+Math.ceil(t/c),0),u=Math.min(l,Math.max(a,Math.ceil(o/c))),d=t*(n===`mean`?2:1)*v;return{rowsPerWorkgroup:c,rowBlockCount:l,columnCount:u,accumulateInWorkgroup:d<=T&&w+d<=r,partialCount:u*t}}function U(e,t){let n=G(t.rowBlockCount*h,e.device.limits.maxComputeWorkgroupsPerDimension),r=!!t.partialCounts,i=t.accumulateInWorkgroup,a=t.mask?`@group(0) @binding(2) var<storage, read> selectionMask: array<u32>;`:``,o=t.mask?3:2,s=t.mask?`selectionMask[${c(t.mask)}u + index * ${k(t.mask)}u] != 0u`:`true`,l=`partialSums[PARTIAL_SUMS_OFFSET + columnStart + group]`,u=`partialCounts[PARTIAL_COUNTS_OFFSET + columnStart + group]`,d=i?`localSums[group]`:l,f=i?`localCounts[group]`:u,p=`
const ELEMENT_COUNT: u32 = ${t.keys.length}u;
const GROUP_COUNT: u32 = ${t.groupCount}u;
const ROWS_PER_WORKGROUP: u32 = ${t.rowsPerWorkgroup}u;
const FIRST_GROUP: u32 = ${t.firstGroup}u;
const ROW_BLOCK_COUNT: u32 = ${t.rowBlockCount}u;
const ROW_BLOCK_OFFSET: u32 = ${t.rowBlockOffset}u;
const COLUMN_COUNT: u32 = ${t.columnCount}u;
const KEYS_OFFSET: u32 = ${c(t.keys)}u;
const VALUES_OFFSET: u32 = ${c(t.values)}u;
const KEYS_STRIDE: u32 = ${k(t.keys)}u;
const VALUES_STRIDE: u32 = ${k(t.values)}u;
const PARTIAL_SUMS_OFFSET: u32 = ${c(t.partialSums)}u;
const PARTIAL_COUNTS_OFFSET: u32 = ${t.partialCounts?c(t.partialCounts):0}u;
const TILE_ROW_COUNT: u32 = ${y}u;
const INVALID_SORT_KEY: u32 = 0xffffffffu;
@group(0) @binding(0) var<storage, read> groupKeys: array<u32>;
@group(0) @binding(1) var<storage, read> inputValues: array<f32>;
${a}
@group(0) @binding(${o}) var<storage, read_write> partialSums: array<f32>;
${r?`@group(0) @binding(${o+1}) var<storage, read_write> partialCounts: array<u32>;`:``}

var<workgroup> sortKeys: array<u32, ${y}>;
var<workgroup> tileValues: array<f32, ${y}>;
var<workgroup> scanValues: array<f32, ${y}>;
${r?`var<workgroup> scanCounts: array<u32, ${y}>;`:``}
${i?`var<workgroup> localSums: array<f32, ${t.groupCount}>;`:``}
${i&&r?`var<workgroup> localCounts: array<u32, ${t.groupCount}>;`:``}

@compute @workgroup_size(${h}) fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_index) lane: u32
) {
  let rowBlock = (workgroupId.z * ${n.y}u + workgroupId.y) * ${n.x}u + workgroupId.x;
  if (rowBlock >= ROW_BLOCK_COUNT) { return; }
  let globalRowBlock = ROW_BLOCK_OFFSET + rowBlock;
  let columnStart = (globalRowBlock % COLUMN_COUNT) * GROUP_COUNT;
  let reusesColumn = globalRowBlock >= COLUMN_COUNT;
  ${i?`
  for (var group = lane; group < GROUP_COUNT; group += TILE_ROW_COUNT) {
    localSums[group] = select(0.0, ${l}, reusesColumn);
    ${r?`localCounts[group] = select(0u, ${u}, reusesColumn);`:``}
  }`:`
  if (!reusesColumn) {
    for (var group = lane; group < GROUP_COUNT; group += TILE_ROW_COUNT) {
      ${l} = 0.0;
      ${r?`${u} = 0u;`:``}
    }
  }`}

  let rowStart = rowBlock * ROWS_PER_WORKGROUP;
  let rowLength = min(ROWS_PER_WORKGROUP, ELEMENT_COUNT - rowStart);
  let tileCount = (rowLength + TILE_ROW_COUNT - 1u) / TILE_ROW_COUNT;
  for (var tile = 0u; tile < tileCount; tile++) {
    let rowOffset = tile * TILE_ROW_COUNT + lane;
    let index = rowStart + rowOffset;
    var sortKey = INVALID_SORT_KEY;
    var value = 0.0;
    if (rowOffset < rowLength && ${s}) {
      let key = groupKeys[KEYS_OFFSET + index * KEYS_STRIDE];
      let groupIndex = key - FIRST_GROUP;
      value = inputValues[VALUES_OFFSET + index * VALUES_STRIDE];
      let finiteValue = value == value && abs(value) <= 3.402823466e+38;
      if (finiteValue && key >= FIRST_GROUP && groupIndex < GROUP_COUNT) {
        sortKey = (groupIndex << 8u) | lane;
      }
    }
    // Accumulator updates and sort-key reads of the previous tile are complete.
    ${i?`workgroupBarrier();`:`storageBarrier();
    workgroupBarrier();`}
    sortKeys[lane] = sortKey;
    tileValues[lane] = value;
    workgroupBarrier();

    for (var size = 2u; size <= TILE_ROW_COUNT; size <<= 1u) {
      for (var stride = size >> 1u; stride > 0u; stride >>= 1u) {
        let partner = lane ^ stride;
        if (partner > lane) {
          let first = sortKeys[lane];
          let second = sortKeys[partner];
          if ((first > second) == ((lane & size) == 0u)) {
            sortKeys[lane] = second;
            sortKeys[partner] = first;
          }
        }
        workgroupBarrier();
      }
    }

    let sortedKey = sortKeys[lane];
    let group = sortedKey >> 8u;
    let valid = sortedKey != INVALID_SORT_KEY;
    var sum = select(0.0, tileValues[sortedKey & 0xffu], valid);
    ${r?`var count = select(0u, 1u, valid);`:``}
    for (var offset = 1u; offset < TILE_ROW_COUNT; offset <<= 1u) {
      scanValues[lane] = sum;
      ${r?`scanCounts[lane] = count;`:``}
      workgroupBarrier();
      if (lane >= offset && (sortKeys[lane - offset] >> 8u) == group) {
        sum = scanValues[lane - offset] + sum;
        ${r?`count = scanCounts[lane - offset] + count;`:``}
      }
      workgroupBarrier();
    }
    let segmentEnd = lane == TILE_ROW_COUNT - 1u || (sortKeys[lane + 1u] >> 8u) != group;
    if (valid && segmentEnd) {
      ${d} = ${d} + sum;
      ${r?`${f} = ${f} + count;`:``}
    }
  }
${i?`  workgroupBarrier();
  for (var group = lane; group < GROUP_COUNT; group += TILE_ROW_COUNT) {
    partialSums[PARTIAL_SUMS_OFFSET + columnStart + group] = localSums[group];
    ${r?`partialCounts[PARTIAL_COUNTS_OFFSET + columnStart + group] = localCounts[group];`:``}
  }`:``}
}`,m=[{buffer:t.keys,usage:`storage-read`},{buffer:t.values,usage:`storage-read`},...t.mask?[{buffer:t.mask,usage:`storage-read`}]:[],{buffer:t.partialSums,usage:`storage-read-write`},...t.partialCounts?[{buffer:t.partialCounts,usage:`storage-read-write`}]:[]];return K(e,{id:t.id,source:p,resources:m,bindings:{groupKeys:t.keys,inputValues:t.values,...t.mask?{selectionMask:t.mask}:{},partialSums:t.partialSums,...t.partialCounts?{partialCounts:t.partialCounts}:{}},dispatchSize:n})}function W(e,t){let n=t.output.length,r=Math.min(n,Math.floor(e.device.limits.maxComputeWorkgroupsPerDimension)),i=!!t.partialCounts,a=i?2:1,o=i?`let count = reductionCounts[0];
    outputValues[OUTPUT_OFFSET + groupIndex] = select(
      bitcast<u32>(reductionSums[0] / f32(max(count, 1u))),
      0x7fc00000u,
      count == 0u
    );`:`outputValues[OUTPUT_OFFSET + groupIndex] = bitcast<u32>(reductionSums[0]);`,s=`
const GROUP_COUNT: u32 = ${n}u;
const COLUMN_COUNT: u32 = ${t.columnCount}u;
const PARTIAL_SUMS_OFFSET: u32 = ${c(t.partialSums)}u;
const PARTIAL_COUNTS_OFFSET: u32 = ${t.partialCounts?c(t.partialCounts):0}u;
const OUTPUT_OFFSET: u32 = ${c(t.output)}u;
const WORKGROUP_SIZE: u32 = ${h}u;
const WORKGROUP_COUNT: u32 = ${r}u;
@group(0) @binding(0) var<storage, read> partialSums: array<f32>;
${i?`@group(0) @binding(1) var<storage, read> partialCounts: array<u32>;`:``}
@group(0) @binding(${a}) var<storage, read_write> outputValues: array<u32>;
var<workgroup> reductionSums: array<f32, ${h}>;
${i?`var<workgroup> reductionCounts: array<u32, ${h}>;`:``}

@compute @workgroup_size(${h}) fn main(
  @builtin(workgroup_id) workgroupId: vec3<u32>,
  @builtin(local_invocation_index) lane: u32
) {
  for (var groupIndex = workgroupId.x; groupIndex < GROUP_COUNT; groupIndex += WORKGROUP_COUNT) {
    var sum = 0.0;
    ${i?`var count = 0u;`:``}
    for (var column = lane; column < COLUMN_COUNT; column += WORKGROUP_SIZE) {
      let partialIndex = column * GROUP_COUNT + groupIndex;
      sum += partialSums[PARTIAL_SUMS_OFFSET + partialIndex];
      ${i?`count += partialCounts[PARTIAL_COUNTS_OFFSET + partialIndex];`:``}
    }
    // Lane 0 has finished reading the previous group's reduction.
    workgroupBarrier();
    reductionSums[lane] = sum;
    ${i?`reductionCounts[lane] = count;`:``}
    for (var stride = WORKGROUP_SIZE >> 1u; stride > 0u; stride >>= 1u) {
      workgroupBarrier();
      if (lane < stride) {
        reductionSums[lane] = reductionSums[lane] + reductionSums[lane + stride];
        ${i?`reductionCounts[lane] = reductionCounts[lane] + reductionCounts[lane + stride];`:``}
      }
    }
    if (lane == 0u) {
      ${o}
    }
  }
}`;return K(e,{id:t.id,source:s,resources:[{buffer:t.partialSums,usage:`storage-read`},...t.partialCounts?[{buffer:t.partialCounts,usage:`storage-read`}]:[],{buffer:t.output,usage:`storage-write`}],bindings:{partialSums:t.partialSums,...t.partialCounts?{partialCounts:t.partialCounts}:{},outputValues:t.output},dispatchCount:r})}function G(e,t){return o(`GPUGroupAggregation`,e,h,t)}function K(e,n){let{x:a,y:o,z:s}=n.dispatchSize??{x:n.dispatchCount??1,y:1,z:1},c=a*o*s,u=r({id:n.id,resources:n.resources,workload:{operation:`GPUGroupAggregation`,commandCount:1,maximumWorkgroupCount:c,maximumInvocationCount:c*h},compile:({device:e})=>{let t=new i(e,{id:n.id,source:n.source,shaderLayout:{bindings:Object.keys(n.bindings).map((e,t)=>({name:e,type:`storage`,group:0,location:t}))}});return{encode:({computePass:e,getBuffer:r})=>{let i={};for(let[e,t]of Object.entries(n.bindings))i[e]=l(t,r);t.dispatch(e,{bindings:i,x:a,y:o,z:s})},destroy:()=>t.destroy()}}});return[t(u,[a,o,s])]}export{D as t};