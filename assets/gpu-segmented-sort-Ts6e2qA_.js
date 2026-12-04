import{f as e,o as t}from"./analysis-validation-error-CvcPbFHS.js";import{i as n,t as r}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{g as i,m as a,v as o}from"./construction-snapshot-DoJVhTks.js";import{n as s,t as c}from"./gpu-sort-DJW-ayr2.js";import{n as l}from"./graph-vector-view-utils-yrbf6rx_.js";import{i as u,r as d}from"./gpu-chunk-utils-DgInFgjk.js";import{t as f}from"./gpu-subgroup-utils-QYBHgloD.js";var p=256,m=4294967295,h=4294967295,g=class{id;keys;values;outputKeys;outputValues;segments;direction;constructor(e){this.id=e.id??`gpu-segmented-sort`,this.keys=e.keys,this.values=e.values,this.outputKeys=e.outputKeys,this.outputValues=e.outputValues,this.direction=e.direction??`ascending`;for(let[e,t]of[[`keys`,this.keys],[`values`,this.values],[`outputKeys`,this.outputKeys],[`outputValues`,this.outputValues]])for(let n of l(t))o(n,`${this.id} ${e}`);if(![`ascending`,`descending`].includes(this.direction))throw Error(`${this.id} direction must be ascending or descending`);let t=[...l(this.keys),...l(this.values)];if([...l(this.outputKeys),...l(this.outputValues)].some(e=>t.some(t=>t.buffer===e.buffer))||l(this.outputKeys).some(e=>l(this.outputValues).some(t=>e.buffer===t.buffer)))throw Error(`${this.id} outputs must use separate buffers from inputs and each other`);this.segments=e.segments.map((e,t)=>v(this,e,t)),y(this.segments,`outputKeysOffset`,`${this.id} output keys`),y(this.segments,`outputValuesOffset`,`${this.id} output values`)}getCommandNodes(e){let t=[];return t.push(..._(this,e,e.device.limits.maxComputeWorkgroupsPerDimension)),t}};function _(t,n,i){let a=[];if(u(n,[t.keys,t.values],[t.outputKeys,t.outputValues]),[t.keys,t.values,t.outputKeys,t.outputValues].some(t=>t instanceof e)){for(let[e,r]of t.segments.entries()){if(!r.length)continue;let o=new c({id:`${t.id}-segment-${e}`,algorithm:`bitonic`,direction:t.direction,keys:d(n,t.keys,r.keysOffset,r.length),values:d(n,t.values,r.valuesOffset,r.length),outputKeys:d(n,t.outputKeys,r.outputKeysOffset,r.length),outputValues:d(n,t.outputValues,r.outputValuesOffset,r.length)});a.push(...s(o,n,i))}return a}let o=t,l=b(t.segments),f=Array.from(l,([e,n])=>({width:e,segments:n,dispatchLayout:r(`${t.id} ${e}-wide segments`,n.length*e,e,i)}));for(let e of f)a.push(...x(n,o,e.width,e.segments,e.dispatchLayout));return a}function v(e,t,n){let r=`${e.id} segment ${n}`;if(!Number.isInteger(t.length)||t.length<0||t.length>p)throw Error(`${r} length must be an integer from 0 to ${p}`);for(let[n,i]of[[`keysOffset`,e.keys],[`valuesOffset`,e.values],[`outputKeysOffset`,e.outputKeys],[`outputValuesOffset`,e.outputValues]]){let e=t[n];if(!Number.isSafeInteger(e)||e<0||e>h)throw Error(`${r} ${n} must be a non-negative uint32`);if(e>i.length||t.length>i.length-e)throw Error(`${r} ${n} and length exceed the parent view`)}return{keysOffset:t.keysOffset,valuesOffset:t.valuesOffset,outputKeysOffset:t.outputKeysOffset,outputValuesOffset:t.outputValuesOffset,length:t.length}}function y(e,t,n){let r=e.filter(e=>e.length>0).slice().sort((e,n)=>e[t]-n[t]);for(let e=1;e<r.length;e++){let i=r[e-1];if(r[e][t]<i[t]+i.length)throw Error(`${n} segments must not overlap`)}}function b(e){let t=new Map;for(let n of e){if(n.length===0)continue;let e=2;for(;e<n.length;)e*=2;let r=t.get(e);r?r.push(n):t.set(e,[n])}return new Map(Array.from(t).sort(([e],[t])=>e-t))}function x(e,r,o,s,c){let l=[],u=s.map(e=>`  SortSegment(${e.keysOffset}u, ${e.valuesOffset}u, ${e.outputKeysOffset}u, ${e.outputValuesOffset}u, ${e.length}u)`).join(`,
`),d=r.direction===`descending`,p=f(e.device,{requiresSubgroupId:!0})===`subgroups`,h=`
${p?`enable subgroups;
requires subgroup_id;`:``}
struct SortSegment {
  keysOffset: u32,
  valuesOffset: u32,
  outputKeysOffset: u32,
  outputValuesOffset: u32,
  length: u32,
};

const INVALID_INDEX: u32 = ${m}u;
const SEGMENT_COUNT: u32 = ${s.length}u;
const KEYS_OFFSET: u32 = ${i(r.keys)}u;
const VALUES_OFFSET: u32 = ${i(r.values)}u;
const OUTPUT_KEYS_OFFSET: u32 = ${i(r.outputKeys)}u;
const OUTPUT_VALUES_OFFSET: u32 = ${i(r.outputValues)}u;
const SEGMENTS: array<SortSegment, ${s.length}> = array<SortSegment, ${s.length}>(
${u}
);

@group(0) @binding(0) var<storage, read> keys: array<u32>;
@group(0) @binding(1) var<storage, read> values: array<u32>;
@group(0) @binding(2) var<storage, read_write> outputKeys: array<u32>;
@group(0) @binding(3) var<storage, read_write> outputValues: array<u32>;
var<workgroup> indices: array<u32, ${o}>;
var<workgroup> cachedKeys: array<u32, ${o}>;

fn comes_before(leftIndex: u32, rightIndex: u32, length: u32) -> bool {
  let leftValid = leftIndex != INVALID_INDEX && leftIndex < length;
  let rightValid = rightIndex != INVALID_INDEX && rightIndex < length;
  if (leftValid != rightValid) { return leftValid; }
  if (!leftValid) { return false; }
  let leftKey = cachedKeys[leftIndex];
  let rightKey = cachedKeys[rightIndex];
  if (leftKey == rightKey) { return leftIndex < rightIndex; }
  return ${d?`leftKey > rightKey`:`leftKey < rightKey`};
}

@compute @workgroup_size(${o}) fn main(
  ${p?`@builtin(subgroup_invocation_id) subgroupInvocationId: u32,
  @builtin(subgroup_size) subgroupSize: u32,
  @builtin(subgroup_id) subgroupId: u32,`:`@builtin(local_invocation_index) localInvocationIndex: u32,`}
  @builtin(workgroup_id) workgroupId: vec3<u32>
) {
  let segmentIndex =
    (workgroupId.z * ${c.y}u + workgroupId.y) * ${c.x}u + workgroupId.x;
  if (segmentIndex >= SEGMENT_COUNT) { return; }
  let segment = SEGMENTS[segmentIndex];
${p?C(o):S(o)}
}`,g=`${r.id}-bitonic-local-${o}`,_={keys:r.keys,values:r.values,outputKeys:r.outputKeys,outputValues:r.outputValues};return l.push(t({id:g,resources:[{buffer:r.keys,usage:`storage-read`},{buffer:r.values,usage:`storage-read`},{buffer:r.outputKeys,usage:`storage-write`},{buffer:r.outputValues,usage:`storage-write`}],compile:({device:e})=>{let t=new n(e,{id:g,source:h,shaderLayout:{bindings:Object.keys(_).map((e,t)=>({name:e,type:`storage`,group:0,location:t}))}});return{encode:({computePass:e,getBuffer:n})=>{let r={};for(let[e,t]of Object.entries(_))r[e]=a(t,n);t.dispatch(e,{bindings:r,x:c.x,y:c.y,z:c.z})},destroy:()=>t.destroy()}}})),l}function S(e){return`
  indices[localInvocationIndex] = select(
    INVALID_INDEX,
    localInvocationIndex,
    localInvocationIndex < segment.length
  );
  if (localInvocationIndex < segment.length) {
    cachedKeys[localInvocationIndex] =
      keys[KEYS_OFFSET + segment.keysOffset + localInvocationIndex];
  } else {
    cachedKeys[localInvocationIndex] = 0u;
  }
  workgroupBarrier();

  for (var blockWidth = 2u; blockWidth <= ${e}u; blockWidth <<= 1u) {
    for (var compareStride = blockWidth >> 1u; compareStride > 0u; compareStride >>= 1u) {
      let partnerIndex = localInvocationIndex ^ compareStride;
      if (partnerIndex > localInvocationIndex) {
        let leftIndex = indices[localInvocationIndex];
        let rightIndex = indices[partnerIndex];
        let ascending = (localInvocationIndex & blockWidth) == 0u;
        let shouldSwap = select(
          comes_before(leftIndex, rightIndex, segment.length),
          comes_before(rightIndex, leftIndex, segment.length),
          ascending
        );
        indices[localInvocationIndex] = select(leftIndex, rightIndex, shouldSwap);
        indices[partnerIndex] = select(rightIndex, leftIndex, shouldSwap);
      }
      workgroupBarrier();
    }
  }

  if (localInvocationIndex < segment.length) {
    let sourceIndex = indices[localInvocationIndex];
    outputKeys[OUTPUT_KEYS_OFFSET + segment.outputKeysOffset + localInvocationIndex] =
      cachedKeys[sourceIndex];
    outputValues[OUTPUT_VALUES_OFFSET + segment.outputValuesOffset + localInvocationIndex] =
      values[VALUES_OFFSET + segment.valuesOffset + sourceIndex];
  }`}function C(e){return`
  let lane = subgroupId * subgroupSize + subgroupInvocationId;
  var currentIndex = select(INVALID_INDEX, lane, lane < segment.length);
  if (lane < segment.length) {
    cachedKeys[lane] = keys[KEYS_OFFSET + segment.keysOffset + lane];
  } else {
    cachedKeys[lane] = 0u;
  }
  workgroupBarrier();

  for (var blockWidth = 2u; blockWidth <= ${e}u; blockWidth <<= 1u) {
    for (var compareStride = blockWidth >> 1u; compareStride > 0u; compareStride >>= 1u) {
      var partnerIndex = INVALID_INDEX;
      if (compareStride < subgroupSize) {
        partnerIndex = subgroupShuffleXor(currentIndex, compareStride);
      } else {
        indices[lane] = currentIndex;
        workgroupBarrier();
        partnerIndex = indices[lane ^ compareStride];
      }

      let lowerLane = (lane & compareStride) == 0u;
      let leftIndex = select(partnerIndex, currentIndex, lowerLane);
      let rightIndex = select(currentIndex, partnerIndex, lowerLane);
      let ascending = (lane & blockWidth) == 0u;
      let shouldSwap = select(
        comes_before(leftIndex, rightIndex, segment.length),
        comes_before(rightIndex, leftIndex, segment.length),
        ascending
      );
      let sortedLeft = select(leftIndex, rightIndex, shouldSwap);
      let sortedRight = select(rightIndex, leftIndex, shouldSwap);
      currentIndex = select(sortedRight, sortedLeft, lowerLane);

      if (compareStride >= subgroupSize) {
        workgroupBarrier();
      }
    }
  }

  if (lane < segment.length) {
    outputKeys[OUTPUT_KEYS_OFFSET + segment.outputKeysOffset + lane] = cachedKeys[currentIndex];
    outputValues[OUTPUT_VALUES_OFFSET + segment.outputValuesOffset + lane] =
      values[VALUES_OFFSET + segment.valuesOffset + currentIndex];
  }`}export{g as t};