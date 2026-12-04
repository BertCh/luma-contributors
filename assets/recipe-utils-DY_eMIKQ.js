import{d as e,n as t}from"./construction-snapshot-DoJVhTks.js";import{D as n,F as r,N as i,g as a,j as o,u as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as l}from"./gpu-reduction-3lRYdrui.js";import{t as u}from"./gpu-scan-DYqXBYCv.js";import{f as d,l as f,r as p}from"./analysis-validation-error-CvcPbFHS.js";import{s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as h,t as g}from"./gpu-cell-topology-DSXGE_uU.js";import{n as _}from"./spatial-weights-PUAK1p6Y.js";var v=[`kind`,`positions`,`lineOffsets`,`featureOffsets`,`polygonOffsets`,`ringOffsets`];function y(e){return t(e,v)}function b(e,t,n,r){let i=r??n.length,o=w(e,t,`uint32`,i);if(r!==void 0||!a(n))return{values:o,output:o};let c=0,l=s(n).map(e=>{let t=new f(o.buffer,{format:`uint32`,length:e.length,byteOffset:o.byteOffset+c*4,byteStride:4,rowByteLength:4});return c+=e.length,t});return{values:o,output:new d({id:t,name:t,format:`uint32`,length:i,valueLength:i,stride:1,byteStride:4,rowByteLength:4,data:l})}}function x(e,t){let n=e=>{let t=t=>Object.getOwnPropertyDescriptor(e,t)?.value;return e instanceof f||typeof t(`format`)==`string`&&typeof t(`length`)==`number`&&(typeof t(`buffer`)==`object`&&t(`buffer`)!==null&&typeof t(`byteOffset`)==`number`&&typeof t(`byteStride`)==`number`&&typeof t(`rowByteLength`)==`number`||Array.isArray(t(`data`))&&Array.isArray(t(`chunks`)))},r=e=>{if(Array.isArray(e))return Array.from(e,r);if(typeof e!=`object`||!e||n(e))return e;let t=e,i=new Map,a=e=>(i.has(e)||i.set(e,r(t[e])),i.get(e));return new Proxy({},{get:(e,t)=>typeof t==`string`?a(t):void 0,has:(e,t)=>typeof t==`string`&&a(t)!==void 0,ownKeys:()=>Object.keys(t),getOwnPropertyDescriptor:(e,n)=>Object.prototype.hasOwnProperty.call(t,n)?{configurable:!0,enumerable:!0}:void 0,set:()=>!1})};return r(t.output)}function S(e,t){switch(t.type){case`f32`:o(t.view,[`float32`,`float32x2`,`float32x3`,`float32x4`],e);break;case`u32`:case`atomic<u32>`:o(t.view,[`uint32`,`uint32x2`,`uint32x3`,`uint32x4`],e);break;case`i32`:case`atomic<i32>`:o(t.view,[`sint32`,`sint32x2`,`sint32x3`,`sint32x4`],e)}}function C(t,r){let{graph:i}=t;n(r.id,i,r.bindings.map(e=>e.view));for(let e of r.bindings)S(r.id,e);c(r.id,r.bindings.filter(e=>e.access!==`read`).map(e=>e.view),r.bindings.filter(e=>e.access===`read`).map(e=>e.view));let a=r.counts.map(t=>e(i,`${r.id}-${t.name}-values`,`uint32`,r.rowCount));t.addGlue(r.id,[m(i,{id:r.id,operation:r.operation,variant:`count-rows`,bindings:[...r.bindings,...r.counts.map((e,t)=>({name:`${e.name}Values`,view:a[t],type:`u32`,access:`read_write`}))],invocationCount:r.rowCount,declarations:r.declarations,body:`${r.prelude??``}
${r.counts.map(e=>`${e.name}Values[${e.name}ValuesOffset + index] = ${e.value};`).join(`
`)}`})]),r.counts.forEach((e,n)=>{t.add(new l({id:`${r.id}-${e.name}-sum`,input:a[n],output:e.output,operation:`sum`}))})}function w(t,n,r,i,a){return a??e(t,n,r,i)}function T(e,t,n,r,i){let a=_({rowCount:n,capacity:r}).capacity;return{offsets:w(e,`${t}-offsets`,`uint32`,n+1,i?.offsets),neighbors:w(e,`${t}-neighbors`,`uint32`,a,i?.neighbors),weights:w(e,`${t}-weights`,`float32`,a,i?.weights),...i?.distances?{distances:i.distances}:{},status:{...i?.status?.count?{count:i.status.count}:{},overflow:w(e,`${t}-overflow`,`uint32`,1,i?.status?.overflow),requiredCount:w(e,`${t}-required-count`,`uint32`,1,i?.status?.requiredCount),...i?.status?.candidateOverflow?{candidateOverflow:i.status.candidateOverflow}:{}}}}function E(t,n,r,i){let a=e(t,`${n}-offsets`,`uint32`,r+1),o=m(t,{id:`${n}-offsets`,operation:`GPURecipeIdentityOffsets`,bindings:[{name:`offsets`,view:a,type:`u32`,access:`read_write`}],invocationCount:r+1,body:`offsets[offsetsOffset + index] = index;`});return i?i.addGlue(`${n}-identity-offsets`,o):t.add(o),a}function D(e,t,n){if(!t)throw Error(`${e} ${n}`)}function O(e,t,n){return`fn ${e}(key: vec2u) -> u32 {
  let rowCount = ${n};
  var low = 0u;
  var high = rowCount;
  loop {
    if (low >= high) {
      break;
    }
    let middle = low + (high - low) / 2u;
    let middleLow = ${t}[${t}Offset + 2u * middle];
    let middleHigh = ${t}[${t}Offset + 2u * middle + 1u];
    if (middleHigh < key.x || (middleHigh == key.x && middleLow < key.y)) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  if (low < rowCount && ${t}[${t}Offset + 2u * low] == key.y && ${t}[${t}Offset + 2u * low + 1u] == key.x) {
    return low;
  }
  return 0xffffffffu;
}`}function k(t,n,r,i){let{cells:a,weights:o}=i,s=a.length,c=o.neighbors.length,l=e(t,`${r}-disk-cells`,`uint32x2`,s*h(i.family,{type:`disk`,k:i.rings})),d=n.add(new g({id:`${r}-disk`,family:i.family,operation:{type:`disk`,k:i.rings},cells:a,mask:i.mask,output:{cells:l}})).stride,f=e(t,`${r}-slot-counts`,`uint32`,s),p=e(t,`${r}-slot-ends`,`uint32`,s),_=`const STRIDE: u32 = ${d}u;
const ROWS: u32 = ${s}u;
const CAPACITY: u32 = ${c}u;
const NOT_FOUND: u32 = 0xffffffffu;`,v=`${_}
${O(`findStudyCell`,`cells`,`countScalar[countScalarOffset]`)}`,y=`let entryLow = disk[diskOffset + 2u * (index * STRIDE + entry)];
    let entryHigh = disk[diskOffset + 2u * (index * STRIDE + entry) + 1u];
    if (entryLow == 0u && entryHigh == 0u) {
      continue;
    }
    let found = findStudyCell(vec2u(entryHigh, entryLow));
    if (found == NOT_FOUND || found == index) {
      continue;
    }`;return n.addGlue(`slot-counts`,m(t,{id:`${r}-slot-counts`,operation:`GPUCellDiskWeights`,variant:`count`,bindings:[{name:`disk`,view:l,type:`u32`,access:`read`},{name:`cells`,view:a,type:`u32`,access:`read`},{name:`countScalar`,view:i.count,type:`u32`,access:`read`},{name:`slotCounts`,view:f,type:`u32`,access:`read_write`}],invocationCount:s,declarations:v,body:`var count = 0u;
  for (var entry = 0u; entry < STRIDE; entry++) {
    ${y}
    count++;
  }
  slotCounts[slotCountsOffset + index] = count;`})),n.add(new u({id:`${r}-slot-scan`,input:f,output:p,mode:`inclusive`})),n.addGlue(`offsets`,m(t,{id:`${r}-offsets`,operation:`GPUCellDiskWeights`,variant:`offsets`,bindings:[{name:`slotEnds`,view:p,type:`u32`,access:`read`},{name:`rowOffsets`,view:o.offsets,type:`u32`,access:`read_write`},{name:`overflow`,view:i.overflow,type:`u32`,access:`read_write`},...i.requiredCount?[{name:`requiredCount`,view:i.requiredCount,type:`u32`,access:`read_write`}]:[]],invocationCount:s+1,declarations:_,body:`var rowOffset = 0u;
  if (index > 0u) {
    rowOffset = min(slotEnds[slotEndsOffset + index - 1u], CAPACITY);
  }
  rowOffsets[rowOffsetsOffset + index] = rowOffset;
  if (index == ROWS) {
    overflow[overflowOffset] = select(0u, 1u, slotEnds[slotEndsOffset + ROWS - 1u] > CAPACITY);
    ${i.requiredCount?`requiredCount[requiredCountOffset] = slotEnds[slotEndsOffset + ROWS - 1u];`:``}
  }`})),n.addGlue(`write`,m(t,{id:`${r}-write`,operation:`GPUCellDiskWeights`,variant:`write`,bindings:[{name:`disk`,view:l,type:`u32`,access:`read`},{name:`cells`,view:a,type:`u32`,access:`read`},{name:`countScalar`,view:i.count,type:`u32`,access:`read`},{name:`slotEnds`,view:p,type:`u32`,access:`read`},{name:`neighbors`,view:o.neighbors,type:`u32`,access:`read_write`},{name:`weightValues`,view:o.weights,type:`f32`,access:`read_write`}],invocationCount:s,declarations:v,body:`var start = 0u;
  if (index > 0u) {
    start = slotEnds[slotEndsOffset + index - 1u];
  }
  var written = 0u;
  for (var entry = 0u; entry < STRIDE; entry++) {
    ${y}
    let slot = start + written;
    if (slot < CAPACITY) {
      neighbors[neighborsOffset + slot] = found;
      weightValues[weightValuesOffset + slot] = 1.0;
    }
    written++;
  }
  // Ascending neighbor index within the row (insertion sort of the slots that fit).
  let stored = select(0u, min(written, CAPACITY - start), start < CAPACITY);
  for (var i = 1u; i < stored; i++) {
    let value = neighbors[neighborsOffset + start + i];
    var j = i;
    loop {
      if (j == 0u || neighbors[neighborsOffset + start + j - 1u] <= value) {
        break;
      }
      neighbors[neighborsOffset + start + j] = neighbors[neighborsOffset + start + j - 1u];
      j--;
    }
    neighbors[neighborsOffset + start + j] = value;
  }`})),d}function A(e,t,r,a,s){return s&&(o(s,[r],t),i(t,`provided output`,s,a),n(t,e,[s])),w(e,t,r,a,s)}function j(e,t){n(t.id,e,t.bindings.map(e=>e.view));for(let e of t.bindings)S(t.id,e);return c(t.id,t.bindings.filter(e=>e.access!==`read`).map(e=>e.view),t.bindings.filter(e=>e.access===`read`).map(e=>e.view)),m(e,t)}function M(e,t,i,a){n(t,e,[...i,...a]),c(t,a,i);let o=a.filter(e=>e!==void 0).map(e=>e.buffer.defaultBuffer?r(e.buffer.defaultBuffer):e.buffer);p(t,new Set(o).size===o.length,`outputs must not share a buffer`)}export{j as a,O as c,x as d,y as f,E as i,w as l,C as n,b as o,M as p,D as r,T as s,k as t,A as u};