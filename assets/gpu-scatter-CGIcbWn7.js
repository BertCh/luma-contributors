import{_ as e,h as t,v as n}from"./analysis-validation-error-CvcPbFHS.js";import{n as r,t as i}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{g as a,p as o,v as s}from"./construction-snapshot-DoJVhTks.js";import{n as c,t as l}from"./graph-vector-view-utils-yrbf6rx_.js";import{i as u,t as d}from"./gpu-chunk-utils-DgInFgjk.js";var f=256,p=Uint32Array.BYTES_PER_ELEMENT,m=class{id;source;indices;output;wordsPerRow;constructor(e){this.id=e.id??`gpu-scatter`,this.source=e.source,this.indices=e.indices,this.output=e.output;for(let e of c(this.source))g(e,`${this.id} source`);for(let e of c(this.indices))s(e,`${this.id} indices`);for(let e of c(this.output))g(e,`${this.id} output`);if(this.source.format!==this.output.format)throw Error(`${this.id} source and output must use the same format`);if(this.source.length<this.indices.length)throw Error(`${this.id} source must contain at least indices.length rows`);let t=new Set([...c(this.source).map(e=>e.buffer),...c(this.indices).map(e=>e.buffer)]);if(c(this.output).some(e=>t.has(e.buffer)))throw Error(`${this.id} output must use a separate buffer`);this.wordsPerRow=this.source.rowByteLength/p}getCommandNodes(e){return h(this,e,e.device.limits.maxComputeWorkgroupsPerDimension)}};function h(e,t,n){u(t,[e.source,e.indices],[e.output]);let r=[],a=l(t,[o(t,e.source,e.indices.length),e.indices]);for(let[o,[s,l]]of a.entries()){let u=i(e.id,l.length,f,n),p=0;for(let[n,i]of c(e.output).entries())i.length&&r.push(d(t,{id:a.length===1&&c(e.output).length===1?e.id:`${e.id}-${o}-${n}`,inputs:{sourceWords:s,indices:l},outputs:{outputWords:i},dispatch:u,source:_({source:s,indices:l,output:i,wordsPerRow:e.wordsPerRow,outputStart:p},u)})),p+=i.length}return r}function g(r,i){if(n(r.format)||e(r.format))throw Error(`${i} must use a fixed-width GPU data format`);let a=t(r.format);if(r.byteStride!==a.byteLength||r.rowByteLength!==a.byteLength||r.byteOffset%p!==0||r.rowByteLength%p!==0)throw Error(`${i} must be packed, uint32-aligned GPU data with 32-bit-word rows`)}function _(e,t){return`const INDEX_COUNT: u32 = ${e.indices.length}u;
const OUTPUT_LENGTH: u32 = ${e.output.length}u;
const WORDS_PER_ROW: u32 = ${e.wordsPerRow}u;
const SOURCE_OFFSET: u32 = ${a(e.source)}u;
const INDEX_OFFSET: u32 = ${a(e.indices)}u;
const OUTPUT_OFFSET: u32 = ${a(e.output)}u;
@group(0) @binding(0) var<storage, read> sourceWords: array<u32>;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read_write> outputWords: array<u32>;
@compute @workgroup_size(${f})
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${r(t,f)}
  if (index >= INDEX_COUNT) { return; }
  let destinationIndex = indices[INDEX_OFFSET + index];
  if (destinationIndex < ${e.outputStart}u || destinationIndex - ${e.outputStart}u >= OUTPUT_LENGTH) { return; }

  let sourceBase = SOURCE_OFFSET + index * WORDS_PER_ROW;
  let outputBase = OUTPUT_OFFSET + (destinationIndex - ${e.outputStart}u) * WORDS_PER_ROW;
  for (var word = 0u; word < WORDS_PER_ROW; word++) {
    outputWords[outputBase + word] = sourceWords[sourceBase + word];
  }
}`}export{h as n,m as t};