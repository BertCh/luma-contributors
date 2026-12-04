import{_ as e,h as t,o as n,p as r,v as i}from"./analysis-validation-error-CvcPbFHS.js";import{i as a,n as o,t as s}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{g as c,h as l,m as u,p as d,v as f}from"./construction-snapshot-DoJVhTks.js";import{n as p,t as m}from"./graph-vector-view-utils-yrbf6rx_.js";import{n as h}from"./gpu-command-dispatch-metadata-DJKMHSaj.js";var g=256,_=Uint32Array.BYTES_PER_ELEMENT,v=class{id;source;indices;output;wordsPerRow;constructor(e){this.id=e.id??`gpu-gather`,this.source=e.source,this.indices=e.indices,this.output=e.output;for(let e of p(this.indices))f(e,`${this.id} indices`);for(let e of[this.source,this.output])for(let t of p(e))b(t,this.id,e===this.output);if(this.source.format!==this.output.format)throw Error(`${this.id} source and output must use the same format`);if(this.output.length<this.indices.length)throw Error(`${this.id} output must contain at least indices.length rows`);let n=new Set([...p(this.source).map(e=>e.buffer),...p(this.indices).map(e=>e.buffer)]);if(p(this.output).some(e=>n.has(e.buffer)))throw Error(`${this.id} output must use a separate buffer`);this.wordsPerRow=t(this.source.format).byteLength/_}getCommandNodes(e){return y(e,this)}};function y(e,t,i=0,o=`GPUGather`){let c=[];for(let n of[t.source,t.indices,t.output])for(let r of p(n))if(r.buffer.graph!==e)throw Error(`${t.id} views must belong to the target graph`);if(t.indices.length===0)return c;let f=d(e,t.output,t.indices.length),v=m(e,[t.indices,f]),y=r(p(t.source)).filter(e=>e.length),b=y.length?y:[void 0];for(let[r,[d,f]]of v.entries()){let p=s(o,d.length,g,e.device.limits.maxComputeWorkgroupsPerDimension);for(let[s,m]of b.entries()){let y=m?.data;for(let t of[f,...y?[y,d]:[]])if(l(t).size>e.device.limits.maxStorageBufferBindingSize)throw Error(`Active chunks must fit a storage binding`);let S=v.length===1&&b.length===1?t.id:`${t.id}-span-${r}-source-${s}`,C=x({source:y,sourceOffset:m?.offset??0,indices:d,output:f,wordsPerRow:t.wordsPerRow,initialize:s===0,invalidValue:i,dispatchLayout:p});c.push(h(n({id:S,workload:{operation:o,commandCount:1,maximumWorkgroupCount:p.x*p.y*p.z,maximumInvocationCount:p.x*p.y*p.z*g,readByteLength:y?d.length*(_+y.rowByteLength):0,writeByteLength:d.length*f.rowByteLength},resources:[...y?[{buffer:y,usage:`storage-read`},{buffer:d,usage:`storage-read`}]:[],{buffer:f,usage:`storage-write`}],compile:({device:e})=>{let t=new a(e,{id:S,source:C,shaderLayout:{bindings:[{name:`outputWords`,type:`storage`,group:0,location:0},...y?[{name:`sourceWords`,type:`read-only-storage`,group:0,location:1},{name:`indices`,type:`read-only-storage`,group:0,location:2}]:[]]}});return{encode:({computePass:e,getBuffer:n})=>{let r={outputWords:u(f,n)};y&&(r.sourceWords=u(y,n),r.indices=u(d,n)),t.dispatch(e,{bindings:r,x:p.x,y:p.y,z:p.z})},destroy:()=>t.destroy()}}}),[p.x,p.y,p.z]))}}return c}function b(n,r,a){if(i(n.format)||e(n.format))throw Error(`${r} must use a fixed-width GPU data format`);let o=t(n.format);if((a?n.byteStride!==o.byteLength:n.byteStride<o.byteLength||n.byteStride%_!==0)||n.rowByteLength!==o.byteLength||n.byteOffset%_!==0||n.rowByteLength%_!==0)throw Error(`${r} must be packed, uint32-aligned GPU data with 32-bit-word rows`)}function x(e){let{source:t,indices:n,output:r,wordsPerRow:i,initialize:a,invalidValue:s,dispatchLayout:l}=e;return`const INDEX_COUNT: u32 = ${n.length}u;
const WORDS_PER_ROW: u32 = ${i}u;
const OUTPUT_OFFSET: u32 = ${c(r)}u;
@group(0) @binding(0) var<storage, read_write> outputWords: array<u32>;
${t?`
const SOURCE_LENGTH: u32 = ${t.length}u;
const SOURCE_ROW_OFFSET: u32 = ${e.sourceOffset}u;
const SOURCE_OFFSET: u32 = ${c(t)}u;
const INDEX_OFFSET: u32 = ${c(n)}u;
@group(0) @binding(1) var<storage, read> sourceWords: array<u32>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
`:``}
@compute @workgroup_size(${g})
fn main(
  @builtin(workgroup_id) workgroupId: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32
) {
  ${o(l,g)}
  if (index >= INDEX_COUNT) { return; }
  let outputBase = OUTPUT_OFFSET + index * WORDS_PER_ROW;
${t?`
  let sourceIndex = indices[INDEX_OFFSET + index];
  if (sourceIndex >= SOURCE_ROW_OFFSET && sourceIndex - SOURCE_ROW_OFFSET < SOURCE_LENGTH) {
    let sourceBase = SOURCE_OFFSET + (sourceIndex - SOURCE_ROW_OFFSET) * ${t.byteStride/_}u;
    for (var word = 0u; word < WORDS_PER_ROW; word++) {
      outputWords[outputBase + word] = sourceWords[sourceBase + word];
    }
    return;
  }
`:``}
${a?`
  for (var word = 0u; word < WORDS_PER_ROW; word++) {
    outputWords[outputBase + word] = ${s}u;
  }
`:``}
}`}export{y as n,v as t};