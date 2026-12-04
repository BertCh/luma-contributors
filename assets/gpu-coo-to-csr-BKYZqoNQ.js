import{g as e,v as t,y as n}from"./construction-snapshot-DoJVhTks.js";import{n as r}from"./graph-vector-view-utils-yrbf6rx_.js";import{i,t as a}from"./gpu-chunk-utils-DgInFgjk.js";import{n as o,t as s}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{t as c}from"./gpu-elementwise-BHm61dT2.js";var l=class{id;props;constructor(e){this.id=e.id??`gpu-coo-to-csr`,this.props=e;for(let n of r(e.rowIndices))t(n,`${this.id} rowIndices`);for(let n of r(e.columnIndices))t(n,`${this.id} columnIndices`);for(let t of r(e.values))n(t,[`float32`],`${this.id} values`);for(let n of r(e.rowOffsets))t(n,`${this.id} rowOffsets`);for(let n of r(e.outputColumnIndices))t(n,`${this.id} outputColumnIndices`);for(let t of r(e.outputValues))n(t,[`float32`],`${this.id} outputValues`);let i=e.rowIndices.length;if(e.columnIndices.length!==i||e.values.length!==i)throw Error(`${this.id} COO arrays must have equal length`);if(!Number.isSafeInteger(e.rows)||e.rows<0||e.rows>=4294967295||i>4294967295)throw Error(`${this.id} rows must be a non-negative integer`);if(e.rowOffsets.length!==e.rows+1)throw Error(`${this.id} rowOffsets length must equal rows + 1`);if(e.outputColumnIndices.length!==i||e.outputValues.length!==i)throw Error(`${this.id} CSR entry outputs must have length nnz`)}getCommandNodes(t){let{rowIndices:n,columnIndices:l,values:u,rowOffsets:d,outputColumnIndices:f,outputValues:p}=this.props;i(t,[n,l,u],[d,f,p]);let m=[...new c({id:`${this.id}-copy-columns`,input:l,output:f,operation:`copy`}).getCommandNodes(t),...new c({id:`${this.id}-copy-values`,input:u,output:p,operation:`copy`}).getCommandNodes(t)],h=r(n).filter(e=>e.length),g=0;for(let[n,i]of r(d).entries()){if(!i.length)continue;let r=s(this.id,i.length,256,t.device.limits.maxComputeWorkgroupsPerDimension);for(let s=0;s<Math.max(1,h.length);s++){let c=h[s];m.push(a(t,{id:`${this.id}-offsets-${n}-${s}`,inputs:c?{rows:c}:{},outputs:{offsets:i},dispatch:r,source:`
${c?`@group(0) @binding(0) var<storage, read> rows: array<u32>;`:``}
@group(0) @binding(${+!!c}) var<storage, read_write> offsets: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) workgroupId: vec3u, @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${o(r,256)}
  if (index >= ${i.length}u) { return; }
  let targetRow = ${g}u + index;
  var low = 0u;
  ${c?`var high = ${c.length}u;
  loop {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    if (rows[${e(c)}u + middle] < targetRow) { low = middle + 1u; }
    else { high = middle; }
  }`:``}
  offsets[${e(i)}u + index] ${s?`+=`:`=`} low;
}`}))}g+=i.length}return m}};export{l as t};