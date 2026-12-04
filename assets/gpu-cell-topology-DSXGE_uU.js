import{t as e}from"./cell-construction-snapshot-BWI0c0_F.js";import{o as t,r as n}from"./analysis-validation-error-CvcPbFHS.js";import{i as r,t as i}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{m as a}from"./construction-snapshot-DoJVhTks.js";import{a as o,i as s,n as c,o as l,r as u}from"./graph-chunk-dispatch-DLy3DHz3.js";import{O as d,_ as f,j as p,u as m,v as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{_,g as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as y}from"./dggs-DHUGOOTR.js";import{d as b,r as x}from"./s2-hilbert-tables-D0rMRerU.js";import{t as S}from"./h3-neighbor-wgsl-DdYw-iG5.js";import{i as ee,n as C,t as w}from"./cell-topology-wgsl-BI5tZ44r.js";import{t as T}from"./s2-neighbor-wgsl-C-uO8POq.js";import{t as E}from"./s2-topology-wgsl-ByzVxuin.js";var D=256,O=4294967295,k=16777216,A=`GPUCellTopology`,j=4096;function M(e){return 3*e*(e+1)+1}function N(e,t){if(n(`GPUCellTopology`,[`quadbin`,`h3`,`s2`].includes(e),`family must be 'quadbin', 'h3' or 's2'`),t.type===`disk`||t.type===`ring`){let{k:n}=t;if(!Number.isInteger(n)||n<0||n>8)throw Error(`${t.type} k must be an integer in [0, 8]`);return t.type===`disk`?e===`h3`?M(n):e===`s2`?2*n*(n+1)+1:(2*n+1)**2:n===0?1:(e===`h3`?6:e===`s2`?4:8)*n}if(b(`GPUCellTopology`,e,t.resolution),t.type===`parent`)return 1;b(`GPUCellTopology`,e,t.inputResolution);let r=t.resolution-t.inputResolution;if(r<0)throw Error(`children resolution must not be below inputResolution`);let i=(e===`h3`?7:4)**r;if(i>4096)throw Error(`children stride ${i} exceeds ${j}; reduce the resolution depth`);return i}var P=class{id;props;stride;estimatedCommandNodeCount;chunkPlan;recordChunks;constructor(t){t=e(t,[`id`,`family`,[`operation`,[`type`,`k`,`resolution`,`inputResolution`]],`cells`,`wordOrder`,`mask`,[`output`,[`cells`,`distances`,`counts`]]]),this.id=t.id??`cell-topology`,this.props=t;let r=this.id;n(r,[`quadbin`,`h3`,`s2`].includes(t.family),`family must be 'quadbin', 'h3' or 's2'`),n(r,t.wordOrder===void 0||[`little-endian`,`high-low`].includes(t.wordOrder),`wordOrder must be 'little-endian' or 'high-low'`);try{this.stride=N(t.family,t.operation)}catch(e){throw Error(`${r} ${e.message}`)}let{output:i}=t;n(r,!i.distances||t.operation.type===`disk`,`output.distances is only available for the disk operation`),this.chunkPlan=u(r,{cells:t.cells,mask:t.mask,counts:i.counts}),f(r,`cells row count`,this.chunkPlan.totalLength);for(let e of this.chunkPlan.chunks)e.views.cells&&p(e.views.cells,[`uint32x2`],`${r} cells chunk ${e.chunkIndex}`),d(r,`cells chunk components`,e.length*2,O),e.views.mask&&p(e.views.mask,[`uint32`],`${r} mask chunk ${e.chunkIndex}`),d(r,`mask chunk components`,e.length,O),e.views.counts&&p(e.views.counts,[`uint32`],`${r} counts chunk ${e.chunkIndex}`),d(r,`counts chunk components`,e.length,O);let a={};if(a.outputCells=i.cells?m(i.cells):[],i.cells){n(r,i.cells.length===this.chunkPlan.totalLength*this.stride,`output.cells length must equal input rows * record stride`),n(r,a.outputCells.length===this.chunkPlan.chunks.length,`output.cells must match input chunk topology`);for(let e of this.chunkPlan.chunks){let t=a.outputCells[e.chunkIndex];p(t,[`uint32x2`],`${r} outputCells chunk ${e.chunkIndex}`),n(r,t.length===e.length*this.stride,`output.cells chunk ${e.chunkIndex} length must equal input chunk rows * record stride`),d(r,`outputCells chunk components`,t.length*2,O)}}if(a.distances=i.distances?m(i.distances):[],i.distances){n(r,i.distances.length===this.chunkPlan.totalLength*this.stride,`output.distances length must equal input rows * record stride`),n(r,a.distances.length===this.chunkPlan.chunks.length,`output.distances must match input chunk topology`);for(let e of this.chunkPlan.chunks){let t=a.distances[e.chunkIndex];p(t,[`uint32`],`${r} distances chunk ${e.chunkIndex}`),n(r,t.length===e.length*this.stride,`output.distances chunk ${e.chunkIndex} length must equal input chunk rows * record stride`),d(r,`distances chunk components`,t.length*1,O)}}this.recordChunks=a,s(r,t.output),this.estimatedCommandNodeCount=+(this.chunkPlan.chunks.length>0)+this.chunkPlan.nonemptyChunkCount,h(r,this.estimatedCommandNodeCount),g(r,[i.cells,i.distances,i.counts],[t.cells,t.mask])}getCommandNodes(e){let{id:n,props:s,stride:u}=this,{family:f,operation:p,output:m}=s;d(n,`storage bindings`,2+Number(!!s.mask)+Object.values(s.output).filter(Boolean).length,e.device.limits.maxStorageBuffersPerShaderStage),l(e,n,this.chunkPlan),o(e,n,{"output.cells":m.cells,"output.distances":m.distances});let h=s.operation.type===`children`?this.stride:1,g=this.chunkPlan.chunks.map(t=>i(n,Math.max(t.length*h,1),D,e.device.limits.maxComputeWorkgroupsPerDimension)),{slots:b,nodes:O}=c(e,{id:`${n}-chunks`,plan:this.chunkPlan}),j,P=this.chunkPlan.chunks.filter(e=>e.length>0).map(i=>{let o=f===`h3`,c=f===`s2`,l=[{name:`chunkParameters`,view:b[i.chunkIndex],type:`u32`,access:`read`},{name:`cells`,view:i.views.cells,type:`u32`,access:`read`},...s.mask?[{name:`rowMask`,view:i.views.mask,type:`u32`,access:`read`}]:[],{name:`outCells`,view:this.recordChunks.outputCells[i.chunkIndex],type:`u32`,access:`read_write`},...m.distances?[{name:`outDistances`,view:this.recordChunks.distances[i.chunkIndex],type:`u32`,access:`read_write`}]:[],...m.counts?[{name:`outCounts`,view:i.views.counts,type:`u32`,access:`read_write`}]:[]],d=Object.freeze(l.map(e=>Object.freeze(e))),O=p.type===`disk`||p.type===`ring`,P=O?p.k:0,F=O?o?M(P):N(f,{type:`disk`,k:P}):1,I=p.type===`parent`||p.type===`children`?p.resolution:0,L=p.type===`children`?p.inputResolution:0,R=p.type===`children`?p.resolution-L:0,z=o?`dggs_h3_get_resolution(key)`:c?`dggs_s2_get_level(key)`:`((key.x >> 20u) & 0x1fu)`,B=o?`dggs_h3_is_valid_cell_id(key)`:c?`dggs_s2_is_valid_cell_id(key)`:`cellIsValidQuadbin(key)`,V=`true`;p.type===`parent`?V=`${z} >= TARGET_RESOLUTION`:p.type===`children`&&(V=`${z} == INPUT_RESOLUTION`);let H=e=>`
  let words = vec2u(cells[cellsOffset + 2u * ${e}], cells[cellsOffset + 2u * ${e} + 1u]);
  let key = ${s.wordOrder===`high-low`?`words`:`words.yx`};
  var isValid = ${B} && ${V};
  ${s.mask?`isValid = isValid && rowMask[rowMaskOffset + ${e}] != 0u;`:``}`,U=(e,t,n)=>`
  outCells[outCellsOffset + 2u * ${e}] = ${t}.y;
  outCells[outCellsOffset + 2u * ${e} + 1u] = ${t}.x;
  ${m.distances?`outDistances[outDistancesOffset + ${e}] = ${n??`0u`};`:``}`,W;if(O)W=`${H(`index`)}
  var written = 0u;
  if (isValid) {
    written = ${o||c?`cellTopologyNeighborhood`:`cellTopologyQuadbinNeighborhood`}(key, ${p.type===`ring`});
  }
  for (var j = 0u; j < STRIDE; j++) {
    let slot = index * STRIDE + j;
    if (j < written) {${U(`slot`,`cellTopologyCells[j]`,`cellTopologyDistances[j]`)}
    } else {${U(`slot`,`vec2u(0u)`)}
    }
  }
  ${m.counts?`outCounts[outCountsOffset + index] = written;`:``}`;else if(p.type===`parent`){let e=o?`dggs_h3_get_parent(key, TARGET_RESOLUTION)`:c?`cellTopologyS2GetParent(key, TARGET_RESOLUTION)`:`cellTopologyQuadbinGetParent(key, TARGET_RESOLUTION)`;W=`${H(`index`)}
  var parent = vec2u(0u);
  if (isValid) {
    parent = ${e};
  }${U(`index`,`parent`)}
  ${m.counts?`outCounts[outCountsOffset + index] = select(0u, 1u, isValid);`:``}`}else{let e=o?`cellTopologyH3GetChild(key, TARGET_RESOLUTION, DEPTH, slotInRow)`:c?`cellTopologyS2GetChild(key, TARGET_RESOLUTION, DEPTH, slotInRow)`:`cellTopologyQuadbinGetChild(key, TARGET_RESOLUTION, DEPTH, slotInRow)`,t=o?`cellTopologyH3GetChildCount(key, DEPTH)`:`STRIDE`;W=`let row = index / STRIDE;
  let slotInRow = index % STRIDE;${H(`row`)}
  var child = vec2u(0u);
  if (isValid) {
    child = ${e};
  }${U(`index`,`child`)}
  ${m.counts?`if (slotInRow == 0u) {\n    outCounts[outCountsOffset + row] = select(0u, ${t}, isValid);\n  }`:``}`}let G={id:`${n}-topology`,operation:A,variant:`${f}-${p.type}`,bindings:d,invocationCount:i.length*h,declarations:`const STRIDE: u32 = ${u}u;
const CELL_TOPOLOGY_K: u32 = ${P}u;
const CELL_TOPOLOGY_CAPACITY: u32 = ${F}u;
const TARGET_RESOLUTION: u32 = ${I}u;
const INPUT_RESOLUTION: u32 = ${L}u;
const DEPTH: u32 = ${R}u;
${o||c?y.source:``}
${x}
${o?S:``}
${ee}
${o?C:``}
${c?`${T}\n${E}`:``}
${o||c?`
const CELL_TOPOLOGY_NEIGHBOR_COUNT: u32 = ${o?6:4}u;
fn cellTopologyNeighbor(cell: vec2u, direction: u32) -> vec2u {
  return ${o?`cellTopologyH3Neighbor(cell, direction + 1u)`:`s2Neighbor(cell, direction)`};
}
${w}`:``}`,body:W},K=G.bindings.map((e,t)=>`@group(0) @binding(${t}) var<storage, ${e.access}> ${e.name}: array<${e.type}>;`).join(`
`),q={cells:2,rowMask:1,outCells:u*2,outDistances:u*1,outCounts:1},J=G.bindings.filter(e=>e.name!==`chunkParameters`).map(e=>`let ${e.name}Offset = arrayLength(&${e.name}) - rowCount * ${q[e.name]}u;`).join(`
  `),Y=j??`${K}
${G.declarations??``}
@compute @workgroup_size(${D})
fn main(@builtin(workgroup_id) workgroupId: vec3u,
  @builtin(num_workgroups) workgroupCount: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32) {
  let workgroupIndex = (workgroupId.z * workgroupCount.y + workgroupId.y) * workgroupCount.x + workgroupId.x;
  if (workgroupIndex >= ${k}u) { return; }
  let index = workgroupIndex * ${D}u + localInvocationIndex;
  let rowCount = chunkParameters[1];
  if (index >= rowCount * ${h}u) { return; }
  ${J}
  ${G.body}
}`;j=Y;let X=Object.freeze({entryPoint:`main`,workgroupSize:Object.freeze([D,1,1]),bindings:Object.freeze(d.map((e,t)=>Object.freeze({name:e.name,group:0,location:t,type:e.access===`read`?`read-only-storage`:`storage`}))),source:Y}),Z=G.operation,Q=g[i.chunkIndex],$={id:`${G.id}-${i.chunkIndex}`,operation:Z,...G.variant?{variant:G.variant}:{},source:X.source,body:G.body,declarations:G.declarations,entryPoint:X.entryPoint,workgroupSize:X.workgroupSize,workgroups:[Q.x,Q.y,Q.z],invocationCount:i.length*h,constants:{},bindings:d,textures:[],indirect:!1};return _(e,$),t({id:`${G.id}-${i.chunkIndex}`,kernel:X,resources:d.map(e=>({buffer:e.view,usage:e.access===`read`?`storage-read`:`storage-read-write`})),workload:{operation:G.operation,...G.variant?{variant:G.variant}:{},commandCount:1,maximumWorkgroupCount:Q.x*Q.y*Q.z,maximumInvocationCount:i.length*h},compile:function t({device:n}){let i=new r(n,{id:Z,source:X.source,shaderLayout:{bindings:[...X.bindings]}});return v(e,$,t),{encode:({computePass:e,getBuffer:t})=>i.dispatch(e,{bindings:Object.fromEntries(d.map(e=>[e.name,a(e.view,t)])),...Q}),destroy:()=>i.destroy()}}})});return[...O,...P]}};export{N as n,P as t};