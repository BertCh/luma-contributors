import{t as e}from"./cell-construction-snapshot-BWI0c0_F.js";import{o as t,r as n}from"./analysis-validation-error-CvcPbFHS.js";import{i as r,t as i}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{m as a}from"./construction-snapshot-DoJVhTks.js";import{a as o,i as s,n as c,o as l,r as u}from"./graph-chunk-dispatch-DLy3DHz3.js";import{O as d,_ as f,j as p,u as m,v as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as _}from"./dggs-DHUGOOTR.js";import{t as v}from"./h3-neighbor-wgsl-DdYw-iG5.js";import{a as y}from"./gpu-point-to-cell-C0ltrvVT.js";var b=256,x=4294967295,S=16777216,C=class{props;id;estimatedCommandNodeCount;chunkPlan;recordChunks;constructor(t){this.props=t,t=e(t,[`id`,`cells`,`operation`,`output`]),this.props=t,this.id=t.id??`h3-cell-identities`;let r=this.id;n(r,[`directed-edges`,`vertices`].includes(t.operation),`operation must be 'directed-edges' or 'vertices'`),this.chunkPlan=u(r,{cells:t.cells}),f(r,`cells row count`,this.chunkPlan.totalLength,0);for(let e of this.chunkPlan.chunks)e.views.cells&&p(e.views.cells,[`uint32x2`],`${r} cells chunk ${e.chunkIndex}`),d(r,`cells chunk components`,e.length*2,x);let i={};if(i.identities=t.output?m(t.output):[],t.output){n(r,t.output.length===this.chunkPlan.totalLength*6,`output length must equal input rows * record stride`),n(r,i.identities.length===this.chunkPlan.chunks.length,`output must match input chunk topology`);for(let e of this.chunkPlan.chunks){let t=i.identities[e.chunkIndex];p(t,[`uint32x2`],`${r} identities chunk ${e.chunkIndex}`),n(r,t.length===e.length*6,`output chunk ${e.chunkIndex} length must equal input chunk rows * record stride`),d(r,`identities chunk components`,t.length*2,x)}}this.recordChunks=i,s(r,{output:t.output}),this.estimatedCommandNodeCount=+(this.chunkPlan.chunks.length>0)+this.chunkPlan.nonemptyChunkCount,h(r,this.estimatedCommandNodeCount),g(this.id,[t.output],[t.cells])}getCommandNodes(e){let{id:n,props:s}=this;d(n,`storage bindings`,3,e.device.limits.maxStorageBuffersPerShaderStage),l(e,n,this.chunkPlan),o(e,n,{output:s.output});let u=this.chunkPlan.chunks.map(t=>i(n,Math.max(t.length*6,1),b,e.device.limits.maxComputeWorkgroupsPerDimension)),{slots:f,nodes:p}=c(e,{id:`${n}-chunks`,plan:this.chunkPlan}),m,h=this.chunkPlan.chunks.filter(e=>e.length>0).map(e=>{let i={id:n,operation:`GPUH3CellIdentities`,variant:s.operation,invocationCount:e.length*6,bindings:[{name:`chunkParameters`,view:f[e.chunkIndex],type:`u32`,access:`read`},{name:`cells`,view:e.views.cells,type:`u32`,access:`read`},{name:`output`,view:this.recordChunks.identities[e.chunkIndex],type:`u32`,access:`read_write`}],declarations:`${_.source}\n${v}\n${w}`,body:`let row = index / 6u; let slot = index % 6u;
  let cell = vec2u(cells[cellsOffset + row * 2u + 1u], cells[cellsOffset + row * 2u]);
  var key = vec2u(0u);
  if (dggs_h3_is_valid_cell_id(cell)) {
    ${s.operation===`vertices`?`key = identityVertex(cell, slot);`:`let neighbor = cellTopologyH3Neighbor(cell, slot + 1u);
    if (any(neighbor != vec2u(0u))) { key = vec2u((cell.x & 0x80ffffffu) | 0x10000000u | ((slot + 1u) << 24u), cell.y); }`}
  }
  output[outputOffset + index * 2u] = key.y;
  output[outputOffset + index * 2u + 1u] = key.x;`},o=i.bindings.map((e,t)=>`@group(0) @binding(${t}) var<storage, ${e.access}> ${e.name}: array<${e.type}>;`).join(`
`),c={cells:2,output:12},l=i.bindings.filter(e=>e.name!==`chunkParameters`).map(e=>`let ${e.name}Offset = arrayLength(&${e.name}) - rowCount * ${c[e.name]}u;`).join(`
  `),d=m??`${o}
${i.declarations??``}
@compute @workgroup_size(${b})
fn main(@builtin(workgroup_id) workgroupId: vec3u,
  @builtin(num_workgroups) workgroupCount: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32) {
  let workgroupIndex = (workgroupId.z * workgroupCount.y + workgroupId.y) * workgroupCount.x + workgroupId.x;
  if (workgroupIndex >= ${S}u) { return; }
  let index = workgroupIndex * ${b}u + localInvocationIndex;
  let rowCount = chunkParameters[1];
  if (index >= rowCount * 6u) { return; }
  ${l}
  ${i.body}
}`;m=d;let p=i.bindings,h=i.operation,g=u[e.chunkIndex];return t({id:`${i.id}-${e.chunkIndex}`,resources:i.bindings.map(e=>({buffer:e.view,usage:e.access===`read`?`storage-read`:`storage-read-write`})),workload:{operation:i.operation,...i.variant?{variant:i.variant}:{},commandCount:1,maximumWorkgroupCount:g.x*g.y*g.z,maximumInvocationCount:e.length*6},compile:({device:e})=>{let t=new r(e,{id:h,source:d,shaderLayout:{bindings:p.map((e,t)=>({name:e.name,group:0,location:t,type:e.access===`read`?`read-only-storage`:`storage`}))}});return{encode:({computePass:e,getBuffer:n})=>t.dispatch(e,{bindings:Object.fromEntries(p.map(e=>[e.name,a(e.view,n)])),...g}),destroy:()=>t.destroy()}}})});return[...p,...h]}},w=`
const IDENTITY_FACE_BASE: array<i32, 540> = array<i32, 540>(${y.join(`,`)});
const IDENTITY_PENTAGONS: array<u32, 12> = array<u32,12>(4u,14u,24u,38u,49u,58u,63u,72u,83u,97u,107u,117u);
const IDENTITY_PENTAGON_FACES: array<u32, 60> = array<u32,60>(
4u,0u,2u,1u,3u, 6u,11u,2u,7u,1u, 5u,10u,1u,6u,0u, 7u,12u,3u,8u,2u,
9u,14u,0u,5u,4u, 8u,13u,4u,9u,3u, 11u,6u,15u,10u,16u, 12u,7u,16u,11u,17u,
10u,5u,19u,14u,15u, 13u,8u,17u,12u,18u, 14u,9u,18u,13u,19u, 15u,19u,17u,18u,16u);
fn identityLess(first: vec2u, second: vec2u) -> bool { return first.x < second.x || (first.x == second.x && first.y < second.y); }
fn identityRotations(cell: vec2u) -> u32 {
  let face = dggs_h3_get_center_face_ijk(cell).face;
  let base = dggs_h3_get_base_cell(cell);
  var rotations = 0u;
  for (var slot = 0u; slot < 27u; slot++) {
    let packed = IDENTITY_FACE_BASE[face * 27u + slot];
    if (packed >= 0 && (u32(packed) & 255u) == base) { rotations = u32(packed) >> 8u; break; }
  }
  if (dggs_h3_is_base_cell_pentagon(base)) {
    var pentagon = 0u;
    for (var slot = 0u; slot < 12u; slot++) { if (IDENTITY_PENTAGONS[slot] == base) { pentagon = slot; break; } }
    let faceIK = IDENTITY_PENTAGON_FACES[pentagon * 5u + 3u];
    let faceJK = IDENTITY_PENTAGON_FACES[pentagon * 5u + 1u];
    if (face != dggs_h3_get_base_cell_home(base).face && (base == 4u || base == 117u || face == faceIK)) { rotations = (rotations + 1u) % 6u; }
    let leading = dggs_h3_get_leading_non_zero_digit(cell);
    if (leading == 3u && face == faceIK) { rotations = (rotations + 5u) % 6u; }
    else if (leading == 5u && face == faceJK) { rotations = (rotations + 1u) % 6u; }
  }
  return rotations;
}
fn identityDirection(cell: vec2u, vertex: u32) -> u32 {
  let hexagon = array<u32,6>(6u,2u,3u,1u,5u,4u);
  let pentagon = array<u32,5>(6u,2u,3u,5u,4u);
  let rotation = identityRotations(cell);
  if (cellTopologyH3IsPentagon(cell)) { return pentagon[(vertex + rotation) % 5u]; }
  return hexagon[(vertex + rotation) % 6u];
}
fn identityVertexNumber(cell: vec2u, direction: u32) -> u32 {
  let hexagon = array<u32,7>(0u,3u,1u,2u,5u,4u,0u);
  let pentagon = array<u32,7>(0u,0u,1u,2u,4u,3u,0u);
  let rotation = identityRotations(cell);
  if (cellTopologyH3IsPentagon(cell)) { return (pentagon[direction] + 10u - rotation) % 5u; }
  return (hexagon[direction] + 6u - rotation) % 6u;
}
fn identityReverseDirection(cell: vec2u, destination: vec2u) -> u32 {
  for (var direction = 1u; direction <= 6u; direction++) {
    if (all(cellTopologyH3Neighbor(cell, direction) == destination)) { return direction; }
  }
  return 0u;
}
fn identityVertex(cell: vec2u, vertex: u32) -> vec2u {
  let count = select(6u, 5u, cellTopologyH3IsPentagon(cell));
  if (vertex >= count) { return vec2u(0u); }
  let left = cellTopologyH3Neighbor(cell, identityDirection(cell, vertex));
  let right = cellTopologyH3Neighbor(cell, identityDirection(cell, (vertex + count - 1u) % count));
  var owner = cell; var ownerVertex = vertex;
  if (identityLess(left, owner)) {
    owner = left;
    let ownerCount = select(6u, 5u, cellTopologyH3IsPentagon(owner));
    ownerVertex = (identityVertexNumber(owner, identityReverseDirection(owner, cell)) + 1u) % ownerCount;
  }
  if (identityLess(right, owner)) {
    owner = right; ownerVertex = identityVertexNumber(owner, identityReverseDirection(owner, cell));
  }
  return vec2u((owner.x & 0x80ffffffu) | 0x20000000u | (ownerVertex << 24u), owner.y);
}`;export{w as n,C as t};