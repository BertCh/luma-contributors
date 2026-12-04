import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,n,r}from"./gpu-delaunay-tessellation-J8bZnw0d.js";import{n as i}from"./refinement-output-validation-o71PoGGY.js";import{t as a}from"./refinement-construction-snapshot-CjwlMh4N.js";import{a as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as s}from"./validate-outline-output-passes-BsmPd4Rg.js";import{i as c}from"./refinement-storage-validation-BWBLmr9Q.js";import{d as l}from"./construction-snapshot-DoJVhTks.js";import{_ as u,j as d,l as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as h}from"./triangle-edge-adjacency-CLP7FL47.js";import{i as g}from"./spatial-wgsl-point-helpers-DcOgpqmI.js";import{n as _}from"./point-observations-CeqP-hIo.js";import{j as v}from"./pointer-overlay-BrluZLp7.js";import{n as y}from"./define-run-CmSjKmXo.js";import{c as b,i as x,p as S,s as C}from"./pointer-support-0C5G28pV.js";import{s as w}from"./shape-segments-C12eHnty.js";import{Fd as T}from"./entry-preview-BpX85BBF.js";var E=256,D=class{id;props;constructor(t){this.id=t.id??`ratio-concave-hull`,t={...t,...t.spatialContext?{spatialContext:a(t.spatialContext)}:{},output:{...t.output,status:{...t.output.status}}},this.props=t;let n=r(t.positions.length);e({id:this.id,contributor:`GPURatioConcaveHull`},Number.isFinite(t.ratio)&&t.ratio>=0&&t.ratio<=1,`ratio must be finite and in [0, 1]; received ${String(t.ratio)}`,{code:`NUMBER_RANGE`,path:`ratio`,received:t.ratio,expected:{minimum:0,maximum:1}}),u(this.id,`maximumIterations`,t.maximumIterations??n,0),d(t.positions,[`float32x2`],`${this.id} positions`,{id:this.id,contributor:`GPURatioConcaveHull`}),d(t.output.triangles,[`uint32x3`],`${this.id} output.triangles`,{id:this.id,contributor:`GPURatioConcaveHull`}),d(t.output.boundaryEdges,[`uint32x2`],`${this.id} output.boundaryEdges`,{id:this.id,contributor:`GPURatioConcaveHull`});for(let[e,n]of[[`output.triangleValidity`,t.output.triangleValidity],[`output.edgeValidity`,t.output.edgeValidity],[`output.status.converged`,t.output.status.converged]])d(n,[`uint32`],`${this.id} ${e}`,{id:this.id,contributor:`GPURatioConcaveHull`});for(let e of[`triangles`,`triangleValidity`,`boundaryEdges`,`edgeValidity`]){let r=e===`triangles`||e===`triangleValidity`?n:n*3;i({id:this.id,contributor:`GPURatioConcaveHull`},`output.${e}`,t.output[e],r,`getDelaunayMaximumTriangleCount(positions.length)${r===n?``:` * 3`}`)}i({id:this.id,contributor:`GPURatioConcaveHull`},`output.status.converged`,t.output.status.converged,1,`one convergence scalar`),s(this.id,{...t.output,status:void 0,converged:t.output.status.converged},[[`triangleValidity`,`converged`],[`boundaryEdges`,`edgeValidity`],[`triangles`]]),p(this.id,f(t.output),[t.positions])}getCommandNodes(e){let{props:r,id:i}=this,{output:a}=r,s=a.triangles.length;o(e,i,Object.fromEntries([r.positions,...f(a)].map((e,t)=>[`binding.${t}`,e])));let u=t(e.device,i,r.positions.length);c(e,i,{delaunayTopology:u*16,adjacencyAndSort:s*3*4,work:(3*r.positions.length+s+4)*4});let d=l(e,`${i}-count`,`uint32`,1),p=l(e,`${i}-required`,`uint32`,1),_=l(e,`${i}-overflow`,`uint32`,1),v=l(e,`${i}-adjacency`,`uint32`,s*3),y=r.positions.length,b=l(e,`${i}-work`,`uint32`,3*y+s+4),x=[...new n({id:`${i}-delaunay`,positions:r.positions,spatialContext:r.spatialContext,output:{triangles:a.triangles,status:{count:d,requiredCount:p,overflow:_,converged:a.status.converged}}}).getCommandNodes(e)],S=`const CAPACITY: u32 = ${s}u;
fn triangle(row: u32) -> vec3u { return vec3u(triangles[trianglesOffset + row * 3u], triangles[trianglesOffset + row * 3u + 1u], triangles[trianglesOffset + row * 3u + 2u]); }`;return x.push(...h(e,{id:`${i}-adjacency`,operation:`GPURatioConcaveHull`,pointCount:y,triangles:a.triangles,triangleCount:d,adjacency:v}),m(e,{id:`${i}-validity`,operation:`GPURatioConcaveHull`,variant:`initial-validity`,invocationCount:s,bindings:[{name:`count`,view:d,type:`u32`,access:`read`},{name:`validity`,view:a.triangleValidity,type:`u32`,access:`read_write`}],body:`validity[validityOffset + index] = select(0u, 1u, index < count[countOffset]);`}),m(e,{id:`${i}-erode`,operation:`GPURatioConcaveHull`,variant:r.allowHoles?`ratio-erosion-holes`:`ratio-erosion`,invocationCount:E,workgroupSize:E,guardIndex:!1,bindings:[{name:`triangles`,view:a.triangles,type:`u32`,access:`read`},{name:`positions`,view:r.positions,type:`f32`,access:`read`},{name:`count`,view:d,type:`u32`,access:`read`},{name:`adjacency`,view:v,type:`u32`,access:`read`},{name:`validity`,view:a.triangleValidity,type:`u32`,access:`read_write`},{name:`converged`,view:a.status.converged,type:`u32`,access:`read_write`},{name:`work`,view:b,type:`atomic<u32>`,access:`read_write`}],declarations:`${S}
const VERTEX_COUNT: u32 = ${y}u;
const WORKGROUP_SIZE: u32 = ${E}u;
const BOUNDARY_BASE: u32 = 0u;
const MAXIMUM_BASE: u32 = ${y}u;
const WINNER_BASE: u32 = ${2*y}u;
const CANDIDATE_BASE: u32 = ${3*y}u;
const STATE_BASE: u32 = ${3*y+s}u;
const WINNER_MARK: u32 = 0xffffffffu;
override RATIO: f32;
override MAXIMUM_ITERATIONS: u32;
var<workgroup> stopFlag: u32;
var<workgroup> holeMode: u32;
var<workgroup> invalid: atomic<u32>;
var<workgroup> minimumBits: atomic<u32>;
var<workgroup> maximumBits: atomic<u32>;
${g(`point`,`positions`)}
fn isFiniteBits(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }
fn edgeLength(current: vec3u, edge: u32) -> f32 { return distance(point(current[edge]), point(current[(edge + 1u) % 3u])); }
fn exposed(row: u32, edge: u32) -> bool {
  let neighbor = adjacency[adjacencyOffset + row * 3u + edge];
  if (neighbor == 0xffffffffu) { return true; }
  return validity[validityOffset + neighbor] == 0u;
}
fn isBoundaryVertex(vertex: u32) -> bool { return atomicLoad(&work[workOffset + BOUNDARY_BASE + vertex]) != 0u; }
fn synchronize() { storageBarrier(); workgroupBarrier(); }
fn offerCandidate(row: u32, current: vec3u, size: f32, threshold: f32) {
  if (size > threshold) {
    let bits = bitcast<u32>(size);
    atomicStore(&work[workOffset + CANDIDATE_BASE + row], bits);
    for (var corner = 0u; corner < 3u; corner++) { atomicMax(&work[workOffset + MAXIMUM_BASE + current[corner]], bits); }
    atomicAdd(&work[workOffset + STATE_BASE + 2u], 1u);
  }
}`,constants:{RATIO:Math.fround(r.ratio),MAXIMUM_ITERATIONS:r.maximumIterations??s},body:`let lane = localInvocationIndex;
let triangleCount = min(count[countOffset], ${s}u);
if (lane == 0u) {
  stopFlag = select(0u, 1u, converged[convergedOffset] == 0u);
  atomicStore(&invalid, 0u); atomicStore(&minimumBits, 0x7f800000u); atomicStore(&maximumBits, 0u);
}
synchronize();
if (workgroupUniformLoad(&stopFlag) == 0u) {
  for (var vertex = lane; vertex < VERTEX_COUNT; vertex += WORKGROUP_SIZE) {
    let value = point(vertex);
    if (!isFiniteBits(value.x) || !isFiniteBits(value.y)) { atomicStore(&invalid, 1u); }
  }
  synchronize();
  for (var row = lane; row < triangleCount; row += WORKGROUP_SIZE) {
    let current = triangle(row);
    for (var edge = 0u; edge < 3u; edge++) {
      let edgeSize = edgeLength(current, edge);
      if (!isFiniteBits(edgeSize)) { atomicStore(&invalid, 1u); } else {
        atomicMin(&minimumBits, bitcast<u32>(edgeSize)); atomicMax(&maximumBits, bitcast<u32>(edgeSize));
      }
    }
  }
  synchronize();
  if (lane == 0u) {
    if (atomicLoad(&invalid) != 0u) { converged[convergedOffset] = 0u; stopFlag = 1u; }
    atomicStore(&work[workOffset + STATE_BASE + 1u], 0u);
  }
  synchronize();
  let minimumLength = bitcast<f32>(atomicLoad(&minimumBits));
  let threshold = minimumLength + RATIO * (bitcast<f32>(atomicLoad(&maximumBits)) - minimumLength);
  loop {
    if (workgroupUniformLoad(&stopFlag) != 0u) { break; }
    for (var vertex = lane; vertex < VERTEX_COUNT; vertex += WORKGROUP_SIZE) {
      atomicStore(&work[workOffset + BOUNDARY_BASE + vertex], 0u);
      atomicStore(&work[workOffset + MAXIMUM_BASE + vertex], 0u);
      atomicStore(&work[workOffset + WINNER_BASE + vertex], 0xffffffffu);
    }
    for (var row = lane; row < triangleCount; row += WORKGROUP_SIZE) { atomicStore(&work[workOffset + CANDIDATE_BASE + row], 0u); }
    if (lane == 0u) { atomicStore(&work[workOffset + STATE_BASE], 0u); atomicStore(&work[workOffset + STATE_BASE + 2u], 0u); }
    synchronize();
    // Count exposed edges per vertex: a vertex with a nonzero count lies on the current boundary.
    for (var row = lane; row < triangleCount; row += WORKGROUP_SIZE) {
      if (validity[validityOffset + row] == 0u) { continue; }
      let current = triangle(row);
      for (var edge = 0u; edge < 3u; edge++) {
        if (exposed(row, edge)) {
          atomicAdd(&work[workOffset + BOUNDARY_BASE + current[edge]], 1u);
          atomicAdd(&work[workOffset + BOUNDARY_BASE + current[(edge + 1u) % 3u]], 1u);
        }
      }
    }
    synchronize();
    // Border candidates: one exposed edge and an interior opposite vertex.
    for (var row = lane; row < triangleCount; row += WORKGROUP_SIZE) {
      if (validity[validityOffset + row] == 0u) { continue; }
      let current = triangle(row);
      var exposedCount = 0u; var exposedEdge = 0u;
      for (var edge = 0u; edge < 3u; edge++) { if (exposed(row, edge)) { exposedCount++; exposedEdge = edge; } }
      if (exposedCount == 1u && !isBoundaryVertex(current[(exposedEdge + 2u) % 3u])) {
        offerCandidate(row, current, edgeLength(current, exposedEdge), threshold);
      }
    }
    synchronize();
    if (lane == 0u) { holeMode = ${r.allowHoles?`select(0u, 1u, atomicLoad(&work[workOffset + STATE_BASE + 2u]) == 0u)`:`0u`}; }
    synchronize();
    if (workgroupUniformLoad(&holeMode) != 0u) {
      // No border candidate remains: seed holes from triangles whose three vertices are interior.
      for (var row = lane; row < triangleCount; row += WORKGROUP_SIZE) {
        if (validity[validityOffset + row] == 0u) { continue; }
        let current = triangle(row);
        if (isBoundaryVertex(current.x) || isBoundaryVertex(current.y) || isBoundaryVertex(current.z)) { continue; }
        offerCandidate(row, current, max(edgeLength(current, 0u), max(edgeLength(current, 1u), edgeLength(current, 2u))), threshold);
      }
      synchronize();
    }
    for (var row = lane; row < triangleCount; row += WORKGROUP_SIZE) {
      let bits = atomicLoad(&work[workOffset + CANDIDATE_BASE + row]);
      if (bits == 0u) { continue; }
      let current = triangle(row);
      if (atomicLoad(&work[workOffset + MAXIMUM_BASE + current.x]) == bits && atomicLoad(&work[workOffset + MAXIMUM_BASE + current.y]) == bits && atomicLoad(&work[workOffset + MAXIMUM_BASE + current.z]) == bits) {
        for (var corner = 0u; corner < 3u; corner++) { atomicMin(&work[workOffset + WINNER_BASE + current[corner]], row); }
      }
    }
    synchronize();
    for (var row = lane; row < triangleCount; row += WORKGROUP_SIZE) {
      if (atomicLoad(&work[workOffset + CANDIDATE_BASE + row]) == 0u) { continue; }
      let current = triangle(row);
      if (atomicLoad(&work[workOffset + WINNER_BASE + current.x]) == row && atomicLoad(&work[workOffset + WINNER_BASE + current.y]) == row && atomicLoad(&work[workOffset + WINNER_BASE + current.z]) == row) {
        atomicStore(&work[workOffset + CANDIDATE_BASE + row], WINNER_MARK);
        atomicAdd(&work[workOffset + STATE_BASE], 1u);
      }
    }
    synchronize();
    if (lane == 0u) {
      let winners = atomicLoad(&work[workOffset + STATE_BASE]);
      let removals = atomicLoad(&work[workOffset + STATE_BASE + 1u]);
      if (winners == 0u) { stopFlag = 1u; }
      else if (removals + winners > MAXIMUM_ITERATIONS) { converged[convergedOffset] = 0u; stopFlag = 1u; }
      else { atomicStore(&work[workOffset + STATE_BASE + 1u], removals + winners); }
    }
    synchronize();
    if (workgroupUniformLoad(&stopFlag) == 0u) {
      for (var row = lane; row < triangleCount; row += WORKGROUP_SIZE) {
        if (atomicLoad(&work[workOffset + CANDIDATE_BASE + row]) == WINNER_MARK) { validity[validityOffset + row] = 0u; }
      }
    }
    synchronize();
  }
}`}),m(e,{id:`${i}-boundary`,operation:`GPURatioConcaveHull`,variant:`boundary`,invocationCount:s*3,bindings:[{name:`triangles`,view:a.triangles,type:`u32`,access:`read`},{name:`adjacency`,view:v,type:`u32`,access:`read`},{name:`validity`,view:a.triangleValidity,type:`u32`,access:`read`},{name:`edges`,view:a.boundaryEdges,type:`u32`,access:`read_write`},{name:`edgeValidity`,view:a.edgeValidity,type:`u32`,access:`read_write`}],declarations:S,body:`let row = index / 3u; let edge = index % 3u; let current = triangle(row);
let neighbor = adjacency[adjacencyOffset + index];
var boundary = validity[validityOffset + row] != 0u;
if (neighbor != 0xffffffffu && validity[validityOffset + neighbor] != 0u) { boundary = false; }
edges[edgesOffset + index * 2u] = current[edge]; edges[edgesOffset + index * 2u + 1u] = current[(edge + 1u) % 3u];
edgeValidity[edgeValidityOffset + index] = select(0u, 1u, boundary);`})),x}},O=1e6,k=[.06,.12,.2,.4,1],A=y({parameters:T,caption:`The boundary of a sample of earthquake epicenters, tightened by the edge-length ratio.`,buildCache:5,createInputs:({seed:e,world:t})=>({seed:e,world:t,guard:x()}),build(e,t,n){let i=v(t.seed),{positions:a}=_(i,t.world,n.eventCount),o=e.upload(`points`,`float32x2`,a),s=r(n.eventCount),c=e.allocate(`boundary-edges`,`uint32x2`,s*3),l=e.allocate(`edge-validity`,`uint32`,s*3);e.graph.add(new D({positions:o.view,ratio:n.ratio,output:{triangles:e.allocate(`triangles`,`uint32x3`,s).view,triangleValidity:e.allocate(`triangle-validity`,`uint32`,s).view,boundaryEdges:c.view,edgeValidity:l.view,status:{converged:e.allocate(`converged`,`uint32`,1).view}}}));let u=e.allocate(`hull`,`float32x4`,s*3);return w(e,{id:`hull-segments`,invocationCount:s*3,bindings:[{name:`points`,buffer:o,access:`read`},{name:`edges`,buffer:c,access:`read`},{name:`validity`,buffer:l,access:`read`},{name:`hull`,buffer:u,access:`read_write`}],body:`let isBoundary = validity[validityOffset + index] != 0u;
  let startNode = edges[edgesOffset + index * 2u];
  let endNode = edges[edgesOffset + index * 2u + 1u];
  let base = hullOffset + index * 4u;
  hull[base] = select(${O}, points[pointsOffset + startNode * 2u], isBoundary);
  hull[base + 1u] = select(${O}, points[pointsOffset + startNode * 2u + 1u], isBoundary);
  hull[base + 2u] = select(${O}, points[pointsOffset + endNode * 2u], isBoundary);
  hull[base + 3u] = select(${O}, points[pointsOffset + endNode * 2u + 1u], isBoundary);`}),{outputs:{points:o,hull:u}}},interaction:{kind:`level`,hint:`tighten the hull`,rest:[C(k.indexOf(.2),1,k.length),.5],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=b(e.unitX,1,k.length),s=k[o],c=S(t.guard,String(r.ratio),a(n.hull)),l=0;if(c)for(let e=0;e<c.length;e+=4)c[e]<O/2&&l++;let u=.05,[d,f]=[i.width*.1,i.width*.9],p=[{shape:`line`,from:[d,u],to:[f,u]}];return k.forEach((e,t)=>{let n=d+C(t,1,k.length)/1*(f-d);p.push({shape:`line`,from:[n,.035],to:[n,.065]})}),p.push({shape:`dot`,at:[d+C(o,1,k.length)*(f-d),u]}),{settle:{ratio:s},glyphs:p,readout:s===r.ratio?`ratio ${s.toFixed(2)} · ${c?l:`...`} boundary edges`:`ratio ${r.ratio.toFixed(2)} -> ${s.toFixed(2)}`}}},draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.points,radius:3},{layer:`lines`,segments:e.hull,color:[1,.6,.2,1],radius:2.4}]});export{A as default};