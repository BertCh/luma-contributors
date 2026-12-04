import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,h as n}from"./construction-snapshot-DoJVhTks.js";import{n as r,t as i}from"./network-topology-D81-sX4w.js";import{o as a,s as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as s,D as c,O as l,_ as u,j as d,v as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as h}from"./define-run-CmSjKmXo.js";import{_ as g,a as _,f as v,h as y,i as b,m as x,p as S,r as C,v as w,y as T}from"./roads-B18-dw0U.js";import{ku as E}from"./entry-preview-BpX85BBF.js";var D=4096,O=4294967294,k=`GPUNetworkStronglyConnectedComponents`,A=256,j=4294967295,M=0,N=1,P=2,F=3,I=4,L=4,R=1,z=2,B=4,V=class{props;id;nodeCount;edgeCount;maximumIterations;estimatedCommandNodeCount;constructor(t){this.props=t,this.id=t.id??`network-strongly-connected-components`;let{id:n}=this,a=r(n,t.topology);this.nodeCount=a.nodeCount,this.edgeCount=a.edgeCount,this.maximumIterations=t.maximumIterations??256,u(n,`nodeCount`,this.nodeCount,1,O),u(n,`edgeCount`,this.edgeCount,0,O),u(n,`maximumIterations`,this.maximumIterations,1,D),this.estimatedCommandNodeCount=2+6*this.maximumIterations,f(n,this.estimatedCommandNodeCount);let o=[t.output.strongComponents,...Object.values(t.output.status)];for(let[r,i]of Object.entries({strongComponents:t.output.strongComponents,converged:t.output.status.converged,iterationCount:t.output.status.iterationCount,iterationLimitReached:t.output.status.iterationLimitReached})){d(i,[`uint32`],`${n} output.${r}`);let t=r===`strongComponents`?this.nodeCount:1;e(n,i.length===t,`output.${r} must hold exactly ${t} uint32 rows`)}e(n,new Set(o.map(e=>e.buffer)).size===o.length,`output strongComponents and status must use distinct buffers`),p(n,o,i(t.topology))}getCommandNodes(e){let{id:r,props:l,nodeCount:u,edgeCount:d}=this,f=l.output.strongComponents;c(r,e,[...i(l.topology),f,...Object.values(l.output.status)]);for(let[t,i]of Object.entries({offsets:l.topology.offsets,neighbors:l.topology.neighbors,strongComponents:f,...l.output.status}))s(e.device,r,`topology/output.${t}`,n(i).size,`reduce nodeCount or edgeCount to fit the device storage binding limit`);s(e.device,r,`color/flags scratch`,u*4,`reduce nodeCount to fit the device storage binding limit`);let p=[],m=t(e,`${r}-color`,`uint32`,u),h=t(e,`${r}-flags`,`uint32`,u),g=t(e,`${r}-control`,`uint32`,L),_=a(e,{id:`${r}-gate`,operation:k,shapes:[[u,A],[u,A],[u,A],[u,A]]}),v=_.armWGSL+`
`+[M,N,P,F].map(e=>`if (next != ${e}u) { dispatch[dispatchOffset + ${e*3}u] = 0u; }`).join(`
`),y=`const VERTEX_COUNT: u32 = ${u}u;
const CAPACITY: u32 = ${d}u;
const INVALID: u32 = ${j}u;
const FLAG_HAS_INPUT: u32 = ${R}u;
const FLAG_HAS_OUTPUT: u32 = ${z}u;
const FLAG_MARKED: u32 = ${B}u;`,b=[{name:`offsets`,view:l.topology.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:l.topology.neighbors,type:`u32`,access:`read`}],x={name:`output`,view:f,type:`atomic<u32>`,access:`read_write`},S={name:`color`,view:m,type:`atomic<u32>`,access:`read_write`},C={name:`flags`,view:h,type:`atomic<u32>`,access:`read_write`},w={name:`control`,view:g,type:`atomic<u32>`,access:`read_write`},T=`let first = min(offsets[offsetsOffset + index], CAPACITY);
  let last = min(offsets[offsetsOffset + index + 1u], CAPACITY);`,E=`if (atomicLoad(&output[outputOffset + index]) != INVALID) { return; }`,D=(t,n,r,i,a)=>{let s=r===void 0?void 0:_.getGate(r);p.push(o(e,{id:t,operation:k,variant:n,invocationCount:u,workgroupSize:A,bindings:i,declarations:y,body:a,...s&&{condition:{...s.condition,id:`${t}-gate`},extraResources:s.extraResources}}))};D(`${r}-initialize`,`initialize`,void 0,[x,S,C,w,{name:`dispatch`,view:_.view,type:`u32`,access:`read_write`}],`atomicStore(&output[outputOffset + index], INVALID);
  atomicStore(&color[colorOffset + index], index);
  atomicStore(&flags[flagsOffset + index], 0u);
  if (index == 0u) {
    atomicStore(&control[controlOffset], ${M}u);
    atomicStore(&control[controlOffset + 1u], 0u);
    atomicStore(&control[controlOffset + 2u], 0u);
    atomicStore(&control[controlOffset + 3u], 0u);
    let next = ${M}u;
    ${v}
  }`);for(let t=0;t<this.maximumIterations;t++){let n=`${r}-iteration-${t}`;D(`${n}-trim-mark`,`trim-mark`,M,[...b,x,C],`${E}
  ${T}
  var hasOutput = false;
  for (var slot = first; slot < last; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor >= VERTEX_COUNT || neighbor == index) { continue; }
    if (atomicLoad(&output[outputOffset + neighbor]) != INVALID) { continue; }
    hasOutput = true;
    atomicOr(&flags[flagsOffset + neighbor], FLAG_HAS_INPUT);
  }
  if (hasOutput) { atomicOr(&flags[flagsOffset + index], FLAG_HAS_OUTPUT); }`),D(`${n}-trim-remove`,`trim-remove`,M,[x,C,w],`${E}
  let previous = atomicAnd(&flags[flagsOffset + index], ~(FLAG_HAS_INPUT | FLAG_HAS_OUTPUT));
  if ((previous & (FLAG_HAS_INPUT | FLAG_HAS_OUTPUT)) != (FLAG_HAS_INPUT | FLAG_HAS_OUTPUT)) {
    atomicStore(&output[outputOffset + index], index);
    atomicStore(&control[controlOffset + 1u], 1u);
  } else {
    atomicAdd(&control[controlOffset + 2u], 1u);
  }`),D(`${n}-color`,`color`,N,[...b,x,S,w],`${E}
  ${T}
  let vertexColor = atomicLoad(&color[colorOffset + index]);
  for (var slot = first; slot < last; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor >= VERTEX_COUNT || neighbor == index) { continue; }
    if (atomicLoad(&output[outputOffset + neighbor]) != INVALID) { continue; }
    if (atomicMin(&color[colorOffset + neighbor], vertexColor) > vertexColor) {
      atomicStore(&control[controlOffset + 1u], 1u);
    }
  }`),D(`${n}-back`,`back`,P,[...b,x,S,C,w],`${E}
  if ((atomicLoad(&flags[flagsOffset + index]) & FLAG_MARKED) != 0u) { return; }
  ${T}
  let vertexColor = atomicLoad(&color[colorOffset + index]);
  var reachesRoot = vertexColor == index;
  for (var slot = first; slot < last && !reachesRoot; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor >= VERTEX_COUNT || neighbor == index) { continue; }
    reachesRoot = (atomicLoad(&flags[flagsOffset + neighbor]) & FLAG_MARKED) != 0u &&
      atomicLoad(&color[colorOffset + neighbor]) == vertexColor;
  }
  if (reachesRoot) {
    atomicOr(&flags[flagsOffset + index], FLAG_MARKED);
    atomicStore(&control[controlOffset + 1u], 1u);
  }`),D(`${n}-finalize`,`finalize`,F,[x,S,C,w],`${E}
  if ((atomicLoad(&flags[flagsOffset + index]) & FLAG_MARKED) != 0u) {
    atomicStore(&output[outputOffset + index], atomicLoad(&color[colorOffset + index]));
    atomicStore(&flags[flagsOffset + index], 0u);
  } else {
    atomicStore(&color[colorOffset + index], index);
    atomicAdd(&control[controlOffset + 2u], 1u);
  }`),p.push(o(e,{id:`${n}-controller`,operation:k,variant:`controller`,invocationCount:1,workgroupSize:2,bindings:[w,_.binding],body:`let phase = atomicLoad(&control[controlOffset]);
  if (phase == ${I}u) { return; }
  atomicAdd(&control[controlOffset + 3u], 1u);
  let changed = atomicLoad(&control[controlOffset + 1u]);
  let remaining = atomicLoad(&control[controlOffset + 2u]);
  var next = phase;
  if (phase == ${M}u) {
    if (remaining == 0u) { next = ${I}u; } else if (changed == 0u) { next = ${N}u; }
  } else if (phase == ${N}u) {
    if (changed == 0u) { next = ${P}u; }
  } else if (phase == ${P}u) {
    if (changed == 0u) { next = ${F}u; }
  } else if (phase == ${F}u) {
    next = select(${M}u, ${I}u, remaining == 0u);
  }
  atomicStore(&control[controlOffset], next);
  atomicStore(&control[controlOffset + 1u], 0u);
  atomicStore(&control[controlOffset + 2u], 0u);
  ${v}`}))}return p.push(o(e,{id:`${r}-publish`,operation:k,variant:`publish`,invocationCount:u,workgroupSize:A,bindings:[x,w,{name:`converged`,view:l.output.status.converged,type:`u32`,access:`read_write`},{name:`iterationCount`,view:l.output.status.iterationCount,type:`u32`,access:`read_write`},{name:`iterationLimitReached`,view:l.output.status.iterationLimitReached,type:`u32`,access:`read_write`}],body:`let finished = atomicLoad(&control[controlOffset]) == ${I}u;
  if (!finished) { atomicStore(&output[outputOffset + index], ${j}u); }
  if (index == 0u) {
    converged[convergedOffset] = select(0u, 1u, finished);
    iterationCount[iterationCountOffset] = atomicLoad(&control[controlOffset + 3u]);
    iterationLimitReached[iterationLimitReachedOffset] = select(1u, 0u, finished);
  }`})),p}},H=4294967294;function ee(e,t){let n=Math.max(1,Math.ceil(Math.log2(e))),r=Math.ceil(Math.log2(Math.max(t,2))),i=t+e*n,a=Math.ceil(Math.log2(Math.max(i,2))),o=n*(7+3*n),s=2*r,c=5*n,l=a*(7+3*a);return{treeLevels:n,edgeRounds:r,auxiliaryCount:i,componentRounds:a,estimatedCommandNodeCount:18+o+s+c+l}}function U(e,t,n,r,i){return new W(t,n,r,i).getCommandNodes(e)}var W=class{id;props;nodeCount;edgeCount;constructor(e,t,n,r){this.id=e,this.props=t,this.nodeCount=n,this.edgeCount=r}getCommandNodes(e){let{id:n,props:r,nodeCount:i,edgeCount:s}=this,{treeLevels:c,edgeRounds:l,auxiliaryCount:u,componentRounds:d}=ee(i,s),f=[],p=(r,i)=>t(e,`${n}-${r}`,`uint32`,Math.max(i,1)),m=(e,t)=>({name:e,view:t,type:`u32`,access:`read`}),h=(e,t,n=!1)=>({name:e,view:t,type:n?`atomic<u32>`:`u32`,access:`read_write`}),g=`const VERTEX_COUNT: u32 = ${i}u;
const EDGE_COUNT: u32 = ${s}u;
const LEVEL_COUNT: u32 = ${c}u;
const NONE: u32 = 0xffffffffu;`,_=(t,r,i,a,s=``,c)=>{f.push(o(e,{id:`${n}-${t}`,operation:`GPUNetworkStructure`,variant:t.replace(/-\d+/g,``),invocationCount:r,bindings:i,declarations:`${g}\n${s}`,body:a,...c}))},v=(t,r,i,o,s,c)=>{let l=p(`${t}-pending`,1),u=a(e,{id:`${n}-${t}-dispatch`,operation:`GPUNetworkStructure`,shapes:[[r]]});_(`${t}-seed`,1,[h(`pending`,l),...c?[m(`outerDispatch`,c)]:[]],c?`pending[pendingOffset] = select(0u, 1u, outerDispatch[outerDispatchOffset] != 0u);`:`pending[pendingOffset] = 1u;`);for(let e=0;e<i;e++)_(`${t}-gate-${e}`,1,[h(`pending`,l),u.binding],`
if (pending[pendingOffset] != 0u) { ${u.armWGSL} }
else { ${u.disarmWGSL} }
pending[pendingOffset] = 0u;`),_(`${t}-jump-${e}`,r,[m(`parents`,o),h(`scratch`,s),h(`pending`,l,!0)],`
let parent = parents[parentsOffset + index];
let ancestor = parents[parentsOffset + parent];
scratch[scratchOffset + index] = ancestor;
if (ancestor != parent) { atomicOr(&pending[pendingOffset], 1u); }`,``,u.getGate(0)),_(`${t}-copy-${e}`,r,[m(`scratch`,s),h(`parents`,o)],`parents[parentsOffset + index] = scratch[scratchOffset + index];`,``,u.getGate(0))},y=p(`sources`,s*2),b=p(`tree`,s),x=p(`components`,i),S=p(`parents`,i),C=p(`vertex-scratch`,i),w=p(`choices`,i),T=r.reverseEdgeSlots,E=[m(`offsets`,r.topology.offsets),m(`neighbors`,r.topology.neighbors)];_(`initialize-slots`,s,[m(`neighbors`,r.topology.neighbors),h(`sources`,y),h(`tree`,b)],`
sources[sourcesOffset + index * 2u] = NONE;
sources[sourcesOffset + index * 2u + 1u] = neighbors[neighborsOffset + index];
tree[treeOffset + index] = 0u;`),_(`initialize-vertices`,i,[m(`offsets`,r.topology.offsets),h(`sources`,y),h(`components`,x)],`
components[componentsOffset + index] = index;
let first = min(offsets[offsetsOffset + index], EDGE_COUNT);
let last = min(offsets[offsetsOffset + index + 1u], EDGE_COUNT);
for (var edge = first; edge < last; edge++) { sources[sourcesOffset + edge * 2u] = index; }`);let D=[m(`sources`,y),m(`reverse`,T)],O=`let source = sources[sourcesOffset + index * 2u];
let destination = sources[sourcesOffset + index * 2u + 1u];
let twin = reverse[reverseOffset + index];
if (source >= VERTEX_COUNT || destination >= VERTEX_COUNT || twin >= EDGE_COUNT || index > twin) { return; }`,k=p(`forest-pending`,1),A=a(e,{id:`${n}-forest-dispatch`,operation:`GPUNetworkStructure`,shapes:[[i],[s]]});_(`forest-seed`,1,[h(`pending`,k)],`pending[pendingOffset] = 1u;`);for(let e=0;e<c;e++)_(`forest-gate-${e}`,1,[h(`pending`,k),A.binding],`
if (pending[pendingOffset] != 0u) { ${A.armWGSL} }
else { ${A.disarmWGSL} }
pending[pendingOffset] = 0u;`),_(`forest-clear-${e}`,i,[m(`components`,x),h(`parents`,S),h(`choices`,w)],`
parents[parentsOffset + index] = components[componentsOffset + index];
choices[choicesOffset + index] = NONE;`,``,A.getGate(0)),_(`forest-choose-${e}`,s,[...D,m(`components`,x),h(`choices`,w,!0)],`
${O}
let first = components[componentsOffset + source];
let second = components[componentsOffset + destination];
if (first != second) {
  atomicMin(&choices[choicesOffset + first], index);
  atomicMin(&choices[choicesOffset + second], index);
}`,``,A.getGate(1)),_(`forest-hook-${e}`,s,[...D,m(`components`,x),m(`choices`,w),h(`tree`,b),h(`pending`,k,!0)],`
${O}
let first = components[componentsOffset + source];
let second = components[componentsOffset + destination];
if (first != second && (choices[choicesOffset + first] == index || choices[choicesOffset + second] == index)) {
  tree[treeOffset + index] = 1u;
  tree[treeOffset + twin] = 1u;
  atomicOr(&pending[pendingOffset], 1u);
}`,``,A.getGate(1)),_(`forest-link-${e}`,i,[m(`components`,x),m(`choices`,w),m(`sources`,y),h(`parents`,S)],`
let root = components[componentsOffset + index];
var parent = root;
if (root == index) {
  let edge = choices[choicesOffset + index];
  if (edge != NONE) {
    let first = components[componentsOffset + sources[sourcesOffset + edge * 2u]];
    let second = components[componentsOffset + sources[sourcesOffset + edge * 2u + 1u]];
    let neighbor = select(first, second, first == index);
    if (choices[choicesOffset + neighbor] != edge || index > neighbor) { parent = neighbor; }
  }
}
parents[parentsOffset + index] = parent;`,``,A.getGate(0)),v(`forest-compress-${e}`,i,c,S,C,A.view),_(`forest-publish-${e}`,i,[m(`parents`,S),h(`components`,x)],`components[componentsOffset + index] = parents[parentsOffset + index];`,``,A.getGate(0));let j=p(`successor`,s),M=p(`tour-minimum`,s),N=t(e,`${n}-edge-scratch`,`uint32`,s),P=p(`tour-distance`,s);_(`tour-clear`,s,[h(`successor`,j),h(`minimum`,M)],`
successor[successorOffset + index] = index;
minimum[minimumOffset + index] = index;`),_(`tour-link`,i,[m(`offsets`,r.topology.offsets),m(`tree`,b),m(`reverse`,T),h(`successor`,j)],`
var first = NONE; var previous = NONE;
let begin = min(offsets[offsetsOffset + index], EDGE_COUNT);
let end = min(offsets[offsetsOffset + index + 1u], EDGE_COUNT);
for (var edge = begin; edge < end; edge++) {
  if (tree[treeOffset + edge] == 0u) { continue; }
  if (first == NONE) { first = edge; }
  if (previous != NONE) { successor[successorOffset + reverse[reverseOffset + previous]] = edge; }
  previous = edge;
}
if (previous != NONE) { successor[successorOffset + reverse[reverseOffset + previous]] = first; }`);let F=j,I=N,L=M,R=P;for(let e=0;e<l;e++)_(`tour-minimum-${e}`,s,[m(`successor`,F),m(`minimum`,L),h(`nextSuccessor`,I),h(`nextMinimum`,R)],`
let next = successor[successorOffset + index];
nextSuccessor[nextSuccessorOffset + index] = successor[successorOffset + next];
nextMinimum[nextMinimumOffset + index] = min(minimum[minimumOffset + index], minimum[minimumOffset + next]);`),[F,I]=[I,F],[L,R]=[R,L];_(`tour-relink-clear`,s,[h(`successor`,j)],`successor[successorOffset + index] = index;`),_(`tour-relink`,i,[m(`offsets`,r.topology.offsets),m(`tree`,b),m(`reverse`,T),h(`successor`,j)],`
var first = NONE; var previous = NONE;
let begin = min(offsets[offsetsOffset + index], EDGE_COUNT);
let end = min(offsets[offsetsOffset + index + 1u], EDGE_COUNT);
for (var edge = begin; edge < end; edge++) {
  if (tree[treeOffset + edge] == 0u) { continue; }
  if (first == NONE) { first = edge; }
  if (previous != NONE) { successor[successorOffset + reverse[reverseOffset + previous]] = edge; }
  previous = edge;
}
if (previous != NONE) { successor[successorOffset + reverse[reverseOffset + previous]] = first; }`),F=j,I=N;let z=R,B=L;_(`tour-cut`,s,[h(`successor`,j),m(`minimum`,L),h(`distance`,z)],`
if (minimum[minimumOffset + index] == index) { successor[successorOffset + index] = index; distance[distanceOffset + index] = 0u; }
else { distance[distanceOffset + index] = 1u; }`);for(let e=0;e<l;e++)_(`tour-rank-${e}`,s,[m(`successor`,F),m(`distance`,z),h(`nextSuccessor`,I),h(`nextDistance`,B)],`
let next = successor[successorOffset + index];
nextSuccessor[nextSuccessorOffset + index] = successor[successorOffset + next];
nextDistance[nextDistanceOffset + index] = distance[distanceOffset + index] + distance[distanceOffset + next];`),[F,I]=[I,F],[z,B]=[B,z];let V=p(`ancestors`,i*c),H=p(`parent-edges`,i),U=p(`depth`,i);_(`tree-clear`,i,[h(`ancestors`,V),h(`parentEdges`,H),h(`depth`,U)],`
ancestors[ancestorsOffset + index] = index;
parentEdges[parentEdgesOffset + index] = NONE;
depth[depthOffset + index] = 0u;`),_(`tree-orient`,s,[...D,m(`tree`,b),m(`distance`,z),h(`ancestors`,V),h(`parentEdges`,H),h(`depth`,U)],`
${O}
if (tree[treeOffset + index] == 0u) { return; }
var child = source; var parent = destination;
if (distance[distanceOffset + index] > distance[distanceOffset + twin]) { child = destination; parent = source; }
ancestors[ancestorsOffset + child] = parent;
parentEdges[parentEdgesOffset + child] = index;
depth[depthOffset + child] = 1u;`);let W=p(`level-state`,1);_(`tree-level-seed`,1,[h(`levelState`,W)],`levelState[levelStateOffset] = 1u;`);for(let e=1;e<c;e++)_(`tree-lift-${e}`,i,[h(`ancestors`,V),m(`levelState`,W)],`
let level = levelState[levelStateOffset];
let previous = (level - 1u) * VERTEX_COUNT;
let next = level * VERTEX_COUNT;
let parent = ancestors[ancestorsOffset + previous + index];
ancestors[ancestorsOffset + next + index] = ancestors[ancestorsOffset + previous + parent];`),_(`tree-level-advance-${e}`,1,[h(`levelState`,W)],`levelState[levelStateOffset] += 1u;`);_(`depth-seed`,i,[m(`ancestors`,V),h(`parents`,S)],`parents[parentsOffset + index] = ancestors[ancestorsOffset + index];`);let te=p(`depth-scratch`,i),G=S,K=C,q=U,J=te;for(let e=0;e<c;e++)_(`depth-rank-${e}`,i,[m(`parents`,G),m(`depth`,q),h(`scratch`,K),h(`depthScratch`,J)],`
let parent = parents[parentsOffset + index];
scratch[scratchOffset + index] = parents[parentsOffset + parent];
depthScratch[depthScratchOffset + index] = depth[depthOffset + index] + depth[depthOffset + parent];`),[G,K]=[K,G],[q,J]=[J,q];let Y=p(`activeSegments`,i*c),X=p(`labels`,u),Z=p(`auxiliary-parents`,u),Q=p(`auxiliary-scratch`,u);_(`auxiliary-clear`,u,[h(`labels`,X)],`labels[labelsOffset + index] = index;`),_(`segments-clear`,i*c,[h(`activeSegments`,Y)],`activeSegments[activeSegmentsOffset + index] = 0u;`),_(`segments-seed`,i,[m(`parentEdges`,H),h(`labels`,X)],`
let edge = parentEdges[parentEdgesOffset + index];
if (edge != NONE) { labels[labelsOffset + EDGE_COUNT + index] = edge; }`);let ne=[...D,m(`tree`,b),m(`ancestors`,V),m(`depth`,q)],re=e=>`
${O}
if (source == destination || tree[treeOffset + index] != 0u) { return; }
var first = source; var second = destination;
if (depth[depthOffset + first] < depth[depthOffset + second]) { first = destination; second = source; }
let difference = depth[depthOffset + first] - depth[depthOffset + second];
for (var level = 0u; level < LEVEL_COUNT; level++) {
  if ((difference & (1u << level)) != 0u) {
    let segment = level * VERTEX_COUNT + first;
    ${e}
    first = ancestors[ancestorsOffset + segment];
  }
}
if (first == second) { return; }
for (var remaining = LEVEL_COUNT; remaining > 0u; remaining--) {
  let level = remaining - 1u;
  let firstAncestor = ancestors[ancestorsOffset + level * VERTEX_COUNT + first];
  let secondAncestor = ancestors[ancestorsOffset + level * VERTEX_COUNT + second];
  if (firstAncestor != secondAncestor) {
    { let segment = level * VERTEX_COUNT + first; ${e} }
    { let segment = level * VERTEX_COUNT + second; ${e} }
    first = firstAncestor; second = secondAncestor;
  }
}
{ let segment = first; ${e} }
{ let segment = second; ${e} }`;_(`cycles-activate`,s,[...ne,h(`activeSegments`,Y,!0)],re(`atomicStore(&activeSegments[activeSegmentsOffset + segment], 1u);`)),_(`segment-level-seed`,1,[h(`levelState`,W)],`levelState[levelStateOffset] = LEVEL_COUNT - 1u;`);for(let e=c-1;e>0;e--)_(`segments-activate-${e}`,i,[m(`ancestors`,V),h(`activeSegments`,Y,!0),m(`levelState`,W)],`
let level = levelState[levelStateOffset];
let segment = level * VERTEX_COUNT + index;
if (atomicLoad(&activeSegments[activeSegmentsOffset + segment]) != 0u) {
  let half = (level - 1u) * VERTEX_COUNT;
  let middle = ancestors[ancestorsOffset + half + index];
  atomicStore(&activeSegments[activeSegmentsOffset + half + index], 1u);
  atomicStore(&activeSegments[activeSegmentsOffset + half + middle], 1u);
}`),_(`segment-level-retreat-${e}`,1,[h(`levelState`,W)],`levelState[levelStateOffset] -= 1u;`);let ie=p(`auxiliary-pending`,1),$=a(e,{id:`${n}-auxiliary-dispatch`,operation:`GPUNetworkStructure`,shapes:[[u],[s],[i*c]]}),ae=(e,t)=>`{
let firstLabel = labels[labelsOffset + ${e}];
let secondLabel = labels[labelsOffset + ${t}];
if (firstLabel != secondLabel) {
  atomicMin(&choices[choicesOffset + firstLabel], secondLabel);
  atomicMin(&choices[choicesOffset + secondLabel], firstLabel);
  atomicOr(&pending[pendingOffset], 1u);
}}`;_(`auxiliary-seed`,1,[h(`pending`,ie)],`pending[pendingOffset] = 1u;`);for(let e=0;e<d;e++){_(`auxiliary-gate-${e}`,1,[h(`pending`,ie),$.binding],`
if (pending[pendingOffset] != 0u) { ${$.armWGSL} }
else { ${$.disarmWGSL} }
pending[pendingOffset] = 0u;`),_(`auxiliary-parents-${e}`,u,[h(`choices`,Q)],`choices[choicesOffset + index] = NONE;`,``,$.getGate(0));let t=[m(`labels`,X),h(`choices`,Q,!0),h(`pending`,ie,!0)];_(`cycles-hook-${e}`,s,[...ne,...t],re(ae(`index`,`EDGE_COUNT + segment`)),``,$.getGate(1)),_(`segments-hook-${e}`,i*c,[m(`activeSegments`,Y),m(`ancestors`,V),m(`parentEdges`,H),...t],`
if (activeSegments[activeSegmentsOffset + index] == 0u) { return; }
let level = index / VERTEX_COUNT;
let vertex = index % VERTEX_COUNT;
if (level == 0u) {
  let edge = parentEdges[parentEdgesOffset + vertex];
  if (edge != NONE) { ${ae(`EDGE_COUNT + index`,`edge`)} }
} else {
  let half = (level - 1u) * VERTEX_COUNT;
  let middle = ancestors[ancestorsOffset + half + vertex];
  ${ae(`EDGE_COUNT + index`,`EDGE_COUNT + half + vertex`)}
  ${ae(`EDGE_COUNT + index`,`EDGE_COUNT + half + middle`)}
}`,``,$.getGate(2)),_(`auxiliary-link-${e}`,u,[m(`labels`,X),m(`choices`,Q),h(`parents`,Z)],`
let root = labels[labelsOffset + index];
var parent = root;
if (root == index) {
  let neighbor = choices[choicesOffset + index];
  if (neighbor != NONE && (choices[choicesOffset + neighbor] != index || index > neighbor)) { parent = neighbor; }
}
parents[parentsOffset + index] = parent;`,``,$.getGate(0)),v(`auxiliary-compress-${e}`,u,d,Z,Q,$.view),_(`auxiliary-publish-${e}`,u,[m(`parents`,Z),h(`labels`,X)],`labels[labelsOffset + index] = parents[parentsOffset + index];`,``,$.getGate(0))}let oe=r.output.biconnectedComponents??p(`blocks`,s),se=p(`covered`,s);return _(`covered-clear`,s,[h(`covered`,se)],`covered[coveredOffset + index] = 0u;`),_(`covered-tree`,i,[m(`parentEdges`,H),m(`activeSegments`,Y),h(`covered`,se),m(`reverse`,T)],`
let edge = parentEdges[parentEdgesOffset + index];
if (edge != NONE) {
  let value = activeSegments[activeSegmentsOffset + index];
  covered[coveredOffset + edge] = value;
  covered[coveredOffset + reverse[reverseOffset + edge]] = value;
}`),_(`publish-blocks`,s,[...D,m(`labels`,X),h(`blocks`,oe),...r.output.bridges?[m(`tree`,b),m(`covered`,se),h(`bridges`,r.output.bridges)]:[]],`
let source = sources[sourcesOffset + index * 2u];
let destination = sources[sourcesOffset + index * 2u + 1u];
let twin = reverse[reverseOffset + index];
let valid = source < VERTEX_COUNT && destination < VERTEX_COUNT && twin < EDGE_COUNT;
var label = NONE;
if (valid) { label = labels[labelsOffset + min(index, twin)]; }
blocks[blocksOffset + index] = label;
${r.output.bridges?`bridges[bridgesOffset + index] = select(0u, 1u, valid && tree[treeOffset + index] != 0u && covered[coveredOffset + index] == 0u);`:``}`),r.output.articulationPoints&&_(`publish-articulation`,i,[...E,m(`blocks`,oe),h(`articulation`,r.output.articulationPoints)],`
var firstBlock = NONE; var articulationFlag = 0u;
let first = min(offsets[offsetsOffset + index], EDGE_COUNT);
let last = min(offsets[offsetsOffset + index + 1u], EDGE_COUNT);
for (var edge = first; edge < last; edge++) {
  let blockLabel = blocks[blocksOffset + edge];
  if (neighbors[neighborsOffset + edge] == index || blockLabel == NONE) { continue; }
  if (firstBlock == NONE) { firstBlock = blockLabel; }
  else if (blockLabel != firstBlock) { articulationFlag = 1u; }
}
articulation[articulationOffset + index] = articulationFlag;`),f}},te=12,G=9,K=2147483646,q=2147483646,J=1024,Y=65536,X=class{props;id;nodeCount;edgeCount;mode;strongComponentsMode;strongComponentsMaximumIterations;estimatedCommandNodeCount;constructor(t){this.props=t,this.id=t.id??`network-structure`,this.mode=t.mode??`auto`,e(this.id,this.mode===`auto`||this.mode===`parallel`||this.mode===`exact`,`mode must be 'auto', 'parallel' or 'exact'`),this.strongComponentsMaximumIterations=t.strongComponentsMaximumIterations??256,u(this.id,`strongComponentsMaximumIterations`,this.strongComponentsMaximumIterations,1,D);let n=r(this.id,t.topology);this.nodeCount=n.nodeCount,this.edgeCount=n.edgeCount,this.strongComponentsMode=this.mode===`auto`?this.nodeCount<=1024&&this.edgeCount<=65536?`exact`:`parallel`:this.mode;let{output:a}=t,o=!!(a.bridges||a.articulationPoints||a.biconnectedComponents);u(this.id,this.mode===`exact`?`nodeCount for exact SCC (use mode: 'auto' for automatic selection)`:`nodeCount`,this.nodeCount,1,this.mode===`exact`?J:K),u(this.id,this.mode===`exact`?`edgeCount for exact SCC (use mode: 'auto' for automatic selection)`:`edgeCount`,this.edgeCount,0,this.mode===`exact`?Y:q),e(this.id,Object.values(a).some(Boolean),`requires an output`);for(let[t,n]of Object.entries(a)){if(!n)continue;d(n,[`uint32`],`${this.id} ${t}`);let r=t===`strongComponents`||t===`articulationPoints`?this.nodeCount:this.edgeCount;e(this.id,n.length===r,`output.${t} must hold ${r} rows (one per ${r===this.nodeCount?`vertex`:`CSR slot`})`)}o&&(e(this.id,t.reverseEdgeSlots!==void 0,`reverseEdgeSlots is required for bridges, articulationPoints and biconnectedComponents`),d(t.reverseEdgeSlots,[`uint32`],`${this.id} reverseEdgeSlots`),e(this.id,t.reverseEdgeSlots.length===this.edgeCount,`reverseEdgeSlots must hold one row per CSR slot`));let s=t.strongComponentsStatus?Object.values(t.strongComponentsStatus):[];if(t.strongComponentsStatus){e(this.id,!!a.strongComponents,`strongComponentsStatus requires output.strongComponents`);for(let n of[`converged`,`iterationCount`,`iterationLimitReached`]){let r=t.strongComponentsStatus[n];d(r,[`uint32`],`${this.id} strongComponentsStatus.${n}`),e(this.id,r.length===1,`strongComponentsStatus.${n} must hold exactly one uint32 row`)}}let c=ee(this.nodeCount,this.edgeCount);o&&this.mode!==`exact`&&l(this.id,`edgeCount + nodeCount * treeLevels (auxiliaryCount)`,c.auxiliaryCount,H),this.estimatedCommandNodeCount=(a.strongComponents?this.strongComponentsMode===`exact`?2+ +!!t.strongComponentsStatus:2+6*this.strongComponentsMaximumIterations:0)+(o?this.mode===`exact`?1:c.estimatedCommandNodeCount:0),f(this.id,this.estimatedCommandNodeCount),m(this.id,{...a,...t.strongComponentsStatus});let h=[...Object.values(t.output),...s].filter(e=>e!==void 0).map(e=>e.buffer);e(this.id,new Set(h).size===h.length,`outputs must use distinct buffers`),p(this.id,[...Object.values(a),...s],[...i(t.topology),t.reverseEdgeSlots])}getCommandNodes(e){let{id:r,props:a,nodeCount:u,edgeCount:d}=this,{output:f,topology:p}=a;c(r,e,[...i(p),a.reverseEdgeSlots,...Object.values(f),...Object.values(a.strongComponentsStatus??{})]);for(let[t,i]of Object.entries({offsets:p.offsets,neighbors:p.neighbors,weights:p.weights,nodePositions:p.nodePositions,reverseEdgeSlots:a.reverseEdgeSlots,...f,...a.strongComponentsStatus}))i&&(l(r,`${t} buffer byteLength (maxBufferSize)`,i.buffer.byteLength,e.device.limits.maxBufferSize),s(e.device,r,t,n(i).size,`reduce nodeCount or edgeCount to fit the device storage binding limit`));let m=!!(f.bridges||f.articulationPoints||f.biconnectedComponents),h={controlAndDispatch:(f.strongComponents&&this.strongComponentsMode===`parallel`?te:m&&this.mode!==`exact`?G:1)*4,vertices:u*4,...f.strongComponents&&this.strongComponentsMode===`exact`?{reachable:u*u*4}:{},...m&&this.mode===`exact`?{traversal:u*6*4,stack:Math.max(d,1)*4}:{},...m&&this.mode!==`exact`?{endpointsAndTour:Math.max(d*2,1)*4,auxiliary:ee(u,d).auxiliaryCount*4}:{}};for(let[t,n]of Object.entries(h))l(r,`${t} scratch byteLength (maxBufferSize)`,n,e.device.limits.maxBufferSize),s(e.device,r,`${t} scratch`,n,`reduce nodeCount or edgeCount to fit the device storage binding limit`);let g=[];if(this.mode!==`exact`){if(f.strongComponents&&this.strongComponentsMode===`parallel`){let n=a.strongComponentsStatus??{converged:t(e,`${r}-strong-converged`,`uint32`,1),iterationCount:t(e,`${r}-strong-iteration-count`,`uint32`,1),iterationLimitReached:t(e,`${r}-strong-iteration-limit`,`uint32`,1)};g.push(...new V({id:`${r}-strong`,topology:p,maximumIterations:this.strongComponentsMaximumIterations,output:{strongComponents:f.strongComponents,status:n}}).getCommandNodes(e))}m&&g.push(...U(e,`${r}-resilience`,a,u,d))}let _=[{name:`offsets`,view:p.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:p.neighbors,type:`u32`,access:`read`}],v=`const NODE_COUNT: u32 = ${u}u; const EDGE_COUNT: u32 = ${d}u; const NONE: u32 = 0xffffffffu;`;if(f.strongComponents&&this.strongComponentsMode===`exact`){let n=t(e,`${r}-reachable`,`uint32`,u*u);g.push(o(e,{id:`${r}-reach`,operation:`GPUNetworkStructure`,variant:`reach`,invocationCount:u,bindings:[..._,{name:`reachable`,view:n,type:`u32`,access:`read_write`}],declarations:v,body:`var queue: array<u32, ${u}>;
  let base = reachableOffset + index * NODE_COUNT;
  for (var vertex = 0u; vertex < NODE_COUNT; vertex++) { reachable[base + vertex] = 0u; }
  reachable[base + index] = 1u; queue[0] = index;
  var head = 0u; var tail = 1u;
  while (head < tail) {
    let vertex = queue[head]; head++;
    let first = min(offsets[offsetsOffset + vertex], EDGE_COUNT);
    let last = min(offsets[offsetsOffset + vertex + 1u], EDGE_COUNT);
    for (var edge = first; edge < last; edge++) {
      let destination = neighbors[neighborsOffset + edge];
      if (destination < NODE_COUNT && reachable[base + destination] == 0u) {
        reachable[base + destination] = 1u; queue[tail] = destination; tail++;
      }
    }
  }`}),o(e,{id:`${r}-strong-components`,operation:`GPUNetworkStructure`,variant:`strong-components`,invocationCount:u,bindings:[{name:`reachable`,view:n,type:`u32`,access:`read`},{name:`labels`,view:f.strongComponents,type:`u32`,access:`read_write`}],declarations:v,body:`var label = index;
  for (var vertex = 0u; vertex < index; vertex++) {
    if (reachable[reachableOffset + index * NODE_COUNT + vertex] != 0u && reachable[reachableOffset + vertex * NODE_COUNT + index] != 0u) { label = vertex; break; }
  }
  labels[labelsOffset + index] = label;`}))}if(this.mode===`exact`&&a.reverseEdgeSlots&&(f.bridges||f.articulationPoints||f.biconnectedComponents)){let n=f.bridges??t(e,`${r}-bridges`,`uint32`,Math.max(d,1)),i=f.articulationPoints??t(e,`${r}-articulation`,`uint32`,u),s=f.biconnectedComponents??t(e,`${r}-blocks`,`uint32`,Math.max(d,1)),c=t(e,`${r}-edge-stack`,`uint32`,Math.max(d,1)),l=t(e,`${r}-traversal`,`uint32`,u*6);g.push(o(e,{id:`${r}-resilience`,operation:`GPUNetworkStructure`,variant:`resilience`,invocationCount:1,workgroupSize:2,bindings:[..._,{name:`reverse`,view:a.reverseEdgeSlots,type:`u32`,access:`read`},{name:`bridges`,view:n,type:`u32`,access:`read_write`},{name:`articulation`,view:i,type:`u32`,access:`read_write`},{name:`blocks`,view:s,type:`u32`,access:`read_write`},{name:`stack`,view:c,type:`u32`,access:`read_write`},{name:`traversal`,view:l,type:`u32`,access:`read_write`}],declarations:v,body:`for (var vertex = 0u; vertex < NODE_COUNT; vertex++) {
    traversal[traversalOffset + 5u * NODE_COUNT + vertex] = 0u;
    traversal[traversalOffset + 0u * NODE_COUNT + vertex] = NONE; traversal[traversalOffset + 2u * NODE_COUNT + vertex] = NONE; traversal[traversalOffset + 3u * NODE_COUNT + vertex] = NONE;
    traversal[traversalOffset + 4u * NODE_COUNT + vertex] = min(offsets[offsetsOffset + vertex], EDGE_COUNT);
    articulation[articulationOffset + vertex] = 0u;
  }
  for (var edge = 0u; edge < EDGE_COUNT; edge++) { bridges[bridgesOffset + edge] = 0u; blocks[blocksOffset + edge] = NONE; }
  var clock = 0u; var stackCount = 0u;
  for (var root = 0u; root < NODE_COUNT; root++) {
    if (traversal[traversalOffset + 0u * NODE_COUNT + root] != NONE) { continue; }
    var vertex = root; traversal[traversalOffset + 0u * NODE_COUNT + vertex] = clock; traversal[traversalOffset + 1u * NODE_COUNT + vertex] = clock; clock++;
    loop {
      let last = min(offsets[offsetsOffset + vertex + 1u], EDGE_COUNT);
      if (traversal[traversalOffset + 4u * NODE_COUNT + vertex] < last) {
        let edge = traversal[traversalOffset + 4u * NODE_COUNT + vertex]; traversal[traversalOffset + 4u * NODE_COUNT + vertex]++;
        let destination = neighbors[neighborsOffset + edge];
        let twin = reverse[reverseOffset + edge];
        if (destination >= NODE_COUNT || twin >= EDGE_COUNT) { continue; }
        if (destination == vertex) { blocks[blocksOffset + edge] = min(edge, twin); continue; }
        if (traversal[traversalOffset + 3u * NODE_COUNT + vertex] != NONE && edge == reverse[reverseOffset + traversal[traversalOffset + 3u * NODE_COUNT + vertex]]) { continue; }
        if (traversal[traversalOffset + 0u * NODE_COUNT + destination] == NONE) {
          stack[stackOffset + stackCount] = edge; stackCount++;
          traversal[traversalOffset + 5u * NODE_COUNT + vertex]++; traversal[traversalOffset + 2u * NODE_COUNT + destination] = vertex; traversal[traversalOffset + 3u * NODE_COUNT + destination] = edge;
          vertex = destination; traversal[traversalOffset + 0u * NODE_COUNT + vertex] = clock; traversal[traversalOffset + 1u * NODE_COUNT + vertex] = clock; clock++;
        } else if (traversal[traversalOffset + 0u * NODE_COUNT + destination] < traversal[traversalOffset + 0u * NODE_COUNT + vertex]) {
          stack[stackOffset + stackCount] = edge; stackCount++;
          traversal[traversalOffset + 1u * NODE_COUNT + vertex] = min(traversal[traversalOffset + 1u * NODE_COUNT + vertex], traversal[traversalOffset + 0u * NODE_COUNT + destination]);
        }
      } else {
        if (traversal[traversalOffset + 2u * NODE_COUNT + vertex] == NONE) {
          articulation[articulationOffset + vertex] = select(0u, 1u, traversal[traversalOffset + 5u * NODE_COUNT + vertex] > 1u); break;
        }
        let ancestor = traversal[traversalOffset + 2u * NODE_COUNT + vertex]; let treeEdge = traversal[traversalOffset + 3u * NODE_COUNT + vertex];
        traversal[traversalOffset + 1u * NODE_COUNT + ancestor] = min(traversal[traversalOffset + 1u * NODE_COUNT + ancestor], traversal[traversalOffset + 1u * NODE_COUNT + vertex]);
        if (traversal[traversalOffset + 1u * NODE_COUNT + vertex] > traversal[traversalOffset + 0u * NODE_COUNT + ancestor]) {
          bridges[bridgesOffset + treeEdge] = 1u;
          bridges[bridgesOffset + reverse[reverseOffset + treeEdge]] = 1u;
        }
        if (traversal[traversalOffset + 1u * NODE_COUNT + vertex] >= traversal[traversalOffset + 0u * NODE_COUNT + ancestor]) {
          if (traversal[traversalOffset + 2u * NODE_COUNT + ancestor] != NONE) { articulation[articulationOffset + ancestor] = 1u; }
          let end = stackCount; var label = NONE;
          loop {
            if (stackCount == 0u) { break; }
            stackCount--; let popped = stack[stackOffset + stackCount];
            label = min(label, min(popped, reverse[reverseOffset + popped]));
            if (popped == treeEdge) { break; }
          }
          for (var position = stackCount; position < end; position++) {
            let popped = stack[stackOffset + position]; blocks[blocksOffset + popped] = label;
            blocks[blocksOffset + reverse[reverseOffset + popped]] = label;
          }
        }
        vertex = ancestor;
      }
    }
  }`}))}return a.strongComponentsStatus&&this.strongComponentsMode===`exact`&&g.push(o(e,{id:`${r}-exact-status`,operation:`GPUNetworkStructure`,variant:`exact-status`,invocationCount:1,bindings:Object.entries(a.strongComponentsStatus).map(([e,t])=>({name:e,view:t,type:`u32`,access:`read_write`})),body:`converged[convergedOffset] = 1u; iterationCount[iterationCountOffset] = 1u; iterationLimitReached[iterationLimitReachedOffset] = 0u;`})),g}},Z=h({parameters:E,caption:`Bridges (roads whose loss disconnects), articulation points, strong components.`,createInputs:({random:e,world:t})=>({base:b(e,t),view:null}),build(e,t,n){let r=C(t.base,n.closures);t.view={network:r,slotSegments:_(r),cache:new Map};let{topology:i}=g(e,r),a=e.allocate(`bridges`,`uint32`,r.slotCount),o=e.allocate(`articulation-points`,`uint32`,r.nodeCount),s=e.allocate(`strong-components`,`uint32`,r.nodeCount);return e.graph.add(new X({topology:i,reverseEdgeSlots:e.upload(`reverse-slots`,`uint32`,r.reverseSlots).view,output:{bridges:a.view,articulationPoints:o.view,strongComponents:s.view}})),{outputs:{...w(e,r),slots:T(e,r),bridges:a,articulationPoints:o,strongComponents:s,cutSide:e.allocate(`cut-side`,`uint32`,r.nodeCount)}}},interaction:{kind:`probe`,hint:`hover a bridge`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,peek:r}){let i=r(n.bridges),a=t.view;if(!i||!a)return{readout:`bridges`};let{network:o,slotSegments:s,cache:c}=a,l=-1,u=1/0;for(let t=0;t<o.slotCount;t++){if(i[t]!==1)continue;let n=s[t*4],r=s[t*4+1],a=s[t*4+2]-n,o=s[t*4+3]-r,c=a*a+o*o||1,d=Math.min(1,Math.max(0,((e.x-n)*a+(e.y-r)*o)/c)),f=Math.hypot(e.x-n-a*d,e.y-r-o*d);f<u&&(u=f,l=t)}if(l<0)return{readout:`no bridges`};let d=Math.min(l,o.reverseSlots[l]),f=c.get(d);if(!f){let e=(e,t)=>{let n=new Uint8Array(o.nodeCount),r=[e];n[e]=1;for(let e=0;e<r.length;e++){let t=r[e];for(let e=o.offsets[t];e<o.offsets[t+1];e++){if(e===d||e===o.reverseSlots[d])continue;let t=o.neighbors[e];n[t]||(n[t]=1,r.push(t))}}return{seen:n,size:r.length,blocked:t}},t=e(o.slotSources[d],d),n=e(o.neighbors[d],d),r=t.size<=n.size?t:n,i=new Uint32Array(o.nodeCount).fill(4294967295);for(let e=0;e<i.length;e++)r.seen[e]&&(i[e]=0);f={cut:i,size:r.size},c.set(d,f)}return n.cutSide.write(f.cut),{glyphs:[{shape:`line`,from:[s[l*4],s[l*4+1]],to:[s[l*4+2],s[l*4+3]]}],readout:`bridge ${d} · loses ${f.size} intersections if closed`}}},draw:({outputs:e,values:t,theme:n})=>[S(e),t.output===0?y(e.slots,e.bridges,{radius:2.4,...v(n)}):x(e,t.output===1?e.articulationPoints:e.strongComponents,{radius:2.4}),{layer:`dots`,positions:e.nodes,values:e.cutSide,ramp:`categorical`,categories:[[...n.categories[2],1]],radius:6}]});export{Z as default};