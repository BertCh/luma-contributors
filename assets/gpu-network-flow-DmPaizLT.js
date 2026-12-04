import{n as e,t}from"./network-optimization-bindings-BSRseo5d.js";import{r as n}from"./analysis-validation-error-CvcPbFHS.js";import{d as r,h as i,n as a,r as o,t as s}from"./construction-snapshot-DoJVhTks.js";import{n as c,t as l}from"./network-topology-D81-sX4w.js";import{t as u}from"./gpu-scan-DYqXBYCv.js";import{C as d,_ as f,j as p,r as m,v as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as g,m as _,o as v,s as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as b}from"./uint64-wgsl-j3I60ZlC.js";import{a as x,i as S,n as C,o as w,r as T,s as E,t as D}from"./network-flow-limits-Bpty5j1Q.js";import{n as O,r as k,t as A}from"./network-optimization-status-CyhA5_V_.js";import{rt as j}from"./dist-DkmyNt-b.js";var M=4096,N=4096;function P(e,t,n,i){let{state:a,offsets:o,arcs:s,records:c,maximumRounds:l}=i,u=n.nodeCount,d=n.edges.length,f=!!n.costs,p=f?n.maximumCostPhases??3:n.maximumRelabels??3,m=f?2:1,h=(n,i)=>r(e,`${t}-${n}`,`uint32`,i),_=[h(`height-first`,u*m),h(`height-second`,u*m)],b=h(`excess`,u*m),x=h(`phase-increments`,Math.max(d,1)),S=h(`previous-flow`,Math.max(d,1)),C=(e,t)=>g(e,t),w=(e,t)=>g(e,t,`read_write`),T=(e,t)=>g(e,t,`atomic`),E=v(e,{id:`${t}-push-relabel-dispatch`,operation:`GPUNetworkFlow`,shapes:[[u],[d]]}),D=(n,r,i,a,o)=>y(e,{id:`${t}-${n}`,operation:`GPUNetworkFlow`,variant:f?`primal-dual`:`push-relabel`,invocationCount:r,bindings:i,declarations:`const NONE: u32 = 0xffffffffu;`,body:a,...o===void 0?{}:E.getGate(o)}),O=[];for(let e=0;e<=p;e++){let t=`relabel-${e}`;O.push(D(`${t}-start`,1,[w(`state`,a),E.binding],`
state[stateOffset + 18u] = 0u;
state[stateOffset + 6u] = state[stateOffset];
if (state[stateOffset] != 0u) {
  state[stateOffset + 5u] = 0u; state[stateOffset + 7u] = 0u; state[stateOffset + 17u] = 0u;
  ${E.armWGSL}
} else { ${E.disarmWGSL} }`)),O.push(D(`${t}-initialize-height`,u,[C(`state`,a),w(`height`,_[0])],`
${f?`height[heightOffset + 2u * index] = bitcast<u32>(select(0x7fffffff, 0, index == state[stateOffset + 15u]));
height[heightOffset + 2u * index + 1u] = select(NONE, 0u, index == state[stateOffset + 15u]);`:`height[heightOffset + index] = select(NONE, 0u, index == state[stateOffset + 15u]);`}`,0));for(let e=0;e<l;e++){let r=_[e%2],i=_[1-e%2];O.push(D(`${t}-bfs-${e}`,u,[C(`offsets`,o),C(`arcs`,s),C(`records`,c),C(`flow`,n.output.flow),C(`inputHeight`,r),w(`outputHeight`,i),T(`state`,a)],`
${f?`var distance = bitcast<i32>(inputHeight[inputHeightOffset + 2u * index]);
var hops = inputHeight[inputHeightOffset + 2u * index + 1u];
let originalDistance = distance; let originalHops = hops;`:`var distance = inputHeight[inputHeightOffset + index];
let originalDistance = distance;`}
for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
  let arc = arcs[arcsOffset + slot]; let edge = arc / 2u; let reverse = (arc & 1u) != 0u;
  let amount = flow[flowOffset + edge]; let capacity = records[recordsOffset + 4u * edge + 2u];
  if ((!reverse && amount == capacity) || (reverse && amount == 0u)) { continue; }
  let neighbor = records[recordsOffset + 4u * edge + select(1u, 0u, reverse)];
  ${f?`let neighborDistance = bitcast<i32>(inputHeight[inputHeightOffset + 2u * neighbor]);
  if (neighborDistance == 0x7fffffff) { continue; }
  let unitCost = i32(records[recordsOffset + 4u * edge + 3u]);
  let candidate = neighborDistance + select(unitCost, -unitCost, reverse);
  let candidateHops = inputHeight[inputHeightOffset + 2u * neighbor + 1u] + 1u;
  if (candidate < distance || (candidate == distance && candidateHops < hops)) {
    distance = candidate; hops = candidateHops;
  }`:`let neighborDistance = inputHeight[inputHeightOffset + neighbor];
  if (neighborDistance != NONE) { distance = min(distance, neighborDistance + 1u); }`}
}
${f?`outputHeight[outputHeightOffset + 2u * index] = bitcast<u32>(distance);
outputHeight[outputHeightOffset + 2u * index + 1u] = hops;
if (distance != originalDistance || hops != originalHops) { atomicOr(&state[stateOffset + 5u], 1u); }`:`outputHeight[outputHeightOffset + index] = distance;
if (distance != originalDistance) { atomicOr(&state[stateOffset + 5u], 1u); }`}`,0)),O.push(D(`${t}-bfs-control-${e}`,1,[w(`state`,a),E.binding],`
if (state[stateOffset + 6u] == 0u) { return; }
state[stateOffset + 7u] = 1u - state[stateOffset + 7u];
if (state[stateOffset + 5u] == 0u) {
  state[stateOffset + 6u] = 0u; state[stateOffset + 17u] = 1u; ${E.disarmWGSL}
}
state[stateOffset + 5u] = 0u;`))}O.push(D(`${t}-normalize`,u,[C(`state`,a),C(`first`,_[0]),C(`second`,_[1]),w(`excess`,b)],`
if (state[stateOffset] == 0u) { return; }
${f?`excess[excessOffset + 2u * index] = select(first[firstOffset + 2u * index], second[secondOffset + 2u * index], state[stateOffset + 7u] != 0u);
excess[excessOffset + 2u * index + 1u] = select(first[firstOffset + 2u * index + 1u], second[secondOffset + 2u * index + 1u], state[stateOffset + 7u] != 0u);`:`excess[excessOffset + index] = select(first[firstOffset + index], second[secondOffset + index], state[stateOffset + 7u] != 0u);`}`)),O.push(D(`${t}-height-copy`,u,[C(`state`,a),C(`excess`,b),w(`height`,_[0])],`
if (state[stateOffset] != 0u) {
${f?`height[heightOffset + 2u * index] = excess[excessOffset + 2u * index];
height[heightOffset + 2u * index + 1u] = excess[excessOffset + 2u * index + 1u];`:`height[heightOffset + index] = excess[excessOffset + index];`}
}`)),O.push(D(`${t}-finish-search`,1,[w(`state`,a),C(`height`,_[0]),E.binding],`
${E.disarmWGSL}
if (state[stateOffset] == 0u) { return; }
if (state[stateOffset + 3u] == state[stateOffset + 16u]) {
  state[stateOffset + 2u] = 1u; state[stateOffset] = 0u; return;
}
if (state[stateOffset + 17u] == 0u) { state[stateOffset] = 0u; return; }
if (height[heightOffset + ${f?`2u * state[stateOffset + 14u] + 1u`:`state[stateOffset + 14u]`}] == NONE) {
  state[stateOffset + 2u] = 1u; state[stateOffset] = 0u; return;
}
if (state[stateOffset + 19u] == ${p}u) { state[stateOffset] = 0u; return; }
state[stateOffset + 18u] = 1u; state[stateOffset + 20u] = 0u;
state[stateOffset + 19u] += 1u;
${E.armWGSL}`)),O.push(D(`${t}-initialize-excess`,u,[C(`state`,a),w(`excess`,b)],`
excess[excessOffset + index] = select(0u, state[stateOffset + 16u] - state[stateOffset + 3u], index == state[stateOffset + 14u]);`,0)),O.push(D(`${t}-initialize-increments`,d,[C(`flow`,n.output.flow),w(`previousFlow`,S),w(`increments`,x)],`
previousFlow[previousFlowOffset + index] = flow[flowOffset + index];
increments[incrementsOffset + index] = 0u;`,1));for(let e=0;e<l;e++)O.push(D(`${t}-push-${e}`,u,[C(`offsets`,o),C(`arcs`,s),C(`records`,c),C(`height`,_[0]),T(`flow`,n.output.flow),T(`excess`,b),w(`increments`,x),T(`state`,a)],`
if (index == atomicLoad(&state[stateOffset + 15u])) { return; }
var available = atomicLoad(&excess[excessOffset + index]); let originalAvailable = available;
let vertexHeight = height[heightOffset + ${f?`2u * index + 1u`:`index`}]; if (vertexHeight == NONE || available == 0u) { return; }
for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
  let arc = arcs[arcsOffset + slot]; let edge = arc / 2u; let reverse = (arc & 1u) != 0u;
  let neighbor = records[recordsOffset + 4u * edge + select(1u, 0u, reverse)];
  let neighborHeight = height[heightOffset + ${f?`2u * neighbor + 1u`:`neighbor`}];
  if (neighborHeight == NONE || vertexHeight != neighborHeight + 1u) { continue; }
  ${f?`let unitCost = i32(records[recordsOffset + 4u * edge + 3u]);
  let vertexDistance = bitcast<i32>(height[heightOffset + 2u * index]);
  let neighborDistance = bitcast<i32>(height[heightOffset + 2u * neighbor]);
  if (vertexDistance != neighborDistance + select(unitCost, -unitCost, reverse)) { continue; }`:``}
  let amount = atomicLoad(&flow[flowOffset + edge]);
  let residual = select(records[recordsOffset + 4u * edge + 2u] - amount, amount, reverse);
  let increment = min(available, residual); if (increment == 0u) { continue; }
  if (reverse) { atomicSub(&flow[flowOffset + edge], increment); }
  else { atomicAdd(&flow[flowOffset + edge], increment); }
  increments[incrementsOffset + edge] += increment;
  atomicAdd(&excess[excessOffset + neighbor], increment); available -= increment;
  if (available == 0u) { break; }
}
let sent = originalAvailable - available;
if (sent != 0u) { atomicSub(&excess[excessOffset + index], sent); atomicOr(&state[stateOffset + 5u], 1u); }`,0)),O.push(D(`${t}-push-control-${e}`,1,[w(`state`,a),E.binding],`
if (state[stateOffset + 18u] == 0u) { return; }
if (state[stateOffset + 5u] == 0u) { ${E.disarmWGSL} }
state[stateOffset + 5u] = 0u;`));O.push(D(`${t}-return-start`,1,[C(`state`,a),E.binding],`
if (state[stateOffset + 18u] != 0u) { ${E.armWGSL} } else { ${E.disarmWGSL} }`));for(let e=0;e<l;e++)O.push(D(`${t}-return-${e}`,u,[C(`offsets`,o),C(`arcs`,s),C(`records`,c),C(`height`,_[0]),T(`flow`,n.output.flow),T(`excess`,b),w(`increments`,x),T(`state`,a)],`
if (index == atomicLoad(&state[stateOffset + 15u]) || index == atomicLoad(&state[stateOffset + 14u])) { return; }
var available = atomicLoad(&excess[excessOffset + index]); let originalAvailable = available;
let vertexHeight = height[heightOffset + ${f?`2u * index + 1u`:`index`}]; if (available == 0u || vertexHeight == NONE) { return; }
for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
  let outgoing = arcs[arcsOffset + slot]; let edge = outgoing / 2u; let reverse = (outgoing & 1u) != 0u;
  let neighbor = records[recordsOffset + 4u * edge + select(1u, 0u, reverse)];
  let neighborHeight = height[heightOffset + ${f?`2u * neighbor + 1u`:`neighbor`}];
  if (neighborHeight == NONE || neighborHeight != vertexHeight + 1u) { continue; }
  ${f?`let unitCost = i32(records[recordsOffset + 4u * edge + 3u]);
  let vertexDistance = bitcast<i32>(height[heightOffset + 2u * index]);
  let neighborDistance = bitcast<i32>(height[heightOffset + 2u * neighbor]);
  if (neighborDistance != vertexDistance + select(-unitCost, unitCost, reverse)) { continue; }`:``}
  let decrement = min(available, increments[incrementsOffset + edge]); if (decrement == 0u) { continue; }
  // Undo the incoming push: outgoing forward means the original phase push was reversed.
  if (reverse) { atomicSub(&flow[flowOffset + edge], decrement); }
  else { atomicAdd(&flow[flowOffset + edge], decrement); }
  increments[incrementsOffset + edge] -= decrement;
  atomicAdd(&excess[excessOffset + neighbor], decrement); available -= decrement;
  if (available == 0u) { break; }
}
let returned = originalAvailable - available;
if (returned != 0u) { atomicSub(&excess[excessOffset + index], returned); atomicOr(&state[stateOffset + 5u], 1u); }`,0)),O.push(D(`${t}-return-control-${e}`,1,[w(`state`,a),E.binding],`
if (state[stateOffset + 18u] == 0u) { return; }
if (state[stateOffset + 5u] == 0u) { ${E.disarmWGSL} }
state[stateOffset + 5u] = 0u;`));O.push(D(`${t}-verify`,u,[C(`excess`,b),T(`state`,a)],`
if (atomicLoad(&state[stateOffset + 18u]) != 0u && index != atomicLoad(&state[stateOffset + 14u]) && index != atomicLoad(&state[stateOffset + 15u]) && excess[excessOffset + index] != 0u) {
  atomicOr(&state[stateOffset + 20u], 1u);
}`)),O.push(D(`${t}-restore-if-needed`,d,[C(`state`,a),C(`previousFlow`,S),w(`flow`,n.output.flow)],`
if (state[stateOffset + 18u] != 0u && state[stateOffset + 20u] != 0u) { flow[flowOffset + index] = previousFlow[previousFlowOffset + index]; }`)),O.push(D(`${t}-commit`,1,[w(`state`,a),C(`excess`,b)],`
if (state[stateOffset + 18u] == 0u) { return; }
if (state[stateOffset + 20u] != 0u) { state[stateOffset] = 0u; state[stateOffset + 17u] = 0u; return; }
let increment = excess[excessOffset + state[stateOffset + 15u]];
state[stateOffset + 3u] += increment; state[stateOffset + 4u] += 1u;
if (increment == 0u) { state[stateOffset] = 0u; state[stateOffset + 17u] = 0u; }`))}O.push(D(`cut-start`,1,[w(`state`,a),E.binding],`
state[stateOffset + 6u] = state[stateOffset + 1u]; state[stateOffset + 7u] = 0u;
state[stateOffset + 17u] = 0u; state[stateOffset + 5u] = 0u;
if (state[stateOffset + 1u] != 0u) { ${E.armWGSL} } else { ${E.disarmWGSL} }`)),O.push(D(`cut-initialize`,u,[C(`state`,a),w(`height`,_[0])],`
height[heightOffset + index] = select(NONE, 0u, index == state[stateOffset + 14u]);`,0));for(let e=0;e<l;e++)O.push(D(`cut-bfs-${e}`,u,[C(`offsets`,o),C(`arcs`,s),C(`records`,c),C(`flow`,n.output.flow),C(`inputHeight`,_[e%2]),w(`outputHeight`,_[1-e%2]),T(`state`,a)],`
var distance = inputHeight[inputHeightOffset + index]; let originalDistance = distance;
for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
  let incoming = arcs[arcsOffset + slot] ^ 1u; let edge = incoming / 2u; let reverse = (incoming & 1u) != 0u;
  let amount = flow[flowOffset + edge]; let capacity = records[recordsOffset + 4u * edge + 2u];
  if ((!reverse && amount == capacity) || (reverse && amount == 0u)) { continue; }
  let neighbor = records[recordsOffset + 4u * edge + select(0u, 1u, reverse)];
  let neighborDistance = inputHeight[inputHeightOffset + neighbor];
  if (neighborDistance != NONE) { distance = min(distance, neighborDistance + 1u); }
}
outputHeight[outputHeightOffset + index] = distance;
if (distance != originalDistance) { atomicOr(&state[stateOffset + 5u], 1u); }`,0)),O.push(D(`cut-control-${e}`,1,[w(`state`,a),E.binding],`
if (state[stateOffset + 6u] == 0u) { return; }
state[stateOffset + 7u] = 1u - state[stateOffset + 7u];
if (state[stateOffset + 5u] == 0u) { state[stateOffset + 6u] = 0u; state[stateOffset + 17u] = 1u; ${E.disarmWGSL} }
state[stateOffset + 5u] = 0u;`));return O.push(D(`cut-publish`,u,[C(`state`,a),C(`first`,_[0]),C(`second`,_[1]),w(`cut`,n.output.cut)],`
if (state[stateOffset + 1u] == 0u) { return; }
let distance = select(first[firstOffset + index], second[secondOffset + index], state[stateOffset + 7u] != 0u);
cut[cutOffset + index] = select(0u, 1u, distance != NONE);`)),O.push(D(`cut-finish`,1,[w(`state`,a),C(`cut`,n.output.cut)],`
if (state[stateOffset + 1u] != 0u && state[stateOffset + 17u] != 0u && cut[cutOffset + state[stateOffset + 15u]] == 0u) { state[stateOffset + 2u] = 1u; }`)),O}var F=8192,ee=8,te=1024,ne=3,re=4,I=64,L=21;function R(e){return e.mode===`primal-dual`||e.mode===void 0&&e.maximumCostPhases!==void 0}function z(e){return e.maximumRelaxationRounds??Math.min(e.nodeCount,te)}function B(e){return e.maximumAugmentations??ee}function V(e){return Math.ceil(Math.log2(e.nodeCount))}function ie(e){if(!e.costs||R(e)){let t=z(e);return I+(1+(e.costs?e.maximumCostPhases??3:e.maximumRelabels??3))*(6*t+16)+2*t+4}return I+(B(e)+1)*(2*z(e)+3*V(e)+7)}function ae(e,t,r){if(f(e,`nodeCount`,t.nodeCount,2,x),f(e,`edges rows`,t.edges.length,0,S),f(e,`maximumRelaxationRounds`,z(t),1,F),f(e,`maximumRelabels`,t.maximumRelabels??3,0,M),f(e,`maximumCostPhases`,t.maximumCostPhases??3,0,N),t.topology){let r=c(e,t.topology);n(e,r.nodeCount===t.nodeCount&&r.edgeCount===t.edges.length,`topology must hold nodeCount vertices and one neighbor per original edge`)}h(e,r)}function oe(e,t,n){let i=n.nodeCount,a=n.edges.length;for(let[r,o]of[[`flow control state`,84],[`dispatch gates`,24],[`edges`,a*8],[`residual CSR arcs`,Math.max(2*a,1)*4],[`edge records`,Math.max(a,1)*16],[`residual CSR offsets`,(i+1)*4],...n.costs&&!R(n)?[[`shortest-path labels`,i*ne*4],[`path doubling scratch`,i*re*4]]:[[`push-relabel heights/excess`,i*(n.costs?8:4)],[`push-relabel edge increments/snapshot`,Math.max(a,1)*4]]])d(e.device,t,r,o,`reduce nodeCount or edges rows, or request a larger device binding limit`);let o=(n,i)=>r(e,`${t}-${n}`,`uint32`,i),s=(e,t)=>g(e,t),c=(e,t)=>g(e,t,`read_write`),l=(e,t)=>g(e,t,`atomic`),f=(n,r,o,s,c,l=``)=>y(e,{id:`${t}-${n}`,operation:`GPUNetworkFlow`,variant:`parallel-residual-csr`,invocationCount:r,bindings:o,declarations:`const NODE_COUNT: u32 = ${i}u;
const EDGE_COUNT: u32 = ${a}u;
const INFINITY: i32 = 0x7fffffff;
const NONE: u32 = 0xffffffffu;
${l}`,body:s,...c?c.getGate(0):{}}),p=o(`state`,L),m=o(`edge-records`,Math.max(a,1)*4),h=o(`incident-counts`,i+1),_=o(`residual-offsets`,i+1),x=o(`residual-arcs`,Math.max(2*a,1)),S=[f(`initialize-state`,L,[c(`state`,p)],`state[stateOffset + index] = 0u;`),f(`initialize-counts`,i+1,[c(`counts`,h),c(`cut`,n.output.cut)],`counts[countsOffset + index] = 0u;
if (index < NODE_COUNT) { cut[cutOffset + index] = 0u; }`),f(`validate-edges`,a,[s(`edges`,n.edges),s(`capacities`,n.capacities),...n.costs?[s(`costs`,n.costs)]:[],c(`flow`,n.output.flow),l(`counts`,h),l(`state`,p),...n.topology?[s(`inputOffsets`,n.topology.offsets),s(`neighbors`,n.topology.neighbors)]:[]],`flow[flowOffset + index] = 0u;
let source = edges[edgesOffset + 2u * index];
let destination = edges[edgesOffset + 2u * index + 1u];
let capacity = capacities[capacitiesOffset + index];
if (source >= NODE_COUNT || destination >= NODE_COUNT || capacity > ${C}u ${n.costs?`|| costs[costsOffset + index] > ${Math.min(T,Math.floor(D/i))}u`:``}) { atomicOr(&state[stateOffset + 8u], 1u); return; }
${n.topology?`if (index < inputOffsets[inputOffsetsOffset + source] || index >= inputOffsets[inputOffsetsOffset + source + 1u] || neighbors[neighborsOffset + index] != destination) { atomicOr(&state[stateOffset + 8u], 1u); }`:``}
let previous = atomicAdd(&state[stateOffset + 9u], capacity);
if (previous > ${C}u - capacity) { atomicOr(&state[stateOffset + 8u], 1u); }
atomicAdd(&counts[countsOffset + source], 1u);
atomicAdd(&counts[countsOffset + destination], 1u);`)];if(n.topology&&S.push(f(`validate-topology`,i+1,[s(`inputOffsets`,n.topology.offsets),l(`state`,p)],`let position = inputOffsets[inputOffsetsOffset + index];
var invalid = position > EDGE_COUNT;
if (index == 0u) { invalid = invalid || position != 0u; }
if (index == NODE_COUNT) { invalid = invalid || position != EDGE_COUNT; }
else { invalid = invalid || position > inputOffsets[inputOffsetsOffset + index + 1u]; }
if (invalid) { atomicOr(&state[stateOffset + 8u], 1u); }`)),S.push(f(`prepare-edge-records`,a,[s(`edges`,n.edges),s(`capacities`,n.capacities),...n.costs?[s(`costs`,n.costs)]:[],c(`records`,m)],`records[recordsOffset + 4u * index] = edges[edgesOffset + 2u * index];
records[recordsOffset + 4u * index + 1u] = edges[edgesOffset + 2u * index + 1u];
records[recordsOffset + 4u * index + 2u] = capacities[capacitiesOffset + index];
records[recordsOffset + 4u * index + 3u] = ${n.costs?`costs[costsOffset + index]`:`0u`};`),...new u({id:`${t}-residual-scan`,input:h,output:_,mode:`exclusive`}).getCommandNodes(e),f(`initialize-cursors`,i,[s(`offsets`,_),c(`counts`,h)],`counts[countsOffset + index] = offsets[offsetsOffset + index];`),f(`scatter-residual-arcs`,a,[s(`edges`,n.edges),s(`state`,p),l(`counts`,h),c(`arcs`,x)],`if (state[stateOffset + 8u] != 0u) { return; }
let source = edges[edgesOffset + 2u * index]; let destination = edges[edgesOffset + 2u * index + 1u];
let forward = atomicAdd(&counts[countsOffset + source], 1u);
let reverse = atomicAdd(&counts[countsOffset + destination], 1u);
arcs[arcsOffset + forward] = 2u * index;
arcs[arcsOffset + reverse] = 2u * index + 1u;`),f(`initialize-problem`,1,[s(`parameters`,n.parameters),c(`state`,p)],`let source = parameters[parametersOffset]; let destination = parameters[parametersOffset + 1u];
let valid = state[stateOffset + 8u] == 0u && source < NODE_COUNT && destination < NODE_COUNT && source != destination;
state[stateOffset] = select(0u, 1u, valid);
state[stateOffset + 1u] = select(0u, 1u, valid);
state[stateOffset + 14u] = source; state[stateOffset + 15u] = destination;
state[stateOffset + 16u] = parameters[parametersOffset + 2u];`)),!n.costs||R(n))S.push(...P(e,t,n,{state:p,offsets:_,arcs:x,records:m,maximumRounds:z(n)}));else{let r=[o(`labels-first`,i*3),o(`labels-second`,i*3)],a=[o(`paths-first`,i*4),o(`paths-second`,i*4)],u=v(e,{id:`${t}-search-dispatch`,operation:`GPUNetworkFlow`,shapes:[[i]]}),d=v(e,{id:`${t}-augment-dispatch`,operation:`GPUNetworkFlow`,shapes:[[i]]}),h=B(n),g=V(n);for(let e=0;e<=h;e++){let t=`search-${e}`;S.push(f(`${t}-start`,1,[c(`state`,p),u.binding],`state[stateOffset + 18u] = 0u; state[stateOffset + 6u] = state[stateOffset];
if (state[stateOffset] != 0u) {
state[stateOffset + 5u] = 0u; state[stateOffset + 7u] = 0u; state[stateOffset + 17u] = 0u;
${u.armWGSL}
} else { ${u.disarmWGSL} }`),f(`${t}-labels`,i,[s(`state`,p),c(`labels`,r[0])],`let source = state[stateOffset + 14u];
labels[labelsOffset + 3u * index] = bitcast<u32>(select(INFINITY, 0, index == source));
labels[labelsOffset + 3u * index + 1u] = select(NONE, 0u, index == source);
labels[labelsOffset + 3u * index + 2u] = NONE;`,u));for(let e=0;e<z(n);e++){let a=r[e%2],o=r[1-e%2];S.push(f(`${t}-relax-${e}`,i,[s(`offsets`,_),s(`arcs`,x),s(`records`,m),s(`flow`,n.output.flow),s(`inputLabels`,a),c(`outputLabels`,o),l(`state`,p)],`let base = 3u * index;
var distance = bitcast<i32>(inputLabels[inputLabelsOffset + base]);
var hops = inputLabels[inputLabelsOffset + base + 1u];
var predecessor = inputLabels[inputLabelsOffset + base + 2u];
let previousDistance = distance; let previousHops = hops;
for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
  // CSR lists outgoing arcs. Its opposite is an incoming arc for this vertex.
  let incoming = arcs[arcsOffset + slot] ^ 1u; let edge = incoming / 2u;
  let reverse = (incoming & 1u) != 0u;
  let amount = flow[flowOffset + edge]; let capacity = records[recordsOffset + 4u * edge + 2u];
  if ((!reverse && amount == capacity) || (reverse && amount == 0u)) { continue; }
  let neighbor = records[recordsOffset + 4u * edge + select(0u, 1u, reverse)];
  let neighborDistance = bitcast<i32>(inputLabels[inputLabelsOffset + 3u * neighbor]);
  if (neighborDistance == INFINITY) { continue; }
  let unitCost = i32(records[recordsOffset + 4u * edge + 3u]);
  let candidate = neighborDistance + select(unitCost, -unitCost, reverse);
  let candidateHops = inputLabels[inputLabelsOffset + 3u * neighbor + 1u] + 1u;
  if (candidate < distance || (candidate == distance && (candidateHops < hops || (candidateHops == hops && incoming < predecessor)))) {
    distance = candidate; hops = candidateHops; predecessor = incoming;
  }
}
outputLabels[outputLabelsOffset + base] = bitcast<u32>(distance);
outputLabels[outputLabelsOffset + base + 1u] = hops;
outputLabels[outputLabelsOffset + base + 2u] = predecessor;
if (distance != previousDistance || hops != previousHops) { atomicOr(&state[stateOffset + 5u], 1u); }`,u),f(`${t}-relax-control-${e}`,1,[c(`state`,p),u.binding],`if (state[stateOffset + 6u] == 0u) { return; }
state[stateOffset + 7u] = 1u - state[stateOffset + 7u];
if (state[stateOffset + 5u] == 0u) {
  state[stateOffset + 6u] = 0u; state[stateOffset + 17u] = 1u; ${u.disarmWGSL}
}
state[stateOffset + 5u] = 0u;`))}S.push(f(`${t}-normalize`,i,[s(`state`,p),s(`first`,r[0]),s(`second`,r[1]),c(`path`,a[0]),c(`cut`,n.output.cut)],`if (state[stateOffset] == 0u) { return; }
let base = 3u * index; let useSecond = state[stateOffset + 7u] != 0u;
let distance = select(first[firstOffset + base], second[secondOffset + base], useSecond);
let predecessor = select(first[firstOffset + base + 2u], second[secondOffset + base + 2u], useSecond);
cut[cutOffset + index] = select(0u, 1u, bitcast<i32>(distance) != INFINITY);
path[pathOffset + 4u * index + 2u] = predecessor;`),f(`${t}-finish`,1,[c(`state`,p),s(`cut`,n.output.cut),d.binding],`${d.disarmWGSL}
if (state[stateOffset] == 0u) { return; }
// The requested amount is already optimal after committed shortest-path augmentations.
// A later cut search need not finish to certify that finite request.
if (state[stateOffset + 3u] == state[stateOffset + 16u]) {
  state[stateOffset + 2u] = 1u; state[stateOffset] = 0u; return;
}
if (state[stateOffset + 17u] == 0u) { state[stateOffset] = 0u; return; }
let reachable = cut[cutOffset + state[stateOffset + 15u]] != 0u;
if (!reachable) {
  state[stateOffset + 2u] = 1u; state[stateOffset] = 0u; return;
}
if (state[stateOffset + 4u] == ${h}u) { state[stateOffset] = 0u; return; }
state[stateOffset + 18u] = 1u;
${d.armWGSL}`),f(`${t}-path-initialize`,i,[s(`edges`,n.edges),s(`capacities`,n.capacities),s(`flow`,n.output.flow),s(`state`,p),c(`path`,a[0])],`let base = 4u * index; let predecessor = path[pathOffset + base + 2u];
var ancestor = index; var residual = ${C}u;
if (predecessor != NONE) {
  let edge = predecessor / 2u; let reverse = (predecessor & 1u) != 0u;
  ancestor = edges[edgesOffset + 2u * edge + select(0u, 1u, reverse)];
  residual = select(capacities[capacitiesOffset + edge] - flow[flowOffset + edge], flow[flowOffset + edge], reverse);
}
path[pathOffset + base] = ancestor; path[pathOffset + base + 1u] = residual;
path[pathOffset + base + 3u] = select(0u, 1u, index == state[stateOffset + 15u]);`,d));for(let e=0;e<g;e++){let n=a[e%2],r=a[1-e%2];S.push(f(`${t}-double-${e}`,i,[s(`inputPath`,n),c(`outputPath`,r)],`let base = 4u * index; let ancestor = inputPath[inputPathOffset + base];
outputPath[outputPathOffset + base] = inputPath[inputPathOffset + 4u * ancestor];
outputPath[outputPathOffset + base + 1u] = min(inputPath[inputPathOffset + base + 1u], inputPath[inputPathOffset + 4u * ancestor + 1u]);
outputPath[outputPathOffset + base + 2u] = inputPath[inputPathOffset + base + 2u];
outputPath[outputPathOffset + base + 3u] = inputPath[inputPathOffset + base + 3u];`,d),f(`${t}-mark-${e}`,i,[s(`inputPath`,n),l(`outputPath`,r)],`let base = 4u * index;
if (inputPath[inputPathOffset + base + 3u] != 0u) {
  let ancestor = inputPath[inputPathOffset + base];
  atomicOr(&outputPath[outputPathOffset + 4u * ancestor + 3u], 1u);
}`,d))}let o=a[g%2];S.push(f(`${t}-increment`,1,[s(`path`,o),c(`state`,p)],`state[stateOffset + 10u] = 0u;
if (state[stateOffset + 18u] == 0u) { return; }
let destination = state[stateOffset + 15u];
let increment = min(path[pathOffset + 4u * destination + 1u], state[stateOffset + 16u] - state[stateOffset + 3u]);
state[stateOffset + 10u] = increment;
state[stateOffset + 3u] += increment; state[stateOffset + 4u] += 1u;`),f(`${t}-augment`,i,[s(`path`,o),s(`state`,p),c(`flow`,n.output.flow)],`let base = 4u * index; let predecessor = path[pathOffset + base + 2u];
if (path[pathOffset + base + 3u] == 0u || predecessor == NONE) { return; }
let edge = predecessor / 2u; let increment = state[stateOffset + 10u];
if ((predecessor & 1u) != 0u) { flow[flowOffset + edge] -= increment; }
else { flow[flowOffset + edge] += increment; }`,d))}}return S.push(f(`collect-objective`,a,[s(`edges`,n.edges),s(`capacities`,n.capacities),s(`flow`,n.output.flow),s(`cut`,n.output.cut),...n.costs?[s(`costs`,n.costs)]:[],l(`state`,p)],`if (atomicLoad(&state[stateOffset + 1u]) == 0u) { return; }
let source = edges[edgesOffset + 2u * index]; let destination = edges[edgesOffset + 2u * index + 1u];
if (cut[cutOffset + source] != 0u && cut[cutOffset + destination] == 0u) {
  atomicAdd(&state[stateOffset + 11u], capacities[capacitiesOffset + index]);
}
let amount = flow[flowOffset + index]; let unitCost = ${n.costs?`costs[costsOffset + index]`:`0u`};
let product = multiplyUint32Wide(amount, unitCost);
let previous = atomicAdd(&state[stateOffset + 12u], product.y);
atomicAdd(&state[stateOffset + 13u], product.x + select(0u, 1u, previous > 0xffffffffu - product.y));`,void 0,b),f(`publish`,1,[s(`state`,p),s(`cut`,n.output.cut),c(`summary`,n.output.summary),...n.output.exactCost?[c(`exactCost`,n.output.exactCost)]:[]],`let valid = state[stateOffset + 1u];
for (var word = 0u; word < 8u; word++) { summary[summaryOffset + word] = 0u; }
${n.output.exactCost?`exactCost[exactCostOffset] = 0u; exactCost[exactCostOffset + 1u] = 0u;`:``}
if (valid == 0u) { return; }
let value = state[stateOffset + 3u]; let required = state[stateOffset + 16u];
summary[summaryOffset] = 1u; summary[summaryOffset + 1u] = state[stateOffset + 2u];
summary[summaryOffset + 2u] = value;
summary[summaryOffset + 3u] = select(required - value, 0u, required == NONE);
summary[summaryOffset + 4u] = state[stateOffset + 4u];
summary[summaryOffset + 5u] = bitcast<u32>(uint64ToFloat(vec2<u32>(state[stateOffset + 13u], state[stateOffset + 12u])));
summary[summaryOffset + 6u] = state[stateOffset + 11u];
summary[summaryOffset + 7u] = select(0u, 1u, state[stateOffset + 17u] != 0u && cut[cutOffset + state[stateOffset + 15u]] == 0u && state[stateOffset + 11u] == value);
${n.output.exactCost?`exactCost[exactCostOffset] = state[stateOffset + 12u]; exactCost[exactCostOffset + 1u] = state[stateOffset + 13u];`:``}`,void 0,b)),S}var H=[`count`,`requiredCount`,`overflow`,`invalidCount`,`converged`,`iterationLimitReached`];function se(e,t,n,r){f(e,`nodeCount with output.paths`,t,2,128),f(e,`edgeCount with output.paths`,n,0,w),f(e,`pathCapacity`,r,1,w)}function U(e){return e?[e.edgeRows,e.lengths,e.volumes,...H.map(t=>e.status[t]),...e.status.iterationCount?[e.status.iterationCount]:[]]:[]}function ce(e,t=`network-flow`,r=`views`){if(!e)return;n(t,typeof e==`object`,`output.paths must be an object`);let i=a(e,[`edgeRows`,`lengths`,`volumes`,`status`]);n(t,typeof i.status==`object`&&i.status!==null,`output.paths.status is required`);let s=Object.freeze({...i,status:o(t,i.status,[...H,`iterationCount`],`output.paths.status`,r)});return W(t,s),s}function W(e,t){n(e,typeof t==`object`&&!!t,`output.paths is required`),n(e,typeof t.status==`object`&&t.status!==null,`output.paths.status is required`);for(let r of[`edgeRows`,`lengths`,`volumes`])n(e,t[r]!==void 0&&t[r]!==null,`output.paths.${r} is required`);for(let r of H)n(e,t.status?.[r]!==void 0&&t.status?.[r]!==null,`output.paths.status.${r} is required`)}function le(e,t,r,i,a){if(!i)return;W(e,i),a||se(e,t,r,i.volumes.length);let o={edgeRows:i.volumes.length*(t-1),lengths:i.volumes.length,volumes:i.volumes.length,count:1,requiredCount:1,overflow:1,invalidCount:1,converged:1,iterationLimitReached:1},s={...i,...i.status};for(let[t,r]of Object.entries(o)){let a=s[t],o=`output.paths.${t in i.status?`status.`:``}${t}`;n(e,!!a,`${o} is required`),p(a,[`uint32`],e),n(e,a.length===r,`${o} must hold ${r} rows`)}i.status.iterationCount!==void 0&&(p(i.status.iterationCount,[`uint32`],{id:e,contributor:`GPUNetworkFlow`},`output.paths.status.iterationCount`),n(e,i.status.iterationCount.length===1,`output.paths.status.iterationCount must hold 1 row`))}function ue(e,t,n,i,a,o,s,c){let l=a.length,u=c.volumes.length,d=r(e,`${t}-path-required-count`,`uint32`,1);return[y(e,{id:`${t}-paths`,operation:`GPUNetworkFlow`,variant:`reference-path-decomposition`,invocationCount:1,workgroupSize:2,bindings:[{name:`edges`,view:i,type:`u32`,access:`read`},{name:`flow`,view:a,type:`u32`,access:`read`},{name:`parameters`,view:o,type:`u32`,access:`read`},{name:`summary`,view:s,type:`u32`,access:`read`},{name:`edgeRows`,view:c.edgeRows,type:`u32`,access:`read_write`},{name:`lengths`,view:c.lengths,type:`u32`,access:`read_write`},{name:`volumes`,view:c.volumes,type:`u32`,access:`read_write`},{name:`requiredCount`,view:d,type:`u32`,access:`read_write`}],body:`
requiredCount[requiredCountOffset] = 0u;
for (var row = 0u; row < ${u}u; row++) {
  lengths[lengthsOffset + row] = 0u;
  volumes[volumesOffset + row] = 0u;
}
for (var slot = 0u; slot < ${c.edgeRows.length}u; slot++) { edgeRows[edgeRowsOffset + slot] = 0xffffffffu; }
if (summary[summaryOffset] == 0u) { return; }
let source = parameters[parametersOffset];
let sink = parameters[parametersOffset + 1u];
var remainingValue = summary[summaryOffset + 2u];
// Runtime bounds prevent constant-loop integer-array initialization miscompilation on Metal.
let vertexLimit = select(0u, ${n}u, summary[summaryOffset] != 0u);
let edgeLimit = min(${l}u, arrayLength(&flow) - flowOffset);
var remaining: array<u32, ${Math.max(1,l)}>;
var parents: array<u32, ${n}>;
var queue: array<u32, ${n}>;
for (var edge = 0u; edge < edgeLimit; edge++) { remaining[edge] = flow[flowOffset + edge]; }
for (var path = 0u; path < edgeLimit && remainingValue > 0u; path++) {
  for (var vertex = 0u; vertex < vertexLimit; vertex++) { parents[vertex] = 0xffffffffu; }
  parents[source] = 0xfffffffeu;
  queue[0] = source;
  var tail = 1u;
  for (var head = 0u; head < tail && parents[sink] == 0xffffffffu; head++) {
    let sourceVertex = queue[head];
    for (var edge = 0u; edge < edgeLimit; edge++) {
      let destinationVertex = edges[edgesOffset + edge * 2u + 1u];
      if (edges[edgesOffset + edge * 2u] == sourceVertex && remaining[edge] > 0u && parents[destinationVertex] == 0xffffffffu) {
        parents[destinationVertex] = edge;
        queue[tail] = destinationVertex;
        tail++;
      }
    }
  }
  var volume = remainingValue;
  var length = 0u;
  var vertex = sink;
  loop {
    if (vertex == source) { break; }
    let edge = parents[vertex];
    volume = min(volume, remaining[edge]);
    vertex = edges[edgesOffset + edge * 2u];
    length++;
  }
  vertex = sink;
  var slot = length;
  loop {
    if (vertex == source) { break; }
    let edge = parents[vertex];
    remaining[edge] -= volume;
    slot--;
    if (path < ${u}u) { edgeRows[edgeRowsOffset + path * ${n-1}u + slot] = edge; }
    vertex = edges[edgesOffset + edge * 2u];
  }
  if (path < ${u}u) {
    lengths[lengthsOffset + path] = length;
    volumes[volumesOffset + path] = volume;
  }
  remainingValue -= volume;
  requiredCount[requiredCountOffset] = path + 1u;
}`}),y(e,{id:`${t}-path-status`,operation:`GPUNetworkFlow`,variant:`path-status`,invocationCount:1,workgroupSize:2,bindings:[{name:`required`,view:d,type:`u32`,access:`read`},{name:`summary`,view:s,type:`u32`,access:`read`},...H.map(e=>({name:e,view:c.status[e],type:`u32`,access:`read_write`}))],body:`
count[countOffset] = min(required[requiredOffset], ${u}u);
requiredCount[requiredCountOffset] = required[requiredOffset];
overflow[overflowOffset] = select(0u, 1u, required[requiredOffset] > ${u}u);
invalidCount[invalidCountOffset] = 1u - summary[summaryOffset];
converged[convergedOffset] = summary[summaryOffset] * summary[summaryOffset + 1u];
iterationLimitReached[iterationLimitReachedOffset] = summary[summaryOffset] * (1u - summary[summaryOffset + 1u]);`})]}function de(e,t,n,r){return y(e,{id:`${t}-path-iteration-count`,operation:`GPUNetworkFlow`,variant:`path-iteration-count`,invocationCount:1,bindings:[{name:`requiredCount`,view:n,type:`u32`,access:`read`},{name:`iterationCount`,view:r,type:`u32`,access:`read_write`}],body:`iterationCount[iterationCountOffset] = requiredCount[requiredCountOffset];`})}var fe=33554432,pe=8192,me=128,he=8;function ge(e,t){if(t!==void 0)return n(e,typeof t==`object`&&!!t&&!Array.isArray(t),`pathDecomposition must be an options object`),a(t,[`maximumIterations`,`maximumSearchDepth`])}function _e(e,t,r,i,a,o=`gpu`){if(a===void 0)return;n(e,i!==void 0,`pathDecomposition requires output.paths`),f(e,`nodeCount`,t,2);let s=a.maximumIterations===void 0?he:a.maximumIterations,c=a.maximumSearchDepth===void 0?Math.min(t-1,me):a.maximumSearchDepth;return f(e,`pathDecomposition.maximumIterations`,s,0,o===`gpu`?m:2**53-1),f(e,`pathDecomposition.maximumSearchDepth`,c,1,o===`gpu`?Math.min(t-1,pe):t-1),f(e,`pathCapacity`,i,1,Math.floor(fe/(t-1))),{maximumIterations:Math.min(s,r),maximumSearchDepth:c,doublingRounds:Math.ceil(Math.log2(c))}}function ve(e){return 3+Number(e.maximumIterations>0)+e.maximumIterations*(5+3*e.maximumSearchDepth+2*e.doublingRounds)}var ye=8,G=3,K=3,q=3,J=`GPUNetworkFlow`,be=`
const NONE = 0xffffffffu;
const SOURCE = 0u;
const SINK = 1u;
const REMAINING_VALUE = 2u;
const EXTRACTED_COUNT = 3u;
const FRONTIER_DEPTH = 4u;
const FRONTIER_FLAGS = 5u;
// 0 continues, 1 exhausted the hop budget, 2 found no path despite positive net flow.
const STOP_REASON = 6u;
const PATH_VOLUME = 7u;
const ANCESTOR_WORD_COUNT = ${G}u;
`;function xe(e,t,n,r,i){let a=Y(i);for(let[i,o]of[[`pathDecomposition residual`,r*4],[`pathDecomposition predecessors`,n*4],[`pathDecomposition depths`,n*4],[`pathDecomposition ancestors`,n*G*4],[`pathDecomposition indirect arguments`,Math.max(a.iteration,a.even,a.odd)*K*4]])d(e.device,t,i,o,`reduce nodeCount, edges rows or pathDecomposition budgets, or request a larger binding limit`)}function Y(e){let{maximumIterations:t,maximumSearchDepth:n}=e,r=Math.ceil(n/2)*q,i=Math.floor(n/2)*q,a=t*r,o=t*i;return{evenPerSearch:r,oddPerSearch:i,evenSearch:a,oddSearch:o,iteration:t+1,even:a+2*t,odd:o+t}}function Se(e,t,n,i,a){let o=Y(n),s=(n,i)=>{let a=`${t}-path-${n}`,o=r(e,a,`uint32`,i*K,j.STORAGE|j.INDIRECT);return{binding:g(n,o,`read_write`),view:o,gate(e){return{condition:{id:`${a}-${e}`,source:`gpu`,mode:`indirect`,buffer:o.buffer,byteOffset:o.byteOffset+e*K*4},extraResources:[{buffer:o,usage:`indirect`}]}}}},c=s(`iterationDispatch`,o.iteration),l=s(`evenDispatch`,o.even),u=s(`oddDispatch`,o.odd),d=[c,l,u],f=n=>_(e,{id:t,operation:J,bindings:[],invocationCount:n}).layout,p=f(i),m=f(a),h=f(1),v=(e,t,n)=>{let{name:r}=e.binding,i=`${r}Offset + ${K}u * (${t})`;return`${r}[${i}] = ${n.x}u;
${r}[${i} + 1u] = ${n.y}u;
${r}[${i} + 2u] = ${n.z}u;`};return{slots:o,iteration:c,even:l,odd:u,banks:d,arm:v,armSearch:(e,t)=>`
let searchSlot = ${t};
${v(e,`searchSlot`,p)}
${v(e,`searchSlot + 1u`,m)}
${v(e,`searchSlot + 2u`,h)}`,edgeLayout:p,vertexLayout:m,scalarLayout:h}}function Ce(e,t,n,i,a){let{nodeCount:o,edges:s,parameters:c,output:l}=n,u=s.length,d=i.volumes.length,f=o-1,p=(n,i)=>r(e,`${t}-path-${n}`,`uint32`,i),m=(e,t)=>g(e,t,`read_write`),h=(e,t)=>g(e,t,`atomic`),_=g,v=(n,r,i,a,o)=>y(e,{id:`${t}-path-${n}`,operation:J,variant:`parallel-path-${n.replace(/-\d+/g,``)}`,invocationCount:r,bindings:i,declarations:be,body:a,...o}),b=p(`state`,ye),x=a.maximumIterations>0?Se(e,t,a,u,o):void 0,S=()=>v(`parallel-status`,1,[_(`state`,b),_(`summary`,l.summary),m(`count`,i.status.count),m(`requiredCount`,i.status.requiredCount),m(`overflow`,i.status.overflow),m(`invalidCount`,i.status.invalidCount),m(`converged`,i.status.converged),m(`iterationLimitReached`,i.status.iterationLimitReached)],`
let extracted = state[stateOffset + EXTRACTED_COUNT];
let valid = summary[summaryOffset] != 0u && state[stateOffset + STOP_REASON] != 2u;
let completed = state[stateOffset + REMAINING_VALUE] == 0u && summary[summaryOffset + 1u] != 0u;
count[countOffset] = min(extracted, ${d}u);
requiredCount[requiredCountOffset] = extracted;
overflow[overflowOffset] = select(0u, 1u, extracted > ${d}u);
invalidCount[invalidCountOffset] = select(1u, 0u, valid);
converged[convergedOffset] = select(0u, 1u, valid && completed);
iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, valid && !completed);`),C=[v(`clear-output`,Math.max(i.edgeRows.length,...x?.banks.map(e=>e.view.length)??[]),[m(`edgeRows`,i.edgeRows),m(`lengths`,i.lengths),m(`volumes`,i.volumes),...x?.banks.map(e=>e.binding)??[]],`
if (index < ${i.edgeRows.length}u) { edgeRows[edgeRowsOffset + index] = NONE; }
if (index < ${d}u) {
  lengths[lengthsOffset + index] = 0u;
  volumes[volumesOffset + index] = 0u;
}
${x?.banks.map(({binding:e,view:t})=>`
if (index < ${t.length}u) { ${e.name}[${e.name}Offset + index] = 0u; }`).join(``)??``}`),v(`initialize-state`,1,[_(`parameters`,c),_(`summary`,l.summary),m(`state`,b),...x?[x.iteration.binding]:[]],`
state[stateOffset + SOURCE] = parameters[parametersOffset];
state[stateOffset + SINK] = parameters[parametersOffset + 1u];
state[stateOffset + REMAINING_VALUE] = select(0u, summary[summaryOffset + 2u], summary[summaryOffset] != 0u);
state[stateOffset + EXTRACTED_COUNT] = 0u;
state[stateOffset + STOP_REASON] = 0u;
${x?`
if (state[stateOffset + REMAINING_VALUE] != 0u) {
  ${x.arm(x.iteration,`0u`,x.scalarLayout)}
  ${x.arm(x.iteration,`${a.maximumIterations}u`,x.edgeLayout)}
}`:``}`)];if(!x)return[...C,S()];let{slots:w,even:T,odd:E,iteration:D,arm:O,armSearch:k,scalarLayout:A,vertexLayout:j}=x,M=p(`residual`,u),N=p(`depths`,o),P=p(`predecessors`,o),F=[p(`ancestors-first`,o*G),p(`ancestors-second`,o*G)];C.push(v(`copy-flow`,u,[_(`flow`,l.flow),m(`residual`,M)],`residual[residualOffset + index] = flow[flowOffset + index];`,D.gate(a.maximumIterations)));for(let e=0;e<a.maximumIterations;e++){let t=`extract-${e}`,n=T.gate(w.evenSearch+2*e),r=T.gate(w.evenSearch+2*e+1);C.push(v(`${t}-start`,1,[m(`state`,b),T.binding,E.binding],`
state[stateOffset + FRONTIER_DEPTH] = 0u;
state[stateOffset + FRONTIER_FLAGS] = 0u;
let iterationRow = state[stateOffset + EXTRACTED_COUNT];
${k(T,`${w.evenPerSearch}u * iterationRow`)}
${O(E,`${w.oddSearch}u + iterationRow`,A)}`,D.gate(e)),v(`${t}-seed`,o,[_(`state`,b),m(`depths`,N),m(`predecessors`,P)],`
depths[depthsOffset + index] = select(NONE, 0u, index == state[stateOffset + SOURCE]);
predecessors[predecessorsOffset + index] = NONE;`,T.gate(w.evenPerSearch*e+1)));for(let n=0;n<a.maximumSearchDepth;n++){let r=`${t}-level-${n}`,i=n%2==0,c=i?T:E,l=i?E:T,d=(i?w.evenPerSearch:w.oddPerSearch)*e+Math.floor(n/2)*q;C.push(v(`${r}-propose`,u,[_(`state`,b),_(`edges`,s),_(`residual`,M),_(`depths`,N),h(`predecessors`,P)],`
if (residual[residualOffset + index] == 0u) { return; }
let origin = edges[edgesOffset + 2u * index];
let destination = edges[edgesOffset + 2u * index + 1u];
if (depths[depthsOffset + origin] == state[stateOffset + FRONTIER_DEPTH] &&
    depths[depthsOffset + destination] == NONE) {
  // Settling makes the destination ineligible for later proposals, retaining its predecessor.
  atomicMin(&predecessors[predecessorsOffset + destination], index);
}`,c.gate(d)),v(`${r}-settle`,o,[h(`state`,b),m(`depths`,N),h(`predecessors`,P)],`
if (depths[depthsOffset + index] != NONE ||
    atomicLoad(&predecessors[predecessorsOffset + index]) == NONE) { return; }
depths[depthsOffset + index] = atomicLoad(&state[stateOffset + FRONTIER_DEPTH]) + 1u;
let sink = atomicLoad(&state[stateOffset + SINK]);
atomicOr(&state[stateOffset + FRONTIER_FLAGS], select(1u, 3u, index == sink));`,c.gate(d+1))),n+1<a.maximumSearchDepth&&C.push(v(`${r}-control`,1,[m(`state`,b),l.binding],`
if (state[stateOffset + FRONTIER_FLAGS] != 1u) { return; }
let nextDepth = state[stateOffset + FRONTIER_DEPTH] + 1u;
state[stateOffset + FRONTIER_DEPTH] = nextDepth;
state[stateOffset + FRONTIER_FLAGS] = 0u;
let iterationRow = state[stateOffset + EXTRACTED_COUNT];
${k(l,`${i?w.oddPerSearch:w.evenPerSearch}u * iterationRow + (nextDepth / 2u) * ${q}u`)}`,c.gate(d+2)))}C.push(v(`${t}-finish-search`,1,[m(`state`,b),T.binding],`
let frontierFlags = state[stateOffset + FRONTIER_FLAGS];
if ((frontierFlags & 2u) == 0u) {
  state[stateOffset + STOP_REASON] = select(2u, 1u, frontierFlags != 0u);
  return;
}
let extractionSlot = ${w.evenSearch}u + 2u * state[stateOffset + EXTRACTED_COUNT];
${O(T,`extractionSlot`,j)}
${O(T,`extractionSlot + 1u`,A)}`,E.gate(w.oddSearch+e)),v(`${t}-seed-ancestors`,o,[_(`state`,b),_(`edges`,s),_(`predecessors`,P),_(`residual`,M),m(`ancestors`,F[0])],`
let edge = predecessors[predecessorsOffset + index];
var ancestor = index;
var bottleneck = NONE;
if (edge != NONE) {
  ancestor = edges[edgesOffset + 2u * edge];
  bottleneck = residual[residualOffset + edge];
}
let record = ancestorsOffset + ANCESTOR_WORD_COUNT * index;
ancestors[record] = ancestor;
ancestors[record + 1u] = bottleneck;
ancestors[record + 2u] = select(0u, 1u, index == state[stateOffset + SINK]);`,n));for(let e=0;e<a.doublingRounds;e++){let r=F[e%2],i=F[1-e%2];C.push(v(`${t}-double-${e}`,o,[_(`previous`,r),m(`next`,i)],`
let currentRecord = previousOffset + ANCESTOR_WORD_COUNT * index;
let ancestorRecord = previousOffset + ANCESTOR_WORD_COUNT * previous[currentRecord];
let nextRecord = nextOffset + ANCESTOR_WORD_COUNT * index;
next[nextRecord] = previous[ancestorRecord];
next[nextRecord + 1u] = min(previous[currentRecord + 1u], previous[ancestorRecord + 1u]);
next[nextRecord + 2u] = previous[currentRecord + 2u];`,n),v(`${t}-mark-${e}`,o,[_(`previous`,r),h(`next`,i)],`
let currentRecord = previousOffset + ANCESTOR_WORD_COUNT * index;
if (previous[currentRecord + 2u] != 0u) {
  let ancestorRecord = nextOffset + ANCESTOR_WORD_COUNT * previous[currentRecord];
  atomicOr(&next[ancestorRecord + 2u], 1u);
}`,n))}let c=F[a.doublingRounds%2];C.push(v(`${t}-commit-volume`,1,[_(`ancestors`,c),_(`depths`,N),m(`state`,b),m(`lengths`,i.lengths),m(`volumes`,i.volumes),D.binding],`
let sink = state[stateOffset + SINK];
let row = state[stateOffset + EXTRACTED_COUNT];
let bottleneck = ancestors[ancestorsOffset + ANCESTOR_WORD_COUNT * sink + 1u];
let volume = min(bottleneck, state[stateOffset + REMAINING_VALUE]);
state[stateOffset + PATH_VOLUME] = volume;
state[stateOffset + REMAINING_VALUE] -= volume;
let nextRow = row + 1u;
state[stateOffset + EXTRACTED_COUNT] = nextRow;
if (row < ${d}u) {
  lengths[lengthsOffset + row] = depths[depthsOffset + sink];
  volumes[volumesOffset + row] = volume;
}
if (state[stateOffset + REMAINING_VALUE] != 0u && nextRow < ${a.maximumIterations}u) {
  ${O(D,`nextRow`,A)}
}`,r),v(`${t}-commit-edges`,o,[_(`ancestors`,c),_(`predecessors`,P),_(`depths`,N),_(`state`,b),m(`residual`,M),m(`edgeRows`,i.edgeRows)],`
let edge = predecessors[predecessorsOffset + index];
if (edge == NONE || ancestors[ancestorsOffset + ANCESTOR_WORD_COUNT * index + 2u] == 0u) { return; }
// Each selected edge has one destination, giving this invocation exclusive access to its row.
residual[residualOffset + edge] -= state[stateOffset + PATH_VOLUME];
let row = state[stateOffset + EXTRACTED_COUNT] - 1u;
if (row < ${d}u) {
  let slot = depths[depthsOffset + index] - 1u;
  edgeRows[edgeRowsOffset + row * ${f}u + slot] = edge;
}`,n))}return C.push(S()),C}var we=65536,Te=1024,X=3,Z=8,Ee={valid:0,complete:1,value:2,unserved:3,augmentations:4,cost:5,cutCapacity:6,cutCertified:7};function Q(e,t){return e.solver===`parallel`||(e.solver??`auto`)===`auto`&&(e.mode!==void 0||e.maximumCostPhases!==void 0||e.topology!==void 0||e.nodeCount>128||t>1024)?`parallel`:`reference`}function De(e,t,r,i){n(e,t.solver===void 0||[`auto`,`reference`,`parallel`].includes(t.solver),`solver must be auto, reference or parallel`);let a=Q(t,r);return a===`reference`&&Oe(e,t),n(e,t.mode===void 0||[`primal-dual`,`successive-shortest-path`].includes(t.mode),`mode must be primal-dual or successive-shortest-path`),n(e,t.mode===void 0||i,`mode requires costs`),a===`parallel`&&(n(e,!i||t.maximumRelabels===void 0,`maximumRelabels requires uncosted parallel flow`),n(e,t.maximumCostPhases===void 0||i&&t.mode!==`successive-shortest-path`,`maximumCostPhases requires costed primal-dual mode`)),a}function Oe(e,t){n(e,t.maximumRelaxationRounds===void 0&&t.maximumRelabels===void 0&&t.mode===void 0&&t.maximumCostPhases===void 0,`maximumRelaxationRounds, maximumRelabels, mode and maximumCostPhases require solver parallel`)}var ke=class{id;props;solver;estimatedCommandNodeCount;pathSchedule;constructor(t){let r=Ae(t);this.props=r,this.id=r.id??`network-flow`;let{id:i}=this;if(this.solver=De(i,r,r.edges.length,!!r.costs),f(i,`maximumAugmentations`,r.maximumAugmentations??Te,0,we),this.pathSchedule=_e(i,r.nodeCount,r.edges.length,r.output.paths?.volumes.length,r.pathDecomposition),this.estimatedCommandNodeCount=(this.solver===`parallel`?ie(r):1+Number(!!r.topology)+Number(O(r.output.status).length>0))+(this.pathSchedule?ve(this.pathSchedule):r.output.paths?2:0)+Number(r.output.paths?.status.iterationCount!==void 0),this.solver===`parallel`)ae(i,r,this.estimatedCommandNodeCount);else if(f(i,`nodeCount`,r.nodeCount,2,128),f(i,`edges rows`,r.edges.length,0,w),this.pathSchedule&&h(i,this.estimatedCommandNodeCount),r.topology){let e=c(i,r.topology);n(i,e.nodeCount===r.nodeCount&&e.edgeCount===r.edges.length,`topology must hold nodeCount vertices and one neighbor per original edge`)}p(r.edges,[`uint32x2`],this.id);for(let e of[r.capacities,r.costs,r.parameters,r.output.flow,r.output.cut,r.output.summary])e&&p(e,[`uint32`],this.id);n(i,r.capacities.length===r.edges.length,`capacities must hold one row per edge`),n(i,!r.costs||r.costs.length===r.edges.length,`costs must hold one row per edge`),n(i,r.parameters.length===X,`parameters must hold ${X} rows: source, sink, required flow`),n(i,r.output.flow.length===r.edges.length,`output.flow must hold one row per edge`),n(i,r.output.cut.length===r.nodeCount,`output.cut must hold nodeCount rows`),n(i,r.output.summary.length===Z,`output.summary must hold ${Z} rows`),r.output.exactCost&&(p(r.output.exactCost,[`uint32x2`],this.id),n(i,r.output.exactCost.length===1,`output.exactCost must hold one row`)),le(i,r.nodeCount,r.edges.length,r.output.paths,this.pathSchedule),k(i,[r.output.flow,r.output.cut,r.output.summary,...r.output.exactCost?[r.output.exactCost]:[],...U(r.output.paths)],r.output.status),e(this.id,$(r.output),[r.edges,r.capacities,r.costs,r.parameters,...r.topology?l(r.topology):[]])}getCommandNodes(e){let{props:n,id:r}=this;for(let[t,a]of[n.edges,n.capacities,n.costs,n.parameters,...n.topology?l(n.topology):[],...$(n.output)].entries())a&&d(e.device,r,`view ${t} aligned binding range`,i(a).size,`reduce the view length or its alignment prefix`);t(e,r,Object.fromEntries([n.edges,n.capacities,n.costs,n.parameters,...n.topology?l(n.topology):[],...$(n.output)].map((e,t)=>[`view ${t}`,e]))),this.pathSchedule&&this.pathSchedule.maximumIterations>0&&xe(e,r,n.nodeCount,n.edges.length,this.pathSchedule);let a=this.solver===`parallel`?oe(e,r,n):[y(e,{id:r,operation:`GPUNetworkFlow`,variant:n.costs?`minimum-cost`:`maximum-flow`,invocationCount:1,workgroupSize:2,bindings:[{name:`edges`,view:n.edges,type:`u32`,access:`read`},{name:`capacities`,view:n.capacities,type:`u32`,access:`read`},...n.costs?[{name:`costs`,view:n.costs,type:`u32`,access:`read`}]:[],{name:`parameters`,view:n.parameters,type:`u32`,access:`read`},{name:`flow`,view:n.output.flow,type:`u32`,access:`read_write`},{name:`cut`,view:n.output.cut,type:`u32`,access:`read_write`},{name:`summary`,view:n.output.summary,type:`u32`,access:`read_write`},...n.output.exactCost?[{name:`exactCost`,view:n.output.exactCost,type:`u32`,access:`read_write`}]:[]],declarations:`const NODE_COUNT: u32 = ${n.nodeCount}u;
const EDGE_COUNT: u32 = ${n.edges.length}u;
const MAXIMUM_AUGMENTATIONS: u32 = ${n.maximumAugmentations??1024}u;
fn edgeCost(edge: u32) -> i32 { return ${n.costs?`i32(costs[costsOffset + edge])`:`0`}; }`,body:`${n.output.exactCost?`exactCost[exactCostOffset] = 0u; exactCost[exactCostOffset + 1u] = 0u;`:``}
for (var word = 0u; word < 8u; word++) { summary[summaryOffset + word] = 0u; }
for (var edge = 0u; edge < EDGE_COUNT; edge++) { flow[flowOffset + edge] = 0u; }
for (var vertex = 0u; vertex < NODE_COUNT; vertex++) { cut[cutOffset + vertex] = 0u; }
let source = parameters[parametersOffset];
let destination = parameters[parametersOffset + 1u];
let required = parameters[parametersOffset + 2u];
if (source >= NODE_COUNT || destination >= NODE_COUNT || source == destination) { return; }
var totalCapacity = 0u;
for (var edge = 0u; edge < EDGE_COUNT; edge++) {
  let endpoints = vec2<u32>(edges[edgesOffset + 2u * edge], edges[edgesOffset + 2u * edge + 1u]);
  let capacity = capacities[capacitiesOffset + edge];
  if (any(endpoints >= vec2<u32>(NODE_COUNT)) || capacity > ${E}u - totalCapacity || edgeCost(edge) < 0 || edgeCost(edge) > ${T}) { return; }
  totalCapacity += capacity;
}
summary[summaryOffset] = 1u;
var value = 0u;
var augmentations = 0u;
var complete = false;
var exhausted = false;
var distances: array<i32, ${n.nodeCount}>;
var predecessor: array<u32, ${n.nodeCount}>;
var reversed: array<bool, ${n.nodeCount}>;
loop {
  for (var vertex = 0u; vertex < NODE_COUNT; vertex++) {
    distances[vertex] = 0x3fffffff;
    predecessor[vertex] = 0xffffffffu;
  }
  distances[source] = 0;
  for (var round = 1u; round < NODE_COUNT; round++) {
    var changed = false;
    for (var edge = 0u; edge < EDGE_COUNT; edge++) {
      let endpoints = vec2<u32>(edges[edgesOffset + 2u * edge], edges[edgesOffset + 2u * edge + 1u]);
      let edgeFlow = flow[flowOffset + edge];
      let cost = edgeCost(edge);
      if (edgeFlow < capacities[capacitiesOffset + edge] && distances[endpoints.x] != 0x3fffffff && distances[endpoints.x] + cost < distances[endpoints.y]) {
        distances[endpoints.y] = distances[endpoints.x] + cost;
        predecessor[endpoints.y] = edge;
        reversed[endpoints.y] = false;
        changed = true;
      }
      if (edgeFlow > 0u && distances[endpoints.y] != 0x3fffffff && distances[endpoints.y] - cost < distances[endpoints.x]) {
        distances[endpoints.x] = distances[endpoints.y] - cost;
        predecessor[endpoints.x] = edge;
        reversed[endpoints.x] = true;
        changed = true;
      }
    }
    if (!changed) { break; }
  }
  exhausted = distances[destination] == 0x3fffffff;
  if (exhausted || value == required) { complete = true; break; }
  if (augmentations == MAXIMUM_AUGMENTATIONS) { break; }
  var increment = min(${E}u, required - value);
  var cursor = destination;
  var hops = 0u;
  loop {
    if (cursor == source || hops == NODE_COUNT) { break; }
    let edge = predecessor[cursor];
    if (edge >= EDGE_COUNT) { summary[summaryOffset] = 0u; return; }
    let endpoints = vec2<u32>(edges[edgesOffset + 2u * edge], edges[edgesOffset + 2u * edge + 1u]);
    increment = min(increment, select(capacities[capacitiesOffset + edge] - flow[flowOffset + edge], flow[flowOffset + edge], reversed[cursor]));
    cursor = select(endpoints.x, endpoints.y, reversed[cursor]);
    hops++;
  }
  if (cursor != source || increment == 0u) { summary[summaryOffset] = 0u; return; }
  cursor = destination;
  loop {
    if (cursor == source) { break; }
    let edge = predecessor[cursor];
    let endpoints = vec2<u32>(edges[edgesOffset + 2u * edge], edges[edgesOffset + 2u * edge + 1u]);
    if (reversed[cursor]) { flow[flowOffset + edge] -= increment; }
    else { flow[flowOffset + edge] += increment; }
    cursor = select(endpoints.x, endpoints.y, reversed[cursor]);
  }
  value += increment;
  augmentations++;
}
var cost = 0.0; var exactLow = 0u; var exactHigh = 0u;
var cutCapacity = 0u;
for (var vertex = 0u; vertex < NODE_COUNT; vertex++) { cut[cutOffset + vertex] = select(0u, 1u, distances[vertex] != 0x3fffffff); }
for (var edge = 0u; edge < EDGE_COUNT; edge++) {
  let endpoints = vec2<u32>(edges[edgesOffset + 2u * edge], edges[edgesOffset + 2u * edge + 1u]);
  let amount = flow[flowOffset + edge]; let unitCost = u32(edgeCost(edge));
  cost += f32(amount) * f32(unitCost);
  let lowProduct = (amount & 0xffffu) * unitCost; let highProduct = (amount >> 16u) * unitCost;
  let productLow = lowProduct + (highProduct << 16u); let productHigh = (highProduct >> 16u) + select(0u, 1u, productLow < lowProduct);
  let previousLow = exactLow; exactLow += productLow; exactHigh += productHigh + select(0u, 1u, exactLow < previousLow);
  if (distances[endpoints.x] != 0x3fffffff && distances[endpoints.y] == 0x3fffffff) { cutCapacity += capacities[capacitiesOffset + edge]; }
}
${n.output.exactCost?`exactCost[exactCostOffset] = exactLow; exactCost[exactCostOffset + 1u] = exactHigh;`:``}
summary[summaryOffset + 1u] = select(0u, 1u, complete);
summary[summaryOffset + 2u] = value;
summary[summaryOffset + 3u] = select(required - value, 0u, required == 0xffffffffu);
summary[summaryOffset + 4u] = augmentations;
summary[summaryOffset + 5u] = bitcast<u32>(cost);
summary[summaryOffset + 6u] = cutCapacity;
summary[summaryOffset + 7u] = select(0u, 1u, exhausted && cutCapacity == value);`})];if(this.solver===`reference`&&n.topology&&a.push(y(e,{id:`${r}-validate-reference-topology`,operation:`GPUNetworkFlow`,variant:`validate-reference-topology`,invocationCount:1,workgroupSize:2,bindings:[{name:`edges`,view:n.edges,type:`u32`,access:`read`},{name:`offsets`,view:n.topology.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:n.topology.neighbors,type:`u32`,access:`read`},{name:`flow`,view:n.output.flow,type:`u32`,access:`read_write`},{name:`cut`,view:n.output.cut,type:`u32`,access:`read_write`},{name:`summary`,view:n.output.summary,type:`u32`,access:`read_write`},...n.output.exactCost?[{name:`exactCost`,view:n.output.exactCost,type:`u32`,access:`read_write`}]:[]],declarations:`const NODE_COUNT: u32 = ${n.nodeCount}u; const EDGE_COUNT: u32 = ${n.edges.length}u;`,body:`var valid = offsets[offsetsOffset] == 0u && offsets[offsetsOffset + NODE_COUNT] == EDGE_COUNT;
for (var vertex = 0u; vertex < NODE_COUNT; vertex++) {
  valid = valid && offsets[offsetsOffset + vertex] <= offsets[offsetsOffset + vertex + 1u] && offsets[offsetsOffset + vertex + 1u] <= EDGE_COUNT;
}
for (var edge = 0u; edge < EDGE_COUNT; edge++) {
  let source = edges[edgesOffset + 2u * edge];
  let destination = edges[edgesOffset + 2u * edge + 1u];
  if (source >= NODE_COUNT || destination >= NODE_COUNT) { valid = false; }
  else { valid = valid && edge >= offsets[offsetsOffset + source] && edge < offsets[offsetsOffset + source + 1u] && neighbors[neighborsOffset + edge] == destination; }
}
if (valid) { return; }
for (var edge = 0u; edge < EDGE_COUNT; edge++) { flow[flowOffset + edge] = 0u; }
for (var vertex = 0u; vertex < NODE_COUNT; vertex++) { cut[cutOffset + vertex] = 0u; }
for (var word = 0u; word < 8u; word++) { summary[summaryOffset + word] = 0u; }
${n.output.exactCost?`exactCost[exactCostOffset] = 0u; exactCost[exactCostOffset + 1u] = 0u;`:``}`})),a.push(...A(e,r,`GPUNetworkFlow`,n.output.summary,n.output.status,{invalidCount:`1u - summary[summaryOffset]`,iterationCount:`summary[summaryOffset + 4u]`,converged:`summary[summaryOffset] * summary[summaryOffset + 1u]`,iterationLimitReached:`summary[summaryOffset] * (1u - summary[summaryOffset + 1u])`})),n.output.paths){let t=n.output.paths;a.push(...this.pathSchedule?Ce(e,r,n,t,this.pathSchedule):ue(e,r,n.nodeCount,n.edges,n.output.flow,n.parameters,n.output.summary,t)),t.status.iterationCount&&a.push(de(e,r,t.status.requiredCount,t.status.iterationCount))}return a}};function Ae(e){let t=a(e,[`id`,`nodeCount`,`edges`,`capacities`,`costs`,`parameters`,`topology`,`solver`,`mode`,`maximumCostPhases`,`maximumAugmentations`,`maximumRelaxationRounds`,`maximumRelabels`,`pathDecomposition`,`output`]),n=a(t.output,[`flow`,`cut`,`summary`,`exactCost`,`paths`,`status`]),r=n.status;return Object.freeze({...t,pathDecomposition:ge(t.id??`network-flow`,t.pathDecomposition),topology:t.topology&&a(t.topology,[`offsets`,`neighbors`,`weights`,`nodePositions`]),output:Object.freeze({...n,paths:ce(n.paths,t.id??`network-flow`),status:r&&s(r,Array.from(new Set([...Object.keys(r),`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`])))})})}function $(e){return[e.flow,e.cut,e.summary,...e.exactCost?[e.exactCost]:[],...U(e.paths),...O(e.status)]}export{Ee as n,ke as t};