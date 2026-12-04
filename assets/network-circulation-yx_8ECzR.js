import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,I as r,O as i,_ as a,j as o,v as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as l,n as u,r as d}from"./construction-snapshot-DoJVhTks.js";import{t as f}from"./network-optimization-bindings-BSRseo5d.js";import{m as p,o as m,s as h,x as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as _}from"./uint64-wgsl-j3I60ZlC.js";import{o as v,r as y,s as b}from"./network-flow-limits-Bpty5j1Q.js";import{n as x}from"./define-run-CmSjKmXo.js";import{I as S}from"./pointer-overlay-BrluZLp7.js";import{$u as C}from"./entry-preview-BpX85BBF.js";import{s as w}from"./display-Bh6QGL9b.js";var T=[`complete`,`invalidCount`,`iterationCount`,`converged`,`iterationLimitReached`],E=128,D=v,O=b,k=y;function A(e,t,n,r,i,o){a(e,`nodeCount`,t,1,o?E:void 0),a(e,i,n,0,o?D:void 0),a(e,`maximumIterations`,r,0,o?256:void 0)}var j=`GPUNetworkCirculation`,M=5,N=2,P=`
const VALID_INPUT: u32 = stateOffset;
const REMAINING: u32 = stateOffset + 1u;
const COMPLETE: u32 = stateOffset + 2u;
const ITERATION_COUNT: u32 = stateOffset + 3u;
const INCIDENT_VERTEX_COUNT: u32 = stateOffset + 4u;
const FLOW_START: u32 = stateOffset + ${M}u;
`;function F(e,n,r,a){let{nodeCount:o,edges:s,capacities:c,costs:u,lowerBounds:d,output:f}=r,v=s.length,y=T.flatMap(e=>{let t=f.status[e];return t?[{name:e,view:t,type:`u32`,access:`read_write`}]:[]}),b={name:`exactCost`,view:f.exactCost,type:`u32`,access:`read_write`},x={name:`validity`,view:f.validity,type:`u32`,access:`read_write`},S={operation:j,workgroupSize:N};if(v===0)return[h(e,{...S,id:`${n}-empty`,variant:`empty`,invocationCount:1,bindings:[b,x,...y],body:`exactCost[exactCostOffset] = 0u;
exactCost[exactCostOffset + 1u] = 0u;
validity[validityOffset] = 1u;
${y.map(({name:e})=>`${e}[${e}Offset] = ${e===`complete`||e===`converged`?`1u`:`0u`};`).join(`
`)}`})];let C=M+v+2*o,w=C*Uint32Array.BYTES_PER_ELEMENT;t(e.device,n,`circulation state`,w,`reduce nodeCount or edges rows`),i(n,`circulation state byteLength`,w,e.device.limits.maxBufferSize,`maxBufferSize`);let E={name:`state`,view:f.validity,type:`u32`,access:`read_write`},D={...E,access:`read`},A={...E,name:`dispatch`},F={name:`costs`,view:u,type:`i32`,access:`read`},z=[{name:`edges`,view:s,type:`u32`,access:`read`},{name:`capacities`,view:c,type:`u32`,access:`read`},F];d&&z.push({name:`lowerBounds`,view:d,type:`u32`,access:`read`});let B=[...z,E,A],V=[...z,E],H=[D,A],U=[D,F,{name:`flow`,view:f.flow,type:`u32`,access:`read_write`},b,x],W=[D,...y];for(let[t,r]of Object.entries({initialize:B,"search-0":V,...a>0?{"gate-0":H}:{},publish:U,status:W}))p(e,{...S,id:`${n}-${t}`,invocationCount:1,bindings:r});let G=g(`${n}-state`,t=>l(e,t,`uint32`,C)),K=m(e,{id:`${n}-dispatch`,operation:j,shapes:[[1,N]]});E.view=G,D.view=G,A.view=K.view;let q=`
${P}
const EDGE_COUNT: u32 = ${v}u;
const MAXIMUM_TOTAL_CAPACITY: u32 = ${O}u;
`,J=`
${q}
const NODE_COUNT: u32 = ${o}u;
const BALANCE_START: u32 = FLOW_START + EDGE_COUNT;
const INCIDENT_VERTICES_START: u32 = BALANCE_START + NODE_COUNT;
fn getLowerBound(edge: u32) -> u32 {
  return ${d?`lowerBounds[lowerBoundsOffset + edge]`:`0u`};
}
fn getBalance(vertex: u32) -> i32 {
  return bitcast<i32>(state[BALANCE_START + vertex]);
}
fn setBalance(vertex: u32, balance: i32) {
  state[BALANCE_START + vertex] = bitcast<u32>(balance);
}
`,Y=[h(e,{...S,id:`${n}-initialize`,variant:`initialize-lower-bounds`,invocationCount:1,bindings:B,declarations:J,body:`
state[VALID_INPUT] = 0u;
state[COMPLETE] = 0u;
state[REMAINING] = 0u;
state[ITERATION_COUNT] = 0u;
state[INCIDENT_VERTEX_COUNT] = 0u;
${K.armWGSL}

for (var vertex = 0u; vertex < NODE_COUNT; vertex++) {
  setBalance(vertex, 0);
}
var totalCapacity = 0u;
var incidentVertexCount = 0u;
var incidentSeen: array<bool, NODE_COUNT>;
for (var edge = 0u; edge < EDGE_COUNT; edge++) {
  let edgeTail = edges[edgesOffset + 2u * edge];
  let edgeHead = edges[edgesOffset + 2u * edge + 1u];
  let upper = capacities[capacitiesOffset + edge];
  let lower = getLowerBound(edge);
  let unitCost = costs[costsOffset + edge];
  if (edgeTail >= NODE_COUNT || edgeHead >= NODE_COUNT || lower > upper ||
      upper > MAXIMUM_TOTAL_CAPACITY - totalCapacity ||
      unitCost < -${k}i ||
      unitCost > ${k}i) {
    ${K.disarmWGSL}
    return;
  }
  totalCapacity += upper;
  state[FLOW_START + edge] = lower;
  setBalance(edgeTail, getBalance(edgeTail) - i32(lower));
  setBalance(edgeHead, getBalance(edgeHead) + i32(lower));
  for (var endpointIndex = 0u; endpointIndex < 2u; endpointIndex++) {
    let vertex = select(edgeTail, edgeHead, endpointIndex == 1u);
    if (!incidentSeen[vertex]) {
      incidentSeen[vertex] = true;
      state[INCIDENT_VERTICES_START + incidentVertexCount] = vertex;
      incidentVertexCount++;
    }
  }
}
var remaining = 0u;
for (var vertex = 0u; vertex < NODE_COUNT; vertex++) {
  remaining += u32(max(0, getBalance(vertex)));
}
state[REMAINING] = remaining;
state[INCIDENT_VERTEX_COUNT] = incidentVertexCount;
state[VALID_INPUT] = 1u;
`})];for(let t=0;t<=a;t++)Y.push(h(e,{...S,id:`${n}-search-${t}`,variant:`find-and-augment-residual`,invocationCount:1,bindings:V,declarations:`${J}
const MAXIMUM_ITERATIONS: u32 = ${a}u;
${I}`,body:L,...K.getGate(0)})),t<a&&Y.push(h(e,{...S,id:`${n}-gate-${t}`,variant:`update-dispatch`,invocationCount:1,bindings:H,declarations:P,body:`if (state[COMPLETE] != 0u || state[VALID_INPUT] == 0u) { ${K.disarmWGSL} }`}));let X={complete:`state[COMPLETE]`,converged:`state[COMPLETE]`,iterationCount:`state[ITERATION_COUNT]`,invalidCount:`1u - state[VALID_INPUT]`,iterationLimitReached:`state[VALID_INPUT] * (1u - state[COMPLETE])`};return Y.push(h(e,{...S,id:`${n}-publish`,variant:`edge-flow-and-exact-objective`,invocationCount:1,bindings:U,declarations:`${q}
${_}`,body:R}),h(e,{...S,id:`${n}-status`,variant:`named-status`,invocationCount:1,bindings:W,declarations:P,body:y.map(({name:e})=>`${e}[${e}Offset] = ${X[e]};`).join(`
`)})),Y}var I=`
const ARC_COUNT: u32 = 2u * EDGE_COUNT;
const NO_VERTEX: u32 = 0xffffffffu;
const BROKEN_SEARCH: u32 = 0xfffffffeu;
const ROOT: u32 = 0xffffffffu;
// Zero is unseen. Any other non-root value encodes the residual arc plus one.
var<private> predecessors: array<u32, NODE_COUNT>;

fn getArcTail(arc: u32) -> u32 {
  return edges[edgesOffset + arc];
}
fn getArcHead(arc: u32) -> u32 {
  return edges[edgesOffset + (arc ^ 1u)];
}
fn getArcCapacity(arc: u32) -> u32 {
  let edge = arc / 2u;
  let amount = state[FLOW_START + edge];
  return select(capacities[capacitiesOffset + edge] - amount, amount - getLowerBound(edge), (arc & 1u) != 0u);
}
fn getArcCost(arc: u32) -> i32 {
  let unitCost = costs[costsOffset + arc / 2u];
  return select(unitCost, -unitCost, (arc & 1u) != 0u);
}

// Positive balances are reachable from the virtual source. Negative balances have arcs to
// the virtual sink. Reverse arcs at the two virtual vertices cannot lie on a simple BFS path.
fn findFeasibilityPath() -> u32 {
  var queue: array<u32, NODE_COUNT>;
  var queueLength = 0u;
  for (var vertex = 0u; vertex < NODE_COUNT; vertex++) {
    if (getBalance(vertex) > 0) {
      predecessors[vertex] = ROOT;
      queue[queueLength] = vertex;
      queueLength++;
    }
  }
  for (var queueIndex = 0u; queueIndex < queueLength; queueIndex++) {
    let vertex = queue[queueIndex];
    if (getBalance(vertex) < 0) { return vertex; }
    for (var arc = 0u; arc < ARC_COUNT; arc++) {
      if (getArcTail(arc) != vertex || getArcCapacity(arc) == 0u) { continue; }
      let neighbor = getArcHead(arc);
      if (predecessors[neighbor] == 0u) {
        predecessors[neighbor] = arc + 1u;
        queue[queueLength] = neighbor;
        queueLength++;
      }
    }
  }
  return NO_VERTEX;
}

fn findNegativeCycle() -> u32 {
  // Every incident vertex starts at zero, equivalent to a virtual source in each component.
  // Isolated vertices cannot participate, so they do not add sweeps or distance copies.
  let incidentVertexCount = state[INCIDENT_VERTEX_COUNT];
  var distances: array<i32, NODE_COUNT>;
  var nextDistances: array<i32, NODE_COUNT>;
  var updatedVertex = NO_VERTEX;
  for (var sweep = 0u; sweep < incidentVertexCount; sweep++) {
    updatedVertex = NO_VERTEX;
    for (var arc = 0u; arc < ARC_COUNT; arc++) {
      if (getArcCapacity(arc) == 0u) { continue; }
      let neighbor = getArcHead(arc);
      let candidate = distances[getArcTail(arc)] + getArcCost(arc);
      if (candidate < nextDistances[neighbor]) {
        nextDistances[neighbor] = candidate;
        predecessors[neighbor] = arc + 1u;
        updatedVertex = neighbor;
      }
    }
    if (updatedVertex == NO_VERTEX) { return NO_VERTEX; }
    for (var incidentIndex = 0u; incidentIndex < incidentVertexCount; incidentIndex++) {
      let vertex = state[INCIDENT_VERTICES_START + incidentIndex];
      distances[vertex] = nextDistances[vertex];
    }
  }
  // An improvement on the last incident-vertex sweep reaches a negative cycle.
  // Walk back far enough to be on the cycle itself.
  var vertex = updatedVertex;
  for (var hop = 0u; hop < incidentVertexCount; hop++) {
    let predecessor = predecessors[vertex];
    if (predecessor == 0u) { return BROKEN_SEARCH; }
    vertex = getArcTail(predecessor - 1u);
  }
  return vertex;
}
`,L=`
let needsFeasibility = state[REMAINING] != 0u;
var endpoint = NO_VERTEX;
if (needsFeasibility) {
  endpoint = findFeasibilityPath();
} else {
  endpoint = findNegativeCycle();
}
if (endpoint == NO_VERTEX) {
  // No balancing path proves infeasibility; no negative cycle proves minimum cost.
  state[COMPLETE] = 1u;
  return;
}
if (endpoint == BROKEN_SEARCH) {
  state[VALID_INPUT] = 0u;
  return;
}
// One read-only terminal probe distinguishes a solved final iteration from a budget exit.
if (state[ITERATION_COUNT] >= MAXIMUM_ITERATIONS) { return; }

var increment = MAXIMUM_TOTAL_CAPACITY;
var cursor = endpoint;
var arcCount = 0u;
loop {
  let predecessor = predecessors[cursor];
  if ((needsFeasibility && predecessor == ROOT) ||
      (!needsFeasibility && arcCount != 0u && cursor == endpoint)) {
    break;
  }
  if (arcCount >= state[INCIDENT_VERTEX_COUNT] || predecessor == 0u) {
    state[VALID_INPUT] = 0u;
    return;
  }
  let arc = predecessor - 1u;
  increment = min(increment, getArcCapacity(arc));
  cursor = getArcTail(arc);
  arcCount++;
}
if (needsFeasibility) {
  increment = min(increment, u32(min(getBalance(cursor), -getBalance(endpoint))));
  setBalance(cursor, getBalance(cursor) - i32(increment));
  setBalance(endpoint, getBalance(endpoint) + i32(increment));
  state[REMAINING] -= increment;
}
cursor = endpoint;
for (var hop = 0u; hop < arcCount; hop++) {
  let arc = predecessors[cursor] - 1u;
  let edge = arc / 2u;
  if ((arc & 1u) == 0u) {
    state[FLOW_START + edge] += increment;
  } else {
    state[FLOW_START + edge] -= increment;
  }
  cursor = getArcTail(arc);
}
state[ITERATION_COUNT] += 1u;
`,R=`
let validInput = state[VALID_INPUT] != 0u;
validity[validityOffset] = select(0u, 1u, validInput && state[REMAINING] == 0u);
var objective = vec2<u32>(0u, 0u);
for (var edge = 0u; edge < EDGE_COUNT; edge++) {
  var amount = 0u;
  if (validInput) {
    amount = state[FLOW_START + edge];
    let unitCost = costs[costsOffset + edge];
    let product = multiplyUint32Wide(amount, u32(abs(unitCost)));
    if (unitCost < 0) {
      objective = subtractUint64(objective, product);
    } else {
      objective = addUint64(objective, product);
    }
  }
  flow[flowOffset + edge] = amount;
}
// Shared arithmetic uses (high, low); the public port stores [low, high].
exactCost[exactCostOffset] = objective.y;
exactCost[exactCostOffset + 1u] = objective.x;
`,z=class{id;estimatedCommandNodeCount;props;maximumIterations;constructor(t){let n=u(t,[`id`,`nodeCount`,`edges`,`capacities`,`costs`,`lowerBounds`,`maximumIterations`,`output`]),i=n.id??`network-circulation`;e(i,!!n.output,`output must include flow, exactCost, validity and status`);let a=u(n.output,[`flow`,`exactCost`,`validity`,`status`]);e(i,!!a.status,`output.status must include complete`);let l=d(i,a.status,T);e(i,l.complete!==void 0,`output.status.complete must be one uint32 row`),this.id=i,this.props=Object.freeze({...n,output:Object.freeze({...a,status:l})}),this.maximumIterations=n.maximumIterations??64;let f={edges:n.edges,capacities:n.capacities,costs:n.costs,lowerBounds:n.lowerBounds};for(let[e,t,r]of[[`edges`,n.edges,`uint32x2`],[`capacities`,n.capacities,`uint32`],[`costs`,n.costs,`sint32`],...n.lowerBounds===void 0?[]:[[`lowerBounds`,n.lowerBounds,`uint32`]],[`output.flow`,a.flow,`uint32`],[`output.exactCost`,a.exactCost,`uint32x2`],[`output.validity`,a.validity,`uint32`]])o(t,[r],`${i} ${e}`,i);let p=n.edges.length;A(i,n.nodeCount,p,this.maximumIterations,`edges rows`,!0);for(let[t,n]of Object.entries(f))t!==`edges`&&n!==void 0&&e(i,n.length===p,`${t} must hold one row per edge`);e(i,a.flow.length===p,`output.flow must hold one row per edge`),e(i,a.exactCost.length===1,`output.exactCost must hold one row`),e(i,a.validity.length===1,`output.validity must hold one row`);let m={"output.flow":a.flow,"output.exactCost":a.exactCost,"output.validity":a.validity,...B(l)};for(let t of T){let n=l[t];if(n===void 0)continue;let r=`output.status.${t}`;o(n,[`uint32`],`${i} ${r}`,i),e(i,n.length===1,`${r} must hold one row`)}c(i,m,f);let h=new Map;for(let[t,n]of Object.entries(m)){if(n===void 0)continue;let a=r(n),o=h.get(a);e(i,o===void 0,`${t} must use a distinct buffer from ${o}`),h.set(a,t)}this.estimatedCommandNodeCount=p===0?1:2*this.maximumIterations+4,s(i,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:r}=this,{edges:i,capacities:a,costs:o,lowerBounds:s,output:c}=r;return i.length===0&&n(t,e,[i,a,o,s,c.flow]),f(e,t,{...i.length>0?{edges:i,capacities:a,costs:o,lowerBounds:s,"output.flow":c.flow}:{},"output.exactCost":c.exactCost,"output.validity":c.validity,...B(c.status)}),F(e,t,r,this.maximumIterations)}};function B(e){return Object.fromEntries(T.map(t=>[`output.status.${t}`,e[t]]))}var V=x({parameters:C,rebuildOn:[`maximumIterations`],caption:`Brighter arcs carry more flow. The lower bound sets the minimum on the bottom-left arc.`,createInputs:({world:e})=>{let t=Uint32Array.of(0,1,1,0,1,2,2,0,3,4,4,5,5,3),n=t.length/2,r=Uint32Array.from(t,(e,t)=>Math.floor(t/2)+t%2*n),i=Float32Array.from([[.1,.27,.46,.27],[.46,.37,.1,.37],[.46,.37,.28,.78],[.28,.78,.1,.37],[.57,.27,.92,.27],[.92,.27,.745,.78],[.745,.78,.57,.27]].flat(),(t,n)=>t*(n%2==0?e.width:1)),a=new Float32Array(i.length);for(let e=0;e<n;e++)a.set(i.subarray(e*4,e*4+2),e*2),a.set(i.subarray(e*4+2,e*4+4),(n+e)*2);return{arcs:t,edges:r,positions:a,segments:i,costs:Int32Array.of(5,7,-3,4,-4,1,1)}},build(e,t,n){let r=t.costs.length,i=new Uint32Array(r),a=e.allocate(`lower-bounds`,`uint32`,r),o=e.allocate(`flow`,`uint32`,r),s=e.allocate(`complete`,`uint32`,1),c=e.allocate(`validity`,`uint32`,1);return e.graph.add(new z({nodeCount:6,edges:e.upload(`arcs`,`uint32x2`,t.arcs).view,capacities:e.upload(`capacities`,`uint32`,Uint32Array.of(6,6,6,6,5,5,5)).view,costs:e.upload(`costs`,`sint32`,t.costs).view,lowerBounds:a.view,maximumIterations:n.maximumIterations,output:{flow:o.view,exactCost:e.allocate(`exact-cost`,`uint32x2`,1).view,validity:c.view,status:{complete:s.view}}})),{outputs:{nodes:e.upload(`arc-ends`,`float32x2`,t.positions),edges:e.upload(`display-edges`,`uint32x2`,t.edges),amounts:w(e,{id:`circulation-flow`,source:o,count:r}),flow:o,complete:s,validity:c},update:e=>{i[0]=e.lowerBounds,a.write(i)}}},interaction:{kind:`probe`,hint:`inspect arc flow`,rest:[.28,.73],resolve(e,{inputs:t,outputs:n,peek:r}){let i=S(t.segments,e.x,e.y);if(!i)return{};let a=i.index*4,o=r(n.flow)?.[i.index],s=r(n.complete)?.[0],c=r(n.validity)?.[0]?s?`optimal`:`feasible`:s?`infeasible`:`imbalanced`;return{glyphs:[{shape:`arrow`,from:[t.segments[a],t.segments[a+1]],to:[t.segments[a+2],t.segments[a+3]]}],spotlight:null,readout:o===void 0?`Reading flow`:`flow ${o} · unit cost ${t.costs[i.index]} · ${c}`}}},draw:({outputs:e})=>[{layer:`segments`,nodes:e.nodes,edges:e.edges,context:!0,radius:2},{layer:`segments`,nodes:e.nodes,edges:e.edges,values:e.amounts,ramp:`sequential`,range:[0,6],fade:!0,radius:5}]});export{V as default};