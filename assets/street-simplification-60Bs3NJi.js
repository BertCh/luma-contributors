import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{D as a,N as o,_ as s,j as c,v as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as u,o as d,s as f}from"./network-view-utils-Byx8CXxa.js";import{t as p}from"./gpu-scan-DYqXBYCv.js";import{d as m,o as h,s as g,t as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as v,n as y,t as b}from"./street-simplification-parameters-D0b4JhAl.js";import{n as x}from"./define-run-CmSjKmXo.js";import{P as S}from"./pointer-overlay-BrluZLp7.js";import{bu as C}from"./entry-preview-BpX85BBF.js";var w=`const NONE: u32 = 0xffffffffu;`,T=`
const CLOSED_COST: u32 = 0x7f800000u;
fn isOpenCost(bits: u32) -> bool {
  return bits != CLOSED_COST;
}`,E=`
fn getStartNode(halfEdge: u32) -> u32 {
  return edgeNodes[edgeNodesOffset + halfEdge];
}
fn getEndNode(halfEdge: u32) -> u32 {
  return getStartNode(halfEdge ^ 1u);
}`,D=`
${T}
fn getCostBits(halfEdge: u32) -> u32 {
  return bitcast<u32>(edgeCosts[edgeCostsOffset + halfEdge]);
}`,O=`
fn getPosition(node: u32) -> vec2<f32> {
  let base = nodePositionsOffset + node * 2u;
  return vec2<f32>(nodePositions[base], nodePositions[base + 1u]);
}
fn getOutwardDirection(halfEdge: u32) -> vec2<f32> {
  // Keep both displacement components for the turn predicate before any slope normalization.
  return getPosition(getEndNode(halfEdge)) - getPosition(getStartNode(halfEdge));
}`,k=`
${w}
${D}
const MINIMUM_NORMAL_BITS: u32 = 0x00800000u;
const MINIMUM_COORDINATE_MAGNITUDE: f32 = 0x1p${v}f;
fn isAcceptedCost(bits: u32) -> bool {
  // 2^95 times at most 2^20 edges is at most 2^115, including tree rounding.
  return bits == CLOSED_COST || (bits & 0x7fffffffu) == 0u ||
    (bits >= MINIMUM_NORMAL_BITS && bits <= bitcast<u32>(0x1p95f));
}
fn isAcceptedCoordinate(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return magnitude == 0u ||
    (magnitude >= bitcast<u32>(MINIMUM_COORDINATE_MAGNITUDE) &&
      magnitude <= bitcast<u32>(0x1p120f));
}
fn isAcceptedNode(node: u32) -> bool {
  let base = nodePositionsOffset + node * 2u;
  return isAcceptedCoordinate(nodePositions[base]) &&
    isAcceptedCoordinate(nodePositions[base + 1u]);
}`,A=`
  let firstHalfEdge = index * 2u;
  let firstNode = edgeNodes[edgeNodesOffset + firstHalfEdge];
  let secondNode = edgeNodes[edgeNodesOffset + firstHalfEdge + 1u];
  let forwardCost = getCostBits(firstHalfEdge);
  let reverseCost = getCostBits(firstHalfEdge + 1u);
  edgeValidity[edgeValidityOffset + index] = 0u;
  if (firstNode >= NODE_COUNT || secondNode >= NODE_COUNT ||
      edgeIds[edgeIdsOffset + index] == NONE ||
      !isAcceptedCost(forwardCost) || !isAcceptedCost(reverseCost) ||
      (!isOpenCost(forwardCost) && !isOpenCost(reverseCost))) {
    atomicAdd(&invalidCount[invalidCountOffset], 1u);
    return;
  }
  if (!isAcceptedNode(firstNode) || !isAcceptedNode(secondNode)) {
    atomicAdd(&invalidCount[invalidCountOffset], 1u);
    return;
  }
  edgeValidity[edgeValidityOffset + index] = 1u;
  // A self-loop contributes two different incidences, both at the same node.
  atomicAdd(&degree[degreeOffset + firstNode], 1u);
  atomicAdd(&degree[degreeOffset + secondNode], 1u);
  atomicXor(&incidence[incidenceOffset + firstNode], firstHalfEdge);
  atomicXor(&incidence[incidenceOffset + secondNode], firstHalfEdge + 1u);`,j=`
${w}
${E}
${D}
const CYCLE_WORDS: u32 = 2u;
fn getStreetSuccessor(halfEdge: u32, endNode: u32) -> u32 {
  if (getStartNode(halfEdge) == endNode || degree[degreeOffset + endNode] != 2u
      || isPreservedNode(endNode)) {
    return NONE;
  }
  let returnHalfEdge = halfEdge ^ 1u;
  // With precisely two incidences, XOR cancels the known incidence and gives the other one.
  let other = incidence[incidenceOffset + endNode] ^ returnHalfEdge;
  if (getEndNode(other) == getStartNode(halfEdge) || getEndNode(other) == endNode) {
    return NONE;
  }
  if (isOpenCost(getCostBits(halfEdge)) != isOpenCost(getCostBits(other)) ||
      isOpenCost(getCostBits(returnHalfEdge)) != isOpenCost(getCostBits(other ^ 1u))) {
    return NONE;
  }
  return other;
}`,M=`
  let base = index * CYCLE_WORDS;
  var successor = NONE;
  var startNode = NONE;
  if (edgeValidity[edgeValidityOffset + index / 2u] != 0u) {
    startNode = getStartNode(index);
    successor = getStreetSuccessor(index, getEndNode(index));
  }
  links[linksOffset + index] = successor;
  state[stateOffset + base] = successor;
  state[stateOffset + base + 1u] = startNode;`,ee=`
  let base = index * STATE_WORDS;
  var successor = state[stateOffset + base];
  var minimumNode = state[stateOffset + base + 1u];
  if (successor != NONE) {
    let extension = successor * STATE_WORDS;
    successor = state[stateOffset + extension];
    minimumNode = min(minimumNode, state[stateOffset + extension + 1u]);
  }
  nextState[nextStateOffset + base] = successor;
  nextState[nextStateOffset + base + 1u] = minimumNode;`,N=`
const PATH_WORDS: u32 = 5u;
const LAST_HALF_EDGE_WORD: u32 = 1u;
const LENGTH_WORD: u32 = 2u;
const BEARING_HALF_EDGE_WORD: u32 = 3u;
const COST_WORD: u32 = 4u;`,te=`
${w}
${E}
${D}
${O}
${N}
const CYCLE_WORDS: u32 = 2u;`,ne=`
  let base = index * PATH_WORDS;
  var successor = NONE;
  var bearingHalfEdge = NONE;
  var length = 0u;
  var costBits = CLOSED_COST;
  if (edgeValidity[edgeValidityOffset + index / 2u] != 0u) {
    let cycleBase = cycleStateOffset + index * CYCLE_WORDS;
    successor = links[linksOffset + index];
    // Any successor that survived a span covering every physical edge is on a pure cycle.
    // Both orientations computed the same minimum node. Break the link arriving there.
    if (cycleState[cycleBase] != NONE && getEndNode(index) == cycleState[cycleBase + 1u]) {
      successor = NONE;
    }
    if (any(getOutwardDirection(index) != vec2<f32>(0.0))) {
      bearingHalfEdge = index;
    }
    costBits = getCostBits(index);
    length = 1u;
  }
  state[stateOffset + base] = successor;
  state[stateOffset + base + LAST_HALF_EDGE_WORD] = index;
  state[stateOffset + base + LENGTH_WORD] = length;
  state[stateOffset + base + BEARING_HALF_EDGE_WORD] = bearingHalfEdge;
  state[stateOffset + base + COST_WORD] = costBits;`,re=`${T}
${N}`,ie=`
  let base = stateOffset + index * STATE_WORDS;
  var successor = state[base];
  var lastHalfEdge = state[base + LAST_HALF_EDGE_WORD];
  var length = state[base + LENGTH_WORD];
  var bearingHalfEdge = state[base + BEARING_HALF_EDGE_WORD];
  var costBits = state[base + COST_WORD];
  if (successor != NONE) {
    let extension = stateOffset + successor * STATE_WORDS;
    successor = state[extension];
    lastHalfEdge = state[extension + LAST_HALF_EDGE_WORD];
    length += state[extension + LENGTH_WORD];
    if (bearingHalfEdge == NONE) {
      bearingHalfEdge = state[extension + BEARING_HALF_EDGE_WORD];
    }
    let extensionCostBits = state[extension + COST_WORD];
    if (isOpenCost(costBits) && isOpenCost(extensionCostBits)) {
      // This is a chain summary. Routing with the original rounding uses the source edge costs.
      costBits = bitcast<u32>(bitcast<f32>(costBits) + bitcast<f32>(extensionCostBits));
    } else {
      costBits = CLOSED_COST;
    }
  }
  let destination = nextStateOffset + index * STATE_WORDS;
  nextState[destination] = successor;
  nextState[destination + LAST_HALF_EDGE_WORD] = lastHalfEdge;
  nextState[destination + LENGTH_WORD] = length;
  nextState[destination + BEARING_HALF_EDGE_WORD] = bearingHalfEdge;
  nextState[destination + COST_WORD] = costBits;`,ae=N,P=`
  let base = pathStateOffset + index * PATH_WORDS;
  let reverseBase = pathStateOffset + (index ^ 1u) * PATH_WORDS;
  let lastHalfEdge = pathState[base + LAST_HALF_EDGE_WORD];
  let length = pathState[base + LENGTH_WORD];
  // The opposite walk ends immediately only at a chain head. Between the two heads, use
  // the smaller outward half-edge so row ordering is independent of atomics and travel rights.
  let isHead = length > 0u && pathState[reverseBase + LENGTH_WORD] == 1u &&
    index < (lastHalfEdge ^ 1u);
  headCounts[headCountsOffset + index] = select(0u, 1u, isHead);
  sourceCounts[sourceCountsOffset + index] = select(0u, length, isHead);`,F=`
${E}
${N}`,oe=`
  let chainRow = headStarts[headStartsOffset + index];
  if (chainRow >= CHAIN_CAPACITY || sourceCounts[sourceCountsOffset + index] == 0u) { return; }
  let base = pathStateOffset + index * PATH_WORDS;
  let lastHalfEdge = pathState[base + LAST_HALF_EDGE_WORD];
  let reverseBase = pathStateOffset + (lastHalfEdge ^ 1u) * PATH_WORDS;
  ids[idsOffset + chainRow] = index;
  chainNodes[chainNodesOffset + chainRow * 2u] = getStartNode(index);
  chainNodes[chainNodesOffset + chainRow * 2u + 1u] = getEndNode(lastHalfEdge);
  chainCosts[chainCostsOffset + chainRow * 2u] = bitcast<f32>(pathState[base + COST_WORD]);
  chainCosts[chainCostsOffset + chainRow * 2u + 1u] = bitcast<f32>(pathState[reverseBase + COST_WORD]);`,se=`
${w}
${E}
${O}
${N}
fn getBearing(halfEdge: u32) -> vec2<f32> {
  if (halfEdge == NONE) { return vec2<f32>(0.0); }
  return getOutwardDirection(halfEdge);
}`,ce=`
  let chainRow = headStarts[headStartsOffset + index];
  let sourceCount = sourceCounts[sourceCountsOffset + index];
  if (chainRow >= CHAIN_CAPACITY || sourceCount == 0u) { return; }
  let base = pathStateOffset + index * PATH_WORDS;
  let reverseHead = pathState[base + LAST_HALF_EDGE_WORD] ^ 1u;
  let reverseBase = pathStateOffset + reverseHead * PATH_WORDS;
  let first = getBearing(pathState[base + BEARING_HALF_EDGE_WORD]);
  let second = getBearing(pathState[reverseBase + BEARING_HALF_EDGE_WORD]);
  let bearingBase = endpointBearingsOffset + chainRow * 4u;
  endpointBearings[bearingBase] = first.x;
  endpointBearings[bearingBase + 1u] = first.y;
  endpointBearings[bearingBase + 2u] = second.x;
  endpointBearings[bearingBase + 3u] = second.y;
  chainOffsets[chainOffsetsOffset + chainRow + 1u] =
    sourceStarts[sourceStartsOffset + index] + sourceCount;`,le=N,ue=`
  let forwardHalfEdge = index * 2u;
  let forwardBase = pathStateOffset + forwardHalfEdge * PATH_WORDS;
  let reverseBase = forwardBase + PATH_WORDS;
  let forwardLength = pathState[forwardBase + LENGTH_WORD];
  if (forwardLength == 0u) { return; }
  let forwardHead = pathState[reverseBase + LAST_HALF_EDGE_WORD] ^ 1u;
  let reverseHead = pathState[forwardBase + LAST_HALF_EDGE_WORD] ^ 1u;
  let canonicalHead = min(forwardHead, reverseHead);
  if (headStarts[headStartsOffset + canonicalHead] >= CHAIN_CAPACITY) { return; }
  let useForward = forwardHead < reverseHead;
  // The opposite walk includes this edge, so its length minus one is the rank from the head.
  let precedingCount = select(forwardLength, pathState[reverseBase + LENGTH_WORD], useForward) - 1u;
  let destination = sourceStarts[sourceStartsOffset + canonicalHead] + precedingCount;
  sourceEdgeIds[sourceEdgeIdsOffset + destination] = edgeIds[edgeIdsOffset + index];
  sourceEdgeRows[sourceEdgeRowsOffset + destination] = index;
  sourceEdgeDirections[sourceEdgeDirectionsOffset + destination] = select(1u, 0u, useForward);`,I=`GPUStreetSimplification`;function L(e,t,r,i){let o=I,{edgeNodes:s,edgeIds:c,weights:l,nodePositions:u,preservedNodes:f,output:h}=r,{status:v,ids:y,chainNodes:b,chainCosts:x,endpointBearings:S,chainOffsets:C}=h,{sourceEdgeIds:w,sourceEdgeRows:T,sourceEdgeDirections:E}=h,D=s.length,O=D*2,N=u.length,L=y.length,z=[s,c,l,u,f,y,b,x,S,C,w,T,E,...Object.values(v)];a(t,e,z),d(t,e,z.filter(e=>e&&e.length!==0),D===0?{}:{"street node incidence table":N*4,"street cycle jump table":O*2*4,"street path jump table":O*5*4});let B=[m(`count`,v.count,`read_write`),m(`requiredCount`,v.requiredCount,`read_write`),m(`overflow`,v.overflow,`read_write`),m(`complete`,v.complete,`read_write`),m(`chainOffsets`,C,`read_write`)];if(D===0)return[g(e,{id:`${t}-publish-empty`,operation:o,variant:`publish-empty`,bindings:[...B,m(`invalidCount`,v.invalidCount,`read_write`)],invocationCount:1,body:`
  count[countOffset] = 0u;
  requiredCount[requiredCountOffset] = 0u;
  overflow[overflowOffset] = 0u;
  complete[completeOffset] = 1u;
  chainOffsets[chainOffsetsOffset] = 0u;
  invalidCount[invalidCountOffset] = 0u;`})];let V=(r,i)=>n(e,`${t}-${r}`,`uint32`,i),H=V(`degree`,N),U=V(`incidence`,N),W=V(`edge-validity`,D),G=V(`links`,O),K=V(`cycle-state`,O*2),q=V(`path-state`,O*5),J=V(`head-counts`,O),Y=V(`source-counts`,O),X=V(`head-starts`,O),Z=V(`source-starts`,O),Q=[...[[`degree`,H],[`incidence`,U],[`invalid-count`,v.invalidCount]].map(([n,r])=>_(e,{id:`${t}-clear-${n}`,operation:o,view:r,type:`u32`,value:`0u`})),g(e,{id:`${t}-register-incidence`,operation:o,variant:`register-incidence`,bindings:[m(`edgeNodes`,s),m(`edgeIds`,c),m(`edgeCosts`,l),{name:`nodePositions`,view:u,type:`u32`,access:`read`},m(`edgeValidity`,W,`read_write`),m(`degree`,H,`atomic`),m(`incidence`,U,`atomic`),m(`invalidCount`,v.invalidCount,`atomic`)],invocationCount:D,declarations:`const NODE_COUNT: u32 = ${N}u;
${k}`,body:A}),g(e,{id:`${t}-seed-cycles`,operation:o,variant:`seed-cycles`,bindings:[m(`edgeNodes`,s),m(`edgeCosts`,l),m(`degree`,H),m(`incidence`,U),m(`edgeValidity`,W),m(`links`,G,`read_write`),m(`state`,K,`read_write`),...f?[m(`preservedNodes`,f)]:[]],invocationCount:O,declarations:`
fn isPreservedNode(node: u32) -> bool {
  return ${f?`preservedNodes[preservedNodesOffset + node] != 0u`:`false`};
}
${j}`,body:M}),...R(e,{id:`${t}-cycle`,state:K,wordCount:2,halfEdgeCount:O,maximumIterations:i,declarations:`const NONE: u32 = 0xffffffffu;`,body:ee}),g(e,{id:`${t}-seed-paths`,operation:o,variant:`seed-paths`,bindings:[m(`edgeNodes`,s),m(`edgeCosts`,l),m(`nodePositions`,u),m(`edgeValidity`,W),m(`links`,G),m(`cycleState`,K),m(`state`,q,`read_write`)],invocationCount:O,declarations:te,body:ne}),...R(e,{id:`${t}-path`,state:q,wordCount:5,halfEdgeCount:O,maximumIterations:i,declarations:`const NONE: u32 = 0xffffffffu;\n${re}`,body:ie}),g(e,{id:`${t}-count-heads`,operation:o,variant:`count-heads`,bindings:[m(`pathState`,q),m(`headCounts`,J,`read_write`),m(`sourceCounts`,Y,`read_write`)],invocationCount:O,declarations:ae,body:P}),...new p({id:`${t}-head-scan`,input:J,output:X}).getCommandNodes(e),...new p({id:`${t}-source-scan`,input:Y,output:Z}).getCommandNodes(e)],$=`const CHAIN_CAPACITY: u32 = ${L}u;`;return L!==0&&Q.push(g(e,{id:`${t}-scatter-chains`,operation:o,variant:`scatter-chains`,bindings:[m(`edgeNodes`,s),m(`pathState`,q),m(`headStarts`,X),m(`sourceCounts`,Y),m(`ids`,y,`read_write`),m(`chainNodes`,b,`read_write`),m(`chainCosts`,x,`read_write`)],invocationCount:O,declarations:`${$}\n${F}`,body:oe}),g(e,{id:`${t}-scatter-bearings`,operation:o,variant:`scatter-bearings`,bindings:[m(`edgeNodes`,s),m(`nodePositions`,u),m(`pathState`,q),m(`headStarts`,X),m(`sourceCounts`,Y),m(`sourceStarts`,Z),m(`endpointBearings`,S,`read_write`),m(`chainOffsets`,C,`read_write`)],invocationCount:O,declarations:`${$}\n${se}`,body:ce}),g(e,{id:`${t}-scatter-sources`,operation:o,variant:`scatter-sources`,bindings:[m(`edgeIds`,c),m(`pathState`,q),m(`headStarts`,X),m(`sourceStarts`,Z),m(`sourceEdgeIds`,w,`read_write`),m(`sourceEdgeRows`,T,`read_write`),m(`sourceEdgeDirections`,E,`read_write`)],invocationCount:D,declarations:`${$}\n${le}`,body:ue})),Q.push(g(e,{id:`${t}-publish-status`,operation:o,variant:`publish-status`,bindings:[...B,m(`headCounts`,J),m(`headStarts`,X),m(`invalidCount`,v.invalidCount)],invocationCount:1,declarations:`${$}\nconst LAST_HALF_EDGE: u32 = ${O-1}u;`,body:`
  let required = headStarts[headStartsOffset + LAST_HALF_EDGE] +
    headCounts[headCountsOffset + LAST_HALF_EDGE];
  count[countOffset] = min(required, CHAIN_CAPACITY);
  requiredCount[requiredCountOffset] = required;
  overflow[overflowOffset] = select(0u, 1u, required > CHAIN_CAPACITY);
  complete[completeOffset] = select(0u, 1u,
    required <= CHAIN_CAPACITY && invalidCount[invalidCountOffset] == 0u);
  chainOffsets[chainOffsetsOffset] = 0u;`})),Q}function R(e,t){let{id:r,state:i,wordCount:a,halfEdgeCount:o,maximumIterations:s,declarations:c,body:l}=t;if(s===0)return[];let u=I,d=n(e,`${r}-next-state`,`uint32`,i.length),f=n(e,`${r}-pending`,`uint32`,1),p=h(e,{id:`${r}-gate`,operation:u,shapes:[[o]]}),v=`const STATE_WORDS: u32 = ${a}u;`,y=`
  if (successor != 0xffffffffu && atomicLoad(&pending[pendingOffset]) == 0u) {
    atomicOr(&pending[pendingOffset], 1u);
  }`,b=t=>g(e,{id:`${r}-update-${t}`,operation:u,variant:`update-jump-gate`,bindings:[m(`pending`,f,`atomic`),p.binding],invocationCount:1,body:`
  let remaining = atomicExchange(&pending[pendingOffset], 0u);
  ${p.armWGSL}
  if (remaining == 0u) { ${p.disarmWGSL} }`}),x=[_(e,{id:`${r}-clear-pending`,operation:u,view:f,type:`u32`,value:`0u`}),g(e,{id:`${r}-initial-pending`,operation:u,variant:`initial-jump-pending`,bindings:[m(`state`,i),m(`pending`,f,`atomic`)],invocationCount:o,declarations:v,body:`let successor = state[stateOffset + index * STATE_WORDS];\n${y}`}),b(0)],S=Array.from({length:a},(e,t)=>`state[stateOffset + base + ${t}u] = nextState[nextStateOffset + base + ${t}u];`).join(`
  `);for(let t=0;t<s;t++)x.push(g(e,{id:`${r}-jump-${t}`,operation:u,variant:`jump-streets`,bindings:[m(`state`,i),m(`nextState`,d,`read_write`)],invocationCount:o,declarations:`${v}\n${c}`,body:l,...p.getGate(0)}),g(e,{id:`${r}-commit-${t}`,operation:u,variant:`commit-street-jump`,bindings:[m(`nextState`,d),m(`state`,i,`read_write`),m(`pending`,f,`atomic`)],invocationCount:o,declarations:v,body:`
  let base = index * STATE_WORDS;
  ${S}
  let successor = nextState[nextStateOffset + base];
  ${y}`,...p.getGate(0)})),t+1<s&&x.push(b(t+1));return x}var z=[`count`,`requiredCount`,`overflow`,`invalidCount`,`complete`],B=class{id;maximumIterations;estimatedCommandNodeCount;routingSource;props;constructor(n){let{output:a,...d}=r(n,[`id`,`edgeNodes`,`edgeIds`,`weights`,`nodePositions`,`spatialContext`,`preservedNodes`,`output`]);this.id=d.id??`street-simplification`;let{id:p}=this;e(p,!!a,`output is required`);let{status:m,...h}=r(a,[`ids`,`chainNodes`,`chainCosts`,`endpointBearings`,`chainOffsets`,`sourceEdgeIds`,`sourceEdgeRows`,`sourceEdgeDirections`,`status`]);e(p,!!m,`output.status is required`);let g={...d,spatialContext:t(`${p} spatialContext`,d.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),output:{...h,status:i(p,m,z)}},_={id:p,contributor:I};for(let[e,t,n]of[[`edgeNodes`,g.edgeNodes,`uint32x2`],[`edgeIds`,g.edgeIds,`uint32`],[`weights`,g.weights,`float32x2`],[`nodePositions`,g.nodePositions,`float32x2`],[`output.ids`,h.ids,`uint32`],[`output.chainNodes`,h.chainNodes,`uint32x2`],[`output.chainCosts`,h.chainCosts,`float32x2`],[`output.endpointBearings`,h.endpointBearings,`float32x4`],[`output.chainOffsets`,h.chainOffsets,`uint32`],[`output.sourceEdgeIds`,h.sourceEdgeIds,`uint32`],[`output.sourceEdgeRows`,h.sourceEdgeRows,`uint32`],[`output.sourceEdgeDirections`,h.sourceEdgeDirections,`uint32`]])c(t,[n],_,e);let v=g.edgeNodes.length,x=g.nodePositions.length,S=h.ids.length;s(p,`edgeNodes rows`,v,0,b),s(p,`nodePositions rows`,x,v===0?0:1,y),s(p,`output.ids rows`,S,0,b),o(p,`edgeIds`,g.edgeIds,v),o(p,`weights`,g.weights,v),g.preservedNodes!==void 0&&(c(g.preservedNodes,[`uint32`],_,`preservedNodes`),o(p,`preservedNodes`,g.preservedNodes,x)),o(p,`output.chainNodes`,h.chainNodes,S),o(p,`output.chainCosts`,h.chainCosts,S),o(p,`output.endpointBearings`,h.endpointBearings,S),o(p,`output.chainOffsets`,h.chainOffsets,S+1),o(p,`output.sourceEdgeIds`,h.sourceEdgeIds,v),o(p,`output.sourceEdgeRows`,h.sourceEdgeRows,v),o(p,`output.sourceEdgeDirections`,h.sourceEdgeDirections,v);for(let e of z){let t=`output.status.${e}`,n=g.output.status[e];c(n,[`uint32`],_,t),o(p,t,n,1)}let{invalidCount:C,...w}=g.output.status,{chainOffsets:T,ids:E,chainNodes:D,chainCosts:O,endpointBearings:k}=h,{sourceEdgeIds:A,sourceEdgeRows:j,sourceEdgeDirections:M}=h;f(p,g.output,v===0?[{outputs:{chainOffsets:T,...g.output.status}}]:[{outputs:{invalidCount:C}},...S>0?[{outputs:{ids:E,chainNodes:D,chainCosts:O}},{outputs:{endpointBearings:k,chainOffsets:T}},{outputs:{sourceEdgeIds:A,sourceEdgeRows:j,sourceEdgeDirections:M}}]:[],{inputs:{invalidCount:C},outputs:{chainOffsets:T,...w}}]),u(p,[...Object.values(h),...Object.values(g.output.status)],[g.edgeNodes,g.edgeIds,g.weights,g.nodePositions,g.preservedNodes]),this.maximumIterations=Math.ceil(Math.log2(Math.max(1,v))),this.estimatedCommandNodeCount=v===0?1:17+6*this.maximumIterations+24,l(p,this.estimatedCommandNodeCount),this.routingSource=Object.freeze({edgeNodes:g.edgeNodes,edgeIds:g.edgeIds,weights:g.weights,nodeCount:x}),this.props=g}getCommandNodes(e){return L(e,this.id,this.props,this.maximumIterations)}},V=Uint32Array.of(0,1,2,1,2,3,3,4,4,5,3,6),H=Uint32Array.of(91,92,90,93,94,95),U=Float32Array.of(2,13,11,3,0,7,5,6,6,16,7,17),W=H.length,G=x({parameters:C,caption:`Original links in gray, contracted endpoint chords in color. Probe a chord to see its source edges.`,createInputs({world:e}){return Float32Array.of(.1,.42,.29,.24,.5,.51,.5,.51,.68,.28,.9,.42,.57,.84).map((t,n)=>n%2==0?t*e.width:t)},build(e,t){let n=e.upload(`node-positions`,`float32x2`,t),r=e.upload(`edge-nodes`,`uint32x2`,V),i=e.allocate(`edge-costs`,`float32x2`,W),a=e.allocate(`preserved-nodes`,`uint32`,n.length),o=e.allocate(`chain-nodes`,`uint32x2`,W),s=e.allocate(`chain-offsets`,`uint32`,W+1),c=e.allocate(`source-edge-ids`,`uint32`,W),l=e.allocate(`count`,`uint32`,1);return e.graph.add(new B({edgeNodes:r.view,edgeIds:e.upload(`edge-ids`,`uint32`,H).view,weights:i.view,nodePositions:n.view,preservedNodes:a.view,output:{ids:e.allocate(`chain-ids`,`uint32`,W).view,chainNodes:o.view,chainCosts:e.allocate(`chain-costs`,`float32x2`,W).view,endpointBearings:e.allocate(`endpoint-bearings`,`float32x4`,W).view,chainOffsets:s.view,sourceEdgeIds:c.view,sourceEdgeRows:e.allocate(`source-edge-rows`,`uint32`,W).view,sourceEdgeDirections:e.allocate(`source-edge-directions`,`uint32`,W).view,status:{count:l.view,requiredCount:e.allocate(`required-count`,`uint32`,1).view,overflow:e.allocate(`overflow`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,complete:e.allocate(`complete`,`uint32`,1).view}}})),{outputs:{nodePositions:n,edgeNodes:r,chainNodes:o,chainOffsets:s,sourceEdgeIds:c,count:l},update:e=>{let t=U.slice();e.weights===1&&(t[7]=1/0),i.write(t);let r=new Uint32Array(n.length);r[1]=e.preservedNodes,a.write(r)}}},async afterRun({inputs:e,outputs:t,read:n,upload:r}){let[i,a]=await Promise.all([n(t.count),n(t.chainNodes)]),o=new DataView(i.buffer,i.byteOffset).getUint32(0,!0),s=new Uint32Array(a.buffer,a.byteOffset,o*2),c=new Float32Array(o*4);for(let t=0;t<s.length;t++){let n=s[t]*2;c[t*2]=e[n],c[t*2+1]=e[n+1]}return o?r(`chain-chords`,`float32x4`,c):void 0},interaction:{kind:`probe`,hint:`inspect a chain`,rest:[.25,.53],resolve(e,{inputs:t,outputs:n,peek:r}){let i=r(n.count)?.[0],a=r(n.chainNodes),o=r(n.chainOffsets),s=r(n.sourceEdgeIds);if(!i||!a||!o||!s)return{readout:`Reading chain provenance`};let c=S(t,a,e.x,e.y,i);if(!c)return{};let l=a[c.index*2]*2,u=a[c.index*2+1]*2,d=s.slice(o[c.index],o[c.index+1]);return{glyphs:[{shape:`line`,from:[t[l],t[l+1]],to:[t[u],t[u+1]]}],readout:`Source edges ${d.join(` → `)}`}}},draw:({outputs:e,extra:t})=>[{layer:`segments`,nodes:e.nodePositions,edges:e.edgeNodes,context:!0},...t?[{layer:`lines`,segments:t,radius:2}]:[],{layer:`dots`,positions:e.nodePositions,radius:2,context:!0}]});export{G as default};