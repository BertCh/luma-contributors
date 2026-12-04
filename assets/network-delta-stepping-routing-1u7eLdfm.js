import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,N as r,O as i,_ as a,j as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as u}from"./network-topology-D81-sX4w.js";import{d,n as f,r as p}from"./construction-snapshot-DoJVhTks.js";import{i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as h}from"./network-optimization-bindings-BSRseo5d.js";import{t as g}from"./gpu-segmented-reduction-CKOHljCl.js";import{t as _}from"./binary-search-wgsl-KqEjkes6.js";import{o as v,s as y,t as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as x}from"./gpu-network-traversal-adapter-MANuEBoq.js";import{n as S}from"./define-run-CmSjKmXo.js";import{M as C,N as w}from"./pointer-overlay-BrluZLp7.js";import{Ju as T}from"./entry-preview-BpX85BBF.js";var E=`
const NONE: u32 = 0xffffffffu;
const INFINITY_BITS: u32 = 0x7f800000u;

const PHASE_INVALID: u32 = 0u;
const PHASE_LIGHT: u32 = 1u;
const PHASE_HEAVY: u32 = 2u;
const PHASE_DONE: u32 = 3u;
const PHASE_OVERFLOW: u32 = 4u;
const BATCH_WORDS: u32 = 5u;
const BATCH_PHASE: u32 = 0u;
const BATCH_BUCKET: u32 = 1u;
const BATCH_SOURCE: u32 = 2u;
const BATCH_PATH_LIMIT: u32 = 3u;
const BATCH_ARITHMETIC_OVERFLOW: u32 = 4u;

const LABEL_WORDS: u32 = 4u;
const LABEL_DISTANCE: u32 = 0u;
const LABEL_LAST_LIGHT: u32 = 1u;
const LABEL_REMOVED_BUCKET: u32 = 2u;
const LABEL_FRONTIER: u32 = 3u;
const PATH_WORDS: u32 = 2u;
const PATH_HOPS: u32 = 0u;
const PATH_EDGE: u32 = 1u;
const EDGE_WORDS: u32 = 3u;
const EDGE_PARENT: u32 = 0u;
const EDGE_NEIGHBOR: u32 = 1u;
const EDGE_COST: u32 = 2u;

const INVALID_TOPOLOGY: u32 = 0u;
const DISTANCE_ACTIVE: u32 = 1u;
const PATH_ACTIVE: u32 = 2u;
const PATH_DEPTH: u32 = 3u;
const ITERATION_COUNT: u32 = 4u;
const INVALID_COUNT: u32 = 5u;
const CANDIDATE_OVERFLOW: u32 = 6u;
const ITERATION_LIMIT_REACHED: u32 = 7u;
const HAS_LIVE_EDGES: u32 = 8u;

fn hasDistanceWork(phase: u32) -> bool {
  return phase == PHASE_LIGHT || phase == PHASE_HEAVY;
}
`,D=`
fn getBucket(distanceBits: u32, deltaBits: u32) -> u32 {
  if (distanceBits == NONE) { return NONE; }
  if (distanceBits < deltaBits) { return 0u; }
  let shift = (distanceBits >> 23u) - (deltaBits >> 23u);
  // The mantissa ratio is strictly greater than 1/2; a higher shift cannot fit.
  if (shift > 24u) { return BUCKET_COUNT; }
  let numerator = 0x800000u | (distanceBits & 0x7fffffu);
  let denominator = 0x800000u | (deltaBits & 0x7fffffu);
  var quotient = numerator / denominator;
  var remainder = numerator % denominator;
  // Append at most 24 quotient bits without constructing a wide numerator.
  for (var bitIndex = 0u; bitIndex < 24u; bitIndex++) {
    if (bitIndex == shift) { break; }
    remainder <<= 1u;
    quotient <<= 1u;
    if (remainder >= denominator) {
      remainder -= denominator;
      quotient += 1u;
    }
  }
  return min(quotient, BUCKET_COUNT);
}
`,O=`
fn addRouteCost(distanceBits: u32, costBits: u32) -> u32 {
  let larger = max(distanceBits, costBits);
  let smaller = min(distanceBits, costBits);
  if (smaller == 0u) { return larger; }
  let fractionMask = 0x7fffffu;
  let hiddenBit = 0x800000u;
  // Subnormal and smallest normal significands share the same unit (2^-149).
  var exponent = max(1u, larger >> 23u);
  let smallerExponent = max(1u, smaller >> 23u);
  let largerSignificand = (larger & fractionMask) | select(0u, hiddenBit, larger >= hiddenBit);
  let smallerSignificand = (smaller & fractionMask) | select(0u, hiddenBit, smaller >= hiddenBit);
  // Append guard, round and sticky bits. At a gap of 27 or more, only sticky survives.
  let shift = min(exponent - smallerExponent, 27u);
  let extendedSmaller = smallerSignificand << 3u;
  let discardedMask = (1u << shift) - 1u;
  let alignedSmaller = (extendedSmaller >> shift) |
    select(0u, 1u, (extendedSmaller & discardedMask) != 0u);
  var extendedSum = (largerSignificand << 3u) + alignedSmaller;
  if (extendedSum >= (hiddenBit << 4u)) {
    extendedSum = (extendedSum >> 1u) | (extendedSum & 1u);
    exponent += 1u;
  }
  var significand = extendedSum >> 3u;
  let trailing = extendedSum & 7u;
  significand += select(0u, 1u, trailing > 4u || (trailing == 4u && (significand & 1u) != 0u));
  if (significand == (hiddenBit << 1u)) {
    significand >>= 1u;
    exponent += 1u;
  }
  if (exponent >= 255u) { return INFINITY_BITS; }
  if (significand < hiddenBit) { return significand; }
  return (exponent << 23u) | (significand & fractionMask);
}
`,ee=`
if (index <= NODE_COUNT) {
  let offset = offsets[offsetsOffset + index];
  var invalid = offset > EDGE_COUNT;
  if (index == 0u) {
    invalid = invalid || offset != 0u;
  } else {
    invalid = invalid || offset < offsets[offsetsOffset + index - 1u];
  }
  if (invalid) { atomicOr(&telemetry[telemetryOffset + INVALID_TOPOLOGY], 1u); }
}
`,te=`
if (index < EDGE_COUNT) {
  let edgeWord = edgesOffset + EDGE_WORDS * index;
  edges[edgeWord + EDGE_PARENT] = NONE;
  let neighbor = neighbors[neighborsOffset + index];
  if (neighbor >= NODE_COUNT || index >= offsets[offsetsOffset + NODE_COUNT]) { return; }
  let weightBits = weights[weightsOffset + index];
  let magnitude = weightBits & 0x7fffffffu;
  if (magnitude >= INFINITY_BITS || (magnitude != 0u && weightBits != magnitude)) {
    return;
  }
  // Upper bound skips empty rows and gives the original CSR source without a degree-sized walk.
  let upper = upperBoundOffsets(0u, NODE_COUNT + 1u, index);
  if (upper == 0u || upper > NODE_COUNT) { return; }
  edges[edgeWord + EDGE_PARENT] = upper - 1u;
  edges[edgeWord + EDGE_NEIGHBOR] = neighbor;
  edges[edgeWord + EDGE_COST] = magnitude;
  if (atomicLoad(&telemetry[telemetryOffset + HAS_LIVE_EDGES]) == 0u) {
    atomicStore(&telemetry[telemetryOffset + HAS_LIVE_EDGES], 1u);
  }
}
`,ne=`
segments[segmentsOffset + index] = index * NODE_COUNT;
if (index == BATCH_COUNT) { return; }
let batchWord = batchesOffset + BATCH_WORDS * index;
let sourceNode = sources[sourcesOffset + index];
let deltaBits = parameters[parametersOffset];
let valid = sourceNode < NODE_COUNT && deltaBits >= 0x00800000u &&
  deltaBits < INFINITY_BITS && atomicLoad(&telemetry[telemetryOffset + INVALID_TOPOLOGY]) == 0u;
let hasLiveEdges = atomicLoad(&telemetry[telemetryOffset + HAS_LIVE_EDGES]) != 0u;
let initialPhase = select(PHASE_DONE, PHASE_LIGHT, hasLiveEdges);
batches[batchWord + BATCH_PHASE] = select(PHASE_INVALID, initialPhase, valid);
batches[batchWord + BATCH_BUCKET] = 0u;
batches[batchWord + BATCH_SOURCE] = select(NONE, sourceNode, valid);
batches[batchWord + BATCH_PATH_LIMIT] = 0u;
batches[batchWord + BATCH_ARITHMETIC_OVERFLOW] = 0u;
if (valid && hasLiveEdges) {
  atomicOr(&telemetry[telemetryOffset + DISTANCE_ACTIVE], 1u);
  atomicOr(&telemetry[telemetryOffset + PATH_ACTIVE], 1u);
}
`,re=`
let batchRow = index / NODE_COUNT;
let node = index % NODE_COUNT;
let root = node == batches[batchesOffset + BATCH_WORDS * batchRow + BATCH_SOURCE];
let labelWord = labelsOffset + LABEL_WORDS * index;
labels[labelWord + LABEL_DISTANCE] = select(NONE, 0u, root);
labels[labelWord + LABEL_LAST_LIGHT] = NONE;
labels[labelWord + LABEL_REMOVED_BUCKET] = NONE;
labels[labelWord + LABEL_FRONTIER] = NONE;
let pathWord = pathsOffset + PATH_WORDS * index;
paths[pathWord + PATH_HOPS] = select(NONE, 0u, root);
paths[pathWord + PATH_EDGE] = NONE;
`,ie=`
let batchWord = batchesOffset + BATCH_WORDS * (index / NODE_COUNT);
let phase = batches[batchWord + BATCH_PHASE];
if (!hasDistanceWork(phase)) { return; }
let bucket = batches[batchWord + BATCH_BUCKET];
let labelWord = labelsOffset + LABEL_WORDS * index;
let distanceBits = labels[labelWord + LABEL_DISTANCE];
var frontier = NONE;
if (phase == PHASE_LIGHT) {
  if (distanceBits < labels[labelWord + LABEL_LAST_LIGHT] &&
      getBucket(distanceBits, parameters[parametersOffset]) == bucket) {
    labels[labelWord + LABEL_LAST_LIGHT] = distanceBits;
    labels[labelWord + LABEL_REMOVED_BUCKET] = bucket;
    frontier = distanceBits;
  }
} else if (labels[labelWord + LABEL_REMOVED_BUCKET] == bucket) {
  labels[labelWord + LABEL_REMOVED_BUCKET] = NONE;
  frontier = distanceBits;
}
labels[labelWord + LABEL_FRONTIER] = frontier;
`,k=`
let batchRow = index / EDGE_COUNT;
let edgeSlot = index % EDGE_COUNT;
let edgeWord = edgesOffset + EDGE_WORDS * edgeSlot;
let parent = edges[edgeWord + EDGE_PARENT];
if (parent == NONE) { return; }
let neighbor = edges[edgeWord + EDGE_NEIGHBOR];
let weightBits = edges[edgeWord + EDGE_COST];
let parentRow = batchRow * NODE_COUNT + parent;
let neighborRow = batchRow * NODE_COUNT + neighbor;
`,ae=`
${k}
let batchWord = batchesOffset + BATCH_WORDS * batchRow;
let phase = atomicLoad(&batches[batchWord + BATCH_PHASE]);
let light = weightBits <= parameters[parametersOffset];
if (!hasDistanceWork(phase) || (phase == PHASE_LIGHT && !light)) { return; }
let frontier = atomicLoad(&labels[labelsOffset + LABEL_WORDS * parentRow + LABEL_FRONTIER]);
if (frontier >= INFINITY_BITS) { return; }
// Only large light operands need checking again after the bucket drains. Two values
// below 2^127 cannot produce an overflowing binary32 sum.
if (phase == PHASE_HEAVY && light && max(frontier, weightBits) < 0x7f000000u) { return; }
let distanceBits = addRouteCost(frontier, weightBits);
if (distanceBits == INFINITY_BITS) {
  // Report an overflowing full edge from its drained label, even when the destination
  // has a finite alternative. A provisional light label can still decrease.
  if (phase == PHASE_HEAVY) {
    atomicOr(&batches[batchWord + BATCH_ARITHMETIC_OVERFLOW], 1u);
  }
  return;
}
if (phase == PHASE_HEAVY && light) { return; }
// Nonnegative finite binary32 bit patterns are ordered as uint32.
atomicMin(&labels[labelsOffset + LABEL_WORDS * neighborRow + LABEL_DISTANCE], distanceBits);
`,oe=`
let labelWord = labelsOffset + LABEL_WORDS * index;
let distanceBits = labels[labelWord + LABEL_DISTANCE];
pending[pendingOffset + index] = select(NONE, distanceBits, distanceBits < labels[labelWord + LABEL_LAST_LIGHT]);
`,se=`
let batchWord = batchesOffset + BATCH_WORDS * index;
let phase = batches[batchWord + BATCH_PHASE];
if (!hasDistanceWork(phase)) { return; }
let nextBucket = getBucket(minimum[minimumOffset + index], parameters[parametersOffset]);
if (phase == PHASE_LIGHT) {
  if (nextBucket != batches[batchWord + BATCH_BUCKET]) {
    batches[batchWord + BATCH_PHASE] = PHASE_HEAVY;
  }
} else if (nextBucket == NONE) {
  batches[batchWord + BATCH_PHASE] = PHASE_DONE;
} else if (nextBucket == BUCKET_COUNT) {
  batches[batchWord + BATCH_PHASE] = PHASE_OVERFLOW;
} else {
  batches[batchWord + BATCH_BUCKET] = nextBucket;
  batches[batchWord + BATCH_PHASE] = PHASE_LIGHT;
}
if (hasDistanceWork(batches[batchWord + BATCH_PHASE])) {
  atomicOr(&telemetry[telemetryOffset + DISTANCE_ACTIVE], 1u);
}
`,A=`
${k}
let parentCost = labels[labelsOffset + LABEL_WORDS * parentRow + LABEL_DISTANCE];
let neighborCost = labels[labelsOffset + LABEL_WORDS * neighborRow + LABEL_DISTANCE];
if (parentCost >= INFINITY_BITS || neighborCost >= INFINITY_BITS ||
    addRouteCost(parentCost, weightBits) != neighborCost) { return; }
let parentPath = pathsOffset + PATH_WORDS * parentRow;
let neighborPath = pathsOffset + PATH_WORDS * neighborRow;
`,ce=`
${A}
let depth = atomicLoad(&telemetry[telemetryOffset + PATH_DEPTH]);
// A hop written by this dispatch equals depth and cannot join this wave.
if (atomicLoad(&paths[parentPath + PATH_HOPS]) != depth - 1u) { return; }
let oldDepth = atomicMin(&paths[neighborPath + PATH_HOPS], depth);
if (oldDepth >= depth) {
  // CSR slots are ordered by parent, then by original slot within that parent.
  atomicMin(&paths[neighborPath + PATH_EDGE], edgeSlot);
}
if (oldDepth > depth) {
  atomicOr(&telemetry[telemetryOffset + PATH_ACTIVE], 1u);
}
`,j=`
${A}
if (paths[parentPath + PATH_HOPS] != NONE && paths[neighborPath + PATH_HOPS] == NONE) {
  atomicOr(&batches[batchesOffset + BATCH_WORDS * batchRow + BATCH_PATH_LIMIT], 1u);
}
`,le=`
let distanceBits = labels[labelsOffset + LABEL_WORDS * index + LABEL_DISTANCE];
costs[costsOffset + index] = min(distanceBits, INFINITY_BITS);
predecessorEdges[predecessorEdgesOffset + index] = paths[pathsOffset + PATH_WORDS * index + PATH_EDGE];
`,ue=`
let batchWord = batchesOffset + BATCH_WORDS * index;
let phase = batches[batchWord + BATCH_PHASE];
let exhausted = hasDistanceWork(phase) || batches[batchWord + BATCH_PATH_LIMIT] != 0u;
var code = ROUTING_COMPLETE;
if (exhausted) {
  atomicOr(&telemetry[telemetryOffset + ITERATION_LIMIT_REACHED], 1u);
  code = ROUTING_ITERATION_LIMIT;
}
if (phase == PHASE_OVERFLOW) {
  atomicOr(&telemetry[telemetryOffset + CANDIDATE_OVERFLOW], 1u);
  code = ROUTING_OVERFLOW;
}
if (phase == PHASE_INVALID || batches[batchWord + BATCH_ARITHMETIC_OVERFLOW] != 0u) {
  atomicAdd(&telemetry[telemetryOffset + INVALID_COUNT], 1u);
  code = ROUTING_INVALID;
}
routingStatus[routingStatusOffset + index] = code;
`,M=`network-delta-stepping-routing`,N=2**24,P=1024,F=65536,I=1073741823,L=1431655765,R=2147483647,z=[`complete`,`converged`,`iterationCount`,`iterationLimitReached`,`candidateOverflow`,`invalidCount`],B={complete:0,invalid:1,iterationLimitReached:2,bucketOverflow:3};function V(e){return l(M,`delta`,e,2**-126,2**128-2**104),Float32Array.of(e)}var H=`GPUNetworkDeltaSteppingRouting`,de=5;function U(e,t,n){return{edges:t*3,batches:n*5,labels:n*e*4,paths:n*e*2,segments:n+1,pending:n*e,minimum:n,telemetry:9,dispatch:12}}function W(t,n,r,a,o,s){let{topology:c,output:l,sources:u,parameters:f,bucketCount:p}=r,m=u.length,h=m*a,x=m*o,S=(e,t)=>({name:e,view:t,type:`u32`,access:`read`}),C=(e,t)=>({name:e,view:t,type:`u32`,access:`read_write`}),w=(e,t)=>({name:e,view:t,type:`atomic<u32>`,access:`read_write`}),T=`
const NODE_COUNT: u32 = ${a}u;
const EDGE_COUNT: u32 = ${o}u;
const BATCH_COUNT: u32 = ${m}u;
const BUCKET_COUNT: u32 = ${p}u;
const ROUTING_COMPLETE: u32 = ${B.complete}u;
const ROUTING_INVALID: u32 = ${B.invalid}u;
const ROUTING_ITERATION_LIMIT: u32 = ${B.iterationLimitReached}u;
const ROUTING_OVERFLOW: u32 = ${B.bucketOverflow}u;
${E}`,k=(e,r,i,a,o=``,s)=>y(t,{id:`${n}-${e}`,operation:H,invocationCount:r,bindings:i,declarations:T+o,body:a,...s}),A={complete:`completeFlag`,converged:`completeFlag`,invalidCount:`telemetry[telemetryOffset + INVALID_COUNT]`,iterationCount:`telemetry[telemetryOffset + ITERATION_COUNT]`,iterationLimitReached:`telemetry[telemetryOffset + ITERATION_LIMIT_REACHED]`,candidateOverflow:`telemetry[telemetryOffset + CANDIDATE_OVERFLOW]`},M=z.flatMap(e=>{let t=l.status[e];return t?[C(e,t)]:[]}),N=m===0?M.length:Math.max(de,M.length+1);i(n,`required storage bindings per shader stage`,N,t.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);let P=e=>M.map(({name:t})=>{let n=t;return`${t}[${t}Offset] = ${e?n===`complete`||n===`converged`?`1u`:`0u`:A[n]};`}).join(`
`);if(m===0)return[k(`publish-empty`,1,M,P(!0))];let F=U(a,o,m),I=e=>d(t,`${n}-${e}`,`uint32`,F[e]),L=I(`batches`),R=I(`labels`),V=I(`paths`),W=I(`telemetry`),G=I(`segments`),K=o>0?I(`edges`):void 0,q=[b(t,{id:`${n}-reset`,operation:H,view:W,type:`u32`,value:`0u`}),k(`prepare`,Math.max(a+1,o),[S(`offsets`,c.offsets),w(`telemetry`,W),...K?[S(`neighbors`,c.neighbors),S(`weights`,c.weights),C(`edges`,K)]:[]],ee+(K?te:``),K?_(`offsets`):``),k(`initialize-batches`,m+1,[S(`sources`,u),S(`parameters`,f),C(`batches`,L),C(`segments`,G),w(`telemetry`,W)],ne),k(`initialize-vertices`,h,[S(`batches`,L),C(`labels`,R),C(`paths`,V)],re)];if(K&&s>0){let r=I(`pending`),i=I(`minimum`),a=e=>new g({id:`${n}-distance-${e}-minimum`,input:r,segmentOffsets:G,output:i,operation:`min`}).getCommandNodes(t),o=a(0),c=o[0],l=c?.workload;e(n,o.length===1&&c.type===`compute`&&l?.maximumWorkgroupCount!==void 0&&l.maximumInvocationCount!==void 0,`segmented minimum must declare one compute node with its workgroup and invocation counts`);let u=l.maximumInvocationCount/l.maximumWorkgroupCount,d=v(t,{id:`${n}-distance-dispatch`,operation:H,shapes:[[h],[x],[m],[m*u,u]]}),p=v(t,{id:`${n}-path-dispatch`,operation:H,shapes:[[x]]}),_=(e,t,n)=>k(e,1,[C(`telemetry`,W),t.binding],`
if (telemetry[telemetryOffset + ${n}] == 0u) {
  ${t.disarmWGSL}
  return;
}
telemetry[telemetryOffset + ${n}] = 0u;
telemetry[telemetryOffset + ITERATION_COUNT] += 1u;
${n===`PATH_ACTIVE`?`telemetry[telemetryOffset + PATH_DEPTH] += 1u;`:``}
${t.armWGSL}`);for(let e=0;e<s;e++){let t=`distance-${e}`,n=e===0?c:a(e)[0],o=d.getGate(3);q.push(_(`${t}-gate`,d,`DISTANCE_ACTIVE`),k(`${t}-snapshot`,h,[S(`batches`,L),C(`labels`,R),S(`parameters`,f)],ie,D,d.getGate(0)),k(`${t}-relax`,x,[S(`edges`,K),w(`batches`,L),w(`labels`,R),S(`parameters`,f)],ae,O,d.getGate(1)),k(`${t}-pending`,h,[S(`labels`,R),C(`pending`,r)],oe,``,d.getGate(0)),{...n,condition:o.condition,resources:[...n.resources??[],...o.extraResources]},k(`${t}-advance`,m,[C(`batches`,L),S(`minimum`,i),S(`parameters`,f),w(`telemetry`,W)],se,D,d.getGate(2)))}for(let e=0;e<s;e++){let t=`path-${e}`;q.push(_(`${t}-gate`,p,`PATH_ACTIVE`),k(`${t}-wave`,x,[S(`edges`,K),S(`labels`,R),w(`paths`,V),w(`telemetry`,W)],ce,O,p.getGate(0)))}q.push(k(`check-path-limit-gate`,1,[S(`telemetry`,W),p.binding],`
if (telemetry[telemetryOffset + PATH_ACTIVE] == 0u) {
  ${p.disarmWGSL}
} else {
  ${p.armWGSL}
}`),k(`check-path-limit`,x,[S(`edges`,K),S(`labels`,R),S(`paths`,V),w(`batches`,L)],j,O,p.getGate(0)))}return q.push(k(`publish-vertices`,h,[S(`labels`,R),S(`paths`,V),C(`costs`,l.costs),C(`predecessorEdges`,l.predecessorEdges)],le),k(`publish-sources`,m,[S(`batches`,L),w(`telemetry`,W),C(`routingStatus`,l.routingStatus)],ue),k(`publish-diagnostics`,1,[S(`telemetry`,W),...M],`
let completeFlag = select(0u, 1u, (telemetry[telemetryOffset + INVALID_COUNT] |
  telemetry[telemetryOffset + CANDIDATE_OVERFLOW] |
  telemetry[telemetryOffset + ITERATION_LIMIT_REACHED]) == 0u);
${P(!1)}`)),q}var G=class{id;estimatedCommandNodeCount;props;nodeCount;edgeCount;maximumIterations;constructor(t){let{id:l=M,topology:d,sources:h,parameters:g,output:_,bucketCount:v,maximumIterations:y=64}=f(t,[`id`,`topology`,`sources`,`parameters`,`output`,`bucketCount`,`maximumIterations`]);e(l,d!=null,`topology must supply packed CSR views`),e(l,d.status===void 0,`topology.status requires a status-aware handoff`);let b=f(d,[`offsets`,`neighbors`,`weights`]),{nodeCount:x,edgeCount:S}=u(l,b,{weights:!0});a(l,`bucketCount`,v,1,N),a(l,`maximumIterations`,y,0,P),i(l,`topology.offsets node count`,x,I),i(l,`topology.neighbors length`,S,L),o(h,[`uint32`],`${l} sources`),o(g,[`float32`],`${l} parameters`),r(l,`parameters`,g,1),e(l,_!=null,`output must supply costs, predecessorEdges, routingStatus and status`);let C=f(_,[`costs`,`predecessorEdges`,`routingStatus`,`status`]);e(l,C.status!=null,`output.status must supply complete, iterationLimitReached and candidateOverflow`);let w=p(l,C.status,z),T=h.length*x;i(l,`sources.length`,h.length,F),i(l,`sources.length times node count`,T,I),i(l,`sources.length times edge count`,h.length*S,R),o(C.costs,[`float32`],`${l} output.costs`),o(C.predecessorEdges,[`uint32`],`${l} output.predecessorEdges`),o(C.routingStatus,[`uint32`],`${l} output.routingStatus`),r(l,`output.costs`,C.costs,T),r(l,`output.predecessorEdges`,C.predecessorEdges,T),r(l,`output.routingStatus`,C.routingStatus,h.length);for(let t of[`complete`,`iterationLimitReached`,`candidateOverflow`])e(l,w[t]!=null,`output.status.${t} must supply one uint32 row`);for(let[e,t]of Object.entries(w))t!==void 0&&(o(t,[`uint32`],`${l} output.status.${e}`),r(l,`output.status.${e}`,t,1));this.id=l,this.nodeCount=x,this.edgeCount=S,this.maximumIterations=y,this.props={topology:b,sources:h,parameters:g,bucketCount:v,output:{...C,status:w}};let E=this.getInputs(),D=this.getDestinations();c(l,D,E),m(l,D,{separateDispatches:!0}),h.length>0&&m(l,{"output.costs":C.costs,"output.predecessorEdges":C.predecessorEdges},{strictAlignedBindings:!0}),m(l,this.getStatusDestinations(),{strictAlignedBindings:!0}),n(l,h.buffer.graph,[...Object.values(E),...Object.values(D)]),this.estimatedCommandNodeCount=h.length===0?1:S===0||y===0?7:9+8*y,s(l,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:r,props:i,nodeCount:a,edgeCount:o,maximumIterations:s}=this,c={...this.getInputs(),...this.getDestinations()};if(n(r,e,Object.values(c)),h(e,r,i.sources.length===0?this.getStatusDestinations():c),i.sources.length>0)for(let[n,s]of Object.entries(U(a,o,i.sources.length)))t(e.device,r,n,s*Uint32Array.BYTES_PER_ELEMENT,`reduce topology size or source batch size`);return W(e,r,i,a,o,s)}getInputs(){let{topology:e,sources:t,parameters:n}=this.props;return{"topology.offsets":e.offsets,"topology.neighbors":e.neighbors,"topology.weights":e.weights,sources:t,parameters:n}}getDestinations(){let{costs:e,predecessorEdges:t,routingStatus:n}=this.props.output;return{"output.costs":e,"output.predecessorEdges":t,"output.routingStatus":n,...this.getStatusDestinations()}}getStatusDestinations(){let{status:e}=this.props.output;return Object.fromEntries(z.map(t=>[`output.status.${t}`,e[t]]))}},K=Uint32Array.of(0,2,4,5,6,6,6,6),q=Uint32Array.of(1,2,3,5,1,4),fe=Float32Array.of(1.5,.5,5,0,.5,0),J=Uint32Array.of(0,0,1,1,2,3),Y=Uint32Array.of(0,3),X=[.07,.52,.24,.69,.15,.35,.33,.54,.43,.44,.38,.8,.26,.16],Z=K.length-1,Q=4294967295,$=[`complete`,`invalid`,`iteration limit`,`bucket overflow`],pe=S({parameters:T,rebuildOn:[`maximumIterations`],caption:`Two sources on the same synthetic directed graph. Color shows cost from each source. Probe a node to trace its path.`,createInputs({world:e}){let t=Float32Array.from([...X,...X],(t,n)=>n%2==0?(t+(n>=X.length?.5:0))*e.width:t);return{positions:t,edges:Uint32Array.from(Array.from(Y).flatMap((e,t)=>Array.from(q).flatMap((e,n)=>[t*Z+J[n],t*Z+e]))),sourcePositions:Float32Array.from(Array.from(Y).flatMap((e,n)=>{let r=2*(n*Z+e);return[t[r],t[r+1]]})),index:w(t),picked:-1}},build(e,t,n){let r=new x({kind:`csr`,topology:{offsets:e.upload(`offsets`,`uint32`,K).view,neighbors:e.upload(`neighbors`,`uint32`,q).view,weights:e.upload(`weights`,`float32`,fe).view}});e.graph.add(r);let i=e.upload(`sources`,`uint32`,Y),a=e.allocate(`delta`,`float32`,1),o=Z*Y.length,s=e.allocate(`costs`,`float32`,o),c=e.allocate(`predecessor-edges`,`uint32`,o),l=e.allocate(`routing-status`,`uint32`,Y.length);return e.graph.add(new G({topology:r,sources:i.view,parameters:a.view,bucketCount:4,maximumIterations:n.maximumIterations,output:{costs:s.view,predecessorEdges:c.view,routingStatus:l.view,status:{complete:e.allocate(`complete`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view,candidateOverflow:e.allocate(`candidate-overflow`,`uint32`,1).view}}})),{outputs:{positions:e.upload(`positions`,`float32x2`,t.positions),edges:e.upload(`edges`,`uint32x2`,t.edges),sourcePositions:e.upload(`source-positions`,`float32x2`,t.sourcePositions),costs:s,predecessorEdges:c,routingStatus:l},update:e=>a.write(V(e.delta))}},draw:({outputs:e,theme:t})=>[{layer:`segments`,context:!0,nodes:e.positions,edges:e.edges},{layer:`dots`,context:!0,positions:e.positions,radius:3},{layer:`dots`,positions:e.positions,values:e.costs,ramp:`sequential`,range:[0,6],radius:8},{layer:`dots`,positions:e.sourcePositions,radius:3,color:[...t.ink,1]}],interaction:{kind:`probe`,hint:`trace a route`,rest:[.43,.56],resolve(e,{inputs:t,outputs:n,peek:r}){let{index:i,positions:a}=t,o=C(i,e.x,e.y,t.picked);t.picked=o;let s=Math.floor(o/Z),c=s*Z,l=Y[s],u=r(n.costs),d=r(n.predecessorEdges),f=r(n.routingStatus)?.[s],p=u?.[o],m=f===B.complete,h=[{shape:`crosshair`,at:[a[2*o],a[2*o+1]]}],g=[],_=o-c;for(let e=0;e<Z;e++){let e=2*(c+_);if(g.unshift(a[e],a[e+1]),_===l){g.length>2&&h.unshift({shape:`polyline`,points:g,dashed:!m});break}let t=d?.[c+_]??Q;if(t===Q||q[t]!==_)break;_=J[t]}let v=`Reading cost`;return p!==void 0&&f!==void 0&&(v=Number.isFinite(p)?m?`Cost ${p}`:`Cost ${p} · ${$[f]}`:m?`Unreachable`:`No label · ${$[f]}`),{glyphs:h,readout:v,spotlight:null}}}});export{pe as default};