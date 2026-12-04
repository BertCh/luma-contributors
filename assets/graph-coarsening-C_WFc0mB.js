import{d as e,o as t,s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as r}from"./network-topology-D81-sX4w.js";import{C as i,D as a,I as o,O as s,_ as c,j as l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as f,n as p,r as m}from"./construction-snapshot-DoJVhTks.js";import{a as h,s as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as _}from"./binary-search-wgsl-KqEjkes6.js";import{r as v}from"./analysis-validation-error-CvcPbFHS.js";import{t as y}from"./gpu-network-coarsening-B-xkbHkG.js";import{t as b}from"./network-louvain-dispatch-osBi_K6a.js";import{t as x}from"./gpu-scan-DYqXBYCv.js";import{n as S}from"./define-run-CmSjKmXo.js";import{a as C}from"./pointer-overlay-BrluZLp7.js";import{dd as w}from"./entry-preview-BpX85BBF.js";var T={INVALID_COUNT:0,LIVE_NODE_COUNT:1,TARGET_NODE_COUNT:2,LEVEL_COUNT:3,ITERATION_COUNT:4,STALLED:5,MATCHING_LIMIT_REACHED:6,CANDIDATE_OVERFLOW:7},E={PREVIOUS_COUNT:0,ACCEPTED_PAIR_COUNT:1,PAIR_LIMIT:2,MATCH_ROUND_ENABLED:3,ROUND_ACCEPTED_COUNT:4,HAS_UNMATCHED_PAIR:5,ROW_LIMIT_EXCEEDED:6},D=Object.keys(T).length,O=Object.keys(E).length,k=Object.entries(T).map(([e,t])=>`const ${e}: u32 = ${t}u;\n`).join(``),A=Object.entries(E).map(([e,t])=>`const ${e}: u32 = ${t}u;\n`).join(``),j=`state[stateOffset + ${E.MATCH_ROUND_ENABLED}u] != 0u`,M=`state[stateOffset + ${E.ACCEPTED_PAIR_COUNT}u] != 0u`,N=`
fn canMatch() -> bool {
  return state[stateOffset + INVALID_COUNT] == 0u &&
    state[stateOffset + STALLED] == 0u &&
    state[stateOffset + MATCHING_LIMIT_REACHED] == 0u &&
    state[stateOffset + CANDIDATE_OVERFLOW] == 0u &&
    state[stateOffset + LIVE_NODE_COUNT] > state[stateOffset + TARGET_NODE_COUNT];
}
`,P=`
const CHOICE_STRIDE: u32 = 2u;
const STRENGTH_WORD: u32 = 0u;
const NEIGHBOR_WORD: u32 = 1u;
const MISSING: u32 = 0xffffffffu;
`;function F(t,n,r,i,a,o,s,c,l){let{quotientSources:u,quotientEdgeCounts:d,quotientCount:f,quotientOverflow:p,quotientGroupCounts:m,crossingNeighbors:h,bridgeCosts:g,edgeBounds:x}=c,{partners:S,stage:C,nodeMask:w,edgeSources:T}=s,E=o.fineToCoarse,D=e;r({id:`crossing-neighbors`,bindings:[D(`edgeSources`,T),D(`neighborsIn`,a.topology.neighbors),D(`mapping`,E),D(`crossing`,h,`read_write`)],invocationCount:T.length,...l.getGate(1),declarations:P,body:`let sourceNode = edgeSources[edgeSourcesOffset + index];
  var destination = MISSING;
  if (sourceNode != MISSING) {
    let peer = neighborsIn[neighborsInOffset + index];
    if (mapping[mappingOffset + sourceNode] != mapping[mappingOffset + peer]) {
      destination = peer;
    }
  }
  crossing[crossingOffset + index] = destination;`});let O=new y({id:`${i}-quotient`,topology:{...a.topology,neighbors:h},labels:E,nodeMask:w,nodeValues:a.nodeWeights,directed:!0,groupCapacity:E.length,output:{groupNodeCount:m,groupValueSum:o.nodeWeights,edges:{ids:u,status:{count:f,overflow:p}},edgeTargetGroups:o.topology.neighbors,edgeCounts:d,edgeWeights:o.topology.weights}}).getCommandNodes(t);for(let e of O)v(i,e.type===`compute`,`the quotient must declare compute nodes`),n.push(b(e,C,M));r({id:`publish-edge-count`,bindings:[D(`stage`,C),D(`quotientCount`,f),D(`edgeCountOut`,o.edgeCount,`read_write`)],invocationCount:1,declarations:A,body:`var edgeCount = 0u;
  if (stage[stageOffset + ACCEPTED_PAIR_COUNT] != 0u) {
    edgeCount = quotientCount[quotientCountOffset];
  }
  edgeCountOut[edgeCountOutOffset] = edgeCount;`}),r({id:`csr-offsets`,bindings:[D(`quotientSources`,u),D(`edgeCountIn`,o.edgeCount),D(`offsetsOut`,o.topology.offsets,`read_write`)],invocationCount:o.topology.offsets.length,...l.getGate(2),declarations:_(`quotientSources`),body:`offsetsOut[offsetsOutOffset + index] =
    lowerBoundQuotientSources(0u, edgeCountIn[edgeCountInOffset], index);`}),r({id:`initialize-edge-bounds`,bindings:[D(`edgeBounds`,x,`read_write`)],invocationCount:T.length,...l.getGate(1),body:`edgeBounds[edgeBoundsOffset + 2u * index] = 0x7f800000u;
  edgeBounds[edgeBoundsOffset + 2u * index + 1u] = 0u;`});let k=a.edgeMinimum??a.topology.weights,j=a.edgeMaximum;r({id:`reduce-edge-bounds`,bindings:[D(`edgeSources`,T),D(`neighborsIn`,a.topology.neighbors),D(`mapping`,E),D(`offsetsOut`,o.topology.offsets),D(`neighborsOut`,o.topology.neighbors),D(`minimumIn`,k),...j?[D(`maximumIn`,j)]:[],D(`edgeBounds`,x,`atomic`)],invocationCount:T.length,...l.getGate(1),declarations:P+_(`neighborsOut`),body:`let oldSource = edgeSources[edgeSourcesOffset + index];
  if (oldSource == MISSING) { return; }
  let coarseSource = mapping[mappingOffset + oldSource];
  let coarseDestination = mapping[mappingOffset + neighborsIn[neighborsInOffset + index]];
  if (coarseSource == coarseDestination) { return; }
  let start = offsetsOut[offsetsOutOffset + coarseSource];
  let end = offsetsOut[offsetsOutOffset + coarseSource + 1u];
  let quotientSlot = lowerBoundNeighborsOut(start, end, coarseDestination);
  if (quotientSlot == end || neighborsOut[neighborsOutOffset + quotientSlot] != coarseDestination) { return; }
  let minimumCost = bitcast<u32>(minimumIn[minimumInOffset + index]) & 0x7fffffffu;
  let maximumCost = ${j?`bitcast<u32>(maximumIn[maximumInOffset + index]) & 0x7fffffffu`:`minimumCost`};
  let base = edgeBoundsOffset + 2u * quotientSlot;
  atomicMin(&edgeBounds[base], minimumCost);
  atomicMax(&edgeBounds[base + 1u], maximumCost);`}),r({id:`publish-edge-bounds`,bindings:[D(`edgeCountIn`,o.edgeCount),D(`edgeBounds`,x),D(`minimumOut`,o.edgeMinimum,`read_write`),D(`maximumOut`,o.edgeMaximum,`read_write`)],invocationCount:T.length,...l.getGate(1),body:`if (index >= edgeCountIn[edgeCountInOffset]) { return; }
  let base = edgeBoundsOffset + 2u * index;
  minimumOut[minimumOutOffset + index] = bitcast<f32>(edgeBounds[base]);
  maximumOut[maximumOutOffset + index] = bitcast<f32>(edgeBounds[base + 1u]);`}),r({id:`initialize-bridge-costs`,bindings:[D(`bridgeCosts`,g,`read_write`)],invocationCount:g.length,...l.getGate(0),body:`bridgeCosts[bridgeCostsOffset + index] = 0u;`}),r({id:`reduce-bridge-costs`,bindings:[D(`partners`,S),D(`edgeSources`,T),D(`neighborsIn`,a.topology.neighbors),D(`maximumIn`,a.edgeMaximum??a.topology.weights),D(`bridgeCosts`,g,`atomic`)],invocationCount:T.length,...l.getGate(1),declarations:P,body:`let sourceNode = edgeSources[edgeSourcesOffset + index];
  if (sourceNode == MISSING) { return; }
  let destination = neighborsIn[neighborsInOffset + index];
  if (partners[partnersOffset + sourceNode] == destination) {
    let representative = min(sourceNode, destination);
    let weight = bitcast<u32>(maximumIn[maximumInOffset + index]) & 0x7fffffffu;
    atomicMax(&bridgeCosts[bridgeCostsOffset + representative], weight);
  }`});let N=a.diameterUpperBound;r({id:`publish-diameter`,bindings:[D(`stage`,C),D(`partners`,S),D(`mapping`,E),D(`bridgeCosts`,g),...N?[D(`diameterIn`,N)]:[],D(`diameterOut`,o.diameterUpperBound,`read_write`)],invocationCount:E.length,...l.getGate(0),declarations:P+A+`
fn addUpward(first: f32, second: f32) -> f32 {
  if (first == 0.0 || second == 0.0) { return max(first, second); }
  // The permitted range keeps positive path costs normal and this sum below float32 overflow.
  return bitcast<f32>(bitcast<u32>(first + second) + 1u);
}`,body:`if (index >= stage[stageOffset + PREVIOUS_COUNT]) { return; }
  let peer = partners[partnersOffset + index];
  if (peer < index) { return; }
  var diameter = ${N?`diameterIn[diameterInOffset + index]`:`0.0`};
  if (peer != MISSING) {
    let bridge = bitcast<f32>(bridgeCosts[bridgeCostsOffset + index]);
    let peerDiameter = ${N?`diameterIn[diameterInOffset + peer]`:`0.0`};
    diameter = addUpward(addUpward(diameter, peerDiameter), bridge);
  }
  diameterOut[diameterOutOffset + mapping[mappingOffset + index]] = diameter;`})}var I=2**20,ee=2**20,te=2**96,L=2**-126,R=[`count`,`iterationCount`,`converged`,`iterationLimitReached`,`candidateOverflow`,`invalidCount`,`complete`];function z(e,t,n){return c(e,`targetNodeCount`,t,1,n),Uint32Array.of(t)}var B=e;function V(e,t,n,r,i){let a=new x({id:n,input:r.pairFlags,output:r.pairRanks}).getCommandNodes(e);for(let e of a)v(n,e.type===`compute`,`pair ranking must declare compute nodes`),t.push(b(e,r.stage,i))}function H(e,t,n,r,i,a,o,s,c,l){let{state:u,stage:d,partners:f,edgeSources:p,edgeStrengths:m,pairFlags:h,pairRanks:g,nodeMask:v}=o,{offsets:y,neighbors:b,weights:x}=i.topology,S=h.length,C=p.length,w=`256u`;n({id:`arm-row-check`,bindings:[B(`state`,u),B(`stage`,d,`read_write`),s.binding],invocationCount:1,declarations:k+A+N,body:`stage[stageOffset + ROW_LIMIT_EXCEEDED] = 0u;
  ${s.armWGSL}
  if (!canMatch()) { ${s.disarmWGSL} }`}),n({id:`check-source-row-capacity`,bindings:[B(`state`,u),B(`offsets`,y),B(`stage`,d,`atomic`)],invocationCount:S,...s.getGate(0),declarations:k+A,body:`if (index >= state[stateOffset + LIVE_NODE_COUNT]) { return; }
  let slots = offsets[offsetsOffset + index + 1u] - offsets[offsetsOffset + index];
  if (slots > ${w}) { atomicOr(&stage[stageOffset + ROW_LIMIT_EXCEEDED], 1u); }`}),n({id:`begin-matching`,bindings:[B(`state`,u,`read_write`),B(`stage`,d,`read_write`),s.binding],invocationCount:1,declarations:k+A+N,body:`let requested = canMatch();
  let exceedsRowLimit = stage[stageOffset + ROW_LIMIT_EXCEEDED] != 0u;
  let enabled = requested && !exceedsRowLimit;
  if (requested && exceedsRowLimit) { state[stateOffset + CANDIDATE_OVERFLOW] = 1u; }
  let liveNodes = state[stateOffset + LIVE_NODE_COUNT];
  stage[stageOffset + PREVIOUS_COUNT] = select(0u, liveNodes, enabled);
  stage[stageOffset + ACCEPTED_PAIR_COUNT] = 0u;
  stage[stageOffset + PAIR_LIMIT] = select(0u, liveNodes - state[stateOffset + TARGET_NODE_COUNT], enabled);
  stage[stageOffset + MATCH_ROUND_ENABLED] = select(0u, 1u, enabled);
  stage[stageOffset + ROUND_ACCEPTED_COUNT] = 0u;
  stage[stageOffset + HAS_UNMATCHED_PAIR] = 0u;
  if (enabled) {
    state[stateOffset + ITERATION_COUNT] += 1u;
    ${s.armWGSL}
  } else {
    ${s.disarmWGSL}
  }`}),n({id:`clear-partners`,bindings:[B(`partners`,f,`read_write`)],invocationCount:S,...s.getGate(0),declarations:P,body:`partners[partnersOffset + index] = MISSING;`});let T=i.edgeMinimum?`let reverseSlot = lowerBoundNeighbors(reverseStart, reverseEnd, row);
    if (reverseSlot < reverseEnd && neighbors[neighborsOffset + reverseSlot] == row) {
      priority = max(forwardWeight, bitcast<u32>(weights[weightsOffset + reverseSlot]) & 0x7fffffffu);
    }`:`let boundedEnd = min(reverseEnd, reverseStart + ${w});
    for (var reverseSlot = reverseStart; reverseSlot < boundedEnd; reverseSlot++) {
      if (neighbors[neighborsOffset + reverseSlot] == row) {
        let reverseWeight = bitcast<u32>(weights[weightsOffset + reverseSlot]) & 0x7fffffffu;
        if (priority == MISSING) { priority = forwardWeight; }
        priority = max(priority, reverseWeight);
      }
    }`;n({id:`edge-owners-and-reciprocal-priorities`,bindings:[B(`stage`,d),B(`offsets`,y),B(`neighbors`,b),B(`weights`,x),B(`edgeSources`,p,`read_write`),B(`edgeStrengths`,m,`read_write`)],invocationCount:C,...s.getGate(1),declarations:A+P+_(`offsets`)+(i.edgeMinimum?_(`neighbors`):``),body:`let liveNodes = stage[stageOffset + PREVIOUS_COUNT];
  var owner = MISSING;
  var priority = MISSING;
  if (index < offsets[offsetsOffset + liveNodes]) {
    let row = upperBoundOffsets(0u, liveNodes + 1u, index) - 1u;
    let destination = neighbors[neighborsOffset + index];
    if (destination < liveNodes && destination != row) {
      owner = row;
      let forwardWeight = bitcast<u32>(weights[weightsOffset + index]) & 0x7fffffffu;
      let reverseStart = offsets[offsetsOffset + destination];
      let reverseEnd = offsets[offsetsOffset + destination + 1u];
      ${T}
    }
  }
  edgeSources[edgeSourcesOffset + index] = owner;
  edgeStrengths[edgeStrengthsOffset + index] = priority;`});for(let i=0;i<l;i++){let a=`round-${i}`;U(e,t,e=>n({...e,id:`${a}-${e.id}`}),`${r}-${a}`,b,o,s)}n({id:`check-maximality`,bindings:[B(`stage`,d,`atomic`),B(`neighbors`,b),B(`partners`,f),B(`edgeSources`,p),B(`edgeStrengths`,m)],invocationCount:C,...s.getGate(1),declarations:A+P,body:`let priority = edgeStrengths[edgeStrengthsOffset + index];
  if (priority == MISSING) { return; }
  let sourceNode = edgeSources[edgeSourcesOffset + index];
  let destination = neighbors[neighborsOffset + index];
  if (partners[partnersOffset + sourceNode] == MISSING &&
      partners[partnersOffset + destination] == MISSING) {
    atomicOr(&stage[stageOffset + HAS_UNMATCHED_PAIR], 1u);
  }`}),n({id:`finish-matching`,bindings:[B(`state`,u,`read_write`),B(`stage`,d,`read_write`),B(`nodeCountOut`,a.nodeCount,`read_write`),c.binding],invocationCount:1,declarations:k+A,body:`let liveNodes = stage[stageOffset + PREVIOUS_COUNT];
  var accepted = stage[stageOffset + ACCEPTED_PAIR_COUNT];
  if (liveNodes > 0u) {
    if (stage[stageOffset + HAS_UNMATCHED_PAIR] != 0u) {
      state[stateOffset + MATCHING_LIMIT_REACHED] = 1u;
      accepted = 0u;
    } else if (accepted == 0u) {
      state[stateOffset + STALLED] = 1u;
    } else {
      state[stateOffset + LIVE_NODE_COUNT] = liveNodes - accepted;
      state[stateOffset + LEVEL_COUNT] += 1u;
    }
  }
  stage[stageOffset + ACCEPTED_PAIR_COUNT] = accepted;
  nodeCountOut[nodeCountOutOffset] = select(0u, liveNodes - accepted, accepted != 0u);
  ${c.armWGSL}
  if (accepted == 0u) { ${c.disarmWGSL} }`}),n({id:`final-follower-flags`,bindings:[B(`partners`,f),B(`pairFlags`,h,`read_write`)],invocationCount:S,...c.getGate(0),body:`pairFlags[pairFlagsOffset + index] = select(0u, 1u, partners[partnersOffset + index] < index);`}),V(e,t,`${r}-rank-final-followers`,o,M),n({id:`dense-labels`,bindings:[B(`stage`,d),B(`partners`,f),B(`pairRanks`,g),B(`nodeMask`,v,`read_write`),B(`mapping`,a.fineToCoarse,`read_write`),B(`liveMaskOut`,a.nodeMask,`read_write`)],invocationCount:S,...c.getGate(0),declarations:A+P,body:`let previousCount = stage[stageOffset + PREVIOUS_COUNT];
  var group = MISSING;
  if (index < previousCount) {
    let representative = min(index, partners[partnersOffset + index]);
    group = representative - pairRanks[pairRanksOffset + representative];
  }
  mapping[mappingOffset + index] = group;
  nodeMask[nodeMaskOffset + index] = select(0u, 1u, index < previousCount);
  let coarseCount = previousCount - stage[stageOffset + ACCEPTED_PAIR_COUNT];
  liveMaskOut[liveMaskOutOffset + index] = select(0u, 1u, index < coarseCount);`})}function U(e,t,n,r,i,a,o){let{stage:s,choices:c,partners:l,edgeSources:u,edgeStrengths:d,pairFlags:f,pairRanks:p}=a,m=f.length,h=u.length,g=`let priority = edgeStrengths[edgeStrengthsOffset + index];
  if (priority == MISSING) { return; }
  let sourceNode = edgeSources[edgeSourcesOffset + index];
  let destination = neighbors[neighborsOffset + index];
  if (partners[partnersOffset + sourceNode] != MISSING ||
      partners[partnersOffset + destination] != MISSING) { return; }
  let choiceBase = choicesOffset + CHOICE_STRIDE * sourceNode;`,_=[B(`edgeSources`,u),B(`edgeStrengths`,d),B(`neighbors`,i),B(`partners`,l),B(`choices`,c,`atomic`)];n({id:`initialize-proposals`,bindings:[B(`choices`,c,`read_write`)],invocationCount:m,...o.getGate(0),declarations:P,body:`let base = choicesOffset + CHOICE_STRIDE * index;
  choices[base + STRENGTH_WORD] = 0u;
  choices[base + NEIGHBOR_WORD] = MISSING;`}),n({id:`proposal-strength`,bindings:_,invocationCount:h,...o.getGate(1),declarations:P,body:`${g}
  atomicMax(&choices[choiceBase + STRENGTH_WORD], priority);`}),n({id:`proposal-neighbor`,bindings:_,invocationCount:h,...o.getGate(1),declarations:P,body:`${g}
  if (priority == atomicLoad(&choices[choiceBase + STRENGTH_WORD])) {
    atomicMin(&choices[choiceBase + NEIGHBOR_WORD], destination);
  }`}),n({id:`pair-flags`,bindings:[B(`stage`,s),B(`choices`,c),B(`pairFlags`,f,`read_write`)],invocationCount:m,...o.getGate(0),declarations:A+P,body:`var paired = false;
  if (index < stage[stageOffset + PREVIOUS_COUNT]) {
    let peer = choices[choicesOffset + CHOICE_STRIDE * index + NEIGHBOR_WORD];
    if (peer < index) {
      paired = choices[choicesOffset + CHOICE_STRIDE * peer + NEIGHBOR_WORD] == index;
    }
  }
  pairFlags[pairFlagsOffset + index] = select(0u, 1u, paired);`}),V(e,t,`${r}-rank-pairs`,a,j),n({id:`clip-pairs`,bindings:[B(`stage`,s,`read_write`),B(`pairFlags`,f),B(`pairRanks`,p)],invocationCount:1,...o.getGate(2),declarations:A,body:`let last = ${m-1}u;
  let proposed = pairFlags[pairFlagsOffset + last] + pairRanks[pairRanksOffset + last];
  let accepted = min(proposed, stage[stageOffset + PAIR_LIMIT] - stage[stageOffset + ACCEPTED_PAIR_COUNT]);
  stage[stageOffset + ROUND_ACCEPTED_COUNT] = accepted;
  stage[stageOffset + ACCEPTED_PAIR_COUNT] += accepted;`}),n({id:`write-pairs`,bindings:[B(`stage`,s),B(`choices`,c),B(`pairRanks`,p),B(`partners`,l,`read_write`)],invocationCount:m,...o.getGate(0),declarations:A+P,body:`let peer = choices[choicesOffset + CHOICE_STRIDE * index + NEIGHBOR_WORD];
  let accepted = stage[stageOffset + ROUND_ACCEPTED_COUNT];
  if (peer == MISSING || accepted == 0u) { return; }
  if (choices[choicesOffset + CHOICE_STRIDE * peer + NEIGHBOR_WORD] == index &&
      pairRanks[pairRanksOffset + max(index, peer)] < accepted) {
    partners[partnersOffset + index] = peer;
  }`}),n({id:`advance-matching`,bindings:[B(`stage`,s,`read_write`),o.binding],invocationCount:1,declarations:A,body:`if (stage[stageOffset + MATCH_ROUND_ENABLED] != 0u &&
      (stage[stageOffset + ROUND_ACCEPTED_COUNT] == 0u ||
       stage[stageOffset + ACCEPTED_PAIR_COUNT] == stage[stageOffset + PAIR_LIMIT])) {
    stage[stageOffset + MATCH_ROUND_ENABLED] = 0u;
    ${o.disarmWGSL}
  }`})}var W=`GPUGraphCoarsening`,G=`
fn isValidWeight(value: f32) -> bool {
  let bits = bitcast<u32>(value);
  let minimum = bitcast<u32>(f32(${L}));
  let maximum = bitcast<u32>(f32(${te}));
  return (bits & 0x7fffffffu) == 0u || (bits >= minimum && bits <= maximum);
}
`;function K(r,i,a){let{id:o,props:s,nodeCount:c,edgeCapacity:l,maximumMatchingIterations:u}=i,{topology:d,output:p}=s,m=g(r,`${o}-target-node-count`,a),h=m.nodes,_=e,v=(e,t)=>f(r,`${o}-${e}`,`uint32`,t),y=(e,t)=>f(r,`${o}-${e}`,`float32`,t),b=v(`state`,D),x=(e,t=o)=>{h.push(n(r,{...e,id:`${t}-${e.id}`,operation:W,variant:e.id}))};if(x({id:`initialize`,bindings:[_(`parameters`,m.parameters),_(`state`,b,`read_write`)],invocationCount:1,declarations:k,body:`let requested = parameters[parametersOffset];
  state[stateOffset + INVALID_COUNT] = select(0u, 1u, requested == 0u || requested > ${c}u);
  state[stateOffset + LIVE_NODE_COUNT] = ${c}u;
  state[stateOffset + TARGET_NODE_COUNT] = requested;
  state[stateOffset + LEVEL_COUNT] = 0u;
  state[stateOffset + ITERATION_COUNT] = 0u;
  state[stateOffset + STALLED] = 0u;
  state[stateOffset + MATCHING_LIMIT_REACHED] = 0u;
  state[stateOffset + CANDIDATE_OVERFLOW] = 0u;`}),x({id:`validate-offsets`,bindings:[_(`offsetsIn`,d.offsets),_(`state`,b,`atomic`)],invocationCount:c+1,declarations:k,body:`let offset = offsetsIn[offsetsInOffset + index];
  var bad = offset > ${l}u;
  if (index == 0u) {
    bad = bad || offset != 0u;
  } else {
    bad = bad || offset < offsetsIn[offsetsInOffset + index - 1u];
  }
  if (bad) { atomicAdd(&state[stateOffset + INVALID_COUNT], 1u); }`}),s.nodeWeights&&x({id:`validate-node-weights`,bindings:[_(`valuesIn`,s.nodeWeights),_(`state`,b,`atomic`)],invocationCount:c,declarations:k+G,body:`if (!isValidWeight(valuesIn[valuesInOffset + index])) {
    atomicAdd(&state[stateOffset + INVALID_COUNT], 1u);
  }`}),d.weights&&l>0&&x({id:`validate-edge-weights`,bindings:[_(`offsetsIn`,d.offsets),_(`neighborsIn`,d.neighbors),_(`valuesIn`,d.weights),_(`state`,b,`atomic`)],invocationCount:l,declarations:k+G,body:`if (index < offsetsIn[offsetsInOffset + ${c}u] &&
      neighborsIn[neighborsInOffset + index] < ${c}u &&
      !isValidWeight(valuesIn[valuesInOffset + index])) {
    atomicAdd(&state[stateOffset + INVALID_COUNT], 1u);
  }`}),s.maximumIterations>0&&l>0){let e=(e,t)=>{let n=y(e,t);return x({id:`initialize-${e}`,bindings:[_(`weightsOut`,n,`read_write`)],invocationCount:t,body:`weightsOut[weightsOutOffset + index] = 1.0;`}),n},n={topology:{offsets:d.offsets,neighbors:d.neighbors,weights:d.weights??e(`edge-units`,l)},nodeWeights:s.nodeWeights??e(`node-units`,c)},i={state:b,stage:v(`level-state`,O),choices:v(`choices`,2*c),partners:v(`partners`,c),edgeSources:v(`edge-sources`,l),edgeStrengths:v(`edge-strengths`,l),pairFlags:v(`pair-flags`,c),pairRanks:v(`pair-ranks`,c),nodeMask:v(`node-mask`,c)},a={quotientSources:v(`quotient-sources`,l),quotientEdgeCounts:v(`quotient-arc-counts`,l),quotientCount:v(`quotient-count`,1),quotientOverflow:v(`quotient-overflow`,1),quotientGroupCounts:v(`quotient-group-counts`,c),crossingNeighbors:v(`crossing-neighbors`,l),bridgeCosts:v(`bridge-costs`,c),edgeBounds:v(`edge-bounds`,2*l)},f=t(r,{id:`${o}-matching-gate`,operation:W,shapes:[[c],[l],[1]]}),m=t(r,{id:`${o}-contraction-gate`,operation:W,shapes:[[c],[l],[c+1]]});for(let[e,t]of p.levels.entries()){let s=`${o}-level-${e}`,c=e=>x(e,s);H(r,h,c,s,n,t,i,f,m,u),F(r,h,c,s,n,t,i,a,m),n=t}}else if(s.maximumIterations>0){x({id:`no-edge-slots`,bindings:[_(`state`,b,`read_write`)],invocationCount:1,declarations:k+N,body:`if (canMatch()) {
    state[stateOffset + STALLED] = 1u;
    state[stateOffset + ITERATION_COUNT] = 1u;
  }`});for(let[e,t]of p.levels.entries())x({id:`level-${e}-empty`,bindings:[_(`nodeCountOut`,t.nodeCount,`read_write`),_(`edgeCountOut`,t.edgeCount,`read_write`)],invocationCount:1,body:`nodeCountOut[nodeCountOutOffset] = 0u;
  edgeCountOut[edgeCountOutOffset] = 0u;`})}return x({id:`publish-status`,bindings:[_(`state`,b),...R.map(e=>_(`${e}Out`,p.status[e],`read_write`))],invocationCount:1,declarations:k,body:`let invalidRows = state[stateOffset + INVALID_COUNT];
  let valid = invalidRows == 0u;
  let reached = valid && state[stateOffset + LIVE_NODE_COUNT] == state[stateOffset + TARGET_NODE_COUNT];
  let degreeExceeded = state[stateOffset + CANDIDATE_OVERFLOW] != 0u;
  let exhausted = valid && !reached && state[stateOffset + STALLED] == 0u && !degreeExceeded;
  countOut[countOutOffset] = state[stateOffset + LEVEL_COUNT];
  iterationCountOut[iterationCountOutOffset] = state[stateOffset + ITERATION_COUNT];
  convergedOut[convergedOutOffset] = select(0u, 1u, reached);
  iterationLimitReachedOut[iterationLimitReachedOutOffset] = select(0u, 1u, exhausted);
  candidateOverflowOut[candidateOverflowOutOffset] = select(0u, 1u, degreeExceeded);
  invalidCountOut[invalidCountOutOffset] = invalidRows;
  completeOut[completeOutOffset] = select(0u, 1u, reached);`}),h}var q=320,J=20,Y=class{id;props;nodeCount;edgeCapacity;maximumMatchingIterations;estimatedCommandNodeCount;inputs;outputs;targetParameter;constructor(e){let t=p(e,[`id`,`topology`,`nodeWeights`,`targetNodeCount`,`maximumIterations`,`maximumMatchingIterations`,`output`]),n=t.id??`graph-coarsening`;this.id=n,v(n,!!t.topology,`topology must supply CSR views`);let i=p(t.topology,[`offsets`,`neighbors`,`weights`]),{nodeCount:a,edgeCount:s}=r(n,i);c(n,`topology node count`,a,1,I),c(n,`topology.neighbors.length`,s,0,ee),this.nodeCount=a,this.edgeCapacity=s,c(n,`maximumIterations`,t.maximumIterations,0,32),this.maximumMatchingIterations=t.maximumMatchingIterations??16,c(n,`maximumMatchingIterations`,this.maximumMatchingIterations,1,32),t.nodeWeights!==void 0&&X(n,`nodeWeights`,t.nodeWeights,`float32`,a),typeof t.targetNodeCount==`number`?this.targetParameter=z(n,t.targetNodeCount,a):(X(n,`targetNodeCount`,t.targetNodeCount,`uint32`,1),this.targetParameter=t.targetNodeCount),v(n,!!t.output,`output must supply levels and status`);let l=p(t.output,[`levels`,`status`]);v(n,Array.isArray(l.levels),`output.levels must be an array`),c(n,`output.levels.length`,l.levels.length,t.maximumIterations,t.maximumIterations),v(n,l.status!==null&&typeof l.status==`object`,`output.status must supply all seven scalar views`);let f=m(n,l.status,R),h={};for(let e of R){let t=`output.status.${e}`;X(n,t,f[e],`uint32`,1),h[t]=f[e]}let g=l.levels,_=Array.from({length:t.maximumIterations},(e,t)=>{let r=g[t],i=`output.levels[${t}]`;v(n,!!r,`${i} must supply the level views`);let o=p(r,[`topology`,`nodeMask`,`fineToCoarse`,`nodeWeights`,`edgeMinimum`,`edgeMaximum`,`diameterUpperBound`,`nodeCount`,`edgeCount`]);v(n,!!o.topology,`${i}.topology must supply CSR views`);let c=p(o.topology,[`offsets`,`neighbors`,`weights`]);for(let[e,t,r,l]of[[`topology.offsets`,c.offsets,`uint32`,a+1],[`topology.neighbors`,c.neighbors,`uint32`,s],[`topology.weights`,c.weights,`float32`,s],[`nodeMask`,o.nodeMask,`uint32`,a],[`fineToCoarse`,o.fineToCoarse,`uint32`,a],[`nodeWeights`,o.nodeWeights,`float32`,a],[`edgeMinimum`,o.edgeMinimum,`float32`,s],[`edgeMaximum`,o.edgeMaximum,`float32`,s],[`diameterUpperBound`,o.diameterUpperBound,`float32`,a],[`nodeCount`,o.nodeCount,`uint32`,1],[`edgeCount`,o.edgeCount,`uint32`,1]])X(n,`${i}.${e}`,t,r,l),h[`${i}.${e}`]=t;return Object.freeze({...o,topology:c})});c(n,`output.levels.length`,g.length,_.length,_.length);let y={"topology.offsets":i.offsets,"topology.neighbors":i.neighbors,"topology.weights":i.weights,nodeWeights:t.nodeWeights,targetNodeCount:typeof t.targetNodeCount==`number`?void 0:t.targetNodeCount};d(n,h,y);let b=new Map;for(let[e,t]of Object.entries(h)){if(t===void 0)continue;let r=o(t),i=b.get(r);v(n,i===void 0,`${e} must use a distinct buffer from ${i}`),b.set(r,e)}this.inputs=y,this.outputs=h,this.props=Object.freeze({...t,topology:i,output:Object.freeze({levels:Object.freeze(_),status:f})}),this.estimatedCommandNodeCount=10+(q+J*this.maximumMatchingIterations)*_.length,u(n,this.estimatedCommandNodeCount)}getCommandNodes(e){let t={...this.inputs,...this.outputs};a(this.id,e,Object.values(t)),h(e,this.id,Object.fromEntries(Object.entries(t).filter(([,e])=>e&&e.length>0)));for(let[n,r]of Object.entries(t))r&&s(this.id,`${n} buffer byteLength`,r.buffer.byteLength,e.device.limits.maxBufferSize);let n=this.props.maximumIterations>0&&this.edgeCapacity>0,r=n?Math.max(this.nodeCount*40,this.edgeCapacity*8,64):32;return s(this.id,`scratch byteLength`,r,e.device.limits.maxBufferSize),i(e.device,this.id,`scratch`,r,`reduce the node or slot capacity`),v(this.id,e.device.limits.maxStorageBuffersPerShaderStage>=8,`device.maxStorageBuffersPerShaderStage must be at least 8`),n&&v(this.id,Math.min(e.device.limits.maxComputeWorkgroupSizeX,e.device.limits.maxComputeInvocationsPerWorkgroup)>=256,`device workgroup limits must support 256 invocations in X for quotient sort and scan`),K(e,this,this.targetParameter)}};function X(e,t,n,r,i){v(e,n!=null,`${t} must be a packed ${r} view with ${i} rows`),l(n,[r],{id:e,contributor:`GPUGraphCoarsening`},t),c(e,`${t}.length`,n.length,i,i)}var Z=[.23,.74,.16,.37,.43,.59,.46,.24,.67,.76,.72,.35,.87,.56],Q=Z.length/2,$=[[0,1,9],[2,3,8],[4,5,7],[0,2,2],[1,3,4],[1,2,3],[2,4,5],[3,5,2],[0,5,1]],ne=S({parameters:w,caption:`Color shows the final GPU groups. Thick links join nodes within the same group.`,createInputs({world:e}){let t=Array.from({length:Q},()=>[]);for(let[e,n,r]of[...$,[1,2,1],[0,0,99]])t[e].push([n,r]),e!==n&&t[n].push([e,r]);let n=new Uint32Array(Q+1);for(let[e,r]of t.entries())n[e+1]=n[e]+r.length;let r=t.flat();return{offsets:n,neighbors:Uint32Array.from(r,([e])=>e),weights:Float32Array.from(r,([,e])=>e),positions:Float32Array.from(Z,(t,n)=>n%2==0?t*e.width:t)}},build(e,t,r){let i=t.neighbors.length,a=r.maximumIterations,o=e.allocate(`target-node-count`,`uint32`,1),s=e.allocate(`level-count`,`uint32`,1),c=Array.from({length:a},(t,n)=>{let r=(t,r,i)=>e.allocate(`level-${n}-${t}`,r,i).view;return{topology:{offsets:r(`offsets`,`uint32`,Q+1),neighbors:r(`neighbors`,`uint32`,i),weights:r(`weights`,`float32`,i)},nodeMask:r(`node-mask`,`uint32`,Q),fineToCoarse:r(`fine-to-coarse`,`uint32`,Q),nodeWeights:r(`node-weights`,`float32`,Q),edgeMinimum:r(`edge-minimum`,`float32`,i),edgeMaximum:r(`edge-maximum`,`float32`,i),diameterUpperBound:r(`diameter-upper-bound`,`float32`,Q),nodeCount:r(`node-count`,`uint32`,1),edgeCount:r(`edge-count`,`uint32`,1)}}),l=t=>e.allocate(t,`uint32`,1).view;e.graph.add(new Y({topology:{offsets:e.upload(`offsets`,`uint32`,t.offsets).view,neighbors:e.upload(`neighbors`,`uint32`,t.neighbors).view,weights:e.upload(`weights`,`float32`,t.weights).view},nodeWeights:e.upload(`node-weights`,`float32`,Float32Array.of(1,2,3,4,5,6,7)).view,targetNodeCount:o.view,maximumIterations:a,maximumMatchingIterations:1,output:{levels:c,status:{count:s.view,iterationCount:l(`iteration-count`),converged:l(`converged`),iterationLimitReached:l(`iteration-limit-reached`),candidateOverflow:l(`candidate-overflow`),invalidCount:l(`invalid-count`),complete:l(`complete`)}}}));let u=e.allocate(`membership`,`uint32`,Q);e.graph.add(n(e.graph,{id:`compose-coarsening-display-maps`,operation:`display-graph-coarsening`,invocationCount:Q,bindings:[{name:`levelCount`,view:s.view,type:`u32`,access:`read`},...c.map(({fineToCoarse:e},t)=>({name:`levelMap${t}`,view:e,type:`u32`,access:`read`})),{name:`membership`,view:u.view,type:`u32`,access:`read_write`}],body:`
  var groupId = index;
  let published = levelCount[levelCountOffset];
  ${c.map((e,t)=>`if (published > ${t}u) { groupId = levelMap${t}[levelMap${t}Offset + groupId]; }`).join(`
  `)}
  membership[membershipOffset + index] = groupId;`}));let d=e.upload(`edges`,`uint32x2`,Uint32Array.from($.flatMap(([e,t])=>[e,t]))),f=e.allocate(`group-edges`,`uint32x2`,d.length);return e.graph.add(n(e.graph,{id:`highlight-within-group-edges`,operation:`display-graph-coarsening`,invocationCount:d.length,bindings:[{name:`edges`,view:d.view,type:`u32`,access:`read`},{name:`membership`,view:u.view,type:`u32`,access:`read`},{name:`groupEdges`,view:f.view,type:`u32`,access:`read_write`}],body:`
  let source = edges[edgesOffset + 2u * index];
  let destination = edges[edgesOffset + 2u * index + 1u];
  let sameGroup = membership[membershipOffset + source] == membership[membershipOffset + destination];
  groupEdges[groupEdgesOffset + 2u * index] = source;
  // A zero-length segment leaves the original between-group edge visible underneath.
  groupEdges[groupEdgesOffset + 2u * index + 1u] = select(source, destination, sameGroup);`})),{outputs:{positions:e.upload(`positions`,`float32x2`,t.positions),edges:d,groupEdges:f,membership:u},update:e=>o.write(Uint32Array.of(e.targetNodeCount))}},rebuildOn:[`maximumIterations`],interaction:C(w,{kind:`level`,hint:`choose node count`,x:`targetNodeCount`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({outputs:e})=>[{layer:`segments`,context:!0,nodes:e.positions,edges:e.edges,radius:2},{layer:`dots`,context:!0,positions:e.positions,radius:8},{layer:`segments`,nodes:e.positions,edges:e.groupEdges,values:e.membership,radius:6},{layer:`dots`,positions:e.positions,values:e.membership,radius:14}]});export{ne as default};