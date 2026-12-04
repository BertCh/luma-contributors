import{a as e,o as t,s as n}from"./network-view-utils-Byx8CXxa.js";import{r}from"./analysis-validation-error-CvcPbFHS.js";import{d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-histogram-DnBGJTMB.js";import{O as s,_ as c,f as l,j as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as d,t as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as p,t as m}from"./network-topology-D81-sX4w.js";import{rt as h}from"./dist-DkmyNt-b.js";var g=4;function _(e){return{controlWordCount:4+e+1,dispatchSlotCount:Math.floor(e/2)+1}}function v(e,t,n){let r=h.STORAGE|h.INDIRECT;return{nodeCount:n.nodeCount,queues:i(e,`${t}-queues`,`uint32`,2*n.nodeCount),queuedRound:i(e,`${t}-queued-round`,`uint32`,n.nodeCount),control:i(e,`${t}-control`,`uint32`,n.controlWordCount),dispatchEven:i(e,`${t}-dispatch-even`,`uint32`,n.dispatchSlotCount*64,r),dispatchOdd:i(e,`${t}-dispatch-odd`,`uint32`,n.dispatchSlotCount*64,r)}}function y(e){return e.stampBase+e.maximumIterations+1}function b(e,t){return 256*(e.dispatchSlotOffset+Math.floor(t/2))}function x(e,t,n,r){let i=r%2==1?t.dispatchOdd:t.dispatchEven,a=e.createDataView(i.buffer,{format:`uint32`,length:64,byteOffset:i.byteOffset+b(n,r)});return[{name:`queues`,view:t.queues,type:`u32`,access:`read_write`},{name:`queuedRound`,view:t.queuedRound,type:`atomic<u32>`,access:`read_write`},{name:`control`,view:t.control,type:`atomic<u32>`,access:`read_write`},{name:`nextDispatch`,view:a,type:`atomic<u32>`,access:`read_write`}]}function S(e,t,n){return`
const FRONTIER_MAXIMUM_X: u32 = ${n}u;
const FRONTIER_TRUNCATED_WORD: u32 = ${e.controlWordOffset+0}u;
const FRONTIER_LIMIT_WORD: u32 = ${e.controlWordOffset+1}u;
const FRONTIER_PARAMETER_0_WORD: u32 = ${e.controlWordOffset+2}u;
const FRONTIER_PARAMETER_1_WORD: u32 = ${e.controlWordOffset+3}u;
const FRONTIER_ROUND_COUNTS_WORD: u32 = ${e.controlWordOffset+4}u;
const FRONTIER_STAMP_BASE: u32 = ${e.stampBase}u;
const FRONTIER_QUEUE_NODE_COUNT: u32 = ${t}u;
const FRONTIER_SLOT_ROUND_WORD: u32 = 3u;

// Round index (within the phase) of the bound nextDispatch slot.
fn frontierNextRound() -> u32 {
  return atomicLoad(&nextDispatch[nextDispatchOffset + FRONTIER_SLOT_ROUND_WORD]);
}

fn frontierPush(targetNode: u32) {
  let nextRound = frontierNextRound();
  if (nextRound >= atomicLoad(&control[controlOffset + FRONTIER_LIMIT_WORD])) {
    atomicStore(&control[controlOffset + FRONTIER_TRUNCATED_WORD], 1u);
    return;
  }
  let nextStamp = FRONTIER_STAMP_BASE + nextRound + 1u;
  if (atomicMax(&queuedRound[queuedRoundOffset + targetNode], nextStamp) >= nextStamp) {
    return;
  }
  let slot = atomicAdd(&control[controlOffset + FRONTIER_ROUND_COUNTS_WORD + nextRound], 1u);
  queues[queuesOffset + (nextRound & 1u) * FRONTIER_QUEUE_NODE_COUNT + slot] = targetNode;
  if (slot % 256u == 0u && slot / 256u < FRONTIER_MAXIMUM_X) {
    atomicAdd(&nextDispatch[nextDispatchOffset], 1u);
  }
}`}function C(e,t){let{controlWordCount:n,dispatchSlotCount:r}=_(e.maximumIterations);return`if (index < ${n}u) {
    var controlValue = 0u;
    if (index == 1u) { controlValue = ${t.limit}; }
    if (index == 2u) { controlValue = ${t.parameter0??`0u`}; }
    if (index == 3u) { controlValue = ${t.parameter1??`0u`}; }
    control[controlOffset + ${e.controlWordOffset}u + index] = controlValue;
  }
  if (index < ${r*g}u) {
    let slot = index / ${g}u;
    let slotWord = index % ${g}u;
    let word = (${e.dispatchSlotOffset}u + slot) * 64u + slotWord;
    // x starts at 0 (pushes grow it), y and z at 1; word 3 is the slot's round index.
    var evenValue = select(1u, 0u, slotWord == 0u);
    var oddValue = evenValue;
    if (slotWord == 3u) {
      evenValue = 2u * slot;
      oddValue = 2u * slot + 1u;
    }
    dispatchEven[dispatchEvenOffset + word] = evenValue;
    dispatchOdd[dispatchOddOffset + word] = oddValue;
  }`}function w(e){let{controlWordCount:t,dispatchSlotCount:n}=_(e.maximumIterations);return Math.max(t,n*g)}function T(e){let t=`controlOffset + ${e.controlWordOffset}u`;return`let frontierLimit = control[${t} + 1u];
  var frontierRoundCount = 0u;
  for (var roundIndex = 0u; roundIndex < ${e.maximumIterations}u; roundIndex++) {
    if (roundIndex >= frontierLimit || control[${t} + 4u + roundIndex] == 0u) {
      break;
    }
    frontierRoundCount++;
  }
  frontierRoundCount = max(frontierRoundCount, min(frontierLimit, 1u));
  let frontierConverged = select(
    0u,
    1u,
    frontierLimit > 0u && control[${t} + 0u] == 0u
  );`}function E(e,t){let{state:n,phase:r,round:i,localIterations:a}=t,{nodeCount:o}=n,c=x(e,n,r,i+1),l=[...t.bindings,...c];s(t.operation,`${t.id} storage bindings`,l.length,8);let u=e.device.limits.maxComputeWorkgroupsPerDimension,f=i%2==0?n.dispatchEven:n.dispatchOdd,p=b(r,i);return d(e,{id:t.id,operation:t.operation,variant:t.variant,bindings:l,invocationCount:o,guardIndex:!1,condition:{id:`${t.id}-gate`,source:`gpu`,mode:`indirect`,buffer:f.buffer,byteOffset:f.byteOffset+p},extraResources:[{buffer:f,usage:`indirect`}],declarations:`${t.declarations??``}
${S(r,o,u)}
const FRONTIER_LOCAL_ITERATIONS: u32 = ${a}u;

var<workgroup> frontierLocalQueue: array<u32, 512>;
var<workgroup> frontierLocalCount: array<atomic<u32>, 2>;
var<workgroup> frontierSharedCount: u32;
var<private> frontierPushToLocal: bool;
var<private> frontierLocalWriteHalf: u32;

fn push(targetNode: u32) {
  if (frontierPushToLocal) {
    let slot = atomicAdd(&frontierLocalCount[frontierLocalWriteHalf], 1u);
    if (slot < 256u) {
      frontierLocalQueue[frontierLocalWriteHalf * 256u + slot] = targetNode;
      return;
    }
  }
  frontierPush(targetNode);
}

${t.visitSource}`,body:`// This round's index is one below the round of the slot it pushes into (rule 12: it is data).
  let currentRound = frontierNextRound() - 1u;
  let currentQueueBase = (currentRound & 1u) * FRONTIER_QUEUE_NODE_COUNT;
  if (localInvocationIndex == 0u) {
    frontierSharedCount = atomicLoad(&control[controlOffset + FRONTIER_ROUND_COUNTS_WORD + currentRound]);
  }
  let queueLength = workgroupUniformLoad(&frontierSharedCount);
  let dispatchedGroupCount = min(
    (queueLength + 255u) / 256u,
    FRONTIER_MAXIMUM_X
  );
  for (var chunk = workgroupId.x; chunk * 256u < queueLength; chunk += dispatchedGroupCount) {
    // Hop 0 reads the global queue chunk; hop k reads the local queue written by hop k - 1.
    frontierPushToLocal = FRONTIER_LOCAL_ITERATIONS > 1u;
    frontierLocalWriteHalf = 1u;
    let queueIndex = chunk * 256u + localInvocationIndex;
    if (queueIndex < queueLength) {
      visit(queues[queuesOffset + currentQueueBase + queueIndex]);
    }
    for (var hop = 1u; hop < FRONTIER_LOCAL_ITERATIONS; hop++) {
      // A queued node carries state written to storage by the previous hop's visit.
      storageBarrier();
      workgroupBarrier();
      let readHalf = hop & 1u;
      if (localInvocationIndex == 0u) {
        frontierSharedCount = min(atomicLoad(&frontierLocalCount[readHalf]), 256u);
        atomicStore(&frontierLocalCount[readHalf], 0u);
      }
      let localLength = workgroupUniformLoad(&frontierSharedCount);
      if (localLength == 0u) { break; }
      // The last hop pushes straight to the next global round.
      frontierPushToLocal = hop + 1u < FRONTIER_LOCAL_ITERATIONS;
      frontierLocalWriteHalf = (hop + 1u) & 1u;
      if (localInvocationIndex < localLength) {
        visit(frontierLocalQueue[readHalf * 256u + localInvocationIndex]);
      }
    }
    workgroupBarrier();
  }
  ${t.epilogueSource??``}`})}var D=1024,O=[`id`,`topology`,`startNodes`,`startCosts`,`startCount`,`maximumIterations`,`localIterations`,`maximumTieIterations`,`activeIterations`,`costLimit`,`costPrecision`,`laneCount`,`costBreaks`,`output`,`nodeCount`,`costBreakCount`],k=[`costs`,`predecessors`,`predecessorEdges`,`bands`,`bandCounts`,`unresolvedCount`,`status`],A=[`offsets`,`neighbors`,`weights`,`nodePositions`],j=[`converged`,`iterationCount`,`iterationLimitReached`,`relaxationCount`,`reachedEdgeCount`];function M(e){let t=a(e,O),n=a(t.output,k),r=t.topology?Reflect.get(t.topology,`status`):void 0;return Object.freeze({...t,topology:t.topology&&Object.freeze({...a(t.topology,A),...r===void 0?{}:{status:r&&typeof r==`object`?a(r,[`complete`]):Object.freeze({})}}),output:Object.freeze({...n,...n.status?{status:Object.freeze({...a(n.status,j),...a(n.status,[`inputIncomplete`])})}:{}})})}var N=`GPUNetworkReachability`,P=`
const INFINITY_BITS: u32 = 0x7f800000u;
const NONE: u32 = 0xffffffffu;`,F=`
fn isPassableWeight(weightBits: u32) -> bool {
  return weightBits < 0x7f800000u || (weightBits & 0x7fffffffu) == 0u;
}`,I=`
var<workgroup> counterLow: atomic<u32>;
var<workgroup> counterHigh: atomic<u32>;

// Adds to this workgroup's 64-bit partial count.
fn addCount(count: u32) {
  if (count == 0u) { return; }
  let previous = atomicAdd(&counterLow, count);
  if (previous + count < previous) { atomicAdd(&counterHigh, 1u); }
}`;function L(e){return`if (localInvocationIndex == 0u) {
    let partialLow = atomicLoad(&counterLow);
    let partialHigh = atomicLoad(&counterHigh);
    if (partialLow != 0u || partialHigh != 0u) {
      let previous = atomicAdd(&control[controlOffset + ${e}u], partialLow);
      var carry = partialHigh;
      if (previous + partialLow < previous) { carry += 1u; }
      if (carry != 0u) { atomicAdd(&control[controlOffset + ${e+1}u], carry); }
    }
  }`}function R(e,t){return t?`min(activeIterations[activeIterationsOffset], ${e}u)`:`${e}u`}function z(e,t){let{state:n,phase:r}=t,i=[{name:`costBits`,view:t.costs,type:`u32`,access:`read_write`},{name:`queuedRound`,view:n.queuedRound,type:`u32`,access:`read_write`},{name:`control`,view:n.control,type:`u32`,access:`read_write`},{name:`dispatchEven`,view:n.dispatchEven,type:`u32`,access:`read_write`},{name:`dispatchOdd`,view:n.dispatchOdd,type:`u32`,access:`read_write`}];return t.predecessors&&i.push({name:`predecessors`,view:t.predecessors,type:`u32`,access:`read_write`}),t.activeIterations&&i.push({name:`activeIterations`,view:t.activeIterations,type:`u32`,access:`read`}),t.costLimit&&i.push({name:`costLimit`,view:t.costLimit,type:`f32`,access:`read`}),d(e,{id:t.id,operation:N,variant:`initialize`,bindings:i,invocationCount:Math.max(t.nodeCount,w(r),t.counterWordOffset===void 0?0:4),declarations:`${P}
const NODE_COUNT: u32 = ${t.nodeCount}u;`,body:`${C(r,{limit:R(r.maximumIterations,!!t.activeIterations),parameter0:t.costLimit?`bitcast<u32>(costLimit[costLimitOffset])`:void 0})}
  ${t.counterWordOffset===void 0?``:`if (index < 4u) { control[controlOffset + ${t.counterWordOffset}u + index] = 0u; }`}
  if (index < NODE_COUNT) {
    costBits[costBitsOffset + index] = INFINITY_BITS;
    // Stamps never need clearing within one encoding, but a previous encoding left them dirty.
    queuedRound[queuedRoundOffset + index] = 0u;
    ${t.predecessors?`predecessors[predecessorsOffset + index] = NONE;`:``}
  }`})}function B(e){return e===void 0?``:typeof e==`number`?`if (index >= ${e}u) { return; }`:`if (index >= sourceCount[sourceCountOffset]) { return; }`}function V(e,t){let n=[{name:`sources`,view:t.sources,type:`u32`,access:`read`}];return t.sourceCosts&&n.push({name:`sourceCosts`,view:t.sourceCosts,type:`f32`,access:`read`}),typeof t.sourceCount==`object`&&n.push({name:`sourceCount`,view:t.sourceCount,type:`u32`,access:`read`}),n.push({name:`costBits`,view:t.costs,type:`atomic<u32>`,access:`read_write`},...x(e,t.state,t.phase,0)),d(e,{id:t.id,operation:N,variant:`seed`,bindings:n,invocationCount:t.sources.length,declarations:`${P}
const NODE_COUNT: u32 = ${t.nodeCount}u;
${S(t.phase,t.nodeCount,e.device.limits.maxComputeWorkgroupsPerDimension)}`,body:`${B(t.sourceCount)}
  let node = sources[sourcesOffset + index];
  if (node >= NODE_COUNT) { return; }
  let cost = ${t.sourceCosts?`sourceCosts[sourceCostsOffset + index]`:`0.0`};
  if (!(cost >= 0.0)) { return; }
  ${t.hasCostLimit?`if (cost > bitcast<f32>(atomicLoad(&control[controlOffset + FRONTIER_PARAMETER_0_WORD]))) { return; }`:``}
  // Fold -0.0 so the u32 bit order of non-negative floats matches numeric order.
  let bits = select(bitcast<u32>(cost), 0u, cost == 0.0);
  if (bits >= INFINITY_BITS) { return; }
  atomicMin(&costBits[costBitsOffset + node], bits);
  frontierPush(node);`})}function H(e,t){let{csr:n,laneNodeCount:r,counterWordOffset:i}=t,a=i!==void 0;return E(e,{id:t.id,operation:N,variant:`${r===void 0?`relax`:`relax-lanes`}${a?`-counted`:``}`,epilogueSource:a?L(i):void 0,state:t.state,phase:t.phase,round:t.round,localIterations:t.localIterations,bindings:[{name:`offsets`,view:n.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:n.neighbors,type:`u32`,access:`read`},{name:`weights`,view:n.weights,type:`f32`,access:`read`},{name:`costBits`,view:t.costs,type:`atomic<u32>`,access:`read_write`}],declarations:`${P}
${F}
const NODE_COUNT: u32 = ${r??t.nodeCount}u;
const EDGE_COUNT: u32 = ${n.neighbors.length}u;${a?I:``}`,visitSource:`fn visit(node: u32) {
  let sourceCost = bitcast<f32>(atomicLoad(&costBits[costBitsOffset + node]));
  ${r===void 0?`let csrNode = node; let laneBase = 0u;`:`let laneBase = (node / NODE_COUNT) * NODE_COUNT; let csrNode = node - laneBase;`}
  let firstEdge = min(offsets[offsetsOffset + csrNode], EDGE_COUNT);
  let lastEdge = min(offsets[offsetsOffset + csrNode + 1u], EDGE_COUNT);
  ${t.hasCostLimit?`let costLimitValue = bitcast<f32>(atomicLoad(&control[controlOffset + FRONTIER_PARAMETER_0_WORD]));`:``}
  ${a?`addCount(select(0u, lastEdge - firstEdge, lastEdge > firstEdge));`:``}
  for (var edgeIndex = firstEdge; edgeIndex < lastEdge; edgeIndex++) {
    let targetCsrNode = neighbors[neighborsOffset + edgeIndex];
    let weightBits = bitcast<u32>(weights[weightsOffset + edgeIndex]);
    if (targetCsrNode >= NODE_COUNT || !isPassableWeight(weightBits)) { continue; }
    let weight = bitcast<f32>(weightBits);
    let targetNode = laneBase + targetCsrNode;
    let candidate = sourceCost + weight;
    ${t.hasCostLimit?`if (candidate > costLimitValue) { continue; }`:``}
    let candidateBits = select(bitcast<u32>(candidate), 0u, candidate == 0.0);
    if (candidateBits >= INFINITY_BITS) { continue; }
    if (candidateBits < atomicLoad(&costBits[costBitsOffset + targetNode])) {
      if (atomicMin(&costBits[costBitsOffset + targetNode], candidateBits) > candidateBits) {
        push(targetNode);
      }
    }
  }
}`})}function ee(e,t){let n=[{name:`control`,view:t.state.control,type:`u32`,access:`read`}],r=[];if(t.counters?.relaxationCount){n.push({name:`relaxationCount`,view:t.counters.relaxationCount,type:`u32`,access:`read_write`});let e=t.counters.wordOffset;r.push(`relaxationCount[relaxationCountOffset] = control[controlOffset + ${e}u];`,`relaxationCount[relaxationCountOffset + 1u] = control[controlOffset + ${e+1}u];`)}if(t.counters?.reachedEdgeCount){n.push({name:`reachedEdgeCount`,view:t.counters.reachedEdgeCount,type:`u32`,access:`read_write`});let e=t.counters.wordOffset+2;r.push(`reachedEdgeCount[reachedEdgeCountOffset] = control[controlOffset + ${e}u];`,`reachedEdgeCount[reachedEdgeCountOffset + 1u] = control[controlOffset + ${e+1}u];`)}return t.converged&&n.push({name:`converged`,view:t.converged,type:`u32`,access:`read_write`}),t.iterationCount&&n.push({name:`iterationCount`,view:t.iterationCount,type:`u32`,access:`read_write`}),d(e,{id:t.id,operation:N,variant:`finalize`,bindings:n,invocationCount:1,body:`${T(t.phase)}
  ${t.converged?`converged[convergedOffset] = frontierConverged${t.tiePhase?` & select(0u, 1u, control[controlOffset + ${t.tiePhase.controlWordOffset+0}u] == 0u)`:``};`:``}
  ${t.iterationCount?`iterationCount[iterationCountOffset] = frontierRoundCount;`:``}
  ${r.join(`
  `)}`})}function te(e,t){let{csr:n}=t;return d(e,{id:t.id,operation:N,variant:`reached-edges`,bindings:[{name:`offsets`,view:n.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:n.neighbors,type:`u32`,access:`read`},{name:`costs`,view:t.costs,type:`f32`,access:`read`},{name:`control`,view:t.state.control,type:`atomic<u32>`,access:`read_write`}],invocationCount:t.nodeCount,guardIndex:!1,declarations:`${P}
const NODE_COUNT: u32 = ${t.nodeCount}u;
const LANE_NODE_COUNT: u32 = ${t.laneNodeCount??t.nodeCount}u;
const EDGE_COUNT: u32 = ${n.neighbors.length}u;${I}`,body:`if (index < NODE_COUNT && bitcast<u32>(costs[costsOffset + index]) < INFINITY_BITS) {
    let csrNode = index % LANE_NODE_COUNT;
    let firstEdge = min(offsets[offsetsOffset + csrNode], EDGE_COUNT);
    let lastEdge = min(offsets[offsetsOffset + csrNode + 1u], EDGE_COUNT);
    var degree = 0u;
    for (var edgeIndex = firstEdge; edgeIndex < lastEdge; edgeIndex++) {
      if (neighbors[neighborsOffset + edgeIndex] < LANE_NODE_COUNT) { degree++; }
    }
    addCount(degree);
  }
  workgroupBarrier();
  ${L(t.counterWordOffset+2)}`})}function U(e,t){let{csr:n}=t,r=[{name:`offsets`,view:n.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:n.neighbors,type:`u32`,access:`read`},{name:`weights`,view:n.weights,type:`f32`,access:`read`},{name:`costs`,view:t.costs,type:`f32`,access:`read`},{name:`predecessors`,view:t.predecessors,type:`atomic<u32>`,access:`read_write`},{name:`levels`,view:t.levels,type:`atomic<u32>`,access:`read_write`}];return t.labels&&r.push({name:`labels`,view:t.labels,type:`u32`,access:`read`}),d(e,{id:t.id,operation:N,variant:t.labels?`predecessors-labelled`:`predecessors`,bindings:r,invocationCount:t.nodeCount,declarations:`${P}
${F}
const NODE_COUNT: u32 = ${t.nodeCount}u;
const EDGE_COUNT: u32 = ${n.neighbors.length}u;`,body:`let sourceCost = costs[costsOffset + index];
  if (bitcast<u32>(sourceCost) >= INFINITY_BITS) { return; }
  ${t.labels?`if (labels[labelsOffset + index] == NONE) { return; }`:``}
  let firstEdge = min(offsets[offsetsOffset + index], EDGE_COUNT);
  let lastEdge = min(offsets[offsetsOffset + index + 1u], EDGE_COUNT);
  for (var edgeIndex = firstEdge; edgeIndex < lastEdge; edgeIndex++) {
    let targetNode = neighbors[neighborsOffset + edgeIndex];
    let weightBits = bitcast<u32>(weights[weightsOffset + edgeIndex]);
    if (targetNode >= NODE_COUNT || !isPassableWeight(weightBits)) { continue; }
    let weight = bitcast<f32>(weightBits);
    let targetCost = costs[costsOffset + targetNode];
    if (bitcast<u32>(targetCost) >= INFINITY_BITS || sourceCost + weight != targetCost) { continue; }
    ${t.labels?`if (labels[labelsOffset + index] != labels[labelsOffset + targetNode]) { continue; }`:``}
    if (sourceCost < targetCost) {
      atomicMin(&predecessors[predecessorsOffset + targetNode], index);
      atomicStore(&levels[levelsOffset + targetNode], 0u);
    }
  }`})}function ne(e,t){return d(e,{id:t.id,operation:N,variant:`bands`,bindings:[{name:`costs`,view:t.costs,type:`f32`,access:`read`},{name:`thresholds`,view:t.thresholds,type:`f32`,access:`read`},{name:`bands`,view:t.bands,type:`u32`,access:`read_write`}],invocationCount:t.nodeCount,declarations:`${P}
const THRESHOLD_COUNT: u32 = ${t.thresholds.length}u;`,body:`let cost = costs[costsOffset + index];
  var band = NONE;
  if (bitcast<u32>(cost) < INFINITY_BITS) {
    var count = 0u;
    for (var thresholdIndex = 0u; thresholdIndex < THRESHOLD_COUNT; thresholdIndex++) {
      if (thresholds[thresholdsOffset + thresholdIndex] < cost) { count++; }
    }
    if (count < THRESHOLD_COUNT) { band = count; }
  }
  bands[bandsOffset + index] = band;`})}function W(e,t){let{tie:n}=e;return[{name:`offsets`,view:e.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:e.neighbors,type:`u32`,access:`read`},n.labeledWeights?{name:`labeledWeights`,view:n.labeledWeights.packed,type:`u32`,access:`read`}:{name:`weights`,view:n.weights,type:`f32`,access:`read`},{name:`levels`,view:n.levels,type:t?`atomic<u32>`:`u32`,access:t?`read_write`:`read`}]}function G(e,t,n){let r=e=>n?`atomicLoad(&levels[levelsOffset + NODE_COUNT + ${e}])`:`levels[levelsOffset + NODE_COUNT + ${e}]`;return`
${P}
${F}
const NODE_COUNT: u32 = ${e.costs.length}u;
const EDGE_COUNT: u32 = ${t}u;

fn isTieEdge(sourceNode: u32, targetNode: u32, edgeIndex: u32) -> bool {
  if (targetNode >= NODE_COUNT) { return false; }
  let sourceBits = ${r(`sourceNode`)};
  let targetBits = ${r(`targetNode`)};
  let weightBits = ${e.labeledWeights?`labeledWeights[labeledWeightsOffset + NODE_COUNT + edgeIndex]`:`bitcast<u32>(weights[weightsOffset + edgeIndex])`};
  if ((sourceBits & 0x7fffffffu) >= INFINITY_BITS ||
      (targetBits & 0x7fffffffu) >= INFINITY_BITS ||
      !isPassableWeight(weightBits)) { return false; }
  let sourceCost = bitcast<f32>(sourceBits);
  let targetCost = bitcast<f32>(targetBits);
  let weight = bitcast<f32>(weightBits);
  ${e.labeledWeights?`let sourceLabel = labeledWeights[labeledWeightsOffset + sourceNode];
  if (sourceLabel == NONE || sourceLabel != labeledWeights[labeledWeightsOffset + targetNode]) {
    return false;
  }`:``}
  return sourceCost == targetCost && sourceCost + weight == targetCost;
}

fn hasTieOutEdge(node: u32) -> bool {
  let firstEdge = min(offsets[offsetsOffset + node], EDGE_COUNT);
  let lastEdge = min(offsets[offsetsOffset + node + 1u], EDGE_COUNT);
  for (var edgeIndex = firstEdge; edgeIndex < lastEdge; edgeIndex++) {
    let targetNode = neighbors[neighborsOffset + edgeIndex];
    if (isTieEdge(node, targetNode, edgeIndex)) { return true; }
  }
  return false;
}`}function K(e,t){let{state:n,tiePhase:r,tie:i}=t,{costs:a,weights:o,labeledWeights:s}=i,c=[{name:`levels`,view:i.levels,type:`u32`,access:`read_write`},{name:`costs`,view:a,type:`f32`,access:`read`},{name:`control`,view:n.control,type:`u32`,access:`read_write`},{name:`dispatchEven`,view:n.dispatchEven,type:`u32`,access:`read_write`},{name:`dispatchOdd`,view:n.dispatchOdd,type:`u32`,access:`read_write`}];return s&&c.push({name:`labels`,view:s.labels,type:`u32`,access:`read`},{name:`weights`,view:o,type:`f32`,access:`read`},{name:`labeledWeights`,view:s.packed,type:`u32`,access:`read_write`}),t.unresolvedCount&&c.push({name:`unresolvedCount`,view:t.unresolvedCount,type:`u32`,access:`read_write`}),d(e,{id:t.id,operation:N,variant:`tie-initialize`,bindings:c,invocationCount:Math.max(a.length,s?o.length:0,w(r)),declarations:`${P}
const NODE_COUNT: u32 = ${a.length}u;`,body:`${C(r,{limit:`${r.maximumIterations}u`})}
  if (index < NODE_COUNT) {
    levels[levelsOffset + index] = NONE;
    levels[levelsOffset + NODE_COUNT + index] = bitcast<u32>(costs[costsOffset + index]);
    ${s?`labeledWeights[labeledWeightsOffset + index] = labels[labelsOffset + index];`:``}
  }${s?`
  if (index < ${o.length}u) {
    labeledWeights[labeledWeightsOffset + NODE_COUNT + index] = bitcast<u32>(weights[weightsOffset + index]);
  }`:``}${t.unresolvedCount?`
  if (index == 0u) { unresolvedCount[unresolvedCountOffset] = 0u; }`:``}`})}function q(e,t){let n=[{name:`sources`,view:t.sources,type:`u32`,access:`read`}];return t.labels&&n.push({name:`labels`,view:t.labels,type:`u32`,access:`read`}),t.sourceCosts&&n.push({name:`sourceCosts`,view:t.sourceCosts,type:`f32`,access:`read`}),typeof t.sourceCount==`object`&&n.push({name:`sourceCount`,view:t.sourceCount,type:`u32`,access:`read`}),n.push({name:`costs`,view:t.costs,type:`f32`,access:`read`},{name:`levels`,view:t.levels,type:`atomic<u32>`,access:`read_write`}),t.hasCostLimit&&n.push({name:`control`,view:t.state.control,type:`u32`,access:`read`}),d(e,{id:t.id,operation:N,variant:`tie-roots`,bindings:n,invocationCount:t.sources.length,declarations:`${P}
const NODE_COUNT: u32 = ${t.nodeCount}u;`,body:`${B(t.sourceCount)}
  let node = sources[sourcesOffset + index];
  if (node >= NODE_COUNT) { return; }
  let cost = ${t.sourceCosts?`sourceCosts[sourceCostsOffset + index]`:`0.0`};
  if (!(cost >= 0.0)) { return; }
  ${t.hasCostLimit?`if (cost > bitcast<f32>(control[controlOffset + ${t.phase.controlWordOffset+2}u])) { return; }`:``}
  let bits = select(bitcast<u32>(cost), 0u, cost == 0.0);
  if (bits >= INFINITY_BITS) { return; }
  ${t.labels?`if (labels[labelsOffset + node] != index) { return; }`:``}
  if (bits == bitcast<u32>(costs[costsOffset + node])) {
    // Duplicate accepted source rows may publish the same root concurrently.
    atomicStore(&levels[levelsOffset + node], 0u);
  }`})}function J(e,t){let{tie:n,neighbors:r}=t;return d(e,{id:t.id,operation:N,variant:`tie-seed`,bindings:[...W(t,!1),...x(e,t.state,t.tiePhase,0)],invocationCount:n.costs.length,declarations:`${G(n,r.length,!1)}
${S(t.tiePhase,n.costs.length,e.device.limits.maxComputeWorkgroupsPerDimension)}`,body:`if (levels[levelsOffset + index] == 0u && hasTieOutEdge(index)) {
    frontierPush(index);
  }`})}function Y(e,t){return E(e,{id:t.id,operation:N,variant:`tie-level`,state:t.state,phase:t.tiePhase,round:t.round,localIterations:t.localIterations,bindings:W(t,!0),declarations:G(t.tie,t.neighbors.length,!0),visitSource:`fn visit(node: u32) {
  let level = atomicLoad(&levels[levelsOffset + node]);
  if (level == NONE) { return; }
  let nextLevel = level + 1u;
  let firstEdge = min(offsets[offsetsOffset + node], EDGE_COUNT);
  let lastEdge = min(offsets[offsetsOffset + node + 1u], EDGE_COUNT);
  for (var edgeIndex = firstEdge; edgeIndex < lastEdge; edgeIndex++) {
    let targetNode = neighbors[neighborsOffset + edgeIndex];
    if (!isTieEdge(node, targetNode, edgeIndex)) { continue; }
    if (nextLevel < atomicLoad(&levels[levelsOffset + targetNode])) {
      if (atomicMin(&levels[levelsOffset + targetNode], nextLevel) > nextLevel && hasTieOutEdge(targetNode)) {
        push(targetNode);
      }
    }
  }
}`})}function X(e,t){return d(e,{id:t.id,operation:N,variant:`tie-predecessors`,bindings:[...W(t,!1),{name:`predecessors`,view:t.predecessors,type:`atomic<u32>`,access:`read_write`}],invocationCount:t.tie.costs.length,declarations:G(t.tie,t.neighbors.length,!1),body:`let level = levels[levelsOffset + index];
  if (level == NONE) { return; }
  let firstEdge = min(offsets[offsetsOffset + index], EDGE_COUNT);
  let lastEdge = min(offsets[offsetsOffset + index + 1u], EDGE_COUNT);
  for (var edgeIndex = firstEdge; edgeIndex < lastEdge; edgeIndex++) {
    let targetNode = neighbors[neighborsOffset + edgeIndex];
    if (!isTieEdge(index, targetNode, edgeIndex)) { continue; }
    let targetLevel = levels[levelsOffset + targetNode];
    if (targetLevel != 0u && targetLevel != NONE && level + 1u == targetLevel) {
      atomicMin(&predecessors[predecessorsOffset + targetNode], index);
    }
  }`})}function re(e,t){return d(e,{id:t.id,operation:N,variant:`unresolved-count`,bindings:[{name:`costs`,view:t.costs,type:`f32`,access:`read`},{name:`levels`,view:t.levels,type:`u32`,access:`read`},{name:`predecessors`,view:t.predecessors,type:`u32`,access:`read`},{name:`unresolvedCount`,view:t.unresolvedCount,type:`atomic<u32>`,access:`read_write`}],invocationCount:t.nodeCount,declarations:P,body:`if (bitcast<u32>(costs[costsOffset + index]) >= INFINITY_BITS) { return; }
  if (predecessors[predecessorsOffset + index] != NONE) { return; }
  if (levels[levelsOffset + index] == 0u) { return; }
  atomicAdd(&unresolvedCount[unresolvedCountOffset], 1u);`})}function ie(e,t){return d(e,{id:t.id,operation:`GPUNetworkReachability`,variant:`predecessor-edges`,invocationCount:t.predecessors.length,declarations:F,bindings:[{name:`parents`,view:t.predecessors,type:`u32`,access:`read`},{name:`offsets`,view:t.topology.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:t.topology.neighbors,type:`u32`,access:`read`},{name:`weights`,view:t.topology.weights,type:`f32`,access:`read`},{name:`edges`,view:t.predecessorEdges,type:`u32`,access:`read_write`}],body:`let end = min(offsets[offsetsOffset + index + 1u], ${t.topology.neighbors.length}u);
    for (var edge = min(offsets[offsetsOffset + index], ${t.topology.neighbors.length}u); edge < end; edge++) {
      let head = neighbors[neighborsOffset + edge];
      if (head >= ${t.predecessors.length}u || parents[parentsOffset + head] != index) { continue; }
      let weightBits = bitcast<u32>(weights[weightsOffset + edge]);
      let bits = weightBits & 0x7fffffffu;
      if (isPassableWeight(weightBits)) {
        let selected = edges[edgesOffset + head];
        if (selected == 0xffffffffu) { edges[edgesOffset + head] = edge; }
        else if (bits < (bitcast<u32>(weights[weightsOffset + selected]) & 0x7fffffffu)) { edges[edgesOffset + head] = edge; }
      }
    }`})}var Z=`GPUNetworkReachability`,Q=1024;function ae(e){return l(e,8)}var oe=64,se=4,ce=32,le=class{id;props;maximumIterations;localIterations;maximumTieIterations;laneCount;constructor(t){t=M(t),this.id=t.id??`network-reachability`,this.props=t;let i=t.output;n(this.id,i,[{outputs:{converged:i.status?.converged,iterationCount:i.status?.iterationCount,relaxationCount:i.status?.relaxationCount,reachedEdgeCount:i.status?.reachedEdgeCount}},{outputs:{predecessors:i.predecessors},inputs:{costs:i.costs}},{outputs:{predecessorEdges:i.predecessorEdges},inputs:{predecessors:i.predecessors}},{outputs:{bands:i.bands},inputs:{costs:i.costs}},{outputs:{unresolvedCount:i.unresolvedCount},inputs:{costs:i.costs,predecessors:i.predecessors}},{outputs:{bandCounts:i.bandCounts},inputs:{bands:i.bands}},{outputs:{iterationLimitReached:i.status?.iterationLimitReached},inputs:{converged:i.status?.converged}}]),this.maximumIterations=t.maximumIterations??oe,this.localIterations=t.localIterations??ce,this.maximumTieIterations=t.maximumTieIterations??se,this.laneCount=t.laneCount??1;let{id:a}=this,{output:o}=t,{nodeCount:s}=p(a,t.topology,{weights:!0}),l=t.topology.status;r(a,!l||!!l.complete,`topology.status.complete is required when topology.status is supplied`),r(a,!l||!!o.status?.inputIncomplete,`output.status.inputIncomplete is required when topology.status.complete is supplied`);for(let[e,n]of[[`topology.status.complete`,l?.complete],[`startNodes`,t.startNodes],[`activeIterations`,t.activeIterations],[`output.predecessors`,o.predecessors],[`output.predecessorEdges`,o.predecessorEdges],[`output.bands`,o.bands],[`output.bandCounts`,o.bandCounts],[`output.status.converged`,o.status?.converged],[`output.unresolvedCount`,o.unresolvedCount],[`output.status.iterationCount`,o.status?.iterationCount],[`output.status.iterationLimitReached`,o.status?.iterationLimitReached],[`output.status.inputIncomplete`,o.status?.inputIncomplete],[`output.status.relaxationCount`,o.status?.relaxationCount],[`output.status.reachedEdgeCount`,o.status?.reachedEdgeCount]])n&&u(n,[`uint32`],`${a} ${e}`);typeof t.startCount==`object`&&u(t.startCount,[`uint32`],`${a} startCount`);for(let[e,n]of[[`startCosts`,t.startCosts],[`costLimit`,t.costLimit],[`output.costs`,o.costs],[`costBreaks`,t.costBreaks]])n&&u(n,[`float32`],`${a} ${e}`);let d=o.costs.length;if(d<1)throw Error(`${a} output.costs must contain at least one node`);if(c(a,`laneCount`,this.laneCount),this.laneCount>1&&(o.predecessors||o.unresolvedCount))throw Error(`${a} laneCount > 1 does not support output.predecessors or output.unresolvedCount`);if(d%this.laneCount!==0)throw Error(`${a} output.costs length must be a multiple of laneCount`);if(s!==d/this.laneCount)throw Error(`${a} topology must contain one node per output.costs row per lane`);if(t.startCosts&&t.startCosts.length!==t.startNodes.length)throw Error(`${a} startCosts length must equal startNodes length`);typeof t.startCount==`number`&&c(a,`startCount`,t.startCount,0,t.startNodes.length);for(let[e,n]of[[`topology.status.complete`,l?.complete],[`startCount`,typeof t.startCount==`object`?t.startCount:void 0],[`activeIterations`,t.activeIterations],[`costLimit`,t.costLimit],[`output.status.converged`,o.status?.converged],[`output.unresolvedCount`,o.unresolvedCount],[`output.status.iterationCount`,o.status?.iterationCount],[`output.status.iterationLimitReached`,o.status?.iterationLimitReached],[`output.status.inputIncomplete`,o.status?.inputIncomplete]])if(n&&n.length!==1)throw Error(`${a} ${e} must contain exactly one row`);for(let[e,t]of[[`output.status.relaxationCount`,o.status?.relaxationCount],[`output.status.reachedEdgeCount`,o.status?.reachedEdgeCount]])if(t&&t.length!==2)throw Error(`${a} ${e} must contain exactly two rows`);for(let[e,t]of[[`output.predecessors`,o.predecessors],[`output.predecessorEdges`,o.predecessorEdges],[`output.bands`,o.bands]])if(t&&t.length!==d)throw Error(`${a} ${e} length must equal the node count`);if(!!(o.bands||o.bandCounts)!=!!t.costBreaks)throw Error(`${a} costBreaks is required exactly when output.bands or output.bandCounts is given`);if(t.costBreaks&&t.costBreaks.length<1)throw Error(`${a} costBreaks must contain at least one break`);if(o.bandCounts&&o.bandCounts.length!==t.costBreaks?.length)throw Error(`${a} output.bandCounts length must equal costBreaks length`);if(c(a,`maximumIterations`,this.maximumIterations,1,D),c(a,`localIterations`,this.localIterations,1,64),c(a,`maximumTieIterations`,this.maximumTieIterations,1,Q),o.predecessorEdges&&!o.predecessors)throw Error(`${a} output.predecessorEdges requires output.predecessors`);if(o.unresolvedCount&&!o.predecessors)throw Error(`${a} output.unresolvedCount requires output.predecessors`);e(a,$(o),[...m(t.topology),l?.complete,t.startNodes,t.startCosts,typeof t.startCount==`object`?t.startCount:void 0,t.activeIterations,t.costLimit,t.costBreaks])}getCommandNodes(e){let{id:n,props:r,maximumIterations:a,localIterations:c}=this,{output:l}=r,{offsets:u,neighbors:p,weights:m}=r.topology,h=r.topology.status?.complete,g=l.status?.inputIncomplete;t(n,e,ue(r));let b=l.costs.length;s(n,`output.costs rows`,b,ae(e.device));let x={offsets:u,neighbors:p,weights:m},S={maximumIterations:a,stampBase:0,controlWordOffset:0,dispatchSlotOffset:0},C=_(a),w=_(this.maximumTieIterations),T={maximumIterations:this.maximumTieIterations,stampBase:y(S),controlWordOffset:C.controlWordCount,dispatchSlotOffset:C.dispatchSlotCount},E=!!l.predecessors,D=!!l.status?.relaxationCount,O=!!l.status?.reachedEdgeCount,k=D||O,A=C.controlWordCount+(E?w.controlWordCount:0),j=k?A:void 0;t(n,e,[],{frontier:b*8,control:(A+(k?4:0))*4,dispatch:(C.dispatchSlotCount+(E?w.dispatchSlotCount:0))*64*4,tieLevelsAndCosts:E?b*8:4});let M=v(e,n,{nodeCount:b,controlWordCount:A+(k?4:0),dispatchSlotCount:C.dispatchSlotCount+(E?w.dispatchSlotCount:0)}),N=E?i(e,`${n}-tie-levels`,`uint32`,2*b):void 0,P=!!r.costLimit,F=[z(e,{id:`${n}-initialize`,nodeCount:b,state:M,phase:S,costs:l.costs,predecessors:l.predecessors,activeIterations:r.activeIterations,costLimit:r.costLimit,counterWordOffset:j})];r.startNodes.length>0&&F.push(V(e,{id:`${n}-seed`,nodeCount:b,state:M,phase:S,sources:r.startNodes,sourceCosts:r.startCosts,sourceCount:r.startCount,hasCostLimit:P,costs:l.costs}));for(let t=0;t<a;t++)F.push(H(e,{id:`${n}-relax-${t}`,nodeCount:b,state:M,phase:S,round:t,localIterations:c,csr:x,hasCostLimit:P,costs:l.costs,laneNodeCount:this.laneCount>1?b/this.laneCount:void 0,counterWordOffset:D?j:void 0}));if(O&&j!==void 0&&F.push(te(e,{id:`${n}-reached-edges`,nodeCount:b,state:M,csr:x,costs:l.costs,laneNodeCount:this.laneCount>1?b/this.laneCount:void 0,counterWordOffset:j})),l.predecessors&&N){let t={levels:N,costs:l.costs,weights:m};F.push(K(e,{id:`${n}-tie-initialize`,state:M,tiePhase:T,tie:t,unresolvedCount:l.unresolvedCount}),U(e,{id:`${n}-predecessors`,nodeCount:b,csr:x,costs:l.costs,predecessors:l.predecessors,levels:N})),r.startNodes.length>0&&F.push(q(e,{id:`${n}-tie-roots`,nodeCount:b,state:M,phase:S,sources:r.startNodes,sourceCosts:r.startCosts,sourceCount:r.startCount,hasCostLimit:P,costs:l.costs,levels:N})),F.push(J(e,{id:`${n}-tie-seed`,state:M,tiePhase:T,offsets:u,neighbors:p,tie:t}));for(let r=0;r<this.maximumTieIterations;r++)F.push(Y(e,{id:`${n}-tie-level-${r}`,state:M,tiePhase:T,round:r,localIterations:c,offsets:u,neighbors:p,tie:t}));F.push(X(e,{id:`${n}-tie-predecessors`,offsets:u,neighbors:p,tie:t,predecessors:l.predecessors}))}l.predecessors&&l.predecessorEdges&&F.push(f(e,{id:`${n}-clear-predecessor-edges`,operation:Z,view:l.predecessorEdges,type:`u32`,value:`0xffffffffu`}),ie(e,{id:`${n}-predecessor-edges`,topology:r.topology,predecessors:l.predecessors,predecessorEdges:l.predecessorEdges})),l.predecessors&&N&&l.unresolvedCount&&F.push(re(e,{id:`${n}-unresolved-count`,nodeCount:b,costs:l.costs,levels:N,predecessors:l.predecessors,unresolvedCount:l.unresolvedCount}));let I=l.status?.iterationLimitReached,L=l.status?.converged??(I?i(e,`${n}-converged-scratch`,`uint32`,1):void 0);if((L||l.status?.iterationCount||l.status?.relaxationCount||l.status?.reachedEdgeCount)&&F.push(ee(e,{id:`${n}-finalize`,state:M,phase:S,tiePhase:E?T:void 0,converged:L,iterationCount:l.status?.iterationCount,counters:j===void 0?void 0:{wordOffset:j,relaxationCount:l.status?.relaxationCount,reachedEdgeCount:l.status?.reachedEdgeCount}})),I&&L&&F.push(d(e,{id:`${n}-iteration-limit-reached`,operation:Z,variant:`iteration-limit-reached`,bindings:[{name:`converged`,view:L,type:`u32`,access:`read`},{name:`limitReached`,view:I,type:`u32`,access:`read_write`}],invocationCount:1,body:`limitReached[limitReachedOffset] = 1u - min(converged[convergedOffset], 1u);`})),r.costBreaks&&(l.bands||l.bandCounts)){let t=l.bands??i(e,`${n}-bands-scratch`,`uint32`,b);if(F.push(ne(e,{id:`${n}-bands`,nodeCount:b,costs:l.costs,thresholds:r.costBreaks,bands:t})),l.bandCounts){let i=r.costBreaks.length;F.push(...new o({id:`${n}-band-counts`,input:t,output:l.bandCounts,domain:[0,i]}).getCommandNodes(e))}}return g&&F.push(d(e,{id:`${n}-input-incomplete`,operation:Z,invocationCount:1,bindings:[...h?[{name:`inputComplete`,view:h,type:`u32`,access:`read`}]:[],{name:`inputIncomplete`,view:g,type:`u32`,access:`read_write`}],body:h?`inputIncomplete[inputIncompleteOffset] = u32(inputComplete[inputCompleteOffset] == 0u);`:`inputIncomplete[inputIncompleteOffset] = 0u;`})),F}};function ue(e){let{output:t}=e;return[...m(e.topology),e.topology.status?.complete,e.startNodes,e.startCosts,typeof e.startCount==`object`?e.startCount:void 0,e.activeIterations,e.costLimit,e.costBreaks,...$(t)]}function $(e){return[e.costs,e.predecessors,e.predecessorEdges,e.bands,e.bandCounts,e.status?.converged,e.unresolvedCount,e.status?.iterationCount,e.status?.iterationLimitReached,e.status?.inputIncomplete,e.status?.relaxationCount,e.status?.reachedEdgeCount]}export{w as _,Y as a,J as c,v as d,x as f,S as g,y as h,K as i,D as l,_ as m,Q as n,X as o,T as p,U as r,q as s,le as t,E as u,C as v};