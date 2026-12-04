import{t as e}from"./common-BvC4CAOY.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{C as n,D as r,F as i,O as a,_ as o,j as s,o as c,v as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as d}from"./network-topology-D81-sX4w.js";import{_ as f,d as p,f as m,g as h,h as g,l as _,m as v,t as y,u as b,v as x}from"./gpu-network-reachability-CAm06lux.js";import{n as S}from"./network-accessibility-lanes-quti29yi.js";import{s as C,t as w,u as T}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as E,t as D}from"./network-view-utils-Byx8CXxa.js";import{a as O,i as k}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as A}from"./analysis-validation-error-CvcPbFHS.js";import{n as j}from"./define-run-CmSjKmXo.js";import{m as M}from"./inputs-whB07slW.js";import{d as N,s as P}from"./pointer-overlay-BrluZLp7.js";import{g as F,i as I,l as L,m as ee,p as te,v as R}from"./roads-B18-dw0U.js";import{ed as z}from"./entry-preview-BpX85BBF.js";var B=`GPUNetworkCentrality`;function V(e,t,n){let r=0+e+1,i=r+t,a=i+t,o=a+e+1,s=o+n;return{nodeCount:e,forwardEdgeCount:t,reverseEdgeCount:n,forwardOffsets:0,forwardNeighbors:r,forwardWeights:i,reverseOffsets:a,reverseNeighbors:o,reverseWeights:s,wordCount:s+n}}function H(e,t){return`
const INFINITY_BITS: u32 = 0x7f800000u;
const NONE: u32 = 0xffffffffu;
const NODE_COUNT: u32 = ${e.nodeCount}u;
const FORWARD_EDGE_COUNT: u32 = ${e.forwardEdgeCount}u;
const REVERSE_EDGE_COUNT: u32 = ${e.reverseEdgeCount}u;
const FORWARD_OFFSETS: u32 = ${e.forwardOffsets}u;
const FORWARD_NEIGHBORS: u32 = ${e.forwardNeighbors}u;
const FORWARD_WEIGHTS: u32 = ${e.forwardWeights}u;
const REVERSE_OFFSETS: u32 = ${e.reverseOffsets}u;
const REVERSE_NEIGHBORS: u32 = ${e.reverseNeighbors}u;
const REVERSE_WEIGHTS: u32 = ${e.reverseWeights}u;
// Scratch words: sigma bits, remaining-edge counter, delta bits, one word per expanded node each.
const SIGMA_BASE: u32 = 0u;
const REMAINING_BASE: u32 = ${t}u;
const DELTA_BASE: u32 = ${2*t}u;

// A tight edge lies on a shortest path: the f32 sum the relaxation computes equals the target
// cost, and either the cost rises or the weight is exactly zero (review network-paths-02). A
// self-loop never is tight. A positive weight that float32 absorbs (cost + weight == cost, for
// example 1 at a cost of 2^24) is not tight: it would be tight in both directions of an
// undirected road and form a cycle that no positive weight could remove (fix review
// fr-fields-02). So only a cycle of exactly-zero weights can make the tight graph cyclic; the
// delta initialize kernel reports it.
fn isTightEdge(sourceNode: u32, targetNode: u32, sourceCost: f32, weight: f32, targetCost: f32) -> bool {
  return sourceNode != targetNode && weight >= 0.0 && bitcast<u32>(targetCost) < INFINITY_BITS &&
    sourceCost + weight == targetCost && (sourceCost < targetCost || weight == 0.0);
}

// Path counts are held as a float32 mantissa in [1, 2) (scratch word SIGMA_BASE + node, 0 when
// the node has no count) and a base-2 exponent (exponents view), so a count is not bounded by the
// float32 range (review network-paths-03). 2^shift for a shift in [-126, 0], exactly; 0 below
// -126, where the scaled term is under the resolution of anything it is added to.
fn getSigmaScale(shift: i32) -> f32 {
  if (shift < -126) { return 0.0; }
  return bitcast<f32>(u32(min(shift, 0) + 127) << 23u);
}`}function ne(e,t){let{layout:n}=t;return C(e,{id:t.id,operation:B,variant:`pack-adjacency`,bindings:[{name:`forwardOffsets`,view:t.forward.offsets,type:`u32`,access:`read`},{name:`forwardNeighbors`,view:t.forward.neighbors,type:`u32`,access:`read`},{name:`forwardWeights`,view:t.forward.weights,type:`u32`,access:`read`},{name:`reverseOffsets`,view:t.reverse.offsets,type:`u32`,access:`read`},{name:`reverseNeighbors`,view:t.reverse.neighbors,type:`u32`,access:`read`},{name:`reverseWeights`,view:t.reverse.weights,type:`u32`,access:`read`},{name:`adjacency`,view:t.adjacency,type:`u32`,access:`read_write`}],invocationCount:n.wordCount,declarations:`const FORWARD_NEIGHBORS: u32 = ${n.forwardNeighbors}u;
const FORWARD_WEIGHTS: u32 = ${n.forwardWeights}u;
const REVERSE_OFFSETS: u32 = ${n.reverseOffsets}u;
const REVERSE_NEIGHBORS: u32 = ${n.reverseNeighbors}u;
const REVERSE_WEIGHTS: u32 = ${n.reverseWeights}u;`,body:`var value = 0u;
  if (index < FORWARD_NEIGHBORS) {
    value = forwardOffsets[forwardOffsetsOffset + index];
  } else if (index < FORWARD_WEIGHTS) {
    value = forwardNeighbors[forwardNeighborsOffset + index - FORWARD_NEIGHBORS];
  } else if (index < REVERSE_OFFSETS) {
    value = forwardWeights[forwardWeightsOffset + index - FORWARD_WEIGHTS];
  } else if (index < REVERSE_NEIGHBORS) {
    value = reverseOffsets[reverseOffsetsOffset + index - REVERSE_OFFSETS];
  } else if (index < REVERSE_WEIGHTS) {
    value = reverseNeighbors[reverseNeighborsOffset + index - REVERSE_NEIGHBORS];
  } else {
    value = reverseWeights[reverseWeightsOffset + index - REVERSE_WEIGHTS];
  }
  adjacency[adjacencyOffset + index] = value;`})}function re(e,t){return C(e,{id:t.id,operation:B,variant:`expand-seeds`,bindings:[{name:`pivotNodes`,view:t.pivotNodes,type:`u32`,access:`read`},{name:`expandedSeeds`,view:t.expandedSeeds,type:`u32`,access:`read_write`}],invocationCount:t.batchCount*t.laneCount,declarations:`const NONE: u32 = 0xffffffffu;
const NODE_COUNT: u32 = ${t.nodeCount}u;
const LANE_COUNT: u32 = ${t.laneCount}u;
const PIVOT_COUNT: u32 = ${t.pivotNodes.length}u;
const SEED_STRIDE: u32 = ${t.seedStride}u;`,body:`let batch = index / LANE_COUNT;
  let lane = index - batch * LANE_COUNT;
  let row = batch * LANE_COUNT + lane;
  var seed = NONE;
  if (row < PIVOT_COUNT) {
    let pivot = pivotNodes[pivotNodesOffset + row];
    if (pivot < NODE_COUNT) { seed = lane * NODE_COUNT + pivot; }
  }
  expandedSeeds[expandedSeedsOffset + batch * SEED_STRIDE + lane] = seed;`})}function ie(e,t){return C(e,{id:t.id,operation:B,variant:`batch-info`,bindings:[{name:`batchInfo`,view:t.batchInfo,type:`u32`,access:`read_write`}],invocationCount:t.batchCount,declarations:`const LANE_COUNT: u32 = ${t.laneCount}u;
const SLOT_WORDS: u32 = 64u;`,body:`batchInfo[batchInfoOffset + index * SLOT_WORDS] = index * LANE_COUNT;`})}function U(e,t){return C(e,{id:t.id,operation:B,variant:`zero`,bindings:[{name:`betweenness`,view:t.betweenness,type:`f32`,access:`read_write`}],invocationCount:t.betweenness.length,body:`betweenness[betweennessOffset + index] = 0.0;`})}function W(e,t){let n=[{name:`costs`,view:t.costs,type:`f32`,access:`read`},{name:`batchInfo`,view:t.batchInfo,type:`u32`,access:`read`}];return t.closeness&&n.push({name:`closeness`,view:t.closeness,type:`f32`,access:`read_write`}),t.harmonicCloseness&&n.push({name:`harmonicCloseness`,view:t.harmonicCloseness,type:`f32`,access:`read_write`}),t.reachedCounts&&n.push({name:`reachedCounts`,view:t.reachedCounts,type:`u32`,access:`read_write`}),C(e,{id:t.id,operation:B,variant:`closeness`,bindings:n,invocationCount:t.laneCount*256,workgroupSize:256,guardIndex:!1,declarations:`const INFINITY_BITS: u32 = 0x7f800000u;
const NODE_COUNT: u32 = ${t.nodeCount}u;
const LANE_COUNT: u32 = ${t.laneCount}u;
const ROW_COUNT: u32 = ${t.rowCount}u;
var<workgroup> reachedPartial: array<u32, 256>;
var<workgroup> harmonicPartial: array<f32, 256>;
${t.closeness?`// Two unscaled operands at or below 2^125 sum to at most 2^126,
// inside WGSL's denominator range for accurate f32 division.
// A pivot has at most 2^24 costs. Scaling by 2^-32 leaves headroom for their sum.
const COST_SUM_THRESHOLD: f32 = 0x1p125f;
const COST_SUM_SCALE: f32 = 0x1p-32f;
struct ClosenessCostSum {
  value: f32,
  scaled: bool,
}
var<workgroup> costPartial: array<ClosenessCostSum, 256>;

fn addClosenessCosts(left: ClosenessCostSum, right: ClosenessCostSum) -> ClosenessCostSum {
  if (!left.scaled && !right.scaled && max(left.value, right.value) <= COST_SUM_THRESHOLD) {
    return ClosenessCostSum(left.value + right.value, false);
  }
  let leftScaled = select(left.value * COST_SUM_SCALE, left.value, left.scaled);
  let rightScaled = select(right.value * COST_SUM_SCALE, right.value, right.scaled);
  return ClosenessCostSum(leftScaled + rightScaled, true);
}`:``}`,body:`let lane = index / 256u;
  var reached = 0u;
  ${t.closeness?`var costSum = ClosenessCostSum(0.0, false);`:``}
  var harmonicSum = 0.0;
  if (lane < LANE_COUNT) {
    for (var node = localInvocationIndex; node < NODE_COUNT; node += 256u) {
      let cost = costs[costsOffset + lane * NODE_COUNT + node];
      if (bitcast<u32>(cost) < INFINITY_BITS) {
        reached++;
        ${t.closeness?`costSum = addClosenessCosts(costSum, ClosenessCostSum(cost, false));`:``}
        if (cost > 0.0) { harmonicSum += 1.0 / cost; }
      }
    }
  }
  reachedPartial[localInvocationIndex] = reached;
  ${t.closeness?`costPartial[localInvocationIndex] = costSum;`:``}
  harmonicPartial[localInvocationIndex] = harmonicSum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (localInvocationIndex < stride) {
      reachedPartial[localInvocationIndex] += reachedPartial[localInvocationIndex + stride];
      ${t.closeness?`costPartial[localInvocationIndex] = addClosenessCosts(costPartial[localInvocationIndex], costPartial[localInvocationIndex + stride]);`:``}
      harmonicPartial[localInvocationIndex] += harmonicPartial[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  let row = batchInfo[batchInfoOffset] + lane;
  if (localInvocationIndex == 0u && lane < LANE_COUNT && row < ROW_COUNT) {
    ${t.closeness?`let totalCost = costPartial[0];
    let reachedOthers = f32(reachedPartial[0]) - 1.0;
    let numerator = select(reachedOthers, reachedOthers * COST_SUM_SCALE, totalCost.scaled);
    closeness[closenessOffset + row] = select(0.0, numerator / totalCost.value, totalCost.value > 0.0);`:``}
    ${t.harmonicCloseness?`harmonicCloseness[harmonicClosenessOffset + row] = harmonicPartial[0];`:``}
    ${t.reachedCounts?`reachedCounts[reachedCountsOffset + row] = reachedPartial[0];`:``}
  }`})}function G(e,t){let{state:n,sigmaPhase:r,deltaPhase:i}=t;return C(e,{id:t.id,operation:B,variant:`reset`,bindings:[{name:`queuedRound`,view:n.queuedRound,type:`u32`,access:`read_write`},{name:`control`,view:n.control,type:`u32`,access:`read_write`},{name:`dispatchEven`,view:n.dispatchEven,type:`u32`,access:`read_write`},{name:`dispatchOdd`,view:n.dispatchOdd,type:`u32`,access:`read_write`}],invocationCount:Math.max(n.nodeCount,f(r),f(i)),body:`${x(r,{limit:`${r.maximumIterations}u`})}
  ${x(i,{limit:`${i.maximumIterations}u`})}
  if (index < ${n.nodeCount}u) {
    queuedRound[queuedRoundOffset + index] = 0u;
  }`})}function K(e,t){let{layout:n,expandedNodeCount:r,state:i,phase:a}=t;return C(e,{id:t.id,operation:B,variant:`sigma-initialize`,bindings:[{name:`adjacency`,view:t.adjacency,type:`u32`,access:`read`},{name:`costs`,view:t.costs,type:`f32`,access:`read`},{name:`scratch`,view:t.scratch,type:`u32`,access:`read_write`},{name:`exponents`,view:t.exponents,type:`u32`,access:`read_write`},...m(e,i,a,0)],invocationCount:r,declarations:`${H(n,r)}
${h(a,r,e.device.limits.maxComputeWorkgroupsPerDimension)}`,body:`let laneBase = (index / NODE_COUNT) * NODE_COUNT;
  let csrNode = index - laneBase;
  let cost = costs[costsOffset + index];
  var tightInCount = 0u;
  if (bitcast<u32>(cost) < INFINITY_BITS) {
    let first = min(adjacency[adjacencyOffset + REVERSE_OFFSETS + csrNode], REVERSE_EDGE_COUNT);
    let last = min(adjacency[adjacencyOffset + REVERSE_OFFSETS + csrNode + 1u], REVERSE_EDGE_COUNT);
    for (var edge = first; edge < last; edge++) {
      let sourceCsrNode = adjacency[adjacencyOffset + REVERSE_NEIGHBORS + edge];
      if (sourceCsrNode >= NODE_COUNT) { continue; }
      let weight = bitcast<f32>(adjacency[adjacencyOffset + REVERSE_WEIGHTS + edge]);
      if (isTightEdge(sourceCsrNode, csrNode, costs[costsOffset + laneBase + sourceCsrNode], weight, cost)) {
        tightInCount++;
      }
    }
  }
  scratch[scratchOffset + REMAINING_BASE + index] = tightInCount;
  scratch[scratchOffset + SIGMA_BASE + index] = 0u;
  exponents[exponentsOffset + index] = 0u;
  // Reached nodes without a tight in-edge are the roots: the pivots, and nodes reached only
  // across a positive weight that float32 absorbs. A root has one path: mantissa 1, exponent 0.
  if (tightInCount == 0u && bitcast<u32>(cost) < INFINITY_BITS) {
    scratch[scratchOffset + SIGMA_BASE + index] = 0x3f800000u;
    frontierPush(index);
  }`})}function q(e,t){let{layout:n,expandedNodeCount:r}=t;return b(e,{id:t.id,operation:B,variant:`sigma`,state:t.state,phase:t.phase,round:t.round,localIterations:t.localIterations,bindings:[{name:`adjacency`,view:t.adjacency,type:`u32`,access:`read`},{name:`costs`,view:t.costs,type:`f32`,access:`read`},{name:`scratch`,view:t.scratch,type:`atomic<u32>`,access:`read_write`},{name:`exponents`,view:t.exponents,type:`u32`,access:`read_write`}],declarations:`${H(n,r)}
fn loadScratchFloat(word: u32) -> f32 {
  return bitcast<f32>(atomicLoad(&scratch[scratchOffset + word]));
}`,visitSource:`fn visit(node: u32) {
  let laneBase = (node / NODE_COUNT) * NODE_COUNT;
  let csrNode = node - laneBase;
  let cost = costs[costsOffset + node];
  var tightInCount = 0u;
  // total * 2^totalExponent is the running path count.
  var total = 0.0;
  var totalExponent = 0;
  let firstReverse = min(adjacency[adjacencyOffset + REVERSE_OFFSETS + csrNode], REVERSE_EDGE_COUNT);
  let lastReverse = min(adjacency[adjacencyOffset + REVERSE_OFFSETS + csrNode + 1u], REVERSE_EDGE_COUNT);
  for (var edge = firstReverse; edge < lastReverse; edge++) {
    let sourceCsrNode = adjacency[adjacencyOffset + REVERSE_NEIGHBORS + edge];
    if (sourceCsrNode >= NODE_COUNT) { continue; }
    let weight = bitcast<f32>(adjacency[adjacencyOffset + REVERSE_WEIGHTS + edge]);
    if (!isTightEdge(sourceCsrNode, csrNode, costs[costsOffset + laneBase + sourceCsrNode], weight, cost)) { continue; }
    tightInCount++;
    let mantissa = loadScratchFloat(SIGMA_BASE + laneBase + sourceCsrNode);
    if (!(mantissa > 0.0)) { continue; }
    let exponent = bitcast<i32>(exponents[exponentsOffset + laneBase + sourceCsrNode]);
    if (total == 0.0) {
      total = mantissa;
      totalExponent = exponent;
    } else if (exponent > totalExponent) {
      total = total * getSigmaScale(totalExponent - exponent) + mantissa;
      totalExponent = exponent;
    } else {
      total += mantissa * getSigmaScale(exponent - totalExponent);
    }
  }
  // A root keeps the sigma 1 written by the initialize kernel.
  if (tightInCount > 0u) {
    var mantissaBits = 0u;
    if (total > 0.0) {
      // Normalise: the sum of at most 2^24 mantissas below 2 is a normal float32 of at least 1.
      let totalBits = bitcast<u32>(total);
      totalExponent += i32((totalBits >> 23u) & 0xffu) - 127;
      mantissaBits = (totalBits & 0x007fffffu) | 0x3f800000u;
    }
    exponents[exponentsOffset + node] = bitcast<u32>(totalExponent);
    atomicStore(&scratch[scratchOffset + SIGMA_BASE + node], mantissaBits);
  }
  let firstForward = min(adjacency[adjacencyOffset + FORWARD_OFFSETS + csrNode], FORWARD_EDGE_COUNT);
  let lastForward = min(adjacency[adjacencyOffset + FORWARD_OFFSETS + csrNode + 1u], FORWARD_EDGE_COUNT);
  for (var edge = firstForward; edge < lastForward; edge++) {
    let targetCsrNode = adjacency[adjacencyOffset + FORWARD_NEIGHBORS + edge];
    if (targetCsrNode >= NODE_COUNT) { continue; }
    let weight = bitcast<f32>(adjacency[adjacencyOffset + FORWARD_WEIGHTS + edge]);
    if (!isTightEdge(csrNode, targetCsrNode, cost, weight, costs[costsOffset + laneBase + targetCsrNode])) { continue; }
    if (atomicSub(&scratch[scratchOffset + REMAINING_BASE + laneBase + targetCsrNode], 1u) == 1u) {
      push(laneBase + targetCsrNode);
    }
  }
}`})}function J(e,t){let{layout:n,expandedNodeCount:r,state:i,phase:a}=t;return C(e,{id:t.id,operation:B,variant:`delta-initialize`,bindings:[{name:`adjacency`,view:t.adjacency,type:`u32`,access:`read`},{name:`costs`,view:t.costs,type:`f32`,access:`read`},{name:`scratch`,view:t.scratch,type:`u32`,access:`read_write`},...m(e,i,a,0)],invocationCount:r,declarations:`${H(n,r)}
${h(a,r,e.device.limits.maxComputeWorkgroupsPerDimension)}`,body:`let laneBase = (index / NODE_COUNT) * NODE_COUNT;
  let csrNode = index - laneBase;
  let cost = costs[costsOffset + index];
  var tightOutCount = 0u;
  if (bitcast<u32>(cost) < INFINITY_BITS) {
    let first = min(adjacency[adjacencyOffset + FORWARD_OFFSETS + csrNode], FORWARD_EDGE_COUNT);
    let last = min(adjacency[adjacencyOffset + FORWARD_OFFSETS + csrNode + 1u], FORWARD_EDGE_COUNT);
    for (var edge = first; edge < last; edge++) {
      let targetCsrNode = adjacency[adjacencyOffset + FORWARD_NEIGHBORS + edge];
      if (targetCsrNode >= NODE_COUNT) { continue; }
      let weight = bitcast<f32>(adjacency[adjacencyOffset + FORWARD_WEIGHTS + edge]);
      if (isTightEdge(csrNode, targetCsrNode, cost, weight, costs[costsOffset + laneBase + targetCsrNode])) {
        tightOutCount++;
      }
    }
    // The sigma phase left this counter at the number of tight predecessors that never released
    // the node. Above zero, the node was never ordered: the sigma phase hit its round limit, or
    // the node lies on or after a cycle of zero-weight tight edges. The batch status node tells
    // the two apart.
    if (scratch[scratchOffset + REMAINING_BASE + index] != 0u) {
      atomicStore(&control[controlOffset + FRONTIER_PARAMETER_0_WORD], 1u);
    }
  }
  scratch[scratchOffset + REMAINING_BASE + index] = tightOutCount;
  scratch[scratchOffset + DELTA_BASE + index] = 0u;
  if (tightOutCount == 0u && bitcast<u32>(cost) < INFINITY_BITS) {
    frontierPush(index);
  }`})}function ae(e,t){let{layout:n,expandedNodeCount:r}=t;return b(e,{id:t.id,operation:B,variant:`delta`,state:t.state,phase:t.phase,round:t.round,localIterations:t.localIterations,bindings:[{name:`adjacency`,view:t.adjacency,type:`u32`,access:`read`},{name:`costs`,view:t.costs,type:`f32`,access:`read`},{name:`scratch`,view:t.scratch,type:`atomic<u32>`,access:`read_write`},{name:`exponents`,view:t.exponents,type:`u32`,access:`read`}],declarations:`${H(n,r)}
fn loadScratchFloat(word: u32) -> f32 {
  return bitcast<f32>(atomicLoad(&scratch[scratchOffset + word]));
}`,visitSource:`fn visit(node: u32) {
  let laneBase = (node / NODE_COUNT) * NODE_COUNT;
  let csrNode = node - laneBase;
  let cost = costs[costsOffset + node];
  let nodeSigma = loadScratchFloat(SIGMA_BASE + node);
  let nodeExponent = bitcast<i32>(exponents[exponentsOffset + node]);
  var total = 0.0;
  let firstForward = min(adjacency[adjacencyOffset + FORWARD_OFFSETS + csrNode], FORWARD_EDGE_COUNT);
  let lastForward = min(adjacency[adjacencyOffset + FORWARD_OFFSETS + csrNode + 1u], FORWARD_EDGE_COUNT);
  for (var edge = firstForward; edge < lastForward; edge++) {
    let targetCsrNode = adjacency[adjacencyOffset + FORWARD_NEIGHBORS + edge];
    if (targetCsrNode >= NODE_COUNT) { continue; }
    let weight = bitcast<f32>(adjacency[adjacencyOffset + FORWARD_WEIGHTS + edge]);
    if (!isTightEdge(csrNode, targetCsrNode, cost, weight, costs[costsOffset + laneBase + targetCsrNode])) { continue; }
    let targetSigma = loadScratchFloat(SIGMA_BASE + laneBase + targetCsrNode);
    // A zero sigma only occurs when the sigma phase left the target unordered (round limit or a
    // zero-weight cycle).
    if (!(targetSigma > 0.0)) { continue; }
    // sigma(v) / sigma(w): the ratio of the mantissas times an exact power of two. A target has at
    // least the paths of each predecessor, so the exponent difference is never positive.
    let targetExponent = bitcast<i32>(exponents[exponentsOffset + laneBase + targetCsrNode]);
    let ratio = nodeSigma / targetSigma * getSigmaScale(nodeExponent - targetExponent);
    total += ratio * (1.0 + loadScratchFloat(DELTA_BASE + laneBase + targetCsrNode));
  }
  atomicStore(&scratch[scratchOffset + DELTA_BASE + node], bitcast<u32>(total));
  let firstReverse = min(adjacency[adjacencyOffset + REVERSE_OFFSETS + csrNode], REVERSE_EDGE_COUNT);
  let lastReverse = min(adjacency[adjacencyOffset + REVERSE_OFFSETS + csrNode + 1u], REVERSE_EDGE_COUNT);
  for (var edge = firstReverse; edge < lastReverse; edge++) {
    let sourceCsrNode = adjacency[adjacencyOffset + REVERSE_NEIGHBORS + edge];
    if (sourceCsrNode >= NODE_COUNT) { continue; }
    let weight = bitcast<f32>(adjacency[adjacencyOffset + REVERSE_WEIGHTS + edge]);
    if (!isTightEdge(sourceCsrNode, csrNode, costs[costsOffset + laneBase + sourceCsrNode], weight, cost)) { continue; }
    if (atomicSub(&scratch[scratchOffset + REMAINING_BASE + laneBase + sourceCsrNode], 1u) == 1u) {
      push(laneBase + sourceCsrNode);
    }
  }
}`})}function Y(e,t){return C(e,{id:t.id,operation:B,variant:`accumulate`,bindings:[{name:`scratch`,view:t.scratch,type:`u32`,access:`read`},{name:`seeds`,view:t.seeds,type:`u32`,access:`read`},{name:`betweenness`,view:t.betweenness,type:`f32`,access:`read_write`}],invocationCount:t.nodeCount,declarations:`const NODE_COUNT: u32 = ${t.nodeCount}u;
const LANE_COUNT: u32 = ${t.laneCount}u;
const DELTA_BASE: u32 = ${2*t.expandedNodeCount}u;
const BETWEENNESS_SCALE: f32 = ${T(t.betweennessScale)};`,body:`var total = 0.0;
  for (var lane = 0u; lane < LANE_COUNT; lane++) {
    let expanded = lane * NODE_COUNT + index;
    if (seeds[seedsOffset + lane] == expanded) { continue; }
    total += bitcast<f32>(scratch[scratchOffset + DELTA_BASE + expanded]);
  }
  betweenness[betweennessOffset + index] = betweenness[betweennessOffset + index] + BETWEENNESS_SCALE * total;`})}var X=2;function oe(e,t){return C(e,{id:t.id,operation:B,variant:`batch-status`,bindings:[{name:`control`,view:t.state.control,type:`u32`,access:`read`},{name:`batchStatus`,view:t.batchStatus,type:`u32`,access:`read_write`}],invocationCount:1,body:`let searchTruncated = batchStatus[batchStatusOffset] == 0u;
  let sigmaTruncated = control[controlOffset + ${t.sigmaPhase.controlWordOffset+0}u] != 0u;
  let deltaTruncated = control[controlOffset + ${t.deltaPhase.controlWordOffset+0}u] != 0u;
  let unordered = control[controlOffset + ${t.deltaPhase.controlWordOffset+2}u] != 0u;
  if (sigmaTruncated || deltaTruncated || unordered) {
    batchStatus[batchStatusOffset] = 0u;
  }
  batchStatus[batchStatusOffset + 1u] = select(0u, 1u, unordered && !sigmaTruncated);
  batchStatus[batchStatusOffset + ${X}u] = select(0u, 1u, searchTruncated || sigmaTruncated || deltaTruncated);`})}function se(e,t){let n=[{name:`batchStatus`,view:t.batchStatus,type:`u32`,access:`read`}];return t.converged&&n.push({name:`converged`,view:t.converged,type:`u32`,access:`read_write`}),t.zeroWeightCycle&&n.push({name:`zeroWeightCycle`,view:t.zeroWeightCycle,type:`u32`,access:`read_write`}),t.iterationLimitReached&&n.push({name:`iterationLimitReached`,view:t.iterationLimitReached,type:`u32`,access:`read_write`}),C(e,{id:t.id,operation:B,variant:`converged${t.converged?``:`-no-flag`}${t.zeroWeightCycle?`-cycle`:``}`,bindings:n,invocationCount:1,declarations:`const BATCH_COUNT: u32 = ${t.batchCount}u;
const SLOT_WORDS: u32 = 64u;`,body:`var allConverged = 1u;
  var anyCycle = 0u;
  var anyLimitReached = 0u;
  for (var batch = 0u; batch < BATCH_COUNT; batch++) {
    allConverged = min(allConverged, batchStatus[batchStatusOffset + batch * SLOT_WORDS]);
    anyCycle = max(anyCycle, batchStatus[batchStatusOffset + batch * SLOT_WORDS + 1u]);
    anyLimitReached = max(anyLimitReached, ${t.hasBetweenness?`batchStatus[batchStatusOffset + batch * SLOT_WORDS + ${X}u]`:`1u - batchStatus[batchStatusOffset + batch * SLOT_WORDS]`});
  }
  ${t.converged?`converged[convergedOffset] = allConverged;`:``}
  ${t.zeroWeightCycle?`zeroWeightCycle[zeroWeightCycleOffset] = anyCycle;`:``}
  ${t.iterationLimitReached?`iterationLimitReached[iterationLimitReachedOffset] = anyLimitReached;`:``}`})}function ce(e,t){return C(e,{id:t.id,operation:B,variant:`edge-accumulate`,invocationCount:t.layout.nodeCount,bindings:[{name:`adjacency`,view:t.adjacency,type:`u32`,access:`read`},{name:`scratch`,view:t.scratch,type:`u32`,access:`read`},{name:`exponents`,view:t.exponents,type:`u32`,access:`read`},{name:`costs`,view:t.costs,type:`f32`,access:`read`},{name:`edges`,view:t.edgeBetweenness,type:`f32`,access:`read_write`}],declarations:H(t.layout,t.expandedNodeCount),body:`let first = min(adjacency[adjacencyOffset + FORWARD_OFFSETS + index], FORWARD_EDGE_COUNT);
  let last = min(adjacency[adjacencyOffset + FORWARD_OFFSETS + index + 1u], FORWARD_EDGE_COUNT);
  for (var edge = first; edge < last; edge++) {
    let destination = adjacency[adjacencyOffset + FORWARD_NEIGHBORS + edge];
    let weight = bitcast<f32>(adjacency[adjacencyOffset + FORWARD_WEIGHTS + edge]);
    var total = 0.0;
    if (destination < NODE_COUNT) {
      for (var lane = 0u; lane < ${t.laneCount}u; lane++) {
        let sourceRow = lane * NODE_COUNT + index;
        let targetRow = lane * NODE_COUNT + destination;
        if (isTightEdge(index, destination, costs[costsOffset + sourceRow], weight, costs[costsOffset + targetRow])) {
          let denominator = bitcast<f32>(scratch[scratchOffset + targetRow]);
          if (denominator > 0.0) {
            let ratio = bitcast<f32>(scratch[scratchOffset + sourceRow]) / denominator * getSigmaScale(
              bitcast<i32>(exponents[exponentsOffset + sourceRow]) -
              bitcast<i32>(exponents[exponentsOffset + targetRow])
            );
            total += ratio * (1.0 + bitcast<f32>(scratch[scratchOffset + DELTA_BASE + targetRow]));
          }
        }
      }
    }
    edges[edgesOffset + edge] += ${T(t.betweennessScale)} * total;
  }`})}function le(e,t,n){let r=e=>Object.entries(e).flatMap(([e,t])=>t&&t.length>0?[{name:e,buffer:t.buffer.defaultBuffer?i(t.buffer.defaultBuffer):t.buffer,start:t.byteOffset,end:t.byteOffset+(t.length-1)*t.byteStride+t.rowByteLength}]:[]),a=r(t),o=r(n),s=(e,t)=>e.buffer===t.buffer&&e.start<t.end&&t.start<e.end;for(let[t,n]of a.entries()){for(let r of a.slice(t+1))A(e,!s(n,r),`outputs must use disjoint logical byte ranges for ${n.name} and ${r.name} (separate buffers or disjoint packed fields)`);for(let t of o)A(e,!s(n,t),`outputs must not overlap input logical byte ranges for ${n.name} and ${t.name} (separate buffers or disjoint packed fields)`)}}var ue=16777215,de=64,fe=16,Z=1,pe=class{id;props;executionProps;nodeCount;pivotCount;laneCount;batchCount;maximumIterations;localIterations;betweennessScale;estimatedCommandNodeCount;constructor(e){let t=he(e);this.id=t.id,this.props={...e},this.executionProps=t.props,this.nodeCount=t.nodeCount,this.pivotCount=t.pivotCount,this.laneCount=t.laneCount,this.batchCount=t.batchCount,this.maximumIterations=t.maximumIterations,this.localIterations=t.localIterations,this.betweennessScale=t.betweennessScale,this.estimatedCommandNodeCount=t.estimatedCommandNodeCount}getCommandNodes(e){let{id:n,nodeCount:r,pivotCount:i,laneCount:a,batchCount:o}=this,s=this.executionProps,{output:c}=s;Q(n,c),me(e,{...this,props:s});let l=!!(c.betweenness||c.edgeBetweenness),u=!!(c.closeness||c.harmonicCloseness||c.reachedCounts),d=a*r,f=Math.min(this.maximumIterations,r),m=[],h=D(a),_=t(e,`${n}-expanded-seeds`,`uint32`,o*h);m.push(re(e,{id:`${n}-expand-seeds`,nodeCount:r,laneCount:a,batchCount:o,seedStride:h,pivotNodes:s.pivotNodes,expandedSeeds:_}));let b=t(e,`${n}-costs`,`float32`,d),x=c.status?.converged||c.status?.zeroWeightCycle||c.status?.iterationLimitReached?t(e,`${n}-batch-converged`,`uint32`,o*64):void 0,S=u?t(e,`${n}-batch-info`,`uint32`,o*64):void 0;S&&m.push(ie(e,{id:`${n}-batch-info`,laneCount:a,batchCount:o,batchInfo:S}));let C;if(l){let i=V(r,s.topology.neighbors.length,s.reverseTopology.neighbors.length),a=t(e,`${n}-adjacency`,`uint32`,i.wordCount),o=t(e,`${n}-scratch`,`uint32`,3*d),l=t(e,`${n}-sigma-exponents`,`uint32`,d),u=v(f),h={maximumIterations:f,stampBase:0,controlWordOffset:0,dispatchSlotOffset:0},_={maximumIterations:f,stampBase:g(h),controlWordOffset:u.controlWordCount,dispatchSlotOffset:u.dispatchSlotCount};C={adjacency:a,scratch:o,exponents:l,layout:i,state:p(e,`${n}-frontier`,{nodeCount:d,controlWordCount:2*u.controlWordCount,dispatchSlotCount:2*u.dispatchSlotCount}),sigmaPhase:h,deltaPhase:_},m.push(ne(e,{id:`${n}-pack-adjacency`,layout:i,forward:s.topology,reverse:s.reverseTopology,adjacency:a}));for(let[t,r]of[[`betweenness`,c.betweenness],[`edge-betweenness`,c.edgeBetweenness]])r&&m.push(U(e,{id:`${n}-zero-${t}`,betweenness:r}))}for(let t=0;t<o;t++){let o=`${n}-batch-${t}`,l=E(e,_,t*h,a),u=x?E(e,x,t*64,1):void 0;if(m.push(...new y({id:`${o}-reachability`,topology:{offsets:s.topology.offsets,neighbors:s.topology.neighbors,weights:s.topology.weights},laneCount:a,startNodes:l,costLimit:s.costLimit,maximumIterations:f,localIterations:this.localIterations,output:{costs:b,status:{converged:u}}}).getCommandNodes(e)),S&&m.push(W(e,{id:`${o}-closeness`,nodeCount:r,laneCount:a,rowCount:i,costs:b,batchInfo:E(e,S,t*64,1),closeness:c.closeness,harmonicCloseness:c.harmonicCloseness,reachedCounts:c.reachedCounts})),C){let{adjacency:n,scratch:i,exponents:s,layout:u,state:p,sigmaPhase:h,deltaPhase:g}=C,_={layout:u,expandedNodeCount:d,state:p,adjacency:n,costs:b,scratch:i,exponents:s};m.push(G(e,{id:`${o}-reset`,state:p,sigmaPhase:h,deltaPhase:g}),K(e,{..._,id:`${o}-sigma-initialize`,phase:h}));for(let t=0;t<f;t++)m.push(q(e,{..._,id:`${o}-sigma-${t}`,phase:h,round:t,localIterations:Z}));m.push(J(e,{..._,id:`${o}-delta-initialize`,phase:g}));for(let t=0;t<f;t++)m.push(ae(e,{..._,id:`${o}-delta-${t}`,phase:g,round:t,localIterations:Z}));c.betweenness&&m.push(Y(e,{id:`${o}-accumulate`,nodeCount:r,laneCount:a,expandedNodeCount:d,betweennessScale:this.betweennessScale,scratch:i,seeds:l,betweenness:c.betweenness})),c.edgeBetweenness&&m.push(ce(e,{id:`${o}-accumulate-edges`,layout:u,expandedNodeCount:d,laneCount:a,betweennessScale:this.betweennessScale,adjacency:n,scratch:i,exponents:s,costs:b,edgeBetweenness:c.edgeBetweenness})),x&&m.push(oe(e,{id:`${o}-status`,state:p,sigmaPhase:h,deltaPhase:g,batchStatus:E(e,x,t*64,3)}))}}return x&&m.push(se(e,{id:`${n}-converged`,batchCount:o,batchStatus:x,converged:c.status?.converged,iterationLimitReached:c.status?.iterationLimitReached,hasBetweenness:l,zeroWeightCycle:c.status?.zeroWeightCycle})),c.status?.approximation&&m.push(w(e,{id:`${n}-approximation`,operation:`GPUNetworkCentrality`,view:c.status.approximation,type:`u32`,value:s.sampling===`sampled`?`1u`:`0u`})),m}};function me(e,t){let{id:i,props:a,nodeCount:o,laneCount:s,batchCount:c}=t,{output:l}=a,u={"topology.offsets":a.topology.offsets,"topology.neighbors":a.topology.neighbors,"topology.weights":a.topology.weights,"reverseTopology.offsets":a.reverseTopology.offsets,"reverseTopology.neighbors":a.reverseTopology.neighbors,"reverseTopology.weights":a.reverseTopology.weights,pivotNodes:a.pivotNodes,costLimit:a.costLimit,"output.betweenness":l.betweenness,"output.edgeBetweenness":l.edgeBetweenness,"output.closeness":l.closeness,"output.harmonicCloseness":l.harmonicCloseness,"output.reachedCounts":l.reachedCounts,...Object.fromEntries(Object.entries(l.status??{}).map(([e,t])=>[`output.status.${e}`,t]))};r(i,e,[...Object.values(u),a.topology.nodePositions,a.reverseTopology.nodePositions]),O(e,i,u);let d=s*o,f=Math.min(t.maximumIterations,o),p=v(f),m=!!(l.betweenness||l.edgeBetweenness),h=!!(l.status?.converged||l.status?.zeroWeightCycle||l.status?.iterationLimitReached),g=!!(l.closeness||l.harmonicCloseness||l.reachedCounts),_=[[`expanded seeds`,c*D(s)],[`costs`,d],[`reachability queues`,2*d],[`reachability queued rounds`,d],[`reachability control`,p.controlWordCount],[`reachability dispatch slots`,p.dispatchSlotCount*64]];g&&_.push([`batch info`,c*64]),h&&_.push([`batch status`,c*64]),m&&_.push([`adjacency`,V(o,a.topology.neighbors.length,a.reverseTopology.neighbors.length).wordCount],[`scratch`,3*d],[`sigma exponents`,d],[`dependency queues`,2*d],[`dependency queued rounds`,d],[`dependency control`,2*p.controlWordCount],[`dependency dispatch slots`,2*p.dispatchSlotCount*64]);for(let[t,r]of _)n(e.device,i,t,4*r,`reduce laneCount, pivot count, edge count or maximumIterations`)}function he(e,{separateStatusDispatches:t=!1}={}){let n=e.id??`network-centrality`;return A(n,!(e.output.betweenness||e.output.edgeBetweenness)||!!e.reverseTopology,`reverseTopology is required for betweenness; supply the transpose or request only distance metrics`),ge({...e,reverseTopology:e.reverseTopology??e.topology},{separateStatusDispatches:t})}function ge(t,{separateStatusDispatches:n=!1}={}){let r=t.id??`network-centrality`,{output:i}=t,f=d(r,t.topology,{weights:!0}),p=d(r,t.reverseTopology,{weights:!0});A(r,f.nodeCount===p.nodeCount,`reverseTopology must have the node count of topology`);let m=f.nodeCount;s(t.pivotNodes,[`uint32`],`${r} pivotNodes`);let h=t.pivotNodes.length;A(r,h>=1,`pivotNodes must contain at least one pivot`),t.costLimit&&(s(t.costLimit,[`float32`],`${r} costLimit`),A(r,t.costLimit.length===1,`costLimit must contain exactly one row`)),A(r,!!(i.betweenness||i.edgeBetweenness||i.closeness||i.harmonicCloseness||i.reachedCounts),`output must contain betweenness, edgeBetweenness, closeness, harmonicCloseness or reachedCounts`);for(let[e,t,n]of[[`output.betweenness`,i.betweenness,m],[`output.edgeBetweenness`,i.edgeBetweenness,f.edgeCount],[`output.closeness`,i.closeness,h],[`output.harmonicCloseness`,i.harmonicCloseness,h]])t&&(s(t,[`float32`],`${r} ${e}`),A(r,t.length===n,`${e} must contain one row per ${e===`output.betweenness`?`node`:e===`output.edgeBetweenness`?`edge slot`:`pivot`}`));i.reachedCounts&&(s(i.reachedCounts,[`uint32`],`${r} output.reachedCounts`),A(r,i.reachedCounts.length===h,`output.reachedCounts must contain one row per pivot`)),A(r,t.sampling===void 0||t.sampling===`exact`||t.sampling===`sampled`,`sampling must be 'exact' or 'sampled'`);let g=i.status?.approximation;g&&(s(g,[`uint32`],`${r} output.status.approximation`),o(r,`output.status.approximation.length`,g.length,1,1));let v=i.status?.converged;v&&(s(v,[`uint32`],`${r} output.status.converged`),A(r,v.length===1,`output.status.converged must contain exactly one row`));let y=i.status?.iterationLimitReached;y&&(s(y,[`uint32`],`${r} output.status.iterationLimitReached`),A(r,y.length===1,`output.status.iterationLimitReached must contain exactly one row`));let b=i.status?.zeroWeightCycle;b&&(s(b,[`uint32`],`${r} output.status.zeroWeightCycle`),A(r,b.length===1,`output.status.zeroWeightCycle must contain exactly one row`),A(r,!!(i.betweenness||i.edgeBetweenness),`output.status.zeroWeightCycle needs output.betweenness or output.edgeBetweenness`));let x=!!(v||b||y),C=t.maximumIterations??de,w=t.localIterations??fe;o(r,`maximumIterations`,C,1,_),o(r,`localIterations`,w,1,64);let T=t.betweennessScale??1;u(r,`betweennessScale`,Math.fround(T));let E=i.betweenness||i.edgeBetweenness?Math.min(c(8),c(12)):c(8),D=e(Math.floor(E/m),1,h),O=t.laneCount??Math.min(D,S({rowCount:h,nodeCount:m,edgeCount:f.edgeCount}));o(r,`laneCount`,O,1,h),a(r,`laneCount * nodeCount`,O*m,E);let j=Math.ceil(h/O),M=!!(i.betweenness||i.edgeBetweenness),N=!!(i.closeness||i.harmonicCloseness||i.reachedCounts);N&&a(r,`laneCount for closeness outputs`,O,ue);let P=Math.min(C,m),F=Number(!!i.betweenness)+Number(!!i.edgeBetweenness),I=P+2+Number(x)+Number(N)+(M?2*P+3+F+Number(x):0),L=1+Number(N)+(M?1+F:0)+Number(x)+Number(!!g)+j*I;return l(r,L),le(r,{betweenness:i.betweenness,edgeBetweenness:i.edgeBetweenness,closeness:i.closeness,harmonicCloseness:i.harmonicCloseness,reachedCounts:i.reachedCounts,...i.status},{offsets:t.topology.offsets,neighbors:t.topology.neighbors,weights:t.topology.weights,reverseOffsets:t.reverseTopology.offsets,reverseNeighbors:t.reverseTopology.neighbors,reverseWeights:t.reverseTopology.weights,pivotNodes:t.pivotNodes,costLimit:t.costLimit}),k(r,{closeness:i.closeness,harmonicCloseness:i.harmonicCloseness,reachedCounts:i.reachedCounts},{strictAlignedBindings:!0}),n||Q(r,i),{id:r,props:t,nodeCount:m,pivotCount:h,laneCount:O,batchCount:j,maximumIterations:C,localIterations:w,betweennessScale:T,estimatedCommandNodeCount:L}}function Q(e,t){k(e,{converged:t.status?.converged,iterationLimitReached:t.status?.iterationLimitReached,zeroWeightCycle:t.status?.zeroWeightCycle},{strictAlignedBindings:!0})}var $=P(z,`costLimit`),_e=j({parameters:z,caption:`Betweenness per intersection, sampled from the pivots within the cost limit.`,createInputs:({random:e,world:t})=>{let n=I(e,t),r=n.findNearestNode(t.width/2,.5);return{network:n,pivots:F(n,t,96),center:[n.nodes[r*2],n.nodes[r*2+1]]}},build(e,{network:t,pivots:n},r){let i=Math.round(r.pivotNodes),{topology:a}=M(e,t),o=e.allocate(`cost-limit`,`float32`,1),s=e.allocate(`betweenness`,`float32`,t.nodeCount);return e.graph.add(new pe({topology:a,reverseTopology:a,pivotNodes:e.upload(`pivot-nodes`,`uint32`,n.slice(0,i)).view,costLimit:o.view,betweennessScale:t.nodeCount/i,maximumIterations:48,output:{betweenness:s.view}})),{outputs:{...R(e,t),betweenness:s},update:e=>o.write(Float32Array.of(e.costLimit))}},rebuildOn:[`pivotNodes`],interaction:{kind:`reach`,hint:`reach out`,rest:({inputs:e,world:t,toUnit:n})=>n(L(e.center,$.default,t)),resolve(e,{inputs:t,outputs:n,peek:r}){let i=N($,Math.hypot(e.x-t.center[0],e.y-t.center[1])),a=r(n.betweenness),o=0;if(a)for(let e of a)Number.isFinite(e)&&(o=Math.max(o,e));return{values:{costLimit:i},glyphs:[{shape:`ring`,at:t.center,radius:i,dashed:!0},{shape:`line`,from:t.center,to:[e.x,e.y],dashed:!0}],readout:`costLimit ${i.toFixed(2)} · peak betweenness ${o.toFixed(0)}`}}},draw:({outputs:e})=>[te(e),ee(e,e.betweenness,{radius:2.2,range:[0,3e3]})]});export{_e as default};