import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{o as t,s as n}from"./network-view-utils-Byx8CXxa.js";import{c as r,d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{O as o,_ as s,d as c,j as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as d,b as f,h as p}from"./spatial-context-DmS4L1rK.js";import{s as m,t as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as g}from"./network-topology-D81-sX4w.js";import{n as _,t as v}from"./gpu-nearest-feature-join-zH4GJxTa.js";import{t as y}from"./network-spatial-context-vdXEE2YH.js";import{t as b}from"./network-accessibility-passes-kvhK6PZX.js";function x(e,t){let{id:n,operation:r,offsets:i,edgeSources:a,nodeCount:o}=t;return[h(e,{id:`${n}-clear`,operation:r,view:a,type:`u32`,value:`${b}u`}),m(e,{id:n,operation:r,variant:`edge-sources`,bindings:[{name:`offsets`,view:i,type:`u32`,access:`read`},{name:`edgeSources`,view:a,type:`u32`,access:`read_write`}],invocationCount:o,declarations:`const EDGE_COUNT: u32 = ${a.length}u;`,body:`let end = min(offsets[offsetsOffset + index + 1u], EDGE_COUNT);
  for (var edge = offsets[offsetsOffset + index]; edge < end; edge++) {
    edgeSources[edgeSourcesOffset + edge] = index;
  }`})]}var S=Object.freeze({...d,measure:`distance`}),C=`GPUNetworkSnapping`;function w(e){return _(e)}var T=2**27,E=class{id;props;pointCount;nodeCount;edgeCount;startDirection;spatialContext;constructor(t){let r=k(t);this.id=r.id??`network-snapping`,this.props=r,n(this.id,r.output),this.startDirection=r.startDirection??`both`;let{id:i}=this;e(i,[`both`,`forward`,`reverse`].includes(this.startDirection),`startDirection must be 'both', 'forward' or 'reverse'`),this.spatialContext=f(i,r.spatialContext,S);let{output:a}=r,{nodeCount:c,edgeCount:d}=g(i,r.topology,{nodePositions:!0});l(r.positions,[`float32x2`],`${i} positions`),a.snappedPositions&&l(a.snappedPositions,[`float32x2`],`${i} output.snappedPositions`);for(let[e,t]of[[`maximumSnapDistance`,r.maximumSnapDistance],[`output.snapFractions`,a.snapFractions],[`output.snapDistances`,a.snapDistances],[`output.sourceCosts`,a.sourceCosts],[`output.targetCosts`,a.targetCosts],[`output.startCosts`,a.startCosts]])t&&l(t,[`float32`],`${i} ${e}`);for(let[e,t]of[[`output.snappedEdges`,a.snappedEdges],[`output.startNodes`,a.startNodes],[`output.status.overflow`,a.status?.overflow]])t&&l(t,[`uint32`],`${i} ${e}`);this.pointCount=r.positions.length,this.nodeCount=c,this.edgeCount=d;for(let[e,t]of[[`output.snappedEdges`,a.snappedEdges],[`output.snapFractions`,a.snapFractions],[`output.snapDistances`,a.snapDistances],[`output.sourceCosts`,a.sourceCosts],[`output.targetCosts`,a.targetCosts],[`output.snappedPositions`,a.snappedPositions]])if(t&&t.length!==this.pointCount)throw Error(`${i} ${e} length must equal the position count`);for(let[e,t]of[[`output.startNodes`,a.startNodes],[`output.startCosts`,a.startCosts]])if(t&&t.length!==2*this.pointCount)throw Error(`${i} ${e} length must be twice the position count`);if(!!a.startNodes!=!!a.startCosts)throw Error(`${i} output.startNodes and output.startCosts must be given together`);for(let[e,t]of[[`maximumSnapDistance`,r.maximumSnapDistance],[`output.status.overflow`,a.status?.overflow]])if(t&&t.length!==1)throw Error(`${i} ${e} must contain exactly one row`);if(r.candidateCapacity!==void 0){if(s(i,`candidateCapacity`,r.candidateCapacity),!r.maximumSnapDistance)throw Error(`${i} candidateCapacity requires maximumSnapDistance`);if(!a.status?.overflow)throw Error(`${i} candidateCapacity requires output.status.overflow`)}if(r.maximumUnindexedWork!==void 0&&s(i,`maximumUnindexedWork`,r.maximumUnindexedWork,1,2**53-1),r.candidateCapacity===void 0&&o(i,`positions times topology edges without candidateCapacity`,this.pointCount*d,r.maximumUnindexedWork??T),a.status?.overflow&&r.candidateCapacity===void 0)throw Error(`${i} output.status.overflow requires candidateCapacity`);let p=O(r);u(i,p,D(r));let m=p.filter(e=>e!==void 0).map(e=>e.buffer);if(new Set(m).size!==m.length)throw Error(`${i} outputs must use separate buffers`)}getCommandNodes(e){let{id:n,props:r,pointCount:a,nodeCount:s,edgeCount:l}=this,{offsets:u,neighbors:d,weights:f}=r.topology,{nodePositions:h}=r.topology,{output:g}=r;t(n,e,[...D(r),...O(r)]),r.candidateCapacity!==void 0&&o(n,`topology edges with candidateCapacity`,l,w(e.device));let _=c(Math.max(l,1)),S=this.spatialContext.coordinateSpace===`longitude-latitude`,T=[];t(n,e,[],{edgeSources:l*4,pointScratch:a*4,...r.candidateCapacity===void 0?{}:{segments:l*8,candidates:S?0:r.candidateCapacity*8,boundsAndChildren:(2*_-1)*8,nodeTable:S?((2*_-1)*5+2*a)*4:0,joinState:16}});let E=`const NODE_COUNT: u32 = ${s}u;
const EDGE_COUNT: u32 = ${l}u;
const NONE: u32 = ${b}u;`,k=i(e,`${n}-edge-sources`,`uint32`,Math.max(l,1));T.push(...x(e,{id:`${n}-edge-sources`,operation:C,offsets:u,edgeSources:k,nodeCount:s}));let A=k,j=g.snapFractions??i(e,`${n}-fractions`,`float32`,a),M=g.snapDistances??i(e,`${n}-distances`,`float32`,a),N=y(p(this.spatialContext)),P=`
fn readNode(node: u32) -> vec2<f32> {
  return vec2<f32>(nodePositions[nodePositionsOffset + node * 2u], nodePositions[nodePositionsOffset + node * 2u + 1u]);
}`,F=`${P}
${N}
// Fraction of the closest point along a -> b; 0 for a degenerate edge.
fn getFraction(point: vec2<f32>, start: vec2<f32>, end: vec2<f32>) -> f32 {
  // Preserve endpoint identity before projection can lower division to a rounded reciprocal.
  if (all(point == start)) { return 0.0; }
  if (all(point == end)) { return 1.0; }
  return networkSegmentFraction(point, start, end);
}
fn getDistance(point: vec2<f32>, start: vec2<f32>, end: vec2<f32>, fraction: f32) -> f32 {
  return networkSegmentDistance(point, start, end, fraction);
}`,I=[{name:`points`,view:r.positions,type:`f32`,access:`read`},{name:`nodePositions`,view:h,type:`f32`,access:`read`},{name:`edgeSources`,view:A,type:`u32`,access:`read`},{name:`edgeTargets`,view:d,type:`u32`,access:`read`}],L=[{name:`snappedEdges`,view:g.snappedEdges,type:`u32`,access:`read_write`},{name:`fractions`,view:j,type:`f32`,access:`read_write`},{name:`distances`,view:M,type:`f32`,access:`read_write`}],R=`if (bestEdge == NONE) {
    snappedEdges[snappedEdgesOffset + index] = NONE;
    fractions[fractionsOffset + index] = -1.0;
    distances[distancesOffset + index] = -1.0;
    return;
  }
  snappedEdges[snappedEdgesOffset + index] = bestEdge;
  fractions[fractionsOffset + index] = bestFraction;
  distances[distancesOffset + index] = bestDistance;`;if(r.candidateCapacity!==void 0&&r.maximumSnapDistance){let t=i(e,`${n}-segment-starts`,`float32x2`,l),o=i(e,`${n}-segment-ends`,`float32x2`,l),s=i(e,`${n}-join-rows`,`uint32`,a);l>0&&T.push(m(e,{id:`${n}-segments`,operation:C,variant:`segments`,bindings:[{name:`nodePositions`,view:h,type:`f32`,access:`read`},{name:`edgeSources`,view:A,type:`u32`,access:`read`},{name:`edgeTargets`,view:d,type:`u32`,access:`read`},{name:`segmentStarts`,view:t,type:`f32`,access:`read_write`},{name:`segmentEnds`,view:o,type:`f32`,access:`read_write`}],invocationCount:l,declarations:`${E}
fn readNode(node: u32) -> vec2<f32> {
  return vec2<f32>(nodePositions[nodePositionsOffset + node * 2u], nodePositions[nodePositionsOffset + node * 2u + 1u]);
}`,body:`let sourceNode = edgeSources[edgeSourcesOffset + index];
  let targetNode = edgeTargets[edgeTargetsOffset + index];
  // WGSL const evaluation rejects an infinite value, so the lon/lat sentinel is built from runtime
  // bits (a var), never from a literal bitcast.
  var infinityBits = 0x7f800000u;
  var start = vec2<f32>(${this.spatialContext.coordinateSpace===`longitude-latitude`?`bitcast<f32>(infinityBits)`:`1.0e30`});
  var end = start;
  if (sourceNode < NODE_COUNT && targetNode < NODE_COUNT) {
    start = readNode(sourceNode);
    end = readNode(targetNode);
  }
  segmentStarts[segmentStartsOffset + index * 2u] = start.x;
  segmentStarts[segmentStartsOffset + index * 2u + 1u] = start.y;
  segmentEnds[segmentEndsOffset + index * 2u] = end.x;
  segmentEnds[segmentEndsOffset + index * 2u + 1u] = end.y;`})),T.push(...new v({id:`${n}-join`,spatialContext:this.spatialContext,queries:{kind:`points`,positions:r.positions},features:{kind:`segments`,starts:t,ends:o},radius:r.maximumSnapDistance,candidateCapacity:r.candidateCapacity,spatialSort:r.spatialSort,output:{nearestFeatureIds:s,status:{overflow:g.status.overflow}}}).getCommandNodes(e)),T.push(m(e,{id:`${n}-project`,operation:C,variant:`project`,bindings:[...I,{name:`joinRows`,view:s,type:`u32`,access:`read`},...L],invocationCount:a,declarations:`${E}
${F}`,body:`let point = vec2<f32>(points[pointsOffset + index * 2u], points[pointsOffset + index * 2u + 1u]);
  var bestEdge = joinRows[joinRowsOffset + index];
  var bestFraction = 0.0;
  var bestDistance = 0.0;
  if (bestEdge < EDGE_COUNT) {
    let sourceNode = edgeSources[edgeSourcesOffset + bestEdge];
    let targetNode = edgeTargets[edgeTargetsOffset + bestEdge];
    let start = readNode(sourceNode);
    let end = readNode(targetNode);
    bestFraction = getFraction(point, start, end);
    bestDistance = getDistance(point, start, end, bestFraction);
  } else {
    bestEdge = NONE;
  }
  ${R}`}))}else{let t=[...I,...L];r.maximumSnapDistance&&t.push({name:`maximumSnapDistance`,view:r.maximumSnapDistance,type:`f32`,access:`read`}),T.push(m(e,{id:`${n}-scan`,operation:C,variant:`scan`,bindings:t,invocationCount:a,declarations:`${E}
${F}`,body:`let point = vec2<f32>(points[pointsOffset + index * 2u], points[pointsOffset + index * 2u + 1u]);
  ${r.maximumSnapDistance?`let limit = maximumSnapDistance[maximumSnapDistanceOffset];`:``}
  var bestEdge = NONE;
  var bestFraction = 0.0;
  var bestDistance = 0.0;
  for (var edge = 0u; edge < EDGE_COUNT; edge++) {
    let sourceNode = edgeSources[edgeSourcesOffset + edge];
    let targetNode = edgeTargets[edgeTargetsOffset + edge];
    if (sourceNode >= NODE_COUNT || targetNode >= NODE_COUNT) {
      continue;
    }
    let start = readNode(sourceNode);
    let end = readNode(targetNode);
    let fraction = getFraction(point, start, end);
    let distance = getDistance(point, start, end, fraction);
    // Strict less keeps the smallest edge row on ties; NaN never passes.
    if (${r.maximumSnapDistance?`distance <= limit`:`distance >= 0.0`} && (bestEdge == NONE || distance < bestDistance)) {
      bestEdge = edge;
      bestFraction = fraction;
      bestDistance = distance;
    }
  }
  ${R}`}))}let z=!!(g.sourceCosts||g.targetCosts||g.startNodes),B=g.sourceCosts??(z?i(e,`${n}-source-costs`,`float32`,a):null),V=g.targetCosts??(z?i(e,`${n}-target-costs`,`float32`,a):null);if(B&&V){let t=[{name:`snappedEdges`,view:g.snappedEdges,type:`u32`,access:`read`},{name:`fractions`,view:j,type:`f32`,access:`read`},{name:`edgeSources`,view:A,type:`u32`,access:`read`},{name:`edgeTargets`,view:d,type:`u32`,access:`read`},f?{name:`edgeCosts`,view:f,type:`f32`,access:`read`}:{name:`nodePositions`,view:h,type:`f32`,access:`read`},{name:`sourceCosts`,view:B,type:`f32`,access:`read_write`},{name:`targetCosts`,view:V,type:`f32`,access:`read_write`}];T.push(m(e,{id:`${n}-costs`,operation:C,variant:`costs`,bindings:t,invocationCount:a,declarations:`${E}
${f?``:`${P}\n${N}`}`,body:`let edge = snappedEdges[snappedEdgesOffset + index];
  if (edge >= EDGE_COUNT) {
    sourceCosts[sourceCostsOffset + index] = -1.0;
    targetCosts[targetCostsOffset + index] = -1.0;
    return;
  }
  let fraction = fractions[fractionsOffset + index];
  ${f?`let edgeCost = edgeCosts[edgeCostsOffset + edge];`:`let edgeCost = networkDistance(
    readNode(edgeSources[edgeSourcesOffset + edge]),
    readNode(edgeTargets[edgeTargetsOffset + edge])
  );`}
  sourceCosts[sourceCostsOffset + index] = fraction * edgeCost;
  targetCosts[targetCostsOffset + index] = (1.0 - fraction) * edgeCost;`}))}if(g.snappedPositions&&T.push(m(e,{id:`${n}-positions`,operation:C,variant:`positions`,bindings:[{name:`points`,view:r.positions,type:`f32`,access:`read`},{name:`nodePositions`,view:h,type:`f32`,access:`read`},{name:`edgeSources`,view:A,type:`u32`,access:`read`},{name:`edgeTargets`,view:d,type:`u32`,access:`read`},{name:`snappedEdges`,view:g.snappedEdges,type:`u32`,access:`read`},{name:`fractions`,view:j,type:`f32`,access:`read`},{name:`snappedPositions`,view:g.snappedPositions,type:`f32`,access:`read_write`}],invocationCount:a,declarations:`${E}
${P}
${N}`,body:`var position = vec2<f32>(points[pointsOffset + index * 2u], points[pointsOffset + index * 2u + 1u]);
  let edge = snappedEdges[snappedEdgesOffset + index];
  if (edge < EDGE_COUNT) {
    let start = readNode(edgeSources[edgeSourcesOffset + edge]);
    let end = readNode(edgeTargets[edgeTargetsOffset + edge]);
    position = networkInterpolate(start, end, fractions[fractionsOffset + index]);
  }
  snappedPositions[snappedPositionsOffset + index * 2u] = position.x;
  snappedPositions[snappedPositionsOffset + index * 2u + 1u] = position.y;`})),g.startNodes&&g.startCosts&&B&&V){let t=this.startDirection!==`forward`,i=this.startDirection!==`reverse`;T.push(m(e,{id:`${n}-seeds`,operation:C,variant:`seeds-${this.startDirection}`,bindings:[...r.intersectionAware?[{name:`fractions`,view:j,type:`f32`,access:`read`}]:[],{name:`snappedEdges`,view:g.snappedEdges,type:`u32`,access:`read`},{name:`edgeSources`,view:A,type:`u32`,access:`read`},{name:`edgeTargets`,view:d,type:`u32`,access:`read`},{name:`sourceCosts`,view:B,type:`f32`,access:`read`},{name:`targetCosts`,view:V,type:`f32`,access:`read`},{name:`seedNodes`,view:g.startNodes,type:`u32`,access:`read_write`},{name:`seedCosts`,view:g.startCosts,type:`f32`,access:`read_write`}],invocationCount:a,declarations:E,body:`let edge = snappedEdges[snappedEdgesOffset + index];
  let isSnapped = edge < EDGE_COUNT;
  ${r.intersectionAware?`let fraction = fractions[fractionsOffset + index];`:``}
  let sourceCoincident = ${r.intersectionAware?`fraction == 0.0`:`false`};
  let targetCoincident = ${r.intersectionAware?`fraction == 1.0`:`false`};
  let useSource = isSnapped && (${t} || sourceCoincident);
  let useTarget = isSnapped && (${i} || targetCoincident);
  let sourceNode = select(0u, edgeSources[edgeSourcesOffset + min(edge, EDGE_COUNT - 1u)], isSnapped);
  let targetNode = select(0u, edgeTargets[edgeTargetsOffset + min(edge, EDGE_COUNT - 1u)], isSnapped);
  seedNodes[seedNodesOffset + index * 2u] = select(NONE, sourceNode, useSource);
  seedCosts[seedCostsOffset + index * 2u] = select(-1.0, select(sourceCosts[sourceCostsOffset + index], 0.0, sourceCoincident), useSource);
  seedNodes[seedNodesOffset + index * 2u + 1u] = select(NONE, targetNode, useTarget);
  seedCosts[seedCostsOffset + index * 2u + 1u] = select(-1.0, select(targetCosts[targetCostsOffset + index], 0.0, targetCoincident), useTarget);`}))}return T}};function D(e){return[e.positions,e.topology.offsets,e.topology.neighbors,e.topology.nodePositions,e.output.sourceCosts||e.output.targetCosts||e.output.startCosts?e.topology.weights:void 0,e.maximumSnapDistance]}function O(e){let{output:t}=e;return[t.snappedEdges,t.snapFractions,t.snapDistances,t.sourceCosts,t.targetCosts,t.snappedPositions,t.startNodes,t.startCosts,t.status?.overflow]}function k(e){let t=a(e,[`id`,`positions`,`spatialContext`,`topology`,`maximumSnapDistance`,`candidateCapacity`,`maximumUnindexedWork`,`spatialSort`,`startDirection`,`intersectionAware`,`output`]),n=a(t.output,[`snappedEdges`,`snapFractions`,`snapDistances`,`snappedPositions`,`sourceCosts`,`targetCosts`,`startNodes`,`startCosts`,`status`]);return Object.freeze({...t,spatialContext:t.spatialContext&&r(t.spatialContext),topology:a(t.topology,[`offsets`,`neighbors`,`weights`,`nodePositions`]),output:Object.freeze({...n,status:n.status&&a(n.status,[`overflow`])})})}export{x as n,E as t};