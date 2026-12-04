import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./prepared-recipe-BY5SIX0j.js";import{d as n,l as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-sort-DJW-ayr2.js";import{g as s,h as c,j as l,u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as ee}from"./binary-search-wgsl-KqEjkes6.js";import{a as te}from"./sorted-segment-sums-CXGMYNg_.js";import{t as ne}from"./gpu-group-statistics-Dv3VaXRj.js";import{n as re,t as ie}from"./gpu-network-snapping-C7ofsOav.js";import{t as ae}from"./gpu-network-service-areas-zxpvuoYd.js";import{t as oe}from"./recipe-builder-1vyvzFhJ.js";import{t as se}from"./gpu-network-isochrones-BKDr4h5K.js";import{n as ce}from"./network-topology-D81-sX4w.js";import{b as le,v as ue}from"./spatial-context-DmS4L1rK.js";import{t as de}from"./gpu-point-in-polygon-join-NiSydjPG.js";import{s as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as fe,l as p,p as pe,r as m,u as me}from"./recipe-utils-DY_eMIKQ.js";var h=`GPUDriveTimeCatchmentRecipe`,g=[`count`,`overflow`,`requiredCount`],_=[...g,`openSegmentCount`,`touchingSegmentCount`,`candidateOverflow`,`complete`,`polygonCount`],he=Object.freeze({coordinateSpaces:Object.freeze([`planar`,`longitude-latitude`]),metrics:Object.freeze([`none`,`native`,`great-circle`]),measure:`distance`}),v=4294967295;function ge(e){let t=[],n=e?.raster,r=n?.output?.status;r?.count&&r.overflow&&t.push({stage:`isochrone-bands`,status:{count:r.count,overflow:r.overflow,requiredCount:r.requiredCount}}),r?.edgeCount&&r.edgeOverflow&&t.push({stage:`isochrone-band-edges`,status:{count:r.edgeCount,overflow:r.edgeOverflow,requiredCount:r.edgeRequiredCount}});let i=n?.rings?.output;i&&t.push({stage:`isochrone-band-rings`,status:{count:i.status.count,overflow:i.status.overflow,candidateOverflow:i.status.edgeOverflow,complete:i.status.complete,requiredCount:i.status.requiredCount}});let a=e?.cellOutline;a?.table&&t.push({stage:`isochrone-cells`,status:{count:a.table.status.count,overflow:a.table.status.overflow,candidateOverflow:a.table.status.candidateOverflow,requiredCount:a.table.status.requiredCount}}),a&&t.push({stage:`isochrone-outline`,status:{count:a.output.status.count,overflow:a.output.status.overflow,candidateOverflow:a.output.status.candidateOverflow,requiredCount:a.output.status.requiredCount}});let o=a?.rings?.output;return o&&t.push({stage:`isochrone-rings`,status:{count:o.status.count,overflow:o.status.overflow,candidateOverflow:o.status.candidateOverflow,complete:o.status.complete,requiredCount:o.status.requiredCount}}),t}function _e(e,t){let{graph:r}=e,{id:i,snappedEdges:a,edgeSources:o,topology:s,nodeCount:c}=t,l=n(r,`${i}-nodes`,`uint32x2`,a.length),u=n(r,`${i}-costs`,`float32x2`,a.length),d=n(r,`${i}-keys`,`uint32`,a.length);return e.addAdapter(()=>r.add(f(r,{id:`${i}-kernel`,operation:`GPURecipeDriveTimeCatchment`,variant:`snapped-roads`,bindings:[{name:`snappedEdges`,view:a,type:`u32`,access:`read`},{name:`edgeSources`,view:o,type:`u32`,access:`read`},{name:`offsets`,view:s.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:s.neighbors,type:`u32`,access:`read`},{name:`weights`,view:s.weights,type:`f32`,access:`read`},{name:`roads`,view:l,type:`u32`,access:`read_write`},{name:`roadCosts`,view:u,type:`f32`,access:`read_write`},{name:`roadKeys`,view:d,type:`u32`,access:`read_write`}],invocationCount:a.length,declarations:`const NODE_COUNT: u32 = ${c}u;
const EDGE_COUNT: u32 = ${s.neighbors.length}u;
const NONE: u32 = 0xffffffffu;
const IMPASSABLE: f32 = 3.0e38;
fn getRoadCost(fromNode: u32, toNode: u32) -> f32 {
  var roadCost = -1.0;
  let end = min(offsets[offsetsOffset + fromNode + 1u], EDGE_COUNT);
  for (var edge = offsets[offsetsOffset + fromNode]; edge < end; edge++) {
    let weight = weights[weightsOffset + edge];
    if (neighbors[neighborsOffset + edge] == toNode && weight >= 0.0 && weight < IMPASSABLE && (roadCost < 0.0 || weight < roadCost)) {
      roadCost = weight;
    }
  }
  return roadCost;
}
// Smallest edge row from the first node to the second, passable or not, or the edge capacity.
fn getFirstRoadEdge(fromNode: u32, toNode: u32) -> u32 {
  let end = min(offsets[offsetsOffset + fromNode + 1u], EDGE_COUNT);
  for (var edge = offsets[offsetsOffset + fromNode]; edge < end; edge++) {
    if (neighbors[neighborsOffset + edge] == toNode) {
      return edge;
    }
  }
  return EDGE_COUNT;
}`,body:`let edge = snappedEdges[snappedEdgesOffset + index];
  var sourceNode = NONE;
  var targetNode = NONE;
  if (edge < EDGE_COUNT) {
    sourceNode = edgeSources[edgeSourcesOffset + edge];
    targetNode = neighbors[neighborsOffset + edge];
  }
  var forwardCost = -1.0;
  var reverseCost = -1.0;
  var roadKey = EDGE_COUNT;
  if (sourceNode < NODE_COUNT && targetNode < NODE_COUNT) {
    forwardCost = getRoadCost(sourceNode, targetNode);
    reverseCost = getRoadCost(targetNode, sourceNode);
    roadKey = min(getFirstRoadEdge(sourceNode, targetNode), getFirstRoadEdge(targetNode, sourceNode));
  } else {
    sourceNode = NONE;
    targetNode = NONE;
  }
  roads[roadsOffset + 2u * index] = sourceNode;
  roads[roadsOffset + 2u * index + 1u] = targetNode;
  roadCosts[roadCostsOffset + 2u * index] = forwardCost;
  roadCosts[roadCostsOffset + 2u * index + 1u] = reverseCost;
  roadKeys[roadKeysOffset + index] = roadKey;`}))),{nodes:l,costs:u,keys:d}}function y(e,n){return t(e,n,b,`declared`)}function b(t,s){let c=s.id??`drive-time-catchment`,u={id:c,contributor:h},v=fe(c,s)??{},y=s.output?.bands??{};for(let[t,n]of[[`counts`,`rowCount`],[`sumValues`,`sum`],[`means`,`mean`]])e(u,!(t in y),`output.bands.${t} was renamed to output.bands.${n}`);let b=a(u,y.status??{},[`count`,`overflow`,`requiredCount`],`output.bands.status`),ye=a(u,s.output?.status??{},[`serviceAreaConverged`]),x=a(u,s.output?.isochroneDemand?.status??{},[`overflow`,`uncertainCount`,`candidateOverflow`],`output.isochroneDemand.status`),S=a(u,s.output?.snapping?.status??{},[`facilitiesOverflow`,`demandOverflow`],`output.snapping.status`);for(let[t,n,r,i]of[[`output.isochroneDemand.status.candidateOverflow`,x.candidateOverflow,!!s.isochrones?.joinDemand,`isochrones.joinDemand`],[`output.isochroneDemand.pointFeatureIds`,v.isochroneDemand?.pointFeatureIds,!!s.isochrones?.joinDemand,`isochrones.joinDemand`],[`output.isochroneDemand.status.overflow`,x.overflow,!!s.isochrones?.joinDemand,`isochrones.joinDemand`],[`output.isochroneDemand.status.uncertainCount`,x.uncertainCount,!!s.isochrones?.joinDemand,`isochrones.joinDemand`],[`output.bands.sum`,y.sum,s.demandValues!==void 0,`demandValues`],[`output.bands.mean`,y.mean,s.demandValues!==void 0,`demandValues`],[`output.snapping.status.facilitiesOverflow`,S.facilitiesOverflow,s.candidateCapacity!==void 0,`candidateCapacity`],[`output.snapping.status.demandOverflow`,S.demandOverflow,s.candidateCapacity!==void 0,`candidateCapacity`]])e(u,n===void 0||r,`${t} requires ${i}; received a destination with the stage disabled`);let C=s.isochrones?.raster&&i(s.isochrones.raster,[`width`,`height`,`mode`,`maximumBufferPixels`,`maximumSamplesPerEdge`,`unreachedCost`,`sourcePaths`,`output`,`rings`]),w=s.isochrones?.cellOutline;for(let[e,t,n]of[[`isochrones.raster.output.status`,C?.output.status,[...g,`vertexCount`,`edgeCount`,`edgeOverflow`,`edgeRequiredCount`]],[`isochrones.raster.rings.output.status`,C?.rings?.output.status,[..._,`edgeCount`,`edgeOverflow`]],[`isochrones.cellOutline.table.status`,w?.table?.status,[...g,`candidateOverflow`,`sumOverflow`]],[`isochrones.cellOutline.output.status`,w?.output.status,[...g,`candidateOverflow`]],[`isochrones.cellOutline.rings.output.status`,s.isochrones?.joinDemand?void 0:w?.rings?.output.status,_]])t&&r(u,t,n,e);C&&(e(u,(C.mode??`min`)===`min`,`isochrones.raster.mode accepts only min to include direct travel from snapped facilities; received ${String(C.mode)}`),e(u,!C.sourcePaths,`isochrones.raster.sourcePaths is owned by the drive-time facility adapter`));let T=le(c,s.spatialContext,he);e(c,!s.isochrones?.raster||T.coordinateSpace===`planar`,`isochrones.raster needs planar positions; received ${T.coordinateSpace}; project to a planar frame first`);let E=new oe(t),{topology:D}=s,O=s.scratch??{},k=x.candidateOverflow;if(k){let t=`output.isochroneDemand.status.candidateOverflow`;e(c,!!s.isochrones?.joinDemand,`${t} requires isochrones.joinDemand; received no join`),l(k,[`uint32`],u,t),e(c,k.length===1,`${t} must contain exactly one row; received ${k.length}`)}let{nodeCount:A}=ce(c,D,{weights:!0,nodePositions:!0}),j=s.facilities.length,M=s.demand.length,N=s.costBreaks.length;m(h,N>=1,`costBreaks must not be empty`);let P=[D.offsets,D.neighbors,D.weights,D.nodePositions,s.facilities,s.demand,s.demandValues,s.maximumSnapDistance,s.costBreaks,s.costLimit,s.isochrones?.costBreaks,s.isochrones?.parameters],be=[v.assignments,v.nodeCosts,ye.serviceAreaConverged,v.demandTimes,v.demandBands,y.keys,y.rowCount,b.count,b.overflow,b.requiredCount,s.demandValues?y.sum:void 0,s.demandValues?y.mean:void 0,s.isochrones?.joinDemand?v.isochroneDemand?.pointFeatureIds:void 0,s.isochrones?.joinDemand?x.overflow:void 0,s.isochrones?.joinDemand?x.uncertainCount:void 0,s.isochrones?.joinDemand?x.candidateOverflow:void 0,s.candidateCapacity?S.facilitiesOverflow:void 0,s.candidateCapacity?S.demandOverflow:void 0,O.startNodes,O.startCosts,O.facilityEdges,O.demandEdges,O.demandSourceCosts,O.demandTargetCosts,s.demandValues?O.bandSumWords:void 0];pe(t,c,P,be);let xe=D.neighbors.length,F=n(t,`${c}-edge-sources`,`uint32`,Math.max(xe,1));for(let e of re(t,{id:`${c}-edge-sources-kernel`,operation:`GPURecipeDriveTimeCatchment`,offsets:D.offsets,edgeSources:F,nodeCount:A}))E.addAdapter(()=>t.add(e));let Se=T.coordinateSpace===`longitude-latitude`?{coordinateSpace:`longitude-latitude`,metric:`great-circle`,sphereRadius:ue(T),...T.units?{units:T.units}:{}}:T,I=s.candidateCapacity===void 0?void 0:{status:{facilitiesOverflow:p(t,`${c}-snap-facilities-overflow`,`uint32`,1,S.facilitiesOverflow),demandOverflow:p(t,`${c}-snap-demand-overflow`,`uint32`,1,S.demandOverflow)}},L=p(t,`${c}-start-nodes`,`uint32`,2*j,O.startNodes),R=p(t,`${c}-start-costs`,`float32`,2*j,O.startCosts),Ce=p(t,`${c}-facility-edges`,`uint32`,j,O.facilityEdges),z=n(t,`${c}-facility-fractions`,`float32`,j);E.add(new ie({id:`${c}-snap-facilities`,spatialContext:Se,positions:s.facilities,topology:D,maximumSnapDistance:s.maximumSnapDistance,candidateCapacity:s.candidateCapacity,maximumUnindexedWork:2**53-1,output:{status:{overflow:I?.status.facilitiesOverflow},snappedEdges:Ce,snapFractions:z}}));let B=_e(E,{id:`${c}-facility-roads`,snappedEdges:Ce,edgeSources:F,topology:D,nodeCount:A});E.addAdapter(()=>t.add(f(t,{id:`${c}-facility-starts-kernel`,operation:`GPURecipeDriveTimeCatchment`,variant:`facility-starts`,bindings:[{name:`roads`,view:B.nodes,type:`u32`,access:`read`},{name:`roadCosts`,view:B.costs,type:`f32`,access:`read`},{name:`fractions`,view:z,type:`f32`,access:`read`},{name:`startNodes`,view:L,type:`u32`,access:`read_write`},{name:`startCosts`,view:R,type:`f32`,access:`read_write`}],invocationCount:j,declarations:`const NONE: u32 = 0xffffffffu;`,body:`let fraction = fractions[fractionsOffset + index];
  let forwardCost = roadCosts[roadCostsOffset + 2u * index];
  let reverseCost = roadCosts[roadCostsOffset + 2u * index + 1u];
  let useSource = reverseCost >= 0.0 || fraction == 0.0;
  let useTarget = forwardCost >= 0.0 || fraction == 1.0;
  startNodes[startNodesOffset + 2u * index] = select(NONE, roads[roadsOffset + 2u * index], useSource);
  startCosts[startCostsOffset + 2u * index] = select(-1.0, fraction * max(reverseCost, 0.0), useSource);
  startNodes[startNodesOffset + 2u * index + 1u] = select(NONE, roads[roadsOffset + 2u * index + 1u], useTarget);
  startCosts[startCostsOffset + 2u * index + 1u] = select(-1.0, (1.0 - fraction) * max(forwardCost, 0.0), useTarget);`})));let we=n(t,`${c}-facility-oriented-fractions`,`uint32`,j),Te=n(t,`${c}-sorted-facility-keys`,`uint32`,j),Ee=n(t,`${c}-sorted-facility-fractions`,`uint32`,j);E.addAdapter(()=>t.add([f(t,{id:`${c}-facility-oriented-fractions-kernel`,operation:`GPURecipeDriveTimeCatchment`,variant:`facility-oriented-fractions`,bindings:[{name:`roads`,view:B.nodes,type:`u32`,access:`read`},{name:`fractions`,view:z,type:`f32`,access:`read`},{name:`oriented`,view:we,type:`u32`,access:`read_write`}],invocationCount:j,body:`let isReversed = roads[roadsOffset + 2u * index] > roads[roadsOffset + 2u * index + 1u];
  let fractionBits = bitcast<u32>(fractions[fractionsOffset + index]) & 0x7fffffffu;
  oriented[orientedOffset + index] = fractionBits | select(0u, 0x80000000u, isReversed);`}),...new o({id:`${c}-facility-road-sort`,keys:B.keys,values:we,outputKeys:Te,outputValues:Ee,keyBits:te(xe)}).getCommandNodes(t)]));let V=p(t,`${c}-assignments`,`uint32`,A,v.assignments),H=p(t,`${c}-node-costs`,`float32`,A,v.nodeCosts),U=p(t,`${c}-service-area-converged`,`uint32`,1,ye.serviceAreaConverged);E.add(new ae({id:`${c}-service-areas`,topology:D,facilities:L,facilityCosts:R,costLimit:s.costLimit,maximumIterations:s.maximumIterations,output:{assignments:V,costs:H,status:{converged:U}}}));let W=s.isochrones,G=[],K=W?.cellOutline;if(W){m(h,!!(W.raster||W.cellOutline),`isochrones needs raster or cellOutline`),m(h,!W.joinDemand||!!W.cellOutline?.rings?.output.polygons,`isochrones.joinDemand needs cellOutline.rings.output.polygons`);let e=C;if(e){let r=n(t,`${c}-source-path-positions`,`float32x2`,3*j),i=n(t,`${c}-source-path-costs`,`float32`,3*j),a=n(t,`${c}-source-path-assignments`,`uint32`,3*j),o=n(t,`${c}-source-path-offsets`,`uint32`,3*j+1),s=n(t,`${c}-source-path-neighbors`,`uint32`,2*j),l=n(t,`${c}-source-path-weights`,`float32`,2*j);E.addAdapter(()=>t.add(f(t,{id:`${c}-source-path-geometry`,operation:`GPURecipeDriveTimeCatchment`,invocationCount:j,bindings:[{name:`roads`,view:B.nodes,type:`u32`,access:`read`},{name:`fractions`,view:z,type:`f32`,access:`read`},{name:`positions`,view:D.nodePositions,type:`f32`,access:`read`},{name:`startNodes`,view:L,type:`u32`,access:`read`},{name:`pathPositions`,view:r,type:`f32`,access:`read_write`},{name:`pathCosts`,view:i,type:`f32`,access:`read_write`},{name:`pathAssignments`,view:a,type:`u32`,access:`read_write`}],declarations:`const NODE_COUNT: u32 = ${A}u;`,body:`let sourceNode = roads[roadsOffset + 2u * index];
  let targetNode = roads[roadsOffset + 2u * index + 1u];
  let valid = sourceNode < NODE_COUNT && targetNode < NODE_COUNT;
  var startPoint = vec2f(0.0);
  var endPoint = vec2f(0.0);
  if (valid) {
    startPoint = vec2f(positions[positionsOffset + 2u * sourceNode], positions[positionsOffset + 2u * sourceNode + 1u]);
    endPoint = vec2f(positions[positionsOffset + 2u * targetNode], positions[positionsOffset + 2u * targetNode + 1u]);
  }
  let point = mix(startPoint, endPoint, vec2f(fractions[fractionsOffset + index]));
  let offset = pathPositionsOffset + 6u * index;
  pathPositions[offset] = point.x;
  pathPositions[offset + 1u] = point.y;
  pathPositions[offset + 2u] = startPoint.x;
  pathPositions[offset + 3u] = startPoint.y;
  pathPositions[offset + 4u] = endPoint.x;
  pathPositions[offset + 5u] = endPoint.y;
  // A runtime bitcast preserves infinity without an invalid WGSL constant expression.
  var infinityBits = 0x7f800000u;
  let infinity = bitcast<f32>(infinityBits);
  pathCosts[pathCostsOffset + 3u * index] = select(infinity, 0.0, valid);
  pathCosts[pathCostsOffset + 3u * index + 1u] = infinity;
  pathCosts[pathCostsOffset + 3u * index + 2u] = infinity;
  let assignment = select(2u * index + 1u, 2u * index, startNodes[startNodesOffset + 2u * index] != 0xffffffffu);
  pathAssignments[pathAssignmentsOffset + 3u * index] = assignment;
  pathAssignments[pathAssignmentsOffset + 3u * index + 1u] = assignment;
  pathAssignments[pathAssignmentsOffset + 3u * index + 2u] = assignment;`}))),E.addAdapter(()=>t.add(f(t,{id:`${c}-source-path-topology`,operation:`GPURecipeDriveTimeCatchment`,invocationCount:j,bindings:[{name:`roadCosts`,view:B.costs,type:`f32`,access:`read`},{name:`fractions`,view:z,type:`f32`,access:`read`},{name:`offsets`,view:o,type:`u32`,access:`read_write`},{name:`neighbors`,view:s,type:`u32`,access:`read_write`},{name:`weights`,view:l,type:`f32`,access:`read_write`}],declarations:`const FACILITY_COUNT: u32 = ${j}u;`,body:`let fraction = fractions[fractionsOffset + index];
  let forwardCost = roadCosts[roadCostsOffset + 2u * index];
  let reverseCost = roadCosts[roadCostsOffset + 2u * index + 1u];
  offsets[offsetsOffset + 3u * index] = 2u * index;
  offsets[offsetsOffset + 3u * index + 1u] = 2u * index + 2u;
  offsets[offsetsOffset + 3u * index + 2u] = 2u * index + 2u;
  if (index + 1u == FACILITY_COUNT) { offsets[offsetsOffset + 3u * FACILITY_COUNT] = 2u * FACILITY_COUNT; }
  neighbors[neighborsOffset + 2u * index] = 3u * index + 1u;
  neighbors[neighborsOffset + 2u * index + 1u] = 3u * index + 2u;
  weights[weightsOffset + 2u * index] = select(-1.0, fraction * max(reverseCost, 0.0), reverseCost >= 0.0 || fraction == 0.0);
  weights[weightsOffset + 2u * index + 1u] = select(-1.0, (1.0 - fraction) * max(forwardCost, 0.0), forwardCost >= 0.0 || fraction == 1.0);`}))),e={...e,sourcePaths:{topology:{offsets:o,neighbors:s,weights:l,nodePositions:r},costs:i,assignments:a}}}let r=W.cellOutline;if(W.joinDemand&&r?.rings){r=i(r,[`family`,`resolution`,`table`,`tableCapacity`,`byFacility`,`cellFacilities`,`output`,`rings`]);let e=i(r.rings,[`vertexTolerance`,`normalizeWinding`,`output`]),o=i(e.output,[`ringOffsets`,`positions`,`ringAreas`,`ringIsHole`,`ringShells`,`ringGroups`,`segmentRings`,`segmentVertices`,`segmentFlags`,`polygons`,`status`]),s=a(u,o.status,_,`isochrones.cellOutline.rings.output.status`);r={...r,rings:{...e,output:{...o,status:{...s,candidateOverflow:s.candidateOverflow??n(t,`${c}-join-ring-candidate-loss`,`uint32`,1),complete:s.complete??n(t,`${c}-join-ring-complete`,`uint32`,1)}}}}}let o=new se({id:`${c}-isochrones`,spatialContext:s.spatialContext,topology:D,costs:H,assignments:V,costBreaks:W.costBreaks,parameters:W.parameters,raster:e,cellOutline:r}),l=o.props;K=l.cellOutline;let ee=ve({raster:{output:l.raster?.output,rings:l.raster?.rings?.output},cellOutline:{table:l.cellOutline?.table,cellFacilities:l.cellOutline?.byFacility?l.cellOutline.cellFacilities:void 0,output:l.cellOutline?.output,rings:l.cellOutline?.rings?.output}});d(c,ee,[...P,...be]),G=ge(l),E.add(o)}let q,J=K?.rings?.output.polygons;if(W?.joinDemand&&J){let e=W.joinDemand,n=v.isochroneDemand??{};q={pointFeatureIds:p(t,`${c}-isochrone-demand`,`uint32`,M,n.pointFeatureIds),status:{candidateOverflow:p(t,`${c}-isochrone-join-source-loss`,`uint32`,1,x.candidateOverflow),overflow:p(t,`${c}-isochrone-join-overflow`,`uint32`,1,x.overflow),uncertainCount:p(t,`${c}-isochrone-join-uncertain`,`uint32`,1,x.uncertainCount)}},E.add(new de({id:`${c}-isochrone-join`,points:{kind:`points`,positions:s.demand},polygons:{kind:`polygons`,positions:J.positions,featureOffsets:J.featureOffsets,polygonOffsets:J.polygonOffsets,ringOffsets:J.ringOffsets},candidateCapacity:e.candidateCapacity,output:{pointFeatureIds:q.pointFeatureIds,status:{overflow:q.status.overflow,uncertainCount:q.status.uncertainCount}}}));let r=K.rings.output.status;E.addGlue(`isochrone-join-source-loss`,f(t,{id:`${c}-isochrone-join-source-loss`,operation:`GPURecipeDriveTimeCatchment`,variant:`join-source-loss`,invocationCount:1,bindings:[{name:`candidate`,view:r.candidateOverflow,type:`u32`,access:`read`},{name:`complete`,view:r.complete,type:`u32`,access:`read`},{name:`loss`,view:q.status.candidateOverflow,type:`u32`,access:`read_write`}],body:`loss[lossOffset] = select(0u, 1u, candidate[candidateOffset] != 0u || complete[completeOffset] == 0u);`})),E.addGlue(`isochrone-join-suppress-incomplete`,f(t,{id:`${c}-isochrone-join-suppress-incomplete`,operation:`GPURecipeDriveTimeCatchment`,variant:`join-suppress-incomplete`,invocationCount:M,bindings:[{name:`loss`,view:q.status.candidateOverflow,type:`u32`,access:`read`},{name:`matches`,view:q.pointFeatureIds,type:`u32`,access:`read_write`}],body:`if (loss[lossOffset] != 0u) { matches[matchesOffset + index] = 0xffffffffu; }`}))}let De=p(t,`${c}-demand-edges`,`uint32`,M,O.demandEdges),Oe=n(t,`${c}-demand-fractions`,`float32`,M);E.add(new ie({id:`${c}-snap-demand`,spatialContext:Se,positions:s.demand,topology:D,maximumSnapDistance:s.maximumSnapDistance,candidateCapacity:s.candidateCapacity,maximumUnindexedWork:2**53-1,output:{status:{overflow:I?.status.demandOverflow},snappedEdges:De,snapFractions:Oe,sourceCosts:O.demandSourceCosts,targetCosts:O.demandTargetCosts}}));let Y=me(t,`${c}-demand-times`,`float32`,M,v.demandTimes),X=_e(E,{id:`${c}-demand-roads`,snappedEdges:De,edgeSources:F,topology:D,nodeCount:A});E.addAdapter(()=>t.add(f(t,{id:`${c}-demand-times-kernel`,operation:`GPURecipeDriveTimeCatchment`,variant:`demand-time`,bindings:[{name:`roads`,view:X.nodes,type:`u32`,access:`read`},{name:`roadCosts`,view:X.costs,type:`f32`,access:`read`},{name:`roadKeys`,view:X.keys,type:`u32`,access:`read`},{name:`fractions`,view:Oe,type:`f32`,access:`read`},{name:`nodeCosts`,view:H,type:`f32`,access:`read`},{name:`sortedFacilityKeys`,view:Te,type:`u32`,access:`read`},{name:`sortedFacilityFractions`,view:Ee,type:`u32`,access:`read`},{name:`times`,view:Y,type:`f32`,access:`read_write`}],invocationCount:M,declarations:`const NODE_COUNT: u32 = ${A}u;
const FACILITY_COUNT: u32 = ${j}u;
const UNREACHED: f32 = 3.0e38;
${ee(`sortedFacilityKeys`)}`,body:`let sourceNode = roads[roadsOffset + 2u * index];
  let targetNode = roads[roadsOffset + 2u * index + 1u];
  var best = UNREACHED;
  if (sourceNode < NODE_COUNT && targetNode < NODE_COUNT) {
    let fraction = fractions[fractionsOffset + index];
    let forwardCost = roadCosts[roadCostsOffset + 2u * index];
    let reverseCost = roadCosts[roadCostsOffset + 2u * index + 1u];
    if (forwardCost >= 0.0 || fraction == 0.0) {
      let viaSource = nodeCosts[nodeCostsOffset + sourceNode] + fraction * max(forwardCost, 0.0);
      if (viaSource < best) {
        best = viaSource;
      }
    }
    if (reverseCost >= 0.0 || fraction == 1.0) {
      let viaTarget = nodeCosts[nodeCostsOffset + targetNode] + (1.0 - fraction) * max(reverseCost, 0.0);
      if (viaTarget < best) {
        best = viaTarget;
      }
    }
    // The facilities on this road are one run of the sorted keys: a bounded neighbourhood of the
    // demand point (the facilities that share its road), not a scan of every facility.
    let roadKey = roadKeys[roadKeysOffset + index];
    let isReversed = sourceNode > targetNode;
    for (
      var position = lowerBoundSortedFacilityKeys(0u, FACILITY_COUNT, roadKey);
      position < FACILITY_COUNT && sortedFacilityKeys[sortedFacilityKeysOffset + position] == roadKey;
      position++
    ) {
      // Fraction of the facility along this demand's edge, then the signed way from it.
      let facilityBits = sortedFacilityFractions[sortedFacilityFractionsOffset + position];
      let facilityFraction = bitcast<f32>(facilityBits & 0x7fffffffu);
      let sameDirection = ((facilityBits & 0x80000000u) != 0u) == isReversed;
      let ahead = fraction - select(1.0 - facilityFraction, facilityFraction, sameDirection);
      if (ahead >= 0.0 && forwardCost >= 0.0 && ahead * forwardCost < best) {
        best = ahead * forwardCost;
      }
      if (ahead <= 0.0 && reverseCost >= 0.0 && -ahead * reverseCost < best) {
        best = -ahead * reverseCost;
      }
    }
  }
  if (best < UNREACHED) {
    times[timesOffset + index] = best;
  } else {
    var infinityBits = 0x7f800000u;
    times[timesOffset + index] = bitcast<f32>(infinityBits);
  }`})));let Z=me(t,`${c}-demand-bands`,`uint32`,M,v.demandBands);E.addAdapter(()=>t.add(f(t,{id:`${c}-demand-bands-kernel`,operation:`GPURecipeDriveTimeCatchment`,variant:`band`,bindings:[{name:`times`,view:Y,type:`f32`,access:`read`},{name:`bandBreaks`,view:s.costBreaks,type:`f32`,access:`read`},{name:`bands`,view:Z,type:`u32`,access:`read_write`}],invocationCount:M,declarations:`const BAND_COUNT: u32 = ${N}u;`,body:`let time = times[timesOffset + index];
  var band = 0xffffffffu;
  if (time < 3.0e38) {
    for (var k = 0u; k < BAND_COUNT; k++) {
      if (time <= bandBreaks[bandBreaksOffset + k]) {
        band = k;
        break;
      }
    }
  }
  bands[bandsOffset + index] = band;`})));let Q=s.bandCapacity??N,$={keys:p(t,`${c}-band-keys`,`uint32`,Q,y.keys),rowCount:p(t,`${c}-band-counts`,`uint32`,Q,y.rowCount),status:{count:p(t,`${c}-band-count`,`uint32`,1,b.count),overflow:p(t,`${c}-band-overflow`,`uint32`,1,b.overflow),requiredCount:p(t,`${c}-band-required-count`,`uint32`,1,b.requiredCount)},sum:s.demandValues?p(t,`${c}-band-sums`,`float32`,Q,y.sum):void 0,mean:s.demandValues?p(t,`${c}-band-means`,`float32`,Q,y.mean):void 0};return E.add(new ne({id:`${c}-band-statistics`,keys:Z,columns:s.demandValues?[{values:s.demandValues,statistics:[`sum`,`mean`],output:{fixedPointSum:p(t,`${c}-band-sum-words`,`uint32x2`,Q,O.bandSumWords),sum:$.sum,mean:$.mean}}]:[],output:{keys:$.keys,rowCount:$.rowCount,status:$.status}})),{spatialContext:T,contributors:E.contributors,startNodes:L,startCosts:R,assignments:V,nodeCosts:H,demandTimes:Y,demandBands:Z,bands:$,isochroneRings:K?.rings?.output,isochroneDemand:q,snapping:I,outputs:{assignments:V,nodeCosts:H,status:{serviceAreaConverged:U},demandTimes:Y,demandBands:Z,bands:$,...q?{isochroneDemand:q}:{},...I?{snapping:I}:{}},intermediates:{startNodes:L,startCosts:R},status:{serviceAreaConverged:U,stages:[...I?[{stage:`snap-facilities`,status:{overflow:I.status.facilitiesOverflow}},{stage:`snap-demand`,status:{overflow:I.status.demandOverflow}}]:[],{stage:`service-areas`,status:{converged:U}},...G,{stage:`band-statistics`,status:$.status},...q?[{stage:`isochrone-demand`,status:q.status}]:[]]}}}function ve(e){return c(e)?[e]:s(e)?u(e):!e||typeof e!=`object`?[]:Object.values(e).flatMap(ve)}export{y as n,v as t};