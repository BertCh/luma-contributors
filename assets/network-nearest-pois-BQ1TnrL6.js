import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as r,n as i,r as a}from"./construction-snapshot-DoJVhTks.js";import{n as o,t as s}from"./network-topology-D81-sX4w.js";import{N as c,O as l,_ as u,j as d,v as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p,o as m,s as h}from"./network-view-utils-Byx8CXxa.js";import{l as g,t as _}from"./gpu-network-reachability-CAm06lux.js";import"./network-accessibility-lanes-quti29yi.js";import{p as v}from"./wgsl-common-BKrfDSni.js";import{n as y}from"./define-run-CmSjKmXo.js";import{M as b,N as x}from"./pointer-overlay-BrluZLp7.js";import{Ru as S}from"./entry-preview-BpX85BBF.js";var C=`
  let queryRow = batchState[batchStateOffset] + index;
  var expandedNode = 0xffffffffu;
  if (queryRow < QUERY_COUNT) {
    let node = queryNodes[queryNodesOffset + queryRow];
    if (node < NODE_COUNT) {
      expandedNode = index * NODE_COUNT + node;
      if (atomicLoad(&batchHasSeed[batchHasSeedOffset]) == 0u) {
        atomicOr(&batchHasSeed[batchHasSeedOffset], 1u);
      }
    }
  }
  seeds[seedsOffset + index] = expandedNode;`,w=`
override POI_COUNT: u32;
override NEIGHBOR_COUNT: u32;
${v}
struct PoiRank {
  cost: f32,
  poiId: u32,
  poiRow: u32,
}
fn comesBefore(candidate: PoiRank, incumbent: PoiRank) -> bool {
  return candidate.cost < incumbent.cost ||
    (candidate.cost == incumbent.cost &&
      (candidate.poiId < incumbent.poiId ||
        (candidate.poiId == incumbent.poiId && candidate.poiRow < incumbent.poiRow)));
}`,T=`
  let queryRow = batchState[batchStateOffset] + index;
  if (queryRow >= QUERY_COUNT) { return; }
  let laneBase = index * NODE_COUNT;
  var ranked: array<PoiRank, 16>;
  var rankCount = 0u;
  // contract-allow: single-invocation candidate scan bounded by MAXIMUM_POI_COUNT = 64
  for (var poiRow = 0u; poiRow < POI_COUNT; poiRow += 1u) {
    let poiId = poiIds[poiIdsOffset + poiRow];
    let node = poiNodes[poiNodesOffset + poiRow];
    if (poiId == 0xffffffffu || node >= NODE_COUNT) { continue; }
    let cost = laneCosts[laneCostsOffset + laneBase + node];
    if (!isFiniteValue(cost)) { continue; }
    let candidate = PoiRank(cost, poiId, poiRow);
    var insertAt = rankCount;
    var replaceAt = rankCount;
    // contract-allow: single-invocation rankCount bounded by MAXIMUM_NEIGHBOR_COUNT = 16
    for (var rank = 0u; rank < rankCount; rank += 1u) {
      let incumbent = ranked[rank];
      if (insertAt == rankCount && comesBefore(candidate, incumbent)) {
        insertAt = rank;
      }
      if (poiId == incumbent.poiId) {
        replaceAt = rank;
        break;
      }
    }
    // A better row of the same ID can only move that ID earlier. A distinct row may evict
    // the current worst rank. Only the populated prefix is ever read.
    if ((replaceAt < rankCount && insertAt > replaceAt) || insertAt >= NEIGHBOR_COUNT) {
      continue;
    }
    var shiftEnd = replaceAt;
    if (replaceAt == rankCount) {
      rankCount = min(rankCount + 1u, NEIGHBOR_COUNT);
      shiftEnd = rankCount - 1u;
    }
    // contract-allow: single-invocation shiftEnd bounded by MAXIMUM_NEIGHBOR_COUNT = 16
    for (var rank = shiftEnd; rank > insertAt; rank -= 1u) {
      ranked[rank] = ranked[rank - 1u];
    }
    ranked[insertAt] = candidate;
  }
  var infinityBits = 0x7f800000u;
  // contract-allow: single-invocation publication bounded by MAXIMUM_NEIGHBOR_COUNT = 16
  for (var rank = 0u; rank < NEIGHBOR_COUNT; rank += 1u) {
    var result = PoiRank(bitcast<f32>(infinityBits), 0xffffffffu, 0xffffffffu);
    if (rank < rankCount) { result = ranked[rank]; }
    let row = queryRow * NEIGHBOR_COUNT + rank;
    nearestCosts[nearestCostsOffset + row] = result.cost;
    nearestPoiIds[nearestPoiIdsOffset + row] = result.poiId;
    nearestPoiRows[nearestPoiRowsOffset + row] = result.poiRow;
    validity[validityOffset + row] = select(0u, 1u, rank < rankCount);
  }`,E=`GPUNetworkNearestPOIs`,D=64,O=16,k=2147483647,A=3,j=class{id;estimatedCommandNodeCount;props;nodeCount;neighborCount;laneCount;batchCount;maximumIterations;localIterations;constructor(t){let{topology:n,output:r,...s}=i(t,[`id`,`topology`,`queryNodes`,`poiNodes`,`poiIds`,`neighborCount`,`laneCount`,`maximumIterations`,`localIterations`,`activeIterations`,`output`]),m=s.id??`network-nearest-pois`;e(m,!!n,`topology is required`),e(m,!!r,`output is required`);let{status:_,...v}=i(r,[`poiRows`,`poiIds`,`costs`,`validity`,`status`]);e(m,!!_,`output.status is required`),this.props=Object.freeze({...s,topology:i(n,[`offsets`,`neighbors`,`weights`,`nodePositions`]),output:Object.freeze({...v,status:a(m,_,[`converged`,`iterationLimitReached`,`iterationCount`])})}),this.id=m;let y=this.props,{nodeCount:b,edgeCount:x}=o(m,y.topology,{weights:!0});l(m,`topology.neighbors rows`,x,k),this.nodeCount=b;let S={id:m,contributor:E};for(let[e,t]of[[`queryNodes`,y.queryNodes],[`poiNodes`,y.poiNodes],[`poiIds`,y.poiIds]])d(t,[`uint32`],S,e);let C=y.queryNodes.length;u(m,`queryNodes rows`,C,1,k),u(m,`poiNodes rows`,y.poiNodes.length,1,64),c(m,`poiIds`,y.poiIds,y.poiNodes.length),this.neighborCount=y.neighborCount??1,u(m,`neighborCount`,this.neighborCount,1,16);let w=C*this.neighborCount;l(m,`queryNodes rows * neighborCount`,w,k),this.laneCount=y.laneCount??Math.min(C,Math.max(1,Math.floor(1e6/b))),u(m,`laneCount`,this.laneCount,1,C),l(m,`laneCount * nodeCount`,this.laneCount*b,k),this.maximumIterations=y.maximumIterations??D,u(m,`maximumIterations`,this.maximumIterations,1,g),this.localIterations=y.localIterations??O,u(m,`localIterations`,this.localIterations,1,64),y.activeIterations!==void 0&&(d(y.activeIterations,[`uint32`],S,`activeIterations`),c(m,`activeIterations`,y.activeIterations,1));for(let[e,t,n]of[[`output.poiRows`,y.output.poiRows,`uint32`],[`output.poiIds`,y.output.poiIds,`uint32`],[`output.costs`,y.output.costs,`float32`],[`output.validity`,y.output.validity,`uint32`]])d(t,[n],S,e),c(m,e,t,w);for(let e of[`converged`,`iterationCount`,`iterationLimitReached`]){let t=y.output.status[e];d(t,[`uint32`],S,`output.status.${e}`),c(m,`output.status.${e}`,t,1)}this.batchCount=Math.ceil(C/this.laneCount),this.estimatedCommandNodeCount=2+this.batchCount*(6+this.maximumIterations),f(m,this.estimatedCommandNodeCount);let{status:T,...A}=y.output;h(m,y.output,[{outputs:A},{outputs:T}]),p(m,N(y.output),M(y))}getCommandNodes(e){let{id:i,props:a,nodeCount:o,laneCount:s,batchCount:c,maximumIterations:l,localIterations:u}=this,{output:d}=a,f=s*o;m(i,e,[...M(a),...N(d)],{"reachability frontier":f*8,"lane costs":f*4,"lane seeds":s*4});let p=r(e,`${i}-internal-seeds`,`uint32`,s),h=r(e,`${i}-internal-lane-costs`,`float32`,f),g=r(e,`${i}-internal-batch-state`,`uint32`,A),v=r(e,`${i}-internal-batch-converged`,`uint32`,1),y=r(e,`${i}-internal-batch-has-seed`,`uint32`,1),b=r(e,`${i}-internal-batch-iteration-count`,`uint32`,1),x=`const QUERY_COUNT: u32 = ${a.queryNodes.length}u;
const NODE_COUNT: u32 = ${o}u;`,S=[n(e,{id:`${i}-initialize`,operation:E,variant:`initialize`,bindings:[t(`batchState`,g,`read_write`),t(`batchHasSeed`,y,`read_write`)],invocationCount:1,body:`batchState[batchStateOffset] = 0u;
  batchState[batchStateOffset + 1u] = 0u;
  batchState[batchStateOffset + 2u] = 1u;
  batchHasSeed[batchHasSeedOffset] = 0u;`})];for(let r=0;r<c;r++){let o=`${i}-batch-${r}`;S.push(n(e,{id:`${o}-prepare-seeds`,operation:E,variant:`prepare-seeds`,bindings:[t(`batchState`,g),t(`queryNodes`,a.queryNodes),t(`batchHasSeed`,y,`atomic`),t(`seeds`,p,`read_write`)],invocationCount:s,declarations:x,body:C}),...new _({id:`${o}-reachability`,topology:a.topology,laneCount:s,startNodes:p,maximumIterations:l,localIterations:u,activeIterations:a.activeIterations,output:{costs:h,status:{converged:v,iterationCount:b}}}).getCommandNodes(e),n(e,{id:`${o}-rank`,operation:E,variant:`rank`,bindings:[t(`batchState`,g),t(`poiNodes`,a.poiNodes),t(`poiIds`,a.poiIds),t(`laneCosts`,h),t(`nearestPoiRows`,d.poiRows,`read_write`),t(`nearestPoiIds`,d.poiIds,`read_write`),t(`nearestCosts`,d.costs,`read_write`),t(`validity`,d.validity,`read_write`)],invocationCount:s,declarations:`${x}\n${w}`,constants:{POI_COUNT:a.poiNodes.length,NEIGHBOR_COUNT:this.neighborCount},body:T}),n(e,{id:`${o}-advance`,operation:E,variant:`advance`,bindings:[t(`batchState`,g,`read_write`),t(`batchHasSeed`,y,`read_write`),t(`batchConverged`,v),t(`batchIterationCount`,b)],invocationCount:1,body:`batchState[batchStateOffset] += ${s}u;
  // Reachability reports a minimum of one at a positive budget, even for an empty queue.
  if (batchHasSeed[batchHasSeedOffset] != 0u) {
    batchState[batchStateOffset + 1u] += batchIterationCount[batchIterationCountOffset];
  }
  batchState[batchStateOffset + 2u] &= batchConverged[batchConvergedOffset];
  batchHasSeed[batchHasSeedOffset] = 0u;`}))}return S.push(n(e,{id:`${i}-publish-status`,operation:E,variant:`publish-status`,bindings:[t(`batchState`,g),t(`converged`,d.status.converged,`read_write`),t(`iterationLimitReached`,d.status.iterationLimitReached,`read_write`),t(`iterationCount`,d.status.iterationCount,`read_write`)],invocationCount:1,body:`let finished = batchState[batchStateOffset + 2u];
  converged[convergedOffset] = finished;
  iterationLimitReached[iterationLimitReachedOffset] = 1u - finished;
  iterationCount[iterationCountOffset] = batchState[batchStateOffset + 1u];`})),S}};function M(e){return[...s(e.topology),e.queryNodes,e.poiNodes,e.poiIds,e.activeIterations]}function N(e){return[e.poiRows,e.poiIds,e.costs,e.validity,...Object.values(e.status)]}var P=Uint32Array.of(0,3,4,5,6,7,7),F=Uint32Array.of(1,2,4,3,3,4,5),I=Float32Array.of(2,2,7,0,1,1,0),L=Uint32Array.of(0,1,0,2,0,4,1,3,2,3,3,4,4,5),R=Uint32Array.of(1,3,2,4,5),z=Uint32Array.of(40,700,700,81,95),B=y({parameters:S,caption:`Straight connectors pair the query with its ranked entrances on the directed network.`,createInputs({world:e}){let t=Float32Array.of(.14*e.width,.54,.31*e.width,.83,.33*e.width,.25,.52*e.width,.59,.69*e.width,.38,.85*e.width,.72);return{nodes:t,entrancePositions:Float32Array.from({length:R.length*2},(e,n)=>t[2*R[n>>1]+n%2]),index:x(t),query:0}},build(e,t,{neighborCount:r}){let i=e.allocate(`query-nodes`,`uint32`,1),a=e.allocate(`active-iterations`,`uint32`,1),o=e.allocate(`ranked-rows`,`uint32`,r),s=e.allocate(`ranked-ids`,`uint32`,r),c=e.allocate(`ranked-costs`,`float32`,r),l=e.allocate(`rank-validity`,`uint32`,r),u=e.allocate(`converged`,`uint32`,1);e.graph.add(new j({topology:{offsets:e.upload(`offsets`,`uint32`,P).view,neighbors:e.upload(`neighbors`,`uint32`,F).view,weights:e.upload(`travel-costs`,`float32`,I).view},queryNodes:i.view,poiNodes:e.upload(`poi-nodes`,`uint32`,R).view,poiIds:e.upload(`poi-ids`,`uint32`,z).view,neighborCount:r,activeIterations:a.view,maximumIterations:5,localIterations:1,output:{poiRows:o.view,poiIds:s.view,costs:c.view,validity:l.view,status:{converged:u.view,iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1).view}}}));let d=e.upload(`nodes`,`float32x2`,t.nodes),f=e.upload(`entrances`,`float32x2`,t.entrancePositions),p=e.allocate(`ranked-positions`,`float32x2`,2*r);return e.graph.add({getCommandNodes:e=>[n(e,{id:`nearest-poi-rank-markers`,operation:`NetworkNearestPOIsRunDisplay`,invocationCount:r,bindings:[{name:`rows`,view:o.view,type:`u32`,access:`read`},{name:`validity`,view:l.view,type:`u32`,access:`read`},{name:`query`,view:i.view,type:`u32`,access:`read`},{name:`nodes`,view:d.view,type:`f32`,access:`read`},{name:`entrances`,view:f.view,type:`f32`,access:`read`},{name:`positions`,view:p.view,type:`f32`,access:`read_write`}],body:`var entrance = vec2f(-10.0);
var origin = vec2f(-10.0);
if (validity[validityOffset + index] != 0u) {
  let row = entrancesOffset + 2u * rows[rowsOffset + index];
  entrance = vec2f(entrances[row], entrances[row + 1u]);
  let queryRow = nodesOffset + 2u * query[queryOffset];
  origin = vec2f(nodes[queryRow], nodes[queryRow + 1u]);
}
let destination = positionsOffset + 2u * index;
let source = destination + ${2*r}u;
positions[destination] = entrance.x;
positions[destination + 1u] = entrance.y;
positions[source] = origin.x;
positions[source + 1u] = origin.y;`})]}),{outputs:{nodes:d,edges:e.upload(`edges`,`uint32x2`,L),entrances:f,rankedPositions:p,connectors:e.upload(`rank-connectors`,`uint32x2`,Uint32Array.from({length:2*r},(e,t)=>Math.floor(t/2)+t%2*r)),ranks:e.upload(`ranks`,`uint32`,Uint32Array.from({length:2*r},(e,t)=>t%r)),costs:c,ids:s,converged:u},update:e=>{i.write(Uint32Array.of(t.query)),a.write(Uint32Array.of(e.activeIterations))}}},rebuildOn:[`neighborCount`],interaction:{kind:`place`,hint:`pick an intersection`,rest:({inputs:e,toUnit:t})=>t([e.nodes[0],e.nodes[1]]),resolve(e,{inputs:t,outputs:n,peek:r}){let i=b(t.index,e.x,e.y,t.query),a=i!==t.query;t.query=i;let o=r(n.costs),s=r(n.ids),c=r(n.converged)?.[0],l=o&&s?Array.from(o,(e,t)=>Number.isFinite(e)?`#${t+1} POI ${s[t]} · cost ${e}`:``).filter(Boolean):[],u=l.length?l.join(` · `):`no ranked POIs`;return{rerun:a,glyphs:[{shape:`crosshair`,at:[t.nodes[i*2],t.nodes[i*2+1]]}],readout:a||c===void 0?`Intersection ${i+1} · computing`:`${c?``:`Provisional · `}${u}`}}},draw:({outputs:e})=>[{layer:`segments`,context:!0,nodes:e.nodes,edges:e.edges,radius:1.6},{layer:`dots`,context:!0,positions:e.nodes,radius:2.5},{layer:`dots`,context:!0,positions:e.entrances,radius:5},{layer:`segments`,nodes:e.rankedPositions,edges:e.connectors,values:e.ranks,radius:6,alpha:.85},{layer:`dots`,positions:e.rankedPositions,values:e.ranks,count:e.rankedPositions.length/2,radius:14}]});export{B as default};