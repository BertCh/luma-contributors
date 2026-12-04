import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./network-topology-D81-sX4w.js";import{n,r}from"./construction-snapshot-DoJVhTks.js";import{b as i,s as a,t as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c as s,r as c,s as l}from"./fixed-point-accumulator-UHrsJ1AF.js";import{D as u,N as d,_ as f,j as p,v as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as h,i as g,o as _,s as v,t as y}from"./network-view-utils-Byx8CXxa.js";import{l as b,m as x,n as S,t as C}from"./gpu-network-reachability-CAm06lux.js";import{t as w}from"./gpu-histogram-DnBGJTMB.js";import{n as T}from"./define-run-CmSjKmXo.js";import{I as E}from"./pointer-overlay-BrluZLp7.js";import{mu as D}from"./entry-preview-BpX85BBF.js";var O=1024,k=[`complete`,`converged`,`iterationLimitReached`,`invalidCount`,`unresolvedCount`,`numericalOverflow`],A=1431655762,j=`GPUTrafficAssignment`,M=`
const PATH_WORD_COUNT: u32 = 4u;
const INFINITY_BITS: u32 = 0x7f800000u;
// Path records are [origin slot, destination node, source node, hop count or sentinel].
const PENDING: u32 = 0xffffffffu;
const IGNORED: u32 = 0xfffffffeu;
const INVALID: u32 = 0xfffffffdu;
const UNREACHABLE: u32 = 0xfffffffcu;
const LIMITED: u32 = 0xfffffffbu;
const UNRESOLVED: u32 = 0xfffffffau;
const INVALID_KIND: u32 = 3u;
const LIMITED_KIND: u32 = 4u;
const UNRESOLVED_KIND: u32 = 5u;
`;function N(e,t){let{id:n,props:r,nodeCount:l,edgeCount:u,maximumPathLength:d,search:f}=t,{output:p}=r,m=r.flows.length,h=u+3,g=s(m),_=(t,r)=>i(e,`${n}-internal-${t}`,`uint32`,r),v=_(`scales`,h),y=_(`sums`,h*3),b=_(`row-counts`,6),x=_(`numerical-overflow`,1),S=(t,r)=>o(e,{id:`${n}-clear-${t}`,operation:j,view:r,type:`u32`,value:`0u`}),C=[S(`scales`,v),S(`sums`,y),S(`numerical-overflow`,x)];if(m===0)C.push(S(`counts`,b));else{let t=_(`path-rows`,m*4),i=_(`row-kinds`,m);C.push(a(e,{id:`${n}-prepare`,operation:j,variant:`prepare-demand`,invocationCount:m,bindings:[{name:`originNodes`,view:r.originNodes,type:`u32`,access:`read`},{name:`origins`,view:r.origins,type:`u32`,access:`read`},{name:`destinations`,view:r.destinations,type:`u32`,access:`read`},{name:`flows`,view:r.flows,type:`f32`,access:`read`},{name:`paths`,view:t,type:`u32`,access:`read_write`}],declarations:`
${M}
const ORIGIN_COUNT: u32 = ${r.originNodes.length}u;
const NODE_COUNT: u32 = ${l}u;
const EMPTY_NETWORK: bool = ${u===0};
`,body:`
  let pathBase = pathsOffset + index * PATH_WORD_COUNT;
  let origin = origins[originsOffset + index];
  let destination = destinations[destinationsOffset + index];
  let flowBits = bitcast<u32>(flows[flowsOffset + index]);
  let magnitude = flowBits & 0x7fffffffu;
  paths[pathBase + 3u] = INVALID;
  if (origin >= ORIGIN_COUNT || destination >= NODE_COUNT) { return; }
  let source = originNodes[originNodesOffset + origin];
  if (source >= NODE_COUNT || (magnitude != 0u && flowBits >= INFINITY_BITS)) { return; }

  paths[pathBase] = origin;
  paths[pathBase + 1u] = destination;
  paths[pathBase + 2u] = source;
  if (magnitude == 0u) {
    paths[pathBase + 3u] = IGNORED;
  } else if (source == destination) {
    paths[pathBase + 3u] = 0u;
  } else {
    paths[pathBase + 3u] = select(PENDING, UNREACHABLE, EMPTY_NETWORK);
  }`})),f&&C.push(a(e,{id:`${n}-measure`,operation:j,variant:`measure-paths`,invocationCount:m,bindings:[{name:`paths`,view:t,type:`u32`,access:`read_write`},{name:`costs`,view:f.costs,type:`f32`,access:`read`},{name:`parents`,view:f.parents,type:`u32`,access:`read`},{name:`parentEdges`,view:f.parentEdges,type:`u32`,access:`read`},{name:`searchConverged`,view:f.converged,type:`u32`,access:`read`}],declarations:`
${M}
const NODE_COUNT: u32 = ${l}u;
const EDGE_COUNT: u32 = ${u}u;
const SEARCH_STRIDE: u32 = ${f.stride}u;
const MAXIMUM_PATH_LENGTH: u32 = ${d}u;
`,body:`
  let pathBase = pathsOffset + index * PATH_WORD_COUNT;
  if (paths[pathBase + 3u] != PENDING) { return; }
  let origin = paths[pathBase];
  if (searchConverged[searchConvergedOffset + origin] == 0u) {
    paths[pathBase + 3u] = LIMITED;
    return;
  }

  let searchBase = origin * SEARCH_STRIDE;
  var node = paths[pathBase + 1u];
  let source = paths[pathBase + 2u];
  if (bitcast<u32>(costs[costsOffset + searchBase + node]) >= INFINITY_BITS) {
    paths[pathBase + 3u] = UNREACHABLE;
    return;
  }

  // Validate the whole chain before any volume is written. A bounded walk never leaks a suffix.
  var hopCount = 0u;
  for (var hop = 0u; hop < MAXIMUM_PATH_LENGTH; hop++) {
    let parent = parents[parentsOffset + searchBase + node];
    let edge = parentEdges[parentEdgesOffset + searchBase + node];
    if (parent >= NODE_COUNT || edge >= EDGE_COUNT) {
      paths[pathBase + 3u] = UNRESOLVED;
      return;
    }
    node = parent;
    hopCount++;
    if (node == source) { break; }
  }
  paths[pathBase + 3u] = select(LIMITED, hopCount, node == source);`})),C.push(P(e,{id:n,edgeCount:u,rowCount:m,paths:t,kinds:i,flows:r.flows,search:f,scales:v,sums:y,headroomBits:g,maximumPathLength:d,stage:`scale`}),P(e,{id:n,edgeCount:u,rowCount:m,paths:t,kinds:i,flows:r.flows,search:f,scales:v,sums:y,headroomBits:g,maximumPathLength:d,stage:`load`}),...new w({id:`${n}-internal-kind-histogram`,input:i,output:b,domain:[0,6]}).getCommandNodes(e))}let T=u>0?[{name:`edgeVolumes`,view:p.edgeVolumes,type:`f32`,access:`read_write`}]:[];return C.push(a(e,{id:`${n}-decode`,operation:j,variant:`decode-volumes`,invocationCount:h,bindings:[{name:`scales`,view:v,type:`u32`,access:`read`},{name:`sums`,view:y,type:`u32`,access:`read`},{name:`sumOverflow`,view:x,type:`atomic<u32>`,access:`read_write`},...T,{name:`loadedDemand`,view:p.totalLoadedDemand,type:`f32`,access:`read_write`},{name:`unreachableDemand`,view:p.unreachableDemand,type:`f32`,access:`read_write`},{name:`unresolvedDemand`,view:p.unresolvedDemand,type:`f32`,access:`read_write`}],declarations:`
${c}
const EDGE_COUNT: u32 = ${u}u;
const HEADROOM_BITS: u32 = ${g}u;
`,body:`
  let sumBase = sumsOffset + index * 3u;
  let words = vec3u(sums[sumBase], sums[sumBase + 1u], sums[sumBase + 2u]);
  let value = getFixedPointFloat(words, getFixedPointUnitExponent(scales[scalesOffset + index], HEADROOM_BITS));
  if (bitcast<u32>(value) >= 0x7f800000u) { atomicOr(&sumOverflow[sumOverflowOffset], 1u); }
  ${u>0?`if (index < EDGE_COUNT) { edgeVolumes[edgeVolumesOffset + index] = value; return; }`:``}
  switch index - EDGE_COUNT {
    case 0u: { loadedDemand[loadedDemandOffset] = value; }
    case 1u: { unreachableDemand[unreachableDemandOffset] = value; }
    default: { unresolvedDemand[unresolvedDemandOffset] = value; }
  }`}),a(e,{id:`${n}-publish`,operation:j,variant:`publish-status`,invocationCount:1,bindings:[{name:`counts`,view:b,type:`u32`,access:`read`},{name:`sumOverflow`,view:x,type:`u32`,access:`read`},...k.map(e=>({name:e,view:p.status[e],type:`u32`,access:`read_write`}))],declarations:M,body:`
  let invalidRows = counts[countsOffset + INVALID_KIND];
  let limitedRows = counts[countsOffset + LIMITED_KIND];
  let unresolvedRows = limitedRows + counts[countsOffset + UNRESOLVED_KIND];
  let overflowed = sumOverflow[sumOverflowOffset];
  invalidCount[invalidCountOffset] = invalidRows;
  unresolvedCount[unresolvedCountOffset] = unresolvedRows;
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, limitedRows != 0u);
  converged[convergedOffset] = select(0u, 1u, unresolvedRows == 0u);
  numericalOverflow[numericalOverflowOffset] = overflowed;
  complete[completeOffset] = select(0u, 1u, invalidRows == 0u && unresolvedRows == 0u && overflowed == 0u);`})),C}function P(e,t){let{id:n,edgeCount:r,rowCount:i,paths:o,kinds:s,flows:u,search:d,scales:f,sums:p,headroomBits:m,stage:h}=t,g=h===`scale`,_=[{name:`paths`,view:o,type:`u32`,access:`read`},{name:`flows`,view:u,type:`f32`,access:`read`},g?{name:`scales`,view:f,type:`atomic<u32>`,access:`read_write`}:{name:`scales`,view:f,type:`u32`,access:`read`}];return g?_.push({name:`kinds`,view:s,type:`u32`,access:`read_write`}):_.push({name:`sums`,view:p,type:`atomic<u32>`,access:`read_write`}),d&&_.push({name:`parents`,view:d.parents,type:`u32`,access:`read`},{name:`parentEdges`,view:d.parentEdges,type:`u32`,access:`read`}),a(e,{id:`${n}-${h}`,operation:j,variant:`demand-${h}`,invocationCount:i,bindings:_,declarations:`
${M}
${c}
const EDGE_COUNT: u32 = ${r}u;
const HEADROOM_BITS: u32 = ${m}u;
const MAXIMUM_PATH_LENGTH: u32 = ${t.maximumPathLength}u;
const SEARCH_STRIDE: u32 = ${d?.stride??0}u;
${g?``:l(`sums`)}
fn contribute(cell: u32, demand: f32) {
  ${g?`atomicMax(&scales[scalesOffset + cell], getFixedPointExponentBits(demand));`:`let unit = getFixedPointUnitExponent(scales[scalesOffset + cell], HEADROOM_BITS);
  addFixedPointToSums(cell, quantizeFixedPoint(demand, unit));`}
}
`,body:`
  let pathBase = pathsOffset + index * PATH_WORD_COUNT;
  let pathLength = paths[pathBase + 3u];
  var kind = 1u;
  var demandCell = EDGE_COUNT;
  switch pathLength {
    case IGNORED: { kind = 0u; }
    case INVALID: { kind = INVALID_KIND; }
    case UNREACHABLE: { kind = 2u; demandCell = EDGE_COUNT + 1u; }
    case LIMITED: { kind = LIMITED_KIND; demandCell = EDGE_COUNT + 2u; }
    case UNRESOLVED, PENDING: { kind = UNRESOLVED_KIND; demandCell = EDGE_COUNT + 2u; }
    default: {}
  }
  ${g?`kinds[kindsOffset + index] = kind;`:``}
  if (kind == 0u || kind == INVALID_KIND) { return; }
  let demand = flows[flowsOffset + index];
  contribute(demandCell, demand);
  ${d?`
  if (kind != 1u) { return; }
  let searchBase = paths[pathBase] * SEARCH_STRIDE;
  var node = paths[pathBase + 1u];
  for (var hop = 0u; hop < MAXIMUM_PATH_LENGTH; hop++) {
    if (hop >= pathLength) { break; }
    let edge = parentEdges[parentEdgesOffset + searchBase + node];
    contribute(edge, demand);
    node = parents[parentsOffset + searchBase + node];
  }`:``}`})}var F=4294967295,I=64,L=4,R=256,z=10,B=5,V=5,H=class{id;estimatedCommandNodeCount;props;nodeCount;edgeCount;searchOriginCount;searchStride;maximumIterations;maximumTieIterations;localIterations;maximumPathLength;constructor(i){let a=i.id??`traffic-assignment`,o=i.output;e(a,!!o,`output must include the four volume views and status`);let s=o.status;e(a,!!s,`output.status must include six scalar views`);let c=i.topology;e(a,!!c,`topology must include offsets, neighbors and weights`);let l={...n(i,[`originNodes`,`origins`,`destinations`,`flows`,`maximumIterations`,`maximumTieIterations`,`localIterations`,`maximumPathLength`]),topology:n(c,[`offsets`,`neighbors`,`weights`,`nodePositions`]),output:{...n(o,[`edgeVolumes`,`totalLoadedDemand`,`unreachableDemand`,`unresolvedDemand`]),status:r(a,s,k)}};this.id=a,this.props=l;let{output:u}=l,{nodeCount:g,edgeCount:_}=t(a,l.topology,{weights:!0});for(let[e,t]of[[`originNodes`,l.originNodes],[`origins`,l.origins],[`destinations`,l.destinations]])p(t,[`uint32`],`${a} ${e}`);p(l.flows,[`float32`],`${a} flows`),this.nodeCount=g,this.edgeCount=_;let x=l.flows.length;this.searchOriginCount=x>0&&_>0?l.originNodes.length:0,this.searchStride=y(g),this.maximumIterations=l.maximumIterations??I,this.maximumTieIterations=l.maximumTieIterations??L,this.localIterations=l.localIterations??32,this.maximumPathLength=l.maximumPathLength??R,f(a,`maximumIterations`,this.maximumIterations,1,b),f(a,`maximumTieIterations`,this.maximumTieIterations,1,S),f(a,`localIterations`,this.localIterations,1,64),f(a,`maximumPathLength`,this.maximumPathLength,0,O),f(a,`topology.offsets.length`,l.topology.offsets.length,2),f(a,`flows.length`,x,0,Math.floor(F/4)),f(a,`topology.neighbors.length`,_,0,A),f(a,`originNodes.length`,l.originNodes.length,+(x>0)),f(a,`aligned topology rows × searched originNodes.length`,this.searchStride*this.searchOriginCount,0,F),d(a,`origins`,l.origins,x,`flows.length`),d(a,`destinations`,l.destinations,x,`flows.length`),p(u.edgeVolumes,[`float32`],`${a} output.edgeVolumes`),d(a,`output.edgeVolumes`,u.edgeVolumes,_,`topology.neighbors.length`);for(let e of[`totalLoadedDemand`,`unreachableDemand`,`unresolvedDemand`])p(u[e],[`float32`],`${a} output.${e}`),d(a,`output.${e}`,u[e],1);for(let e of k)d(a,`output.status.${e}`,u.status[e],1),p(u.status[e],[`uint32`],`${a} output.status.${e}`);let{status:C}=u,w=this.boundVolumeViews();v(a,{...w,status:C},[{outputs:w},{outputs:C}]);let T=this.inputViews(!0).filter(e=>e!==void 0&&e.length>0);h(a,[...Object.values(w),...Object.values(C)],T),this.estimatedCommandNodeCount=B+(x>0?V:1)+ +(this.searchOriginCount>0)+this.searchOriginCount*(z+this.maximumIterations+this.maximumTieIterations),m(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n,nodeCount:r,searchStride:a,searchOriginCount:o}=this,{output:s}=n,{status:c,...l}=s,d=Object.values(c);u(t,e,[...this.inputViews(!0),...Object.values(l),...d]);let f=this.edgeCount+3,p=a*o,m=x(this.maximumIterations),h=x(this.maximumTieIterations);_(t,e,[...this.inputViews(!1),...Object.values(this.boundVolumeViews()),...d],{edgeAndDemandScales:f*4,edgeAndDemandSums:f*3*4,pathRows:n.flows.length*4*4,originSearchColumns:p*4,originSearchFlags:o*4,reachabilityFrontier:o>0?r*8:0,reachabilityControl:o>0?(m.controlWordCount+h.controlWordCount)*4:0,reachabilityDispatch:o>0?(m.dispatchSlotCount+h.dispatchSlotCount)*64*4:0});let v=[],y;if(o>0){let{offsets:s,neighbors:c,weights:l}=n.topology,u={offsets:s,neighbors:c,weights:l},d=(n,r)=>i(e,`${t}-internal-${n}`,`uint32`,r),f=i(e,`${t}-internal-costs`,`float32`,p),m=d(`parents`,p),h=d(`parent-edges`,p),_=d(`converged`,o);y={costs:f,parents:m,parentEdges:h,converged:_,stride:a};for(let i=0;i<o;i++){let o=i*a,s=new C({id:`${t}-internal-search-${i}`,topology:u,startNodes:g(e,n.originNodes,i,1),maximumIterations:this.maximumIterations,maximumTieIterations:this.maximumTieIterations,localIterations:this.localIterations,output:{costs:g(e,f,o,r),predecessors:g(e,m,o,r),predecessorEdges:g(e,h,o,r),status:{converged:g(e,_,i,1)}}});v.push(...s.getCommandNodes(e))}}return v.push(...N(e,{id:t,props:n,nodeCount:r,edgeCount:this.edgeCount,maximumPathLength:Math.min(this.maximumPathLength,r-1),search:y})),v}inputViews(e){let{topology:t,originNodes:n,origins:r,destinations:i,flows:a}=this.props;return[...e||this.searchOriginCount>0?[t.offsets,t.neighbors,t.weights]:[],...e?[t.nodePositions]:[],...e||a.length>0?[n,r,i,a]:[]]}boundVolumeViews(){let{edgeVolumes:e,totalLoadedDemand:t,unreachableDemand:n,unresolvedDemand:r}=this.props.output;return{edgeVolumes:this.edgeCount>0?e:void 0,totalLoadedDemand:t,unreachableDemand:n,unresolvedDemand:r}}},U=T({parameters:D,rebuildOn:[`maximumIterations`,`maximumPathLength`],caption:`Brighter arcs carry more trips. Parallel arcs are spread apart in CSR slot order.`,createInputs:({world:e})=>{let t=(t,n)=>t*(n%2==0?e.width:1);return{offsets:Uint32Array.of(0,5,7,9,10,10),neighbors:Uint32Array.of(1,1,1,2,3,3,2,3,1,0),weights:Float32Array.of(4,1,1,1,4,1,0,1,0,3),originNodes:Uint32Array.of(0,2,3),origins:Uint32Array.of(0,1,0,0,1,2,0,2),destinations:Uint32Array.of(3,3,4,3,2,0,1,4),flows:Float32Array.of(2.5,2,6,1.25,3,4,.5,0),nodes:Float32Array.from([.13,.5,.49,.83,.49,.17,.85,.5,.88,.84],t),segments:Float32Array.from([[.13,.57,.44,.85],[.16,.54,.46,.81],[.19,.51,.47,.76],[.13,.5,.49,.17],[.13,.52,.85,.52],[.49,.83,.85,.5],[.47,.8,.47,.2],[.49,.17,.85,.5],[.51,.2,.51,.8],[.85,.47,.13,.47]].flat(),t)}},build(e,t,n){let r=e.allocate(`edge-volumes`,`float32`,t.neighbors.length),i=e.allocate(`loaded-demand`,`float32`,1),a=e.allocate(`unreachable-demand`,`float32`,1),o=e.allocate(`unresolved-demand`,`float32`,1);return e.graph.add(new H({topology:{offsets:e.upload(`offsets`,`uint32`,t.offsets).view,neighbors:e.upload(`neighbors`,`uint32`,t.neighbors).view,weights:e.upload(`weights`,`float32`,t.weights).view},originNodes:e.upload(`origin-nodes`,`uint32`,t.originNodes).view,origins:e.upload(`origins`,`uint32`,t.origins).view,destinations:e.upload(`destinations`,`uint32`,t.destinations).view,flows:e.upload(`flows`,`float32`,t.flows).view,maximumIterations:n.maximumIterations,maximumTieIterations:6,localIterations:1,maximumPathLength:n.maximumPathLength,output:{edgeVolumes:r.view,totalLoadedDemand:i.view,unreachableDemand:a.view,unresolvedDemand:o.view,status:{complete:e.allocate(`complete`,`uint32`,1).view,converged:e.allocate(`converged`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,unresolvedCount:e.allocate(`unresolved-count`,`uint32`,1).view,numericalOverflow:e.allocate(`numerical-overflow`,`uint32`,1).view}}})),{outputs:{nodes:e.upload(`display-nodes`,`float32x2`,t.nodes),segments:e.upload(`display-arcs`,`float32x4`,t.segments),edgeVolumes:r,totalLoadedDemand:i,unreachableDemand:a,unresolvedDemand:o}}},interaction:{kind:`probe`,hint:`inspect arc volume`,rest:[.31,.325],resolve(e,{inputs:t,outputs:n,peek:r}){let i=E(t.segments,e.x,e.y);if(!i)return{};let a=i.index*4,o=r(n.edgeVolumes)?.[i.index],s=r(n.totalLoadedDemand)?.[0],c=r(n.unreachableDemand)?.[0],l=r(n.unresolvedDemand)?.[0];return{glyphs:[{shape:`arrow`,from:[t.segments[a],t.segments[a+1]],to:[t.segments[a+2],t.segments[a+3]]}],spotlight:null,readout:o===void 0||s===void 0||c===void 0||l===void 0?`Reading assignment`:`Arc ${i.index} volume ${o} · ${s} loaded · ${c} unreachable · ${l} unresolved`}}},draw:({outputs:e})=>[{layer:`lines`,segments:e.segments,context:!0,radius:1.5},{layer:`lines`,segments:e.segments,segmentValues:e.edgeVolumes,ramp:`sequential`,range:[0,6],fade:!0,radius:4},{layer:`dots`,positions:e.nodes,radius:3}]});export{U as default};