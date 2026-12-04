import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t,t as n}from"./terrain-binding-preflight-BtK0W7sy.js";import{d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{_ as a,v as o}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as s}from"./raster-grid-004g_EJ0.js";import{s as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as l,r as u}from"./terrain-flow-tracing-Cf_CPa6a.js";import{n as d}from"./raster-grid-metadata-DO6MhI3g.js";import{p as f}from"./wgsl-common-BKrfDSni.js";import{p}from"./raster-band-utils-CSuUYOxG.js";import{a as m,n as h,o as g,r as _,s as v,t as y}from"./raster-expansion-utils-Cvwnu3CN.js";import{o as b,s as x}from"./terrain-processing-utils-CjmoxC_q.js";var S=[`distance`,`validity`,`terminalCells`],C=[`id`,`grid`,`flowDirections`,`directionEncoding`,`streams`,`transitionCosts`,`cellSizeMode`,`maximumSteps`,`output`],w=class{id;props;estimatedCommandNodeCount;maximumSteps;roundCount;constructor(t){let n=i(t,C);this.id=n.id??`terrain-flow-distance`;let r=n.output??{};for(let t of Reflect.ownKeys(r))e(this.id,S.some(e=>e===t),`output.${String(t)} is not an output of this operation (known: ${S.join(`, `)})`);let c={...n,grid:d(n.grid),output:i(r,S)};g(this.id,c,{flowDirections:[`uint32`],streams:[`uint32`],transitionCosts:[`float32`],"output.distance":[`float32`],"output.validity":[`uint32`],"output.terminalCells":[`uint32`]},[`streams`,`transitionCosts`]);let u=Object.freeze(c);this.props=u;let f=v(this.id,u.grid,[u.flowDirections,u.streams,u.transitionCosts],Object.values(u.output));for(let e of[u.flowDirections,u.streams,u.transitionCosts,...Object.values(u.output)])_(e,f);s(this.id,u.cellSizeMode),l(this.id,u.directionEncoding),p(this.id,u.grid,u.cellSizeMode),this.maximumSteps=u.maximumSteps??f,a(this.id,`maximumSteps`,this.maximumSteps),this.roundCount=x(Math.min(this.maximumSteps,f)),this.estimatedCommandNodeCount=2+h(this.roundCount),o(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:i,props:a,maximumSteps:o,roundCount:s}=this,{grid:l,output:d}=a,p=l.width*l.height;t(e,i,a,{"pointer state":16*p,"gate table":n(s)}),m(i,e,[a.flowDirections,a.streams,a.transitionCosts,...Object.values(d)]);let h=[0,1].map(t=>r(e,`${i}-state-${t}`,`uint32`,p*4)),g=r(e,`${i}-converged`,`uint32`,1),_=`${u(l.width,l.height,a.directionEncoding)}
${f}
${b(l,a.cellSizeMode)}`,v=`GPUTerrainFlowDistance`;return[c(e,{id:`${i}-seed`,operation:v,invocationCount:p,bindings:[{name:`directions`,view:a.flowDirections,type:`u32`,access:`read`},...a.streams?[{name:`streams`,view:a.streams,type:`u32`,access:`read`}]:[],...a.transitionCosts?[{name:`costs`,view:a.transitionCosts,type:`f32`,access:`read`}]:[],{name:`state`,view:h[0],type:`u32`,access:`read_write`}],declarations:_,body:`let code = getFlowDirectionCode(directions[directionsOffset+index]);
let receiver = getFlowReceiver(index, code);
var kind = 0u; var cost = 0.0;
if (code != 0u && receiver == NO_CELL) { kind = 2u; } else {
 ${a.streams?`let stream = streams[streamsOffset+index]; if (stream == NO_CELL || stream == UNRESOLVED_DIRECTION) { kind = 2u; } else if (stream != 0u) { kind = 1u; }`:``}
 if (kind == 0u && receiver == NO_CELL) { kind = 1u; }
 if (kind == 0u) {
  cost = ${a.transitionCosts?`costs[costsOffset+index]`:`getGroundEdgeLength(index, receiver)`};
  if (!isFiniteValue(cost) || cost < 0.0) { kind = 2u; cost = 0.0; }
 }
}
let offset = stateOffset + index * 4u;
state[offset] = select(NO_CELL, receiver, kind == 0u);
state[offset + 1u] = bitcast<u32>(cost);
state[offset + 2u] = 1u;
state[offset + 3u] = select(UNRESOLVED_DIRECTION, index, kind == 1u);`}),...y(e,{id:`${i}-jump`,operation:v,invocationCount:p,roundCount:s,status:{converged:g},createRound:({nodeId:t,iteration:n,slotBinding:r,markChangedWGSL:i,condition:a,extraResources:o},s)=>c(e,{id:t,operation:v,variant:`jump`,invocationCount:p,bindings:[{name:`previous`,view:h[n%2],type:`u32`,access:`read`},{name:`next`,view:h[(n+1)%2],type:`u32`,access:`read_write`},{name:`status`,view:s,type:`atomic<u32>`,access:`read_write`},r],declarations:`const NO_CELL: u32 = 0xffffffffu;`,condition:a,extraResources:o,body:`let offset = previousOffset + index * 4u; let destination = nextOffset + index * 4u;
for (var component = 0u; component < 4u; component++) { next[destination + component] = previous[offset + component]; }
let parent = previous[offset];
if (parent != NO_CELL) {
 let ancestor = previousOffset + parent * 4u;
 next[destination] = previous[ancestor];
 next[destination + 1u] = bitcast<u32>(bitcast<f32>(previous[offset + 1u]) + bitcast<f32>(previous[ancestor + 1u]));
 next[destination + 2u] = min(${p+1}u, previous[offset + 2u] + previous[ancestor + 2u]);
 next[destination + 3u] = previous[ancestor + 3u];
 ${i}
}`})}),c(e,{id:`${i}-output`,operation:v,invocationCount:p,bindings:[{name:`directions`,view:a.flowDirections,type:`u32`,access:`read`},{name:`state`,view:h[s%2],type:`u32`,access:`read`},{name:`distance`,view:d.distance,type:`f32`,access:`read_write`},{name:`validity`,view:d.validity,type:`u32`,access:`read_write`},{name:`terminalCells`,view:d.terminalCells,type:`u32`,access:`read_write`}],declarations:_,body:`let offset = stateOffset + index * 4u;
let total = bitcast<f32>(state[offset + 1u]);
var terminal = state[offset + 3u];
let startsInvalid = directions[directionsOffset+index] == NO_CELL;
let valid = !startsInvalid && state[offset] == NO_CELL && terminal != UNRESOLVED_DIRECTION && state[offset + 2u] <= ${o}u && isFiniteValue(total);
terminal = select(select(UNRESOLVED_DIRECTION, NO_CELL, startsInvalid), terminal, valid);
distance[distanceOffset+index] = select(bitcast<f32>(0x7fc00000u | (index & 0u)), total, valid);
validity[validityOffset+index] = u32(valid); terminalCells[terminalCellsOffset+index] = terminal;`})]}};export{w as t};