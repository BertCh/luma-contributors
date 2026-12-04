import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t}from"./construction-snapshot-DoJVhTks.js";import{r as n}from"./raster-kernel-utils-DFXVd3el.js";import{a as r}from"./raster-grid-metadata-DO6MhI3g.js";import{C as i,D as a,N as o,O as s,T as c,_ as l,j as u,v as d,x as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{o as p,s as m,u as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as g}from"./terrain-flow-tracing-Cf_CPa6a.js";import{a as _,c as v,n as y,r as b,t as x,u as S}from"./terrain-processing-utils-CjmoxC_q.js";import{n as C}from"./define-run-CmSjKmXo.js";import{M as w,N as T}from"./pointer-overlay-BrluZLp7.js";import{Lt as E}from"./entry-preview-BpX85BBF.js";import{d as D,f as O,i as k,l as A}from"./terrain-Dz9o1NHX.js";import{n as j,t as M}from"./terrain-display-readbacks-JGsDILBj.js";function N(e,{id:n,props:r,elevation:i,searchWidth:a,searchHeight:o}){let s=r.pitCells.length;if(s===0)return[];let c=a*o,l=r.maximumSteps+1,u=l*c,d=s*u,f=t(e,`${n}-search`,`uint32`,d*2),_=t(e,`${n}-winners`,`uint32`,s*2),y=t(e,`${n}-search-state`,`uint32`,2),b=p(e,{id:`${n}-search-dispatch`,operation:`GPUTerrainBreach`,shapes:[[s*c]]}),S=h(r.elevationDecrement),C=`${g(r.grid.width,r.grid.height)}
${x}
fn searchOrigin(pit: u32) -> vec2<u32> {
 let column = pit % GRID_WIDTH; let row = pit / GRID_WIDTH;
 return min(vec2<u32>(select(0u, column - ${r.maximumSteps}u, column >= ${r.maximumSteps}u), select(0u, row - ${r.maximumSteps}u, row >= ${r.maximumSteps}u)), vec2<u32>(${r.grid.width-a}u, ${r.grid.height-o}u));
}
fn searchCell(localCell: u32, origin: vec2<u32>) -> u32 {
 return (origin.y + localCell / ${a}u) * GRID_WIDTH + origin.x + localCell % ${a}u;
}
fn searchIndex(cell: u32, origin: vec2<u32>) -> u32 {
 let column = cell % GRID_WIDTH; let row = cell / GRID_WIDTH;
 if (column < origin.x || row < origin.y || column >= origin.x + ${a}u || row >= origin.y + ${o}u) { return NO_CELL; }
 return (row - origin.y) * ${a}u + column - origin.x;
}`,w=[],T=(t,r,i,a,o)=>w.push(m(e,{id:`${n}-${t}`,operation:`GPUTerrainBreach`,variant:t.replace(/-\d+$/,``),invocationCount:r,bindings:i,declarations:C,body:a,...o}));T(`search-initialize`,d,[v(`elevation`,i),v(`pits`,r.pitCells),v(`scratch`,f,`read_write`)],`let pitIndex = index / ${u}u;
let slot = index % ${u}u;
let pit = pits[pitsOffset + pitIndex];
var cost = 0x7f800000u;
if (pit < ${i.length}u && slot < ${c}u) {
 let base = elevation[elevationOffset + pit];
 if (isFiniteValue(base) && base - ${S} < base && searchCell(slot, searchOrigin(pit)) == pit) { cost = 0u; }
}
scratch[scratchOffset + index * 2u] = cost;
scratch[scratchOffset + index * 2u + 1u] = NO_CELL;`),T(`paths-initialize`,s*l,[v(`paths`,r.output.pathCells,`read_write`)],`paths[pathsOffset + index] = NO_CELL;`),T(`search-seed`,s,[v(`winners`,_,`read_write`),v(`state`,y,`read_write`),v(`lengths`,r.output.pathLengths,`read_write`),v(`status`,r.output.pitStatus,`read_write`)],`winners[winnersOffset + index * 2u] = 0x7f800000u;
winners[winnersOffset + index * 2u + 1u] = NO_CELL;
lengths[lengthsOffset + index] = 0u; status[statusOffset + index] = 0u;
if (index == 0u) { state[stateOffset] = 1u; state[stateOffset + 1u] = 0u; }`);for(let e=1;e<=r.maximumSteps;e++)T(`search-gate-${e}`,1,[v(`state`,y,`read_write`),b.binding],`if (state[stateOffset] != 0u) { ${b.armWGSL} } else { ${b.disarmWGSL} }
state[stateOffset] = 0u; state[stateOffset + 1u]++;`),T(`search-relax-${e}`,s*c,[v(`elevation`,i),v(`pits`,r.pitCells),v(`scratch`,f,`read_write`),{name:`state`,view:y,type:`atomic<u32>`,access:`read_write`}],`let pitIndex = index / ${c}u; let localCell = index % ${c}u;
let pit = pits[pitsOffset + pitIndex];
if (pit >= ${i.length}u) { return; }
let base = elevation[elevationOffset + pit];
if (!isFiniteValue(base) || !(base - ${S} < base)) { return; }
let step = atomicLoad(&state[stateOffset + 1u]);
let origin = searchOrigin(pit); let cell = searchCell(localCell, origin);
let original = elevation[elevationOffset + cell];
let cut = max(original - (base - f32(step) * ${S}), 0.0);
if (!isFiniteValue(original) || cut > ${h(r.maximumCutDepth)}) { return; }
let workOffset = scratchOffset + pitIndex * ${u*2}u;
var predecessor = NO_CELL; var cost = infinity();
for (var direction = 0u; direction < 8u; direction++) {
 let neighbor = getFlowReceiver(cell, 1u << direction); if (neighbor == NO_CELL) { continue; }
 let localNeighbor = searchIndex(neighbor, origin); if (localNeighbor == NO_CELL) { continue; }
 let candidate = bitcast<f32>(scratch[workOffset + ((step - 1u) * ${c}u + localNeighbor) * 2u]) + cut;
 if (candidate < cost || (candidate == cost && neighbor < predecessor)) { cost = candidate; predecessor = neighbor; }
}
// Costs are nonnegative; clear the sign bit to canonicalize a possible negative zero.
scratch[workOffset + (step * ${c}u + localCell) * 2u] = bitcast<u32>(cost) & 0x7fffffffu;
scratch[workOffset + (step * ${c}u + localCell) * 2u + 1u] = predecessor;
if (isFiniteValue(cost)) { atomicOr(&state[stateOffset], 1u); }`,b.getGate(0));let E=`let pitIndex = index / ${u}u;
let slot = index % ${u}u; let step = slot / ${c}u;
if (step == 0u) { return; }
let pit = pits[pitsOffset + pitIndex]; if (pit >= ${i.length}u) { return; }
let base = elevation[elevationOffset + pit];
if (!isFiniteValue(base) || !(base - ${S} < base)) { return; }
let original = elevation[elevationOffset + searchCell(slot % ${c}u, searchOrigin(pit))];
let cost = scratch[scratchOffset + index * 2u];
if (!isFiniteValue(original) || original > base - f32(step) * ${S} || cost >= 0x7f800000u) { return; }`,D=[v(`elevation`,i),v(`pits`,r.pitCells),v(`scratch`,f),{name:`winners`,view:_,type:`atomic<u32>`,access:`read_write`}];return T(`search-minimum-cost`,d,D,`${E}\natomicMin(&winners[winnersOffset + pitIndex * 2u], cost);`),T(`search-minimum-slot`,d,D,`${E}\nif (cost == atomicLoad(&winners[winnersOffset + pitIndex * 2u])) { atomicMin(&winners[winnersOffset + pitIndex * 2u + 1u], slot); }`),T(`search-trace`,s,[v(`elevation`,i),v(`pits`,r.pitCells),v(`scratch`,f),v(`winners`,_),v(`paths`,r.output.pathCells,`read_write`),v(`lengths`,r.output.pathLengths,`read_write`),v(`status`,r.output.pitStatus,`read_write`)],`let pit = pits[pitsOffset + index]; if (pit >= ${i.length}u) { return; }
let base = elevation[elevationOffset + pit];
if (!isFiniteValue(base) || !(base - ${S} < base)) { return; }
let slot = winners[winnersOffset + index * 2u + 1u];
if (slot == NO_CELL) { status[statusOffset + index] = 2u; return; }
let origin = searchOrigin(pit); let bestStep = slot / ${c}u;
var current = searchCell(slot % ${c}u, origin);
let pathOffset = pathsOffset + index * ${l}u;
let workOffset = scratchOffset + index * ${u*2}u;
// The only serial walk follows the selected path, bounded by maximumSteps and the node budget.
for (var step = bestStep; step > 0u; step--) {
 paths[pathOffset + step] = current;
 current = scratch[workOffset + (step * ${c}u + searchIndex(current, origin)) * 2u + 1u];
}
paths[pathOffset] = pit; lengths[lengthsOffset + index] = bestStep + 1u; status[statusOffset + index] = 1u;`),w}var P=4294967295,F=34028234663852886e22,I=class{props;id;estimatedCommandNodeCount;constructor(t){this.props=t,c(t.id??`terrain-breach`,t,{elevation:{required:!0,viewType:`data`,formats:[`float32`]},validity:{required:!1,viewType:`data`,formats:[`uint32`]},pitCells:{required:!0,viewType:`data`,formats:[`uint32`]},burnDepth:{required:!1,viewType:`data`,formats:[`float32`]},"output.elevation":{required:!0,viewType:`data`,formats:[`float32`]},"output.cutDepth":{required:!0,viewType:`data`,formats:[`float32`]},"output.modificationMask":{required:!0,viewType:`data`,formats:[`uint32`]},"output.pathCells":{required:!0,viewType:`data`,formats:[`uint32`]},"output.pathLengths":{required:!0,viewType:`data`,formats:[`uint32`]},"output.pitStatus":{required:!0,viewType:`data`,formats:[`uint32`]},"output.unresolvedCount":{required:!0,viewType:`data`,formats:[`uint32`]}}),this.id=t.id??`terrain-breach`;let n=r(this.id,t.grid);o(this.id,`elevation`,t.elevation,n),t.burnDepth&&o(this.id,`burnDepth`,t.burnDepth,n),S(this.id,t.validity,n),l(this.id,`maximumSteps`,t.maximumSteps),f(this.id,`maximumCutDepth`,t.maximumCutDepth,0),e(this.id,Number.isFinite(t.elevationDecrement)&&Math.fround(t.elevationDecrement)<=F&&t.elevationDecrement>0&&Math.fround(t.elevationDecrement)>0,`elevationDecrement must be a positive finite number that is above zero in float32 and at most TERRAIN_BREACH_MAXIMUM_ELEVATION_DECREMENT (${F}) after float32 rounding`),o(this.id,`output.elevation`,t.output.elevation,n),o(this.id,`output.cutDepth`,t.output.cutDepth,n),o(this.id,`output.modificationMask`,t.output.modificationMask,n),o(this.id,`output.pathCells`,t.output.pathCells,t.pitCells.length*(t.maximumSteps+1)),o(this.id,`output.pathLengths`,t.output.pathLengths,t.pitCells.length),o(this.id,`output.pitStatus`,t.output.pitStatus,t.pitCells.length),o(this.id,`output.unresolvedCount`,t.output.unresolvedCount,1);let i=Math.min(t.grid.width,t.maximumSteps*2+1)*Math.min(t.grid.height,t.maximumSteps*2+1);s(this.id,`search scratch words (pitCells x (maximumSteps + 1) x search window cells x 2)`,t.pitCells.length*(t.maximumSteps+1)*i*2,P),this.estimatedCommandNodeCount=t.pitCells.length>0?15+2*t.maximumSteps:6,d(this.id,this.estimatedCommandNodeCount);let a=t.pitCells.length>0;for(let e of[t.pitCells,t.output.pathCells,t.output.pathLengths,t.output.pitStatus])u(e,[`uint32`],this.id);b(this.id,[t.elevation,...a?[t.pitCells]:[],...t.burnDepth?[t.burnDepth]:[],...t.validity?[t.validity]:[]],Object.entries(t.output).filter(([e])=>a||![`pathCells`,`pathLengths`,`pitStatus`].includes(e)).map(([,e])=>e),[{reads:[...t.validity?[]:[t.elevation],...t.burnDepth?[t.burnDepth]:[]],writes:[t.output.elevation,t.output.cutDepth,t.output.modificationMask]},{reads:a?[t.output.pitStatus]:[],writes:[t.output.unresolvedCount]},...a?[{reads:[...t.validity?[]:[t.elevation],t.pitCells],writes:[t.output.pathCells,t.output.pathLengths,t.output.pitStatus]},{reads:[t.output.elevation,t.output.modificationMask,t.output.pathCells,t.output.pathLengths],writes:[t.output.pitStatus]}]:[]])}getCommandNodes(e){let{id:r,props:o}=this,s=o.elevation.length,c=o.pitCells.length,l=Math.min(o.grid.width,o.maximumSteps*2+1),u=Math.min(o.grid.height,o.maximumSteps*2+1),d=l*u;a(r,e,[o.elevation,o.pitCells,o.validity,o.burnDepth,...Object.values(o.output)]),y(r,e,[o.elevation,...o.validity?[o.validity]:[],...c>0?[o.pitCells]:[],...o.burnDepth?[o.burnDepth]:[],...Object.entries(o.output).filter(([e])=>c>0||![`pathCells`,`pathLengths`,`pitStatus`].includes(e)).map(([,e])=>e)]);let f=Math.max(1,c*(o.maximumSteps+1)*d*2);i(e.device,r,`search scratch`,f*4,`reduce pitCells.length or maximumSteps`);let p=_(e,{id:r,operation:`GPUTerrainBreach`,values:o.elevation,validity:o.validity}),b=p.values,S=t(e,`${r}-edits`,`uint32`,s),C=h(o.elevationDecrement),w=`${g(o.grid.width,o.grid.height)}\n${x}`,T=[...p.nodes,...N(e,{id:r,props:o,elevation:b,searchWidth:l,searchHeight:u})];return T.push(m(e,{id:`${r}-edit-initialize`,operation:`GPUTerrainBreach`,invocationCount:s,bindings:[v(`source`,b),v(`edits`,S,`read_write`)],body:`let bits = bitcast<u32>(source[sourceOffset + index]); edits[editsOffset + index] = select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);`}),...c>0?[m(e,{id:`${r}-edit-proposals`,operation:`GPUTerrainBreach`,invocationCount:c*(o.maximumSteps+1),bindings:[v(`source`,b),v(`paths`,o.output.pathCells),v(`lengths`,o.output.pathLengths),{name:`edits`,view:S,type:`atomic<u32>`,access:`read_write`}],body:`let pitIndex = index / ${o.maximumSteps+1}u; let step = index % ${o.maximumSteps+1}u;
if (step == 0u || step >= lengths[lengthsOffset + pitIndex]) { return; }
let start = paths[pathsOffset + pitIndex * ${o.maximumSteps+1}u];
let cell = paths[pathsOffset + index];
let value = source[sourceOffset + start] - f32(step) * ${C};
let bits = bitcast<u32>(value);
atomicMin(&edits[editsOffset + cell], select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u));`})]:[],m(e,{id:`${r}-apply`,operation:`GPUTerrainBreach`,invocationCount:s,declarations:w,bindings:[v(`source`,b),v(`edits`,S),v(`elevation`,o.output.elevation,`read_write`),v(`depth`,o.output.cutDepth,`read_write`),v(`mask`,o.output.modificationMask,`read_write`),...o.burnDepth?[v(`burn`,o.burnDepth)]:[]],body:`let original = source[sourceOffset + index]; var edited = original; var flags = 0u;
if (isFiniteValue(original)) {
 let key = edits[editsOffset + index];
 edited = bitcast<f32>(select(~key, key ^ 0x80000000u, (key & 0x80000000u) != 0u));
 if (edited < original) { flags |= 1u; }
 ${o.burnDepth?`let burnDepth = burn[burnOffset + index]; if (!isFiniteValue(burnDepth) || burnDepth < 0.0) { edited = getNaN(); flags |= 4u; } else if (burnDepth > 0.0) { edited -= burnDepth; flags |= 2u; }`:``}
}
elevation[elevationOffset + index] = edited; depth[depthOffset + index] = original - edited; mask[maskOffset + index] = flags;`}),...c>0?[m(e,{id:`${r}-verify-paths`,operation:`GPUTerrainBreach`,invocationCount:c,declarations:x,bindings:[v(`elevation`,o.output.elevation),v(`mask`,o.output.modificationMask),v(`paths`,o.output.pathCells),v(`lengths`,o.output.pathLengths),v(`status`,o.output.pitStatus,`read_write`)],body:`if (status[statusOffset + index] != 1u) { return; }
let pathLength = lengths[lengthsOffset + index];
for (var step = 1u; step < pathLength; step++) {
 let previous = paths[pathsOffset + index * ${o.maximumSteps+1}u + step - 1u];
 let current = paths[pathsOffset + index * ${o.maximumSteps+1}u + step];
 let previousElevation = elevation[elevationOffset + previous];
 let currentElevation = elevation[elevationOffset + current];
 if (((mask[maskOffset + previous] | mask[maskOffset + current]) & 4u) != 0u || !isFiniteValue(previousElevation) || !isFiniteValue(currentElevation) || !(currentElevation < previousElevation)) { status[statusOffset + index] = 2u; }
}`})]:[],...n(e,{id:`${r}-status`,operation:`GPUTerrainBreach`,values:o.output.pitStatus,count:c,condition:`value != 1u`,output:o.output.unresolvedCount})),T}},L=40,R=4294967295,z=[[.6,.6,.65],[.35,.95,.55],[1,.35,.3]];async function B({inputs:e,outputs:t,values:n,read:r}){let[i,a]=await Promise.all([j(r,t.pathCells),j(r,t.pathLengths)]),o=Math.round(n.maximumSteps)+1,s=[],c=Math.min(e.pitCells.length,a.length);for(let t=0;t<c;t++){let n=t*o,r=n+Math.min(a[t],o),c=A(e,e.world,Array.from(i.subarray(n,r)));for(let e=0;e+3<c.length;e+=2)s.push(c[e],c[e+1],c[e+2],c[e+3])}return{segments:s.length>0?Float32Array.from(s):new Float32Array(4).fill(NaN),channelCount:s.length/4}}var V={parameters:E,caption:`Cut depth along the channel from each pit (dots) to its outlet.`,createInputs:async e=>{let t=await k(e),n=Math.max(1,Math.floor(t.pitCells.length/L)),r=t.pitCells.filter((e,t)=>t%n===0).slice(0,L),i=new Float32Array(r.length*2);return r.forEach((n,r)=>{i[r*2]=(n%t.columns+.5)*t.cellSize,i[r*2+1]=e.world.height-(Math.floor(n/t.columns)+.5)*t.cellSize}),{...t,world:e.world,pitCells:r,pitPositions:i,pitIndex:T(i),focus:{pit:-1}}},build(e,t,n){let r=t.pitCells.length,i=Math.round(n.maximumSteps),a=e.upload(`dem`,`float32`,t.elevation),o=e.upload(`pit-cells`,`uint32`,t.pitCells),s=e.allocate(`breached`,`float32`,t.cellCount),c=e.allocate(`cut-depth`,`float32`,t.cellCount),l=e.allocate(`path-cells`,`uint32`,r*(i+1)),u=e.allocate(`path-lengths`,`uint32`,r),d=e.allocate(`pit-status`,`uint32`,r);return e.graph.add(new I({grid:t.grid,elevation:a.view,pitCells:o.view,maximumSteps:i,maximumCutDepth:n.maximumCutDepth,elevationDecrement:1e-5,output:{elevation:s.view,cutDepth:c.view,modificationMask:e.allocate(`mask`,`uint32`,t.cellCount).view,pathCells:l.view,pathLengths:u.view,pitStatus:d.view,unresolvedCount:e.allocate(`unresolved-count`,`uint32`,1).view}})),{outputs:{elevation:a,cutDepth:c,pits:e.upload(`pits`,`float32x2`,t.pitPositions),pathCells:l,pathLengths:u,pitStatus:d}}},async afterRun(e){let{segments:t,channelCount:n}=await B(e);return{channels:e.upload(`channels`,`float32x4`,t),channelCount:n}},interaction:{kind:`probe`,hint:`hover a pit`,resolveOnSubmit:!0,rest:({inputs:e,toUnit:t})=>t([e.pitPositions[0]??.5,e.pitPositions[1]??.5]),resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=w(t.pitIndex,e.x,e.y,t.focus.pit);if(t.focus.pit=o,o<0)return{};let s=[{shape:`ring`,at:[t.pitPositions[o*2],t.pitPositions[o*2+1]],radius:t.cellSize*2.5}],c=M(a,n.pitStatus),l=M(a,n.pathLengths),u=M(a,n.pathCells),d=M(a,n.cutDepth);if(!c||!l||!u||!d)return{glyphs:s,readout:`pit ${o+1}`};if(c[o]!==1)return{glyphs:s,readout:`pit ${o+1} · stays closed · maximumCutDepth ${r.maximumCutDepth}`};let f=Math.round(r.maximumSteps)+1,p=Array.from(u.subarray(o*f,o*f+l[o])).filter(e=>e!==R),m=0;for(let e of p)m=Math.max(m,d[e]);return s.push({shape:`polyline`,points:A(t,i,p)},{shape:`dot`,at:D(t,i,p[p.length-1])}),{glyphs:s,readout:`pit ${o+1} · breached · cut ${m.toFixed(3)} over ${p.length-1} cells`}}},draw:({inputs:e,outputs:t,values:n,extra:r,extraIsCurrent:i})=>{let a=[O(e,t.elevation),{layer:`raster`,values:t.cutDepth,columns:e.columns,rows:e.rows,ramp:`sequential`,range:[0,n.maximumCutDepth],fade:!0}];return i&&a.push({layer:`lines`,segments:r.channels,count:r.channelCount,radius:2.4,color:[1,.95,.45,1]}),a.push({layer:`dots`,positions:t.pits,values:t.pitStatus,categories:z,radius:4}),a}},H=C(V);export{H as default,B as readBreachChannels,V as terrainBreachSpec};