import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./gpu-terrain-flow-C8mRtIt-.js";import{d as n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-sort-DJW-ayr2.js";import{r as i}from"./raster-kernel-utils-DFXVd3el.js";import{p as a}from"./raster-band-utils-CSuUYOxG.js";import{C as o,N as s,O as c,T as l,_ as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as d}from"./raster-grid-004g_EJ0.js";import{s as f,u as p}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as m}from"./sorted-segment-offsets-CEdZBaHs.js";import{a as h}from"./sorted-segment-sums-CXGMYNg_.js";import{a as g}from"./raster-grid-metadata-DO6MhI3g.js";import{c as _,r as v,s as y}from"./fixed-point-accumulator-UHrsJ1AF.js";import{a as b,c as x,l as S,n as C,o as w,r as T,t as E,u as D}from"./terrain-processing-utils-CjmoxC_q.js";import{i as O,r as k}from"./terrain-flow-tracing-Cf_CPa6a.js";import{n as A,t as j}from"./terrain-resolution-status-B6nm5SEk.js";import{t as M}from"./gpu-terrain-watersheds-ysfRlNSK.js";import{g as N}from"./terrain-CcCFv0Z5.js";import{n as P}from"./define-run-CmSjKmXo.js";import{R as F}from"./pointer-overlay-BrluZLp7.js";import{It as I}from"./entry-preview-BpX85BBF.js";import{c as L,d as R,r as z,s as B,u as V}from"./terrain-Dz9o1NHX.js";var H=4294967295;function U(e,t,n,r){for(let[i,a]of[[`basinCount x 9 sum words`,n*9],[`basinCount x histogramBins x 3 histogram words`,n*r*3],[`cell tiles x (histogramBins + 1)`,Math.ceil(t/256)*(r+1)]])c(e,i,a,H)}function W(e,t,n,r,i){for(let[a,s]of[[`basin metadata`,r*5],[`basin sum words`,r*9],[`histogram sum words`,r*i*3],[`profile state`,n*4]])o(e.device,t,a,s*4,`reduce grid size, basinCount or histogramBins`)}function G(e,t){let{id:r,cellCount:i,basinCount:a,histogramBins:o,isUniform:s,area:c,declarations:l,inputs:u}=t,d=`GPUTerrainCatchmentSummary`,p=Math.ceil(i/256),m=n(e,`${r}-basin-metadata`,`uint32`,a*5),h=n(e,`${r}-basin-sums`,`uint32`,a*9),g=n(e,`${r}-histogram-sums`,`uint32`,a*o*3),b=_(i),S=`${v}
fn getElevationKey(value: f32) -> u32 {
 let bits = bitcast<u32>(select(value, 0.0, value == 0.0));
 return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}
fn getElevationFromKey(key: u32) -> f32 {
 return bitcast<f32>(select(~key, key ^ 0x80000000u, (key & 0x80000000u) != 0u));
}`,C=(e,t)=>({name:e,view:t,type:`atomic<u32>`,access:`read_write`});return[f(e,{id:`${r}-reduction-clear`,operation:d,invocationCount:Math.max(m.length,h.length,g.length),bindings:[x(`metadata`,m,`read_write`),x(`sums`,h,`read_write`),x(`histogram`,g,`read_write`)],body:`if (index < ${m.length}u) { metadata[metadataOffset + index] = select(0u, 0xffffffffu, index % 5u == 0u); }
if (index < ${h.length}u) { sums[sumsOffset + index] = 0u; }
if (index < ${g.length}u) { histogram[histogramOffset + index] = 0u; }`}),f(e,{id:`${r}-metadata-tiles`,operation:d,invocationCount:p,bindings:[...u,x(`order`,t.order),C(`metadata`,m)],declarations:`${l}\n${S}
fn publishMetadata(basin: u32, lower: u32, upper: u32, exponents: vec3<u32>) {
 if (basin >= ${a}u) { return; }
 let offset = metadataOffset + basin * 5u;
 atomicMin(&metadata[offset], lower); atomicMax(&metadata[offset + 1u], upper);
 atomicMax(&metadata[offset + 2u], exponents.x); atomicMax(&metadata[offset + 3u], exponents.y); atomicMax(&metadata[offset + 4u], exponents.z);
}`,body:`var basin = ${a}u; var lower = 0xffffffffu; var upper = 0u; var exponents = vec3<u32>(0u);
for (var local = 0u; local < 256u; local++) {
 let entry = index * 256u + local; if (entry >= ${i}u) { break; }
 let cell = order[orderOffset + entry]; let nextBasin = basins[basinsOffset + cell]; let value = elevation[elevationOffset + cell];
 if (nextBasin >= ${a}u || !isFiniteValue(value)) { break; }
 if (nextBasin != basin) { publishMetadata(basin, lower, upper, exponents); basin = nextBasin; lower = 0xffffffffu; upper = 0u; exponents = vec3<u32>(0u); }
 let key = getElevationKey(value); lower = min(lower, key); upper = max(upper, key);
 exponents = max(exponents, vec3<u32>(getFixedPointExponentBits(value), ${s?`0u`:`getFixedPointExponentBits(getGroundCellArea(cell))`}, getFixedPointExponentBits(getStreamEdgeLength(cell))));
}
publishMetadata(basin, lower, upper, exponents);`}),f(e,{id:`${r}-sum-tiles`,operation:d,invocationCount:p*(o+1),bindings:[...u,x(`order`,t.order),x(`metadata`,m),C(`sums`,h),C(`histogram`,g)],declarations:`${l}\n${S}
${y(`sums`)}
${y(`histogram`)}
fn publishSums(basin: u32, lane: u32, elevationSum: vec3<u32>, areaSum: vec3<u32>, lengthSum: vec3<u32>, belowCount: u32) {
 if (basin >= ${a}u) { return; }
 if (lane == 0u) { addFixedPointToSums(basin * 3u, elevationSum); addFixedPointToSums(basin * 3u + 1u, areaSum); addFixedPointToSums(basin * 3u + 2u, lengthSum); }
 else { ${s?`atomicAdd(&histogram[histogramOffset + (basin * ${o}u + lane - 1u) * 3u], belowCount);`:`addFixedPointToHistogram(basin * ${o}u + lane - 1u, areaSum);`} }
}`,body:`let tile = index / ${o+1}u; let lane = index % ${o+1}u;
var basin = ${a}u; var elevationSum = vec3<u32>(0u); var areaSum = vec3<u32>(0u); var lengthSum = vec3<u32>(0u); var belowCount = 0u;
for (var local = 0u; local < 256u; local++) {
 let entry = tile * 256u + local; if (entry >= ${i}u) { break; }
 let cell = order[orderOffset + entry]; let nextBasin = basins[basinsOffset + cell]; let value = elevation[elevationOffset + cell];
 if (nextBasin >= ${a}u || !isFiniteValue(value)) { break; }
 if (nextBasin != basin) { publishSums(basin, lane, elevationSum, areaSum, lengthSum, belowCount); basin = nextBasin; elevationSum = vec3<u32>(0u); areaSum = vec3<u32>(0u); lengthSum = vec3<u32>(0u); belowCount = 0u; }
 let offset = metadataOffset + basin * 5u;
 let areaUnit = getFixedPointUnitExponent(metadata[offset + 3u], ${b}u);
 if (lane == 0u) {
  elevationSum = addFixedPoint(elevationSum, quantizeFixedPoint(value, getFixedPointUnitExponent(metadata[offset + 2u], ${b}u)));
  ${s?``:`areaSum = addFixedPoint(areaSum, quantizeFixedPoint(getGroundCellArea(cell), areaUnit));`}
  lengthSum = addFixedPoint(lengthSum, quantizeFixedPoint(getStreamEdgeLength(cell), getFixedPointUnitExponent(metadata[offset + 4u], ${b}u)));
 } else {
  let lower = getElevationFromKey(metadata[offset]); let upper = getElevationFromKey(metadata[offset + 1u]);
  let threshold = lower + (upper - lower) * f32(lane) / ${o}.0;
  if (value <= threshold || lane == ${o}u) { ${s?`belowCount++;`:`areaSum = addFixedPoint(areaSum, quantizeFixedPoint(getGroundCellArea(cell), areaUnit));`} }
 }
}
publishSums(basin, lane, elevationSum, areaSum, lengthSum, belowCount);`}),f(e,{id:`${r}-statistics`,operation:d,invocationCount:a,bindings:[x(`metadata`,m),x(`sums`,h),x(`ranges`,t.ranges),x(`statistics`,t.statistics,`read_write`)],declarations:`${E}\n${S}
fn loadSum(slot: u32, exponent: u32) -> f32 {
 let offset = sumsOffset + slot * 3u;
 return getFixedPointFloat(vec3<u32>(sums[offset], sums[offset + 1u], sums[offset + 2u]), getFixedPointUnitExponent(exponent, ${b}u));
}`,body:`let sampleCount = ranges[rangesOffset + index + 1u] - ranges[rangesOffset + index];
let offset = metadataOffset + index * 5u;
let sum = loadSum(index * 3u, metadata[offset + 2u]);
let streamLength = loadSum(index * 3u + 2u, metadata[offset + 4u]);
let area = ${s?`f32(sampleCount) * ${c}`:`loadSum(index * 3u + 1u, metadata[offset + 3u])`};
let destination = statisticsOffset + index * 6u;
statistics[destination] = area; statistics[destination + 1u] = select(getNaN(), sum / f32(max(sampleCount, 1u)), sampleCount > 0u);
statistics[destination + 2u] = select(getNaN(), getElevationFromKey(metadata[offset]), sampleCount > 0u);
statistics[destination + 3u] = select(getNaN(), getElevationFromKey(metadata[offset + 1u]), sampleCount > 0u);
statistics[destination + 4u] = streamLength; statistics[destination + 5u] = select(getNaN(), streamLength / max(area, 1e-30), area > 0.0);`}),f(e,{id:`${r}-hypsometry`,operation:d,invocationCount:a*o,bindings:[x(`metadata`,m),x(`histogram`,g),x(`hypsometry`,t.hypsometry,`read_write`)],declarations:v,body:`let offset = histogramOffset + index * 3u;
hypsometry[hypsometryOffset + index] = ${s?`f32(histogram[offset]) * ${c}`:`getFixedPointFloat(vec3<u32>(histogram[offset], histogram[offset + 1u], histogram[offset + 2u]), getFixedPointUnitExponent(metadata[metadataOffset + (index / ${o}u) * 5u + 3u], ${b}u))`};`})]}function K(e){return[e.statistics,e.hypsometry,e.profiles,e.profileStatus,...A(e.status)]}var q=class{props;id;constructor(t){this.props=t,l(t.id??`terrain-catchment-summary`,t,{elevation:{required:!0,viewType:`data`,formats:[`float32`]},validity:{required:!1,viewType:`data`,formats:[`uint32`]},basinIds:{required:!0,viewType:`data`,formats:[`uint32`]},streams:{required:!0,viewType:`data`,formats:[`uint32`]},flowDirections:{required:!0,viewType:`data`,formats:[`uint32`]},"output.statistics":{required:!0,viewType:`data`,formats:[`float32`]},"output.hypsometry":{required:!0,viewType:`data`,formats:[`float32`]},"output.profiles":{required:!0,viewType:`data`,formats:[`float32`]},"output.profileStatus":{required:!0,viewType:`data`,formats:[`uint32`]},"output.status.converged":{required:!1,viewType:`data`,formats:[`uint32`]},"output.status.invalidCount":{required:!1,viewType:`data`,formats:[`uint32`]},"output.status.iterationLimitReached":{required:!1,viewType:`data`,formats:[`uint32`]}}),this.id=t.id??`terrain-catchment-summary`;let n=g(this.id,t.grid);d(this.id,t.cellSizeMode),O(this.id,t.directionEncoding),a(this.id,t.grid,t.cellSizeMode),u(this.id,`basinCount`,t.basinCount),u(this.id,`histogramBins`,t.histogramBins),u(this.id,`maximumSteps`,t.maximumSteps??n),U(this.id,n,t.basinCount,t.histogramBins),e(this.id,Math.abs(t.grid.affine[0]*t.grid.affine[4]-t.grid.affine[1]*t.grid.affine[3])>0,`grid affine must have a nonzero determinant`),s(this.id,`elevation`,t.elevation,n),s(this.id,`basinIds`,t.basinIds,n),s(this.id,`streams`,t.streams,n),s(this.id,`flowDirections`,t.flowDirections,n),D(this.id,t.validity,n),s(this.id,`output.statistics`,t.output.statistics,t.basinCount*6),s(this.id,`output.hypsometry`,t.output.hypsometry,t.basinCount*t.histogramBins),s(this.id,`output.profiles`,t.output.profiles,n*3),s(this.id,`output.profileStatus`,t.output.profileStatus,n),S(this.id,{...t.output.status}),T(this.id,[t.elevation,t.basinIds,t.streams,t.flowDirections,...t.validity?[t.validity]:[]],K(t.output),[{writes:[t.output.statistics]},{writes:[t.output.hypsometry]},{reads:[...t.validity?[]:[t.elevation],t.basinIds,t.streams,t.flowDirections],writes:[t.output.profiles,t.output.profileStatus]},...A(t.output.status).map(e=>({reads:e===t.output.status?.invalidCount?[t.output.profileStatus]:[],writes:[e]}))])}getCommandNodes(e){let{id:t,props:a}=this,o=a.elevation.length;C(t,e,[a.elevation,...a.validity?[a.validity]:[],a.basinIds,a.streams,a.flowDirections,...K(a.output)]),W(e,t,o,a.basinCount,a.histogramBins);let s=b(e,{id:t,operation:`GPUTerrainCatchmentSummary`,values:a.elevation,validity:a.validity}),c=s.values,l=(a.cellSizeMode??`uniform`)===`uniform`,u=p(Math.abs(a.grid.affine[0]*a.grid.affine[4]-a.grid.affine[1]*a.grid.affine[3])),d=`${k(a.grid.width,a.grid.height,a.directionEncoding)}\n${E}
${w(a.grid,a.cellSizeMode)}
fn edgeLength(cell: u32, receiver: u32) -> f32 { return getGroundEdgeLength(cell, receiver); }
fn isStreamWord(word: u32) -> bool { return word != 0u && word < UNRESOLVED_DIRECTION; }
fn getCellReceiver(cell: u32) -> u32 { return getFlowReceiver(cell, getFlowDirectionCode(directions[directionsOffset + cell])); }
// Length of the stream edge leaving 'cell', 0 when the cell or its receiver is not a stream cell.
fn getStreamEdgeLength(cell: u32) -> f32 {
 let receiver = getCellReceiver(cell);
 if (isStreamWord(streams[streamsOffset + cell]) && receiver != NO_CELL && isStreamWord(streams[streamsOffset + receiver]) && isFiniteValue(elevation[elevationOffset + receiver])) { return edgeLength(cell, receiver); }
 return 0.0;
}`,g=[x(`elevation`,c),x(`basins`,a.basinIds),x(`streams`,a.streams),x(`directions`,a.flowDirections)],_=n(e,`${t}-keys`,`uint32`,o),v=n(e,`${t}-cells`,`uint32`,o),y=n(e,`${t}-sorted-keys`,`uint32`,o),S=n(e,`${t}-order`,`uint32`,o),T=n(e,`${t}-ranges`,`uint32`,a.basinCount+1),D=[0,1].map(r=>n(e,`${t}-profiles-${r}`,`uint32`,o*4)),O=a.output.status?.iterationLimitReached?n(e,`${t}-profile-limit-flags`,`uint32`,o):void 0,A=n(e,`${t}-profile-limit-count`,`uint32`,1),M=[...s.nodes,f(e,{id:`${t}-basin-keys`,operation:`GPUTerrainCatchmentSummary`,invocationCount:o,declarations:E,bindings:[x(`elevation`,c),x(`basins`,a.basinIds),x(`keys`,_,`read_write`),x(`cells`,v,`read_write`)],body:`let basin = basins[basinsOffset + index]; keys[keysOffset + index] = select(${a.basinCount}u, basin, basin < ${a.basinCount}u && isFiniteValue(elevation[elevationOffset + index])); cells[cellsOffset + index] = index;`}),...new r({id:`${t}-basin-sort`,keys:_,values:v,outputKeys:y,outputValues:S,keyBits:h(a.basinCount)}).getCommandNodes(e),m(e,{id:`${t}-ranges`,operation:`GPUTerrainCatchmentSummary`,segmentCount:a.basinCount,sortedKeys:y,segmentOffsets:T}),...G(e,{id:t,cellCount:o,basinCount:a.basinCount,histogramBins:a.histogramBins,isUniform:l,area:u,declarations:d,inputs:g,order:S,ranges:T,statistics:a.output.statistics,hypsometry:a.output.hypsometry}),f(e,{id:`${t}-profile-seeds`,operation:`GPUTerrainCatchmentSummary`,invocationCount:o,declarations:d,bindings:[...g,x(`state`,D[0],`read_write`)],body:`var parent = NO_CELL; var distance = 0.0; var steps = 0u; var result = 2u;
let code = getFlowDirectionCode(directions[directionsOffset + index]);
if (isFiniteValue(elevation[elevationOffset + index]) && isStreamWord(streams[streamsOffset + index])) {
 if (code == 0u) { result = 1u; } else {
  let receiver = getFlowReceiver(index, code);
  if (receiver != NO_CELL && isFiniteValue(elevation[elevationOffset + receiver]) && streams[streamsOffset + receiver] < UNRESOLVED_DIRECTION) {
   if (streams[streamsOffset + receiver] == 0u) { result = 1u; }
   else { parent = receiver; distance = edgeLength(index, receiver); steps = 1u; }
  }
 }
}
state[stateOffset + index * 4u] = parent; state[stateOffset + index * 4u + 1u] = bitcast<u32>(distance);
state[stateOffset + index * 4u + 2u] = steps; state[stateOffset + index * 4u + 3u] = result;`})],N=Math.ceil(Math.log2(Math.max(o,1)));for(let n=0;n<N;n++)M.push(f(e,{id:`${t}-profile-jump-${n}`,operation:`GPUTerrainCatchmentSummary`,invocationCount:o,bindings:[x(`previous`,D[n%2]),x(`next`,D[(n+1)%2],`read_write`)],body:`let offset = previousOffset + index * 4u; let destination = nextOffset + index * 4u;
for (var component = 0u; component < 4u; component++) { next[destination + component] = previous[offset + component]; }
let parent = previous[offset];
if (parent != 0xffffffffu) {
 let ancestor = previousOffset + parent * 4u;
 next[destination] = previous[ancestor];
 next[destination + 1u] = bitcast<u32>(bitcast<f32>(previous[offset + 1u]) + bitcast<f32>(previous[ancestor + 1u]));
 next[destination + 2u] = min(${o}u, previous[offset + 2u] + previous[ancestor + 2u]);
 next[destination + 3u] = previous[ancestor + 3u];
}`}));return M.push(f(e,{id:`${t}-profiles`,operation:`GPUTerrainCatchmentSummary`,invocationCount:o,declarations:d,bindings:[...g,x(`state`,D[N%2]),x(`profiles`,a.output.profiles,`read_write`),x(`status`,a.output.profileStatus,`read_write`),...O?[x(`limitFlags`,O,`read_write`)]:[]],body:`let center = elevation[elevationOffset + index]; let offset = stateOffset + index * 4u;
let distance = bitcast<f32>(state[offset + 1u]); var gradient = 0.0;
var result = select(2u, 1u, state[offset] == NO_CELL && state[offset + 3u] == 1u && state[offset + 2u] < ${a.maximumSteps??o}u && isFiniteValue(distance));
if (!isFiniteValue(center) || basins[basinsOffset + index] >= ${a.basinCount}u) { result = 0u; }
else if (!isStreamWord(streams[streamsOffset + index])) { result = select(0u, 2u, streams[streamsOffset + index] >= UNRESOLVED_DIRECTION); }
let receiver = getCellReceiver(index);
if (receiver != NO_CELL && isStreamWord(streams[streamsOffset + receiver])) { gradient = (center - elevation[elevationOffset + receiver]) / edgeLength(index, receiver); }
status[statusOffset + index] = result;
${O?`let eligible = isFiniteValue(center) && basins[basinsOffset + index] < ${a.basinCount}u && isStreamWord(streams[streamsOffset + index]);
let exhausted = state[offset] != NO_CELL || (state[offset + 3u] == 1u && state[offset + 2u] >= ${a.maximumSteps??o}u);
limitFlags[limitFlagsOffset + index] = u32(result == 2u && eligible && exhausted);`:``}
profiles[profilesOffset + index * 3u] = select(getNaN(), distance, result == 1u);
profiles[profilesOffset + index * 3u + 1u] = center;
profiles[profilesOffset + index * 3u + 2u] = select(getNaN(), gradient, result == 1u);`})),O&&M.push(...i(e,{id:`${t}-profile-limit-count`,operation:`GPUTerrainCatchmentSummary`,values:O,count:o,condition:`value != 0u`,output:A})),M.push(...j(e,{id:t,operation:`GPUTerrainCatchmentSummary`,states:a.output.profileStatus,status:a.output.status,iterationLimitReached:{source:A,expression:`u32(source[sourceOffset] != 0u)`}})),M}},J=8,Y=[.05,.06,.95,.5],X=[[.95,.55,.2],[.3,.7,.95],[.55,.85,.4],[.9,.4,.65],[.75,.65,.95],[.95,.85,.3],[.3,.85,.75],[.85,.45,.4]],Z=[.84,.28],Q=[[0,0,0,0],[1,1,1,.9]];function $(e){let t=[...e].sort((e,t)=>e-t);return t[Math.floor(t.length/2)]??0}var ee=P({parameters:I,caption:`Hypsometric histogram of every basin: how much of its area lies at each elevation.`,createInputs:async e=>{let t=await B(e),n=new Uint32Array(J);for(let e=0;e<J;e++)n[e]=L(t,.05+.125*e);return{...t,world:e.world,pourPoints:n,focus:{basin:-1,key:``}}},build(e,n,r){let i=z(e,n);i.writeStreamThreshold(25);let a=Math.round(r.histogramBins),o=e.allocate(`pour-points`,`uint32`,J),s=e.allocate(`basins`,`uint32`,n.cellCount);e.graph.add(new M({grid:n.grid,flowDirections:i.flowDirections.view,pourPoints:o.view,output:{labels:s.view}}));let c=e.allocate(`hypsometry`,`float32`,J*a);e.graph.add(new q({grid:n.grid,elevation:i.filledElevation.view,basinIds:s.view,basinCount:J,streams:i.streams.view,flowDirections:i.flowDirections.view,histogramBins:a,output:{statistics:e.allocate(`statistics`,`float32`,48).view,hypsometry:c.view,profiles:e.allocate(`profiles`,`float32`,n.cellCount*3).view,profileStatus:e.allocate(`profile-status`,`uint32`,n.cellCount).view}}));let l=e.allocate(`focus-mask`,`uint32`,n.cellCount),u=e.upload(`baseline`,`float32x4`,Float32Array.of(Y[0]*n.world.width,Y[1]*n.world.height,Y[2]*n.world.width,Y[1]*n.world.height));return{outputs:{terrainContext:N(e,n.detail),basins:s,hypsometry:c,focusMask:l,baseline:u},update:e=>{let r=new Uint32Array(J).fill(t);r.set(n.pourPoints.subarray(0,Math.round(e.pourPointCount))),o.write(r)}}},rebuildOn:[`histogramBins`],async afterRun({outputs:e,values:t,upload:n}){let r=await e.hypsometry.buffer.readAsync(),i=new Float32Array(r.buffer.slice(r.byteOffset,r.byteOffset+r.byteLength)),a=Math.round(t.histogramBins),o=Math.round(t.pourPointCount),s=1;for(let e=0;e<o*a;e++)Number.isFinite(i[e])&&(s=Math.max(s,i[e]));return{groups:Array.from({length:o},(e,t)=>{let r=new Float32Array(o*a);for(let e=0;e<a;e++){let n=i[t*a+e];r[t*a+e]=Number.isFinite(n)?n:0}return n(`basin-${t}-bars`,`float32`,r)}),maximum:s}},interaction:{kind:`probe`,hint:`hover a basin`,rest:Z,resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=a(n.basins);if(!o)return{};let s=Math.round(r.pourPointCount),c=F(Y,i,e.x,e.y),l=Math.hypot(e.unitX-Z[0],e.unitY-Z[1])<.003,u=-1;if(l)u=-1;else if(c.isInside)u=Math.min(s-1,Math.floor(c.u*s));else{let n=o[V(t,i,e.x,e.y).index];n<s&&(u=n)}let d=`${u}:${s}:${o.length}`;if(d!==t.focus.key){t.focus={basin:u,key:d};let e=new Uint32Array(t.cellCount);for(let n=0;n<t.cellCount;n++)u>=0&&o[n]===u&&(e[n]=1);n.focusMask.write(e)}if(u<0)return{focus:-1,spotlight:null,readout:`${s} basins`};let f=[],p=0,m=[0,0];for(let e=0;e<t.cellCount;e++){if(o[e]!==u)continue;p++,f.push(t.elevation[e]);let n=R(t,t.world,e);m=[m[0]+n[0],m[1]+n[1]]}return{focus:u,spotlight:null,readout:`basin ${u+1} · ${p.toLocaleString(`en-US`)} cells · median elevation ${$(f).toFixed(2)}`}}},draw:({inputs:e,outputs:t,extra:n,interaction:r})=>[t.terrainContext,{layer:`raster`,values:t.basins,columns:e.columns,rows:e.rows,categories:X,alpha:r.focus===void 0||r.focus===-1?.8:.5},{layer:`raster`,values:t.focusMask,columns:e.columns,rows:e.rows,categories:Q,alpha:.55},{layer:`lines`,context:!0,segments:t.baseline,radius:1,color:[1,1,1,.5]},...n.groups.map((e,t)=>({layer:`chart`,kind:`bars`,values:e,range:[0,n.maximum*1.05],color:[...X[t],r.focus===void 0||r.focus===-1||r.focus===t?1:.35],rectangle:Y}))]});export{ee as default};