import{n as e,r as t}from"./analysis-validation-error-CvcPbFHS.js";import{t as n}from"./common-BvC4CAOY.js";import{a as r,n as i}from"./raster-grid-metadata-DO6MhI3g.js";import{n as a}from"./construction-snapshot-DoJVhTks.js";import{c as o,n as s,s as c,u as l}from"./iteration-gate-nodes-BSiTEyn-.js";import{C as u,D as d,N as f,T as p,_ as m,j as h,v as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as _}from"./raster-grid-004g_EJ0.js";import{r as v}from"./raster-kernel-utils-DFXVd3el.js";import{p as y}from"./raster-band-utils-CSuUYOxG.js";import{b,p as x,s as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as C}from"./terrain-flow-tracing-Cf_CPa6a.js";import{a as w,c as T,n as E,o as D,r as O,t as k,u as A}from"./terrain-processing-utils-CjmoxC_q.js";var j=256;function M(e,t=!1){return 6+Number(t)+e+Math.ceil(e/4)}function N(e,t,n,r){for(let[i,a]of[[`state scratch`,n*4],[`iteration status scratch`,16],[`gate slot scratch`,(Math.min(r,4)+1)*j]])u(e.device,t,i,a,`reduce grid dimensions or maximumIterations`)}var P=1024,F={outside:4294967292,owned:4294967293,unavailable:4294967294},I=new WeakMap,L=class{id;props;estimatedCommandNodeCount;constructor(o){let s=a(o,[`id`,`grid`,`fractions`,`values`,`mode`,`edgeLengths`,`cellSizeMode`,`validity`,`maximumIterations`,`maximumWalkLength`,`output`]),c=Object.freeze({...s,grid:i(s.grid),output:s.output&&typeof s.output==`object`?a(s.output,[`values`,`status`,`unresolvedCount`]):s.output});this.props=c,this.id=c.id??`terrain-branching-flow`,p(this.id,c,{fractions:{required:!0,viewType:`data`,formats:[`float32`]},values:{required:!0,viewType:`data`,formats:[`float32`]},edgeLengths:{required:!1,viewType:`data`,formats:[`float32`]},validity:{required:!1,viewType:`data`,formats:[`uint32`]},"output.values":{required:!0,viewType:`data`,formats:[`float32`]},"output.status":{required:!0,viewType:`data`,formats:[`uint32`]},"output.unresolvedCount":{required:!0,viewType:`data`,formats:[`uint32`]}}),e(this.id,`mode`,c.mode,[`transport`,`expected-distance`,`minimum-distance`,`maximum-distance`,`fractional-catchment`]);let u=r(this.id,c.grid);_(this.id,c.cellSizeMode),y(this.id,c.grid,c.cellSizeMode);let d=c.mode!==`transport`&&c.mode!==`fractional-catchment`,v=``;if(d&&!c.edgeLengths)try{v=D(c.grid,c.cellSizeMode,!1)}catch{t(this.id,!1,`grid distance parameters must be representable as finite float32 values`)}I.set(this,v),f(this.id,`fractions`,c.fractions,u*8),f(this.id,`values`,c.values,u),c.edgeLengths&&(f(this.id,`edgeLengths`,c.edgeLengths,u*8),h(c.edgeLengths,[`float32`],this.id)),A(this.id,c.validity,u),f(this.id,`output.values`,c.output.values,u),f(this.id,`output.status`,c.output.status,u),f(this.id,`output.unresolvedCount`,c.output.unresolvedCount,1),l(this.id,`maximumIterations`,c.maximumIterations??n(c.grid.width+c.grid.height,128,1024)),m(this.id,`maximumWalkLength`,c.maximumWalkLength??32,1,P),this.estimatedCommandNodeCount=M(c.maximumIterations??n(c.grid.width+c.grid.height,128,1024),!!c.validity),g(this.id,this.estimatedCommandNodeCount),O(this.id,[c.fractions,c.values,...d&&c.edgeLengths?[c.edgeLengths]:[],...c.validity?[c.validity]:[]],Object.values(c.output),[{writes:[c.output.values,c.output.status]},{reads:[c.output.status],writes:[c.output.unresolvedCount]}])}getCommandNodes(e){return z(e,this).nodes}};function R(e,t,n){return z(e,new L(t),n)}function z(e,r,i){let{props:a,id:l}=r,u=a.values.length;if(N(e,l,u,a.maximumIterations??n(a.grid.width+a.grid.height,128,1024)),i){t(l,a.mode===`transport`,`page requires transport mode`);for(let[e,t,n]of[[`page.state`,i.state,u],[`page.token`,i.token,1],[`page.completion`,i.completion,1]])h(t,[`uint32`],l),f(l,e,t,n);O(l,[a.fractions,a.values,...a.validity?[a.validity]:[],i.state,i.token],[...Object.values(a.output),i.completion])}d(l,e,[a.edgeLengths]),E(l,e,[a.fractions,a.values,...a.mode!==`transport`&&a.mode!==`fractional-catchment`&&a.edgeLengths?[a.edgeLengths]:[],...a.validity?[a.validity]:[],...i?[i.state,i.token,i.completion]:[],...Object.values(a.output)]);let p=w(e,{id:l,operation:`GPUTerrainBranchingFlow`,values:a.values,validity:a.validity}),m=b(e,`${l}-state`,`uint32`,u),g=l===`terrain-branching-flow`&&e.id===`gpu-terrain-terrain-branching-flow`&&x(e),_=o(e,l,`GPUTerrainBranchingFlow`,u,{status:b(e,`${l}-internal-status`,`uint32`,4,{recordedId:g?`${l}-status`:void 0})}),y=`${C(a.grid.width,a.grid.height)}\n${k}`,D=[...p.nodes,S(e,{id:`${l}-initialize`,operation:`GPUTerrainBranchingFlow`,invocationCount:u,bindings:[i?{name:`fractions`,view:a.fractions,type:`u32`,access:`read`}:T(`fractions`,a.fractions),T(`source`,p.values),T(`state`,m,`read_write`),...i?[T(`fixedPageState`,i.state)]:[]],declarations:y,body:`${i?`let pageWord = fixedPageState[fixedPageStateOffset + index];
if (pageWord != ${F.owned}u) {
 state[stateOffset + index] = select(pageWord, ${F.unavailable}u, pageWord == ${F.outside}u);
 return;
}
`:``}var valid = isFiniteValue(source[sourceOffset + index]) && source[sourceOffset + index] >= 0.0;
var total = 0.0;
${i?`var routingMagnitude = 0u;
`:``}for (var direction = 0u; direction < 8u; direction++) {
 ${i?`let fractionWord = fractions[fractionsOffset + index * 8u + direction];
 let magnitude = fractionWord & 0x7fffffffu;
 routingMagnitude |= magnitude;
 valid = valid && magnitude < 0x7f800000u && (fractionWord == magnitude || magnitude == 0u);
 if (magnitude != 0u && fractionWord == magnitude) {
  let receiver = getFlowReceiver(index, 1u << direction);
  if (receiver == NO_CELL || fixedPageState[fixedPageStateOffset + receiver] == ${F.outside}u) { valid = false; }
 }
 let fraction = bitcast<f32>(fractionWord);`:`let fraction = fractions[fractionsOffset + index * 8u + direction];
 valid = valid && isFiniteValue(fraction) && fraction >= 0.0;
 if (fraction > 0.0 && getFlowReceiver(index, 1u << direction) == NO_CELL) { valid = false; }`}
 total += fraction;
}
valid = valid && (${i?`routingMagnitude == 0u`:`total == 0.0`} || abs(total - 1.0) <= 0.00001);
${a.mode===`fractional-catchment`?`valid = valid && source[sourceOffset + index] <= 1.0;`:``}
state[stateOffset + index] = select(0xfffffffeu, 0xffffffffu, valid);`})],A=a.mode===`transport`,j=!A&&a.mode!==`fractional-catchment`,M=j&&a.edgeLengths?[T(`lengths`,a.edgeLengths)]:[],P=`${y}
${I.get(r)}
const WAITING: u32 = 0xffffffffu;
const INVALID: u32 = 0xfffffffeu;
fn tryFinalize(cell: u32) -> bool {
 if (atomicLoad(&state[stateOffset + cell]) != WAITING) { return false; }
var value = ${A?`source[sourceOffset + cell]`:`0.0`};
var ready = true;
var hasReceiver = false;
var minimum = infinity();
for (var direction = 0u; direction < 8u; direction++) {
 let neighbor = getFlowReceiver(cell, 1u << direction);
 if (neighbor == NO_CELL) { continue; }
 let fraction = fractions[fractionsOffset + ${A?`neighbor * 8u + ((direction + 4u) % 8u)`:`cell * 8u + direction`}];
 if (!isFiniteValue(fraction) || fraction < 0.0) { ready = false; continue; }
 if (fraction == 0.0) { continue; }
 hasReceiver = true;
 let bits = atomicLoad(&state[stateOffset + neighbor]);
 ready = ready && bits != WAITING && bits != INVALID;
 let downstream = bitcast<f32>(bits);
 ${j?a.edgeLengths?`let edgeLength = lengths[lengthsOffset + cell * 8u + direction];`:`let edgeLength = getGroundEdgeLength(cell, neighbor);`:``}
 ${A||a.mode===`fractional-catchment`?`value += fraction * downstream;`:`ready = ready && isFiniteValue(edgeLength) && edgeLength >= 0.0;
 ${a.mode===`minimum-distance`?`minimum = min(minimum, downstream + edgeLength);`:a.mode===`maximum-distance`?`value = max(value, downstream + edgeLength);`:`value += fraction * (downstream + edgeLength);`}`}
}
${a.mode===`minimum-distance`?`value = select(0.0, minimum, hasReceiver);`:``}
${a.mode===`fractional-catchment`?`if (!hasReceiver) { value = source[sourceOffset + cell]; }`:``}
ready = ready && isFiniteValue(value);
if (!ready) { return false; }
 loop {
  let exchange = atomicCompareExchangeWeak(&state[stateOffset + cell], WAITING, bitcast<u32>(value));
  if (exchange.exchanged) { return true; }
  if (exchange.old_value != WAITING) { return false; }
 }
 return false;
}`;return D.push(c(e,{id:`${l}-reset`,operation:`GPUTerrainBranchingFlow`,state:_})),D.push(...s(e,{id:`${l}-solve`,operation:`GPUTerrainBranchingFlow`,state:_,maximumIterations:a.maximumIterations??n(a.grid.width+a.grid.height,128,1024),createRound:({nodeId:t,slotBinding:n,markChangedWGSL:r,condition:i,extraResources:o})=>S(e,{id:t,operation:`GPUTerrainBranchingFlow`,variant:a.mode,invocationCount:u,bindings:[T(`fractions`,a.fractions),T(`source`,p.values),{name:`state`,view:m,type:`atomic<u32>`,access:`read_write`},...M,{name:`status`,view:_.status,type:`atomic<u32>`,access:`read_write`},n],declarations:P,condition:i,extraResources:o,body:`var current = index;
var changed = tryFinalize(current);
var published = changed;
for (var step = 0u; step < ${a.maximumWalkLength??32}u && changed; step++) {
 var successor = NO_CELL;
 for (var direction = 0u; direction < 8u; direction++) {
  let neighbor = getFlowReceiver(current, 1u << direction);
  if (neighbor == NO_CELL) { continue; }
  let fraction = fractions[fractionsOffset + ${A?`current * 8u + direction`:`neighbor * 8u + ((direction + 4u) % 8u)`}];
  if (fraction > 0.0 && tryFinalize(neighbor)) { published = true; if (successor == NO_CELL) { successor = neighbor; } }
 }
 current = successor; changed = successor != NO_CELL;
}
if (published) { ${r} }`})})),D.push(S(e,{id:`${l}-publish`,operation:`GPUTerrainBranchingFlow`,invocationCount:u,bindings:[T(`state`,m),T(`values`,a.output.values,`read_write`),T(`status`,a.output.status,`read_write`),...i?[T(`pageToken`,i.token),T(`completion`,i.completion,`read_write`)]:[]],declarations:k,body:`let bits = state[stateOffset + index];
let statusValue = select(select(1u, 0u, bits == 0xfffffffeu), 2u, bits == 0xffffffffu);
status[statusOffset + index] = statusValue;
values[valuesOffset + index] = select(getNaN(), bitcast<f32>(bits), statusValue == 1u);${i?`
if (index == 0u) { completion[completionOffset] = pageToken[pageTokenOffset]; }`:``}`}),...v(e,{id:`${l}-status`,operation:`GPUTerrainBranchingFlow`,values:a.output.status,count:u,condition:`value != 1u`,output:a.output.unresolvedCount})),{nodes:D,iterationStatus:_.status}}export{N as a,M as i,F as n,R as r,L as t};