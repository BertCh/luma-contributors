import{d as e,h as t}from"./construction-snapshot-DoJVhTks.js";import{o as n,s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as i}from"./gpu-contributor-utils-OuVhDNj4.js";function a(a,o,s,c){let l=s.grid.width*s.grid.height,u=s.maximumIterations??Math.ceil(Math.log2(l))+1,d=e(a,`${o}-forest-components`,`uint32`,l),f=e(a,`${o}-forest-costs`,`uint32`,l),p=e(a,`${o}-forest-edges`,`uint32`,l),m=e(a,`${o}-forest-parent-first`,`uint32`,l),h=e(a,`${o}-forest-parent-second`,`uint32`,l),g=e(a,`${o}-forest-active`,`uint32`,1),_=`GPURasterWatershedSegmentation`,v=n(a,{id:`${o}-forest-dispatch`,operation:_,shapes:[[l]]}),y=(e,t,n=`read`,r=`u32`)=>({name:e,view:t,access:n,type:r});for(let e of[d,f,p,m,h,g,v.view,c.storage.values,c.validity,s.markers,s.output.labels,s.output.status.converged])i(a.device,o,`binding`,t(e).size,`split the raster`);let b=`const WIDTH: u32 = ${s.grid.width}u;
const HEIGHT: u32 = ${s.grid.height}u;
const NONE: u32 = 0xffffffffu;
// Four forward directions: right, down-left, down, down-right.
fn edgeTarget(source: u32, direction: u32) -> u32 {
  let column = source % WIDTH; let row = source / WIDTH;
  if (direction == 0u) { return select(NONE, source + 1u, column + 1u < WIDTH); }
  if (row + 1u >= HEIGHT) { return NONE; }
  if (direction == 1u) { return select(NONE, source + WIDTH - 1u, column > 0u); }
  if (direction == 2u) { return source + WIDTH; }
  return select(NONE, source + WIDTH + 1u, column + 1u < WIDTH);
}
fn costKey(value: f32) -> u32 {
  // Signed zero is one elevation; negative finite floats must sort before nonnegative floats.
  let bits = bitcast<u32>(select(value, 0.0, value == 0.0));
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}`,x=[y(`elevation`,c.storage.values,`read`,`f32`),y(`validity`,c.validity),y(`markers`,s.markers),y(`component`,d)],S=e=>`
if (validity[validityOffset + index] == 0u || markers[markersOffset + index] >= 0xfffffffeu) { return; }
let first = component[componentOffset + index];
for (var direction = 0u; direction < 4u; direction++) {
  ${s.connectivity===8?``:`if (direction == 1u || direction == 3u) { continue; }`}
  let neighbor = edgeTarget(index, direction);
  if (neighbor == NONE) { continue; }
  if (validity[validityOffset + neighbor] == 0u || markers[markersOffset + neighbor] >= 0xfffffffeu) { continue; }
  let second = component[componentOffset + neighbor];
  if (first == second) { continue; }
  let edge = index * 4u + direction;
  let cost = costKey(max(elevation[elevationOffset + index], elevation[elevationOffset + neighbor]));
  ${e}
}`,C=[r(a,{id:`${o}-forest-initialize`,operation:_,variant:`forest-initialize`,invocationCount:l,bindings:[y(`component`,d,`read_write`),y(`bestCost`,f,`read_write`),y(`bestEdge`,p,`read_write`),y(`roundState`,g,`read_write`),y(`converged`,s.output.status.converged,`read_write`)],body:`component[componentOffset + index] = index;
bestCost[bestCostOffset + index] = 0xffffffffu;
bestEdge[bestEdgeOffset + index] = 0xffffffffu;
if (index == 0u) { roundState[roundStateOffset] = 1u; converged[convergedOffset] = 1u; }`})];for(let e=0;e<u;e++){let t=`${o}-forest-round-${e}`;C.push(r(a,{id:`${t}-gate`,operation:_,variant:`forest-gate`,invocationCount:1,bindings:[y(`roundState`,g,`read_write`),v.binding],body:`if (roundState[roundStateOffset] != 0u) { ${v.armWGSL} } else { ${v.disarmWGSL} }
roundState[roundStateOffset] = 0u;`}),r(a,{id:`${t}-cost`,operation:_,variant:`forest-cost`,invocationCount:l,...v.getGate(0),declarations:b,bindings:[...x,y(`bestCost`,f,`read_write`,`atomic<u32>`),y(`roundState`,g,`read_write`,`atomic<u32>`)],body:S(`if (markers[markersOffset + first] == 0u) {
  atomicMin(&bestCost[bestCostOffset + first], cost); atomicStore(&roundState[roundStateOffset], 1u);
}
if (markers[markersOffset + second] == 0u) {
  atomicMin(&bestCost[bestCostOffset + second], cost); atomicStore(&roundState[roundStateOffset], 1u);
}`)}),r(a,{id:`${t}-edge`,operation:_,variant:`forest-edge`,invocationCount:l,...v.getGate(0),declarations:b,bindings:[...x,y(`bestCost`,f),y(`bestEdge`,p,`read_write`,`atomic<u32>`)],body:S(`if (markers[markersOffset + first] == 0u && bestCost[bestCostOffset + first] == cost) {
  atomicMin(&bestEdge[bestEdgeOffset + first], edge);
}
if (markers[markersOffset + second] == 0u && bestCost[bestCostOffset + second] == cost) {
  atomicMin(&bestEdge[bestEdgeOffset + second], edge);
}`)}),r(a,{id:`${t}-hook`,operation:_,variant:`forest-hook`,invocationCount:l,...v.getGate(0),declarations:b,bindings:[y(`component`,d),y(`bestEdge`,p),y(`parent`,m,`read_write`)],body:`var parentIndex = index;
let edge = bestEdge[bestEdgeOffset + index];
if (component[componentOffset + index] == index && edge != NONE) {
  let source = edge / 4u;
  let first = component[componentOffset + source];
  let second = component[componentOffset + edgeTarget(source, edge % 4u)];
  parentIndex = select(first, second, first == index);
  if (bestEdge[bestEdgeOffset + parentIndex] == edge && index < parentIndex) { parentIndex = index; }
}
parent[parentOffset + index] = parentIndex;`}));let n=m,i=h;for(let e=0;e<Math.ceil(Math.log2(l));e++)C.push(r(a,{id:`${t}-jump-${e}`,operation:_,variant:`forest-jump`,invocationCount:l,...v.getGate(0),bindings:[y(`source`,n),y(`destination`,i,`read_write`)],body:`destination[destinationOffset + index] = source[sourceOffset + source[sourceOffset + index]];`})),[n,i]=[i,n];C.push(r(a,{id:`${t}-relabel`,operation:_,variant:`forest-relabel`,invocationCount:l,...v.getGate(0),bindings:[y(`parent`,n),y(`component`,d,`read_write`),y(`bestCost`,f,`read_write`),y(`bestEdge`,p,`read_write`)],body:`component[componentOffset + index] = parent[parentOffset + component[componentOffset + index]];
bestCost[bestCostOffset + index] = 0xffffffffu;
bestEdge[bestEdgeOffset + index] = 0xffffffffu;`}))}return C.push(r(a,{id:`${o}-forest-validate`,operation:_,variant:`forest-validate`,invocationCount:l,declarations:b,bindings:[...x,y(`converged`,s.output.status.converged,`read_write`,`atomic<u32>`)],body:S(`if (markers[markersOffset + first] == 0u || markers[markersOffset + second] == 0u) {
  atomicStore(&converged[convergedOffset], 0u);
}`)}),r(a,{id:`${o}-forest-publish`,operation:_,variant:`forest-publish`,invocationCount:l,bindings:[y(`component`,d),y(`validity`,c.validity),y(`markers`,s.markers),y(`converged`,s.output.status.converged),y(`labels`,s.output.labels,`read_write`)],body:`let marker = markers[markersOffset + index];
var label = 0u;
if (validity[validityOffset + index] != 0u && marker < 0xfffffffeu) {
  label = markers[markersOffset + component[componentOffset + index]];
  if (converged[convergedOffset] == 0u && marker == 0u) { label = 0xfffffffeu; }
}
labels[labelsOffset + index] = label;`})),C}export{a as t};