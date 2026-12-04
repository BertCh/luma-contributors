import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,s as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{j as r}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as i,n as a,r as o,s}from"./iteration-gate-nodes-BSiTEyn-.js";var c=[`esri`,`whitebox`,`taudem`];function l(t,n){e(t,n===void 0||c.includes(n),`directionEncoding must be 'esri', 'whitebox' or 'taudem' (got ${String(n)})`)}function u(e){switch(e){case`esri`:return`fn getFlowDirectionCode(word: u32) -> u32 { return word; }`;case`whitebox`:return`fn getFlowDirectionCode(word: u32) -> u32 {
  if (word == 0u || word >= UNRESOLVED_DIRECTION) { return word; }
  if (word > 128u || (word & (word - 1u)) != 0u) { return INVALID_DIRECTION_CODE; }
  return select(word >> 1u, 128u, word == 1u);
}`;case`taudem`:return`fn getFlowDirectionCode(word: u32) -> u32 {
  if (word == 0u || word >= UNRESOLVED_DIRECTION) { return word; }
  if (word > 8u) { return INVALID_DIRECTION_CODE; }
  return 1u << ((9u - word) % 8u);
}`}}function d(e,t,n=`esri`){return`
const GRID_WIDTH: u32 = ${e}u;
const GRID_HEIGHT: u32 = ${t}u;
const NO_CELL: u32 = 0xffffffffu;
// GPU_TERRAIN_FLOW_UNRESOLVED: a valid cell whose direction is unknown. It has no receiver but is
// not a terminal cell, so consumers must not read it as an outlet or a sink.
const UNRESOLVED_DIRECTION: u32 = 0xfffffffeu;
// A direction word outside the contributor's encoding: nonzero and without a receiver.
const INVALID_DIRECTION_CODE: u32 = 0x100u;

${u(n)}

fn getFlowReceiver(cell: u32, code: u32) -> u32 {
  if (code == 0u || code > 128u || (code & (code - 1u)) != 0u) { return NO_CELL; }
  var columnOffsets = array<i32, 8>(1, 1, 0, -1, -1, -1, 0, 1);
  var rowOffsets = array<i32, 8>(0, 1, 1, 1, 0, -1, -1, -1);
  let direction = firstTrailingBit(code);
  let column = i32(cell % GRID_WIDTH) + columnOffsets[direction];
  let row = i32(cell / GRID_WIDTH) + rowOffsets[direction];
  if (column < 0 || row < 0 || column >= i32(GRID_WIDTH) || row >= i32(GRID_HEIGHT)) {
    return NO_CELL;
  }
  return u32(row) * GRID_WIDTH + u32(column);
}`}function f(e){switch(e.kind){case`none`:return{declarations:`fn isStopCell(cell: u32, code: u32) -> bool { return false; }`};case`streams`:return{binding:{name:`stops`,view:e.streams,type:`u32`,access:`read`},declarations:`fn isStopCell(cell: u32, code: u32) -> bool {
  return code != NO_CELL && stops[stopsOffset + cell] != 0u;
}`};case`markers`:return{binding:{name:`stops`,view:e.markers,type:`u32`,access:`read`},declarations:`fn isStopCell(cell: u32, code: u32) -> bool {
  return stops[stopsOffset + cell] != NO_CELL;
}`}}}function p(e,r){let c=r.width*r.height,l=i(e,`${r.id}-pointer`,r.operation,c),u=f(r.stops),p=r.stableRounds?t(e,`${r.id}-previous-pointer`,`uint32`,c):void 0,h=d(r.width,r.height,r.directionEncoding),g=[{name:`flowDirections`,view:r.flowDirections,type:`u32`,access:`read`},...u.binding?[u.binding]:[],{name:`pointer`,view:r.pointer,type:`u32`,access:`read_write`}],_=[n(e,{id:`${r.id}-pointer-init`,operation:r.operation,variant:`pointer-init`,bindings:g,invocationCount:c,declarations:`${h}\n${u.declarations}`,body:`let code = getFlowDirectionCode(flowDirections[flowDirectionsOffset + index]);
  var jumpTarget = index;
  if (!isStopCell(index, code)) {
    let receiver = getFlowReceiver(index, code);
    if (receiver != NO_CELL) { jumpTarget = receiver; }
  }
  pointer[pointerOffset + index] = jumpTarget;`}),s(e,{id:`${r.id}-pointer-reset`,operation:r.operation,state:l})],v=[{name:`pointer`,view:r.pointer,type:`atomic<u32>`,access:`read_write`},...p?[{name:`previousPointer`,view:p,type:`u32`,access:`read`}]:[],{name:`status`,view:l.status,type:`atomic<u32>`,access:`read_write`}],y=e=>`let current = ${p?`previousPointer[previousPointerOffset + index]`:`atomicLoad(&pointer[pointerOffset + index])`};
  let next = ${p?`previousPointer[previousPointerOffset + current]`:`atomicLoad(&pointer[pointerOffset + current])`};
  if (next != current) {
    atomicStore(&pointer[pointerOffset + index], next);
    ${e}
  }`,b=new Map,x=a(e,{id:`${r.id}-pointer-round`,gateId:`${r.id}-pointer-gate`,operation:r.operation,state:l,maximumIterations:r.maximumIterations,createRound:({nodeId:t,slotBinding:i,markChangedWGSL:a,condition:o,extraResources:s})=>(p&&b.set(t,n(e,{id:`${t}-snapshot`,operation:r.operation,variant:`pointer-snapshot`,bindings:[{name:`pointer`,view:r.pointer,type:`u32`,access:`read`},{name:`previousPointer`,view:p,type:`u32`,access:`read_write`}],invocationCount:c,body:`previousPointer[previousPointerOffset + index] = pointer[pointerOffset + index];`,condition:o,extraResources:s})),n(e,{id:t,operation:r.operation,variant:`pointer-round`,bindings:[...v,i],invocationCount:c,body:y(a),condition:o,extraResources:s}))});for(let e of x){let t=b.get(e.id);t&&_.push(t),_.push(e)}return(r.converged||r.iterationCount)&&_.push(o(e,{id:`${r.id}-pointer-finalize`,operation:r.operation,state:l,converged:r.converged,iterationCount:r.iterationCount})),r.iterationLimitReached&&_.push(m(e,{id:`${r.id}-pointer-limit`,operation:r.operation,state:l,iterationLimitReached:r.iterationLimitReached})),_}function m(e,t){return n(e,{id:t.id,operation:t.operation,variant:`iteration-limit`,bindings:[{name:`status`,view:t.state.status,type:`u32`,access:`read`},{name:`iterationLimitReached`,view:t.iterationLimitReached,type:`u32`,access:`read_write`}],invocationCount:1,body:`iterationLimitReached[iterationLimitReachedOffset] = 1u - status[statusOffset + 3u];`})}function h(e,t,n,i,a){if(r(n,[i],`${e} ${t}`),n.length!==a)throw Error(`${e} ${t} must contain one value per cell`)}function g(e,t){for(let[n,i]of[[`converged`,t?.converged],[`iterationLimitReached`,t?.iterationLimitReached],[`iterationCount`,t?.iterationCount]])if(i&&(r(i,[`uint32`],`${e} output.status.${n}`),i.length!==1))throw Error(`${e} output.status.${n} must contain one row`)}export{h as a,l as i,m as n,g as o,d as r,p as t};