import{r as e,t}from"./terrain-binding-preflight-BtK0W7sy.js";import{t as n}from"./common-BvC4CAOY.js";import{d as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-scan-DYqXBYCv.js";import{c as a,n as o,r as s,s as c,u as l}from"./iteration-gate-nodes-BSiTEyn-.js";import{o as u,s as d,t as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as p}from"./raster-grid-metadata-DO6MhI3g.js";import{D as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{f as g}from"./raster-band-utils-CSuUYOxG.js";import{c as _,l as v,r as y,s as b,u as x}from"./gpu-terrain-flow-C8mRtIt-.js";import{a as S,i as C,n as w,o as T,r as E}from"./terrain-flow-tracing-Cf_CPa6a.js";var D=`GPUTerrainStreamOrder`,O=class{id;props;maximumIterations;constructor(e){this.id=e.id??`terrain-stream-order`,this.props=e,this.maximumIterations=e.maximumIterations??64;let{id:t}=this,{output:n}=e,r=p(t,e.grid);l(t,`maximumIterations`,this.maximumIterations),C(t,e.directionEncoding),S(t,`flowDirections`,e.flowDirections,`uint32`,r),S(t,`streams`,e.streams,`uint32`,r),S(t,`output.streamOrder`,n.streamOrder,`uint32`,r),T(t,n.status);let i=[n.streamOrder,n.status?.converged,n.status?.iterationLimitReached,n.status?.iterationCount];h(t,i,[e.flowDirections,e.streams]),g(t,i,[])}getCommandNodes(n){e(n,this.id,this.props,{"forest scratch":8*this.props.grid.width*this.props.grid.height<=n.device.limits.maxStorageBufferBindingSize?8*this.props.grid.width*this.props.grid.height:4*this.props.grid.width*this.props.grid.height,"gate table":t(Math.max(this.maximumIterations,4))});let{width:r,height:i}=this.props.grid;return 8*r*i<=n.device.limits.maxStorageBufferBindingSize?this.getTourCommandNodes(n):this.getPullCommandNodes(n)}getTourCommandNodes(e){let{id:t,props:a}=this,{output:o}=a,{width:c,height:l}=a.grid;m(t,e,[a.flowDirections,a.streams,o.streamOrder,o.status?.converged,o.status?.iterationLimitReached,o.status?.iterationCount]);let p=c*l,h=2*p,g=(n,i)=>r(e,`${t}-order-${n}`,`uint32`,i),b=g(`member`,p),S=g(`root-length`,p),C=g(`root-offset`,p),w=g(`position`,h),T=g(`level-status`,4),O=[{name:`flowDirections`,view:a.flowDirections,type:`u32`,access:`read`},{name:`streams`,view:a.streams,type:`u32`,access:`read`}],k=E(c,l,a.directionEncoding),A=`fn isStreamCell(cell: u32) -> bool {
  return streams[streamsOffset + cell] != 0u && flowDirections[flowDirectionsOffset + cell] != NO_CELL;
}

fn getTourParent(cell: u32) -> u32 {
  if (!isStreamCell(cell)) { return NO_CELL; }
  let receiver = getFlowReceiver(cell, getFlowDirectionCode(flowDirections[flowDirectionsOffset + cell]));
  if (receiver == NO_CELL || !isStreamCell(receiver)) { return NO_CELL; }
  return receiver;
}`,j=`${k}
${x(c,l)}
${A}`,M=`${j}
${_}`,N=v(e,{id:t,operation:D,width:c,height:l,declarations:`${k}\n${A}`,parentBindings:O}),P=[{name:`tourSucc`,view:N.successor,type:`u32`,access:`read`},{name:`tourDist`,view:N.distance,type:`u32`,access:`read`}],[F,I]=N.scratch,L=[d(e,{id:`${t}-order-init`,operation:D,variant:`order-tour-init`,bindings:[...O,{name:`order`,view:o.streamOrder,type:`u32`,access:`read_write`},{name:`member`,view:b,type:`u32`,access:`read_write`}],invocationCount:p,declarations:`${k}\n${A}`,body:`let isStream = isStreamCell(index);
  order[orderOffset + index] = select(0u, 1u, isStream);
  member[memberOffset + index] = select(0u, 1u, isStream);`}),...N.nodes,...o.status?.iterationLimitReached?[f(e,{id:`${t}-order-limit`,operation:D,view:o.status.iterationLimitReached,type:`u32`,value:`0u`})]:[],d(e,{id:`${t}-order-root-length`,operation:D,variant:`order-root-length`,bindings:[...O,...P,{name:`rootLength`,view:S,type:`u32`,access:`read_write`}],invocationCount:p,declarations:M,body:`let isRoot = isTourEdgeResolved(2u * index) && getTourParent(index) == TOUR_NONE;
  rootLength[rootLengthOffset + index] = select(0u, tourDist[tourDistOffset + 2u * index] + 1u, isRoot);`}),...new i({id:`${t}-order-root-scan`,input:S,output:C,mode:`exclusive`}).getCommandNodes(e),d(e,{id:`${t}-order-position`,operation:D,variant:`order-position`,bindings:[...O,...P,{name:`rootOffset`,view:C,type:`u32`,access:`read`},{name:`position`,view:w,type:`u32`,access:`read_write`}],invocationCount:h,declarations:M,body:`if (!isTourEdgeResolved(index)) {
    position[positionOffset + index] = TOUR_NONE;
    return;
  }
  let root = tourSucc[tourSuccOffset + index] >> 1u;
  position[positionOffset + index] = rootOffset[rootOffsetOffset + root] +
    tourDist[tourDistOffset + 2u * root] - tourDist[tourDistOffset + index];`})],R=n(31-Math.clz32(Math.max(p,1)),1,32),z=u(e,{id:`${t}-order-level-dispatch`,operation:D,shapes:[[p,256],[h,256]]});L.push(d(e,{id:`${t}-order-level-reset`,operation:D,variant:`order-level-reset`,bindings:[{name:`status`,view:T,type:`u32`,access:`read_write`},z.binding],invocationCount:1,body:`status[statusOffset + 0u] = 0u;
  status[statusOffset + 1u] = 1u;
  status[statusOffset + 2u] = 0u;
  status[statusOffset + 3u] = 0u;
  ${z.armWGSL}`}));let B=(e,t)=>{let{condition:n,extraResources:r}=z.getGate(t);return{condition:{...n,id:`${e}-gate`},extraResources:r}};for(let n=0;n<R;n++){let r=`${t}-order-level-${n}-scatter`,a=`${t}-order-level-${n}-gather`;L.push(d(e,{id:r,operation:D,variant:`order-level-scatter`,bindings:[...O,{name:`position`,view:w,type:`u32`,access:`read`},{name:`member`,view:b,type:`u32`,access:`read`},{name:`indicator`,view:F,type:`u32`,access:`read_write`}],invocationCount:h,declarations:j,body:`let place = position[positionOffset + index];
  if (place == TOUR_NONE) { return; }
  var junction = 0u;
  if ((index & 1u) == 0u) {
    let cell = index >> 1u;
    var childCount = 0u;
    for (var direction = 0u; direction < 8u; direction++) {
      let neighbor = getTourNeighbor(cell, direction);
      if (neighbor != TOUR_NONE && getTourParent(neighbor) == cell && member[memberOffset + neighbor] != 0u) {
        childCount = childCount + 1u;
      }
    }
    junction = select(0u, 1u, childCount >= 2u);
  }
  indicator[indicatorOffset + place] = junction;`,...B(r,1)}),...new i({id:`${t}-order-level-${n}-scan`,input:F,output:I,mode:`exclusive`}).getCommandNodes(e),d(e,{id:a,operation:D,variant:`order-level-gather`,bindings:[{name:`position`,view:w,type:`u32`,access:`read`},{name:`prefix`,view:I,type:`u32`,access:`read`},{name:`member`,view:b,type:`u32`,access:`read_write`},{name:`order`,view:o.streamOrder,type:`u32`,access:`read_write`},{name:`status`,view:T,type:`atomic<u32>`,access:`read_write`}],invocationCount:p,declarations:`const TOUR_NONE: u32 = 0xffffffffu;`,body:`if (member[memberOffset + index] == 0u) { return; }
  let enterPlace = position[positionOffset + 2u * index];
  if (enterPlace == TOUR_NONE) { return; }
  let exitPlace = position[positionOffset + 2u * index + 1u];
  if (prefix[prefixOffset + exitPlace] - prefix[prefixOffset + enterPlace] > 0u) {
    order[orderOffset + index] = order[orderOffset + index] + 1u;
    atomicAdd(&status[statusOffset + 0u], 1u);
  } else {
    member[memberOffset + index] = 0u;
  }`,...B(a,0)}),d(e,{id:`${t}-order-level-${n}-gate`,operation:D,variant:`order-level-gate`,bindings:[{name:`status`,view:T,type:`u32`,access:`read_write`},z.binding],invocationCount:1,body:`if (status[statusOffset + 1u] == 0u) { return; }
  let joined = status[statusOffset + 0u];
  status[statusOffset + 0u] = 0u;
  status[statusOffset + 2u] = status[statusOffset + 2u] + 1u;
  if (joined == 0u) {
    status[statusOffset + 1u] = 0u;
    ${z.disarmWGSL}
  }`}))}return L.push(d(e,{id:`${t}-order-unknown-scatter`,operation:D,variant:`order-unknown-scatter`,bindings:[...O,{name:`position`,view:w,type:`u32`,access:`read`},{name:`indicator`,view:F,type:`u32`,access:`read_write`}],invocationCount:h,declarations:j,body:`let place = position[positionOffset + index];
  if (place == TOUR_NONE) { return; }
  var seed = 0u;
  let cell = index >> 1u;
  if ((index & 1u) == 0u && isStreamCell(cell)) {
    var isSeed = streams[streamsOffset + cell] == ${y}u ||
      flowDirections[flowDirectionsOffset + cell] == UNRESOLVED_DIRECTION;
    for (var direction = 0u; direction < 8u; direction++) {
      let neighbor = getTourNeighbor(cell, direction);
      if (neighbor != TOUR_NONE && isStreamCell(neighbor) &&
          flowDirections[flowDirectionsOffset + neighbor] == UNRESOLVED_DIRECTION) {
        isSeed = true;
      }
    }
    seed = select(0u, 1u, isSeed);
  }
  indicator[indicatorOffset + place] = seed;`}),...new i({id:`${t}-order-unknown-scan`,input:F,output:I,mode:`exclusive`}).getCommandNodes(e),d(e,{id:`${t}-order-unknown-gather`,operation:D,variant:`order-unknown-gather`,bindings:[...O,{name:`position`,view:w,type:`u32`,access:`read`},{name:`prefix`,view:I,type:`u32`,access:`read`},{name:`order`,view:o.streamOrder,type:`u32`,access:`read_write`},{name:`status`,view:N.state.status,type:`atomic<u32>`,access:`read_write`}],invocationCount:p,declarations:j,body:`if (!isStreamCell(index)) { return; }
  let enterPlace = position[positionOffset + 2u * index];
  if (enterPlace == TOUR_NONE) {
    order[orderOffset + index] = NO_CELL;
    atomicStore(&status[statusOffset + 3u], 0u);
    return;
  }
  let exitPlace = position[positionOffset + 2u * index + 1u];
  if (prefix[prefixOffset + exitPlace] - prefix[prefixOffset + enterPlace] > 0u) {
    order[orderOffset + index] = NO_CELL;
  }`})),(o.status?.converged||o.status?.iterationCount)&&L.push(s(e,{id:`${t}-order-finalize`,operation:D,state:N.state,converged:o.status.converged,iterationCount:o.status.iterationCount})),L}getPullCommandNodes(e){let{id:t,props:n}=this,{output:r}=n,{width:i,height:l}=n.grid;m(t,e,[n.flowDirections,n.streams,r.streamOrder,r.status?.converged,r.status?.iterationLimitReached,r.status?.iterationCount]);let u=i*l,f=a(e,`${t}-order`,D,u),p=E(i,l,n.directionEncoding),h=[d(e,{id:`${t}-order-init`,operation:D,variant:`order-init`,bindings:[{name:`flowDirections`,view:n.flowDirections,type:`u32`,access:`read`},{name:`streams`,view:n.streams,type:`u32`,access:`read`},{name:`order`,view:r.streamOrder,type:`u32`,access:`read_write`}],invocationCount:u,declarations:p,body:`let isStream = streams[streamsOffset + index] != 0u &&
    flowDirections[flowDirectionsOffset + index] != NO_CELL;
  order[orderOffset + index] = select(0u, NO_CELL, isStream);`}),c(e,{id:`${t}-order-reset`,operation:D,state:f})],g=[{name:`order`,view:r.streamOrder,type:`atomic<u32>`,access:`read_write`},{name:`flowDirections`,view:n.flowDirections,type:`u32`,access:`read`},{name:`streams`,view:n.streams,type:`u32`,access:`read`},{name:`status`,view:f.status,type:`atomic<u32>`,access:`read_write`}],_=`${p}
const SENTINEL: u32 = 0xffffffffu;
const MAX_WALK_LENGTH: u32 = ${b}u;

// Unknown stream status (GPUTerrainFlow ran out of accumulation rounds): never finalized, so the
// cell and every stream cell downstream of it keep the unresolved sentinel.
fn isUnresolvedStream(cell: u32) -> bool {
  return streams[streamsOffset + cell] == ${y}u ||
    flowDirections[flowDirectionsOffset + cell] == UNRESOLVED_DIRECTION;
}

// Returns true when this thread wrote the final order of 'cell'.
fn tryFinalize(cell: u32) -> bool {
  if (atomicLoad(&order[orderOffset + cell]) != SENTINEL || isUnresolvedStream(cell)) { return false; }
  var maximumOrder = 0u;
  var maximumCount = 0u;
  for (var direction = 0u; direction < 8u; direction++) {
    // The neighbor in 'direction' donates when its own code points back at this cell.
    let donor = getFlowReceiver(cell, 1u << direction);
    if (donor == NO_CELL) { continue; }
    if (streams[streamsOffset + donor] == 0u) { continue; }
    // A stream neighbor with an unknown direction might donate: this order cannot be known.
    if (flowDirections[flowDirectionsOffset + donor] == UNRESOLVED_DIRECTION) { return false; }
    if (getFlowDirectionCode(flowDirections[flowDirectionsOffset + donor]) != (1u << ((direction + 4u) & 7u))) { continue; }
    let donorOrder = atomicLoad(&order[orderOffset + donor]);
    if (donorOrder == SENTINEL) { return false; }
    if (donorOrder > maximumOrder) {
      maximumOrder = donorOrder;
      maximumCount = 1u;
    } else if (donorOrder == maximumOrder) {
      maximumCount = maximumCount + 1u;
    }
  }
  var result = 1u;
  if (maximumCount > 0u) {
    result = maximumOrder + select(0u, 1u, maximumCount >= 2u);
  }
  // A weak exchange may fail without another owner. Retry within this logical round.
  loop {
    let exchange = atomicCompareExchangeWeak(&order[orderOffset + cell], SENTINEL, result);
    if (exchange.exchanged) { return true; }
    if (exchange.old_value != SENTINEL) { return false; }
  }
}`,v=e=>`if (atomicLoad(&order[orderOffset + index]) != SENTINEL) { return; }
  // Stays unresolved without marking a change: no round can resolve it.
  if (isUnresolvedStream(index)) { return; }
  if (tryFinalize(index)) {
    var walk = getFlowReceiver(index, getFlowDirectionCode(flowDirections[flowDirectionsOffset + index]));
    for (var step = 0u; step < MAX_WALK_LENGTH; step++) {
      if (walk == NO_CELL || !tryFinalize(walk)) { break; }
      walk = getFlowReceiver(walk, getFlowDirectionCode(flowDirections[flowDirectionsOffset + walk]));
    }
  }
  if (atomicLoad(&order[orderOffset + index]) == SENTINEL) {
    ${e}
  }`;return h.push(...o(e,{id:`${t}-order-round`,gateId:`${t}-order-gate`,operation:D,state:f,maximumIterations:this.maximumIterations,createRound:({nodeId:t,slotBinding:n,markChangedWGSL:r,condition:i,extraResources:a})=>d(e,{id:t,operation:D,variant:`order-round`,bindings:[...g,n],invocationCount:u,declarations:_,body:v(r),condition:i,extraResources:a})})),(r.status?.converged||r.status?.iterationCount)&&h.push(s(e,{id:`${t}-order-finalize`,operation:D,state:f,converged:r.status.converged,iterationCount:r.status.iterationCount})),r.status?.iterationLimitReached&&h.push(w(e,{id:`${t}-order-limit`,operation:D,state:f,iterationLimitReached:r.status.iterationLimitReached})),h}};export{O as t};