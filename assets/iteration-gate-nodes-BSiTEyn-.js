import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,o as n,s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{_ as i}from"./gpu-contributor-utils-OuVhDNj4.js";var a=1024;function o(e,t,n){i(e,t,n,1,a)}function s(e,r,i,a,o={}){let s=n(e,{id:`${r}-dispatch`,operation:i,shapes:[[a,256]]});return{status:o.status??t(e,`${r}-status`,`uint32`,4),limitWord:o.limitWord,dispatch:s.view,gate:s,invocationCount:a}}function c(e,t){let{condition:n,extraResources:r}=e.gate.getGate(0);return{condition:{...n,id:`${t}-gate`},extraResources:r}}function l(e,t){return r(e,{id:t.id,operation:t.operation,variant:`iteration-reset`,bindings:[{name:`status`,view:t.state.status,type:`u32`,access:`read_write`},t.state.gate.binding],invocationCount:1,body:`status[statusOffset + 0u] = 0u;
  status[statusOffset + 1u] = 1u;
  status[statusOffset + 2u] = 0u;
  status[statusOffset + 3u] = 0u;
  ${t.state.gate.armWGSL}`})}function u(e,t){return e===void 0?`${t}u`:`status[statusOffset + ${e}u]`}function d(e,t){return r(e,{id:t.id,operation:t.operation,variant:`iteration-gate`,bindings:[{name:`status`,view:t.state.status,type:`u32`,access:`read_write`},t.state.gate.binding],invocationCount:1,body:`if (status[statusOffset + 1u] == 0u) { return; }
  let changed = status[statusOffset + 0u];
  status[statusOffset + 0u] = 0u;
  let iterationCount = status[statusOffset + 2u] + 1u;
  status[statusOffset + 2u] = iterationCount;
  if (changed == 0u) {
    status[statusOffset + 1u] = 0u;
    status[statusOffset + 3u] = 1u;
    ${t.state.gate.disarmWGSL}
    return;
  }
  if (iterationCount >= ${u(t.state.limitWord,t.maximumIterations)}) {
    status[statusOffset + 1u] = 0u;
    ${t.state.gate.disarmWGSL}
  }`})}var f=64;function p(n,a){let{groupSize:o}=a;i(`${a.operation}:`,`gate group size`,o,1,32);let s=t(n,`${a.id}-slots`,`uint32`,(o+1)*f);return{groupSize:o,writeNode:r(n,{id:`${a.id}-slots-write`,operation:a.operation,variant:`gate-slot-table`,bindings:[{name:`slotTable`,view:s,type:`u32`,access:`read_write`}],invocationCount:o+1,body:`slotTable[slotTableOffset + index * ${f}u] = index;`}),getSlot:t=>(e(a.operation,Number.isSafeInteger(t)&&t>=0&&t<=o,`gate slot must be an integer in [0, ${o}] (the group size)`),n.createDataView(s.buffer,{format:`uint32`,length:1,byteOffset:s.byteOffset+t*f*4}))}}function m(e,t){return r(e,{id:t.id,operation:t.operation,variant:`iteration-group-gate`,bindings:[{name:`status`,view:t.state.status,type:`u32`,access:`read_write`},t.state.gate.binding,{name:`groupSize`,view:t.groupSize,type:`u32`,access:`read`}],invocationCount:1,body:`if (status[statusOffset + 1u] == 0u) { return; }
  let changedBits = status[statusOffset + 0u];
  status[statusOffset + 0u] = 0u;
  let size = groupSize[groupSizeOffset];
  let firstUnchanged = countTrailingZeros(~changedBits);
  let converged = firstUnchanged < size;
  let executed = select(size, firstUnchanged + 1u, converged);
  let iterationCount = status[statusOffset + 2u] + executed;
  status[statusOffset + 2u] = iterationCount;
  if (converged) {
    status[statusOffset + 1u] = 0u;
    status[statusOffset + 3u] = 1u;
    ${t.state.gate.disarmWGSL}
    return;
  }
  if (iterationCount >= ${u(t.state.limitWord,t.maximumIterations)}) {
    status[statusOffset + 1u] = 0u;
    ${t.state.gate.disarmWGSL}
  }`})}function h(e,t){let n=Math.min(t.groupSize??4,32,Math.max(t.maximumIterations,1)),r=t.gateId??`${t.id}-gate`,i=p(e,{id:r,operation:t.operation,groupSize:n}),a=[i.writeNode];for(let o=0;o<t.maximumIterations;o+=n){let s=Math.min(n,t.maximumIterations-o);for(let e=0;e<s;e++){let n=o+e,r=`${t.id}-${n}`,{condition:s,extraResources:l}=c(t.state,r);a.push(t.createRound({nodeId:r,iteration:n,slotBinding:{name:`roundSlot`,view:i.getSlot(e),type:`u32`,access:`read`},roundSlotWGSL:`roundSlot[roundSlotOffset]`,markChangedWGSL:`atomicOr(&status[statusOffset], 1u << roundSlot[roundSlotOffset]);`,condition:s,extraResources:l}))}a.push(m(e,{id:`${r}-${o}`,operation:t.operation,state:t.state,maximumIterations:t.maximumIterations,groupSize:i.getSlot(s)}))}return a}function g(e,t){let n=[{name:`status`,view:t.state.status,type:`u32`,access:`read`}];return t.converged&&n.push({name:`converged`,view:t.converged,type:`u32`,access:`read_write`}),t.iterationLimitReached&&n.push({name:`iterationLimitReached`,view:t.iterationLimitReached,type:`u32`,access:`read_write`}),t.iterationCount&&n.push({name:`iterationCount`,view:t.iterationCount,type:`u32`,access:`read_write`}),r(e,{id:t.id,operation:t.operation,variant:`iteration-finalize`,bindings:n,invocationCount:1,body:`${t.converged?`converged[convergedOffset] = status[statusOffset + 3u];`:``}
  ${t.iterationCount?`iterationCount[iterationCountOffset] = status[statusOffset + 2u];`:``}
  ${t.iterationLimitReached?`iterationLimitReached[iterationLimitReachedOffset] = 1u - status[statusOffset + 3u];`:``}`})}export{p as a,s as c,d as i,c as l,h as n,m as o,g as r,l as s,a as t,o as u};