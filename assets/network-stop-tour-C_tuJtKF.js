import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,r as n}from"./construction-snapshot-DoJVhTks.js";import{N as r,O as i,j as a,v as o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{o as c,s as l}from"./network-view-utils-Byx8CXxa.js";import{b as u,o as d,s as f}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as p,c as m,f as h,i as g,l as _,m as v,n as y,o as b,p as x,r as S,s as C,t as w,u as T}from"./stop-tour-kernels-WjIvO00k.js";import{n as E}from"./define-run-CmSjKmXo.js";import{M as D,N as O}from"./pointer-overlay-BrluZLp7.js";import{Au as k}from"./entry-preview-BpX85BBF.js";function A(e,t){return{name:e,view:t,type:`u32`,access:`read`}}function j(e,t){return{name:e,view:t,type:`u32`,access:`read_write`}}function M(e,t,n,r){let{id:i,method:a,maximumIterations:o,props:s}=t,{matrix:c,output:l,stopIds:v,initialOrder:x}=s,E=c.rowCount,D=a===`exact`,O=(t,n)=>u(e,`${i}-internal-${t}`,`uint32`,n),k=O(`state`,13+E),M=n>0?j(`records`,O(`records`,n*10)):void 0,N=!D&&o>0?d(e,{id:`${i}-internal-dispatch`,operation:h,shapes:r.map(e=>[e])}):void 0,P=A(`state`,k),F=j(`state`,k),I=A(`arcCosts`,c.values),L=T(E,c.direction===`target-to-start`),R=`const STOP_COUNT: u32 = ${E}u;\nconst END_STOP: u32 = ${E-1}u;`,z=[],B=(t,n)=>{z.push(f(e,{id:`${i}-${t}`,operation:h,...n}))};if(c.iterationLimitReached&&B(`read-matrix-limit`,{bindings:[F,A(`matrixLimit`,c.iterationLimitReached)],invocationCount:1,declarations:S,body:`state[stateOffset + READY_WORD] = matrixLimit[matrixLimitOffset];`}),B(`initialize`,{variant:D?`exact-initialize`:`two-opt-initialize`,bindings:[F,A(`startNodes`,c.startNodes),A(`targetNodes`,c.targetNodes),...c.converged?[A(`matrixConverged`,c.converged)]:[],...c.sourceComplete?[A(`sourceComplete`,c.sourceComplete)]:[],...x?[A(`initialOrder`,x)]:[],...D?[]:[I],...N?[N.binding]:[]],invocationCount:1,declarations:`${m}
${_}
${D?R:L+C}`,body:`
  ${c.iterationLimitReached?`let matrixStopped = state[stateOffset + READY_WORD] != 0u;`:``}
  state[stateOffset + READY_WORD] = 0u;
  state[stateOffset + ITERATION_WORD] = 0u;
  state[stateOffset + CONVERGED_WORD] = 0u;
  storeBestTourScore(missingTourScore());
  ${N?.disarmWGSL??``}
  ${c.iterationLimitReached?`if (matrixStopped) { return; }`:``}
  ${c.converged?`if (matrixConverged[matrixConvergedOffset] != 1u) { return; }`:``}
  ${c.sourceComplete?`if (sourceComplete[sourceCompleteOffset] != 1u) { return; }`:``}
  // contract-allow: checks a fixed compact axis of at most 128 stops.
  for (var position = 0u; position < STOP_COUNT; position++) {
    let nodeRow = startNodes[startNodesOffset + position];
    if (nodeRow == NONE || nodeRow != targetNodes[targetNodesOffset + position]) { return; }
  }
  ${D?``:`
  ${x?`var seenRows: array<u32, 4>;`:``}
  // contract-allow: seeds a bounded tour of at most 128 rows.
  for (var position = 0u; position < STOP_COUNT; position++) {
    let stopRow = ${x?`initialOrder[initialOrderOffset + position]`:`position`};
    ${x?`
    if (stopRow >= STOP_COUNT || ((position == 0u || position == END_STOP) && stopRow != position)) {
      return;
    }
    let word = stopRow / 32u;
    let mask = 1u << (stopRow % 32u);
    if ((seenRows[word] & mask) != 0u) { return; }
    seenRows[word] |= mask;
    `:``}
    state[stateOffset + ORDER_WORD + position] = stopRow;
  }
  storeBestTourScore(scoreTour(0u, 0u, 0u));
  ${N?.armWGSL??``}
  `}
  state[stateOffset + READY_WORD] = 1u;
`}),D&&M){let e=E-2;for(let t=0;t<=e;t++)B(`subset-${t}`,{variant:`subset-layer`,bindings:[P,I,M],invocationCount:n,declarations:m+g+L+y,constants:{SUBSET_SIZE:t},body:w});B(`trace`,{variant:`subset-trace`,bindings:[F,M],invocationCount:1,declarations:`
${m}
${g}
${_}
${R}`,body:`
  if (state[stateOffset + READY_WORD] == 0u) { return; }
  state[stateOffset + CONVERGED_WORD] = 1u;
  var remaining = (1u << (STOP_COUNT - 2u)) - 1u;
  let best = loadTourScore(remaining * END_STOP);
  storeBestTourScore(best);
  if (best.key == NONE) { return; }
  var currentStop = 0u;
  state[stateOffset + ORDER_WORD] = 0u;
  // contract-allow: reconstructs at most ten interior stops.
  for (var position = 1u; position < END_STOP; position++) {
    let nextStop = loadTourScore(remaining * END_STOP + currentStop).key;
    remaining ^= 1u << (nextStop - 1u);
    currentStop = nextStop;
    state[stateOffset + ORDER_WORD + position] = currentStop;
  }
  state[stateOffset + ORDER_WORD + END_STOP] = END_STOP;
`})}if(N&&M){let e=m+g;for(let t=0;t<o;t++){B(`score-${t}`,{variant:`score-reversal`,bindings:[P,I,M],invocationCount:r[0],declarations:e+L+C,body:`
  let firstPosition = index / STOP_COUNT;
  let lastPosition = index % STOP_COUNT;
  var score = missingTourScore();
  if (index == 0u || (firstPosition > 0u && firstPosition < lastPosition && lastPosition < END_STOP)) {
    score = scoreTour(firstPosition, lastPosition, index);
  }
  storeTourScore(index, score);
`,...N.getGate(0)});let n=0;for(let i=1;i<r.length;i++){let a=r[i-1],o=n+a;B(`reduce-${t}-${i}`,{variant:`reduce-reversals`,bindings:[M],invocationCount:r[i],declarations:`
${e}
override INPUT_BASE: u32;
override INPUT_COUNT: u32;
override OUTPUT_BASE: u32;`,constants:{INPUT_BASE:n,INPUT_COUNT:a,OUTPUT_BASE:o},body:p,...N.getGate(i)}),n=o}B(`apply-${t}`,{variant:`apply-reversal`,bindings:[F,M,N.binding],invocationCount:1,declarations:e+_+R,body:`
  if (state[stateOffset + READY_WORD] == 0u || state[stateOffset + CONVERGED_WORD] != 0u) { return; }
  state[stateOffset + ITERATION_WORD]++;
  let best = loadTourScore(${n}u);
  // The unchanged route has key zero, so it wins every equal-cost comparison.
  if (best.key == NONE || best.key == 0u) {
    state[stateOffset + CONVERGED_WORD] = 1u;
    ${N.disarmWGSL}
    return;
  }
  var firstPosition = best.key / STOP_COUNT;
  var lastPosition = best.key % STOP_COUNT;
  // contract-allow: swaps at most 63 interior position pairs of a 128-stop tour.
  while (firstPosition < lastPosition) {
    let firstIndex = stateOffset + ORDER_WORD + firstPosition;
    let lastIndex = stateOffset + ORDER_WORD + lastPosition;
    let firstStop = state[firstIndex];
    state[firstIndex] = state[lastIndex];
    state[lastIndex] = firstStop;
    firstPosition++;
    lastPosition--;
  }
  storeBestTourScore(best);
`})}}return B(`publish-order`,{variant:`publish-order`,bindings:[P,A(`startNodes`,c.startNodes),...v?[A(`stopIds`,v)]:[],j(`outRows`,l.stopRows),j(`outIds`,l.sourceStopIds),j(`outNodes`,l.stopNodes)],invocationCount:E,declarations:S,body:`
  var stopRow = NONE;
  var stopNode = NONE;
  var stopId = NONE;
  if (state[stateOffset + BEST_WORD + SUM_WORDS] != NONE) {
    stopRow = state[stateOffset + ORDER_WORD + index];
    stopNode = startNodes[startNodesOffset + stopRow];
    stopId = ${v?`stopIds[stopIdsOffset + stopRow]`:`stopNode`};
  }
  outRows[outRowsOffset + index] = stopRow;
  outNodes[outNodesOffset + index] = stopNode;
  outIds[outIdsOffset + index] = stopId;
`}),B(`publish-status`,{variant:`publish-status`,bindings:[P,j(`outCost`,l.cost),j(`outValidity`,l.validity),j(`outComplete`,l.status.complete),j(`outConverged`,l.status.converged),j(`outIterations`,l.status.iterationCount),j(`outLimit`,l.status.iterationLimitReached),j(`outApproximation`,l.status.approximation)],invocationCount:1,declarations:S+b,body:`
  let usable = state[stateOffset + READY_WORD];
  let converged = state[stateOffset + CONVERGED_WORD];
  let valid = state[stateOffset + BEST_WORD + SUM_WORDS] != NONE;
  outCost[outCostOffset] = select(INFINITY_BITS, roundTourCost(), valid);
  outValidity[outValidityOffset] = u32(valid);
  outComplete[outCompleteOffset] = ${D?`usable`:`0u`};
  outConverged[outConvergedOffset] = converged;
  outIterations[outIterationsOffset] = state[stateOffset + ITERATION_WORD];
  outLimit[outLimitOffset] = ${D?`0u`:`usable * (1u - converged)`};
  outApproximation[outApproximationOffset] = ${D?`0u`:`1u`};
`}),z}var N=8,P=[`complete`,`converged`,`iterationCount`,`iterationLimitReached`,`approximation`];function F(r){let i=t(r,[`id`,`matrix`,`stopIds`,`method`,`initialOrder`,`maximumIterations`,`output`]),a=i.id??`network-stop-tour`;e(a,i.matrix!=null,`matrix must supply a compact square cost matrix`),e(a,i.output!=null,`output must supply the caller-owned destinations`);let o=t(i.matrix,[`values`,`rowCount`,`columnCount`,`startNodes`,`startRows`,`startsPerRow`,`targetNodes`,`direction`,`converged`,`iterationLimitReached`,`sourceComplete`,`costLimit`]),s=t(i.output,[`stopRows`,`sourceStopIds`,`stopNodes`,`cost`,`validity`,`status`]);return e(a,s.status!=null,`output.status must supply all five status destinations`),Object.freeze({...i,matrix:o,output:Object.freeze({...s,status:n(a,s.status,P)})})}var I=class{id;props;method;maximumIterations;estimatedCommandNodeCount;constructor(t){let n=F(t),i=n.id??`network-stop-tour`,c={id:i,contributor:h},{matrix:u,output:d}=n,f=u.rowCount,{method:p,maximumIterations:m}=v(i,f,n.method,n.maximumIterations,n.initialOrder!==void 0);e(i,u.columnCount===f,`matrix.columnCount must equal matrix.rowCount`),e(i,u.startsPerRow===1&&u.startRows===void 0,`matrix.startsPerRow must be 1 and matrix.startRows must be omitted`),e(i,u.direction===`start-to-target`||u.direction===`target-to-start`,`matrix.direction must be 'start-to-target' or 'target-to-start'`);for(let[e,t,n]of[[`matrix.values`,u.values,f*f],[`output.cost`,d.cost,1]])a(t,[`float32`],c,e),r(i,e,t,n);u.costLimit!==void 0&&(a(u.costLimit,[`float32`],c,`matrix.costLimit`),r(i,`matrix.costLimit`,u.costLimit,1));for(let[t,o,s,l]of[[`matrix.startNodes`,u.startNodes,f,!1],[`matrix.targetNodes`,u.targetNodes,f,!1],[`matrix.converged`,u.converged,1,!0],[`matrix.iterationLimitReached`,u.iterationLimitReached,1,!0],[`matrix.sourceComplete`,u.sourceComplete,1,!0],[`stopIds`,n.stopIds,f,!0],[`initialOrder`,n.initialOrder,f,!0],[`output.stopRows`,d.stopRows,f,!1],[`output.sourceStopIds`,d.sourceStopIds,f,!1],[`output.stopNodes`,d.stopNodes,f,!1],[`output.validity`,d.validity,1,!1],...P.map(e=>[`output.status.${e}`,d.status[e],1,!1])])l&&o===void 0||(e(i,o!==void 0,`${t} must be a packed uint32 view of ${s} rows`),a(o,[`uint32`],c,t),r(i,t,o,s));l(i,d,[{outputs:{stopRows:d.stopRows,sourceStopIds:d.sourceStopIds,stopNodes:d.stopNodes}},{outputs:{cost:d.cost,validity:d.validity,status:d.status}}]),s(i,{"output.stopRows":d.stopRows,"output.sourceStopIds":d.sourceStopIds,"output.stopNodes":d.stopNodes,"output.cost":d.cost,"output.validity":d.validity,...Object.fromEntries(P.map(e=>[`output.status.${e}`,d.status[e]]))},{"matrix.values":u.values,"matrix.startNodes":u.startNodes,"matrix.targetNodes":u.targetNodes,"matrix.converged":u.converged,"matrix.iterationLimitReached":u.iterationLimitReached,"matrix.sourceComplete":u.sourceComplete,"matrix.costLimit":u.costLimit,stopIds:n.stopIds,initialOrder:n.initialOrder}),this.id=i,this.props=n,this.method=p,this.maximumIterations=m,this.estimatedCommandNodeCount=Number(u.iterationLimitReached!==void 0)+(p===`exact`?f+3:3+m*(x(f).length+1)),o(i,this.estimatedCommandNodeCount)}getCommandNodes(e){i(this.id,`status publication storage bindings`,N,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);let{matrix:t,output:n,stopIds:r,initialOrder:a}=this.props,o=t.rowCount,s=this.method===`two-opt`&&this.maximumIterations>0?x(o):[],l=this.method===`exact`?(1<<o-2)*(o-1):s.reduce((e,t)=>e+t,0);return c(this.id,e,[t.values,t.startNodes,t.targetNodes,t.converged,t.iterationLimitReached,t.sourceComplete,r,a,n.stopRows,n.sourceStopIds,n.stopNodes,n.cost,n.validity,...Object.values(n.status)],{"tour state":(13+o)*4,"tour records":l*10*4,...s.length>0?{"dispatch gate":12*s.length}:{}}),M(e,this,l,s)}},L=5,R=Float32Array.of(0,8,2,10,50,9,0,9,4,11,12,3,0,10,9,13,7,10,0,3,51,11,13,20,0),z=E({parameters:k,rebuildOn:[`method`,`maximumIterations`],caption:`Five stops with asymmetric costs. Probe a stop to see its next directed leg.`,createInputs:({world:e})=>{let t=[[e.width*.12,.5],[e.width*.36,.79],[e.width*.36,.24],[e.width*.66,.72],[e.width*.88,.37]],n=Float32Array.from(t.flat());return{stops:t,positions:n,index:O(n),picked:0}},build(e,{positions:t},n){let r=n.method===0?`exact`:`two-opt`,i=e.upload(`positions`,`float32x2`,t),a=e.upload(`stop-axes`,`uint32`,Uint32Array.of(0,1,2,3,4)),o=e.upload(`matrix-costs`,`float32`,R),s=e.allocate(`stop-rows`,`uint32`,L),c=e.allocate(`tour-cost`,`float32`,1);return e.graph.add(new I({matrix:{values:o.view,startNodes:a.view,targetNodes:a.view,rowCount:L,columnCount:L,startsPerRow:1,direction:`start-to-target`},method:r,...r===`two-opt`?{maximumIterations:n.maximumIterations,initialOrder:e.upload(`seed-order`,`uint32`,Uint32Array.of(0,1,3,2,4)).view}:{},output:{stopRows:s.view,sourceStopIds:e.allocate(`source-stop-ids`,`uint32`,L).view,stopNodes:e.allocate(`stop-nodes`,`uint32`,L).view,cost:c.view,validity:e.allocate(`validity`,`uint32`,1).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,converged:e.allocate(`converged`,`uint32`,1).view,iterationCount:e.allocate(`iteration-count`,`uint32`,1).view,iterationLimitReached:e.allocate(`iteration-limit`,`uint32`,1).view,approximation:e.allocate(`approximation`,`uint32`,1).view}}})),{outputs:{nodes:i,stopRows:s,cost:c}}},interaction:{kind:`probe`,hint:`probe a stop`,rest:[.12,.5],resolve(e,{inputs:t,outputs:n,peek:r}){let i=D(t.index,e.x,e.y,t.picked);t.picked=i;let a=r(n.stopRows),o=r(n.cost)?.[0],s=a?.indexOf(i)??-1,c=a&&s>=0?a[s+1]:void 0,l=t.stops[i];return l?c===void 0||c>=L?{glyphs:[{shape:`ring`,at:l,radius:.038}],readout:s===4?`Finish · total ${o??`…`}`:`Stop ${i}`}:{glyphs:[{shape:`arrow`,from:l,to:t.stops[c]}],readout:`${i} → ${c} costs ${R[i*L+c]} · total ${o??`…`}`}:{}}},draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.nodes,radius:7},{layer:`paths`,nodes:e.nodes,ids:e.stopRows,count:L,radius:2.4}]});export{z as default};