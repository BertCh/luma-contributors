import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{o as t,s as n}from"./network-view-utils-Byx8CXxa.js";import{d as r}from"./construction-snapshot-DoJVhTks.js";import{n as i}from"./status-MPS6789t.js";import{n as a,t as o}from"./network-topology-D81-sX4w.js";import{C as s,_ as c,j as l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as f}from"./wgsl-common-BKrfDSni.js";import{s as p}from"./wgsl-kernel-nodes-fscJqtt3.js";import{l as m,t as h}from"./gpu-network-reachability-CAm06lux.js";import{n as g}from"./network-accessibility-lanes-quti29yi.js";import{n as _}from"./define-run-CmSjKmXo.js";import{m as v,s as y}from"./inputs-whB07slW.js";import{M as b}from"./pointer-overlay-BrluZLp7.js";import{m as x,n as S,p as C,v as w}from"./roads-B18-dw0U.js";import{Xu as T}from"./entry-preview-BpX85BBF.js";var E=`GPUNetworkCostTable`,D=16,O=64,k=256,A=4294967295,j=4;function M(e,t){c(e,`maximumIterations`,t.maximumIterations??O,1,m),c(e,`localIterations`,t.localIterations??D,1,64)}var N=class{id;props;nodeCount;laneCount;batchCount;capacity;estimatedCommandNodeCount;get outputTable(){let{offsets:e,targets:t,costs:n,builtCostLimit:r,status:i}=this.props.output,a=i?.complete;if(r&&a)return Object.freeze({offsets:e,targets:t,costs:n,builtCostLimit:r,status:Object.freeze({complete:a})})}constructor(t){let r=t.topology,o=t.output,s=o.status;t=Object.freeze({id:t.id,costLimit:t.costLimit,laneCount:t.laneCount,maximumIterations:t.maximumIterations,localIterations:t.localIterations,topology:Object.freeze({offsets:r.offsets,neighbors:r.neighbors,weights:r.weights,nodePositions:r.nodePositions}),output:Object.freeze({builtCostLimit:o.builtCostLimit,offsets:o.offsets,targets:o.targets,costs:o.costs,status:s?Object.freeze({complete:s.complete,overflow:s.overflow,requiredCount:s.requiredCount,converged:s.converged,iterationLimitReached:s.iterationLimitReached}):void 0})});let f=t.id??`network-cost-table`;M(f,t),this.id=f,this.props=t,n(this.id,t.output,[{outputs:{offsets:t.output.offsets}},{outputs:{targets:t.output.targets,costs:t.output.costs}},{outputs:{builtCostLimit:t.output.builtCostLimit}},{outputs:{status:t.output.status}}]);let{output:p}=t,{nodeCount:m,edgeCount:h}=a(f,t.topology,{weights:!0});if(this.nodeCount=m,l(t.costLimit,[`float32`],`${f} costLimit`),t.costLimit.length!==1)throw Error(`${f} costLimit must contain exactly one row`);if(p.builtCostLimit&&(l(p.builtCostLimit,[`float32`],`${f} output.builtCostLimit`),e(f,p.builtCostLimit.length===1,`output.builtCostLimit must contain exactly one row`)),l(p.offsets,[`uint32`],`${f} output.offsets`),p.offsets.length!==m+1)throw Error(`${f} output.offsets must contain nodeCount + 1 rows`);if(l(p.targets,[`uint32`],`${f} output.targets`),l(p.costs,[`float32`],`${f} output.costs`),this.capacity=p.targets.length,c(f,`output.targets length`,this.capacity),p.costs.length!==this.capacity)throw Error(`${f} output.costs length must equal output.targets length`);i(f,{overflow:p.status?.overflow,requiredCount:p.status?.requiredCount});let _=p.status?.converged,v=p.status?.iterationLimitReached,y=p.status?.complete;for(let[t,n]of[[`overflow`,p.status?.overflow],[`requiredCount`,p.status?.requiredCount],[`converged`,_],[`iterationLimitReached`,v],[`complete`,y]])n&&(l(n,[`uint32`],`${f} output.status.${t}`),e(f,n.length===1,`output.status.${t} must contain exactly one row`));if(this.laneCount=t.laneCount??g({rowCount:m,nodeCount:m,edgeCount:h}),c(f,`laneCount`,this.laneCount,1,m),this.laneCount*m>=A)throw Error(`${f} laneCount * nodeCount must fit in uint32`);this.batchCount=Math.ceil(m/this.laneCount);let b=2+(t.maximumIterations??O)+Number(!!(_||v||y));this.estimatedCommandNodeCount=2+Number(!!p.builtCostLimit)+this.batchCount*(4+b),u(f,this.estimatedCommandNodeCount);let x=F(t);d(f,x,P(t))}getCommandNodes(e){let{id:n,props:i,nodeCount:a,laneCount:o,batchCount:c,capacity:l}=this,{output:u}=i,{offsets:d,neighbors:m,weights:g}=i.topology;t(n,e,[...P(i),...F(i)]);let _=o*a;s(e.device,n,`frontier queues`,2*_*4,`lower laneCount`);let v=u.status?.converged,y=u.status?.iterationLimitReached;t(n,e,[],{state:16,lanes:o*4,frontier:o*a*8});let b=r(e,`${n}-state`,`uint32`,j),x=r(e,`${n}-seeds`,`uint32`,o),S=r(e,`${n}-scratch`,`float32`,_),C=r(e,`${n}-lane-counts`,`uint32`,o),w=r(e,`${n}-lane-bases`,`uint32`,o),T=v||y||u.status?.complete?r(e,`${n}-batch-converged`,`uint32`,1):void 0,O=`const NODE_COUNT: u32 = ${a}u;
const LANE_COUNT: u32 = ${o}u;
const CAPACITY: u32 = ${l}u;
const NO_START: u32 = ${A}u;
// state[0]: entries written so far (unclamped, saturating); state[1]: first row of the next
// batch; state[2]: all batches converged so far.
const ENTRY_CURSOR: u32 = 0u;
const ROW_CURSOR: u32 = 1u;
const CONVERGED_FLAG: u32 = 2u;
${f}
fn addSaturated(left: u32, right: u32) -> u32 {
  return select(0xffffffffu, left + right, left <= 0xffffffffu - right);
}
fn isTableEntry(cost: f32) -> bool {
  // Unreached entries are +Infinity.
  return isFiniteBits(cost) && cost >= 0.0;
}`,M=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),N=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),I=[p(e,{id:`${n}-init`,operation:E,variant:`init`,bindings:[N(`state`,b)],invocationCount:1,body:`state[stateOffset + 0u] = 0u;
  state[stateOffset + 1u] = 0u;
  state[stateOffset + 2u] = 1u;
  state[stateOffset + 3u] = 0u;`})];u.builtCostLimit&&I.push(p(e,{id:`${n}-capture-limit`,operation:E,variant:`capture-limit`,bindings:[M(`costLimit`,i.costLimit,`f32`),N(`builtCostLimit`,u.builtCostLimit,`f32`)],invocationCount:1,body:`builtCostLimit[builtCostLimitOffset] = costLimit[costLimitOffset];`}));for(let t=0;t<c;t++)I.push(p(e,{id:`${n}-batch-${t}-seeds`,operation:E,variant:`seeds`,bindings:[M(`state`,b),N(`seeds`,x)],invocationCount:o,declarations:O,body:`let row = state[stateOffset + ROW_CURSOR] + index;
  seeds[seedsOffset + index] = select(NO_START, index * NODE_COUNT + row, row < NODE_COUNT);`}),...new h({id:`${n}-batch-${t}`,topology:{offsets:d,neighbors:m,weights:g},laneCount:o,startNodes:x,costLimit:i.costLimit,maximumIterations:i.maximumIterations,localIterations:i.localIterations??D,output:{costs:S,status:{converged:T}}}).getCommandNodes(e),p(e,{id:`${n}-batch-${t}-count`,operation:E,variant:`count`,bindings:[M(`scratch`,S,`f32`),N(`laneCounts`,C)],workgroupSize:k,invocationCount:o*k,guardIndex:!1,declarations:`${O}
var<workgroup> partials: array<u32, ${k}>;`,body:`let lane = index / ${k}u;
  var count = 0u;
  for (var node = localInvocationIndex; node < NODE_COUNT; node += ${k}u) {
    if (isTableEntry(scratch[scratchOffset + lane * NODE_COUNT + node])) {
      count += 1u;
    }
  }
  partials[localInvocationIndex] = count;
  workgroupBarrier();
  for (var stride = ${k/2}u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partials[localInvocationIndex] += partials[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    laneCounts[laneCountsOffset + lane] = partials[0];
  }`}),p(e,{id:`${n}-batch-${t}-scan`,operation:E,variant:`scan`,bindings:[N(`state`,b),M(`laneCounts`,C),N(`laneBases`,w),N(`offsets`,u.offsets),...T?[M(`batchConverged`,T)]:[]],workgroupSize:k,invocationCount:k,guardIndex:!1,declarations:`${O}
var<workgroup> prefix: array<u32, ${k}>;`,body:`let firstRow = state[stateOffset + ROW_CURSOR];
  var base = state[stateOffset + ENTRY_CURSOR];
  for (var chunk = 0u; chunk < LANE_COUNT; chunk += ${k}u) {
    let lane = chunk + localInvocationIndex;
    var count = 0u;
    if (lane < LANE_COUNT) {
      count = laneCounts[laneCountsOffset + lane];
    }
    prefix[localInvocationIndex] = count;
    workgroupBarrier();
    for (var stride = 1u; stride < ${k}u; stride = stride * 2u) {
      var addend = 0u;
      if (localInvocationIndex >= stride) {
        addend = prefix[localInvocationIndex - stride];
      }
      workgroupBarrier();
      prefix[localInvocationIndex] += addend;
      workgroupBarrier();
    }
    if (lane < LANE_COUNT) {
      let start = addSaturated(base, prefix[localInvocationIndex] - count);
      laneBases[laneBasesOffset + lane] = start;
      if (firstRow + lane < NODE_COUNT) {
        offsets[offsetsOffset + firstRow + lane] = min(start, CAPACITY);
      }
    }
    base = addSaturated(base, prefix[255u]);
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    state[stateOffset + ENTRY_CURSOR] = base;
    state[stateOffset + ROW_CURSOR] = firstRow + LANE_COUNT;
    // The last batch's write wins, and it holds the total.
    offsets[offsetsOffset + NODE_COUNT] = min(base, CAPACITY);
    ${T?`state[stateOffset + CONVERGED_FLAG] = min(state[stateOffset + CONVERGED_FLAG], batchConverged[batchConvergedOffset]);`:``}
  }`}),p(e,{id:`${n}-batch-${t}-fill`,operation:E,variant:`fill`,bindings:[M(`scratch`,S,`f32`),M(`laneBases`,w),N(`targets`,u.targets),N(`costs`,u.costs,`f32`)],workgroupSize:k,invocationCount:o*k,guardIndex:!1,declarations:`${O}
var<workgroup> prefix: array<u32, ${k}>;`,body:`let lane = index / ${k}u;
  var base = laneBases[laneBasesOffset + lane];
  for (var chunk = 0u; chunk < NODE_COUNT; chunk += ${k}u) {
    let node = chunk + localInvocationIndex;
    var cost = -1.0;
    if (node < NODE_COUNT) {
      cost = scratch[scratchOffset + lane * NODE_COUNT + node];
    }
    let isIncluded = isTableEntry(cost);
    prefix[localInvocationIndex] = select(0u, 1u, isIncluded);
    workgroupBarrier();
    for (var stride = 1u; stride < ${k}u; stride = stride * 2u) {
      var addend = 0u;
      if (localInvocationIndex >= stride) {
        addend = prefix[localInvocationIndex - stride];
      }
      workgroupBarrier();
      prefix[localInvocationIndex] += addend;
      workgroupBarrier();
    }
    let rank = prefix[localInvocationIndex] - 1u;
    // The base saturates, so test the slot without adding past the capacity.
    if (isIncluded && base < CAPACITY && rank < CAPACITY - base) {
      targets[targetsOffset + base + rank] = node;
      costs[costsOffset + base + rank] = cost;
    }
    base = addSaturated(base, prefix[255u]);
    workgroupBarrier();
  }`}));let L=[M(`state`,b)];return u.status?.overflow&&L.push(N(`overflow`,u.status.overflow)),u.status?.requiredCount&&L.push(N(`requiredCount`,u.status.requiredCount)),v&&L.push(N(`converged`,v)),y&&L.push(N(`iterationLimitReached`,y)),u.status?.complete&&L.push(N(`complete`,u.status.complete)),I.push(p(e,{id:`${n}-finalize`,operation:E,variant:`finalize`,bindings:L,invocationCount:1,declarations:O,body:`let total = state[stateOffset + ENTRY_CURSOR];
  ${u.status?.overflow?`overflow[overflowOffset] = select(0u, 1u, total > CAPACITY);`:``}
  ${u.status?.requiredCount?`requiredCount[requiredCountOffset] = total;`:``}
  ${v?`converged[convergedOffset] = state[stateOffset + CONVERGED_FLAG];`:``}
  ${u.status?.complete?`complete[completeOffset] = select(0u, 1u, state[stateOffset + CONVERGED_FLAG] != 0u && total <= CAPACITY);`:``}
  ${y?`iterationLimitReached[iterationLimitReachedOffset] = 1u - state[stateOffset + CONVERGED_FLAG];`:``}`})),I}};function P(e){return[...o(e.topology),e.costLimit]}function F(e){let{output:t}=e;return[t.builtCostLimit,t.offsets,t.targets,t.costs,t.status?.overflow,t.status?.requiredCount,t.status?.converged,t.status?.iterationLimitReached,t.status?.complete]}var I=3e3,L=_({parameters:T,caption:`The cost table row of one origin, drawn as the cost to each intersection within the radius.`,createInputs:({random:e,world:t})=>{let n=y(e,t,9),r=n.findNearestNode(t.width/2,.5);return{network:n,defaultNode:r,node:r,index:S(n),costs:new Float32Array(n.slotCount)}},build(e,t){let{network:n}=t,{topology:r,weights:i}=v(e,n),a=e.allocate(`cost-limit`,`float32`,1),o=e.allocate(`offsets`,`uint32`,n.nodeCount+1),s=e.allocate(`targets`,`uint32`,I),c=e.allocate(`costs`,`float32`,I),l=e.allocate(`complete`,`uint32`,1);return e.graph.add(new N({topology:r,costLimit:a.view,maximumIterations:48,output:{offsets:o.view,targets:s.view,costs:c.view,status:{complete:l.view}}})),{outputs:{...w(e,n),offsets:o,targets:s,costs:c,complete:l,rowCosts:e.upload(`row-costs`,`float32`,new Float32Array(n.nodeCount).fill(NaN))},update:e=>{n.fillWeights(t.costs,e.congestion),i.write(t.costs),c.write(new Float32Array(I)),a.write(Float32Array.of(e.costLimit))}}},interaction:{kind:`probe`,hint:`hover an origin`,rest:({inputs:e,toUnit:t})=>t([e.network.nodes[e.defaultNode*2],e.network.nodes[e.defaultNode*2+1]]),resolve(e,{inputs:t,outputs:n,values:r,peek:i}){t.node=b(t.index,e.x,e.y,t.node);let a=t.node,o=i(n.offsets),s=i(n.targets),c=i(n.costs),l=(i(n.complete)?.[0]??0)!==0,u=new Float32Array(t.network.nodeCount).fill(NaN),d=0;if(l&&o&&s&&c)for(let e=o[a];e<o[a+1];e++)u[s[e]]=c[e],d++;return n.rowCosts.write(u),{glyphs:[{shape:`crosshair`,at:[t.network.nodes[a*2],t.network.nodes[a*2+1]],size:14},{shape:`ring`,at:[t.network.nodes[a*2],t.network.nodes[a*2+1]],radius:r.costLimit,dashed:!0}],readout:l&&o&&s&&c?`node ${a} · ${d} targets within ${r.costLimit.toFixed(2)}`:`node ${a} · incomplete table`}}},draw:({outputs:e,values:t})=>[C(e),x(e,e.rowCosts,{radius:2.4,range:[0,t.costLimit]})]});export{L as default};