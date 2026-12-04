import{n as e,t}from"./sorted-range-bounds-Cx7yvsP7.js";import{d as n,n as r,v as i,y as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-group-aggregation-DVEv2MBW.js";import{t as s}from"./gpu-gather-B0Pk5qPs.js";import{f as c,r as l}from"./analysis-validation-error-CvcPbFHS.js";import{t as u}from"./gpu-visibility-workflow-5ECo4x4A.js";import{i as d,r as f,s as p,t as m}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as h,E as g,O as _,_ as v,g as y,u as b,w as x,y as S}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as C,n as w,r as T,t as E}from"./time-window-classify-node-6zntrV32.js";import{t as D}from"./time-words-C7J95AWO.js";import{a as O,i as k}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as A}from"./define-run-CmSjKmXo.js";import{d as j,o as M,s as N}from"./pointer-overlay-BrluZLp7.js";import{t as P}from"./lightning-C0gvbE9a.js";import{Nm as F}from"./entry-preview-BpX85BBF.js";function I(e,t){let n=[{name:`parameters`,view:t.window,type:`u32`,access:`read`},{name:`rowHigh`,view:t.timestamps,type:`u32`,access:`read`},...t.timestampsLow?[{name:`rowLow`,view:t.timestampsLow,type:`u32`,access:`read`}]:[],{name:`rangeWords`,view:t.range,type:`u32`,access:`read_write`}];return[p(e,{id:`${t.id}-boundaries`,operation:`GPUTimeWindowFilter`,variant:`sorted-float-bit-boundaries`,bindings:n,invocationCount:2,workgroupSize:2,constants:{ROW_COUNT:t.timestamps.length},declarations:`${w}
override ROW_COUNT: u32;
const MAXIMUM_SEARCH_STEPS: u32 = 32u;`,body:`if (index >= 2u) { return; }
  let startHigh = parameters[parametersOffset];
  let startLow = parameters[parametersOffset + 1u];
  let endHigh = parameters[parametersOffset + 2u];
  let endLow = parameters[parametersOffset + 3u];
  if (!isTimeBitsAtLeast(endHigh, endLow, startHigh, startLow)) {
    rangeWords[rangeWordsOffset + index] = 0u;
    return;
  }
  var low = 0u;
  var high = ROW_COUNT;
  for (var searchStep = 0u; searchStep < MAXIMUM_SEARCH_STEPS; searchStep++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    let timeHigh = rowHigh[rowHighOffset + middle];
    let timeLow = ${t.timestampsLow?`rowLow[rowLowOffset + middle]`:`0u`};
    let beforeStart = !isTimeBitsAtLeast(timeHigh, timeLow, startHigh, startLow);
    let afterEnd = !isTimeBitsAtLeast(endHigh, endLow, timeHigh, timeLow);
    let moveLow = select(beforeStart, !afterEnd, index == 1u);
    if (moveLow) { low = middle + 1u; } else { high = middle; }
  }
  rangeWords[rangeWordsOffset + index] = low;`}),p(e,{id:t.id,operation:`GPUTimeWindowFilter`,variant:`sorted-float-bit-publish`,bindings:[{name:`rangeWords`,view:t.range,type:`u32`,access:`read_write`},{name:`total`,view:t.total,type:`u32`,access:`read_write`},...t.firstInstance?[{name:`firstInstance`,view:t.firstInstance,type:`u32`,access:`read_write`}]:[]],invocationCount:1,body:`let firstRow = rangeWords[rangeWordsOffset];
  let rowCount = rangeWords[rangeWordsOffset + 1u] - firstRow;
  rangeWords[rangeWordsOffset + 1u] = rowCount;
  total[totalOffset] = rowCount;
  ${t.firstInstance?`firstInstance[firstInstanceOffset] = firstRow;`:``}`})]}function L(t,n){let r=n.timestamps.length;e(r);let i=n.timestamps.format===`uint32x2`,a=[{name:`params`,view:n.window,type:i?`u32`:`f32`,access:`read`}];r>0&&(a.push({name:`rowTimes`,view:n.timestamps,type:i?`u32`:`f32`,access:`read`}),n.timestampsLow&&a.push({name:`rowTimesLow`,view:n.timestampsLow,type:`f32`,access:`read`})),a.push({name:`rangeOut`,view:n.range,type:`u32`,access:`read_write`},{name:`totalOut`,view:n.total,type:`u32`,access:`read_write`}),n.firstInstance&&a.push({name:`firstInstanceOut`,view:n.firstInstance,type:`u32`,access:`read_write`});let o=i?`${D}
override ROW_COUNT: u32;

fn isRowBeforeStart(row: u32, windowStart: vec2<u32>, windowStartFraction: f32) -> bool {
  let time = vec2<u32>(rowTimes[rowTimesOffset + 2u * row], rowTimes[rowTimesOffset + 2u * row + 1u]);
  return !isTimeWordsAtLeast(time, 0.0, windowStart, windowStartFraction);
}

fn isRowAfterEnd(row: u32, windowEnd: vec2<u32>, windowEndFraction: f32) -> bool {
  let time = vec2<u32>(rowTimes[rowTimesOffset + 2u * row], rowTimes[rowTimesOffset + 2u * row + 1u]);
  return !isTimeWordsAtLeast(windowEnd, windowEndFraction, time, 0.0);
}`:`${E}
override ROW_COUNT: u32;

fn getRowLow(row: u32) -> f32 {
  return ${n.timestampsLow?`rowTimesLow[rowTimesLowOffset + row]`:`0.0`};
}

fn isRowBeforeStart(row: u32, windowStartHigh: f32, windowStartLow: f32) -> bool {
  return !isTimeAtLeast(rowTimes[rowTimesOffset + row], getRowLow(row), windowStartHigh, windowStartLow);
}

fn isRowAfterEnd(row: u32, windowEndHigh: f32, windowEndLow: f32) -> bool {
  return !isTimeAtLeast(windowEndHigh, windowEndLow, rowTimes[rowTimesOffset + row], getRowLow(row));
}`,s=i?`windowStart, windowStartFraction`:`windowStartHigh, windowStartLow`,c=i?`windowEnd, windowEndFraction`:`windowEndHigh, windowEndLow`;return p(t,{id:n.id,operation:`GPUTimeWindowFilter`,variant:i?`sorted-range-words`:`sorted-range`,bindings:a,invocationCount:r===0?1:2,workgroupSize:r===0?32:2,guardIndex:r===0,declarations:r===0?void 0:`${o}
const MAXIMUM_SEARCH_STEPS: u32 = 32u;
var<workgroup> boundaryRows: array<u32, 2>;`,constants:r===0?void 0:{ROW_COUNT:r},body:r===0?`rangeOut[rangeOutOffset] = 0u;
  rangeOut[rangeOutOffset + 1u] = 0u;
  totalOut[totalOutOffset] = 0u;
  ${n.firstInstance?`firstInstanceOut[firstInstanceOutOffset] = 0u;`:``}`:`
  var isWindowValid = false;
  ${i?`
  let windowStart = vec2<u32>(params[paramsOffset + 0u], params[paramsOffset + 1u]);
  let windowEnd = vec2<u32>(params[paramsOffset + 2u], params[paramsOffset + 3u]);
  let windowStartFraction = bitcast<f32>(params[paramsOffset + 4u]);
  let windowEndFraction = bitcast<f32>(params[paramsOffset + 5u]);
  isWindowValid = isTimeWordsAtLeast(windowEnd, windowEndFraction, windowStart, windowStartFraction);`:`
  let windowStartHigh = params[paramsOffset + 0u];
  let windowStartLow = params[paramsOffset + 1u];
  let windowEndHigh = params[paramsOffset + 2u];
  let windowEndLow = params[paramsOffset + 3u];
  isWindowValid = isTimeAtLeast(windowEndHigh, windowEndLow, windowStartHigh, windowStartLow);`}
  var low = 0u;
  if (isWindowValid) {
    var high = ROW_COUNT;
    for (var searchStep = 0u; searchStep < MAXIMUM_SEARCH_STEPS; searchStep++) {
      if (low >= high) { break; }
      let middle = low + (high - low) / 2u;
      var moveLow = false;
      if (index == 0u) {
        moveLow = isRowBeforeStart(middle, ${s});
      } else {
        moveLow = !isRowAfterEnd(middle, ${c});
      }
      if (moveLow) {
        low = middle + 1u;
      } else {
        high = middle;
      }
    }
  }
  boundaryRows[index] = low;
  workgroupBarrier();
  if (index != 0u) { return; }
  let firstRow = boundaryRows[0];
  // An unchecked unsorted input can produce crossed boundaries. Keep the count from wrapping.
  let rowCount = max(firstRow, boundaryRows[1]) - firstRow;
  rangeOut[rangeOutOffset] = firstRow;
  rangeOut[rangeOutOffset + 1u] = rowCount;
  totalOut[totalOutOffset] = rowCount;
  ${n.firstInstance?`firstInstanceOut[firstInstanceOutOffset] = firstRow;`:``}`})}function R(e,t){let n=[{name:`range`,view:t.range,type:`u32`,access:`read_write`},{name:`rowsOut`,view:t.rows,type:`u32`,access:`read_write`}];return p(e,{id:t.id,operation:`GPUTimeWindowFilter`,variant:`sorted-ids`,bindings:n,invocationCount:t.rows.length,body:`let firstRow = range[rangeOffset];
  // The invocation count is the capacity.
  let count = min(range[rangeOffset + 1u], INVOCATION_COUNT);
  if (index >= count) {
    return;
  }
  rowsOut[rowsOutOffset + index] = firstRow + index;`})}function z(e,t){let n=t.timestamps.format===`uint32x2`,r=[{name:`rowTimes`,view:t.timestamps,type:`u32`,access:`read`}];return t.timestampsLow&&r.push({name:`rowTimesLow`,view:t.timestampsLow,type:`u32`,access:`read`}),r.push({name:`violations`,view:t.violations,type:`atomic<u32>`,access:`read_write`}),p(e,{id:t.id,operation:`GPUTimeWindowFilter`,variant:n?`sorted-order-check-words`:`sorted-order-check`,bindings:r,invocationCount:Math.max(t.timestamps.length-1,1),declarations:n?D:w,body:n?`if (index + 1u >= ${t.timestamps.length}u) {
    return;
  }
  let previous = vec2<u32>(rowTimes[rowTimesOffset + 2u * index], rowTimes[rowTimesOffset + 2u * index + 1u]);
  let next = vec2<u32>(rowTimes[rowTimesOffset + 2u * index + 2u], rowTimes[rowTimesOffset + 2u * index + 3u]);
  if (!isTimeWordsAtLeast(next, 0.0, previous, 0.0)) {
    atomicAdd(&violations[violationsOffset], 1u);
  }`:`if (index + 1u >= ${t.timestamps.length}u) {
    return;
  }
  ${t.timestampsLow?`let previousLow = rowTimesLow[rowTimesLowOffset + index];
  let nextLow = rowTimesLow[rowTimesLowOffset + index + 1u];`:`let previousLow = 0u;
  let nextLow = 0u;`}
  if (!isTimeBitsAtLeast(rowTimes[rowTimesOffset + index + 1u], nextLow, rowTimes[rowTimesOffset + index], previousLow)) {
    atomicAdd(&violations[violationsOffset], 1u);
  }`})}var B=t,V=class{id;props;constructor(e){e=r(e,[`id`,`timestamps`,`timestampsLow`,`endTimestamps`,`endTimestampsLow`,`window`,`additionalPredicates`,`sourceIds`,`trackIds`,`output`,`sorted`,`validateOrder`]);let t=r(e.output,[`rows`,`ids`,`status`,`outputMask`,`fadeWeights`,`clipFractions`,`trackVisibleCounts`,`drawInstanceCount`,`rowRange`,`drawFirstInstance`,`orderViolations`]);e=Object.freeze({...e,additionalPredicates:e.additionalPredicates?Object.freeze(e.additionalPredicates.map(e=>{let t=r(e,[`kind`,`mask`]);return Object.freeze({...t,kind:Array.isArray(t.kind)?Object.freeze([...t.kind]):t.kind})})):void 0,output:Object.freeze({...t,status:r(t.status,[`count`,`overflow`,`candidateOverflow`,`requiredCount`])})}),this.id=e.id??`time-window-filter`,this.props=e;let n=this.id,o=e.timestamps.length;v(n,`timestamps length`,o,0,B);let{output:s}=e,c=e.timestamps.format===`uint32x2`;if(e.endTimestamps&&e.endTimestamps.format===`uint32x2`!==c)throw Error(`${n} endTimestamps must have the same format as timestamps`);if(c&&(e.timestampsLow||e.endTimestampsLow))throw Error(`${n} timestampsLow and endTimestampsLow require float32 timestamps`);for(let[t,r]of[[`timestamps`,e.timestamps],[`timestampsLow`,e.timestampsLow],[`endTimestamps`,e.endTimestamps],[`endTimestampsLow`,e.endTimestampsLow],[`output.fadeWeights`,s.fadeWeights]]){let i=c&&(t===`timestamps`||t===`endTimestamps`);for(let e of r?b(r):[])a(e,[i?`uint32x2`:`float32`],`${n} ${t}`);t!==`timestamps`&&g(n,t,e.timestamps,r)}for(let e of s.clipFractions?b(s.clipFractions):[])a(e,[`float32x2`],`${n} output.clipFractions`);g(n,`output.clipFractions`,e.timestamps,s.clipFractions);for(let e of s.outputMask?b(s.outputMask):[])i(e,`${n} output.outputMask`);if(g(n,`output.outputMask`,e.timestamps,s.outputMask),c){if(e.window.format!==`uint32`)throw Error(`${n} uint32x2 word timestamps require a packed uint32 word window`);if(a(e.window,[`uint32`],`${n} window`),e.window.length<8)throw Error(`${n} window must hold 8 uint32 values`)}else{if(e.window.format!==`float32`)throw Error(`${n} float32 timestamps require a float32 window`);if(a(e.window,[`float32`],`${n} window`),e.window.length<8)throw Error(`${n} window must hold 8 float32 values`)}for(let[t,r]of[[`sourceIds`,e.sourceIds],[`trackIds`,e.trackIds],...(e.additionalPredicates??[]).map((e,t)=>[`additionalPredicates[${t}]`,e.mask])]){if(r&&r.length!==o)throw Error(`${n} ${t} length must equal timestamps length`);for(let e of r?b(r):[])i(e,`${n} ${t}`)}if(e.endTimestampsLow&&!e.endTimestamps)throw Error(`${n} endTimestampsLow requires endTimestamps`);if(s.clipFractions&&!e.endTimestamps)throw Error(`${n} output.clipFractions requires endTimestamps`);if(!!e.trackIds!=!!s.trackVisibleCounts)throw Error(`${n} trackIds and output.trackVisibleCounts must be given together`);if(s.trackVisibleCounts&&(i(s.trackVisibleCounts,`${n} output.trackVisibleCounts`),s.trackVisibleCounts.length<1))throw Error(`${n} output.trackVisibleCounts must contain at least one track`);if(l(n,!!s.rows,`output.rows is required for accepted source-row indices`),S(n,{ids:s.rows,status:s.status}),l(n,!!e.sourceIds==!!s.ids,`sourceIds and output.ids must be supplied together; use output.rows for row indices`),s.ids&&(i(s.ids,`${n} output.ids`),l(n,s.ids.length===s.rows.length,`output.ids length must equal output.rows length`),x(n,[s.ids],[s.rows])),this.validateSorted(),s.drawInstanceCount&&(i(s.drawInstanceCount,`${n} output.drawInstanceCount`),s.drawInstanceCount.length<1))throw Error(`${n} output.drawInstanceCount must contain one uint32 row`);let u=o>0&&s.rows.length>=o;e.sorted||(u&&x(n,[s.rows],[s.outputMask]),s.trackVisibleCounts&&x(n,[s.trackVisibleCounts],[s.outputMask]));let d=!!e.additionalPredicates?.length;{let t={rows:s.rows,ids:s.ids,count:s.status.count,overflow:s.status.overflow,candidateOverflow:s.status.candidateOverflow,requiredCount:s.status.requiredCount,outputMask:s.outputMask,fadeWeights:s.fadeWeights,clipFractions:s.clipFractions,trackVisibleCounts:s.trackVisibleCounts,drawInstanceCount:s.drawInstanceCount,rowRange:s.rowRange,drawFirstInstance:s.drawFirstInstance,orderViolations:s.orderViolations},r=[[d?void 0:s.outputMask,s.fadeWeights,s.clipFractions],[s.status.count,s.status.overflow,s.status.candidateOverflow,s.status.requiredCount,s.drawInstanceCount,...!e.sorted&&!u?[s.rows]:[]],[s.rowRange,s.drawFirstInstance],...e.sorted?[[s.rows,s.rowRange]]:u?[[s.rows,s.outputMask]]:[],...s.trackVisibleCounts?[[s.trackVisibleCounts,s.outputMask]]:[]];k(n,t,{separateDispatches:!0});for(let e of r)k(n,Object.fromEntries(e.map((e,n)=>[Object.entries(t).find(([,t])=>t===e)?.[0]??String(n),e])))}x(n,[e.output.ids,e.output.rows,e.output.status.count,e.output.status.overflow,e.output.status.candidateOverflow,e.output.status.requiredCount,s.outputMask,s.fadeWeights,s.clipFractions,s.trackVisibleCounts,s.drawInstanceCount,s.rowRange,s.drawFirstInstance,s.orderViolations],[e.timestamps,e.timestampsLow,e.endTimestamps,e.endTimestampsLow,e.window,e.sourceIds,e.trackIds,...(e.additionalPredicates??[]).map(e=>e.mask)])}validateSorted(){let{props:e,id:t}=this,{output:n}=e,r=[[`output.rowRange`,n.rowRange],[`output.drawFirstInstance`,n.drawFirstInstance],[`validateOrder`,e.validateOrder]];if(e.sorted){if(e.endTimestamps)throw Error(`${t} sorted requires instant timestamps`);if(e.additionalPredicates?.length||e.trackIds)throw Error(`${t} sorted does not support additionalPredicates or trackIds`);for(let[n,r]of[[`timestamps`,e.timestamps],[`timestampsLow`,e.timestampsLow],[`sourceIds`,e.sourceIds]])if(y(r))throw Error(`${t} sorted requires a single packed ${n} view`);if(n.rowRange&&(i(n.rowRange,`${t} output.rowRange`),n.rowRange.length<2))throw Error(`${t} output.rowRange must contain two uint32 rows`);if(n.drawFirstInstance&&(i(n.drawFirstInstance,`${t} output.drawFirstInstance`),n.drawFirstInstance.length<1))throw Error(`${t} output.drawFirstInstance must contain one uint32 row`);if(!!e.validateOrder!=!!n.orderViolations)throw Error(`${t} validateOrder and output.orderViolations must be given together`);if(n.orderViolations&&(i(n.orderViolations,`${t} output.orderViolations`),n.orderViolations.length<1))throw Error(`${t} output.orderViolations must contain one uint32 row`)}else{for(let[e,n]of r)if(n)throw Error(`${t} ${e} requires sorted`);if(n.orderViolations)throw Error(`${t} output.orderViolations requires sorted and validateOrder`)}}getCommandNodes(e){let{props:t,id:r}=this,{output:i,trackIds:a}=t,{outputMask:s,trackVisibleCounts:c,drawInstanceCount:l}=i,p=t.additionalPredicates??[];O(e,r,Object.fromEntries([t.timestamps,t.timestampsLow,t.endTimestamps,t.endTimestampsLow,t.window,t.sourceIds,s,i.fadeWeights,i.clipFractions,a,c,l,i.rowRange,i.drawFirstInstance,i.orderViolations,i.ids,i.rows,i.status.count,i.status.overflow,i.status.candidateOverflow,i.status.requiredCount,...p.map(e=>e.mask)].map((e,t)=>[`view[${t}]`,e])));let m=t.timestamps.length,g=t.sorted?2:Math.max(m,2);if(h(e.device,r,`visibility scratch`,g*4,`reduce the total timestamp rows`),_(r,`visibility scratch byteLength`,g*4,e.device.limits.maxBufferSize),t.sorted)return this.getSortedCommandNodes(e);let v=p.length>0,y=[],b=!v&&s?s:d(e,`${r}-time-mask`,t.timestamps);y.push(...T(e,{id:`${r}-classify`,timestamps:t.timestamps,timestampsLow:t.timestampsLow,endTimestamps:t.endTimestamps,endTimestampsLow:t.endTimestampsLow,window:t.window,mask:b,fadeWeights:i.fadeWeights,clipFractions:i.clipFractions}));let x=b;v&&(x=s??(c?d(e,`${r}-mask`,t.timestamps):void 0));let S=m>0&&i.rows.length>=m,C=n(e,`${r}-total`,`uint32`,1),w=S?i.rows:n(e,`${r}-compact-ids`,`uint32`,m),E=H(b),D=x===b?E:x?H(x):void 0;return y.push(...new u({id:`${r}-visibility`,predicates:[{kind:`time-range`,mask:E},...p.map(e=>({...e,mask:H(e.mask)}))],output:w,count:C,outputMask:D}).getCommandNodes(e)),a&&c&&x&&y.push(...new o({id:`${r}-track-counts`,keys:H(a),mask:D,output:c}).getCommandNodes(e)),y.push(f(e,{id:`${r}-publish`,operation:`GPUTimeWindowFilter`,requiredCount:C,compactIds:S?void 0:w,output:{ids:i.rows,status:i.status},extraCounts:l?[l]:[]})),[...y,...this.getIdentityNodes(e)]}getSortedCommandNodes(e){let{props:t,id:r}=this,{output:i}=t,a=t.timestamps,o=t.timestampsLow,s=[];i.orderViolations&&(s.push(m(e,{id:`${r}-order-fill`,operation:`GPUTimeWindowFilter`,view:i.orderViolations,type:`u32`,value:`0u`,componentCount:1})),a.length>=2&&s.push(z(e,{id:`${r}-order-check`,timestamps:a,timestampsLow:o,violations:i.orderViolations})));let c=i.rowRange??n(e,`${r}-range`,`uint32`,2),l=n(e,`${r}-total`,`uint32`,1),u={id:`${r}-range-search`,timestamps:a,timestampsLow:o,window:t.window,range:c,total:l,firstInstance:i.drawFirstInstance};return s.push(...a.format===`float32`&&a.length>0?I(e,u):[L(e,u)]),(i.outputMask||i.fadeWeights)&&s.push(...T(e,{id:`${r}-classify`,timestamps:t.timestamps,timestampsLow:t.timestampsLow,window:t.window,mask:i.outputMask??d(e,`${r}-time-mask`,a),fadeWeights:i.fadeWeights})),i.rows.length>0&&a.length>0&&s.push(R(e,{id:`${r}-ids`,range:c,rows:i.rows})),s.push(f(e,{id:`${r}-publish`,operation:`GPUTimeWindowFilter`,requiredCount:l,output:{ids:i.rows,status:i.status},extraCounts:i.drawInstanceCount?[i.drawInstanceCount]:[]})),[...s,...this.getIdentityNodes(e)]}getIdentityNodes(e){let{output:t,sourceIds:n,timestamps:r}=this.props;return!t.ids||t.rows.length===0||r.length===0?[]:new s({id:`${this.id}-identities`,source:H(n),indices:t.rows,output:t.ids}).getCommandNodes(e)}};function H(e){return y(e)?new c({...e,data:[...b(e)]}):e}var U=2500,W=18,G=[.07,.05,.95,.24];function K({world:e}){let t=P({width:e.width,height:.71},U);for(let e=0;e<U;e++)t.positions[e*2+1]+=.29;let n=new Float32Array(W);for(let e of t.hours)n[Math.min(17,Math.floor(e))]++;return{...t,world:e,hourly:n}}function q(e,t){return(G[0]+t/W*(G[2]-G[0]))*e.world.width}var J=A({parameters:F,caption:`Midwest flashes inside the window, in hours since May 21, 2024, 12:00 UTC; the strip is the hourly flash count with the window marked.`,createInputs:K,build(e,t){let n=e.upload(`timestamps`,`float32`,t.hours),r=e.upload(`positions`,`float32x2`,t.positions),i=e.allocate(`window`,`float32`,8),a=e.allocate(`fade-weights`,`float32`,U);e.graph.add(new V({timestamps:n.view,window:i.view,output:{rows:e.allocate(`rows`,`uint32`,U).view,status:{count:e.allocate(`count`,`uint32`,1).view,overflow:e.allocate(`overflow`,`uint32`,1).view},fadeWeights:a.view}}));let o=e.upload(`hourly`,`float32`,t.hourly),s=e.allocate(`hourly-inside`,`float32`,W);return{outputs:{positions:r,timestamps:n,fadeWeights:a,hourly:o,hourlyInside:s},update:e=>{let n=Math.max(e.end,e.start);i.write(C({start:e.start,end:n,startFadeDuration:e.startFadeDuration})),s.write(Float32Array.from(t.hourly,(t,r)=>r+1>e.start&&r<n?t:0))}}},rebuildOn:[],interaction:{kind:`window`,hint:`center and length of the window`,rest:[.55,.5],resolve(e,{inputs:t,values:n}){let r=N(F,`start`),i=N(F,`end`),a=M((e.unitX-.05)/.9,0,1)*W,o=2+12*M((.95-e.unitY)/.9,0,1),s=j(r,a-o/2),c=j(i,a+o/2),l=0;for(let e of t.hours)e>=s&&e<=c&&l++;return{values:{start:s,end:c},glyphs:[{shape:`box`,minimum:[q(t,s),G[1]*t.world.height],maximum:[q(t,c),G[3]*t.world.height]},{shape:`line`,from:[q(t,s),G[3]*t.world.height],to:[q(t,Math.min(W,s+n.startFadeDuration)),G[3]*t.world.height*.55]}],readout:`window ${s}-${c} h · fade ${n.startFadeDuration} h · ${l} flashes`}}},draw:({inputs:e,outputs:t})=>[{layer:`dots`,context:!0,positions:t.positions,color:[.4,.45,.55,.45],radius:2.4},{layer:`dots`,positions:t.positions,values:t.fadeWeights,ramp:`sequential`,range:[0,1],fade:!0,radius:3.6},{layer:`chart`,kind:`bars`,context:!0,values:t.hourly,range:[0,Math.max(...e.hourly)],rectangle:G},{layer:`chart`,kind:`bars`,color:[.2,.55,.9,1],values:t.hourlyInside,range:[0,Math.max(...e.hourly)],rectangle:G}]});export{J as default};