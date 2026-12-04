import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,h as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{C as i,D as a,N as o,_ as s,j as c,v as l,w as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,n as p}from"./trajectory-binding-validation-wnXxmVgH.js";import{n as m,r as h}from"./scan-total-B7xJNn_n.js";import{s as g,t as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as v}from"./trajectory-common-pdQAJP1C.js";import{d as y,f as b,p as x}from"./trajectory-metrics-kernels-BoQp61qN.js";import{t as S}from"./movement-common-CynR-2Ys.js";import{n as C}from"./define-run-CmSjKmXo.js";import{I as w,s as T}from"./pointer-overlay-BrluZLp7.js";import{d as E,l as D,n as O,r as k,u as A}from"./movement-_Ltf_jN0.js";import{n as j}from"./units-Boef4ppn.js";import{c as M}from"./entry-preview-BpX85BBF.js";var N=`GPUTrajectorySplit`,P=4294967295,F=4294967294,I=`
fn wordGapExceeds(later: vec2u, earlier: vec2u, maximumGap: f32) -> bool {
  // The positive difference of two signed Int64 instants can span almost 2^64 ticks.
  if (timeWordsCompare(later, earlier) <= 0i || maximumGap >= 18446744073709551616.0) {
    return false;
  }
  let difference = timeWordsSubtract(later, earlier);
  // For an integer difference, exceeding a nonnegative threshold means exceeding its floor.
  var threshold: vec2u;
  if (maximumGap < 4294967296.0) {
    threshold = vec2u(u32(maximumGap), 0u);
  } else {
    // At and above 2^32, every finite f32 is an integer. Recover its significand and shift.
    let bits = bitcast<u32>(maximumGap);
    let significand = (bits & 0x007fffffu) | 0x00800000u;
    let shift = (bits >> 23u) - 150u;
    if (shift < 32u) {
      threshold = vec2u(significand << shift, significand >> (32u - shift));
    } else {
      threshold = vec2u(0u, significand << (shift - 32u));
    }
  }
  return difference.y > threshold.y ||
    (difference.y == threshold.y && difference.x > threshold.x);
}
`;function L(t,n=new Float32Array(4)){let{maximumGap:r}=t;return d(N,`maximumGap`,r,0),e(N,n.length>=4,`parameter target must contain 4 float32 values`),n.set([r,0,0,0]),n}var R=class{id;props;segmentCapacity;rowCapacity;estimatedCommandNodeCount;constructor(t){let{staypointStatus:n,output:i}=t,a={...t,staypointStatus:n&&r(n,[`overflow`,`candidateOverflow`]),output:{...i,status:r(i.status,[`count`,`overflow`,`requiredCount`,`candidateOverflow`])}};this.id=a.id??`trajectory-split`,this.props=a;let d=this.id,{positions:p,timestamps:m,trackOffsets:h,output:g,mode:_}=a;c(p,[`float32x2`],`${d} positions`),c(m,[`float32`,`uint32x2`],`${d} timestamps`),c(h,[`uint32`],`${d} trackOffsets`),s(d,`positions rows`,p.length,0,P),s(d,`trackOffsets rows`,h.length,1,P),o(d,`timestamps`,m,p.length),v(d,m,a.temporalContext),e(d,[`gap`,`stop`,`value-change`].includes(_),`mode must be 'gap', 'stop' or 'value-change'`),_===`gap`?(e(d,!!a.parameters,`mode 'gap' requires parameters`),c(a.parameters,[`float32`],`${d} parameters`),e(d,a.parameters.length>=4,`parameters must hold 4 float32 values`)):_===`stop`?(e(d,!!a.staypointIds,`mode 'stop' requires staypointIds`),c(a.staypointIds,[`uint32`],`${d} staypointIds`),o(d,`staypointIds`,a.staypointIds,p.length)):(e(d,!!a.values,`mode 'value-change' requires values`),c(a.values,[`uint32`],`${d} values`),o(d,`values`,a.values,p.length));let{overflow:y,candidateOverflow:b}=a.staypointStatus??{};e(d,!(y||b)||_===`stop`,`staypointStatus is supported in mode 'stop'`),e(d,!(y||b)||!!g.status.candidateOverflow,`output.status.candidateOverflow is required with staypointStatus; pass a one-row uint32 view`);for(let[e,t]of Object.entries({overflow:y,candidateOverflow:b}))t&&(c(t,[`uint32`],`${d} staypointStatus.${e}`),o(d,`staypointStatus.${e}`,t,1));c(g.segmentOffsets,[`uint32`],`${d} output.segmentOffsets`),c(g.segmentTracks,[`uint32`],`${d} output.segmentTracks`),c(g.rowIds,[`uint32`],`${d} output.rowIds`),s(d,`output.segmentTracks`,g.segmentTracks.length,1,F),s(d,`output.rowIds`,g.rowIds.length),this.segmentCapacity=g.segmentTracks.length,this.rowCapacity=g.rowIds.length,o(d,`output.segmentOffsets`,g.segmentOffsets,this.segmentCapacity+1),g.positions&&(c(g.positions,[`float32x2`],`${d} output.positions`),o(d,`output.positions`,g.positions,this.rowCapacity)),g.timestamps&&(c(g.timestamps,[m.format],`${d} output.timestamps`),o(d,`output.timestamps`,g.timestamps,this.rowCapacity));for(let[e,t]of Object.entries(g.status))t&&(c(t,[`uint32`],`${d} output.status.${e}`),o(d,`output.status.${e}`,t,1));u(d,this.getOutputViews(),this.getInputViews()),u(d,[g.positions,g.timestamps],[g.rowIds]),f(d,[{segmentOffsets:g.segmentOffsets,segmentTracks:g.segmentTracks,rowIds:g.rowIds},{segmentOffsets:g.segmentOffsets,count:g.status.count,overflow:g.status.overflow,requiredCount:g.status.requiredCount},{candidateOverflow:g.status.candidateOverflow},{positions:g.positions,timestamps:g.timestamps}]),this.estimatedCommandNodeCount=44+Number(!!g.status.candidateOverflow),l(d,this.estimatedCommandNodeCount)}getInputViews(){let{props:e}=this;return[e.positions,e.timestamps,e.trackOffsets,e.parameters,e.staypointIds,e.staypointStatus?.overflow,e.staypointStatus?.candidateOverflow,e.values]}getOutputViews(){let{output:e}=this.props;return[e.segmentOffsets,e.segmentTracks,e.rowIds,e.status.count,e.status.overflow,e.status.requiredCount,e.status.candidateOverflow,e.positions,e.timestamps]}getCommandNodes(e){let{id:r,props:o,segmentCapacity:s,rowCapacity:c}=this,{positions:l,trackOffsets:u,output:d,mode:f}=o;a(r,e,[...this.getInputViews(),...this.getOutputViews()]);let v=l.length,C=u.length-1;for(let[t,a]of Object.entries({positions:l,timestamps:o.timestamps,trackOffsets:u,parameters:o.parameters,staypointIds:o.staypointIds,values:o.values,"output.segmentOffsets":d.segmentOffsets,"output.segmentTracks":d.segmentTracks,"output.rowIds":d.rowIds,"output.positions":d.positions,"output.timestamps":d.timestamps,...Object.fromEntries(Object.entries(d.status).map(([e,t])=>[`output.status.${e}`,t]))}))a&&i(e.device,r,t,n(a).size,t===`positions`?`split the tracks over several graphs`:`reduce the view binding range`);p(e,r,o),i(e.device,r,`track scan scratch`,C*4,`split the tracks over several graphs`),i(e.device,r,`total scratch`,4,`use a device with storage bindings`);let w=b(o),T=t(e,`${r}-segment-counts`,`uint32`,C),E=t(e,`${r}-row-counts`,`uint32`,C),D=t(e,`${r}-track-segment-offsets`,`uint32`,C),O=t(e,`${r}-track-row-offsets`,`uint32`,C),k=t(e,`${r}-total-segments`,`uint32`,1),A=t(e,`${r}-total-rows`,`uint32`,1),j=!!(d.positions||d.timestamps),M=w===`words`?`wordGapExceeds(getTimeWords(row), getTimeWords(row - 1u), parameters[parametersOffset])`:`timeDifferenceRows(row, row - 1u) > parameters[parametersOffset]`,F=`${m}
${f===`gap`?x(w):``}
${f===`gap`&&w===`words`?I:``}
fn breakBefore(row: u32) -> bool {
  ${f===`gap`?`return parameters[parametersOffset] > 0.0 && ${M};`:f===`stop`?`return staypointIds[staypointIdsOffset + row] != ${S};`:`return values[valuesOffset + row] != values[valuesOffset + row - 1u];`}
}
fn isExcludedRow(row: u32) -> bool {
  ${f===`stop`?`return staypointIds[staypointIdsOffset + row] != ${S};`:`return false;`}
}`,L=f===`gap`?[...y(o),{name:`parameters`,view:o.parameters,type:`f32`,access:`read`}]:f===`stop`?[{name:`staypointIds`,view:o.staypointIds,type:`u32`,access:`read`}]:[{name:`values`,view:o.values,type:`u32`,access:`read`}],R=f===`value-change`,z=e=>`let begin = min(trackOffsets[trackOffsetsOffset + index], ${v}u);
  let end = min(trackOffsets[trackOffsetsOffset + index + 1u], ${v}u);
  var segmentTotal = 0u;
  var rowTotal = 0u;
  ${e?`let segmentBase = trackSegmentOffsets[trackSegmentOffsetsOffset + index];
  let rowBase = trackRowOffsets[trackRowOffsetsOffset + index];
  if (segmentBase >= ${s}u || rowBase >= ${c}u) { return; }`:``}
  var runStart = begin;
  while (runStart < end) {
    if (isExcludedRow(runStart)) { runStart++; continue; }
    var runEnd = runStart + 1u;
    while (runEnd < end && !breakBefore(runEnd)) { runEnd++; }
    let hasOverlap = ${R?`runEnd < end`:`false`};
    let emittedRows = runEnd - runStart + select(0u, 1u, hasOverlap);
    if (emittedRows >= 2u) {
      ${e?`let segmentIndex = getSaturatedScanSum(segmentBase, segmentTotal);
      let firstOut = getSaturatedScanSum(rowBase, rowTotal);
      if (segmentIndex >= ${s}u || emittedRows > ${c}u - firstOut) {
        break;
      }
      let endOut = firstOut + emittedRows;
      segmentOffsetsOut[segmentOffsetsOutOffset + segmentIndex + 1u] = endOut;
      ${c===P?`// An end at the sentinel value can only belong to the last retained segment.
      if (endOut == ${S}) {
        segmentOffsetsOut[segmentOffsetsOutOffset] = segmentIndex + 1u;
      }`:``}
      segmentTracks[segmentTracksOffset + segmentIndex] = index;
      for (var offset = 0u; offset < emittedRows; offset++) {
        rowIds[rowIdsOffset + firstOut + offset] = runStart + offset;
      }`:``}
      segmentTotal++;
      rowTotal = getSaturatedScanSum(rowTotal, emittedRows);
    }
    runStart = runEnd;
  }
  ${e?``:`segmentCounts[segmentCountsOffset + index] = segmentTotal;
  rowCounts[rowCountsOffset + index] = rowTotal;`}`,B=[...L,{name:`trackOffsets`,view:u,type:`u32`,access:`read`}],V=[g(e,{id:`${r}-count`,operation:N,variant:`${f}-${w}`,invocationCount:C,bindings:[...B,{name:`segmentCounts`,view:T,type:`u32`,access:`read_write`},{name:`rowCounts`,view:E,type:`u32`,access:`read_write`}],declarations:F,body:z(!1)}),...h(e,{id:`${r}-segment-prefix`,operation:N,counts:T,offsets:D,rowCount:C,total:k}),...h(e,{id:`${r}-row-prefix`,operation:N,counts:E,offsets:O,rowCount:C,total:A}),_(e,{id:`${r}-offsets-sentinel`,operation:N,view:d.segmentOffsets,type:`u32`,value:S}),_(e,{id:`${r}-tracks-sentinel`,operation:N,view:d.segmentTracks,type:`u32`,value:S}),g(e,{id:`${r}-write`,operation:N,variant:`${f}-${w}`,invocationCount:C,bindings:[...B,{name:`trackSegmentOffsets`,view:D,type:`u32`,access:`read`},{name:`trackRowOffsets`,view:O,type:`u32`,access:`read`},{name:`segmentOffsetsOut`,view:d.segmentOffsets,type:`u32`,access:`read_write`},{name:`segmentTracks`,view:d.segmentTracks,type:`u32`,access:`read_write`},{name:`rowIds`,view:d.rowIds,type:`u32`,access:`read_write`}],declarations:F,body:z(!0)}),g(e,{id:`${r}-status`,operation:N,invocationCount:1,bindings:[{name:`totalSegments`,view:k,type:`u32`,access:`read`},...j?[{name:`retainedRows`,view:A,type:`u32`,access:`read_write`}]:[],{name:`segmentOffsetsOut`,view:d.segmentOffsets,type:`u32`,access:`read_write`},{name:`count`,view:d.status.count,type:`u32`,access:`read_write`},{name:`overflow`,view:d.status.overflow,type:`u32`,access:`read_write`},...d.status.requiredCount?[{name:`requiredCount`,view:d.status.requiredCount,type:`u32`,access:`read_write`}]:[]],body:`let segments = totalSegments[totalSegmentsOffset];
  // Each retained segment wrote its end offset. Find the first untouched slot.
  var low = 0u;
  var high = min(segments, ${s}u);
  for (var step = 0u; step < 32u; step++) {
    if (low >= high) { break; }
    let middle = low + (high - low) / 2u;
    if (segmentOffsetsOut[segmentOffsetsOutOffset + middle + 1u] == ${S}) {
      high = middle;
    } else {
      low = middle + 1u;
    }
  }
  ${c===P?`let markedCount = segmentOffsetsOut[segmentOffsetsOutOffset];
  if (markedCount != ${S}) { low = markedCount; }`:``}
  segmentOffsetsOut[segmentOffsetsOutOffset] = 0u;
  count[countOffset] = low;
  overflow[overflowOffset] = select(0u, 1u, low < segments);
  ${j?`retainedRows[retainedRowsOffset] = segmentOffsetsOut[segmentOffsetsOutOffset + low];`:``}
  ${d.status.requiredCount?`requiredCount[requiredCountOffset] = segments;`:``}`})];if(j&&V.push(g(e,{id:`${r}-gather`,operation:N,invocationCount:c,bindings:[{name:`rowIds`,view:d.rowIds,type:`u32`,access:`read`},{name:`retainedRows`,view:A,type:`u32`,access:`read`},...d.positions?[{name:`positions`,view:l,type:`f32`,access:`read`},{name:`outPositions`,view:d.positions,type:`f32`,access:`read_write`}]:[],...d.timestamps?[...y(o),{name:`outTimes`,view:d.timestamps,type:d.timestamps.format===`uint32x2`?`u32`:`f32`,access:`read_write`}]:[]],body:`if (index < retainedRows[retainedRowsOffset]) {
    let row = rowIds[rowIdsOffset + index];
    ${d.positions?`outPositions[outPositionsOffset + 2u * index] = positions[positionsOffset + 2u * row];
    outPositions[outPositionsOffset + 2u * index + 1u] = positions[positionsOffset + 2u * row + 1u];`:``}
    ${d.timestamps?d.timestamps.format===`uint32x2`?`outTimes[outTimesOffset + 2u * index] = timestamps[timestampsOffset + 2u * row];
    outTimes[outTimesOffset + 2u * index + 1u] = timestamps[timestampsOffset + 2u * row + 1u];`:`outTimes[outTimesOffset + index] = timestamps[timestampsOffset + row];`:``}
  }`})),d.status.candidateOverflow){let t=[o.staypointStatus?.overflow,o.staypointStatus?.candidateOverflow].flatMap((e,t)=>e?[{name:`loss${t}`,view:e,type:`u32`,access:`read`}]:[]),n=t.map(({name:e})=>`${e}[${e}Offset] != 0u`).join(` || `)||`false`;V.push(g(e,{id:`${r}-staypoint-loss-status`,operation:N,invocationCount:1,bindings:[...t,{name:`candidateOverflow`,view:d.status.candidateOverflow,type:`u32`,access:`read_write`}],body:`candidateOverflow[candidateOverflowOffset] = select(0u, 1u, ${n});`}))}return V}},z=[`gap`,`stop`,`value-change`],B=8,V=4,H={distanceThreshold:.004,timeThreshold:10,maximumGap:0},U=C({parameters:M,caption:`Eight Bay vessel tracks. Colors are the new segments, amber lines the steps cut in mode gap; mode value-change uses the quarter of the day as its per-row value.`,createInputs:({world:e})=>{let t=k(e,B),n=[];for(let e=0;e<t.trackCount;e++)for(let r=t.trackOffsets[e];r<t.trackOffsets[e+1]-1;r++)n.push(t.timestamps[r+1]-t.timestamps[r]);let r=T(M,`maximumGap`).default,i=0;n.forEach((e,t)=>{Math.abs(e-r-.5)<Math.abs(n[i]-r-.5)&&(i=t)});let a=Uint32Array.from(t.timestamps,e=>Math.min(3,Math.floor(e/t.duration*V)));return{...t,stepDurations:n,restStep:i,blocks:a}},build(e,t,n){let r=z[n.mode],i=A(e,t),a=t.rowCount,o=t.rowCount*2,s=e.allocate(`segment-offsets`,`uint32`,a+1),c=e.allocate(`segment-tracks`,`uint32`,a),l=e.allocate(`row-ids`,`uint32`,o),u=e.allocate(`segment-count`,`uint32`,1),d=e.allocate(`segment-overflow`,`uint32`,1),f=e.allocate(`split-candidate-overflow`,`uint32`,1),p=e.allocate(`copied-positions`,`float32x2`,o),m=e.allocate(`split-parameters`,`float32`,4),h=r===`stop`?O(e,t,i):null;return e.graph.add(new R({mode:r,positions:i.positions.view,timestamps:i.timestamps.view,trackOffsets:i.trackOffsets.view,parameters:r===`gap`?m.view:void 0,staypointIds:h?.rowStaypointIds.view,staypointStatus:h?{overflow:h.overflow.view,candidateOverflow:h.candidateOverflow.view}:void 0,values:r===`value-change`?e.upload(`blocks`,`uint32`,t.blocks).view:void 0,output:{segmentOffsets:s.view,segmentTracks:c.view,rowIds:l.view,status:{count:u.view,overflow:d.view,candidateOverflow:f.view},positions:p.view}})),{outputs:{segments:e.upload(`segments`,`float32x4`,t.segments),positions:i.positions,rowIds:l,segmentOffsets:s,segmentCount:u,overflow:d,candidateOverflow:f,copiedPositions:p},update:e=>{m.write(L({maximumGap:e.maximumGap})),h&&E(h,H)}}},async afterRun({inputs:e,outputs:t,values:n,upload:r}){let[i,a,o,s]=await Promise.all([D(t.segmentCount),D(t.segmentOffsets),D(t.overflow),D(t.candidateOverflow)]),c=o[0]||s[0]?0:Math.min(i[0],a.length-1),l=c>0?a[c]:0,u=[],d=new Uint32Array(t.copiedPositions.length);for(let e=0;e<c;e++)for(let t=a[e];t<a[e+1];t++)d[t]=e,t+1<a[e+1]&&u.push(t,t+1);let f=[];return Math.round(n.mode)===0&&e.stepDurations.forEach((t,r)=>{t>n.maximumGap&&f.push(...e.segments.slice(r*4,r*4+4))}),{cutCount:f.length/4,cuts:r(`cuts`,`float32x4`,Float32Array.from(f.length?f:[0,0,0,0])),segmentCount:c,rowTotal:l,labels:r(`labels`,`uint32`,d),edges:r(`segment-edges`,`uint32x2`,Uint32Array.from(u.length?u:[0,0]))}},rebuildOn:[`mode`],buildCache:3,interaction:{kind:`level`,hint:`pick a step`,rest:({toUnit:e,inputs:t})=>e([(t.segments[t.restStep*4]+t.segments[t.restStep*4+2])/2,(t.segments[t.restStep*4+1]+t.segments[t.restStep*4+3])/2]),resolve(e,{inputs:t,values:n,peek:r,outputs:i}){let a=w(t.segments,e.x,e.y,t.segmentCount);if(!a)return{};let o=T(M,`maximumGap`),s=t.stepDurations[a.index],c=Math.min(o.max,Math.max(o.min,Math.floor(s))),l=r(i.segmentCount),u=r(i.overflow),d=r(i.candidateOverflow);return!l||!u||!d?{}:u[0]||d[0]?{values:{maximumGap:c},readout:`Segments unavailable due to an incomplete result`}:{values:{maximumGap:c},glyphs:[{shape:`line`,from:[t.segments[a.index*4],t.segments[a.index*4+1]],to:[t.segments[a.index*4+2],t.segments[a.index*4+3]]},{shape:`crosshair`,at:a.point}],readout:n.mode===0?`maximumGap ${j(c)} · step ${j(s)} · ${l[0]} segments`:`mode ${z[n.mode]}${n.mode===2?` (label: quarter of the day)`:``} · ${l[0]} segments`}}},draw:({inputs:e,outputs:t,extra:n})=>[{layer:`lines`,context:!0,segments:t.segments,count:e.segmentCount},...n?.rowTotal?[{layer:`segments`,nodes:t.copiedPositions,edges:n.edges,values:n.labels,radius:3}]:[],...n?.cutCount?[{layer:`lines`,segments:n.cuts,count:n.cutCount,radius:1.5,color:[1,.7,.2,.9]}]:[]]});export{U as default};