import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{p as t}from"./movement-_Ltf_jN0.js";import{a as n,n as r,r as i}from"./trajectory-binding-validation-wnXxmVgH.js";import{c as a,d as o,n as s}from"./construction-snapshot-DoJVhTks.js";import{t as c}from"./gpu-compaction-By9Qv3eQ.js";import{S as l,a as u,b as d,h as f}from"./spatial-context-DmS4L1rK.js";import{n as p}from"./status-MPS6789t.js";import{C as m,D as h,N as g,_,j as v,w as y}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as b,t as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as S}from"./trajectory-location-membership-BkLK-j6u.js";import{t as C}from"./geodesic-wgsl-BfTTZBab.js";import{t as w}from"./movement-common-CynR-2Ys.js";import{t as T}from"./binary-search-wgsl-KqEjkes6.js";var E=`GPUTrajectoryLocations`,D=Object.freeze({...u,measure:`distance`});function O(e,t=new Float32Array(4)){if(!Number.isFinite(Math.fround(e.epsilon))||Math.fround(e.epsilon)<=0)throw Error(`Location epsilon must be finite and positive`);return l(`GPUTrajectoryLocations`,e.spatialContext,e.epsilon),t.set([e.epsilon,0,0,0]),t}var k=[`count`,`iterationCount`,`converged`,`complete`,`iterationLimitReached`];function A(e){return s(e??{},k)}function j(t,n){e(t,!!n.output.status?.iterationLimitReached,`output.status.iterationLimitReached is required; pass a one-row uint32 view`)}var M=class{id;props;spatialContext;maximumIterations;capacity;constructor(t){let r=s(t,[`id`,`spatialContext`,`centroids`,`tracks`,`count`,`staypointStatus`,`parameters`,`maximumIterations`,`output`]),o=s(r.output,[`locationIds`,`centers`,`status`]),c=Object.freeze({...r,staypointStatus:r.staypointStatus?s(r.staypointStatus,[`overflow`,`candidateOverflow`]):void 0,spatialContext:r.spatialContext?a(r.spatialContext):void 0,output:Object.freeze({...o,status:A(o.status)})});this.id=c.id??`trajectory-locations`;let l=this.id;j(l,c),this.props=c,this.spatialContext=d(l,c.spatialContext,D);let{centroids:u,tracks:f,count:m,parameters:h,output:b}=c;v(u,[`float32x2`],`${l} centroids`),v(f,[`uint32`],`${l} tracks`);for(let[e,t]of Object.entries(c.staypointStatus??{}))t&&(v(t,[`uint32`],`${l} staypointStatus.${e}`),g(l,`staypointStatus.${e}`,t,1));v(m,[`uint32`],`${l} count`),v(h,[`float32`],`${l} parameters`),v(b.locationIds,[`uint32`],`${l} output.locationIds`),p(`${l} output.status`,b.status);for(let[e,t]of Object.entries(b.status))t&&v(t,[`uint32`],`${l} output.status.${e}`);e(l,m.length>=1,`count must contain one uint32 row`),this.capacity=u.length,g(l,`tracks`,f,this.capacity),g(l,`output.locationIds`,b.locationIds,this.capacity),_(l,`staypoint capacity`,this.capacity),e(l,h.length>=4,`parameters must hold 4 float32 values`),b.centers&&(v(b.centers,[`float32x2`],`${l} output.centers`),g(l,`output.centers`,b.centers,this.capacity)),this.maximumIterations=c.maximumIterations===void 0?32:c.maximumIterations,_(l,`maximumIterations`,this.maximumIterations,0,256),i(this.id,this.props.output),n(this.id,[{iterationCount:b.status.iterationCount,converged:b.status.converged,iterationLimitReached:b.status.iterationLimitReached}]),y(l,[b.locationIds,b.status.count,b.status.iterationCount,b.status.converged,b.status.iterationLimitReached,b.status.complete,b.centers],[u,f,m,h,...Object.values(c.staypointStatus??{})])}getCommandNodes(e){let{props:n,id:i,capacity:a,maximumIterations:s}=this,{centroids:l,tracks:u,parameters:d,output:p}=n;h(i,e,[l,u,n.count,d,...Object.values(n.staypointStatus??{}),p.locationIds,p.status.count,p.status.iterationCount,p.status.converged,p.status.iterationLimitReached,p.status.complete,p.centers]),m(e.device,i,`centroids`,a*8,`use fewer staypoints per graph`),r(e,this.id,this.props);let g=o(e,`${i}-usable-count`,`uint32`,1),_=f(this.spatialContext),v=o(e,`${i}-labels-a`,`uint32`,a),y=o(e,`${i}-labels-b`,`uint32`,a),D=o(e,`${i}-group-starts`,`uint32`,a),O=o(e,`${i}-group-ends`,`uint32`,a),k=o(e,`${i}-changed`,`uint32`,1),A=_===void 0?`length(a - b)`:`geodesicHaversineDistance(a, b, ${_.toExponential(10)})`,j=`${_===void 0?``:C}
fn point(row: u32) -> vec2<f32> {
  return vec2<f32>(centroids[centroidsOffset + 2u * row], centroids[centroidsOffset + 2u * row + 1u]);
}
${_===void 0?S:`fn withinRadius(a: vec2<f32>, b: vec2<f32>, radius: f32) -> bool { return ${A} <= radius; }`}
`,M=[b(e,{id:`${i}-input-loss`,operation:E,invocationCount:1,bindings:[{name:`inputCount`,view:n.count,type:`u32`,access:`read`},...Object.entries(n.staypointStatus??{}).flatMap(([e,t])=>t?[{name:e,view:t,type:`u32`,access:`read`}]:[]),{name:`count`,view:g,type:`u32`,access:`read_write`}],body:`count[countOffset] = select(inputCount[inputCountOffset], 0u, ${Object.entries(n.staypointStatus??{}).filter(([,e])=>e).map(([e])=>`${e}[${e}Offset] != 0u`).join(` || `)||`false`});`}),x(e,{id:`${i}-init-a`,operation:E,view:v,type:`u32`,value:`index`}),b(e,{id:`${i}-groups`,operation:E,invocationCount:a,bindings:[{name:`tracks`,view:u,type:`u32`,access:`read`},{name:`stayCount`,view:g,type:`u32`,access:`read`},{name:`groupStarts`,view:D,type:`u32`,access:`read_write`},{name:`groupEnds`,view:O,type:`u32`,access:`read_write`}],declarations:T(`tracks`),body:`let total = min(stayCount[stayCountOffset], ${a}u);
  if (index < total) {
    let track = tracks[tracksOffset + index];
    groupStarts[groupStartsOffset + index] = lowerBoundTracks(0u, total, track);
    groupEnds[groupEndsOffset + index] = upperBoundTracks(0u, total, track);
  } else {
    groupStarts[groupStartsOffset + index] = 0u;
    groupEnds[groupEndsOffset + index] = 0u;
  }`})],N=(t,n,r,o)=>b(e,{id:`${i}-hook-${t}`,operation:E,variant:`hook`,invocationCount:a,bindings:[{name:`centroids`,view:l,type:`f32`,access:`read`},{name:`parameters`,view:d,type:`f32`,access:`read`},{name:`stayCount`,view:g,type:`u32`,access:`read`},{name:`groupStarts`,view:D,type:`u32`,access:`read`},{name:`groupEnds`,view:O,type:`u32`,access:`read`},{name:`labelsIn`,view:n,type:`u32`,access:`read`},...o?[{name:`changed`,view:k,type:`atomic<u32>`,access:`read_write`}]:[{name:`labelsOut`,view:r,type:`u32`,access:`read_write`}]],declarations:j,body:`if (index < min(stayCount[stayCountOffset], ${a}u)) {
    let center = point(index);
    var label = labelsIn[labelsInOffset + index];
    let radius = parameters[parametersOffset];
    for (var other = groupStarts[groupStartsOffset + index]; other < groupEnds[groupEndsOffset + index]; other++) {
      if (other != index && withinRadius(center, point(other), radius)) {
        label = min(label, labelsIn[labelsInOffset + other]);
      }
    }
    ${o?`if (label != labelsIn[labelsInOffset + index]) { atomicStore(&changed[changedOffset], 1u); }`:`labelsOut[labelsOutOffset + index] = label;`}
  }${o?``:` else { labelsOut[labelsOutOffset + index] = ${w}; }`}`});for(let t=0;t<s;t++)M.push(N(`${t}`,v,y,!1),b(e,{id:`${i}-compress-${t}`,operation:E,variant:`compress`,invocationCount:a,bindings:[{name:`stayCount`,view:g,type:`u32`,access:`read`},{name:`labelsIn`,view:y,type:`u32`,access:`read`},{name:`labelsOut`,view:v,type:`u32`,access:`read_write`}],body:`if (index < min(stayCount[stayCountOffset], ${a}u)) {
    let label = labelsIn[labelsInOffset + index];
    labelsOut[labelsOutOffset + index] = labelsIn[labelsInOffset + label];
  } else {
    labelsOut[labelsOutOffset + index] = ${w};
  }`}));M.push(x(e,{id:`${i}-changed-reset`,operation:E,view:k,type:`u32`,value:`0u`,componentCount:1}),N(`check`,v,y,!0));let P=o(e,`${i}-id-map`,`uint32`,a),F=y,I=D,L=o(e,`${i}-row-ids`,`uint32`,a),R=o(e,`${i}-compact-first-rows`,`uint32`,a);M.push(x(e,{id:`${i}-first-rows-reset`,operation:E,view:F,type:`u32`,value:w}),b(e,{id:`${i}-first-rows`,operation:E,invocationCount:a,bindings:[{name:`stayCount`,view:g,type:`u32`,access:`read`},{name:`labels`,view:v,type:`u32`,access:`read`},{name:`firstRows`,view:F,type:`atomic<u32>`,access:`read_write`}],body:`if (index < min(stayCount[stayCountOffset], ${a}u)) {
    let label = labels[labelsOffset + index];
    atomicMin(&firstRows[firstRowsOffset + label], index);
  }`}),b(e,{id:`${i}-first-flags`,operation:E,invocationCount:a,bindings:[{name:`stayCount`,view:g,type:`u32`,access:`read`},{name:`labels`,view:v,type:`u32`,access:`read`},{name:`firstRows`,view:F,type:`u32`,access:`read`},{name:`firstFlags`,view:I,type:`u32`,access:`read_write`},{name:`rowIds`,view:L,type:`u32`,access:`read_write`}],body:`rowIds[rowIdsOffset + index] = index;
  var first = 0u;
  if (index < min(stayCount[stayCountOffset], ${a}u)) {
    let label = labels[labelsOffset + index];
    first = select(0u, 1u, firstRows[firstRowsOffset + label] == index);
  }
  firstFlags[firstFlagsOffset + index] = first;`}),...new c({id:`${i}-compact-locations`,input:L,flags:I,output:R,count:p.status.count}).getCommandNodes(e),b(e,{id:`${i}-relabel`,operation:E,invocationCount:a,bindings:[{name:`labels`,view:v,type:`u32`,access:`read`},{name:`idMap`,view:P,type:`u32`,access:`read_write`},{name:`compactFirstRows`,view:R,type:`u32`,access:`read`},{name:`locationCount`,view:p.status.count,type:`u32`,access:`read`}],body:`if (index < locationCount[locationCountOffset]) {
    let row = compactFirstRows[compactFirstRowsOffset + index];
    let label = labels[labelsOffset + row];
    idMap[idMapOffset + label] = index;
  }`}),b(e,{id:`${i}-unsettled-count`,operation:E,invocationCount:1,bindings:[{name:`changed`,view:k,type:`u32`,access:`read`},{name:`locationCount`,view:p.status.count,type:`u32`,access:`read_write`}],body:`if (changed[changedOffset] != 0u) { locationCount[locationCountOffset] = 0u; }`}),b(e,{id:`${i}-write-ids`,operation:E,invocationCount:a,bindings:[{name:`stayCount`,view:g,type:`u32`,access:`read`},{name:`labels`,view:v,type:`u32`,access:`read`},{name:`changed`,view:k,type:`u32`,access:`read`},{name:`idMap`,view:P,type:`u32`,access:`read`},{name:`locationIds`,view:p.locationIds,type:`u32`,access:`read_write`}],body:`var locationId = ${w};
  if (changed[changedOffset] == 0u && index < min(stayCount[stayCountOffset], ${a}u)) {
    locationId = idMap[idMapOffset + labels[labelsOffset + index]];
  }
  locationIds[locationIdsOffset + index] = locationId;`})),p.centers&&M.push(b(e,{id:`${i}-centers`,operation:E,invocationCount:a,bindings:[{name:`centroids`,view:l,type:`f32`,access:`read`},{name:`stayCount`,view:g,type:`u32`,access:`read`},{name:`labels`,view:v,type:`u32`,access:`read`},{name:`changed`,view:k,type:`u32`,access:`read`},{name:`groupEnds`,view:O,type:`u32`,access:`read`},{name:`idMap`,view:P,type:`u32`,access:`read`},{name:`firstRows`,view:F,type:`u32`,access:`read`},{name:`centers`,view:p.centers,type:`f32`,access:`read_write`}],declarations:`${t(_!==void 0)}
fn point(row: u32) -> vec2<f32> {
  return votePosition(vec2<f32>(centroids[centroidsOffset + 2u * row], centroids[centroidsOffset + 2u * row + 1u]));
}
fn longitudeOffset(delta: f32) -> f32 { return ${_===void 0?`delta`:`delta - 360.0 * round(delta / 360.0)`}; }`,body:`let total = min(stayCount[stayCountOffset], ${a}u);
  if (changed[changedOffset] == 0u && index < total) {
    let label = labels[labelsOffset + index];
    if (firstRows[firstRowsOffset + label] != index) { return; }
    let anchor = point(index);
    var offset = vec2<f32>(0.0, 0.0);
    var distinctCount = 0u;
    for (var row = index; row < groupEnds[groupEndsOffset + index]; row++) {
      if (labels[labelsOffset + row] != label) { continue; }
      let position = point(row);
      var isDuplicate = false;
      for (var earlier = index; earlier < row; earlier++) {
        if (labels[labelsOffset + earlier] != label) { continue; }
        let other = point(earlier);
        if (other.x == position.x && other.y == position.y) { isDuplicate = true; break; }
      }
      if (!isDuplicate) {
        offset += vec2<f32>(longitudeOffset(position.x - anchor.x), position.y - anchor.y);
        distinctCount++;
      }
    }
    let center = anchor + offset / f32(max(distinctCount, 1u));
    let locationIndex = idMap[idMapOffset + label];
    centers[centersOffset + 2u * locationIndex] = ${_===void 0?`center.x`:`canonicalLongitude(center.x)`};
    centers[centersOffset + 2u * locationIndex + 1u] = center.y;
  }`}));let{iterationCount:z,converged:B,iterationLimitReached:V}=p.status;return(z||B||V)&&M.push(b(e,{id:`${i}-status`,operation:E,invocationCount:1,bindings:[{name:`changed`,view:k,type:`u32`,access:`read`},...z?[{name:`iterationCount`,view:z,type:`u32`,access:`read_write`}]:[],...B?[{name:`converged`,view:B,type:`u32`,access:`read_write`}]:[],...V?[{name:`iterationLimitReached`,view:V,type:`u32`,access:`read_write`}]:[]],body:`let didChange = changed[changedOffset] != 0u;
  ${z?`iterationCount[iterationCountOffset] = ${s}u;\n  `:``}${B?`converged[convergedOffset] = select(1u, 0u, didChange);`:``}
  ${V?`iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, didChange);`:``}`})),p.status.complete&&M.push(b(e,{id:`${i}-complete`,operation:E,invocationCount:1,bindings:[{name:`changed`,view:k,type:`u32`,access:`read`},...Object.entries(n.staypointStatus??{}).flatMap(([e,t])=>t?[{name:e,view:t,type:`u32`,access:`read`}]:[]),{name:`complete`,view:p.status.complete,type:`u32`,access:`read_write`}],body:`complete[completeOffset] = select(1u, 0u, changed[changedOffset] != 0u || ${Object.entries(n.staypointStatus??{}).filter(([,e])=>e).map(([e])=>`${e}[${e}Offset] != 0u`).join(` || `)||`false`});`})),M}};export{O as n,M as t};