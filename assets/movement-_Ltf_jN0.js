import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{a as r,i,n as a,r as o}from"./trajectory-binding-validation-wnXxmVgH.js";import{t as s}from"./gpu-compaction-By9Qv3eQ.js";import{S as c,a as l,b as u,h as d}from"./spatial-context-DmS4L1rK.js";import{r as f}from"./wgsl-common-BKrfDSni.js";import{C as p,D as m,N as h,O as g,_,j as v,w as y,y as b}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as x,s as S,t as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as w}from"./trajectory-common-pdQAJP1C.js";import{d as T,f as E,p as D}from"./trajectory-metrics-kernels-BoQp61qN.js";import{a as O,i as k,n as A,o as j,r as M,t as N}from"./movement-common-CynR-2Ys.js";import{t as P}from"./gpu-scan-DYqXBYCv.js";import{t as F}from"./sf-bay-ais-CkxLNyrO.js";import{n as I,t as L}from"./fleet-Cm7PfbI5.js";function R(e){return`fn canonicalLongitude(longitude: f32) -> f32 {
  var representative = longitude % 360.0;
  if (representative < -180.0) { representative += 360.0; }
  if (representative >= 180.0) { representative -= 360.0; }
  return representative;
}
fn votePosition(position: vec2<f32>) -> vec2<f32> {
  ${e?`if (abs(position.y) == 90.0) { return vec2<f32>(0.0, position.y); }
  return vec2<f32>(canonicalLongitude(position.x), position.y);`:`return position;`}
}`}var z=`GPUTrajectoryStaypoints`,B=Object.freeze({...l,measure:`distance`}),V=1<<24;function H(e,t=new Float32Array(4)){let{distanceThreshold:n,timeThreshold:r,maximumGap:i=0,includeLast:a=!1}=e;if(t.length<4)throw Error(`Staypoint target must hold 4 elements`);if(!Number.isFinite(Math.fround(n))||Math.fround(n)<=0)throw Error(`Staypoint distanceThreshold must be finite and positive`);if(!Number.isFinite(Math.fround(r))||r<0)throw Error(`Staypoint timeThreshold must be finite and non-negative`);if(!Number.isFinite(Math.fround(i))||i<0)throw Error(`Staypoint maximumGap must be finite and non-negative`);return c(`GPUTrajectoryStaypoints`,e.spatialContext,n),t.set([n,r,i,+!!a]),t}var U=[`count`,`overflow`,`requiredCount`,`candidateOverflow`,`missingFixCount`];function W(e){return n(e??{},U)}function G(t,n){e(t,!!n.output.status?.candidateOverflow,`output.status.candidateOverflow is required; pass a one-row uint32 view`)}var K=class{id;props;spatialContext;maximumSearchRows;constructor(t){let i=n(t,[`id`,`spatialContext`,`temporalContext`,`positions`,`timestamps`,`trackOffsets`,`parameters`,`maximumSearchRows`,`mask`,`missingFixPolicy`,`output`]),a=n(i.output,[`ids`,`status`,`drawInstanceCount`,`startRows`,`endRows`,`finishRows`,`centroids`,`durations`,`staypointIds`]),s={...i,output:{...a,status:W(a.status)}};this.id=s.id??`trajectory-staypoints`,G(this.id,s),this.props=s,v(s.output.status.candidateOverflow,[`uint32`],`${this.id} output.status.candidateOverflow`),e(this.id,s.output.status.candidateOverflow.length===1,`output.status.candidateOverflow must contain one uint32 row, received ${s.output.status.candidateOverflow.length} rows`),e(this.id,s.missingFixPolicy===void 0||s.missingFixPolicy===`break`,`missingFixPolicy must be break`),s.mask&&(v(s.mask,[`uint32`],`${this.id} mask`),h(this.id,`mask`,s.mask,s.positions.length)),s.output.status.missingFixCount&&(v(s.output.status.missingFixCount,[`uint32`],`${this.id} output.status.missingFixCount`),h(this.id,`output.status.missingFixCount`,s.output.status.missingFixCount,1));let c=this.id;this.spatialContext=u(c,s.spatialContext,B);let{output:l,positions:d,timestamps:f,trackOffsets:p,parameters:m}=s;v(d,[`float32x2`],`${c} positions`),v(f,[`float32`,`uint32x2`],`${c} timestamps`),v(p,[`uint32`],`${c} trackOffsets`),v(m,[`float32`],`${c} parameters`),h(c,`timestamps`,f,d.length),e(c,p.length>=1,`trackOffsets must contain at least one terminal row`),w(c,f,s.temporalContext),e(c,m.length>=4,`parameters must hold 4 float32 values`),this.maximumSearchRows=s.maximumSearchRows??4096,g(c,`maximumSearchRows`,this.maximumSearchRows,V),b(c,l),_(c,`staypoint capacity`,l.ids.length);let x=l.ids.length;for(let[e,t,n]of[[`startRows`,l.startRows,`uint32`],[`endRows`,l.endRows,`uint32`],[`finishRows`,l.finishRows,`uint32`],[`centroids`,l.centroids,`float32x2`],[`durations`,l.durations,`float32`]])t&&(v(t,[n],`${c} output.${e}`),h(c,`output.${e}`,t,x));l.staypointIds&&(v(l.staypointIds,[`uint32`],`${c} output.staypointIds`),h(c,`output.staypointIds`,l.staypointIds,d.length)),o(this.id,this.props.output),r(this.id,[{ids:l.ids,startRows:l.startRows},{endRows:l.endRows,finishRows:l.finishRows},{durations:l.durations,centroids:l.centroids},{candidateOverflow:l.status.candidateOverflow},{count:l.status.count,overflow:l.status.overflow,requiredCount:l.status.requiredCount,drawInstanceCount:l.drawInstanceCount}]),y(c,[l.durations],[l.startRows,l.finishRows]),y(c,[l.centroids,l.staypointIds],[l.startRows,l.endRows]),y(c,this.getOutputViews(),this.getInputViews())}getInputViews(){let{positions:e,timestamps:t,trackOffsets:n,parameters:r}=this.props;return[e,t,n,r,this.props.mask]}getOutputViews(){let{output:e}=this.props;return[e.ids,e.status.count,e.status.overflow,e.status.requiredCount,e.status.candidateOverflow,e.status.missingFixCount,e.drawInstanceCount,e.startRows,e.endRows,e.finishRows,e.centroids,e.durations,e.staypointIds]}getCommandNodes(e){let{props:n,id:r}=this,{output:i,positions:o,trackOffsets:c,parameters:l}=n;m(r,e,[...this.getInputViews(),...this.getOutputViews()]);let u=o.length,f=i.ids.length;p(e.device,r,`positions`,u*8,`split the tracks over several graphs`),a(e,this.id,this.props);let h=E(n),g=d(this.spatialContext),_=T(n),v=t(e,`${r}-row-starts`,`uint32`,u),y=t(e,`${r}-row-ends`,`uint32`,u),b=t(e,`${r}-row-tracks`,`uint32`,u),w=t(e,`${r}-next`,`uint32`,u),O=t(e,`${r}-flags`,`uint32`,u),P=t(e,`${r}-reach`,`uint32`,u),F=t(e,`${r}-row-ids`,`uint32`,u),I=t(e,`${r}-stay-flags`,`uint32`,u),L=t(e,`${r}-stay-rows`,`uint32`,u),R=t(e,`${r}-stay-total`,`uint32`,1),B=[...M(e,{id:`${r}-row-bounds`,operation:z,trackOffsets:c,rowCount:u,rowStarts:v,rowEnds:y,rowTracks:b}),S(e,{id:`${r}-search`,operation:z,variant:h,invocationCount:u,bindings:[{name:`positions`,view:o,type:`f32`,access:`read`},...n.mask?[{name:`mask`,view:n.mask,type:`u32`,access:`read`}]:[],..._,{name:`parameters`,view:l,type:`f32`,access:`read`},{name:`rowEnds`,view:y,type:`u32`,access:`read`},{name:`next`,view:w,type:`u32`,access:`read_write`},{name:`flags`,view:O,type:`u32`,access:`read_write`}],declarations:`${D(h)}\n${j(g)}
fn isObserved(row: u32) -> bool {
  return ${n.mask?`mask[maskOffset + row] != 0u &&`:``} (bitcast<u32>(positions[positionsOffset + 2u * row]) & 0x7f800000u) != 0x7f800000u && (bitcast<u32>(positions[positionsOffset + 2u * row + 1u]) & 0x7f800000u) != 0x7f800000u;
}`,body:`let distanceThreshold = parameters[parametersOffset];
  let timeThreshold = parameters[parametersOffset + 1u];
  let maximumGap = parameters[parametersOffset + 2u];
  let includeLast = parameters[parametersOffset + 3u] != 0.0;
  let trackEnd = rowEnds[rowEndsOffset + index];
  var successor = index;
  var state = 0u;
  if (trackEnd != ${N}) {
    let searchEnd = min(trackEnd, index + 1u + ${this.maximumSearchRows}u);
    var decided = !isObserved(index);
    if (decided) { successor = min(index + 1u, trackEnd - 1u); }
    if (!decided) {
    for (var row = index + 1u; row < searchEnd; row++) {
      if (!isObserved(row)) {
        successor = row;
        if (timeDifferenceRows(row - 1u, index) >= timeThreshold) { state = 9u; }
        decided = true;
        break;
      }
      if (maximumGap > 0.0 && timeDifferenceRows(row, row - 1u) > maximumGap) {
        successor = row;
        decided = true;
        break;
      }
      if (rowDistance(index, row) >= distanceThreshold) {
        successor = row;
        if (timeDifferenceRows(row, index) >= timeThreshold) { state = 1u; }
        decided = true;
        break;
      }
    }
    }
    if (!decided) {
      if (searchEnd == trackEnd) {
        if (includeLast && timeDifferenceRows(trackEnd - 1u, index) >= timeThreshold) { state = 5u; }
      } else {
        successor = searchEnd;
        state = 2u;
        if (timeDifferenceRows(searchEnd, index) >= timeThreshold) { state = 3u; }
      }
    }
  }
  next[nextOffset + index] = successor;
  flags[flagsOffset + index] = state;`}),...A(e,{id:`${r}-chain`,operation:z,trackOffsets:c,next:w,reach:P,rowCount:u}),S(e,{id:`${r}-select`,operation:z,invocationCount:u,bindings:[{name:`reach`,view:P,type:`u32`,access:`read`},{name:`flags`,view:O,type:`u32`,access:`read`},{name:`stayFlags`,view:I,type:`u32`,access:`read_write`}],body:`stayFlags[stayFlagsOffset + index] = select(0u, 1u, reach[reachOffset + index] != 0u && (flags[flagsOffset + index] & 1u) != 0u);`})];i.status.missingFixCount&&B.push(C(e,{id:`${r}-missing-reset`,operation:z,view:i.status.missingFixCount,type:`u32`,value:`0u`}),S(e,{id:`${r}-missing-count`,operation:z,invocationCount:u,bindings:[{name:`rowTracks`,view:b,type:`u32`,access:`read`},{name:`positions`,view:o,type:`f32`,access:`read`},...n.mask?[{name:`mask`,view:n.mask,type:`u32`,access:`read`}]:[],{name:`missing`,view:i.status.missingFixCount,type:`atomic<u32>`,access:`read_write`}],body:`if (rowTracks[rowTracksOffset + index] != 0xffffffffu && (${n.mask?`mask[maskOffset + index] == 0u ||`:``} (bitcast<u32>(positions[positionsOffset + 2u * index]) & 0x7f800000u) == 0x7f800000u || (bitcast<u32>(positions[positionsOffset + 2u * index + 1u]) & 0x7f800000u) == 0x7f800000u)) { atomicAdd(&missing[missingOffset], 1u); }`})),i.status.candidateOverflow&&B.push(C(e,{id:`${r}-candidate-reset`,operation:z,view:i.status.candidateOverflow,type:`u32`,value:`0u`,componentCount:1}),S(e,{id:`${r}-candidate-overflow`,operation:z,invocationCount:u,bindings:[{name:`reach`,view:P,type:`u32`,access:`read`},{name:`flags`,view:O,type:`u32`,access:`read`},{name:`candidateOverflow`,view:i.status.candidateOverflow,type:`atomic<u32>`,access:`read_write`}],body:`if (reach[reachOffset + index] != 0u && (flags[flagsOffset + index] & 2u) != 0u) { atomicStore(&candidateOverflow[candidateOverflowOffset], 1u); }`}));let V=i.durations||i.centroids?t(e,`${r}-truncated-tracks`,`uint32`,c.length-1):void 0;return V&&B.push(C(e,{id:`${r}-truncated-tracks-reset`,operation:z,view:V,type:`u32`,value:`0u`}),S(e,{id:`${r}-truncated-tracks`,operation:z,invocationCount:u,bindings:[{name:`reach`,view:P,type:`u32`,access:`read`},{name:`flags`,view:O,type:`u32`,access:`read`},{name:`rowTracks`,view:b,type:`u32`,access:`read`},{name:`truncatedTracks`,view:V,type:`atomic<u32>`,access:`read_write`}],body:`if (reach[reachOffset + index] != 0u && (flags[flagsOffset + index] & 2u) != 0u) { atomicStore(&truncatedTracks[truncatedTracksOffset + rowTracks[rowTracksOffset + index]], 1u); }`})),B.push(k(e,{id:`${r}-row-ids`,operation:z,rowIds:F}),...new s({id:`${r}-compact`,input:F,flags:I,output:L,count:R}).getCommandNodes(e),...this.createGatherNodes(e,{rowCount:u,capacity:f,stayRows:L,stayTotal:R,next:w,flags:O,rowEnds:y,rowTracks:b,truncatedTracks:V}),x(e,{id:`${r}-publish`,operation:z,requiredCount:R,output:{ids:i.ids,status:{count:i.status.count,overflow:i.status.overflow,requiredCount:i.status.requiredCount}},extraCounts:i.drawInstanceCount?[i.drawInstanceCount]:[]})),B}createGatherNodes(e,n){let{id:r,props:i}=this,{output:a,positions:o}=i,{rowCount:s,capacity:c,stayRows:l,stayTotal:u,next:p,flags:m,rowEnds:h,rowTracks:g}=n,{truncatedTracks:_}=n,v=a.startRows??t(e,`${r}-start-rows`,`uint32`,c),y=a.endRows??t(e,`${r}-end-rows`,`uint32`,c),b=a.finishRows??t(e,`${r}-finish-rows`,`uint32`,c),x=d(this.spatialContext),w=E(i),O=[S(e,{id:`${r}-gather-ends`,operation:z,invocationCount:c,bindings:[{name:`stayRows`,view:l,type:`u32`,access:`read`},{name:`stayTotal`,view:u,type:`u32`,access:`read`},{name:`next`,view:p,type:`u32`,access:`read`},{name:`flags`,view:m,type:`u32`,access:`read`},{name:`rowEnds`,view:h,type:`u32`,access:`read`},{name:`endRows`,view:y,type:`u32`,access:`read_write`},{name:`finishRows`,view:b,type:`u32`,access:`read_write`}],body:`if (index < stayTotal[stayTotalOffset]) {
    let row = stayRows[stayRowsOffset + index];
    let isTrackEnd = (flags[flagsOffset + row] & 4u) != 0u;
    let trackEnd = rowEnds[rowEndsOffset + row];
    endRows[endRowsOffset + index] = select(next[nextOffset + row], trackEnd, isTrackEnd);
    finishRows[finishRowsOffset + index] = select(select(next[nextOffset + row], next[nextOffset + row] - 1u, (flags[flagsOffset + row] & 8u) != 0u), trackEnd - 1u, isTrackEnd);
  } else {
    endRows[endRowsOffset + index] = ${N};
    finishRows[finishRowsOffset + index] = ${N};
  }`}),S(e,{id:`${r}-gather-rows`,operation:z,invocationCount:c,bindings:[{name:`stayRows`,view:l,type:`u32`,access:`read`},{name:`stayTotal`,view:u,type:`u32`,access:`read`},{name:`rowTracks`,view:g,type:`u32`,access:`read`},{name:`ids`,view:a.ids,type:`u32`,access:`read_write`},{name:`startRows`,view:v,type:`u32`,access:`read_write`}],body:`if (index < stayTotal[stayTotalOffset]) {
    let row = stayRows[stayRowsOffset + index];
    ids[idsOffset + index] = rowTracks[rowTracksOffset + row];
    startRows[startRowsOffset + index] = row;
  } else {
    ids[idsOffset + index] = ${N};
    startRows[startRowsOffset + index] = ${N};
  }`})];return a.durations&&O.push(S(e,{id:`${r}-durations`,operation:z,variant:w,invocationCount:c,bindings:[...T(i),{name:`stayTotal`,view:u,type:`u32`,access:`read`},{name:`startRows`,view:v,type:`u32`,access:`read`},{name:`finishRows`,view:b,type:`u32`,access:`read`},{name:`durations`,view:a.durations,type:`f32`,access:`read_write`}],declarations:D(w),body:`durations[durationsOffset + index] = select(0.0, timeDifferenceRows(finishRows[finishRowsOffset + index], startRows[startRowsOffset + index]), index < stayTotal[stayTotalOffset]);`})),a.centroids&&O.push(S(e,{id:`${r}-centroids`,operation:z,invocationCount:c,bindings:[{name:`positions`,view:o,type:`f32`,access:`read`},{name:`stayTotal`,view:u,type:`u32`,access:`read`},{name:`startRows`,view:v,type:`u32`,access:`read`},{name:`endRows`,view:y,type:`u32`,access:`read`},{name:`centroids`,view:a.centroids,type:`f32`,access:`read_write`}],declarations:`${R(x!==void 0)}
fn longitudeOffset(delta: f32) -> f32 { return ${x===void 0?`delta`:`delta - 360.0 * round(delta / 360.0)`}; }
fn rowPosition(row: u32) -> vec2<f32> {
  return votePosition(vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]));
}`,body:`var centroid = vec2<f32>(0.0, 0.0);
  if (index < stayTotal[stayTotalOffset]) {
    let start = startRows[startRowsOffset + index];
    let end = endRows[endRowsOffset + index];
    let anchor = rowPosition(start);
    var offset = vec2<f32>(0.0, 0.0);
    var distinctCount = 0u;
    for (var row = start; row < end; row++) {
      let position = rowPosition(row);
      var isDuplicate = false;
      for (var earlier = start; earlier < row; earlier++) {
        let other = rowPosition(earlier);
        if (other.x == position.x && other.y == position.y) { isDuplicate = true; break; }
      }
      if (!isDuplicate) {
        offset += vec2<f32>(longitudeOffset(position.x - anchor.x), position.y - anchor.y);
        distinctCount++;
      }
    }
    centroid = anchor + offset / f32(max(distinctCount, 1u));
    centroid.x = ${x===void 0?`centroid.x`:`canonicalLongitude(centroid.x)`};
  }
  centroids[centroidsOffset + index * 2u] = centroid.x;
  centroids[centroidsOffset + index * 2u + 1u] = centroid.y;`})),a.staypointIds&&O.push(C(e,{id:`${r}-row-ids-reset`,operation:z,view:a.staypointIds,type:`u32`,value:N}),S(e,{id:`${r}-row-staypoints`,operation:z,invocationCount:c,bindings:[{name:`stayTotal`,view:u,type:`u32`,access:`read`},{name:`startRows`,view:v,type:`u32`,access:`read`},{name:`endRows`,view:y,type:`u32`,access:`read`},{name:`staypointIds`,view:a.staypointIds,type:`u32`,access:`read_write`}],body:`if (index < stayTotal[stayTotalOffset]) {
    for (var row = startRows[startRowsOffset + index]; row < min(endRows[endRowsOffset + index], ${s}u); row++) {
      staypointIds[staypointIdsOffset + row] = index;
    }
  }`})),_&&(a.durations||a.centroids)&&O.push(S(e,{id:`${r}-truncated-geometry`,operation:z,invocationCount:c,bindings:[{name:`stayRows`,view:l,type:`u32`,access:`read`},{name:`stayTotal`,view:u,type:`u32`,access:`read`},{name:`rowTracks`,view:g,type:`u32`,access:`read`},{name:`truncatedTracks`,view:_,type:`u32`,access:`read`},...a.durations?[{name:`durations`,view:a.durations,type:`f32`,access:`read_write`}]:[],...a.centroids?[{name:`centroids`,view:a.centroids,type:`f32`,access:`read_write`}]:[]],declarations:f,body:`if (index < min(stayTotal[stayTotalOffset], ${c}u)) {
    let track = rowTracks[rowTracksOffset + stayRows[stayRowsOffset + index]];
    if (truncatedTracks[truncatedTracksOffset + track] != 0u) {
      ${a.durations?`durations[durationsOffset + index] = getNaN();`:``}
      ${a.centroids?`centroids[centroidsOffset + index * 2u] = getNaN(); centroids[centroidsOffset + index * 2u + 1u] = getNaN();`:``}
    }
  }`})),O}},q=`GPUTrajectorySegments`;function J(e,t=new Float32Array(4)){let n=e.maximumGap??0,{activityMinimumDuration:r}=e;if(!Number.isFinite(Math.fround(n))||n<0)throw Error(`Segment maximumGap must be finite and non-negative`);if(!Number.isFinite(Math.fround(r))||r<0)throw Error(`Segment activityMinimumDuration must be finite and non-negative`);return t.set([n,r,0,0]),t}var Y=class{id;props;constructor(t){let i=n(t,[`id`,`positions`,`timestamps`,`temporalContext`,`trackOffsets`,`staypointIds`,`staypoints`,`parameters`,`output`]),a=n(i.output,[`triplegs`,`trips`]),s=e=>{let t=n(e,[`ids`,`status`,`startRows`,`endRows`,`rowTriplegIds`,`finishRows`,`originStaypoints`,`destinationStaypoints`,`triplegTripIds`]);return{...t,status:n(t.status,[`count`,`overflow`,`requiredCount`,`candidateOverflow`])}},c=i.staypoints&&n(i.staypoints,[`tracks`,`startRows`,`finishRows`,`durations`,`status`]),l={...i,output:{triplegs:s(a.triplegs),trips:a.trips&&s(a.trips)},staypoints:c&&{...c,status:n(c.status,[`count`,`overflow`,`candidateOverflow`])}};this.id=l.id??`trajectory-segments`,this.props=l;let u=this.id,{positions:d,timestamps:f,trackOffsets:p,staypointIds:m,parameters:g,output:x}=l;e(u,!x.trips||x.trips.status.candidateOverflow!==void 0,`output.trips.status.candidateOverflow is required because triplegs can be truncated`),e(u,l.staypoints?.status.overflow===void 0&&l.staypoints?.status.candidateOverflow===void 0||x.triplegs.status.candidateOverflow!==void 0,`output.triplegs.status.candidateOverflow is required with supplied staypoint loss`),v(d,[`float32x2`],`${u} positions`),v(f,[`float32`,`uint32x2`],`${u} timestamps`),v(p,[`uint32`],`${u} trackOffsets`),v(m,[`uint32`],`${u} staypointIds`),v(g,[`float32`],`${u} parameters`),h(u,`timestamps`,f,d.length),h(u,`staypointIds`,m,d.length),w(u,f,l.temporalContext),e(u,p.length>=1,`trackOffsets must contain at least one terminal row`),e(u,g.length>=4,`parameters must hold 4 float32 values`),b(u,x.triplegs),_(u,`tripleg capacity`,x.triplegs.ids.length);for(let[e,t]of[[`startRows`,x.triplegs.startRows],[`endRows`,x.triplegs.endRows]])t&&(v(t,[`uint32`],`${u} output.triplegs.${e}`),h(u,`output.triplegs.${e}`,t,x.triplegs.ids.length));x.triplegs.rowTriplegIds&&(v(x.triplegs.rowTriplegIds,[`uint32`],`${u} output.triplegs.rowTriplegIds`),h(u,`output.triplegs.rowTriplegIds`,x.triplegs.rowTriplegIds,d.length));let{trips:S}=x;if(S){e(u,!!l.staypoints,`staypoints are required for trips`),b(u,S),_(u,`trip capacity`,S.ids.length);for(let[e,t]of[[`startRows`,S.startRows],[`finishRows`,S.finishRows],[`originStaypoints`,S.originStaypoints],[`destinationStaypoints`,S.destinationStaypoints]])t&&(v(t,[`uint32`],`${u} output.trips.${e}`),h(u,`output.trips.${e}`,t,S.ids.length));S.triplegTripIds&&(v(S.triplegTripIds,[`uint32`],`${u} output.trips.triplegTripIds`),h(u,`output.trips.triplegTripIds`,S.triplegTripIds,x.triplegs.ids.length))}o(this.id,this.props.output);for(let[t,n]of Object.entries(l.staypoints?.status??{}))n&&(v(n,[`uint32`],`${u} staypoints.status.${t}`),e(u,n.length>=1,`staypoints.status.${t} must have at least 1 row`));r(u,[{ids:x.triplegs.ids,startRows:x.triplegs.startRows,endRows:x.triplegs.endRows},{...x.triplegs.status},...x.trips&&l.staypoints?[{startRows:x.trips.startRows,finishRows:x.trips.finishRows,originStaypoints:x.trips.originStaypoints,destinationStaypoints:x.trips.destinationStaypoints},{...x.trips.status}]:[]]),y(u,[x.triplegs.rowTriplegIds],[x.triplegs.startRows,x.triplegs.endRows]),x.trips&&l.staypoints&&y(u,[x.trips.triplegTripIds],[x.triplegs.startRows,x.trips.startRows,x.trips.finishRows]),y(u,this.getOutputViews(),this.getInputViews())}getInputViews(){let{props:e}=this;return[e.positions,e.timestamps,e.trackOffsets,e.staypointIds,e.parameters,e.staypoints?.tracks,e.staypoints?.startRows,e.staypoints?.finishRows,e.staypoints?.durations,e.staypoints?.status.count,e.staypoints?.status.overflow,e.staypoints?.status.candidateOverflow]}getOutputViews(){let{triplegs:e,trips:t}=this.props.output;return[e.ids,e.status.count,e.status.overflow,e.status.candidateOverflow,e.status.requiredCount,e.status.candidateOverflow,e.startRows,e.endRows,e.rowTriplegIds,t?.ids,t?.status.count,t?.status.overflow,t?.status.candidateOverflow,t?.status.requiredCount,t?.status.candidateOverflow,t?.startRows,t?.finishRows,t?.originStaypoints,t?.destinationStaypoints,t?.triplegTripIds]}getCommandNodes(e){let{id:n,props:r}=this,{positions:o,trackOffsets:c,staypointIds:l,parameters:u,output:d}=r;m(n,e,[...this.getInputViews(),...this.getOutputViews()]);let f=o.length,h=c.length-1,g=d.triplegs.ids.length,_=[r.staypoints?.status.overflow,r.staypoints?.status.candidateOverflow].filter(e=>!!e);p(e.device,n,`positions`,f*8,`split the tracks over several graphs`),a(e,this.id,this.props),i(e,n,{"track offsets":(h+1)*4,...d.trips&&r.staypoints?{"trip records":d.trips.ids.length*16,"merged trip events":(r.staypoints.startRows.length+g)*4}:{}});let v=E(r),y=D(v),b=t(e,`${n}-tripleg-flags`,`uint32`,f),w=t(e,`${n}-tripleg-ends`,`uint32`,f),O=t(e,`${n}-row-tracks`,`uint32`,f),A=t(e,`${n}-row-ids`,`uint32`,f),j=t(e,`${n}-tripleg-rows`,`uint32`,f),M=t(e,`${n}-tripleg-total`,`uint32`,1),P=d.triplegs.startRows??t(e,`${n}-tripleg-starts`,`uint32`,g),F=d.triplegs.endRows??t(e,`${n}-tripleg-ends-out`,`uint32`,g),I=[S(e,{id:`${n}-reset-tripleg-flags`,operation:q,invocationCount:f,bindings:[{name:`startFlags`,view:b,type:`u32`,access:`read_write`},{name:`rowEnds`,view:w,type:`u32`,access:`read_write`},{name:`rowTracks`,view:O,type:`u32`,access:`read_write`}],body:`startFlags[startFlagsOffset + index] = 0u;
  rowEnds[rowEndsOffset + index] = ${N};
  rowTracks[rowTracksOffset + index] = ${N};`}),S(e,{id:`${n}-tripleg-scan`,operation:q,variant:v,invocationCount:h,bindings:[{name:`positions`,view:o,type:`f32`,access:`read`},...T(r),{name:`trackOffsets`,view:c,type:`u32`,access:`read`},{name:`staypointIds`,view:l,type:`u32`,access:`read`},{name:`parameters`,view:u,type:`f32`,access:`read`},{name:`startFlags`,view:b,type:`u32`,access:`read_write`},{name:`rowEnds`,view:w,type:`u32`,access:`read_write`},{name:`rowTracks`,view:O,type:`u32`,access:`read_write`}],declarations:`${y}
fn isGapStep(row: u32) -> bool {
  let maximumGap = parameters[parametersOffset];
  return maximumGap > 0.0 && timeDifferenceRows(row, row - 1u) > maximumGap;
}
fn isOutsideStaypoint(row: u32) -> bool {
  return staypointIds[staypointIdsOffset + row] == ${N};
}`,body:`let begin = min(trackOffsets[trackOffsetsOffset + index], ${f}u);
  let end = min(trackOffsets[trackOffsetsOffset + index + 1u], ${f}u);
  var row = begin;
  while (row < end) {
    if (!isOutsideStaypoint(row)) { row++; continue; }
    var runEnd = row + 1u;
    while (runEnd < end && isOutsideStaypoint(runEnd) && !isGapStep(runEnd)) { runEnd++; }
    var isValid = runEnd - row >= 2u;
    if (isValid) {
      var moves = false;
      for (var scan = row + 1u; scan < runEnd; scan++) {
        if (positions[positionsOffset + 2u * scan] != positions[positionsOffset + 2u * row] || positions[positionsOffset + 2u * scan + 1u] != positions[positionsOffset + 2u * row + 1u]) { moves = true; break; }
      }
      isValid = moves;
    }
    if (isValid) {
      startFlags[startFlagsOffset + row] = 1u;
      rowEnds[rowEndsOffset + row] = runEnd;
      for (var member = row; member < runEnd; member++) { rowTracks[rowTracksOffset + member] = index; }
    }
    row = runEnd;
  }`}),k(e,{id:`${n}-row-ids`,operation:q,rowIds:A}),...new s({id:`${n}-compact`,input:A,flags:b,output:j,count:M}).getCommandNodes(e),S(e,{id:`${n}-tripleg-table`,operation:q,invocationCount:g,bindings:[{name:`compact`,view:j,type:`u32`,access:`read`},{name:`total`,view:M,type:`u32`,access:`read`},{name:`rowEnds`,view:w,type:`u32`,access:`read`},{name:`rowTracks`,view:O,type:`u32`,access:`read`},{name:`ids`,view:d.triplegs.ids,type:`u32`,access:`read_write`},{name:`starts`,view:P,type:`u32`,access:`read_write`},{name:`ends`,view:F,type:`u32`,access:`read_write`}],body:`if (index < total[totalOffset]) {
    let row = compact[compactOffset + index];
    ids[idsOffset + index] = rowTracks[rowTracksOffset + row];
    starts[startsOffset + index] = row;
    ends[endsOffset + index] = rowEnds[rowEndsOffset + row];
  } else {
    ids[idsOffset + index] = ${N};
    starts[startsOffset + index] = ${N};
    ends[endsOffset + index] = ${N};
  }`}),x(e,{id:`${n}-tripleg-publish`,operation:q,requiredCount:M,output:{...d.triplegs,status:d.triplegs.status},candidateOverflowSources:_})];return d.triplegs.rowTriplegIds&&I.push(C(e,{id:`${n}-row-tripleg-reset`,operation:q,view:d.triplegs.rowTriplegIds,type:`u32`,value:N}),S(e,{id:`${n}-row-triplegs`,operation:q,invocationCount:g,bindings:[{name:`total`,view:M,type:`u32`,access:`read`},{name:`starts`,view:P,type:`u32`,access:`read`},{name:`ends`,view:F,type:`u32`,access:`read`},{name:`rowTriplegIds`,view:d.triplegs.rowTriplegIds,type:`u32`,access:`read_write`}],body:`if (index < min(total[totalOffset], ${g}u)) {
    for (var row = starts[startsOffset + index]; row < ends[endsOffset + index]; row++) {
      rowTriplegIds[rowTriplegIdsOffset + row] = index;
    }
  }`})),d.trips&&r.staypoints&&I.push(...this.createTripNodes(e,{trackCount:h,rowCount:f,triplegTotal:M,triplegStarts:P,triplegEnds:F})),I}createTripNodes(e,n){let{id:r,props:i}=this,a=i.output.trips,o=i.staypoints,{trackCount:s,triplegTotal:c,triplegStarts:l,triplegEnds:u}=n,d=i.output.triplegs.ids,f=o.startRows.length,p=l.length,m=f+p,h=E(i),g=D(h),_=t(e,`${r}-track-stay-offsets`,`uint32`,s+1),v=t(e,`${r}-track-tripleg-offsets`,`uint32`,s+1),y=t(e,`${r}-track-event-counts`,`uint32`,s+1),b=t(e,`${r}-events`,`uint32`,m),x=t(e,`${r}-event-starts`,`uint32`,m),C=t(e,`${r}-event-finishes`,`uint32`,m),w=t(e,`${r}-track-trip-offsets`,`uint32`,s+1),k=t(e,`${r}-track-trip-counts`,`uint32`,s),A=t(e,`${r}-trip-total`,`uint32`,1),j=t(e,`${r}-trip-records`,`uint32`,a.ids.length*4),M=S(e,{id:`${r}-merge-events`,operation:q,invocationCount:s,bindings:[{name:`stayStarts`,view:o.startRows,type:`u32`,access:`read`},{name:`stayDurations`,view:o.durations,type:`f32`,access:`read`},{name:`triplegStarts`,view:l,type:`u32`,access:`read`},{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`trackStayOffsets`,view:_,type:`u32`,access:`read`},{name:`trackTriplegOffsets`,view:v,type:`u32`,access:`read`},{name:`eventIdentifiers`,view:b,type:`u32`,access:`read_write`},{name:`trackEventCounts`,view:y,type:`u32`,access:`read_write`}],body:`let activityThreshold = parameters[parametersOffset + 1u];
  let stayEnd = trackStayOffsets[trackStayOffsetsOffset + index + 1u];
  let triplegEnd = trackTriplegOffsets[trackTriplegOffsetsOffset + index + 1u];
  var stayCursor = trackStayOffsets[trackStayOffsetsOffset + index];
  var triplegCursor = trackTriplegOffsets[trackTriplegOffsetsOffset + index];
  var event = stayCursor + triplegCursor;
  trackEventCounts[trackEventCountsOffset + index] = event;
  while (stayCursor < stayEnd || triplegCursor < triplegEnd) {
    let takeStay = triplegCursor >= triplegEnd || (stayCursor < stayEnd && stayStarts[stayStartsOffset + stayCursor] <= triplegStarts[triplegStartsOffset + triplegCursor]);
    if (takeStay) {
      let isActivity = stayDurations[stayDurationsOffset + stayCursor] > activityThreshold;
      eventIdentifiers[eventIdentifiersOffset + event] = (stayCursor << 2u) | select(0u, 1u, isActivity);
      stayCursor++;
    } else {
      eventIdentifiers[eventIdentifiersOffset + event] = (triplegCursor << 2u) | 2u;
      triplegCursor++;
    }
    event++;
  }
  if (index == ${s-1}u) { trackEventCounts[trackEventCountsOffset + ${s}u] = event; }`}),F=S(e,{id:`${r}-event-rows`,operation:q,invocationCount:m,bindings:[{name:`eventIdentifiers`,view:b,type:`u32`,access:`read`},{name:`stayStarts`,view:o.startRows,type:`u32`,access:`read`},{name:`stayFinishes`,view:o.finishRows,type:`u32`,access:`read`},{name:`triplegStarts`,view:l,type:`u32`,access:`read`},{name:`triplegEnds`,view:u,type:`u32`,access:`read`},{name:`eventCount`,view:y,type:`u32`,access:`read`},{name:`eventStartRows`,view:x,type:`u32`,access:`read_write`},{name:`eventFinishRows`,view:C,type:`u32`,access:`read_write`}],body:`if (index < eventCount[eventCountOffset + ${s}u]) {
    let packed = eventIdentifiers[eventIdentifiersOffset + index];
    let identifier = packed >> 2u;
    if ((packed & 2u) != 0u) {
      eventStartRows[eventStartRowsOffset + index] = triplegStarts[triplegStartsOffset + identifier];
      eventFinishRows[eventFinishRowsOffset + index] = triplegEnds[triplegEndsOffset + identifier] - 1u;
    } else {
      eventStartRows[eventStartRowsOffset + index] = stayStarts[stayStartsOffset + identifier];
      eventFinishRows[eventFinishRowsOffset + index] = stayFinishes[stayFinishesOffset + identifier];
    }
  }`}),I=`${g}
struct TripState { count: u32, activeTripleg: bool, nonActivityCount: u32, firstStart: u32, lastFinish: u32, origin: u32, hasDestination: bool, destination: u32, openDestination: bool }
fn isEventActivity(event: u32) -> bool { return (eventIdentifiers[eventIdentifiersOffset + event] & 1u) != 0u; }
fn isEventTripleg(event: u32) -> bool { return (eventIdentifiers[eventIdentifiersOffset + event] & 2u) != 0u; }
fn eventId(event: u32) -> u32 { return eventIdentifiers[eventIdentifiersOffset + event] >> 2u; }
fn isGapBetween(a: u32, b: u32) -> bool {
  let maximumGap = parameters[parametersOffset];
  return maximumGap > 0.0 && timeDifferenceRows(eventStartRows[eventStartRowsOffset + b], eventFinishRows[eventFinishRowsOffset + a]) > maximumGap;
}`,L=e=>`let firstEvent = trackEventCounts[trackEventCountsOffset + index];
  let lastEvent = trackEventCounts[trackEventCountsOffset + index + 1u];
  var state: TripState;
  state.count = 0u; state.activeTripleg = false; state.nonActivityCount = 0u;
  state.origin = ${N}; state.destination = ${N}; state.hasDestination = false; state.openDestination = false;
  state.firstStart = ${N}; state.lastFinish = ${N};
  ${e?`let baseRow = trackTripOffsets[trackTripOffsetsOffset + index];`:``}
  for (var event = firstEvent; event < lastEvent; event++) {
    let isActivity = isEventActivity(event);
    let previousIsActivity = event > firstEvent && isEventActivity(event - 1u);
    let nextIsActivity = event + 1u < lastEvent && isEventActivity(event + 1u);
    let isGapBefore = event > firstEvent && isGapBetween(event - 1u, event);
    let isLastActivity = isActivity && !nextIsActivity;
    let isFirstOfTrack = event == firstEvent;
    let startsTrip = isFirstOfTrack || isGapBefore || isLastActivity;
    // A destination pending from the previous non-activity event resolves on this event.
    if (state.openDestination) {
      state.openDestination = false;
      if (isActivity && !isGapBefore) { state.destination = eventId(event); }
      else { state.destination = ${N}; }
    }
    if (startsTrip && event > firstEvent) {
      if (state.activeTripleg) {
        ${e?`let row = baseRow + state.count;
        if (row < ${a.ids.length}u) {
          tripRecords[tripRecordsOffset + 4u * row] = state.firstStart;
          tripRecords[tripRecordsOffset + 4u * row + 1u] = state.lastFinish;
          tripRecords[tripRecordsOffset + 4u * row + 2u] = state.origin;
          tripRecords[tripRecordsOffset + 4u * row + 3u] = state.destination;
        }`:``}
        state.count++;
      }
      state.activeTripleg = false;
      state.nonActivityCount = 0u;
      state.destination = ${N};
      state.origin = ${N};
    }
    if (!isActivity) {
      if (state.nonActivityCount == 0u) {
        state.firstStart = eventStartRows[eventStartRowsOffset + event];
        state.origin = select(${N}, eventId(event - 1u), event > firstEvent && previousIsActivity && !isGapBefore);
      }
      state.nonActivityCount++;
      state.lastFinish = eventFinishRows[eventFinishRowsOffset + event];
      if (isEventTripleg(event)) { state.activeTripleg = true; }
      state.openDestination = true;
    }
  }
  if (state.activeTripleg) {
    if (state.openDestination) { state.destination = ${N}; }
    ${e?`let row = baseRow + state.count;
    if (row < ${a.ids.length}u) {
      tripRecords[tripRecordsOffset + 4u * row] = state.firstStart;
      tripRecords[tripRecordsOffset + 4u * row + 1u] = state.lastFinish;
      tripRecords[tripRecordsOffset + 4u * row + 2u] = state.origin;
      tripRecords[tripRecordsOffset + 4u * row + 3u] = state.destination;
    }`:``}
    state.count++;
  }
  ${e?``:`tripCounts[tripCountsOffset + index] = state.count;`}`,R=[...T(i),{name:`parameters`,view:i.parameters,type:`f32`,access:`read`},{name:`trackEventCounts`,view:y,type:`u32`,access:`read`},{name:`eventIdentifiers`,view:b,type:`u32`,access:`read`},{name:`eventStartRows`,view:x,type:`u32`,access:`read`},{name:`eventFinishRows`,view:C,type:`u32`,access:`read`}];return[O(e,{id:`${r}-offsets-stays`,operation:q,tracks:o.tracks,count:o.status.count,offsets:_,capacity:f,trackCount:s}),O(e,{id:`${r}-offsets-triplegs`,operation:q,tracks:d,count:c,offsets:v,capacity:p,trackCount:s}),M,F,S(e,{id:`${r}-trip-count`,operation:q,variant:h,invocationCount:s,bindings:[...R,{name:`tripCounts`,view:k,type:`u32`,access:`read_write`}],declarations:I,body:L(!1)}),...new P({id:`${r}-trip-offset-scan`,input:k,output:w,mode:`exclusive`}).getCommandNodes(e),S(e,{id:`${r}-trip-offsets`,operation:q,invocationCount:1,bindings:[...s>0?[{name:`tripCounts`,view:k,type:`u32`,access:`read`}]:[],{name:`trackTripOffsets`,view:w,type:`u32`,access:`read_write`},{name:`tripTotal`,view:A,type:`u32`,access:`read_write`}],body:`let required = ${s>0?`trackTripOffsets[trackTripOffsetsOffset + ${s-1}u] + tripCounts[tripCountsOffset + ${s-1}u]`:`0u`};
  trackTripOffsets[trackTripOffsetsOffset + ${s}u] = required;
  tripTotal[tripTotalOffset] = required;`}),S(e,{id:`${r}-trip-write`,operation:q,variant:h,invocationCount:s,bindings:[...R,{name:`trackTripOffsets`,view:w,type:`u32`,access:`read`},{name:`tripRecords`,view:j,type:`u32`,access:`read_write`}],declarations:I,body:L(!0)}),...this.createTripTableNodes(e,{tripTotal:A,tripRecords:j,trackTripOffsets:w,triplegStarts:l,triplegTotal:c})]}createTripTableNodes(e,n){let{id:r,props:i}=this,a=i.output.trips,{tripTotal:o,tripRecords:s,trackTripOffsets:c,triplegStarts:l,triplegTotal:u}=n,d=i.output.triplegs.ids.length,f=t(e,`${r}-trip-input-loss`,`uint32`,1),p=[i.staypoints?.status.overflow,i.staypoints?.status.candidateOverflow].filter(e=>!!e),m=a.ids.length,h=i.trackOffsets.length-1,g=a.startRows??t(e,`${r}-trip-starts`,`uint32`,m),_=a.finishRows??t(e,`${r}-trip-finishes`,`uint32`,m),v=a.originStaypoints??t(e,`${r}-trip-origins`,`uint32`,m),y=a.destinationStaypoints??t(e,`${r}-trip-destinations`,`uint32`,m),b=[S(e,{id:`${r}-trip-table`,operation:q,invocationCount:m,bindings:[{name:`tripRecords`,view:s,type:`u32`,access:`read`},{name:`tripTotal`,view:o,type:`u32`,access:`read`},{name:`starts`,view:g,type:`u32`,access:`read_write`},{name:`finishes`,view:_,type:`u32`,access:`read_write`},{name:`origins`,view:v,type:`u32`,access:`read_write`},{name:`destinations`,view:y,type:`u32`,access:`read_write`}],body:`if (index < tripTotal[tripTotalOffset]) {
    starts[startsOffset + index] = tripRecords[tripRecordsOffset + 4u * index];
    finishes[finishesOffset + index] = tripRecords[tripRecordsOffset + 4u * index + 1u];
    origins[originsOffset + index] = tripRecords[tripRecordsOffset + 4u * index + 2u];
    destinations[destinationsOffset + index] = tripRecords[tripRecordsOffset + 4u * index + 3u];
  } else {
    starts[startsOffset + index] = ${N};
    finishes[finishesOffset + index] = ${N};
    origins[originsOffset + index] = ${N};
    destinations[destinationsOffset + index] = ${N};
  }`}),S(e,{id:`${r}-trip-ids`,operation:q,invocationCount:m,bindings:[{name:`tripTotal`,view:o,type:`u32`,access:`read`},{name:`trackTripOffsets`,view:c,type:`u32`,access:`read`},{name:`ids`,view:a.ids,type:`u32`,access:`read_write`}],body:`if (index < tripTotal[tripTotalOffset]) {
    var low = 0u;
    var high = ${h}u;
    while (low + 1u < high) {
      let middle = (low + high) / 2u;
      if (trackTripOffsets[trackTripOffsetsOffset + middle] <= index) { low = middle; } else { high = middle; }
    }
    ids[idsOffset + index] = low;
  } else {
    ids[idsOffset + index] = ${N};
  }`}),x(e,{id:`${r}-trip-publish`,operation:q,requiredCount:o,output:{...a,status:a.status},candidateOverflowSources:[f,...p]})];return b.unshift(S(e,{id:`${r}-trip-input-loss`,operation:q,invocationCount:1,bindings:[{name:`triplegTotal`,view:u,type:`u32`,access:`read`},{name:`loss`,view:f,type:`u32`,access:`read_write`}],body:`loss[lossOffset] = select(0u, 1u, triplegTotal[triplegTotalOffset] > ${d}u);`})),a.triplegTripIds&&b.push(S(e,{id:`${r}-tripleg-trips`,operation:q,invocationCount:i.output.triplegs.ids.length,bindings:[{name:`triplegStarts`,view:l,type:`u32`,access:`read`},{name:`triplegTotal`,view:u,type:`u32`,access:`read`},{name:`tripTotal`,view:o,type:`u32`,access:`read`},{name:`tripStarts`,view:g,type:`u32`,access:`read`},{name:`tripFinishes`,view:_,type:`u32`,access:`read`},{name:`triplegTripIds`,view:a.triplegTripIds,type:`u32`,access:`read_write`}],body:`var trip = ${N};
  if (index < min(triplegTotal[triplegTotalOffset], ${i.output.triplegs.ids.length}u)) {
    let row = triplegStarts[triplegStartsOffset + index];
    let total = min(tripTotal[tripTotalOffset], ${m}u);
    var low = 0u;
    var high = total;
    while (low < high) {
      let middle = (low + high) / 2u;
      if (tripStarts[tripStartsOffset + middle] <= row) { low = middle + 1u; } else { high = middle; }
    }
    if (low > 0u && tripStarts[tripStartsOffset + low - 1u] <= row && row <= tripFinishes[tripFinishesOffset + low - 1u]) { trip = low - 1u; }
  }
  triplegTripIds[triplegTripIdsOffset + index] = trip;`})),b}};function X(e){let t=[];for(let e of F){let n=[e[0]];for(let r=1;r<e.length;r++){let i=e[r-1];Math.hypot(e[r][0]-i[0],e[r][1]-i[1])>4e3&&(t.push(n),n=[]),n.push(e[r])}t.push(n)}return t.filter(e=>e.length>=14).sort((e,t)=>t.length-e.length).slice(0,e)}function Z(e,t){let n=L(e,{trackCount:t,minimumFixes:0,maximumFixes:999}),r=X(t).flat(),i=r.map(e=>e[0]),a=r.map(e=>e[1]),o=Math.max(...i)-Math.min(...i),s=Math.max(...a)-Math.min(...a),c=Math.sqrt(o/(.9*e.width)*(s/.9));return{...n,metersPerUnit:c}}function Q(e,t){return{positions:e.upload(`positions`,`float32x2`,t.positions),timestamps:e.upload(`timestamps`,`float32`,t.timestamps),trackOffsets:e.upload(`offsets`,`uint32`,t.trackOffsets),edges:e.upload(`edges`,`uint32x2`,I(t.trackOffsets))}}function $(e,t,n,r){let i={parameters:e.allocate(`staypoint-parameters`,`float32`,4),tracks:e.allocate(`staypoint-tracks`,`uint32`,512),count:e.allocate(`staypoint-count`,`uint32`,1),overflow:e.allocate(`staypoint-overflow`,`uint32`,1),candidateOverflow:e.allocate(`staypoint-candidate-overflow`,`uint32`,1),startRows:e.allocate(`staypoint-start-rows`,`uint32`,512),endRows:e.allocate(`staypoint-end-rows`,`uint32`,512),finishRows:e.allocate(`staypoint-finish-rows`,`uint32`,512),centroids:e.allocate(`staypoint-centroids`,`float32x2`,512),durations:e.allocate(`staypoint-durations`,`float32`,512),rowStaypointIds:e.allocate(`row-staypoint-ids`,`uint32`,t.rowCount)};return e.graph.add(new K({positions:n.positions.view,timestamps:n.timestamps.view,trackOffsets:n.trackOffsets.view,parameters:i.parameters.view,maximumSearchRows:r,output:{ids:i.tracks.view,status:{count:i.count.view,overflow:i.overflow.view,candidateOverflow:i.candidateOverflow.view},startRows:i.startRows.view,endRows:i.endRows.view,finishRows:i.finishRows.view,centroids:i.centroids.view,durations:i.durations.view,staypointIds:i.rowStaypointIds.view}})),i}function ee(e,t){e.parameters.write(H({distanceThreshold:t.distanceThreshold,timeThreshold:t.timeThreshold,maximumGap:t.maximumGap??0}))}async function te(e){let t=await e.buffer.readAsync();return new Uint32Array(t.buffer.slice(t.byteOffset,t.byteOffset+t.byteLength))}async function ne(e){let t=await e.buffer.readAsync();return new Float32Array(t.buffer.slice(t.byteOffset,t.byteOffset+t.byteLength))}function re(e,t){let n=0,r=e.length-2;for(;n<r;){let i=n+r+1>>1;e[i]<=t?n=i:r=i-1}return n}function ie(e,t,n){let r=[],{positions:i,timestamps:a,trackOffsets:o}=e;for(let e=0;e<o.length-1;e++){let s=o[e+1],c=o[e];for(let o=c+1;o<s;o++){if(Math.hypot(i[o*2]-i[c*2],i[o*2+1]-i[c*2+1])<t)continue;let s=a[o]-a[c];if(s>=n){let t=0,n=0;for(let e=c;e<o;e++)t+=i[e*2],n+=i[e*2+1];r.push({track:e,startRow:c,endRow:o,centroid:[t/(o-c),n/(o-c)],duration:s})}c=o}}return r}function ae(e,t){let n=[];for(let r=0;r<t.length-1;r++)for(let i=t[r];i<t[r+1]-1;i++)n.push(e[i*2],e[i*2+1],e[i*2+2],e[i*2+3]);return Float32Array.from(n)}function oe(e,t=e.positions){let n=new Float32Array(e.rowCount);for(let r=0;r<e.trackCount;r++)for(let i=e.trackOffsets[r]+1;i<e.trackOffsets[r+1];i++){let r=e.timestamps[i]-e.timestamps[i-1];n[i]=Math.hypot(t[i*2]-t[i*2-2],t[i*2+1]-t[i*2-1])/Math.max(r,1e-6)}return n}function se(e,t,n,r){let i={parameters:e.allocate(`segment-parameters`,`float32`,4),triplegTracks:e.allocate(`tripleg-tracks`,`uint32`,512),triplegCount:e.allocate(`tripleg-count`,`uint32`,1),triplegOverflow:e.allocate(`tripleg-overflow`,`uint32`,1),triplegStartRows:e.allocate(`tripleg-start-rows`,`uint32`,512),triplegEndRows:e.allocate(`tripleg-end-rows`,`uint32`,512),rowTriplegIds:e.allocate(`row-tripleg-ids`,`uint32`,t.rowCount),tripCount:e.allocate(`trip-count`,`uint32`,1),tripCandidateOverflow:e.allocate(`trip-candidate-overflow`,`uint32`,1),triplegCandidateOverflow:e.allocate(`tripleg-candidate-overflow`,`uint32`,1),triplegTripIds:e.allocate(`tripleg-trip-ids`,`uint32`,512)},a=e.allocate(`trip-tracks`,`uint32`,512),o=i.triplegOverflow,s=e.allocate(`trip-overflow`,`uint32`,1);return e.graph.add(new Y({positions:n.positions.view,timestamps:n.timestamps.view,trackOffsets:n.trackOffsets.view,staypointIds:r.rowStaypointIds.view,staypoints:{tracks:r.tracks.view,startRows:r.startRows.view,finishRows:r.finishRows.view,durations:r.durations.view,status:{count:r.count.view,overflow:r.overflow.view,candidateOverflow:r.candidateOverflow.view}},parameters:i.parameters.view,output:{triplegs:{ids:i.triplegTracks.view,status:{count:i.triplegCount.view,overflow:o.view,candidateOverflow:i.triplegCandidateOverflow.view},startRows:i.triplegStartRows.view,endRows:i.triplegEndRows.view,rowTriplegIds:i.rowTriplegIds.view},trips:{ids:a.view,status:{count:i.tripCount.view,overflow:s.view,candidateOverflow:i.tripCandidateOverflow.view},triplegTripIds:i.triplegTripIds.view}}})),i}export{ie as a,ne as c,ee as d,J as f,ae as i,te as l,$ as n,oe as o,R as p,Z as r,re as s,se as t,Q as u};