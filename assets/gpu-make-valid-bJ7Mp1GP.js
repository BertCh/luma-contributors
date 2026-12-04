import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,d as n,n as r,v as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./gpu-scan-DYqXBYCv.js";import{s as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{A as s,C as c,D as l,_ as u,j as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as f}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as p}from"./exact-geometry-wgsl-CRlROAfp.js";import{t as m}from"./gpu-sort-DJW-ayr2.js";import{a as h,p as g}from"./wgsl-common-BKrfDSni.js";import{n as _}from"./segment-bvh-DZr3zTR3.js";import{t as v}from"./binary-search-wgsl-KqEjkes6.js";import{n as y}from"./gpu-line-noding-BA7YuJBt.js";import{n as b,t as x}from"./gpu-polygonize-C4iNkRZj.js";import{a as S,i as C,n as w,r as T,s as E,t as D}from"./topology-status-Bc1c6AYr.js";import{b as O}from"./spatial-context-DmS4L1rK.js";function k(e,t){let{id:r,operation:i,records:a,leafCapacity:s}=t,c=a.length/5,l=t=>n(e,`${r}-${t}`,`uint32`,c),u=l(`height-keys`),d=l(`rows`),f=l(`sorted-height-keys`),p=l(`height-rows`),v=l(`group-keys`),y=l(`sorted-groups`),b=l(`sorted-rows`),x=n(e,`${r}-sorted-records`,`uint32`,a.length),S=n(e,`${r}-minima`,`float32x2`,c),C=n(e,`${r}-maxima`,`float32x2`,c),w=[o(e,{id:`${r}-height-keys`,operation:i,variant:`parity-height-keys`,bindings:[{name:`records`,view:a,type:`u32`,access:`read`},{name:`keys`,view:u,type:`u32`,access:`read_write`},{name:`rows`,view:d,type:`u32`,access:`read_write`}],invocationCount:c,declarations:`${h}\n${g}`,body:`let base = recordsOffset + 5u * index;
  let first = vec2f(bitcast<f32>(records[base]), bitcast<f32>(records[base + 1u]));
  let second = vec2f(bitcast<f32>(records[base + 2u]), bitcast<f32>(records[base + 3u]));
  let finite = isFiniteValue(first.x) && isFiniteValue(first.y) && isFiniteValue(second.x) && isFiniteValue(second.y);
  let height = select(-3.402823466e+38, min(first.y, second.y), finite);
  keys[keysOffset + index] = getOrderedKey(height);
  rows[rowsOffset + index] = index;`}),...new m({id:`${r}-height-sort`,keys:u,values:d,outputKeys:f,outputValues:p,algorithm:`radix`}).getCommandNodes(e),o(e,{id:`${r}-group-keys`,operation:i,variant:`parity-group-keys`,bindings:[{name:`records`,view:a,type:`u32`,access:`read`},{name:`rows`,view:p,type:`u32`,access:`read`},{name:`keys`,view:v,type:`u32`,access:`read_write`}],invocationCount:c,body:`keys[keysOffset + index] = records[recordsOffset + 5u * rows[rowsOffset + index] + 4u];`}),...new m({id:`${r}-group-sort`,keys:v,values:p,outputKeys:y,outputValues:b,algorithm:`radix`}).getCommandNodes(e),o(e,{id:`${r}-gather`,operation:i,variant:`parity-gather`,bindings:[{name:`records`,view:a,type:`u32`,access:`read`},{name:`rows`,view:b,type:`u32`,access:`read`},{name:`sortedRecords`,view:x,type:`u32`,access:`read_write`},{name:`minima`,view:S,type:`f32`,access:`read_write`},{name:`maxima`,view:C,type:`f32`,access:`read_write`}],invocationCount:c,declarations:g,body:`let source = recordsOffset + 5u * rows[rowsOffset + index];
  for (var component = 0u; component < 5u; component++) {
    sortedRecords[sortedRecordsOffset + 5u * index + component] = records[source + component];
  }
  let first = vec2f(bitcast<f32>(records[source]), bitcast<f32>(records[source + 1u]));
  let second = vec2f(bitcast<f32>(records[source + 2u]), bitcast<f32>(records[source + 3u]));
  let finite = isFiniteValue(first.x) && isFiniteValue(first.y) && isFiniteValue(second.x) && isFiniteValue(second.y);
  let unused = records[source + 4u] == 0xffffffffu;
  // Non-finite edges still reach the exact crossing helper and preserve its uncertainty flag.
  let minimum = select(select(-3.402823466e+38, min(first.y, second.y), finite), 3.402823466e+38, unused);
  let maximum = select(select(3.402823466e+38, max(first.y, second.y), finite), -3.402823466e+38, unused);
  minima[minimaOffset + 2u * index] = 0.0;
  minima[minimaOffset + 2u * index + 1u] = minimum;
  maxima[maximaOffset + 2u * index] = 0.0;
  maxima[maximaOffset + 2u * index + 1u] = maximum;`})],T=_(e,{id:r,operation:i,minima:S,maxima:C,leafCapacity:s,spatialSort:!1});return w.push(...T.nodes),{nodes:w,bvh:T.bvh,records:x,groups:y}}var A=`GPUMakeValid`,j=class{id;props;spatialContext;constructor(n){let a=r(n,[`id`,`spatialContext`,`polygons`,`intersectionCapacity`,`precision`,`snapRounding`,`output`,`spatialSort`,`leafCapacity`]);this.id=a.id??`make-valid`,this.spatialContext=t(O(this.id,a.spatialContext));let o=r(a.output,[`nodedSegments`,`directedEdges`,`polygons`,`diagnostics`,`status`]),c=D,l=Object.freeze({...a,spatialContext:this.spatialContext,polygons:r(a.polygons,[`kind`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`sourceIds`]),precision:r(a.precision,[`vertexTolerance`,`predicates`,`storage`]),snapRounding:a.snapRounding&&r(a.snapRounding,[`gridSize`,`lattice`]),output:Object.freeze({nodedSegments:Object.freeze({...r(o.nodedSegments,[`endpoints`,`sourceFeatureIds`,`sourceRingIds`,`sourceEdgeIds`,`sourceStartParameters`,`sourceEndParameters`]),status:c(o.nodedSegments.status)}),directedEdges:Object.freeze({...r(o.directedEdges,[`endpoints`,`sourceSegmentIds`,`sourceFeatureIds`,`twinIds`,`ringIds`,`flags`]),status:c(o.directedEdges.status)}),polygons:r(o.polygons,[`kind`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`,`sourceIds`]),diagnostics:r(o.diagnostics,[`edgeClasses`,`closedRingCount`,`openChainCount`,`cutEdgeCount`,`dangleCount`,`unusedEdgeCount`]),status:c(o.status)})});this.props=l,e(this.id,!(`requiredRingCount`in l.output.directedEdges.status),`output.directedEdges.status.requiredRingCount is final-only; use output.directedEdges.status.requiredCount or output.status.requiredRingCount`);for(let[e,t]of[[`output.status`,l.output.status],[`output.nodedSegments.status`,l.output.nodedSegments.status],[`output.directedEdges.status`,l.output.directedEdges.status]])T(this.id,t,e),e!==`output.status`&&S(this.id,t,e);if(w(this.id,l.output.status),C(this.id,l.output),l.polygons.kind!==`polygons`)throw Error(`${this.id} polygons.kind must be polygons`);if(l.polygons.ringOffsets.length<2)throw Error(`${this.id} polygons require at least one ring`);u(this.id,`intersectionCapacity`,l.intersectionCapacity),l.leafCapacity!==void 0&&s(this.id,`leafCapacity`,l.leafCapacity);let{polygons:f}=l.output,p=f.ringOffsets.length-1;d(f.positions,[`float32x2`],`${this.id} output.polygons.positions`);for(let[e,t]of[[`ringOffsets`,f.ringOffsets],[`polygonOffsets`,f.polygonOffsets],[`featureOffsets`,f.featureOffsets],[`sourceIds`,f.sourceIds]])i(t,`${this.id} output.polygons.${e}`);if(p<1||f.polygonOffsets.length!==p+1||f.featureOffsets.length!==p+1||f.sourceIds.length!==p)throw Error(`${this.id} polygon offset and source capacities must share one ring capacity`)}getCommandNodes(e){return M(e,this)}};function M(e,t,r){let{id:i,props:s}=t,{polygons:u}=s,d=2**Math.ceil(Math.log2(s.output.nodedSegments.endpoints.length));c(e.device,i,`parity segment records`,s.output.nodedSegments.endpoints.length*5*Uint32Array.BYTES_PER_ELEMENT,`reduce output.nodedSegments.endpoints.length`),c(e.device,i,`parity BVH nodes`,(2*d-1)*2*Float32Array.BYTES_PER_ELEMENT,`reduce output.nodedSegments.endpoints.length`);let m=u.ringOffsets.length-1,h=u.positions.length,g=h+m;y(i,e.device,g,m,s.intersectionCapacity);let _=n(e,`${i}-ring-source-ids`,`uint32`,m),S=n(e,`${i}-ring-feature-rows`,`uint32`,m),C=u.sourceIds?[{name:`inputSourceIds`,view:u.sourceIds,type:`u32`,access:`read`}]:[],w=[o(e,{id:`${i}-ring-sources`,operation:A,variant:`ring-sources`,bindings:[{name:`featureOffsets`,view:u.featureOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:u.polygonOffsets,type:`u32`,access:`read`},...C,{name:`ringSourceIds`,view:_,type:`u32`,access:`read_write`},{name:`ringFeatureRows`,view:S,type:`u32`,access:`read_write`}],invocationCount:m,declarations:`const FEATURE_COUNT: u32 = ${u.featureOffsets.length-1}u;
const POLYGON_COUNT: u32 = ${u.polygonOffsets.length-1}u;`,body:`var polygonLow = 0u;
  var polygonHigh = POLYGON_COUNT;
  while (polygonLow + 1u < polygonHigh) {
    let middle = (polygonLow + polygonHigh) / 2u;
    if (polygonOffsets[polygonOffsetsOffset + middle] <= index) { polygonLow = middle; } else { polygonHigh = middle; }
  }
  var featureLow = 0u;
  var featureHigh = FEATURE_COUNT;
  while (featureLow + 1u < featureHigh) {
    let middle = (featureLow + featureHigh) / 2u;
    if (featureOffsets[featureOffsetsOffset + middle] <= polygonLow) { featureLow = middle; } else { featureHigh = middle; }
  }
  ringSourceIds[ringSourceIdsOffset + index] = ${u.sourceIds?`inputSourceIds[inputSourceIdsOffset + featureLow]`:`featureLow`};
  ringFeatureRows[ringFeatureRowsOffset + index] = featureLow;`})],{output:T}=s,D=T.polygons.ringOffsets.length-1,O=T.polygons.positions.length,j=T.nodedSegments.endpoints.length;l(i,e,[u.positions,u.featureOffsets,u.polygonOffsets,u.ringOffsets,u.sourceIds,T.polygons.positions,T.polygons.featureOffsets,T.polygons.polygonOffsets,T.polygons.ringOffsets,T.polygons.sourceIds,T.nodedSegments.endpoints,T.nodedSegments.sourceRingIds,...Object.values(T.nodedSegments.status),...Object.values(T.status)]);let M=n(e,`${i}-ring-closure-positions`,`float32x2`,g),N=n(e,`${i}-ring-closure-offsets`,`uint32`,m+1);w.push(o(e,{id:`${i}-ring-closure-offsets`,operation:A,variant:`ring-closure-offsets`,bindings:[{name:`ringOffsets`,view:u.ringOffsets,type:`u32`,access:`read`},{name:`closedOffsets`,view:N,type:`u32`,access:`read_write`}],invocationCount:m+1,body:`closedOffsets[closedOffsetsOffset + index] = ringOffsets[ringOffsetsOffset + index] + index;`}),o(e,{id:`${i}-ring-closure-positions`,operation:A,variant:`ring-closure-positions`,bindings:[{name:`positions`,view:u.positions,type:`f32`,access:`read`},{name:`ringOffsets`,view:u.ringOffsets,type:`u32`,access:`read`},{name:`closedPositions`,view:M,type:`f32`,access:`read_write`}],invocationCount:g,declarations:`const RING_COUNT: u32 = ${m}u;
const VERTEX_COUNT: u32 = ${h}u;`,body:`var ring = 0u;
  var high = RING_COUNT;
  while (ring + 1u < high) {
    let middle = (ring + high) / 2u;
    if (ringOffsets[ringOffsetsOffset + middle] + middle <= index) { ring = middle; } else { high = middle; }
  }
  let ringStart = ringOffsets[ringOffsetsOffset + ring];
  let ringEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
  var point = vec2f(0.0);
  var source = ringStart;
  var hasSource = ringEnd > ringStart;
  if (hasSource) {
    source = index - ring;
    if (index < ringStart || source >= ringEnd) { source = ringStart; }
  } else {
    source = ringOffsets[ringOffsetsOffset];
    hasSource = ringOffsets[ringOffsetsOffset + RING_COUNT] > source;
  }
  if (hasSource) {
    source = min(source, VERTEX_COUNT - 1u);
    point = vec2f(positions[positionsOffset + 2u * source], positions[positionsOffset + 2u * source + 1u]);
  }
  closedPositions[closedPositionsOffset + 2u * index] = point.x;
  closedPositions[closedPositionsOffset + 2u * index + 1u] = point.y;`}));let P={kind:`polygons`,positions:n(e,`${i}-face-positions`,`float32x2`,O),featureOffsets:n(e,`${i}-face-feature-offsets`,`uint32`,D+1),polygonOffsets:n(e,`${i}-face-polygon-offsets`,`uint32`,D+1),ringOffsets:n(e,`${i}-face-ring-offsets`,`uint32`,D+1),sourceIds:n(e,`${i}-face-source-ids`,`uint32`,D)},F={id:`${i}-polygonize`,spatialContext:t.spatialContext,lines:{kind:`lines`,positions:M,lineOffsets:N,sourceIds:_},groupIds:S,intersectionCapacity:s.intersectionCapacity,precision:s.precision,snapRounding:s.snapRounding,output:{...T,polygons:P},spatialSort:s.spatialSort,leafCapacity:s.leafCapacity};w.push(...b(e,new x(F),r&&(()=>r(M)))),w.push(o(e,{id:`${i}-source-edge-rows`,operation:A,variant:`source-edge-rows`,bindings:[{name:`count`,view:T.nodedSegments.status.count,type:`u32`,access:`read`},{name:`sourceRingIds`,view:T.nodedSegments.sourceRingIds,type:`u32`,access:`read`},{name:`sourceEdgeIds`,view:T.nodedSegments.sourceEdgeIds,type:`u32`,access:`read_write`}],invocationCount:T.nodedSegments.endpoints.length,body:`let edge = sourceEdgeIds[sourceEdgeIdsOffset + index];
  let ring = sourceRingIds[sourceRingIdsOffset + index];
  if (index < count[countOffset] && edge != ${E}u && ring != ${E}u) {
    sourceEdgeIds[sourceEdgeIdsOffset + index] = edge - ring;
  }`}));let I=`${E}u`,L=(t,r)=>n(e,`${i}-${t}`,`uint32`,r),R=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),z=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),B=(t,n,r,a,s)=>o(e,{id:`${i}-${t}`,operation:A,variant:t,bindings:n,invocationCount:r,body:a,declarations:s}),V=D-1,H=L(`noded-records`,j*5),U=n(e,`${i}-face-probes`,`float32x4`,D),W=L(`keep`,D),G=L(`ring-counts`,D),K=L(`vertex-counts`,D),q=L(`keep-scan`,D),J=L(`ring-scan`,D),Y=L(`vertex-scan`,D),X=L(`kept-ids`,D),Z=L(`kept-vertex-starts`,D+1);w.push(B(`parity-segments`,[R(`count`,T.nodedSegments.status.count),R(`endpoints`,T.nodedSegments.endpoints,`f32`),R(`nodedRings`,T.nodedSegments.sourceRingIds),R(`ringFeatureRows`,S),z(`records`,H)],j,`var group = ${I};
  var first = vec2f(0.0);
  var second = vec2f(0.0);
  if (index < count[countOffset]) {
    group = ringFeatureRows[ringFeatureRowsOffset + nodedRings[nodedRingsOffset + index]];
    first = vec2f(endpoints[endpointsOffset + 4u * index], endpoints[endpointsOffset + 4u * index + 1u]);
    second = vec2f(endpoints[endpointsOffset + 4u * index + 2u], endpoints[endpointsOffset + 4u * index + 3u]);
  }
  records[recordsOffset + 5u * index] = bitcast<u32>(first.x);
  records[recordsOffset + 5u * index + 1u] = bitcast<u32>(first.y);
  records[recordsOffset + 5u * index + 2u] = bitcast<u32>(second.x);
  records[recordsOffset + 5u * index + 3u] = bitcast<u32>(second.y);
  records[recordsOffset + 5u * index + 4u] = group;
`),B(`face-probes`,[R(`facePositions`,P.positions,`f32`),R(`faceRingOffsets`,P.ringOffsets),R(`facePolygonOffsets`,P.polygonOffsets),R(`faceSourceIds`,P.sourceIds),z(`probes`,U,`f32`)],D,`var first = vec2f(0.0);
  var second = vec2f(0.0);
  if (faceSourceIds[faceSourceIdsOffset + index] != ${I}) {
    let shell = facePolygonOffsets[facePolygonOffsetsOffset + index];
    let start = faceRingOffsets[faceRingOffsetsOffset + shell];
    let end = faceRingOffsets[faceRingOffsetsOffset + shell + 1u];
    if (end - start >= 3u) {
      first = vec2f(facePositions[facePositionsOffset + 2u * start], facePositions[facePositionsOffset + 2u * start + 1u]);
      second = vec2f(facePositions[facePositionsOffset + 2u * start + 2u], facePositions[facePositionsOffset + 2u * start + 3u]);
    }
  }
  probes[probesOffset + 4u * index] = first.x;
  probes[probesOffset + 4u * index + 1u] = first.y;
  probes[probesOffset + 4u * index + 2u] = second.x;
  probes[probesOffset + 4u * index + 3u] = second.y;`));let Q=k(e,{id:`${i}-parity`,operation:A,records:H,leafCapacity:d}),{bvh:$}=Q;return w.push(...Q.nodes,B(`face-parity`,[R(`records`,Q.records),R(`sortedGroups`,Q.groups),R(`probes`,U,`f32`),R(`faceSourceIds`,P.sourceIds),R(`nodeMinima`,$.nodeMinima,`f32`),R(`nodeMaxima`,$.nodeMaxima,`f32`),R(`leafIds`,$.leafIds),z(`keep`,W)],D,`let group = faceSourceIds[faceSourceIdsOffset + index];
  var keepFace = 0u;
  if (group != ${I}) {
    let a = vec2f(probes[probesOffset + 4u * index], probes[probesOffset + 4u * index + 1u]);
    let b = vec2f(probes[probesOffset + 4u * index + 2u], probes[probesOffset + 4u * index + 3u]);
    if (any(a != b)) {
    // First edge of the counter-clockwise shell: the face lies on its left. The probe is the
    // symbolic point infinitesimally left of the edge's midpoint (utils/exact-geometry-wgsl.ts).
    let probe = ExactProbe(0.5 * (a + b), a, b, 1);
    var parity = 0u;
    var uncertain = false;
    let groupFirst = lowerBoundSortedGroups(0u, SEGMENT_CAPACITY, group);
    let groupLast = upperBoundSortedGroups(groupFirst, SEGMENT_CAPACITY, group);
    var node = 0u;
    loop {
      let level = firstLeadingBit(node + 1u);
      let span = LEAF_CAPACITY >> level;
      let nodeFirst = (node + 1u - (1u << level)) * span;
      let nodeLast = nodeFirst + span;
      let minimum = vec2f(nodeMinima[nodeMinimaOffset + 2u * node], nodeMinima[nodeMinimaOffset + 2u * node + 1u]);
      let maximum = vec2f(nodeMaxima[nodeMaximaOffset + 2u * node], nodeMaxima[nodeMaximaOffset + 2u * node + 1u]);
      // Use the endpoint interval, not the rounded midpoint: a one-step-tall probe may round
      // onto either endpoint. Equality stays a candidate for the infinitesimal side decision.
      // Keep both sides of the ray: an uncertifiable orientation left of the probe used to
      // retain the face too. Height rejection alone preserves that conservative fallback.
      if (nodeFirst < groupLast && nodeLast > groupFirst && minimum.y <= max(a.y, b.y) && maximum.y >= min(a.y, b.y)) {
        if (node < INTERNAL_NODE_COUNT) {
          node = 2u * node + 1u;
          continue;
        }
        let segment = leafIds[leafIdsOffset + node - INTERNAL_NODE_COUNT];
        if (segment < SEGMENT_CAPACITY && records[recordsOffset + 5u * segment + 4u] == group) {
          let base = recordsOffset + 5u * segment;
          let first = vec2f(bitcast<f32>(records[base]), bitcast<f32>(records[base + 1u]));
          let second = vec2f(bitcast<f32>(records[base + 2u]), bitcast<f32>(records[base + 3u]));
          // The single call site of the exact helpers in this kernel.
          let crossing = exactProbeCrossing(probe, first, second);
          if ((u32(crossing.y) & EXACT_FLAG_UNCERTAIN) != 0u) { uncertain = true; }
          if (crossing.x != 0) { parity = parity ^ 1u; }
        }
      }
      loop {
        if (node == 0u || (node & 1u) == 1u) { break; }
        node = (node - 1u) / 2u;
      }
      if (node == 0u) { break; }
      node++;
    }
    keepFace = select(0u, 1u, parity == 1u || uncertain);
    }
  }
  keep[keepOffset + index] = keepFace;`,`const SEGMENT_CAPACITY: u32 = ${j}u;
const INTERNAL_NODE_COUNT: u32 = ${$.internalNodeCount}u;
const LEAF_CAPACITY: u32 = ${d}u;
${v(`sortedGroups`)}
${f}
${p}`),B(`face-counts`,[R(`keep`,W),R(`faceRingOffsets`,P.ringOffsets),R(`facePolygonOffsets`,P.polygonOffsets),z(`ringCounts`,G),z(`vertexCounts`,K)],D,`let firstRing = facePolygonOffsets[facePolygonOffsetsOffset + index];
  let endRing = facePolygonOffsets[facePolygonOffsetsOffset + index + 1u];
  let isKept = keep[keepOffset + index] != 0u;
  ringCounts[ringCountsOffset + index] = select(0u, endRing - firstRing, isKept);
  vertexCounts[vertexCountsOffset + index] = select(0u, faceRingOffsets[faceRingOffsetsOffset + endRing] - faceRingOffsets[faceRingOffsetsOffset + firstRing], isKept);`),...new a({id:`${i}-keep-scan`,input:W,output:q,mode:`inclusive`}).getCommandNodes(e),...new a({id:`${i}-ring-scan`,input:G,output:J,mode:`inclusive`}).getCommandNodes(e),...new a({id:`${i}-vertex-scan`,input:K,output:Y,mode:`inclusive`}).getCommandNodes(e),B(`kept-ids`,[R(`keep`,W),R(`keepScan`,q),z(`keptIds`,X)],D,`if (keep[keepOffset + index] != 0u) { keptIds[keptIdsOffset + keepScan[keepScanOffset + index] - 1u] = index; }`),B(`polygon-layout`,[R(`keepScan`,q),R(`ringScan`,J),R(`ringCounts`,G),R(`keptIds`,X),R(`faceSourceIds`,P.sourceIds),z(`featureOffsets`,T.polygons.featureOffsets),z(`polygonOffsets`,T.polygons.polygonOffsets),z(`sourceIds`,T.polygons.sourceIds)],D+1,`let kept = keepScan[keepScanOffset + ${V}u];
  featureOffsets[featureOffsetsOffset + index] = min(index, kept);
  var ringStart = ringScan[ringScanOffset + ${V}u];
  if (index < kept) {
    let face = keptIds[keptIdsOffset + index];
    ringStart = ringScan[ringScanOffset + face] - ringCounts[ringCountsOffset + face];
  }
  polygonOffsets[polygonOffsetsOffset + index] = ringStart;
  if (index < ${D}u) {
    var group = ${I};
    if (index < kept) { group = faceSourceIds[faceSourceIdsOffset + keptIds[keptIdsOffset + index]]; }
    sourceIds[sourceIdsOffset + index] = group;
  }`),B(`vertex-starts`,[R(`keepScan`,q),R(`vertexScan`,Y),R(`vertexCounts`,K),R(`keptIds`,X),z(`keptVertexStarts`,Z)],D+1,`let kept = keepScan[keepScanOffset + ${V}u];
  var start = vertexScan[vertexScanOffset + ${V}u];
  if (index < kept) {
    let face = keptIds[keptIdsOffset + index];
    start = vertexScan[vertexScanOffset + face] - vertexCounts[vertexCountsOffset + face];
  }
  keptVertexStarts[keptVertexStartsOffset + index] = start;`),B(`ring-offsets`,[R(`keepScan`,q),R(`keptIds`,X),R(`polygonOffsets`,T.polygons.polygonOffsets),R(`keptVertexStarts`,Z),R(`facePolygonOffsets`,P.polygonOffsets),R(`faceRingOffsets`,P.ringOffsets),z(`ringOffsets`,T.polygons.ringOffsets)],D+1,`let kept = keepScan[keepScanOffset + ${V}u];
  if (index >= polygonOffsets[polygonOffsetsOffset + ${D}u]) {
    ringOffsets[ringOffsetsOffset + index] = keptVertexStarts[keptVertexStartsOffset + ${D}u];
    return;
  }
  var low = 0u;
  var high = kept;
  while (low + 1u < high) {
    let middle = low + (high - low) / 2u;
    if (polygonOffsets[polygonOffsetsOffset + middle] <= index) { low = middle; } else { high = middle; }
  }
  let firstRing = facePolygonOffsets[facePolygonOffsetsOffset + keptIds[keptIdsOffset + low]];
  let sourceRing = firstRing + (index - polygonOffsets[polygonOffsetsOffset + low]);
  ringOffsets[ringOffsetsOffset + index] = keptVertexStarts[keptVertexStartsOffset + low] + faceRingOffsets[faceRingOffsetsOffset + sourceRing] - faceRingOffsets[faceRingOffsetsOffset + firstRing];`),B(`gather-vertices`,[R(`keepScan`,q),R(`keptIds`,X),R(`keptVertexStarts`,Z),R(`facePolygonOffsets`,P.polygonOffsets),R(`faceRingOffsets`,P.ringOffsets),R(`facePositions`,P.positions,`f32`),z(`positions`,T.polygons.positions,`f32`)],O,`if (index >= keptVertexStarts[keptVertexStartsOffset + ${D}u]) { return; }
  var low = 0u;
  var high = keepScan[keepScanOffset + ${V}u];
  while (low + 1u < high) {
    let middle = low + (high - low) / 2u;
    if (keptVertexStarts[keptVertexStartsOffset + middle] <= index) { low = middle; } else { high = middle; }
  }
  let firstRing = facePolygonOffsets[facePolygonOffsetsOffset + keptIds[keptIdsOffset + low]];
  let source = faceRingOffsets[faceRingOffsetsOffset + firstRing] + (index - keptVertexStarts[keptVertexStartsOffset + low]);
  positions[positionsOffset + 2u * index] = facePositions[facePositionsOffset + 2u * source];
  positions[positionsOffset + 2u * index + 1u] = facePositions[facePositionsOffset + 2u * source + 1u];`),B(`publish-count`,[R(`keepScan`,q),z(`count`,T.status.count)],1,`count[countOffset] = keepScan[keepScanOffset + ${V}u];`)),u.sourceIds&&w.push(B(`publish-source-ids`,[R(`keepScan`,q),R(`ringFeatureRows`,S),R(`ringSourceIds`,_),z(`sourceIds`,T.polygons.sourceIds)],D,`if (index < keepScan[keepScanOffset + ${V}u]) {
  let feature = sourceIds[sourceIdsOffset + index];
  var low = 0u;
  var high = ${m}u;
  while (low < high) {
    let middle = low + (high - low) / 2u;
    if (ringFeatureRows[ringFeatureRowsOffset + middle] < feature) { low = middle + 1u; }
    else { high = middle; }
  }
  sourceIds[sourceIdsOffset + index] = ringSourceIds[ringSourceIdsOffset + low];
}`)),w}export{M as n,j as t};