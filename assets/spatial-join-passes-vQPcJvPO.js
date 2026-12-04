import{d as e,f as t,g as n,h as r,m as i}from"./construction-snapshot-DoJVhTks.js";import{o as a,r as o}from"./analysis-validation-error-CvcPbFHS.js";import{i as s,t as c}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{t as l}from"./gpu-bvh-Wy3tTKzy.js";import{t as u}from"./gpu-sort-DJW-ayr2.js";import{s as d}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as p}from"./spatial-join-output-validation-DJzepHoD.js";import{rt as m}from"./dist-DkmyNt-b.js";import{r as h}from"./scan-total-B7xJNn_n.js";import{t as g}from"./scaled-quotient-wgsl-UDyhQag6.js";import{t as _}from"./graph-chunk-groups-Dy8Uitqd.js";import{C as v,_ as y,g as b,u as x,v as S}from"./gpu-contributor-utils-OuVhDNj4.js";import{_ as ee,g as C,p as w}from"./wgsl-common-BKrfDSni.js";var T=4294967295,E=64,D=4096;function O(e,t,n,r,i,a=0,o=1,s=1){let c=Math.min(Math.floor((Math.min(e.limits.maxStorageBufferBindingSize,e.limits.maxBufferSize)-a)/i),Math.floor((T-Math.ceil(a/4))/(i/4)),Math.floor(T/s));r!==void 0&&y(t,`candidateTileCapacity`,r,1,Math.min(n,c));let l=r??Math.min(n,c);y(t,`candidateTileCapacity (device binding/buffer limit)`,l,1,n);let u=Math.ceil(n/l),d=D+u*(E+o*4);return S(t,d),{capacity:l,pageCount:u,estimatedCommandNodeCount:d}}var k=65535;function A(e,t){return{updateNode:_(e,{id:`${t.id}-query-range`,operation:`SpatialJoinCandidatePages`,invocationCount:1,parameterValues:[t.firstSlot,t.length,t.queryFirst,t.queryLength,t.queryCount,t.metadataRow,Math.min(e.device.limits.maxComputeWorkgroupsPerDimension,k),t.candidateCapacity],bindings:[{name:`offsets`,view:t.offsets,type:`u32`,access:`read_write`},{name:`total`,view:t.total,type:`u32`,access:`read`}],body:`let pageFirst = getChunkParameter(36u);
  let retained = min(total[totalOffset], getChunkParameter(43u));
  let pageEnd = min(retained, pageFirst + getChunkParameter(37u));
  let chunkFirst = getChunkParameter(38u);
  let chunkEnd = chunkFirst + getChunkParameter(39u);
  let rows = getChunkParameter(40u);
  var lower = chunkFirst;
  var upper = chunkEnd;
  loop {
    if (lower >= upper) { break; }
    let middle = lower + (upper - lower) / 2u;
    var end = retained;
    if (middle + 1u < rows) { end = min(retained, offsets[offsetsOffset + middle + 1u]); }
    if (end <= pageFirst) { lower = middle + 1u; } else { upper = middle; }
  }
  let first = lower;
  upper = chunkEnd;
  loop {
    if (lower >= upper) { break; }
    let middle = lower + (upper - lower) / 2u;
    if (offsets[offsetsOffset + middle] < pageEnd) { lower = middle + 1u; } else { upper = middle; }
  }
  let count = select(0u, lower - first, pageFirst < pageEnd);
  let metadata = offsetsOffset + getChunkParameter(41u);
  offsets[metadata] = first;
  offsets[metadata + 1u] = count;
  let groups = count / 256u + select(0u, 1u, count % 256u != 0u);
  let maximum = getChunkParameter(42u);
  var x = min(groups, maximum);
  var y = 1u;
  var z = 1u;
  if (groups > maximum) { y = min((groups + maximum - 1u) / maximum, maximum); }
  if (groups > maximum * maximum) { z = (groups + maximum * maximum - 1u) / (maximum * maximum); }
  offsets[metadata + 2u] = x;
  offsets[metadata + 3u] = y;
  offsets[metadata + 4u] = z;`}),condition:{id:`${t.id}-query-range`,source:`gpu`,mode:`indirect`,buffer:t.offsets.buffer,byteOffset:t.offsets.byteOffset+(t.metadataRow+2)*4}}}var j=`
const FLOAT32_MAXIMUM: f32 = 3.402823466e+38;
const NO_FEATURE: u32 = 0xffffffffu;
${w}`;function M(e,t,n,r){if(!r)return;let i=x(n).map(e=>e.length),a=x(r).map(e=>e.length);if(i.length!==a.length||i.some((e,t)=>e!==a[t]))throw Error(`${e} ${t} must match the chunk topology of points`)}function N(e,n,r,i){let a=e=>e.flatMap(e=>e?x(e):[]),o=a(n),s=a(r),c=Object.fromEntries(r.map((e,t)=>[`outputs[${t}]`,e]));i?p(e,c,i):f(e,c);for(let n of s)if(o.some(e=>t(e,n)))throw Error(`${e} outputs must not overlap inputs or each other`)}function P(e){return(2*e-1)*24+e*4+8}function F(t,n,r,i,a,o,s){let c=2*a-1,u=new l({id:`${n}-bvh`,minima:r,maxima:i,sourceIds:o,leafCapacity:a,nodeMinima:s?.nodeMinima??e(t,`${n}-bvh-node-minima`,`float32x2`,c),nodeMaxima:s?.nodeMaxima??e(t,`${n}-bvh-node-maxima`,`float32x2`,c),nodeChildren:s?.nodeChildren??e(t,`${n}-bvh-node-children`,`uint32x2`,c),leafIds:s?.leafIds??e(t,`${n}-bvh-leaf-ids`,`uint32`,a),count:s?.count??e(t,`${n}-bvh-count`,`uint32`,1),overflow:s?.overflow??e(t,`${n}-bvh-overflow`,`uint32`,1)});return{bvh:u,nodes:u.getCommandNodes(t)}}var I=`${g}
fn quantizeAxis(value: f32, minimum: f32, maximum: f32) -> u32 {
  let extent = maximum - minimum;
  if (!(extent > 0.0) || !isFiniteValue(extent)) { return 0u; }
  let offset = clamp(value, minimum, maximum) - minimum;
  let normalized = clamp(getScaledQuotient(offset, extent, 1.0, 0), 0.0, 1.0);
  return min(u32(normalized * 65535.0 + 0.5), 65535u);
}`,L=`fn getHilbertIndex(cellX: u32, cellY: u32) -> u32 {
  var x = cellX;
  var y = cellY;
  var key = 0u;
  for (var s = 32768u; s > 0u; s = s >> 1u) {
    let rx = select(0u, 1u, (x & s) != 0u);
    let ry = select(0u, 1u, (y & s) != 0u);
    key += s * s * ((3u * rx) ^ ry);
    if (ry == 0u) {
      if (rx == 1u) {
        x = 65535u - x;
        y = 65535u - y;
      }
      let swap = x;
      x = y;
      y = swap;
    }
  }
  return key;
}`;function R(e){return e>=256}var z=256,B=`hilbert`;function V(t,n,r,i,a,o,s,c,l=B){let f=i.length;if(!s||f<2)return F(t,n,i,a,o,void 0,c);let p=e(t,`${n}-sort-scene-bounds`,`float32`,4),m=e(t,`${n}-sort-keys`,`uint32`,f),h=e(t,`${n}-sort-rows`,`uint32`,f),g=e(t,`${n}-sort-sorted-keys`,`uint32`,f),_=e(t,`${n}-sort-sorted-rows`,`uint32`,f),v=e(t,`${n}-sort-sorted-minima`,`float32x2`,f),y=e(t,`${n}-sort-sorted-maxima`,`float32x2`,f),b=[],x=[{name:`featureMinima`,view:i,type:`f32`,access:`read`},{name:`featureMaxima`,view:a,type:`f32`,access:`read`}],S=`${j}
const FEATURE_COUNT: u32 = ${f}u;
fn readFeatureCenter(row: u32) -> vec4f {
  // Returns (center.x, center.y, valid, 0). Halving before the sum avoids overflow near FLT_MAX.
  let minimum = vec2f(featureMinima[featureMinimaOffset + row * 2u], featureMinima[featureMinimaOffset + row * 2u + 1u]);
  let maximum = vec2f(featureMaxima[featureMaximaOffset + row * 2u], featureMaxima[featureMaximaOffset + row * 2u + 1u]);
  let valid = isFiniteValue(minimum.x) && isFiniteValue(minimum.y) &&
    isFiniteValue(maximum.x) && isFiniteValue(maximum.y) &&
    minimum.x <= maximum.x && minimum.y <= maximum.y;
  let center = minimum * 0.5 + maximum * 0.5;
  return vec4f(center, select(0.0, 1.0, valid), 0.0);
}`,C=Math.ceil(f/z),w=e(t,`${n}-sort-tile-bounds`,`float32`,C*4);b.push(d(t,{id:`${n}-sort-tile-bounds`,operation:r,variant:`sort-tile-bounds`,bindings:[...x,{name:`tileBounds`,view:w,type:`f32`,access:`read_write`}],invocationCount:C,declarations:S,body:`let firstRow = index * ${z}u;
  let endRow = min(firstRow + ${z}u, FEATURE_COUNT);
  var localMinimum = vec2f(FLOAT32_MAXIMUM);
  var localMaximum = vec2f(-FLOAT32_MAXIMUM);
  for (var row = firstRow; row < endRow; row++) {
    let center = readFeatureCenter(row);
    if (center.z > 0.5) {
      localMinimum = min(localMinimum, center.xy);
      localMaximum = max(localMaximum, center.xy);
    }
  }
  let base = tileBoundsOffset + index * 4u;
  tileBounds[base] = localMinimum.x;
  tileBounds[base + 1u] = localMinimum.y;
  tileBounds[base + 2u] = localMaximum.x;
  tileBounds[base + 3u] = localMaximum.y;`})),b.push(d(t,{id:`${n}-sort-scene-bounds`,operation:r,variant:`sort-scene-bounds`,bindings:[{name:`tileBounds`,view:w,type:`f32`,access:`read`},{name:`sceneBounds`,view:p,type:`f32`,access:`read_write`}],invocationCount:256,guardIndex:!1,declarations:`const TILE_COUNT: u32 = ${C}u;
const FLOAT32_MAXIMUM: f32 = 3.4028234e38;
var<workgroup> sharedMinima: array<vec2f, 256>;
var<workgroup> sharedMaxima: array<vec2f, 256>;`,body:`// Exactly one workgroup is dispatched, so index == localInvocationIndex.
  var localMinimum = vec2f(FLOAT32_MAXIMUM);
  var localMaximum = vec2f(-FLOAT32_MAXIMUM);
  for (var tile = localInvocationIndex; tile < TILE_COUNT; tile += 256u) {
    let base = tileBoundsOffset + tile * 4u;
    localMinimum = min(localMinimum, vec2f(tileBounds[base], tileBounds[base + 1u]));
    localMaximum = max(localMaximum, vec2f(tileBounds[base + 2u], tileBounds[base + 3u]));
  }
  sharedMinima[localInvocationIndex] = localMinimum;
  sharedMaxima[localInvocationIndex] = localMaximum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride >> 1u) {
    if (localInvocationIndex < stride) {
      sharedMinima[localInvocationIndex] = min(sharedMinima[localInvocationIndex], sharedMinima[localInvocationIndex + stride]);
      sharedMaxima[localInvocationIndex] = max(sharedMaxima[localInvocationIndex], sharedMaxima[localInvocationIndex + stride]);
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    let minimum = sharedMinima[0];
    let maximum = sharedMaxima[0];
    let hasValid = minimum.x <= maximum.x && minimum.y <= maximum.y;
    sceneBounds[sceneBoundsOffset] = select(0.0, minimum.x, hasValid);
    sceneBounds[sceneBoundsOffset + 1u] = select(0.0, minimum.y, hasValid);
    sceneBounds[sceneBoundsOffset + 2u] = select(0.0, maximum.x, hasValid);
    sceneBounds[sceneBoundsOffset + 3u] = select(0.0, maximum.y, hasValid);
  }`})),b.push(d(t,{id:`${n}-sort-keys`,operation:r,variant:l===`hilbert`?`sort-keys-hilbert`:`sort-keys`,bindings:[...x,{name:`sceneBounds`,view:p,type:`f32`,access:`read`},{name:`sortKeys`,view:m,type:`u32`,access:`read_write`},{name:`sortRows`,view:h,type:`u32`,access:`read_write`}],invocationCount:f,declarations:`${S}
${ee}
${I}
${L}`,body:`sortRows[sortRowsOffset + index] = index;
  let center = readFeatureCenter(index);
  var key = 0xffffffffu;
  if (center.z > 0.5) {
    let quantizedX = quantizeAxis(center.x, sceneBounds[sceneBoundsOffset], sceneBounds[sceneBoundsOffset + 2u]);
    let quantizedY = quantizeAxis(center.y, sceneBounds[sceneBoundsOffset + 1u], sceneBounds[sceneBoundsOffset + 3u]);
    key = ${l===`hilbert`?`getHilbertIndex(quantizedX, quantizedY)`:`spreadBits(quantizedX) | (spreadBits(quantizedY) << 1u)`};
  }
  sortKeys[sortKeysOffset + index] = key;`})),b.push(...new u({id:`${n}-sort-order`,keys:m,values:h,outputKeys:g,outputValues:_,algorithm:`radix`}).getCommandNodes(t)),b.push(d(t,{id:`${n}-sort-gather`,operation:r,variant:`sort-gather`,bindings:[...x,{name:`sortedRows`,view:_,type:`u32`,access:`read`},{name:`sortedMinima`,view:v,type:`f32`,access:`read_write`},{name:`sortedMaxima`,view:y,type:`f32`,access:`read_write`}],invocationCount:f,declarations:`const FEATURE_COUNT: u32 = ${f}u;`,body:`let row = min(sortedRows[sortedRowsOffset + index], FEATURE_COUNT - 1u);
  sortedMinima[sortedMinimaOffset + index * 2u] = featureMinima[featureMinimaOffset + row * 2u];
  sortedMinima[sortedMinimaOffset + index * 2u + 1u] = featureMinima[featureMinimaOffset + row * 2u + 1u];
  sortedMaxima[sortedMaximaOffset + index * 2u] = featureMaxima[featureMaximaOffset + row * 2u];
  sortedMaxima[sortedMaximaOffset + index * 2u + 1u] = featureMaxima[featureMaximaOffset + row * 2u + 1u];`}));let{bvh:T,nodes:E}=F(t,n,v,y,o,_,c);return b.push(...E),{bvh:T,nodes:b}}function H(e,t){return e>=4096&&t>=256}function U(t,n){let{id:r,operation:i,points:a,bvh:o}=n,s=a.length,c=e(t,`${r}-keys`,`uint32`,s),l=e(t,`${r}-rows`,`uint32`,s),d=e(t,`${r}-sorted-keys`,`uint32`,s),f=e(t,`${r}-order`,`uint32`,s),p=[$(t,{id:`${r}-keys`,operation:i,variant:`query-keys-hilbert`,bindings:[{name:`points`,view:a,type:`f32`,access:`read`},{name:`nodeMinima`,view:o.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:o.nodeMaxima,type:`f32`,access:`read`},{name:`sortKeys`,view:c,type:`u32`,access:`read_write`},{name:`sortRows`,view:l,type:`u32`,access:`read_write`}],invocationCount:s,firstRow:0,sourceRowCount:a.length,declarations:`${j}
${I}
${L}`,body:`sortRows[sortRowsOffset + index] = index;
  let point = vec2f(points[pointsOffset + index * 2u], points[pointsOffset + index * 2u + 1u]);
  var key = 0xffffffffu;
  if (isFiniteValue(point.x) && isFiniteValue(point.y)) {
    let quantizedX = quantizeAxis(point.x, nodeMinima[nodeMinimaOffset], nodeMaxima[nodeMaximaOffset]);
    let quantizedY = quantizeAxis(point.y, nodeMinima[nodeMinimaOffset + 1u], nodeMaxima[nodeMaximaOffset + 1u]);
    key = getHilbertIndex(quantizedX, quantizedY);
  }
  sortKeys[sortKeysOffset + index] = key;`})];return p.push(...new u({id:`${r}-sort`,keys:c,values:l,outputKeys:d,outputValues:f,algorithm:`radix`}).getCommandNodes(t)),{nodes:p,order:f}}function W(e){return 4*Math.max(1,Math.ceil((32-Math.clz32(e))/4))}function G(t,n){let{id:r,operation:i,points:a,bvh:o}=n,s=e(t,`${r}-keys`,`uint32`,a.length),c=e(t,`${r}-rows`,`uint32`,a.length),l=e(t,`${r}-sorted-keys`,`uint32`,a.length),d=e(t,`${r}-spatial-rows`,`uint32`,a.length),f=e(t,`${r}-row-bases`,`uint32`,a.length),p=e(t,`${r}-chunk-keys`,`uint32`,a.length),m=e(t,`${r}-sorted-chunk-keys`,`uint32`,a.length),h=e(t,`${r}-order`,`uint32`,a.length),g=[],_=0,v=0;for(let[e,n]of x(a).entries())n.length>0&&(v=_,g.push($(t,{id:`${r}-keys-${e}`,operation:i,invocationCount:n.length,firstRow:_,bindings:[{name:`points`,view:n,type:`f32`,access:`read`},{name:`nodeMinima`,view:o.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:o.nodeMaxima,type:`f32`,access:`read`},{name:`keys`,view:s,type:`u32`,access:`read_write`},{name:`rows`,view:c,type:`u32`,access:`read_write`},{name:`rowBases`,view:f,type:`u32`,access:`read_write`}],declarations:`${j}\n${I}\n${L}`,body:`let row = CHUNK_FIRST_ROW + index;
  rows[rowsOffset + row] = row;
  rowBases[rowBasesOffset + row] = CHUNK_FIRST_ROW;
  var key = 0u;
  if (SOURCE_ROW_COUNT > 1u) {
    key = 0xffffffffu;
    let point = vec2f(points[pointsOffset + index * 2u], points[pointsOffset + index * 2u + 1u]);
    if (isFiniteValue(point.x) && isFiniteValue(point.y)) {
      key = getHilbertIndex(quantizeAxis(point.x, nodeMinima[nodeMinimaOffset], nodeMaxima[nodeMaximaOffset]),
        quantizeAxis(point.y, nodeMinima[nodeMinimaOffset + 1u], nodeMaxima[nodeMaximaOffset + 1u]));
    }
  }
  keys[keysOffset + row] = key;`}))),_+=n.length;return g.push(...new u({id:`${r}-spatial-sort`,keys:s,values:c,outputKeys:l,outputValues:d,algorithm:`radix`}).getCommandNodes(t)),g.push($(t,{id:`${r}-regroup-keys`,operation:i,invocationCount:a.length,firstRow:0,bindings:[{name:`spatialRows`,view:d,type:`u32`,access:`read`},{name:`rowBases`,view:f,type:`u32`,access:`read`},{name:`chunkKeys`,view:p,type:`u32`,access:`read_write`}],body:`chunkKeys[chunkKeysOffset + index] = rowBases[rowBasesOffset + spatialRows[spatialRowsOffset + index]];`})),g.push(...new u({id:`${r}-chunk-sort`,keys:p,keyBits:W(v),values:d,outputKeys:m,outputValues:h,algorithm:`radix`}).getCommandNodes(t)),{nodes:g,order:h}}function K(e,t){let{source:n}=t,r=[],i=j,a;return n.kind===`polygons`?(r.push({name:`polygonPositions`,view:n.positions,type:`f32`,access:`read`},{name:`featureOffsets`,view:n.featureOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:n.polygonOffsets,type:`u32`,access:`read`},{name:`ringOffsets`,view:n.ringOffsets,type:`u32`,access:`read`}),i+=`
const POLYGON_COUNT: u32 = ${n.polygonOffsets.length-1}u;
const RING_COUNT: u32 = ${n.ringOffsets.length-1}u;
const VERTEX_COUNT: u32 = ${n.positions.length}u;`,a=`var minimum = vec2f(FLOAT32_MAXIMUM);
  var maximum = vec2f(-FLOAT32_MAXIMUM);
  let polygonStart = featureOffsets[featureOffsetsOffset + index];
  let polygonEnd = featureOffsets[featureOffsetsOffset + index + 1u];
  if (polygonStart <= polygonEnd && polygonEnd <= POLYGON_COUNT) {
    let ringStart = polygonOffsets[polygonOffsetsOffset + polygonStart];
    let ringEnd = polygonOffsets[polygonOffsetsOffset + polygonEnd];
    if (ringStart <= ringEnd && ringEnd <= RING_COUNT) {
      let vertexStart = ringOffsets[ringOffsetsOffset + ringStart];
      let vertexEnd = min(ringOffsets[ringOffsetsOffset + ringEnd], VERTEX_COUNT);
      for (var vertex = vertexStart; vertex < vertexEnd; vertex++) {
        let position = vec2f(
          polygonPositions[polygonPositionsOffset + vertex * 2u],
          polygonPositions[polygonPositionsOffset + vertex * 2u + 1u]
        );
        if (isFiniteValue(position.x) && isFiniteValue(position.y)) {
          minimum = min(minimum, position);
          maximum = max(maximum, position);
        }
      }
    }
  }`):n.kind===`points`?(r.push({name:`positions`,view:n.positions,type:`f32`,access:`read`}),a=`var minimum = vec2f(FLOAT32_MAXIMUM);
  var maximum = vec2f(-FLOAT32_MAXIMUM);
  let position = vec2f(positions[positionsOffset + index * 2u], positions[positionsOffset + index * 2u + 1u]);
  if (isFiniteValue(position.x) && isFiniteValue(position.y)) {
    minimum = position;
    maximum = position;
  }`):(r.push({name:`starts`,view:n.starts,type:`f32`,access:`read`},{name:`ends`,view:n.ends,type:`f32`,access:`read`}),a=`var minimum = vec2f(FLOAT32_MAXIMUM);
  var maximum = vec2f(-FLOAT32_MAXIMUM);
  let start = vec2f(starts[startsOffset + index * 2u], starts[startsOffset + index * 2u + 1u]);
  let end = vec2f(ends[endsOffset + index * 2u], ends[endsOffset + index * 2u + 1u]);
  if (isFiniteValue(start.x) && isFiniteValue(start.y) && isFiniteValue(end.x) && isFiniteValue(end.y)) {
    minimum = min(start, end);
    maximum = max(start, end);
  }`),r.push({name:`featureMinima`,view:t.minima,type:`f32`,access:`read_write`},{name:`featureMaxima`,view:t.maxima,type:`f32`,access:`read_write`}),d(e,{id:t.id,operation:t.operation,variant:`bounds-${n.kind}`,bindings:r,invocationCount:t.featureCount,declarations:i,body:`${a}
  featureMinima[featureMinimaOffset + index * 2u] = minimum.x;
  featureMinima[featureMinimaOffset + index * 2u + 1u] = minimum.y;
  featureMaxima[featureMaximaOffset + index * 2u] = maximum.x;
  featureMaxima[featureMaximaOffset + index * 2u + 1u] = maximum.y;`})}function q(e,t){let{pairs:n,featureCounts:r,bestDistanceBits:i}=t,a=[{name:`state`,view:t.state,type:`atomic<u32>`,access:`read_write`},{name:`assignment`,view:t.assignment,type:`u32`,access:`read_write`}];n&&a.push({name:`pairPoints`,view:n.points,type:`f32`,access:`read_write`},{name:`pairGeometryOffsets`,view:n.geometryOffsets,type:`u32`,access:`read_write`}),i&&a.push({name:`bestDistanceBits`,view:i,type:`u32`,access:`read_write`}),r&&a.push({name:`featureCounts`,view:r,type:`u32`,access:`read_write`});let o=[4,t.pointCount,n?n.geometryOffsets.length:0,r?.length??0];return d(e,{id:t.id,operation:t.operation,variant:`clear`,bindings:a,invocationCount:Math.max(...o),declarations:j,body:`if (index < 4u) { atomicStore(&state[stateOffset + index], 0u); }
  if (index < ${t.pointCount}u) {
    assignment[assignmentOffset + index] = NO_FEATURE;
    ${i?`bestDistanceBits[bestDistanceBitsOffset + index] = 0xffffffffu;`:``}
  }
  ${n?`if (index < ${n.points.length}u) {
    // A runtime expression keeps the quiet-NaN bit pattern out of const evaluation.
    let quietNaN = bitcast<f32>(0x7fc00000u | (index & 0u));
    pairPoints[pairPointsOffset + index * 2u] = quietNaN;
    pairPoints[pairPointsOffset + index * 2u + 1u] = quietNaN;
  }
  if (index < ${n.geometryOffsets.length}u) {
    pairGeometryOffsets[pairGeometryOffsetsOffset + index] =
      select(0u, ${n.polygonCount}u, index == ${n.geometryOffsets.length-1}u);
  }`:``}
  ${r?`if (index < ${r.length}u) { featureCounts[featureCountsOffset + index] = 0u; }`:``}`})}function J(e,t,n){return b(t)?`${e}-${n}`:e}function Y(e,t){let n=[],r=`const CANDIDATE_CAPACITY: u32 = ${t.candidateCapacity}u;`,i=t.bvhOverflow?[{name:`bvhOverflow`,view:t.bvhOverflow,type:`u32`,access:`read`}]:[],a=t.bvhOverflow?`bvhOverflow[bvhOverflowOffset] != 0u`:`false`;return t.candidateTruncated&&n.push(d(e,{id:`${t.id}-candidate-truncated`,operation:t.operation,variant:t.bvhOverflow?`candidate-truncated-bvh`:`candidate-truncated`,bindings:[{name:`counts`,view:t.counts,type:`u32`,access:`read`},{name:`offsets`,view:t.offsets,type:`u32`,access:`read`},...i,{name:`candidateTruncated`,view:t.candidateTruncated,type:`u32`,access:`read_write`}],invocationCount:t.rowCount,declarations:r,body:`let count = counts[countsOffset + index];
  let offset = offsets[offsetsOffset + index];
  candidateTruncated[candidateTruncatedOffset + index] =
    select(0u, 1u, ${a} || (count > 0u && (offset >= CANDIDATE_CAPACITY || count > CANDIDATE_CAPACITY - offset)));`})),t.candidateOverflow&&n.push(d(e,{id:`${t.id}-candidate-overflow`,operation:t.operation,variant:t.bvhOverflow?`candidate-overflow-bvh`:`candidate-overflow`,bindings:[{name:`total`,view:t.total,type:`u32`,access:`read`},...i,{name:`candidateOverflow`,view:t.candidateOverflow,type:`u32`,access:`read_write`}],invocationCount:1,declarations:r,body:`candidateOverflow[candidateOverflowOffset] = select(0u, 1u, ${a} || total[totalOffset] > CANDIDATE_CAPACITY);`})),n}function X(e,t){let{candidateTruncated:n,candidateOverflow:r}=t;if(!n&&!r)return[];let i=[{name:`bvhOverflow`,view:t.bvhOverflow,type:`u32`,access:`read`}];return n&&i.push({name:`candidateTruncated`,view:n,type:`u32`,access:`read_write`}),r&&i.push({name:`candidateOverflow`,view:r,type:`u32`,access:`read_write`}),[d(e,{id:`${t.id}-leaf-overflow-status`,operation:t.operation,variant:`leaf-overflow-status-${n?`rows`:`none`}-${r?`flag`:`none`}`,bindings:i,invocationCount:Math.max(t.rowCount,1),declarations:`const ROW_COUNT: u32 = ${t.rowCount}u;`,body:`let leavesLost = select(0u, 1u, bvhOverflow[bvhOverflowOffset] != 0u);
  ${n?`if (index < ROW_COUNT) { candidateTruncated[candidateTruncatedOffset + index] = leavesLost; }`:``}
  ${r?`if (index == 0u) { candidateOverflow[candidateOverflowOffset] = leavesLost; }`:``}`})]}function te(t,n){let r=[],{bvh:i}=n,a=n.page?.counts??e(t,`${n.id}-point-counts`,`uint32`,n.points.length),o=n.page?.offsets??e(t,`${n.id}-point-offsets`,`uint32`,n.points.length),s=()=>Y(t,{id:n.id,operation:n.operation,counts:a,offsets:o,rowCount:n.points.length,candidateCapacity:n.candidateCapacity,total:n.state,candidateTruncated:n.candidateTruncated,candidateOverflow:n.candidateOverflow,bvhOverflow:n.bvhOverflow}),c=(e,t,r)=>[{name:`points`,view:e,type:`f32`,access:`read`},{name:`nodeMinima`,view:i.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:i.nodeMaxima,type:`f32`,access:`read`},{name:`leafIds`,view:i.leafIds,type:`u32`,access:`read`},...n.radius?[{name:`radius`,view:n.radius,type:`f32`,access:`read`}]:[],...r?[{name:`queryOrder`,view:r,type:`u32`,access:`read`}]:[],...t],l=()=>`${j}

const INTERNAL_NODE_COUNT: u32 = ${i.internalNodeCount}u;
const FEATURE_COUNT: u32 = ${n.featureCount}u;
const CANDIDATE_CAPACITY: u32 = ${n.candidateCapacity}u;
${C}`,u=n.radius?`let searchRadius = radius[radiusOffset];
  if (!(searchRadius >= 0.0) || searchRadius > FLOAT32_MAXIMUM) { return; }
  let queryMinimum = point - vec2f(searchRadius);
  let queryMaximum = point + vec2f(searchRadius);`:`let queryMinimum = point;
  let queryMaximum = point;`,d=(e,t,n,r,i=!1)=>`${i?`let metadata = pointOffsetsOffset + CANDIDATE_QUERY_METADATA_ROW;
  if (index >= pointOffsets[metadata + 1u]) { return; }
  let row = pointOffsets[metadata] + index;
  let localRow = row - CHUNK_FIRST_ROW;`:r?`let localRow = queryOrder[queryOrderOffset + index] - CHUNK_FIRST_ROW;
  let row = CHUNK_FIRST_ROW + localRow;`:`let row = CHUNK_FIRST_ROW + index;`}
  ${t}
  var found = 0u;
  let point = vec2f(points[pointsOffset + ${r||i?`localRow`:`index`} * 2u], points[pointsOffset + ${r||i?`localRow`:`index`} * 2u + 1u]);
  if (!isFiniteValue(point.x) || !isFiniteValue(point.y)) { return; }
  ${u}
  var node = 0u;
  loop {
    if (nodeOverlaps(node, queryMinimum, queryMaximum)) {
      if (node < INTERNAL_NODE_COUNT) {
        node = node * 2u + 1u;
        continue;
      }
      let featureRow = leafIds[leafIdsOffset + node - INTERNAL_NODE_COUNT];
      if (featureRow < FEATURE_COUNT) {
        ${e}
      }
    }
    // Climb while the node is a right child, then step to the right sibling.
    loop {
      if (node == 0u || (node & 1u) == 1u) { break; }
      node = (node - 1u) / 2u;
    }
    if (node == 0u) { break; }
    node = node + 1u;
  }
  ${n}`;if(n.points.length===0)return s();let f=n.page?.orders??new Map;if((!n.page||n.page.initialize)&&n.querySort&&x(n.points).some(e=>e.length>=2)){let e=G(t,{id:`${n.id}-order`,operation:n.operation,points:n.points,bvh:i});r.push(...e.nodes);let a=0;for(let[r,i]of x(n.points).entries())i.length>0&&f.set(r,t.createDataView(e.order.buffer,{format:`uint32`,length:i.length,byteOffset:a*Uint32Array.BYTES_PER_ELEMENT})),a+=i.length}let p=0;if(!n.page||n.page.initialize){for(let[e,i]of x(n.points).entries()){if(i.length>0){let o=f.get(e);r.push($(t,{id:J(n.id,n.points,e),operation:n.operation,variant:o?`probe-count-ordered`:`probe-count`,bindings:c(i,[{name:`pointCounts`,view:a,type:`u32`,access:`read_write`}],o),invocationCount:i.length,firstRow:p,declarations:l(),body:d(`found = found + 1u;`,`pointCounts[pointCountsOffset + row] = 0u;`,`pointCounts[pointCountsOffset + row] = found;`,!!o)}))}p+=i.length}r.push(...h(t,{id:`${n.id}-scan`,operation:n.operation,counts:a,offsets:o,rowCount:n.points.length,total:n.state}))}p=0;for(let[e,i]of x(n.points).entries()){if(i.length>0){let a=n.radius?void 0:f.get(e),s=n.page?.metadataRow===void 0?void 0:n.page.metadataRow+e*5,u=s===void 0||!n.page||a?void 0:A(t,{id:`${J(n.id,n.points,e)}-write`,offsets:o,total:n.state,firstSlot:n.page.firstSlot,length:n.page.length,candidateCapacity:n.candidateCapacity,queryFirst:p,queryLength:i.length,queryCount:n.points.length,metadataRow:s});u&&r.push(u.updateNode),r.push($(t,{id:`${J(n.id,n.points,e)}-write`,operation:n.operation,variant:a?`probe-write-ordered`:`probe-write`,bindings:c(i,[{name:`pointOffsets`,view:o,type:`u32`,access:`read`},{name:`candidatePairs`,view:n.candidatePairs,type:`u32`,access:`read_write`},...n.packedCandidates?[]:[{name:`candidatePoints`,view:n.candidatePoints,type:`f32`,access:`read_write`}]],a),invocationCount:i.length,firstRow:p,condition:u?.condition,candidateQueryMetadataRow:s,candidatePageFirstSlot:n.page?.firstSlot??0,candidatePageLength:n.page?.length??n.candidateCapacity,declarations:l(),body:d(n.packedCandidates?`if (found >= skipped) {
        let slot = slotStart + found - skipped;
        candidatePairs[candidatePairsOffset + slot * 4u] = row;
        candidatePairs[candidatePairsOffset + slot * 4u + 1u] = featureRow;
        candidatePairs[candidatePairsOffset + slot * 4u + 2u] = bitcast<u32>(point.x);
        candidatePairs[candidatePairsOffset + slot * 4u + 3u] = bitcast<u32>(point.y);
        if (slot + 1u >= slotEnd) { break; }
        }
        found = found + 1u;`:`if (found >= skipped) {
        let slot = slotStart + found - skipped;
        candidatePairs[candidatePairsOffset + slot * 2u] = row;
        candidatePairs[candidatePairsOffset + slot * 2u + 1u] = featureRow;
        let pointRow = slot * ${n.pointRowScale}u + ${n.pointRowOffset}u;
        candidatePoints[candidatePointsOffset + pointRow * 2u] = point.x;
        candidatePoints[candidatePointsOffset + pointRow * 2u + 1u] = point.y;
        if (slot + 1u >= slotEnd) { break; }
        }
        found = found + 1u;`,`let globalStart = pointOffsets[pointOffsetsOffset + row];
  var globalEnd = CANDIDATE_CAPACITY;
  if (row + 1u < ${n.points.length}u) { globalEnd = min(pointOffsets[pointOffsetsOffset + row + 1u], CANDIDATE_CAPACITY); }
  let pageEnd = CANDIDATE_PAGE_FIRST_SLOT + CANDIDATE_PAGE_LENGTH;
  if (globalStart >= pageEnd || globalEnd <= CANDIDATE_PAGE_FIRST_SLOT) { return; }
  let skipped = max(globalStart, CANDIDATE_PAGE_FIRST_SLOT) - globalStart;
  let slotStart = max(globalStart, CANDIDATE_PAGE_FIRST_SLOT) - CANDIDATE_PAGE_FIRST_SLOT;
  let slotEnd = min(globalEnd, pageEnd) - CANDIDATE_PAGE_FIRST_SLOT;
  if (slotStart >= slotEnd) { return; }`,``,!!a,!!u)}))}p+=i.length}return(!n.page||n.page.initialize)&&r.push(...s()),r}function ne(e,t){let{matches:n}=t,r=[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`bvhOverflow`,view:t.bvhOverflow,type:`u32`,access:`read`},{name:`overflow`,view:t.overflow,type:`u32`,access:`read_write`}];t.candidateCount&&r.push({name:`candidateCount`,view:t.candidateCount,type:`u32`,access:`read_write`}),t.uncertainCount&&r.push({name:`uncertainCount`,view:t.uncertainCount,type:`u32`,access:`read_write`}),n&&(r.push({name:`matchCount`,view:n.status.count,type:`u32`,access:`read_write`},{name:`matchOverflow`,view:n.status.overflow,type:`u32`,access:`read_write`}),n.status.requiredCount&&r.push({name:`matchTotalCount`,view:n.status.requiredCount,type:`u32`,access:`read_write`}));let i=n?.ids.length??0,a=d(e,{id:t.id,operation:t.operation,variant:`finalize`,bindings:r,invocationCount:1,declarations:`const CANDIDATE_CAPACITY: u32 = ${t.candidateCapacity}u;
const MATCH_CAPACITY: u32 = ${i}u;`,body:`let candidateTotal = state[stateOffset];
  let matchTotal = state[stateOffset + 2u];
  let overflowed = bvhOverflow[bvhOverflowOffset] != 0u || candidateTotal > CANDIDATE_CAPACITY${n?` || matchTotal > MATCH_CAPACITY`:``};
  let overflowValue = select(0u, 1u, overflowed);
  overflow[overflowOffset] = overflowValue;
  ${t.candidateCount?`candidateCount[candidateCountOffset] = candidateTotal;`:``}
  ${t.uncertainCount?`uncertainCount[uncertainCountOffset] = state[stateOffset + 1u];`:``}
  ${n?`matchCount[matchCountOffset] = min(matchTotal, MATCH_CAPACITY);
  matchOverflow[matchOverflowOffset] = select(0u, 1u, matchTotal > MATCH_CAPACITY);
  ${n.status.requiredCount?`matchTotalCount[matchTotalCountOffset] = matchTotal;`:``}`:``}`}),o=n?.status.candidateOverflow;return o?[a,d(e,{id:`${t.id}-compact-candidate`,operation:t.operation,variant:`compact-candidate`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`bvhOverflow`,view:t.bvhOverflow,type:`u32`,access:`read`},{name:`matchCandidateOverflow`,view:o,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const CANDIDATE_CAPACITY: u32 = ${t.candidateCapacity}u;`,body:`matchCandidateOverflow[matchCandidateOverflowOffset] = select(0u, 1u,
      bvhOverflow[bvhOverflowOffset] != 0u || state[stateOffset] > CANDIDATE_CAPACITY);`})]:[a]}function re(e,t,n){return e*t>=4e6&&e>=8*Math.max(n,1)}function Z(e,t){return Math.max(Math.ceil(e/32),1)+2*t}function ie(t,n){let{id:r,operation:i,polygons:a}=n,o=a.positions.length,s=a.featureOffsets.length-1,c=Math.max(Math.ceil(o/32),1),l=n.layout??e(t,`${r}-edge-layout`,`uint32`,Z(o,s)),u=a.ringOffsets.length-1;return{nodes:[d(t,{id:`${r}-edge-layout-bits`,operation:i,variant:`edge-layout-bits`,bindings:[{name:`ringOffsets`,view:a.ringOffsets,type:`u32`,access:`read`},{name:`edgeLayout`,view:l,type:`u32`,access:`read_write`}],invocationCount:c,declarations:`const VERTEX_COUNT: u32 = ${o}u;
const RING_COUNT: u32 = ${u}u;`,body:`let first = index * 32u;
  let last = min(first + 32u, VERTEX_COUNT);
  var bits = 0u;
  if (RING_COUNT > 0u) {
    // Ring that contains \`first\`: the last ring that starts at or before it.
    var low = 0u;
    var high = RING_COUNT;
    while (low + 1u < high) {
      let middle = (low + high) / 2u;
      if (ringOffsets[ringOffsetsOffset + middle] <= first) { low = middle; } else { high = middle; }
    }
    var ring = low;
    var ringBegin = ringOffsets[ringOffsetsOffset + ring];
    var ringEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
    for (var vertex = first; vertex < last; vertex++) {
      loop {
        if (vertex < ringEnd || ring + 1u >= RING_COUNT) { break; }
        ring = ring + 1u;
        ringBegin = ringOffsets[ringOffsetsOffset + ring];
        ringEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
      }
      let usable = vertex >= ringBegin && vertex < ringEnd && ringEnd >= ringBegin + 3u && ringEnd <= VERTEX_COUNT;
      bits = bits | select(0u, 1u << (vertex - first), usable);
    }
  }
  edgeLayout[edgeLayoutOffset + index] = bits;`}),d(t,{id:`${r}-edge-layout-features`,operation:i,variant:`edge-layout-features`,bindings:[{name:`featureOffsets`,view:a.featureOffsets,type:`u32`,access:`read`},{name:`polygonOffsets`,view:a.polygonOffsets,type:`u32`,access:`read`},{name:`ringOffsets`,view:a.ringOffsets,type:`u32`,access:`read`},{name:`edgeLayout`,view:l,type:`u32`,access:`read_write`}],invocationCount:Math.max(s,1),declarations:`const FEATURE_COUNT: u32 = ${s}u;
const POLYGON_COUNT: u32 = ${a.polygonOffsets.length-1}u;
const RING_COUNT: u32 = ${u}u;
const VERTEX_COUNT: u32 = ${o}u;
const FEATURE_BASE: u32 = ${c}u;`,body:`if (index >= FEATURE_COUNT) { return; }
  let partStart = featureOffsets[featureOffsetsOffset + index];
  let partEnd = featureOffsets[featureOffsetsOffset + index + 1u];
  var wellFormed = partStart <= partEnd && partEnd <= POLYGON_COUNT;
  if (wellFormed) {
    for (var part = partStart; part < partEnd && wellFormed; part++) {
      let ringStart = polygonOffsets[polygonOffsetsOffset + part];
      let ringEnd = polygonOffsets[polygonOffsetsOffset + part + 1u];
      if (ringStart > ringEnd || ringEnd > RING_COUNT) { wellFormed = false; }
      for (var ring = ringStart; ring < ringEnd && wellFormed; ring++) {
        let vertexStart = ringOffsets[ringOffsetsOffset + ring];
        let vertexEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
        if (vertexEnd < vertexStart || vertexEnd > VERTEX_COUNT) { wellFormed = false; }
      }
    }
  }
  edgeLayout[edgeLayoutOffset + FEATURE_BASE + index * 2u] = select(0xffffffffu, partStart, wellFormed);
  edgeLayout[edgeLayoutOffset + FEATURE_BASE + index * 2u + 1u] = partEnd;`})],layout:l}}var Q=256,ae=8,oe=16;function $(e,t){o(t.id,t.bindings.length<=Math.min(ae,e.device.limits.maxStorageBuffersPerShaderStage),`bindings must fit the device storage binding limit and eight runtime offset slots`);for(let n of t.bindings)v(e.device,t.id,n.name,r(n.view).size,`reduce the bound view length`);let l=new Uint32Array(oe);l[0]=t.firstRow,l[1]=t.invocationCount,l[10]=t.sourceRowCount??t.invocationCount,l[11]=t.candidatePageFirstSlot??0,l[12]=t.candidatePageLength??0,l[13]=t.candidateQueryMetadataRow??0;let u=t.declarations??``,d=t.body,f=e=>`chunkSettings[${Math.floor(e/4)}][${e%4}]`;for(let[e,r]of t.bindings.entries()){l[e+2]=n(r.view);let t=RegExp(`\\b${r.name}Offset\\b`,`g`);u=u.replace(t,f(e+2)),d=d.replace(t,f(e+2))}d=d.replace(/\bCHUNK_FIRST_ROW\b/g,f(0)).replace(/\bSOURCE_ROW_COUNT\b/g,f(10)).replace(/\bCANDIDATE_PAGE_FIRST_SLOT\b/g,f(11)).replace(/\bCANDIDATE_PAGE_LENGTH\b/g,f(12)).replace(/\bCANDIDATE_QUERY_METADATA_ROW\b/g,f(13));let p=`${t.bindings.map((e,t)=>`@group(0) @binding(${t}) var<storage, ${e.access}> ${e.name}: array<${e.type}>;`).join(`
`)}
@group(0) @binding(${t.bindings.length}) var<uniform> chunkSettings: array<vec4<u32>, 4>;
${u}
@compute @workgroup_size(${Q})
fn main(@builtin(local_invocation_index) localInvocationIndex: u32,
        @builtin(workgroup_id) workgroupId: vec3<u32>,
        @builtin(num_workgroups) workgroupCounts: vec3<u32>) {
  ${t.bindings.map(e=>`_ = &${e.name};`).join(`
`)}
  let index = ((workgroupId.z * workgroupCounts.y + workgroupId.y) * workgroupCounts.x + workgroupId.x) * ${Q}u + localInvocationIndex;
  if (index >= chunkSettings[0][1]) { return; }
  ${d}
}`,h=c(t.operation,Math.max(1,t.invocationCount),Q,e.device.limits.maxComputeWorkgroupsPerDimension);return a({id:t.id,condition:t.condition,resources:t.bindings.map(e=>({buffer:e.view,usage:e.access===`read`?`storage-read`:`storage-read-write`})),workload:{operation:t.operation,...t.variant?{variant:t.variant}:{},maximumInvocationCount:t.invocationCount},compile:({device:e})=>{let n=e.createBuffer({id:`${t.id}-settings`,data:l,usage:m.UNIFORM|m.COPY_DST}),r=new s(e,{id:t.id,source:p,shaderLayout:{bindings:[...t.bindings.map((e,t)=>({name:e.name,type:e.access===`read`?`read-only-storage`:`storage`,group:0,location:t})),{name:`chunkSettings`,type:`uniform`,group:0,location:t.bindings.length}]}});return{encode:({computePass:e,getBuffer:a})=>{let o={chunkSettings:n};for(let e of t.bindings)o[e.name]=i(e.view,a);r.dispatch(e,{bindings:o,x:h.x,y:h.y,z:h.z})},destroy:()=>{r.destroy(),n.destroy()}}}})}export{M as C,O as E,N as S,A as T,ie as _,$ as a,te as b,Y as c,H as d,R as f,Z as g,X as h,K as i,J as l,U as m,I as n,q as o,F as p,j as r,ne as s,L as t,re as u,V as v,T as w,W as x,P as y};