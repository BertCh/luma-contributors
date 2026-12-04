import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{a as i,i as a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as o,D as s,P as c,_ as l,j as u,v as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as p,s as m,t as h}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as g}from"./gpu-buffer-surface-VEGQOYqk.js";import{a as _,l as v,t as y}from"./gpu-polygon-overlay-Dh4wPg8j.js";import{i as b,n as x,r as S,t as C}from"./gpu-spatial-predicate-join-BBC5MP4D.js";import{t as w}from"./gpu-reduction-3lRYdrui.js";import{u as T}from"./wgsl-common-BKrfDSni.js";import{n as E}from"./scan-total-B7xJNn_n.js";import{n as D}from"./gpu-offset-curve-DD33not9.js";import{n as O}from"./define-run-CmSjKmXo.js";import{a as k}from"./pointer-overlay-BrluZLp7.js";import{vp as A}from"./entry-preview-BpX85BBF.js";import{n as j,t as M}from"./lines-Dx6x66hs.js";import{l as ee,n as te,o as ne,r as re,t as N,u as P}from"./polygons-DwtRk1Iz.js";var F=`GPUBufferSurfaceWithMembership`,I=[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`uncertainCount`,`complete`],L=2147483645;function R(t,i){let a=`output.membership`;e(t,!!i,`${a} is required`);let{leftRows:o,rightRows:s,status:c}=n(i,[`leftRows`,`rightRows`,`status`]);e(t,!!c,`${a}.status is required`);let d=r(t,c,I,`${a}.status`);for(let[n,r]of[[`leftRows`,o],[`rightRows`,s],...I.map(e=>[`status.${e}`,d[e]])]){let i=`${a}.${n}`;e(t,!!r,`${i} is required`),u(r,[`uint32`],`${t} ${i}`),l(t,`${i}.length`,r.length,1,n.startsWith(`status.`)?1:L)}return l(t,`${a}.rightRows.length`,s.length,o.length,o.length),Object.freeze({leftRows:o,rightRows:s,status:d})}function z(e,n,r,i,a,o){let s=a.membership,c=s.leftRows.length,l=t(e,`${n}-pair-left`,`uint32`,c+1),u=t(e,`${n}-pair-right`,`uint32`,c+1),d=t(e,`${n}-pair-count`,`uint32`,1),f=t(e,`${n}-pair-overflow`,`uint32`,1),h=a.geometry.featureOffsets.length-1,g=t(e,`${n}-candidate-truncated`,`uint32`,h),_=t(e,`${n}-truncated-rows`,`uint32`,h),v=t(e,`${n}-first-truncated`,`uint32`,1),y=s.status;return[...V(n,r,i,a,o,{leftRows:l,rightRows:u,status:{count:d,overflow:f,requiredCount:y.requiredCount,candidateOverflow:y.candidateOverflow}},g).getCommandNodes(e),m(e,{id:`${n}-mark-truncated-rows`,operation:F,invocationCount:h,bindings:[p(`candidateTruncated`,g),p(`truncatedRows`,_,`read_write`)],body:`truncatedRows[truncatedRowsOffset + index] =
  select(0xffffffffu, index, candidateTruncated[candidateTruncatedOffset + index] != 0u);`}),...new w({id:`${n}-first-truncated`,input:_,output:v,operation:`min`}).getCommandNodes(e),m(e,{id:`${n}-whole-feature-prefix`,operation:F,invocationCount:1,bindings:[p(`leftRows`,l),p(`matchedCount`,d),p(`firstTruncated`,v),p(`candidateOverflow`,y.candidateOverflow),p(`uncertainCount`,y.uncertainCount),p(`count`,y.count,`read_write`),p(`overflow`,y.overflow,`read_write`),p(`complete`,y.complete,`read_write`)],body:`let matched = matchedCount[matchedCountOffset];
  let overCapacity = matched > ${c}u;
  var omittedFeature = firstTruncated[firstTruncatedOffset];
  if (overCapacity) {
    // The lookahead pair identifies the first group that cannot fit in the pair destination.
    omittedFeature = min(omittedFeature, leftRows[leftRowsOffset + ${c}u]);
  }
  var lower = 0u;
  var upper = min(matched, ${c}u);
  while (lower < upper) {
    let middle = lower + (upper - lower) / 2u;
    if (leftRows[leftRowsOffset + middle] < omittedFeature) {
      lower = middle + 1u;
    } else {
      upper = middle;
    }
  }
  count[countOffset] = lower;
  overflow[overflowOffset] = select(0u, 1u, overCapacity);
  complete[completeOffset] = select(0u, 1u,
    !overCapacity && (candidateOverflow[candidateOverflowOffset] | uncertainCount[uncertainCountOffset]) == 0u);
`}),m(e,{id:`${n}-publish-pairs`,operation:F,invocationCount:c,bindings:[p(`leftRows`,l),p(`rightRows`,u),p(`count`,y.count),p(`outputRows`,s.leftRows,`read_write`),p(`sourceRows`,s.rightRows,`read_write`)],body:`if (index >= count[countOffset]) { return; }
  outputRows[outputRowsOffset + index] = leftRows[leftRowsOffset + index];
  sourceRows[sourceRowsOffset + index] = rightRows[rightRowsOffset + index];`})]}function B(e,t,n,r,i,a){let{leftRows:o,rightRows:s,status:c}=i.membership,{count:l,requiredCount:u,overflow:d,candidateOverflow:f}=c,p=V(t,n,r,i,a,{leftRows:o,rightRows:s,status:{count:l,requiredCount:u,overflow:d,candidateOverflow:f}});x(p,e)}function V(e,t,n,r,i,a,o){return new C({id:e,left:r.geometry,leftFeatureCount:r.status.count,leftStatus:{overflow:r.status.overflow,candidateOverflow:r.status.candidateOverflow},right:t,spatialContext:n,predicate:`relate`,pattern:t.kind===`polygons`?`2********`:`1********`,candidateCapacity:i,output:{pairs:a,candidateTruncated:o,status:{uncertainCount:r.membership.status.uncertainCount}}})}var H=class extends g{get collapseErodedTriangles(){return!0}},U=`GPUBufferSurfaceWithMembership`;function W(e,n,r){let i=t(e,`${n}-slice-positions`,`float32x2`,r.positions.length),a=t(e,`${n}-slice-features`,`uint32`,2),o=t(e,`${n}-slice-parameters`,`float32`,4),s=t(e,`${n}-slice-ranges`,`uint32`,8);return{geometry:r.kind===`lines`?{kind:`lines`,positions:i,featureOffsets:a,lineOffsets:t(e,`${n}-slice-lines`,`uint32`,r.lineOffsets.length)}:{kind:`polygons`,positions:i,featureOffsets:a,polygonOffsets:t(e,`${n}-slice-polygons`,`uint32`,r.polygonOffsets.length),ringOffsets:t(e,`${n}-slice-rings`,`uint32`,r.ringOffsets.length)},featureOffsets:a,parameters:o,ranges:s}}function G(e,t,n,r,i,a){let o=r.geometry,s=o.kind===`polygons`,c=s?o.polygonOffsets:o.lineOffsets,l=s?o.ringOffsets:void 0,{ranges:u,parameters:d}=a,f=[p(`ranges`,u,`read_write`),p(`parameters`,r.parameters),p(`localParameters`,d,`read_write`),p(`parts`,c),p(`localFeatures`,a.featureOffsets,`read_write`),...o.featureOffsets?[p(`features`,o.featureOffsets)]:[],...l?[p(`rings`,l)]:[],...i?[p(`distances`,i)]:[]],h=[m(e,{id:`${t}-slice`,operation:U,invocationCount:1,bindings:f,declarations:T,body:`let sourceRow = ${n}u;
  let distance = ${i?`distances[distancesOffset + sourceRow]`:`parameters[parametersOffset]`};
  var valid = isFiniteBits(distance);
  var firstPart = ${o.featureOffsets?`features[featuresOffset + sourceRow]`:`sourceRow`};
  var endPart = ${o.featureOffsets?`features[featuresOffset + sourceRow + 1u]`:`sourceRow + 1u`};
  var firstRing = 0u;
  var endRing = 0u;
  var firstVertex = 0u;
  var endVertex = 0u;
  if (firstPart > endPart || endPart >= ${c.length}u) { valid = false; }
  if (valid) {
    ${l?`firstRing = parts[partsOffset + firstPart];
    endRing = parts[partsOffset + endPart];
    if (firstRing > endRing || endRing >= ${l.length}u) {
      valid = false;
    } else {
      firstVertex = rings[ringsOffset + firstRing];
      endVertex = rings[ringsOffset + endRing];
    }`:`firstVertex = parts[partsOffset + firstPart];
    endVertex = parts[partsOffset + endPart];`}
    if (firstVertex > endVertex || endVertex > ${o.positions.length}u) { valid = false; }
  }
  if (!valid) {
    firstPart = 0u; endPart = 0u; firstRing = 0u; endRing = 0u;
    firstVertex = 0u; endVertex = 0u;
  }
  ranges[rangesOffset] = firstPart;
  ranges[rangesOffset + 1u] = endPart;
  ranges[rangesOffset + 2u] = firstRing;
  ranges[rangesOffset + 3u] = endRing;
  ranges[rangesOffset + 4u] = firstVertex;
  ranges[rangesOffset + 5u] = endVertex;
  ranges[rangesOffset + 6u] = select(1u, 0u, valid);
  let suppressStroke = ${s?`false`:`distance <= 0.0`};
  ranges[rangesOffset + 7u] = select(0u, 1u, suppressStroke);
  localFeatures[localFeaturesOffset] = 0u;
  localFeatures[localFeaturesOffset + 1u] = select(endPart - firstPart, 0u, suppressStroke);
  localParameters[localParametersOffset] = select(0.0, distance, valid);
  localParameters[localParametersOffset + 1u] = parameters[parametersOffset + 1u];
  localParameters[localParametersOffset + 2u] = parameters[parametersOffset + 2u];
  localParameters[localParametersOffset + 3u] = parameters[parametersOffset + 3u];`}),m(e,{id:`${t}-slice-positions`,operation:U,invocationCount:o.positions.length,bindings:[p(`ranges`,u,`atomic`),p(`positions`,o.positions),p(`localPositions`,a.geometry.positions,`read_write`)],declarations:T,body:`let firstVertex = atomicLoad(&ranges[rangesOffset + 4u]);
  if (index >= atomicLoad(&ranges[rangesOffset + 5u]) - firstVertex) {
    localPositions[localPositionsOffset + 2u * index] = 0.0;
    localPositions[localPositionsOffset + 2u * index + 1u] = 0.0;
    return;
  }
  let source = firstVertex + index;
  let horizontal = positions[positionsOffset + 2u * source];
  let vertical = positions[positionsOffset + 2u * source + 1u];
  if (atomicLoad(&ranges[rangesOffset + 7u]) != 0u &&
      (!isFiniteBits(horizontal) || !isFiniteBits(vertical))) {
    atomicOr(&ranges[rangesOffset + 6u], 1u);
  }
  localPositions[localPositionsOffset + 2u * index] = horizontal;
  localPositions[localPositionsOffset + 2u * index + 1u] = vertical;`})],g=(n,r,i,a,o)=>m(e,{id:`${t}-slice-${n}`,operation:U,invocationCount:i.length,bindings:[p(`ranges`,u),p(`offsets`,r),p(`localOffsets`,i,`read_write`)],body:`let first = ranges[rangesOffset + ${a}u];
  let end = ranges[rangesOffset + ${a+1}u];
  let base = ranges[rangesOffset + ${o}u];
  if (first == end || ranges[rangesOffset + 7u] != 0u) {
    localOffsets[localOffsetsOffset + index] = 0u;
    return;
  }
  let source = first + min(index, end - first);
  localOffsets[localOffsetsOffset + index] = offsets[offsetsOffset + source] - base;`});return o.kind===`polygons`&&a.geometry.kind===`polygons`?h.push(g(`polygons`,o.polygonOffsets,a.geometry.polygonOffsets,0,2),g(`rings`,o.ringOffsets,a.geometry.ringOffsets,2,4)):o.kind===`lines`&&a.geometry.kind===`lines`&&h.push(g(`lines`,o.lineOffsets,a.geometry.lineOffsets,0,4)),h}var K=`GPUBufferSurfaceWithMembership`;function q(e,n,r,i,a){let o=r=>t(e,`${n}-${r}`,`uint32`,1),s=i=>t(e,`${n}-${i}`,`uint32`,r+1);return{geometry:{kind:`polygons`,positions:t(e,`${n}-positions`,`float32x2`,i),featureOffsets:s(`features`),polygonOffsets:s(`polygons`),ringOffsets:s(`rings`)},status:{count:o(`count`),requiredRingCount:o(`required-ring-count`),overflow:o(`overflow`),candidateOverflow:o(`candidate-overflow`),uncertainCount:o(`uncertain-count`),nodedSegmentRequiredCount:o(`noded-segment-required-count`)},boundary:{endpoints:t(e,`${n}-edges`,`float32x4`,a),operandIds:t(e,`${n}-edge-operands`,`uint32`,a),sourceFeatureIds:t(e,`${n}-edge-sources`,`uint32`,a),status:{count:o(`edge-count`),requiredCount:o(`edge-required-count`),overflow:o(`edge-overflow`),candidateOverflow:o(`edge-candidate-overflow`)}}}}var J=12,Y=8,X=4;function ie(e,n,r,i,a){let o=t(e,`${n}-assembly-state`,`uint32`,J),s=t(e,`${n}-assembly-plan`,`uint32`,Y),c=r.geometry.ringOffsets.length-1;return{state:o,plan:s,grouped:a?{kind:`polygons`,positions:t(e,`${n}-grouped-positions`,`float32x2`,i*r.geometry.positions.length),featureOffsets:t(e,`${n}-grouped-features`,`uint32`,i+1),polygonOffsets:t(e,`${n}-grouped-polygons`,`uint32`,i*c+1),ringOffsets:t(e,`${n}-grouped-rings`,`uint32`,i*c+1)}:r.geometry,reset:h(e,{id:`${n}-reset-assembly`,operation:K,view:o,type:`u32`,value:`0u`})}}function ae(e,t,n,r,i,a,o,s){let{state:c,plan:l,grouped:u}=a,{output:d}=r,f=[m(e,{id:`${t}-record-noding-status`,operation:K,invocationCount:1,bindings:[p(`state`,c,`read_write`),p(`nodedRequired`,i.status.nodedSegmentRequiredCount),p(`uncertainCount`,i.status.uncertainCount)],declarations:E,body:`let required = nodedRequired[nodedRequiredOffset];
  state[stateOffset + 8u] = getSaturatedScanSum(state[stateOffset + 8u], uncertainCount[uncertainCountOffset]);
  state[stateOffset + 9u] = max(state[stateOffset + 9u], required);
  state[stateOffset + 11u] = select(0u, 1u, required > ${r.capacity.nodedSegments}u);`}),m(e,{id:`${t}-append-plan`,operation:K,invocationCount:1,bindings:[p(`state`,c,`read_write`),p(`plan`,l,`read_write`),p(`ranges`,o),p(`polygonCount`,i.status.count),p(`polygonOffsets`,i.geometry.polygonOffsets),p(`ringOffsets`,i.geometry.ringOffsets),p(`candidateOverflow`,i.status.candidateOverflow),p(`overflow`,i.status.overflow)],body:`let polygons = polygonCount[polygonCountOffset];
  let rings = polygonOffsets[polygonOffsetsOffset + polygons];
  let vertices = ringOffsets[ringOffsetsOffset + rings];
  let polygonBase = state[stateOffset];
  let ringBase = state[stateOffset + 1u];
  let vertexBase = state[stateOffset + 2u];
  let edgeBase = state[stateOffset + 3u];
  let candidateLoss = candidateOverflow[candidateOverflowOffset] | ranges[rangesOffset + 6u] |
    state[stateOffset + 11u];
  state[stateOffset + 11u] = candidateLoss;
  let localLoss = overflow[overflowOffset] != 0u;
  let fit = rings <= ${u.ringOffsets.length-1}u - ringBase &&
    vertices <= ${u.positions.length}u - vertexBase;
  ${s?`let accept = candidateLoss == 0u && !localLoss && fit;
  state[stateOffset + 4u] |= select(0u, 1u, !accept);`:`let accept = candidateLoss == 0u && !localLoss && fit && state[stateOffset + 5u] == 0u;
  state[stateOffset + 4u] |= candidateLoss;
  state[stateOffset + 5u] |= select(0u, 1u, candidateLoss == 0u && (localLoss || !fit));`}
  plan[planOffset] = polygonBase;
  plan[planOffset + 1u] = ringBase;
  plan[planOffset + 2u] = vertexBase;
  plan[planOffset + 3u] = edgeBase;
  plan[planOffset + 4u] = select(0u, polygons, accept);
  plan[planOffset + 5u] = select(0u, rings, accept);
  plan[planOffset + 6u] = select(0u, vertices, accept);
  plan[planOffset + 7u] = select(0u, 1u, accept);`})];if(s||f.push(m(e,{id:`${t}-append-boundary-plan`,operation:K,invocationCount:1,bindings:[p(`state`,c,`read_write`),p(`plan`,l,`read_write`),p(`edgeCount`,i.boundary.status.count),p(`edgeRequired`,i.boundary.status.requiredCount),p(`ringRequired`,i.status.requiredRingCount),p(`edgeOverflow`,i.boundary.status.overflow)],declarations:E,body:`let edges = edgeCount[edgeCountOffset];
  let fits = edges <= ${d.boundary.endpoints.length}u - plan[planOffset + 3u];
  let reliable = state[stateOffset + 11u] == 0u;
  let lost = reliable && (edgeOverflow[edgeOverflowOffset] != 0u || !fits);
  let accepted = plan[planOffset + 7u] != 0u && !lost;
  if (!accepted) {
    plan[planOffset + 4u] = 0u;
    plan[planOffset + 5u] = 0u;
    plan[planOffset + 6u] = 0u;
  }
  plan[planOffset + 7u] = select(0u, edges, accepted);
  state[stateOffset + 5u] |= select(0u, 1u, lost);
  state[stateOffset + 10u] |= select(0u, 1u, reliable && !accepted &&
    (edgeOverflow[edgeOverflowOffset] != 0u || (edges > 0u && state[stateOffset + 5u] != 0u)));
  state[stateOffset + 6u] = getSaturatedScanSum(state[stateOffset + 6u], ringRequired[ringRequiredOffset]);
  state[stateOffset + 7u] = getSaturatedScanSum(state[stateOffset + 7u], edgeRequired[edgeRequiredOffset]);`})),f.push(m(e,{id:`${t}-append-positions`,operation:K,invocationCount:i.geometry.positions.length,bindings:[p(`plan`,l),p(`positions`,i.geometry.positions),p(`destination`,u.positions,`read_write`)],body:`if (index >= plan[planOffset + 6u]) { return; }
  let row = plan[planOffset + 2u] + index;
  destination[destinationOffset + 2u * row] = positions[positionsOffset + 2u * index];
  destination[destinationOffset + 2u * row + 1u] = positions[positionsOffset + 2u * index + 1u];`}),m(e,{id:`${t}-append-offsets`,operation:K,invocationCount:i.geometry.ringOffsets.length,bindings:[p(`plan`,l),p(`sourcePolygons`,i.geometry.polygonOffsets),p(`sourceRings`,i.geometry.ringOffsets),p(`features`,u.featureOffsets,`read_write`),p(`polygons`,u.polygonOffsets,`read_write`),p(`rings`,u.ringOffsets,`read_write`)],body:`let polygonBase = plan[planOffset];
  let ringBase = plan[planOffset + 1u];
  let vertexBase = plan[planOffset + 2u];
  let polygonCount = plan[planOffset + 4u];
  let ringCount = plan[planOffset + 5u];
  if (index <= polygonCount) {
    polygons[polygonsOffset + polygonBase + index] = ringBase + sourcePolygons[sourcePolygonsOffset + index];
    ${s?``:`features[featuresOffset + polygonBase + index] = polygonBase + index;`}
  }
  if (index <= ringCount) {
    rings[ringsOffset + ringBase + index] = vertexBase + sourceRings[sourceRingsOffset + index];
  }
  ${s?`if (index == 0u) {
    features[featuresOffset + ${n}u] = polygonBase;
    features[featuresOffset + ${n+1}u] = polygonBase + polygonCount;
  }`:``}`})),!s){let{boundary:a,featureSources:o}=d;f.push(m(e,{id:`${t}-append-boundary`,operation:K,invocationCount:Math.min(i.boundary.endpoints.length,a.endpoints.length),bindings:[p(`plan`,l),p(`edges`,i.boundary.endpoints),p(`endpoints`,a.endpoints,`read_write`),p(`operands`,a.operandIds,`read_write`),p(`identities`,a.sourceFeatureIds,`read_write`),...a.sourceFeatureRows?[p(`sourceRows`,a.sourceFeatureRows,`read_write`)]:[],...r.geometry.sourceIds?[p(`sourceIds`,r.geometry.sourceIds)]:[]],body:`if (index >= plan[planOffset + 7u]) { return; }
  let row = plan[planOffset + 3u] + index;
  for (var component = 0u; component < 4u; component++) {
    endpoints[endpointsOffset + 4u * row + component] = edges[edgesOffset + 4u * index + component];
  }
  operands[operandsOffset + row] = 0u;
  identities[identitiesOffset + row] = ${r.geometry.sourceIds?`sourceIds[sourceIdsOffset + ${n}u]`:`${n}u`};
  ${a.sourceFeatureRows?`sourceRows[sourceRowsOffset + row] = ${n}u;`:``}`})),o&&f.push(m(e,{id:`${t}-append-representatives`,operation:K,invocationCount:i.geometry.featureOffsets.length-1,bindings:[p(`plan`,l),p(`sourceRows`,o.sourceRows,`read_write`),p(`operands`,o.operandIds,`read_write`),p(`mixed`,o.mixed,`read_write`)],body:`if (index >= plan[planOffset + 4u]) { return; }
  let row = plan[planOffset] + index;
  sourceRows[sourceRowsOffset + row] = ${n}u;
  operands[operandsOffset + row] = 0u;
  mixed[mixedOffset + row] = 0u;`}))}return f.push(m(e,{id:`${t}-advance-prefix`,operation:K,invocationCount:1,bindings:[p(`state`,c,`read_write`),p(`plan`,l)],body:`state[stateOffset] += plan[planOffset + 4u];
  state[stateOffset + 1u] += plan[planOffset + 5u];
  state[stateOffset + 2u] += plan[planOffset + 6u];
  ${s?``:`state[stateOffset + 3u] += plan[planOffset + 7u];`}`})),f}function oe(e,t,n,r,i){let{state:a,grouped:o}=r,{status:s,boundary:c,featureSources:l}=n,u=[m(e,{id:`${t}-pad-offsets`,operation:K,invocationCount:o.ringOffsets.length,bindings:[p(`state`,a),p(`polygons`,o.polygonOffsets,`read_write`),p(`rings`,o.ringOffsets,`read_write`),...i?[]:[p(`features`,o.featureOffsets,`read_write`)],...!i&&l?[p(`sourceRows`,l.sourceRows,`read_write`),p(`operands`,l.operandIds,`read_write`),p(`mixed`,l.mixed,`read_write`)]:[]],body:`let polygonsWritten = state[stateOffset];
  let ringsWritten = state[stateOffset + 1u];
  if (index > polygonsWritten) {
    polygons[polygonsOffset + index] = ringsWritten;
    ${i?``:`features[featuresOffset + index] = polygonsWritten;`}
  }
  if (index > ringsWritten) { rings[ringsOffset + index] = state[stateOffset + 2u]; }
  ${!i&&l?`if (index >= polygonsWritten && index < ${l.sourceRows.length}u) {
    sourceRows[sourceRowsOffset + index] = 0xffffffffu;
    operands[operandsOffset + index] = 0xffffffffu;
    mixed[mixedOffset + index] = 0u;
  }`:``}`})];if(!i){let n=(n,r)=>{let i=r.flatMap(([e,t,n])=>t?[{field:e,view:t,word:n}]:[]);return m(e,{id:`${t}-publish-${n}`,operation:K,invocationCount:1,bindings:[p(`state`,a),...i.map(({field:e,view:t})=>p(e,t,`read_write`))],body:i.map(({field:e,word:t})=>`${e}[${e}Offset] = state[stateOffset + ${t}u];`).join(`
`)})};u.push(n(`status`,[[`count`,s.count,0],[`ringCount`,s.ringCount,1],[`candidateOverflow`,s.candidateOverflow,X],[`overflow`,s.overflow,5],[`requiredRingCount`,s.requiredRingCount,6],[`uncertainCount`,s.uncertainCount,8],[`nodedRequired`,s.nodedSegmentRequiredCount,9]]),n(`boundary-status`,[[`count`,c.status.count,3],[`requiredCount`,c.status.requiredCount,7],[`candidateOverflow`,c.status.candidateOverflow,X],[`overflow`,c.status.overflow,10]]))}return u}function se(e,n,r,i,a,o){let s=t(e,`${n}-dissolve-capacity-loss`,`uint32`,2),c=[m(e,{id:`${n}-measure-dissolve-capacity-loss`,operation:K,invocationCount:1,bindings:[p(`boundaryRequired`,i.boundary.status.requiredCount),p(`ringsWritten`,a.ringCount),p(`ringsRequired`,a.requiredRingCount),p(`capacityLoss`,s,`read_write`)],body:`let boundaryLoss = boundaryRequired[boundaryRequiredOffset] > ${i.boundary.endpoints.length}u;
  // Ring assembly counts a ring only if it fits into both the ring table and vertex buffer.
  let ringLoss = ringsRequired[ringsRequiredOffset] > ringsWritten[ringsWrittenOffset];
  capacityLoss[capacityLossOffset] = select(0u, 1u, boundaryLoss);
  capacityLoss[capacityLossOffset + 1u] = select(0u, 1u, boundaryLoss || ringLoss);`}),m(e,{id:`${n}-source-buffer-loss`,operation:K,invocationCount:1,bindings:[p(`state`,r),p(`dissolveRequired`,a.nodedSegmentRequiredCount),p(`capacityLoss`,s),p(`candidateOverflow`,i.status.candidateOverflow,`read_write`),p(`boundaryCandidateOverflow`,i.boundary.status.candidateOverflow,`read_write`),p(`overflow`,i.status.overflow,`read_write`),p(`boundaryOverflow`,i.boundary.status.overflow,`read_write`),...i.status.nodedSegmentRequiredCount?[p(`nodedRequired`,i.status.nodedSegmentRequiredCount,`read_write`)]:[]],body:`let required = dissolveRequired[dissolveRequiredOffset];
  let dissolveNodingLoss = required > ${o}u;
  let loss = state[stateOffset + ${X}u] | select(0u, 1u, dissolveNodingLoss);
  candidateOverflow[candidateOverflowOffset] |= loss;
  boundaryCandidateOverflow[boundaryCandidateOverflowOffset] |= loss;
  if (dissolveNodingLoss) {
    // Remove the inherited noding flag and retain independently observed destination loss.
    overflow[overflowOffset] = capacityLoss[capacityLossOffset + 1u];
    boundaryOverflow[boundaryOverflowOffset] = capacityLoss[capacityLossOffset];
  }
  ${i.status.nodedSegmentRequiredCount?`nodedRequired[nodedRequiredOffset] = max(required, state[stateOffset + 9u]);`:``}`})];return i.status.uncertainCount&&c.push(m(e,{id:`${n}-publish-dissolve-uncertainty`,operation:K,invocationCount:1,bindings:[p(`state`,r),p(`uncertainCount`,i.status.uncertainCount,`read_write`)],declarations:E,body:`uncertainCount[uncertainCountOffset] =
  getSaturatedScanSum(state[stateOffset + 8u], uncertainCount[uncertainCountOffset]);`})),c}var ce=`GPUBufferSurfaceWithMembership`,Z=4096,Q=4160,le=16,ue=class{id;output;estimatedCommandNodeCount;buffer;distances;dissolve;featureCount;candidateCapacity;inputViews;outputViews;constructor(t){let r=n(t,[`id`,`geometry`,`parameters`,`spatialContext`,`joinStyle`,`capStyle`,`quadSegments`,`vertexTolerance`,`capacity`,`output`,`spatialSort`,`leafCapacity`,`distances`,`dissolve`,`candidateCapacity`]),i=r.id??`buffer-surface-with-membership`;this.id=i,e(i,r.dissolve===void 0||typeof r.dissolve==`boolean`,`dissolve must be a boolean`),this.dissolve=r.dissolve??!0;let o=n(r.output,[`geometry`,`status`,`boundary`,`featureSources`,`membership`]);e(i,o.geometry.sourceIds===void 0,`output.geometry.sourceIds is unsupported; use membership or featureSources`),this.buffer=new g({...r,id:i,output:o});let s=this.buffer.props,p=s.geometry,m=s.output,h=p.kind===`lines`?p.featureOffsets??p.lineOffsets:p.featureOffsets;this.featureCount=h.length-1,l(i,`geometry logical feature count`,this.featureCount);for(let e of[`intersections`,`nodedSegments`])l(i,`capacity.${e}`,s.capacity[e]);this.distances=r.distances,this.distances!==void 0&&(u(this.distances,[`float32`],`${i} distances`),l(i,`distances.length`,this.distances.length,this.featureCount,this.featureCount)),v(i,`output.geometry`,m.geometry);let _=m.geometry.ringOffsets.length-1;for(let e of[`featureOffsets`,`polygonOffsets`])l(i,`output.geometry.${e}.length`,m.geometry[e].length,_+1,_+1);u(m.boundary.endpoints,[`float32x4`],`${i} output.boundary.endpoints`);for(let e of[`operandIds`,`sourceFeatureIds`]){let t=m.boundary[e];u(t,[`uint32`],`${i} output.boundary.${e}`),l(i,`output.boundary.${e}.length`,t.length,m.boundary.endpoints.length,m.boundary.endpoints.length)}for(let[t,n]of[[`output.status`,m.status],[`output.boundary.status`,m.boundary.status]]){for(let r of[`count`,`overflow`,`candidateOverflow`])e(i,!!n[r],`${t}.${r} is required`);for(let[e,r]of Object.entries(n))r&&(u(r,[`uint32`],`${i} ${t}.${e}`),l(i,`${t}.${e}.length`,r.length,1,1))}e(i,!!m.boundary.status.requiredCount,`output.boundary.status.requiredCount is required`);let y=R(i,o.membership);this.output=Object.freeze({...m,membership:y}),this.inputViews={"geometry.positions":p.positions,"geometry.featureOffsets":p.featureOffsets,"geometry.polygonOffsets":p.kind===`polygons`?p.polygonOffsets:void 0,"geometry.ringOffsets":p.kind===`polygons`?p.ringOffsets:void 0,"geometry.lineOffsets":p.kind===`lines`?p.lineOffsets:void 0,"geometry.sourceIds":p.sourceIds,parameters:s.parameters,distances:this.distances};let x={"output.geometry.positions":m.geometry.positions,"output.geometry.featureOffsets":m.geometry.featureOffsets,"output.geometry.polygonOffsets":m.geometry.polygonOffsets,"output.geometry.ringOffsets":m.geometry.ringOffsets,"output.boundary.endpoints":m.boundary.endpoints,"output.boundary.operandIds":m.boundary.operandIds,"output.boundary.sourceFeatureIds":m.boundary.sourceFeatureIds,"output.boundary.sourceFeatureRows":m.boundary.sourceFeatureRows,...Object.fromEntries(Object.entries(m.status).map(([e,t])=>[`output.status.${e}`,t])),...Object.fromEntries(Object.entries(m.boundary.status).map(([e,t])=>[`output.boundary.status.${e}`,t])),...Object.fromEntries(Object.entries(m.featureSources??{}).map(([e,t])=>[`output.featureSources.${e}`,t]))},C={"output.membership.leftRows":y.leftRows,"output.membership.rightRows":y.rightRows,...Object.fromEntries(Object.entries(y.status).map(([e,t])=>[`output.membership.status.${e}`,t]))};this.outputViews=Object.freeze({...x,...C}),a(i,this.outputViews),f(i,this.outputViews,this.inputViews),f(i,C,x),(m.boundary.sourceFeatureRows||p.sourceIds)&&c(i,{"output.boundary.sourceFeatureIds":m.boundary.sourceFeatureIds},{"output.boundary.status.count":m.boundary.status.count}),c(i,{"output.membership.count":y.status.count,"output.membership.complete":y.status.complete,"output.membership.overflow":y.status.overflow},{"output.membership.candidateOverflow":y.status.candidateOverflow,"output.membership.uncertainCount":y.status.uncertainCount}),c(i,{"output.membership.leftRows":y.leftRows,"output.membership.rightRows":y.rightRows},{"output.membership.count":y.status.count}),this.candidateCapacity=b(i,_,this.featureCount,r.candidateCapacity);let w=S(p.positions.buffer.graph.device,i,this.candidateCapacity,void 0,!1,!1,256),T=!!this.distances||!this.dissolve;this.estimatedCommandNodeCount=w.estimatedCommandNodeCount+le+(T?this.featureCount*Q+(this.dissolve?Z:0):Q),d(i,this.estimatedCommandNodeCount),T&&this.dissolve&&(l(i,`intermediate ring capacity`,_*this.featureCount,1,2147483646),l(i,`intermediate vertex capacity`,m.geometry.positions.length*this.featureCount,0,2147483647))}getCommandNodes(e){let{id:t,output:n}=this;s(t,e,[...Object.values(this.inputViews),...Object.values(this.outputViews)]),i(e,t,{...this.inputViews,...this.outputViews});let r=`${t}-membership`,{geometry:a}=this.buffer.props,c=this.buffer.spatialContext;B(e,r,a,c,n,this.candidateCapacity);let u=(n.membership.leftRows.length+1)*Uint32Array.BYTES_PER_ELEMENT;return o(e.device,t,`membership lookahead pair bytes`,u,`reduce output.membership pair capacity`),l(t,`membership lookahead pair bytes`,u,4,e.device.limits.maxBufferSize),[...this.distances||!this.dissolve?this.getIndependentNodes(e):this.buffer.getCommandNodes(e),...z(e,r,a,c,n,this.candidateCapacity)]}getIndependentNodes(e){let{id:t,output:n,dissolve:r,featureCount:i}=this,a=this.buffer.props,s=n.geometry.ringOffsets.length-1,c=n.geometry.positions.length,u=r?a.capacity.nodedSegments:n.boundary.endpoints.length;for(let[n,a]of[[`independent boundary`,u*16],[`grouped positions`,(r?i:1)*c*8],[`grouped offsets`,((r?i:1)*s+1)*4]])o(e.device,t,n,Math.max(4,a),`reduce capacities or split input features`),l(t,`${n} byteLength`,Math.max(4,a),4,e.device.limits.maxBufferSize);let d={id:t,operation:`dissolve`,capacity:a.capacity,spatialContext:this.buffer.spatialContext,vertexTolerance:a.vertexTolerance,leafCapacity:a.leafCapacity},{geometry:f}=a,{rowsPerVertex:p,capStyle:m,quadSegments:h}=this.buffer,g=(f.kind===`lines`?f.lineOffsets:f.ringOffsets).length-1,v=m===`round`?2*h-1:m===`square`?2:0;_(e.device,{...d,left:f.kind===`lines`?{vertexCount:2*p*f.positions.length+2*v*g,ringCount:g}:{vertexCount:(1+2*p)*f.positions.length,ringCount:3*g},output:{ringCapacity:s,vertexCapacity:c,boundaryCapacity:u}}),r&&_(e.device,{...d,left:{vertexCount:i*c,ringCount:i*s},output:{ringCapacity:s,vertexCapacity:c,boundaryCapacity:n.boundary.endpoints.length}});let y=W(e,t,a.geometry),b=q(e,`${t}-independent`,s,c,u),x=ie(e,t,n,i,r),S=[x.reset];for(let n=0;n<i;n++){let i=`${t}-feature-${n}`,o=new H({...a,id:i,spatialContext:this.buffer.spatialContext,geometry:y.geometry,parameters:y.parameters,output:b});S.push(...G(e,i,n,a,this.distances,y),...o.getCommandNodes(e),...ae(e,i,n,a,b,x,y.ranges,r))}return S.push(...oe(e,t,n,x,r)),r&&S.push(...this.getDissolveNodes(e,x.grouped,x.state)),S}getDissolveNodes(e,n,r){let{id:i,output:a}=this,o=this.buffer.props,{boundary:s}=a,c=s.sourceFeatureRows,l=o.geometry.sourceIds,u={nodedSegmentRequiredCount:t(e,`${i}-dissolve-noded-required`,`uint32`,1),ringCount:a.status.ringCount??t(e,`${i}-dissolve-rings-written`,`uint32`,1),requiredRingCount:a.status.requiredRingCount??t(e,`${i}-dissolve-rings-required`,`uint32`,1)},d={...a,status:{...a.status,...u},boundary:c?{...s,sourceFeatureIds:c}:s},f=[...new y({id:`${i}-dissolve`,left:{...n,sourceIds:c?void 0:l},operation:`dissolve`,vertexTolerance:o.vertexTolerance,spatialContext:this.buffer.spatialContext,capacity:o.capacity,spatialSort:o.spatialSort,leafCapacity:o.leafCapacity,output:d}).getCommandNodes(e),...se(e,i,r,a,u,o.capacity.nodedSegments)];return c&&f.push(m(e,{id:`${i}-dissolved-identities`,operation:ce,invocationCount:s.sourceFeatureIds.length,bindings:[p(`rows`,c),p(`count`,s.status.count),p(`identities`,s.sourceFeatureIds,`read_write`),...l?[p(`sourceIds`,l)]:[]],body:`identities[identitiesOffset + index] = 0xffffffffu;
  if (index >= count[countOffset]) { return; }
  let row = rows[rowsOffset + index];
  identities[identitiesOffset + index] = ${l?`sourceIds[sourceIdsOffset + row]`:`row`};`})),f}},$=[[0,0,4,4],[5,0,7,2],[13,0,17,4],[1,1,2,2]],de=O({parameters:A,caption:`Adjust the first rectangle’s distance. Orange links show the matching sources.`,createInputs({world:e}){let t=new N;for(let[e,n,r,i]of $)t.addFeature([[[e,n],[r,n],[r,i],[e,i]]]);let n=[e.width/23,e.height/12],r=[3.75*n[0],4.75*n[1]],i=(e,t)=>[e*n[0]+r[0],t*n[1]+r[1]],a=t.build();return{packed:a,outlines:ne(a).map((e,t)=>e*n[t%2]+r[t%2]),centers:$.map(([e,t,n,r])=>i((e+n)/2,(t+r)/2)),project:i,transform:{scale:n,offset:r}}},build(e,t,n){let r=ee(P(e,`source`,t.packed)),i=e.allocate(`distances`,`float32`,t.packed.featureCount),a=e.upload(`buffer-parameters`,`float32`,D({distance:1})),o=re(e,`buffer`,{vertices:128,rings:8,boundary:128}),s=e.allocate(`membership-output-rows`,`uint32`,16),c=e.allocate(`membership-source-rows`,`uint32`,16),l=t=>e.allocate(`membership-${t}`,`uint32`,1),u=l(`count`),d=l(`complete`);e.graph.add(new ue({geometry:r,parameters:a.view,distances:i.view,dissolve:n.dissolve===1,joinStyle:`mitre`,vertexTolerance:1/64,capacity:{intersections:256,nodedSegments:512},output:{...o.output,membership:{leftRows:s.view,rightRows:c.view,status:{count:u.view,requiredCount:l(`required-count`).view,overflow:l(`overflow`).view,candidateOverflow:l(`candidate-overflow`).view,uncertainCount:l(`uncertain-count`).view,complete:d.view}}}}));let f=te(e,`buffer`,o.polygons,o.count,{status:o.output.status,transform:t.transform});return{outputs:{outlines:e.upload(`source-outlines`,`float32x4`,t.outlines),drawing:f,polygons:o.polygons,outputRows:s,sourceRows:c,pairCount:u,complete:d},update:e=>i.write(Float32Array.of(e.distances,2,-1,0))}},rebuildOn:[`dissolve`],async afterRun({inputs:e,outputs:t,read:n,upload:r}){let{positions:i,featureOffsets:a,polygonOffsets:o,ringOffsets:s}=t.polygons,[c,...l]=await Promise.all([n(i),n(a),n(o),n(s),n(t.outputRows),n(t.sourceRows),n(t.pairCount),n(t.complete)]),[u,d,f,p,m,h,g]=l.map(e=>new Uint32Array(e.buffer,e.byteOffset,e.byteLength/4));if(!g[0]||!h[0])return null;let _=new Float32Array(c.buffer,c.byteOffset,i.length*2),v=new Float32Array(4*h[0]);for(let t=0;t<h[0];t++){let n=f[d[u[p[t]]]];v.set(e.project(_[2*n],_[2*n+1]),4*t),v.set(e.centers[m[t]],4*t+2)}return r(`source-links`,`float32x4`,v)},interaction:k(A,{kind:`pad`,hint:`set first distance`,x:`distances`,decorate({distances:e},t,{outputs:n,peek:r}){let i=r(n.pairCount)?.[0],a=r(n.complete)?.[0],o=a===0?`incomplete`:a===1?`${i??`…`} links`:`…`;return{glyphs:[{shape:`dot`,at:[t.x,t.y]}],readout:`distances ${e} · ${o}`}}}),draw:({outputs:e,extra:t})=>[{layer:`lines`,context:!0,segments:e.outlines,radius:1.5},{layer:`lines`,segments:e.drawing.segments,radius:3,color:j},...t?[{layer:`lines`,segments:t,radius:1.5,color:M}]:[]]});export{de as default};