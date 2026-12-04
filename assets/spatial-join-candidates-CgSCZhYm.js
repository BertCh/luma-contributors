import{d as e}from"./construction-snapshot-DoJVhTks.js";import{s as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{T as n,c as r,r as i}from"./spatial-join-passes-vQPcJvPO.js";import{t as a}from"./graph-chunk-groups-Dy8Uitqd.js";import{r as o}from"./scan-total-B7xJNn_n.js";import{g as s}from"./wgsl-common-BKrfDSni.js";import{t as c}from"./geodesic-wgsl-BfTTZBab.js";import{t as l}from"./scaled-quotient-wgsl-UDyhQag6.js";import{t as u}from"./trajectory-location-membership-BkLK-j6u.js";var d=`GPUSpatialJoinCandidates`,f=`
${u}
fn axisGapWithin(high: f32, low: f32, margin: f32) -> bool {
  if (high <= low) { return true; }
  if ((bitcast<u32>(margin) & 0x7fffffffu) == 0u) { return false; }
  let roundedGap = high - low;
  if (roundedGap != margin && max(roundedGap, margin) >= 1.175494351e-38) {
    return roundedGap < margin;
  }
  return withinRadius(vec2f(high, 0.0), vec2f(low, 0.0), margin);
}

fn intersectsPlanarSearchBox(node: u32, boxMinimum: vec2f, boxMaximum: vec2f, margin: f32) -> bool {
  let component = node * 2u;
  let nodeLow = vec2f(nodeMinima[nodeMinimaOffset + component], nodeMinima[nodeMinimaOffset + component + 1u]);
  let nodeHigh = vec2f(nodeMaxima[nodeMaximaOffset + component], nodeMaxima[nodeMaximaOffset + component + 1u]);
  return all(nodeLow <= nodeHigh) &&
    axisGapWithin(nodeLow.x, boxMaximum.x, margin) && axisGapWithin(boxMinimum.x, nodeHigh.x, margin) &&
    axisGapWithin(nodeLow.y, boxMaximum.y, margin) && axisGapWithin(boxMinimum.y, nodeHigh.y, margin);
}`;function p(e){let t=String(Math.fround(e));return/[.eE]/.test(t)?t:`${t}.0`}function m(u,m){let{id:h,leftCount:g,rightCount:_,candidateCapacity:v,tree:y,state:b,candidatePairs:x}=m;if(g<1)throw Error(`${h} requires at least one left feature`);let S=[],C=m.page?.counts??e(u,`${h}-left-counts`,`uint32`,g),w=m.page?.offsets??e(u,`${h}-left-offsets`,`uint32`,g),T=typeof m.margin==`number`?void 0:m.margin,{sphereRadius:E}=m,D=e=>[{name:`leftMinima`,view:m.leftMinima,type:`f32`,access:`read`},{name:`leftMaxima`,view:m.leftMaxima,type:`f32`,access:`read`},{name:`nodeMinima`,view:y.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:y.nodeMaxima,type:`f32`,access:`read`},{name:`leafIds`,view:y.leafIds,type:`u32`,access:`read`},...T?[{name:`marginRow`,view:T,type:`f32`,access:`read`}]:[],...e],O=T?`fn getMargin() -> f32 {
  let margin = marginRow[marginRowOffset];
  return select(0.0, margin, margin >= 0.0 && margin <= 3.4028234e38);
}`:`fn getMargin() -> f32 { return ${p(Math.fround(m.margin))}; }`,k=`${i}
const INTERNAL_NODE_COUNT: u32 = ${y.internalNodeCount}u;
const RIGHT_COUNT: u32 = ${_}u;
const CANDIDATE_CAPACITY: u32 = ${v}u;
${O}
${E===void 0?f:`${s}
${c}
${l}
const SPHERE_RADIUS: f32 = ${p(E)};
const WRAP_SHIFT: vec2f = vec2f(360.0, 0.0);`}`,A=E===void 0?``:`var queryMinimum = boxMinimum;
    var queryMaximum = boxMaximum;
    var wrapDown = false;
    var wrapUp = false;
    if (margin > 0.0) {
      let angle = getScaledQuotient(margin, SPHERE_RADIUS, 1.0, 0) * 1.001;
      let deltaLatitude = angle * GEODESIC_RADIANS_TO_DEGREES + 1.0e-5;
      queryMinimum.y = boxMinimum.y - deltaLatitude;
      queryMaximum.y = boxMaximum.y + deltaLatitude;
      let farLatitude = max(abs(queryMinimum.y), abs(queryMaximum.y));
      var ratio = 2.0;
      if (farLatitude < 90.0) { ratio = sin(0.5 * angle) / geodesicCosLatitude(farLatitude); }
      if (ratio < 1.0) {
        let deltaLongitude = 2.0 * asin(ratio) * GEODESIC_RADIANS_TO_DEGREES + 1.0e-5;
        queryMinimum.x = boxMinimum.x - deltaLongitude;
        queryMaximum.x = boxMaximum.x + deltaLongitude;
        wrapDown = queryMaximum.x > 180.0;
        wrapUp = queryMinimum.x < -180.0;
      } else {
        // The cap reaches a pole (or is wider than a hemisphere in longitude): every longitude.
        queryMinimum.x = -FLOAT32_MAXIMUM;
        queryMaximum.x = FLOAT32_MAXIMUM;
      }
    }`,j=E===void 0?`intersectsPlanarSearchBox(node, boxMinimum, boxMaximum, margin)`:`(nodeOverlaps(node, queryMinimum, queryMaximum) ||
        (wrapDown && nodeOverlaps(node, queryMinimum - WRAP_SHIFT, queryMaximum - WRAP_SHIFT)) ||
        (wrapUp && nodeOverlaps(node, queryMinimum + WRAP_SHIFT, queryMaximum + WRAP_SHIFT)))`,M=(e,t,n)=>`let boxMinimum = vec2f(leftMinima[leftMinimaOffset + index * 2u], leftMinima[leftMinimaOffset + index * 2u + 1u]);
  let boxMaximum = vec2f(leftMaxima[leftMaximaOffset + index * 2u], leftMaxima[leftMaximaOffset + index * 2u + 1u]);
  ${t}
  if (boxMinimum.x <= boxMaximum.x && boxMinimum.y <= boxMaximum.y) {
    let margin = getMargin();
    ${A}
    var node = 0u;
    loop {
      if (${j}) {
        if (node < INTERNAL_NODE_COUNT) {
          node = node * 2u + 1u;
          continue;
        }
        let rightRow = leafIds[leafIdsOffset + node - INTERNAL_NODE_COUNT];
        if (rightRow < RIGHT_COUNT) {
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
  }
  ${n}`;(!m.page||m.page.initialize)&&(S.push(t(u,{id:`${h}-count-candidates`,operation:d,variant:`count-candidates`,bindings:D([{name:`leftCounts`,view:C,type:`u32`,access:`read_write`}]),invocationCount:g,declarations:k,body:M(`found = found + 1u;`,`var found = 0u;`,`leftCounts[leftCountsOffset + index] = found;`)})),S.push(...o(u,{id:`${h}-scan-candidates`,operation:d,counts:C,offsets:w,rowCount:g,total:b})));let N=m.page&&y.spatialSort?`
fn countRightsThrough(index: u32, maximumRight: u32) -> u32 {
${M(`if (rightRow <= maximumRight) { found++; }`,`var found = 0u;`,`return found;`)}
}
fn findFirstPageRight(index: u32, rank: u32) -> u32 {
  // The first retained candidate needs no rank selection, including every single-page query.
  if (rank == 0u) { return 0u; }
  var lower = 0u;
  var upper = RIGHT_COUNT - 1u;
  // At most 32 bisections of uint32 source IDs; no candidate-prefix allocation is needed.
  for (var step = 0u; step < 32u; step++) {
    if (lower >= upper) { break; }
    let middle = lower + (upper - lower) / 2u;
    if (countRightsThrough(index, middle) > rank) { upper = middle; }
    else { lower = middle + 1u; }
  }
  return lower;
}`:``,P=y.spatialSort?`
fn readCandidateRight(start: u32, slot: u32) -> u32 {
  return candidatePairs[candidatePairsOffset + (start + slot) * 2u + 1u];
}
fn writeCandidateRight(start: u32, slot: u32, value: u32) {
  candidatePairs[candidatePairsOffset + (start + slot) * 2u + 1u] = value;
}
fn siftCandidateDown(start: u32, size: u32, value: u32) {
  var parent = 0u;
  loop {
    var child = parent * 2u + 1u;
    if (child >= size) { break; }
    if (child + 1u < size && readCandidateRight(start, child + 1u) > readCandidateRight(start, child)) {
      child = child + 1u;
    }
    let childValue = readCandidateRight(start, child);
    if (childValue <= value) { break; }
    writeCandidateRight(start, parent, childValue);
    parent = child;
  }
  writeCandidateRight(start, parent, value);
}`:``,F=M(y.spatialSort?`${m.page?`if (rightRow >= minimumRight) {`:``}
          if (found < slotEnd - slotStart) {
            var child = found;
            found = found + 1u;
            loop {
              if (child == 0u) { break; }
              let parent = (child - 1u) / 2u;
              let parentValue = readCandidateRight(slotStart, parent);
              if (parentValue >= rightRow) { break; }
              writeCandidateRight(slotStart, child, parentValue);
              child = parent;
            }
            writeCandidateRight(slotStart, child, rightRow);
          } else if (rightRow < readCandidateRight(slotStart, 0u)) {
            siftCandidateDown(slotStart, found, rightRow);
          }
          ${m.page?`}`:``}`:`${m.page?`if (found >= skipped) {`:``}
          let slot = slotStart + found${m.page?` - skipped`:``};
          candidatePairs[candidatePairsOffset + slot * 2u] = index;
          candidatePairs[candidatePairsOffset + slot * 2u + 1u] = rightRow;
          if (slot + 1u >= slotEnd) { break; }
          ${m.page?`}`:``}
          found = found + 1u;`,m.page?`var found = 0u;
  let globalStart = leftOffsets[leftOffsetsOffset + index];
  var globalEnd = CANDIDATE_CAPACITY;
  if (index + 1u < ${g}u) { globalEnd = min(leftOffsets[leftOffsetsOffset + index + 1u], CANDIDATE_CAPACITY); }
  let pageFirst = getChunkParameter(36u);
  let pageEnd = pageFirst + getChunkParameter(37u);
  if (globalStart >= pageEnd || globalEnd <= pageFirst) { return; }
  let skipped = max(globalStart, pageFirst) - globalStart;
  let slotStart = max(globalStart, pageFirst) - pageFirst;
  let slotEnd = min(globalEnd, pageEnd) - pageFirst;
  ${y.spatialSort?`let minimumRight = findFirstPageRight(index, skipped);`:``}`:`var found = 0u;
  let slotStart = leftOffsets[leftOffsetsOffset + index];
  var slotEnd = CANDIDATE_CAPACITY;
  if (index + 1u < ${g}u) {
    slotEnd = min(leftOffsets[leftOffsetsOffset + index + 1u], CANDIDATE_CAPACITY);
  }
  if (slotStart >= slotEnd) { return; }`,y.spatialSort?`var remaining = found;
  loop {
    if (remaining <= 1u) { break; }
    remaining = remaining - 1u;
    let largest = readCandidateRight(slotStart, 0u);
    let replacement = readCandidateRight(slotStart, remaining);
    writeCandidateRight(slotStart, remaining, largest);
    siftCandidateDown(slotStart, remaining, replacement);
  }
  for (var slot = 0u; slot < found; slot = slot + 1u) {
    candidatePairs[candidatePairsOffset + (slotStart + slot) * 2u] = index;
  }`:``),I=m.page?.metadataRow===void 0?void 0:n(u,{id:h,offsets:w,total:b,firstSlot:m.page.firstSlot,length:m.page.length,candidateCapacity:v,queryFirst:0,queryLength:g,queryCount:g,metadataRow:m.page.metadataRow});return I&&S.push(I.updateNode),S.push((m.page?a:t)(u,{...m.page?{parameterValues:[m.page.firstSlot,m.page.length,m.page.metadataRow??0]}:{},...I?{condition:I.condition}:{},id:`${h}-write-candidates`,operation:d,variant:`write-candidates`,bindings:D([{name:`leftOffsets`,view:w,type:`u32`,access:`read`},{name:`candidatePairs`,view:x,type:`u32`,access:`read_write`}]),invocationCount:g,declarations:k+P+N+(I?`
fn writeCandidateQuery(index: u32) { ${F} }`:``),body:I?`let metadata = leftOffsetsOffset + getChunkParameter(38u);
  if (index >= leftOffsets[metadata + 1u]) { return; }
  writeCandidateQuery(leftOffsets[metadata] + index);`:F})),(!m.page||m.page.initialize)&&S.push(...r(u,{id:h,operation:d,counts:C,offsets:w,rowCount:g,candidateCapacity:v,total:b,candidateTruncated:m.candidateTruncated,candidateOverflow:m.candidateOverflow,bvhOverflow:m.bvhOverflow})),S}export{m as t};