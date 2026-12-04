import{d as e,n as t,v as n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-scan-DYqXBYCv.js";import{s as i,t as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as o,n as s,t as c}from"./key-pair-grouping-DcTZfS57.js";import{t as l}from"./gpu-segment-intersection-CEH2wonS.js";import{d as u,g as d}from"./wgsl-common-BKrfDSni.js";import{n as f}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as p}from"./exact-geometry-wgsl-CRlROAfp.js";import{t as m}from"./coverage-snap-settings-BfTWX9TF.js";import{t as h}from"./spatial-output-validation-j0DABPkV.js";import{D as g,O as _,_ as v,d as y,j as b,w as x}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as S}from"./segment-intersection-wgsl-BcBeg4Lu.js";import{n as C,t as w}from"./gpu-line-simplification-7u1V8XqZ.js";import{t as T}from"./segment-table-Cc6dMpBi.js";import{n as ee}from"./segment-bvh-DZr3zTR3.js";import{r as te,t as E}from"./coverage-topology-kernels-Dd8KQUpp.js";import{b as D,s as O}from"./spatial-context-DmS4L1rK.js";var k=`GPUCoverageSimplification`,A=`${c}u`,j=3,M=2;function ne(e,t,n,r,a){return i(e,{id:t,operation:k,variant:`keep-mask`,bindings:[{name:`pointIds`,view:n,type:`u32`,access:`read`},{name:`keepPoint`,view:r,type:`u32`,access:`read`},{name:`keepMask`,view:a,type:`u32`,access:`read_write`}],invocationCount:n.length,body:`let pointId = pointIds[pointIdsOffset + index];
  var keep = 0u;
  if (pointId != ${A}) {
    keep = keepPoint[keepPointOffset + pointId];
  }
  keepMask[keepMaskOffset + index] = keep;`})}function re(e,t){return i(e,{id:t.id,operation:k,variant:`emit-positions`,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`keepMask`,view:t.keepMask,type:`u32`,access:`read`},{name:`keepRank`,view:t.keepRank,type:`u32`,access:`read`},{name:`outputPositions`,view:t.outputPositions,type:`f32`,access:`read_write`}],invocationCount:t.vertexCount,declarations:`const CAPACITY: u32 = ${t.outputPositions.length}u;`,body:`let rank = keepRank[keepRankOffset + index];
  if (keepMask[keepMaskOffset + index] != 0u && rank < CAPACITY) {
    outputPositions[outputPositionsOffset + rank * 2u] = positions[positionsOffset + index * 2u];
    outputPositions[outputPositionsOffset + rank * 2u + 1u] = positions[positionsOffset + index * 2u + 1u];
  }`})}function ie(e,t){let{requiredCount:n}=t;return i(e,{id:t.id,operation:k,variant:`emit-offsets`,bindings:[{name:`ringOffsets`,view:t.ringOffsets,type:`u32`,access:`read`},{name:`keepMask`,view:t.keepMask,type:`u32`,access:`read`},{name:`keepRank`,view:t.keepRank,type:`u32`,access:`read`},{name:`outputRingOffsets`,view:t.outputRingOffsets,type:`u32`,access:`read_write`},{name:`overflow`,view:t.overflow,type:`u32`,access:`read_write`},...n?[{name:`requiredCount`,view:n,type:`u32`,access:`read_write`}]:[]],invocationCount:t.ringCount+1,declarations:`const VERTEX_COUNT: u32 = ${t.vertexCount}u;
const RING_COUNT: u32 = ${t.ringCount}u;
const CAPACITY: u32 = ${t.capacity}u;`,body:`let total = keepRank[keepRankOffset + VERTEX_COUNT - 1u] + keepMask[keepMaskOffset + VERTEX_COUNT - 1u];
  var begin = total;
  if (index < RING_COUNT) {
    let ringBegin = ringOffsets[ringOffsetsOffset + index];
    if (ringBegin < VERTEX_COUNT) {
      begin = keepRank[keepRankOffset + ringBegin];
    }
  }
  outputRingOffsets[outputRingOffsetsOffset + index] = min(begin, CAPACITY);
  if (index == RING_COUNT) {
    overflow[overflowOffset] = select(0u, 1u, total > CAPACITY);
    ${n?`requiredCount[requiredCountOffset] = total;`:``}
  }`})}function N(t,n){let{id:r,vertexCount:o,ringCount:s}=n,c=e(t,`${r}-restore-point`,`uint32`,o);return[a(t,{id:`${r}-restore-point-clear`,operation:k,view:c,type:`u32`,value:`0u`}),i(t,{id:`${r}-ring-minimum`,operation:k,variant:`ring-minimum`,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`ringOffsets`,view:n.ringOffsets,type:`u32`,access:`read`},{name:`pointIds`,view:n.pointIds,type:`u32`,access:`read`},{name:`keepPoint`,view:n.keepPoint,type:`u32`,access:`read`},{name:`restorePoint`,view:c,type:`atomic<u32>`,access:`read_write`}],invocationCount:s,declarations:`const VERTEX_COUNT: u32 = ${o}u;
fn vertexAt(vertex: u32) -> vec2f {
  return vec2f(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
}
fn isKept(vertex: u32) -> bool {
  let pointId = pointIds[pointIdsOffset + vertex];
  return pointId != ${A} && keepPoint[keepPointOffset + pointId] != 0u;
}`,body:`let begin = ringOffsets[ringOffsetsOffset + index];
  var end = min(ringOffsets[ringOffsetsOffset + index + 1u], VERTEX_COUNT);
  if (end > begin + 1u && pointIds[pointIdsOffset + end - 1u] == pointIds[pointIdsOffset + begin]) {
    end = end - 1u;
  }
  var keptCount = 0u;
  var firstKept = ${A};
  var secondKept = ${A};
  for (var vertex = begin; vertex < end; vertex++) {
    if (isKept(vertex)) {
      if (keptCount == 0u) { firstKept = vertex; } else if (keptCount == 1u) { secondKept = vertex; }
      keptCount++;
    }
  }
  if (keptCount >= 1u && keptCount < 3u && end > begin + 2u) {
    let anchor = vertexAt(firstKept);
    var other = vertexAt(firstKept);
    var otherVertex = secondKept;
    var haveOther = keptCount >= 2u;
    if (haveOther) {
      other = vertexAt(secondKept);
    } else {
      var best = 0.0;
      for (var vertex = begin; vertex < end; vertex++) {
        if (!isKept(vertex) && pointIds[pointIdsOffset + vertex] != ${A}) {
          let distanceToAnchor = distance(vertexAt(vertex), anchor);
          if (distanceToAnchor > best) { best = distanceToAnchor; otherVertex = vertex; }
        }
      }
      if (otherVertex != ${A}) {
        haveOther = true;
        other = vertexAt(otherVertex);
        atomicMax(&restorePoint[restorePointOffset + pointIds[pointIdsOffset + otherVertex]], 1u);
      }
    }
    if (haveOther) {
      let direction = other - anchor;
      let directionLength = max(length(direction), 1e-30);
      var best = 0.0;
      var thirdVertex = ${A};
      for (var vertex = begin; vertex < end; vertex++) {
        let pointId = pointIds[pointIdsOffset + vertex];
        if (!isKept(vertex) && pointId != ${A} && vertex != otherVertex &&
            pointId != pointIds[pointIdsOffset + otherVertex]) {
          let offset = vertexAt(vertex) - anchor;
          let distanceToLine = abs(direction.x * offset.y - direction.y * offset.x) / directionLength;
          if (distanceToLine > best) { best = distanceToLine; thirdVertex = vertex; }
        }
      }
      if (thirdVertex != ${A}) {
        atomicMax(&restorePoint[restorePointOffset + pointIds[pointIdsOffset + thirdVertex]], 1u);
      }
    }
  }`}),i(t,{id:`${r}-merge-restored`,operation:k,variant:`merge-restored`,bindings:[{name:`restorePoint`,view:c,type:`u32`,access:`read`},{name:`keepPoint`,view:n.keepPoint,type:`u32`,access:`read_write`}],invocationCount:o,body:`keepPoint[keepPointOffset + index] = max(keepPoint[keepPointOffset + index], restorePoint[restorePointOffset + index]);`})]}function P(t,n){let{id:r,vertexCount:o,ringCount:s,keepMask:c,keepRank:l,ringOffsets:u}=n,d=e(t,`${r}-kept-vertex`,`uint32`,o),f=e(t,`${r}-distance-bits`,`uint32`,o),p=e(t,`${r}-span-best`,`uint32`,o),m=`const VERTEX_COUNT: u32 = ${o}u;
const RING_COUNT: u32 = ${s}u;
fn getRing(vertex: u32) -> u32 {
  var ring = 0u;
  var high = RING_COUNT;
  while (ring + 1u < high) {
    let middle = (ring + high) / 2u;
    if (ringOffsets[ringOffsetsOffset + middle] <= vertex) {
      ring = middle;
    } else {
      high = middle;
    }
  }
  return ring;
}
fn getKeptTotal() -> u32 {
  return keepRank[keepRankOffset + VERTEX_COUNT - 1u] + keepMask[keepMaskOffset + VERTEX_COUNT - 1u];
}
// Number of kept vertices before 'position'.
fn getKeptBefore(position: u32) -> u32 {
  return select(keepRank[keepRankOffset + position], getKeptTotal(), position >= VERTEX_COUNT);
}`,h=(e,t)=>({name:e,view:t,type:`u32`,access:`read`});return[i(t,{id:`${r}-kept-vertex`,operation:k,variant:`kept-vertex`,bindings:[h(`keepMask`,c),h(`keepRank`,l),{name:`keptVertex`,view:d,type:`u32`,access:`read_write`}],invocationCount:o,body:`if (keepMask[keepMaskOffset + index] != 0u) {
    keptVertex[keptVertexOffset + keepRank[keepRankOffset + index]] = index;
  }`}),i(t,{id:`${r}-span-ends`,operation:k,variant:`span-ends`,bindings:[h(`ringOffsets`,u),h(`keepMask`,c),h(`keepRank`,l),h(`keptVertex`,d),{name:`spanEnd`,view:n.spanEnd,type:`u32`,access:`read_write`}],invocationCount:o,declarations:m,body:`var end = ${A};
  if (keepMask[keepMaskOffset + index] != 0u) {
    let ring = getRing(index);
    let ringBegin = ringOffsets[ringOffsetsOffset + ring];
    let ringEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
    let rank = keepRank[keepRankOffset + index];
    end = keptVertex[keptVertexOffset + getKeptBefore(ringBegin)];
    if (rank + 1u < getKeptTotal()) {
      let candidate = keptVertex[keptVertexOffset + rank + 1u];
      if (candidate < ringEnd) {
        end = candidate;
      }
    }
  }
  spanEnd[spanEndOffset + index] = end;`}),a(t,{id:`${r}-span-best-clear`,operation:k,view:p,type:`u32`,value:`0u`}),a(t,{id:`${r}-span-key-clear`,operation:k,view:n.spanKey,type:`u32`,value:A}),i(t,{id:`${r}-span-distance`,operation:k,variant:`span-distance`,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},h(`ringOffsets`,u),h(`keepMask`,c),h(`keepRank`,l),h(`keptVertex`,d),h(`spanEnd`,n.spanEnd),{name:`distanceBits`,view:f,type:`u32`,access:`read_write`},{name:`spanBest`,view:p,type:`atomic<u32>`,access:`read_write`}],invocationCount:o,declarations:`${m}
${F}
fn vertexAt(vertex: u32) -> vec2f {
  return vec2f(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
}`,body:`var bits = 0u;
  if (keepMask[keepMaskOffset + index] == 0u) {
    let owner = getSpanOwner(index);
    if (owner != ${A}) {
      let a = vertexAt(owner);
      let p = vertexAt(index);
      let direction = vertexAt(spanEnd[spanEndOffset + owner]) - a;
      let segmentLength = length(direction);
      let offset = p - a;
      let separation = select(
        distance(p, a),
        abs(direction.x * offset.y - direction.y * offset.x) / max(segmentLength, 1e-30),
        segmentLength > 0.0);
      if (separation > 0.0) {
        bits = bitcast<u32>(separation);
        atomicMax(&spanBest[spanBestOffset + owner], bits);
      }
    }
  }
  distanceBits[distanceBitsOffset + index] = bits;`}),i(t,{id:`${r}-span-split`,operation:k,variant:`span-split`,bindings:[h(`ringOffsets`,u),h(`keepMask`,c),h(`keepRank`,l),h(`keptVertex`,d),h(`distanceBits`,f),h(`spanBest`,p),{name:`spanKey`,view:n.spanKey,type:`atomic<u32>`,access:`read_write`}],invocationCount:o,declarations:`${m}
${F}`,body:`let bits = distanceBits[distanceBitsOffset + index];
  if (bits != 0u && keepMask[keepMaskOffset + index] == 0u) {
    let owner = getSpanOwner(index);
    if (owner != ${A} && bits == spanBest[spanBestOffset + owner]) {
      atomicMin(&spanKey[spanKeyOffset + owner], select(index + VERTEX_COUNT, index, index > owner));
    }
  }`}),i(t,{id:`${r}-span-links`,operation:k,variant:`span-links`,bindings:[h(`ringOffsets`,u),h(`keepMask`,c),h(`keepRank`,l),h(`keptVertex`,d),h(`spanEnd`,n.spanEnd),h(`spanBest`,p),{name:`spanLinks`,view:n.spanLinks,type:`u32`,access:`read_write`}],invocationCount:o,declarations:`${m}
${F}`,body:`var owner = index;
  if (keepMask[keepMaskOffset + index] == 0u) { owner = getSpanOwner(index); }
  var edgeOwner = ${A};
  if (owner != ${A}) {
    let ring = getRing(owner);
    let ringBegin = ringOffsets[ringOffsetsOffset + ring];
    let ringEnd = min(ringOffsets[ringOffsetsOffset + ring + 1u], VERTEX_COUNT);
    if (owner >= ringBegin && owner < ringEnd) {
      let after = select(owner + 1u, ringBegin, owner + 1u >= ringEnd);
      if (keepMask[keepMaskOffset + after] == 0u) { edgeOwner = owner; }
    }
  }
  let base = spanLinksOffset + index * ${j}u;
  spanLinks[base] = edgeOwner;
  spanLinks[base + 1u] = spanEnd[spanEndOffset + index];
  spanLinks[base + 2u] = spanBest[spanBestOffset + index];`})]}var F=`
fn getSpanOwner(vertex: u32) -> u32 {
  let ring = getRing(vertex);
  let ringBegin = ringOffsets[ringOffsetsOffset + ring];
  let ringEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
  let firstRank = getKeptBefore(ringBegin);
  let endRank = getKeptBefore(ringEnd);
  if (vertex < ringBegin || vertex >= ringEnd || endRank <= firstRank) {
    return ${A};
  }
  // The kept vertex before it in the ring, else the ring's last one (the span wraps over the end).
  let before = keepRank[keepRankOffset + vertex];
  return keptVertex[keptVertexOffset + select(endRank - 1u, before - 1u, before > firstRank)];
}`;function ae(t,n){let{id:o,vertexCount:s,ringCount:c,pairCapacity:u,statsView:m}=n,h=(n,r)=>e(t,`${o}-${n}`,`uint32`,r),g=h(`mask`,s),_=h(`rank`,s),v=e(t,`${o}-compact-positions`,`float32x2`,s),y=h(`compact-ring-offsets`,c+1),b=h(`compact-overflow`,1),x=h(`span-end`,s),S=h(`span-split`,s),C=h(`span-links`,s*j),w=h(`row-info`,s*4),T=h(`bad`,s),ee=h(`pair-left`,u),te=h(`pair-right`,u),E=h(`pair-count`,1),D=h(`pair-overflow`,1),O=h(`pair-kinds`,u),{crossingSlot:N}=n,F=[ne(t,`${o}-keep-mask`,n.pointIds,n.keepPoint,g),...new r({id:`${o}-rank-scan`,input:g,output:_,mode:`exclusive`}).getCommandNodes(t),re(t,{id:`${o}-emit-positions`,positions:n.positions,keepMask:g,keepRank:_,outputPositions:v,vertexCount:s}),ie(t,{id:`${o}-emit-offsets`,ringOffsets:n.ringOffsets,keepMask:g,keepRank:_,outputRingOffsets:y,overflow:b,vertexCount:s,ringCount:c,capacity:s}),...P(t,{id:o,positions:n.positions,ringOffsets:n.ringOffsets,keepMask:g,keepRank:_,spanEnd:x,spanKey:S,spanLinks:C,vertexCount:s,ringCount:c}),i(t,{id:`${o}-row-info`,operation:k,variant:`row-info`,bindings:[{name:`keepMask`,view:g,type:`u32`,access:`read`},{name:`keepRank`,view:_,type:`u32`,access:`read`},{name:`spanEnd`,view:x,type:`u32`,access:`read`},{name:`pointIds`,view:n.pointIds,type:`u32`,access:`read`},{name:`ownedVertex`,view:n.ownedVertex,type:`u32`,access:`read`},{name:`rowInfo`,view:w,type:`u32`,access:`read_write`}],invocationCount:s,body:`if (keepMask[keepMaskOffset + index] != 0u) {
    let base = rowInfoOffset + keepRank[keepRankOffset + index] * 4u;
    rowInfo[base] = pointIds[pointIdsOffset + index];
    rowInfo[base + 1u] = pointIds[pointIdsOffset + spanEnd[spanEndOffset + index]];
    rowInfo[base + 2u] = index;
    rowInfo[base + 3u] = ownedVertex[ownedVertexOffset + index];
  }`}),a(t,{id:`${o}-bad-clear`,operation:k,view:T,type:`u32`,value:`0u`}),...new l({id:`${o}-intersect`,left:{kind:`polygons`,positions:v,featureOffsets:n.featureOffsets,polygonOffsets:n.polygonOffsets,ringOffsets:y},output:{pairs:{leftRows:ee,rightRows:te,status:{count:E,overflow:D}},kinds:O}}).getCommandNodes(t),i(t,{id:`${o}-classify`,operation:k,variant:`classify-${N}`,bindings:[{name:`pairLeft`,view:ee,type:`u32`,access:`read`},{name:`pairRight`,view:te,type:`u32`,access:`read`},{name:`pairKinds`,view:O,type:`u32`,access:`read`},{name:`pairCount`,view:E,type:`u32`,access:`read`},{name:`pairOverflow`,view:D,type:`u32`,access:`read`},{name:`rowInfo`,view:w,type:`u32`,access:`read`},{name:`badFlag`,view:T,type:`atomic<u32>`,access:`read_write`},{name:`stats`,view:m,type:`atomic<u32>`,access:`read_write`}],invocationCount:u,declarations:`const SLOT: u32 = ${N}u;`,body:`if (index == 0u && pairOverflow[pairOverflowOffset] != 0u) {
    atomicMax(&stats[statsOffset + 3u], 1u);
  }
  if (index < pairCount[pairCountOffset]) {
    let kind = pairKinds[pairKindsOffset + index];
    let leftBase = rowInfoOffset + pairLeft[pairLeftOffset + index] * 4u;
    let rightBase = rowInfoOffset + pairRight[pairRightOffset + index] * 4u;
    let a0 = rowInfo[leftBase];
    let a1 = rowInfo[leftBase + 1u];
    let b0 = rowInfo[rightBase];
    let b1 = rowInfo[rightBase + 1u];
    let shares = a0 == b0 || a0 == b1 || a1 == b0 || a1 == b1;
    let identical = (a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0);
    let offending = select(!shares, !identical, kind == 4u);
    if (offending) {
      atomicMax(&badFlag[badFlagOffset + rowInfo[leftBase + 2u]], 1u);
      atomicMax(&badFlag[badFlagOffset + rowInfo[rightBase + 2u]], 1u);
      if (rowInfo[leftBase + 3u] != 0u && rowInfo[rightBase + 3u] != 0u) {
        atomicAdd(&stats[statsOffset + SLOT], 1u);
      }
    }
  }`}),i(t,{id:`${o}-sweep`,operation:k,variant:`sweep`,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`nodeMinima`,view:n.sweepBVH.nodeMinima,type:`f32`,access:`read`},{name:`nodeMaxima`,view:n.sweepBVH.nodeMaxima,type:`f32`,access:`read`},{name:`leafIds`,view:n.sweepBVH.leafIds,type:`u32`,access:`read`},{name:`vertexNext`,view:n.vertexNext,type:`u32`,access:`read`},{name:`spanLinks`,view:C,type:`u32`,access:`read`},{name:`pointIds`,view:n.pointIds,type:`u32`,access:`read`},{name:`badFlag`,view:T,type:`atomic<u32>`,access:`read_write`}],invocationCount:s,declarations:`const VERTEX_COUNT: u32 = ${s}u;
const INTERNAL_NODE_COUNT: u32 = ${n.sweepBVH.internalNodeCount}u;
const FLOAT32_MAXIMUM: f32 = 3.402823466e+38;
${d}
${f}
${p}
fn vertexAt(vertex: u32) -> vec2f {
  return vec2f(positions[positionsOffset + vertex * 2u], positions[positionsOffset + vertex * 2u + 1u]);
}
// Whether 'point' can lie in the area between the span's chain and its chord: that area is within
// the span's reach (its farthest dropped vertex) of the chord's line. f32, with slack.
fn isWithinSpanReach(point: vec2f, owner: u32, spanEndVertex: u32) -> bool {
  let reach = bitcast<f32>(spanLinks[spanLinksOffset + owner * ${j}u + 2u]);
  if (!(reach > 0.0)) { return false; }
  let start = vertexAt(owner);
  let direction = vertexAt(spanEndVertex) - start;
  let offset = point - start;
  let chordLength = length(direction);
  let separation = select(
    length(offset),
    abs(direction.x * offset.y - direction.y * offset.x) / max(chordLength, 1e-30),
    chordLength > 0.0);
  let slack = 1e-5 * (abs(offset.x) + abs(offset.y) + abs(direction.x) + abs(direction.y));
  return separation <= reach * 1.001 + slack;
}`,body:`let spanEndOfVertex = spanLinks[spanLinksOffset + index * ${j}u + 1u];
  let pointId = pointIds[pointIdsOffset + index];
  // Only kept vertices are tested: a dropped vertex is not part of the result.
  if (spanEndOfVertex == ${A} || pointId == ${A}) { return; }
  let point = vertexAt(index);
  let probe = ExactProbe(point, point, point, EXACT_PROBE_POINT);
  let queryMinimum = vec2f(-FLOAT32_MAXIMUM, point.y);
  let queryMaximum = vec2f(FLOAT32_MAXIMUM, point.y);
  var lastOwner = ${A};
  var node = 0u;
  loop {
    if (nodeOverlaps(node, queryMinimum, queryMaximum)) {
      if (node < INTERNAL_NODE_COUNT) {
        node = node * 2u + 1u;
        continue;
      }
      let edge = leafIds[leafIdsOffset + node - INTERNAL_NODE_COUNT];
      var owner = ${A};
      if (edge < VERTEX_COUNT) { owner = spanLinks[spanLinksOffset + edge * ${j}u]; }
      if (owner != ${A} && owner != lastOwner) {
        lastOwner = owner;
        let spanEndVertex = spanLinks[spanLinksOffset + owner * ${j}u + 1u];
        // The ends of the span are on the area's boundary, not inside it.
        if (spanEndVertex != ${A} && pointIds[pointIdsOffset + owner] != pointId &&
            pointIds[pointIdsOffset + spanEndVertex] != pointId &&
            isWithinSpanReach(point, owner, spanEndVertex)) {
          // Winding of the closed ring owner -> chain -> span end -> owner about the point.
          var winding = 0;
          var flags = 0;
          var chainVertex = owner;
          for (var step = 0u; step <= VERTEX_COUNT; step++) {
            var chainNext = vertexNext[vertexNextOffset + chainVertex];
            let isClosing = step > 0u && chainVertex == spanEndVertex;
            if (isClosing) { chainNext = owner; }
            // The single call site of the exact helpers in this kernel.
            let crossing = exactProbeCrossing(probe, vertexAt(chainVertex), vertexAt(chainNext));
            winding += crossing.x;
            flags = flags | crossing.y;
            if (isClosing) { break; }
            chainVertex = chainNext;
          }
          if ((winding & 1) != 0 && flags == 0) {
            atomicOr(&badFlag[badFlagOffset + owner], ${M}u);
          }
        }
      }
    }
    loop {
      if (node == 0u || (node & 1u) == 1u) { break; }
      node = (node - 1u) / 2u;
    }
    if (node == 0u) { break; }
    node = node + 1u;
  }`}),i(t,{id:`${o}-sweep-count`,operation:k,variant:`sweep-count-${N}`,bindings:[{name:`badFlag`,view:T,type:`u32`,access:`read`},{name:`ownedVertex`,view:n.ownedVertex,type:`u32`,access:`read`},{name:`stats`,view:m,type:`atomic<u32>`,access:`read_write`}],invocationCount:s,declarations:`const SLOT: u32 = ${N}u;`,body:`if ((badFlag[badFlagOffset + index] & ${M}u) != 0u && ownedVertex[ownedVertexOffset + index] != 0u) {
    atomicAdd(&stats[statsOffset + SLOT], 1u);
  }`})];return n.repair&&F.push(i(t,{id:`${o}-repair`,operation:k,variant:`repair`,bindings:[{name:`badFlag`,view:T,type:`u32`,access:`read`},{name:`spanSplit`,view:S,type:`u32`,access:`read`},{name:`pointIds`,view:n.pointIds,type:`u32`,access:`read`},{name:`keepPoint`,view:n.keepPoint,type:`atomic<u32>`,access:`read_write`},{name:`stats`,view:m,type:`atomic<u32>`,access:`read_write`}],invocationCount:s,declarations:`const VERTEX_COUNT: u32 = ${s}u;`,body:`let key = spanSplit[spanSplitOffset + index];
  let split = select(key, key - VERTEX_COUNT, key >= VERTEX_COUNT && key != ${A});
  if (badFlag[badFlagOffset + index] != 0u && key != ${A}) {
    let pointId = pointIds[pointIdsOffset + split];
    if (pointId != ${A}) {
      if (atomicMax(&keepPoint[keepPointOffset + pointId], 1u) == 0u) {
        atomicAdd(&stats[statsOffset + 2u], 1u);
      }
    }
  }`})),F}var I=Object.freeze({...O,measure:`distance`}),L=`GPUCoverageSimplification`,R=`${c}u`,oe=`0x80000000u`,se=4,z=4,ce=z,le=1024,B=class{id;props;spatialContext;constructor(e){let r=t(e,[`id`,`spatialContext`,`positions`,`ringOffsets`,`polygonOffsets`,`featureOffsets`,`snapGridSize`,`parameters`,`simplifyBoundary`,`maximumIterations`,`topologyIterationCount`,`topologyPairCapacity`,`output`]),i=t(r.output,[`positions`,`ringOffsets`,`outputMask`,`topologyStatistics`,`status`]),a=Object.freeze({...r,output:Object.freeze({...i,status:t(i.status,[`converged`,`overflow`,`requiredCount`,`uncertainCount`])})}),o=a.id??`coverage-simplification`;this.id=o,this.spatialContext=D(this.id,a.spatialContext,I);let s=Object.freeze({...a,snapGridSize:m(o,a)});if(this.props=s,s.maximumIterations!==void 0&&v(o,`maximumIterations`,s.maximumIterations,1,C),b(s.positions,[`float32x2`],`${o} positions`),s.positions.length<1)throw Error(`${o} positions must hold at least one vertex`);n(s.ringOffsets,`${o} ringOffsets`),n(s.polygonOffsets,`${o} polygonOffsets`),n(s.featureOffsets,`${o} featureOffsets`);for(let[e,t]of[[`ringOffsets`,s.ringOffsets],[`polygonOffsets`,s.polygonOffsets],[`featureOffsets`,s.featureOffsets]])if(t.length<2)throw Error(`${o} ${e} must hold at least two entries`);if(s.topologyIterationCount!==void 0&&v(o,`topologyIterationCount`,s.topologyIterationCount,0,16),s.topologyPairCapacity!==void 0&&v(o,`topologyPairCapacity`,s.topologyPairCapacity),s.simplifyBoundary!==void 0&&typeof s.simplifyBoundary!=`boolean`)throw Error(`${o} simplifyBoundary must be a boolean`);if(b(s.parameters,[`float32`],`${o} parameters`),s.parameters.length<4)throw Error(`${o} parameters must hold 4 float32 values`);let{output:c}=s;if(b(c.positions,[`float32x2`],`${o} output.positions`),c.positions.length<1)throw Error(`${o} output.positions must hold at least one row`);if(n(c.ringOffsets,`${o} output.ringOffsets`),c.ringOffsets.length!==s.ringOffsets.length)throw Error(`${o} output.ringOffsets length must equal ringOffsets length`);let{overflow:l,requiredCount:u}=c.status;if(n(l,`${o} output.status.overflow`),l.length<1)throw Error(`${o} output.status.overflow must hold one uint32`);if(c.outputMask&&(n(c.outputMask,`${o} output.outputMask`),c.outputMask.length!==s.positions.length))throw Error(`${o} output.outputMask length must equal positions length`);if(c.topologyStatistics&&(n(c.topologyStatistics,`${o} output.topologyStatistics`),c.topologyStatistics.length<z))throw Error(`${o} output.topologyStatistics must hold ${z} uint32 rows`);if(u&&(n(u,`${o} output.status.requiredCount`),u.length<1))throw Error(`${o} output.status.requiredCount must hold one uint32`);if(c.status.converged&&(n(c.status.converged,`${o} output.status.converged`),c.status.converged.length<1))throw Error(`${o} output.status.converged must hold one uint32`);if(c.status.uncertainCount&&(n(c.status.uncertainCount,`${o} output.status.uncertainCount`),c.status.uncertainCount.length<1))throw Error(`${o} output.status.uncertainCount must hold one uint32`);let d={"output.positions":c.positions,"output.ringOffsets":c.ringOffsets,"output.outputMask":c.outputMask,"output.topologyStatistics":c.topologyStatistics,"output.status.overflow":l,"output.status.requiredCount":u,"output.status.converged":c.status.converged,"output.status.uncertainCount":c.status.uncertainCount};x(o,d,{positions:s.positions,ringOffsets:s.ringOffsets,polygonOffsets:s.polygonOffsets,featureOffsets:s.featureOffsets,parameters:s.parameters}),h(o,d,[{read:[c.outputMask],write:[c.positions]},{read:[c.outputMask],write:[c.ringOffsets,l,u]}])}getCommandNodes(t){let{id:n,props:c}=this,{positions:l,ringOffsets:d,polygonOffsets:f,featureOffsets:p,output:m}=c;g(n,t,[l,d,f,p,c.parameters,m.status.converged,m.positions,m.ringOffsets,m.outputMask,m.status.overflow,m.status.requiredCount,m.status.uncertainCount,m.topologyStatistics]),_(n,`positions rows`,c.positions.length,S(t.device));let h=l.length,v=d.length-1,b=p.length-1,x=m.positions.length,C=c.snapGridSize??0,D=2*h,O=(r,i)=>e(t,`${n}-${r}`,`uint32`,i),k=O(`feature-ring-starts`,b+1),A=O(`vertex-high`,h),j=O(`vertex-low`,h),M=O(`vertex-polygon`,h),P=O(`vertex-next`,h),F=O(`vertex-prev`,h),I=[i(t,{id:`${n}-feature-ring-starts`,operation:L,variant:`feature-ring-starts`,bindings:[{name:`featureOffsets`,view:p,type:`u32`,access:`read`},{name:`polygonOffsets`,view:f,type:`u32`,access:`read`},{name:`featureRingStarts`,view:k,type:`u32`,access:`read_write`}],invocationCount:b+1,body:`featureRingStarts[featureRingStartsOffset + index] = polygonOffsets[polygonOffsetsOffset + featureOffsets[featureOffsetsOffset + index]];`}),i(t,{id:`${n}-vertex-topology`,operation:L,variant:`vertex-topology`,bindings:[{name:`positions`,view:l,type:`f32`,access:`read`},{name:`ringOffsets`,view:d,type:`u32`,access:`read`},{name:`featureRingStarts`,view:k,type:`u32`,access:`read`},{name:`vertexHigh`,view:A,type:`u32`,access:`read_write`},{name:`vertexLow`,view:j,type:`u32`,access:`read_write`},{name:`vertexPolygon`,view:M,type:`u32`,access:`read_write`},{name:`vertexNext`,view:P,type:`u32`,access:`read_write`},{name:`vertexPrev`,view:F,type:`u32`,access:`read_write`}],invocationCount:h,declarations:`const RING_COUNT: u32 = ${v}u;
const FEATURE_COUNT: u32 = ${b}u;

${u}
${te(C,v)}`,body:`var ring = 0u;
  var high = RING_COUNT;
  while (ring + 1u < high) {
    let middle = (ring + high) / 2u;
    if (ringOffsets[ringOffsetsOffset + middle] <= index) {
      ring = middle;
    } else {
      high = middle;
    }
  }
  // The coverage identity of a ring is its feature: first ring of feature f is featureRingStarts[f].
  var polygon = 0u;
  high = FEATURE_COUNT;
  while (polygon + 1u < high) {
    let middle = (polygon + high) / 2u;
    if (featureRingStarts[featureRingStartsOffset + middle] <= ring) {
      polygon = middle;
    } else {
      high = middle;
    }
  }
  let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let ringBegin = ringOffsets[ringOffsetsOffset + ring];
  let ringEnd = ringOffsets[ringOffsetsOffset + ring + 1u];
  let inRing = index >= ringBegin && index < ringEnd &&
    ring >= featureRingStarts[featureRingStartsOffset] && ring < featureRingStarts[featureRingStartsOffset + FEATURE_COUNT] &&
    ring < featureRingStarts[featureRingStartsOffset + polygon + 1u];
  let valid = inRing && isFiniteFloat(x) && isFiniteFloat(y);
  let snapOrigin = getSnapOrigin();
  vertexHigh[vertexHighOffset + index] = select(${R}, quantise(x, snapOrigin.x), valid);
  vertexLow[vertexLowOffset + index] = select(${R}, quantise(y, snapOrigin.y), valid);
  vertexPolygon[vertexPolygonOffset + index] = select(${R}, polygon, valid);
  vertexNext[vertexNextOffset + index] = select(index + 1u, ringBegin, index + 1u == ringEnd);
  let previous = select(index - 1u, ringEnd - 1u, index == ringBegin);
  vertexPrev[vertexPrevOffset + index] = select(previous, previous | ${oe}, index == ringBegin);`})],B=o(t,`${n}-vertex`,L,h,A,j),ue=s(t,`${n}-vertex`,L,h,A,j,B.sortedItems),V=O(`point-ids`,h),H=O(`edge-high`,h),U=O(`edge-low`,h);I.push(...B.nodes,...ue.nodes,i(t,{id:`${n}-point-ids`,operation:L,variant:`point-ids`,bindings:[{name:`sortedItems`,view:B.sortedItems,type:`u32`,access:`read`},{name:`groupIndex`,view:ue.groupIndex,type:`u32`,access:`read`},{name:`vertexPolygon`,view:M,type:`u32`,access:`read`},{name:`pointIds`,view:V,type:`u32`,access:`read_write`}],invocationCount:h,body:`let vertex = sortedItems[sortedItemsOffset + index];
  pointIds[pointIdsOffset + vertex] = select(${R},
    groupIndex[groupIndexOffset + index] - 1u, vertexPolygon[vertexPolygonOffset + vertex] != ${R});`}),i(t,{id:`${n}-edge-keys`,operation:L,variant:`edge-keys`,bindings:[{name:`vertexPolygon`,view:M,type:`u32`,access:`read`},{name:`vertexNext`,view:P,type:`u32`,access:`read`},{name:`pointIds`,view:V,type:`u32`,access:`read`},{name:`edgeHigh`,view:H,type:`u32`,access:`read_write`},{name:`edgeLow`,view:U,type:`u32`,access:`read_write`}],invocationCount:h,body:`let first = pointIds[pointIdsOffset + index];
  let second = pointIds[pointIdsOffset + vertexNext[vertexNextOffset + index]];
  let valid = first != ${R} && second != ${R} && first != second &&
    vertexPolygon[vertexPolygonOffset + index] != ${R};
  edgeHigh[edgeHighOffset + index] = select(${R}, min(first, second), valid);
  edgeLow[edgeLowOffset + index] = select(${R}, max(first, second), valid);`}));let W=o(t,`${n}-edge`,L,h,H,U),G=s(t,`${n}-edge`,L,h,H,U,W.sortedItems);I.push(...W.nodes,...G.nodes);let K=O(`edge-partner`,h);I.push(i(t,{id:`${n}-edge-partner`,operation:L,variant:`edge-partner`,bindings:[{name:`sortedItems`,view:W.sortedItems,type:`u32`,access:`read`},{name:`edgeHigh`,view:H,type:`u32`,access:`read`},{name:`vertexPolygon`,view:M,type:`u32`,access:`read`},{name:`groupIndex`,view:G.groupIndex,type:`u32`,access:`read`},{name:`groupStarts`,view:G.groupStarts,type:`u32`,access:`read`},{name:`edgePartner`,view:K,type:`u32`,access:`read_write`}],invocationCount:h,body:`let item = sortedItems[sortedItemsOffset + index];
  let polygon = vertexPolygon[vertexPolygonOffset + item];
  var partner = ${R};
  if (polygon != ${R} && edgeHigh[edgeHighOffset + item] != ${R}) {
    let groupId = groupIndex[groupIndexOffset + index] - 1u;
    let end = groupStarts[groupStartsOffset + groupId + 1u];
    for (var other = groupStarts[groupStartsOffset + groupId]; other < end; other++) {
      let otherPolygon = vertexPolygon[vertexPolygonOffset + sortedItems[sortedItemsOffset + other]];
      if (otherPolygon != ${R} && otherPolygon != polygon) {
        partner = min(partner, otherPolygon);
      }
    }
  }
  edgePartner[edgePartnerOffset + item] = partner;`}));let q=O(`arc-flags`,h),de=O(`start-flag`,h),fe=O(`start-rank`,h),pe=O(`start-list`,h+1),J=O(`owned-length`,h),me=O(`owned-flag`,h);I.push(i(t,{id:`${n}-arc-flags`,operation:L,variant:`arc-flags`,bindings:[{name:`vertexPrev`,view:F,type:`u32`,access:`read`},{name:`vertexPolygon`,view:M,type:`u32`,access:`read`},{name:`edgePartner`,view:K,type:`u32`,access:`read`},{name:`arcFlags`,view:q,type:`u32`,access:`read_write`},{name:`startFlag`,view:de,type:`u32`,access:`read_write`}],invocationCount:h,body:`let prevEntry = vertexPrev[vertexPrevOffset + index];
  let previous = prevEntry & 0x7fffffffu;
  let ringBegin = (prevEntry & ${oe}) != 0u;
  let valid = vertexPolygon[vertexPolygonOffset + index] != ${R};
  let junction = valid && edgePartner[edgePartnerOffset + previous] != edgePartner[edgePartnerOffset + index];
  arcFlags[arcFlagsOffset + index] = select(0u, 1u, ringBegin || junction) | select(0u, 2u, junction);
  startFlag[startFlagOffset + index] = select(0u, 1u, ringBegin || junction);`}),...new r({id:`${n}-start-rank-scan`,input:de,output:fe,mode:`exclusive`}).getCommandNodes(t),i(t,{id:`${n}-start-list`,operation:L,variant:`start-list`,bindings:[{name:`startFlag`,view:de,type:`u32`,access:`read`},{name:`startRank`,view:fe,type:`u32`,access:`read`},{name:`ringOffsets`,view:d,type:`u32`,access:`read`},{name:`startList`,view:pe,type:`u32`,access:`read_write`}],invocationCount:h,declarations:`const VERTEX_COUNT: u32 = ${h}u;
const RING_COUNT: u32 = ${v}u;`,body:`let flag = startFlag[startFlagOffset + index];
  let rank = startRank[startRankOffset + index];
  if (flag != 0u) {
    startList[startListOffset + rank] = index;
  }
  if (index == VERTEX_COUNT - 1u) {
    startList[startListOffset + rank + flag] = min(ringOffsets[ringOffsetsOffset + RING_COUNT], VERTEX_COUNT);
  }`}),i(t,{id:`${n}-arc-lengths`,operation:L,variant:`arc-lengths`,bindings:[{name:`arcFlags`,view:q,type:`u32`,access:`read`},{name:`startRank`,view:fe,type:`u32`,access:`read`},{name:`startList`,view:pe,type:`u32`,access:`read`},{name:`vertexPolygon`,view:M,type:`u32`,access:`read`},{name:`edgePartner`,view:K,type:`u32`,access:`read`},{name:`ownedLength`,view:J,type:`u32`,access:`read_write`},{name:`ownedFlag`,view:me,type:`u32`,access:`read_write`}],invocationCount:h,body:`var length = 0u;
  var owned = 0u;
  let polygon = vertexPolygon[vertexPolygonOffset + index];
  if ((arcFlags[arcFlagsOffset + index] & 1u) != 0u && polygon != ${R}) {
    let partner = edgePartner[edgePartnerOffset + index];
    if (partner == ${R} || polygon < partner) {
      owned = 1u;
      // The arc runs to the next arc start in vertex order, or to the end of the ring, whose
      // first vertex is itself an arc start. The closing vertex is repeated.
      let arcEnd = startList[startListOffset + startRank[startRankOffset + index] + 1u];
      length = arcEnd - index + 1u;
    }
  }
    ownedLength[ownedLengthOffset + index] = length;
  ownedFlag[ownedFlagOffset + index] = owned;`}));let he=O(`arc-index`,h),Y=O(`line-start`,h),X=O(`track-offsets`,h+1),ge=e(t,`${n}-line-positions`,`float32x2`,D),_e=O(`line-point`,D);I.push(...new r({id:`${n}-arc-index-scan`,input:me,output:he,mode:`exclusive`}).getCommandNodes(t),...new r({id:`${n}-line-start-scan`,input:J,output:Y,mode:`exclusive`}).getCommandNodes(t),i(t,{id:`${n}-track-offsets-fill`,operation:L,variant:`track-offsets-fill`,bindings:[{name:`lineStart`,view:Y,type:`u32`,access:`read`},{name:`ownedLength`,view:J,type:`u32`,access:`read`},{name:`trackOffsets`,view:X,type:`u32`,access:`read_write`}],invocationCount:h+1,declarations:`const VERTEX_COUNT: u32 = ${h}u;`,body:`trackOffsets[trackOffsetsOffset + index] =
    lineStart[lineStartOffset + VERTEX_COUNT - 1u] + ownedLength[ownedLengthOffset + VERTEX_COUNT - 1u];`}),i(t,{id:`${n}-track-offsets`,operation:L,variant:`track-offsets`,bindings:[{name:`ownedFlag`,view:me,type:`u32`,access:`read`},{name:`arcIndex`,view:he,type:`u32`,access:`read`},{name:`lineStart`,view:Y,type:`u32`,access:`read`},{name:`trackOffsets`,view:X,type:`u32`,access:`read_write`}],invocationCount:h,body:`if (ownedFlag[ownedFlagOffset + index] != 0u) {
    trackOffsets[trackOffsetsOffset + arcIndex[arcIndexOffset + index]] = lineStart[lineStartOffset + index];
  }`}),i(t,{id:`${n}-copy-arcs`,operation:L,variant:`copy-arcs`,bindings:[{name:`positions`,view:l,type:`f32`,access:`read`},{name:`vertexNext`,view:P,type:`u32`,access:`read`},{name:`ownedLength`,view:J,type:`u32`,access:`read`},{name:`lineStart`,view:Y,type:`u32`,access:`read`},{name:`pointIds`,view:V,type:`u32`,access:`read`},{name:`linePositions`,view:ge,type:`f32`,access:`read_write`},{name:`linePoint`,view:_e,type:`u32`,access:`read_write`}],invocationCount:D,declarations:`const VERTEX_COUNT: u32 = ${h}u;`,body:`let total = lineStart[lineStartOffset + VERTEX_COUNT - 1u] + ownedLength[ownedLengthOffset + VERTEX_COUNT - 1u];
  if (index < total) {
    var low = 0u;
    var high = VERTEX_COUNT;
    while (low + 1u < high) {
      let middle = (low + high) / 2u;
      if (lineStart[lineStartOffset + middle] <= index) {
        low = middle;
      } else {
        high = middle;
      }
    }
    let step = index - lineStart[lineStartOffset + low];
    var vertex = low;
    if (step != 0u) {
      vertex = vertexNext[vertexNextOffset + low + step - 1u];
    }
    let pointId = pointIds[pointIdsOffset + vertex];
    let x = positions[positionsOffset + vertex * 2u];
    let y = positions[positionsOffset + vertex * 2u + 1u];
    let finite = pointId != ${R};
    linePositions[linePositionsOffset + index * 2u] = select(0.0, x, finite);
    linePositions[linePositionsOffset + index * 2u + 1u] = select(0.0, y, finite);
    linePoint[linePointOffset + index] = pointId;
  }`}));let ve=e(t,`${n}-line-importance`,`float32`,D),ye=O(`line-keep`,D),be=O(`selection-ids`,D),xe=O(`selection-count`,1),Se=O(`selection-overflow`,1),Ce={id:`${n}-arcs`,spatialContext:this.spatialContext,positions:ge,lineOffsets:X,importance:ve,maximumIterations:c.maximumIterations,parameters:c.parameters,output:{ids:be,outputMask:ye,status:{count:xe,overflow:Se,...m.status.converged?{converged:m.status.converged}:{}}}};I.push(...new w(Ce).getCommandNodes(t));let Z=O(`keep-point`,h);I.push(a(t,{id:`${n}-keep-point-clear`,operation:L,view:Z,type:`u32`,value:`0u`}),i(t,{id:`${n}-mark-junctions`,operation:L,variant:`mark-junctions`,bindings:[{name:`arcFlags`,view:q,type:`u32`,access:`read`},{name:`pointIds`,view:V,type:`u32`,access:`read`},{name:`vertexPrev`,view:F,type:`u32`,access:`read`},{name:`edgePartner`,view:K,type:`u32`,access:`read`},{name:`keepPoint`,view:Z,type:`atomic<u32>`,access:`read_write`}],invocationCount:h,declarations:`const KEEP_BOUNDARY: bool = ${c.simplifyBoundary===!1};`,body:`let pointId = pointIds[pointIdsOffset + index];
  let previous = vertexPrev[vertexPrevOffset + index] & 0x7fffffffu;
  let isBoundary = KEEP_BOUNDARY && (edgePartner[edgePartnerOffset + index] == ${R} ||
    edgePartner[edgePartnerOffset + previous] == ${R});
  if (((arcFlags[arcFlagsOffset + index] & 2u) != 0u || isBoundary) && pointId != ${R}) {
    atomicMax(&keepPoint[keepPointOffset + pointId], 1u);
  }`}),i(t,{id:`${n}-mark-arcs`,operation:L,variant:`mark-arcs`,bindings:[{name:`lineKeep`,view:ye,type:`u32`,access:`read`},{name:`linePoint`,view:_e,type:`u32`,access:`read`},{name:`trackOffsets`,view:X,type:`u32`,access:`read`},{name:`keepPoint`,view:Z,type:`atomic<u32>`,access:`read_write`}],invocationCount:D,declarations:`const VERTEX_COUNT: u32 = ${h}u;`,body:`let pointId = linePoint[linePointOffset + index];
  if (index < trackOffsets[trackOffsetsOffset + VERTEX_COUNT] && lineKeep[lineKeepOffset + index] != 0u &&
      pointId != ${R}) {
    atomicMax(&keepPoint[keepPointOffset + pointId], 1u);
  }`}));let Q=c.topologyIterationCount??se;if(I.push(...N(t,{id:n,positions:l,ringOffsets:d,vertexPolygon:M,pointIds:V,keepPoint:Z,vertexCount:h,ringCount:v})),Q===0&&m.topologyStatistics&&I.push(a(t,{id:`${n}-topology-stats-zero`,operation:L,view:m.topologyStatistics,type:`u32`,value:`0u`})),Q>0){let r=O(`topology-work`,5),o=O(`owned-vertex`,h),s=c.topologyPairCapacity??Math.max(256,4*h);I.push(a(t,{id:`${n}-topology-stats-clear`,operation:L,view:r,type:`u32`,value:`0u`}),i(t,{id:`${n}-owned-vertex`,operation:L,variant:`owned-vertex`,bindings:[{name:`vertexPolygon`,view:M,type:`u32`,access:`read`},{name:`edgePartner`,view:K,type:`u32`,access:`read`},{name:`ownedVertex`,view:o,type:`u32`,access:`read_write`}],invocationCount:h,body:`let polygon = vertexPolygon[vertexPolygonOffset + index];
  let partner = edgePartner[edgePartnerOffset + index];
  ownedVertex[ownedVertexOffset + index] =
    select(0u, select(0u, 1u, partner == ${R} || polygon < partner), polygon != ${R});`}));let u=O(`sweep-segment-table`,h*8),g=e(t,`${n}-sweep-minima`,`float32x2`,h),_=e(t,`${n}-sweep-maxima`,`float32x2`,h);I.push(T(t,{id:`${n}-sweep-segment-table`,operation:L,geometry:{kind:`polygons`,positions:l,ringOffsets:d,polygonOffsets:f,featureOffsets:p},table:u,minima:g,maxima:_}));let{bvh:b,nodes:x}=ee(t,{id:`${n}-sweep`,operation:L,minima:g,maxima:_,leafCapacity:y(h),spatialSort:h>=le});I.push(...x);for(let e=0;e<=Q;e++){let i=e===0,a=e===Q;I.push(...ae(t,{id:`${n}-round-${e}`,positions:l,ringOffsets:d,polygonOffsets:f,featureOffsets:p,pointIds:V,vertexNext:P,ownedVertex:o,keepPoint:Z,sweepBVH:{nodeMinima:b.nodeMinima,nodeMaxima:b.nodeMaxima,leafIds:b.leafIds,internalNodeCount:b.internalNodeCount},vertexCount:h,ringCount:v,pairCapacity:s,repair:!a,statsView:r,crossingSlot:i?0:a?1:ce}))}I.push(i(t,{id:`${n}-topology-fallback`,operation:L,variant:`topology-fallback`,bindings:[{name:`workStats`,view:r,type:`u32`,access:`read`},{name:`keepPoint`,view:Z,type:`u32`,access:`read_write`}],invocationCount:h,body:`if (workStats[workStatsOffset + 3u] != 0u) {
    keepPoint[keepPointOffset + index] = 1u;
  }`})),m.topologyStatistics&&I.push(i(t,{id:`${n}-topology-stats-copy`,operation:L,variant:`topology-stats-copy`,bindings:[{name:`workStats`,view:r,type:`u32`,access:`read`},{name:`topologyStatistics`,view:m.topologyStatistics,type:`u32`,access:`read_write`}],invocationCount:z,body:`topologyStatistics[topologyStatisticsOffset + index] = workStats[workStatsOffset + index];`}))}let $=m.outputMask??O(`keep-mask`,h),we=O(`keep-rank`,h);return I.push(ne(t,`${n}-keep-mask`,V,Z,$),...new r({id:`${n}-keep-rank-scan`,input:$,output:we,mode:`exclusive`}).getCommandNodes(t),re(t,{id:`${n}-emit-positions`,positions:l,keepMask:$,keepRank:we,outputPositions:m.positions,vertexCount:h}),ie(t,{id:`${n}-emit-offsets`,ringOffsets:d,keepMask:$,keepRank:we,outputRingOffsets:m.ringOffsets,overflow:m.status.overflow,requiredCount:m.status.requiredCount,vertexCount:h,ringCount:v,capacity:x})),m.status.uncertainCount&&I.push(...E(t,{id:`${n}-snap-range`,operation:L,positions:l,ringOffsets:d,snapTolerance:C,uncertainCount:m.status.uncertainCount})),I}};export{B as t};