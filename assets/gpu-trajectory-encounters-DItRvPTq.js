import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,t as n}from"./trajectory-counts-wgsl-CVOZcx6G.js";import{a as r,i,n as a,r as o}from"./trajectory-binding-validation-wnXxmVgH.js";import{o as s}from"./common-BvC4CAOY.js";import{S as c,a as l,b as u,h as d}from"./spatial-context-DmS4L1rK.js";import{d as f,n as p,r as m}from"./construction-snapshot-DoJVhTks.js";import{t as h}from"./gpu-compaction-By9Qv3eQ.js";import{t as g}from"./gpu-grid-index-_DhdjU3a.js";import{t as _}from"./gpu-sort-DJW-ayr2.js";import{d as v,r as y,s as b,u as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as S,D as ee,N as C,O as w,_ as T,b as E,j as D,s as te,w as O,x as k,y as A}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as j}from"./gpu-grid-coordinate-DwQPYH7E.js";import{t as M}from"./geodesic-wgsl-BfTTZBab.js";import{p as N}from"./wgsl-common-BKrfDSni.js";import{r as P}from"./spatial-join-passes-vQPcJvPO.js";import{r as F}from"./trajectory-common-pdQAJP1C.js";var I=`GPUTrajectoryEncounters`;function L(e){let[t,n,r,i]=e.bounds.map(x);return`const TRACK_COUNT: u32 = ${e.trackCount}u;
const BUCKET_COUNT: u32 = ${e.bucketCount}u;
const HIT_CAPACITY: u32 = ${e.hitCapacity}u;
const PAIR_CAPACITY: u32 = ${e.pairCapacity}u;
const COLUMNS: u32 = ${e.columns}u;
const ROWS: u32 = ${e.rows}u;
const MINIMUM_X: f32 = ${t};
const MINIMUM_Y: f32 = ${n};
const MAXIMUM_X: f32 = ${r};
const MAXIMUM_Y: f32 = ${i};
const CELL_SIZE: f32 = ${x(e.geodesic?e.geodesic.maximumDistance:e.cellSize)};`}function R(e,t){let n=[{name:`samples`,view:t.samples,type:`f32`,access:`read`}];return t.trackValid&&n.push({name:`trackValid`,view:t.trackValid,type:`u32`,access:`read`}),n.push({name:`positions`,view:t.positions,type:`f32`,access:`read_write`}),b(e,{id:t.id,operation:I,variant:`positions`,bindings:n,invocationCount:t.shape.trackCount*t.shape.bucketCount,declarations:`${t.shape.geodesic?.wrapColumns?N:``}
${L(t.shape)}`,body:`let track = index / BUCKET_COUNT;
  let bucket = index % BUCKET_COUNT;
  var x = samples[samplesOffset + index * 2u];
  var y = samples[samplesOffset + index * 2u + 1u];
  ${t.trackValid?`if (trackValid[trackValidOffset + track] == 0u) {
    // A runtime expression keeps the quiet-NaN bit pattern out of const evaluation.
    x = bitcast<f32>(0x7fc00000u | (index & 0u));
    y = x;
  }`:``}
  ${t.shape.geodesic?.wrapColumns?`// Unwrapped longitudes (for example from a segment across the antimeridian) fold into [-180, 180].
  if (isFiniteValue(x)) {
    x = x - 360.0 * round(x / 360.0);
  }`:``}
  positions[positionsOffset + index * 3u] = x;
  positions[positionsOffset + index * 3u + 1u] = y;
  positions[positionsOffset + index * 3u + 2u] = f32(bucket) + 0.5;`})}function z(e,n){return b(e,{id:n.id,operation:I,variant:`scan`,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`cellOffsets`,view:n.cellOffsets,type:`u32`,access:`read`},{name:`objectIds`,view:n.objectIds,type:`u32`,access:`read`},{name:`distance`,view:n.distance,type:`f32`,access:`read`},{name:`state`,view:n.state,type:`atomic<u32>`,access:`read_write`},{name:`hitPairs`,view:n.hitPairs,type:`u32`,access:`read_write`},{name:`hitBuckets`,view:n.hitBuckets,type:`u32`,access:`read_write`},{name:`hitDistances`,view:n.hitDistances,type:`f32`,access:`read_write`}],invocationCount:n.shape.trackCount*n.shape.bucketCount,declarations:`${t}
${P}
${n.shape.geodesic?M:``}
${L(n.shape)}
// Use the builder's public rule, including its extreme-domain overflow guard.
${j}
// Expand the builder's cell by the search radius in cell units and a rounding bound.
// No padding term depends on the absolute world coordinate. Wrapped cells are deduplicated below.
fn getEncounterAxisRange(value: f32, reach: f32, minimum: f32, maximum: f32, size: u32) -> vec2u {
  let center = getCoordinate(value, minimum, maximum, size);
  var scaledValue = value;
  var scaledMinimum = minimum;
  var scaledMaximum = maximum;
  var scaledReach = reach;
  if (minimum < 0.0 && maximum > 3.402823466e+38 + minimum) {
    let scale = max(abs(minimum), abs(maximum));
    scaledValue = value / scale;
    scaledMinimum = minimum / scale;
    scaledMaximum = maximum / scale;
    scaledReach = reach / scale;
  }
  let width = scaledMaximum - scaledMinimum;
  // A conservative 64 f32 epsilons per cell count allow the optional rescaling divisions,
  // subtraction, division (2.5 ULP) and multiplication across both coordinates and radius.
  // Small grids need one padding cell, regardless of their origin or coordinate precision.
  let padding = max(1u, u32(ceil(f32(size) * 0.00000762939453125)));
  let radius = min(size, u32(min(f32(size), ceil(scaledReach / width * f32(size)))) + padding);
  let outsideCells = max(scaledMinimum - scaledValue, scaledValue - scaledMaximum) / width * f32(size);
  if (outsideCells > f32(radius)) { return vec2u(1u, 0u); }
  return vec2u(center - min(center, radius), center + min(size - 1u - center, radius));
}`,body:`let track = index / BUCKET_COUNT;
  let bucket = index % BUCKET_COUNT;
  let x = positions[positionsOffset + index * 3u];
  let y = positions[positionsOffset + index * 3u + 1u];
  if (!isFiniteValue(x) || !isFiniteValue(y)) { return; }
  if (x < MINIMUM_X || x > MAXIMUM_X || y < MINIMUM_Y || y > MAXIMUM_Y) { return; }
  let searchDistance = distance[distanceOffset];
  if (!(searchDistance >= 0.0)) { return; }
  let limit = min(searchDistance, CELL_SIZE);
  let reach = ${n.shape.geodesic?x(n.shape.cellSize):`limit`};
  let candidateRows = getEncounterAxisRange(y, reach, MINIMUM_Y, MAXIMUM_Y, ROWS);
  let primaryColumns = getEncounterAxisRange(x, reach, MINIMUM_X, MAXIMUM_X, COLUMNS);
  ${n.shape.geodesic?.wrapColumns?`let negativeColumns = getEncounterAxisRange(x - 360.0, reach, MINIMUM_X, MAXIMUM_X, COLUMNS);
  let positiveColumns = getEncounterAxisRange(x + 360.0, reach, MINIMUM_X, MAXIMUM_X, COLUMNS);`:``}
  // Great-circle maximumDistance guarantees angular reach <= cellSize in both axes.
  // The three longitude images cover periodic bounds; no image/cell is visited twice.
  for (var image = 0u; image < ${n.shape.geodesic?.wrapColumns?3:1}u; image++) {
    var candidateColumns = primaryColumns;
    ${n.shape.geodesic?.wrapColumns?`if (image == 1u) { candidateColumns = negativeColumns; }
    if (image == 2u) { candidateColumns = positiveColumns; }`:``}
    for (var neighborRow = candidateRows.x; neighborRow <= candidateRows.y; neighborRow++) {
      for (var neighborColumn = candidateColumns.x; neighborColumn <= candidateColumns.y; neighborColumn++) {
    ${n.shape.geodesic?.wrapColumns?`if (image > 0u && neighborColumn >= primaryColumns.x && neighborColumn <= primaryColumns.y) { continue; }
    if (image > 1u && neighborColumn >= negativeColumns.x && neighborColumn <= negativeColumns.y) { continue; }`:``}
    let cell = (bucket * ROWS + neighborRow) * COLUMNS + neighborColumn;
    let cellBegin = cellOffsets[cellOffsetsOffset + cell];
    let cellEnd = cellOffsets[cellOffsetsOffset + cell + 1u];
    for (var entry = cellBegin; entry < cellEnd; entry++) {
      let other = objectIds[objectIdsOffset + entry];
      let otherTrack = other / BUCKET_COUNT;
      if (otherTrack <= track) { continue; }
      ${n.shape.geodesic&&!n.shape.geodesic.wrapColumns?`// A partial-longitude domain excludes paths across the antimeridian.
      if (abs(positions[positionsOffset + other * 3u] - x) > 180.0) { continue; }`:``}
      ${n.shape.geodesic?`let separation = geodesicHaversineDistance(
        vec2<f32>(x, y),
        vec2<f32>(positions[positionsOffset + other * 3u], positions[positionsOffset + other * 3u + 1u]),
        ${x(n.shape.geodesic.radius)}
      );`:`let offset = vec2f(
        positions[positionsOffset + other * 3u] - x,
        positions[positionsOffset + other * 3u + 1u] - y
      );
      let separation = length(offset);`}
      if (separation <= limit) {
        let slot = reserveTrajectoryCount();
        if (slot < HIT_CAPACITY) {
          hitPairs[hitPairsOffset + slot * 2u] = min(track, otherTrack);
          hitPairs[hitPairsOffset + slot * 2u + 1u] = max(track, otherTrack);
          hitBuckets[hitBucketsOffset + slot] = bucket;
          hitDistances[hitDistancesOffset + slot] = separation;
        }
      }
    }
      }
    }
  }`})}function B(e,t){return b(e,{id:t.id,operation:I,variant:`clear`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read_write`}],invocationCount:1,body:`state[stateOffset] = 0u;`})}function V(e,t){let n=[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`hitPairs`,view:t.hitPairs,type:`u32`,access:`read`}],r;if(t.variant===`bucket`)n.push({name:`hitBuckets`,view:t.hitBuckets,type:`u32`,access:`read`},{name:`identity`,view:t.identity,type:`u32`,access:`read_write`}),r=`identity[identityOffset + index] = index;
  keys[keysOffset + index] = select(0u, hitBuckets[hitBucketsOffset + index], index < activeCount);`;else{n.push({name:`order`,view:t.order,type:`u32`,access:`read`});let e=+(t.variant===`partner`);r=`let slot = order[orderOffset + index];
  keys[keysOffset + index] = select(${t.variant===`partner`?`0u`:`TRACK_COUNT`}, hitPairs[hitPairsOffset + slot * 2u + ${e}u], slot < activeCount);`}return n.push({name:`keys`,view:t.keys,type:`u32`,access:`read_write`}),b(e,{id:t.id,operation:I,variant:`sort-key-${t.variant}`,bindings:n,invocationCount:t.shape.hitCapacity,declarations:L(t.shape),body:`let activeCount = min(state[stateOffset], HIT_CAPACITY);
  ${r}`})}function ne(e,t){let{bits:n}=t;return b(e,{id:t.id,operation:I,variant:`sort-key-composite`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`hitPairs`,view:t.hitPairs,type:`u32`,access:`read`},{name:`hitBuckets`,view:t.hitBuckets,type:`u32`,access:`read`},{name:`identity`,view:t.identity,type:`u32`,access:`read_write`},{name:`keys`,view:t.keys,type:`u32`,access:`read_write`}],invocationCount:t.shape.hitCapacity,declarations:`${L(t.shape)}
const PARTNER_SHIFT: u32 = ${n.bucket}u;
const TRACK_SHIFT: u32 = ${n.bucket+n.partner}u;`,body:`let activeCount = min(state[stateOffset], HIT_CAPACITY);
  identity[identityOffset + index] = index;
  var key = TRACK_COUNT << TRACK_SHIFT;
  if (index < activeCount) {
    key = (hitPairs[hitPairsOffset + index * 2u] << TRACK_SHIFT)
      | (hitPairs[hitPairsOffset + index * 2u + 1u] << PARTNER_SHIFT)
      | hitBuckets[hitBucketsOffset + index];
  }
  keys[keysOffset + index] = key;`})}function re(e,t){if(t.composite){let{sortedKeys:n,sortedTracks:r,bits:i}=t.composite;return b(e,{id:t.id,operation:I,variant:`sorted-hits-composite`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`order`,view:t.order,type:`u32`,access:`read`},{name:`sortedKeys`,view:n,type:`u32`,access:`read`},{name:`hitDistances`,view:t.hitDistances,type:`f32`,access:`read`},{name:`sortedTracks`,view:r,type:`u32`,access:`read_write`},{name:`sortedPartners`,view:t.sortedPartners,type:`u32`,access:`read_write`},{name:`sortedBuckets`,view:t.sortedBuckets,type:`u32`,access:`read_write`},{name:`sortedDistances`,view:t.sortedDistances,type:`f32`,access:`read_write`}],invocationCount:t.shape.hitCapacity,declarations:`${L(t.shape)}
const BUCKET_MASK: u32 = ${2**i.bucket-1>>>0}u;
const PARTNER_MASK: u32 = ${2**i.partner-1>>>0}u;
const PARTNER_SHIFT: u32 = ${i.bucket}u;
const TRACK_SHIFT: u32 = ${i.bucket+i.partner}u;`,body:`if (index >= min(state[stateOffset], HIT_CAPACITY)) {
    sortedTracks[sortedTracksOffset + index] = 0xffffffffu;
    sortedPartners[sortedPartnersOffset + index] = 0xffffffffu;
    sortedBuckets[sortedBucketsOffset + index] = 0xffffffffu;
    sortedDistances[sortedDistancesOffset + index] = 0.0;
    return;
  }
  let key = sortedKeys[sortedKeysOffset + index];
  sortedTracks[sortedTracksOffset + index] = key >> TRACK_SHIFT;
  sortedPartners[sortedPartnersOffset + index] = (key >> PARTNER_SHIFT) & PARTNER_MASK;
  sortedBuckets[sortedBucketsOffset + index] = key & BUCKET_MASK;
  sortedDistances[sortedDistancesOffset + index] = hitDistances[hitDistancesOffset + order[orderOffset + index]];`})}let n=t.hitPairs,r=t.hitBuckets;return b(e,{id:t.id,operation:I,variant:`sorted-hits`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`order`,view:t.order,type:`u32`,access:`read`},{name:`hitPairs`,view:n,type:`u32`,access:`read`},{name:`hitBuckets`,view:r,type:`u32`,access:`read`},{name:`hitDistances`,view:t.hitDistances,type:`f32`,access:`read`},{name:`sortedPartners`,view:t.sortedPartners,type:`u32`,access:`read_write`},{name:`sortedBuckets`,view:t.sortedBuckets,type:`u32`,access:`read_write`},{name:`sortedDistances`,view:t.sortedDistances,type:`f32`,access:`read_write`}],invocationCount:t.shape.hitCapacity,declarations:L(t.shape),body:`if (index >= min(state[stateOffset], HIT_CAPACITY)) {
    sortedPartners[sortedPartnersOffset + index] = 0xffffffffu;
    sortedBuckets[sortedBucketsOffset + index] = 0xffffffffu;
    sortedDistances[sortedDistancesOffset + index] = 0.0;
    return;
  }
  let slot = order[orderOffset + index];
  sortedPartners[sortedPartnersOffset + index] = hitPairs[hitPairsOffset + slot * 2u + 1u];
  sortedBuckets[sortedBucketsOffset + index] = hitBuckets[hitBucketsOffset + slot];
  sortedDistances[sortedDistancesOffset + index] = hitDistances[hitDistancesOffset + slot];`})}function ie(e,t){return b(e,{id:t.id,operation:I,variant:`run-flags`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`sortedTracks`,view:t.sortedTracks,type:`u32`,access:`read`},{name:`sortedPartners`,view:t.sortedPartners,type:`u32`,access:`read`},{name:`flags`,view:t.flags,type:`u32`,access:`read_write`},{name:`rowIds`,view:t.rowIds,type:`u32`,access:`read_write`}],invocationCount:t.shape.hitCapacity,declarations:L(t.shape),body:`rowIds[rowIdsOffset + index] = index;
  var isStart = index < min(state[stateOffset], HIT_CAPACITY);
  if (isStart && index > 0u) {
    isStart = sortedTracks[sortedTracksOffset + index] != sortedTracks[sortedTracksOffset + index - 1u]
      || sortedPartners[sortedPartnersOffset + index] != sortedPartners[sortedPartnersOffset + index - 1u];
  }
  flags[flagsOffset + index] = select(0u, 1u, isStart);`})}function ae(e,t){let n=[],r=L(t.shape),i=`let isLive = index < min(runCount[runCountOffset], PAIR_CAPACITY);
  let start = select(0u, runStarts[runStartsOffset + index], isLive);`;if(n.push(b(e,{id:`${t.id}-identity`,operation:I,variant:`reduce-identity`,bindings:[{name:`runStarts`,view:t.runStarts,type:`u32`,access:`read`},{name:`runCount`,view:t.runCount,type:`u32`,access:`read`},{name:`sortedTracks`,view:t.sortedTracks,type:`u32`,access:`read`},{name:`sortedPartners`,view:t.sortedPartners,type:`u32`,access:`read`},{name:`ids`,view:t.ids,type:`u32`,access:`read_write`},...t.partners?[{name:`partners`,view:t.partners,type:`u32`,access:`read_write`}]:[]],invocationCount:t.shape.pairCapacity,declarations:r,body:`${i}
  ids[idsOffset + index] = select(0xffffffffu, sortedTracks[sortedTracksOffset + start], isLive);
  ${t.partners?`partners[partnersOffset + index] = select(0xffffffffu, sortedPartners[sortedPartnersOffset + start], isLive);`:``}`})),t.firstBuckets||t.minimumDistances||t.bucketCounts){let a=[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`runStarts`,view:t.runStarts,type:`u32`,access:`read`},{name:`runCount`,view:t.runCount,type:`u32`,access:`read`},{name:`sortedBuckets`,view:t.sortedBuckets,type:`u32`,access:`read`},{name:`sortedDistances`,view:t.sortedDistances,type:`f32`,access:`read`}];for(let[e,n]of[[`firstBuckets`,t.firstBuckets],[`minimumDistances`,t.minimumDistances],[`bucketCounts`,t.bucketCounts]])n&&a.push({name:e,view:n,type:e===`minimumDistances`?`f32`:`u32`,access:`read_write`});n.push(b(e,{id:`${t.id}-statistics`,operation:I,variant:`reduce-statistics`,bindings:a,invocationCount:t.shape.pairCapacity,declarations:r,body:`${i}
  let hitTotal = min(state[stateOffset], HIT_CAPACITY);
  var end = start;
  if (isLive) {
    end = hitTotal;
    // Run boundaries belong to the complete hit scratch, even when output pairs are truncated.
    if (index + 1u < runCount[runCountOffset]) { end = runStarts[runStartsOffset + index + 1u]; }
  }
  // Hits of one pair are in bucket order, so the run start is the first encounter.
  var minimumDistance = sortedDistances[sortedDistancesOffset + start];
  for (var hit = start + 1u; hit < end; hit++) {
    minimumDistance = min(minimumDistance, sortedDistances[sortedDistancesOffset + hit]);
  }
  ${t.firstBuckets?`firstBuckets[firstBucketsOffset + index] = select(0xffffffffu, sortedBuckets[sortedBucketsOffset + start], isLive);`:``}
  ${t.minimumDistances?`minimumDistances[minimumDistancesOffset + index] = select(0.0, minimumDistance, isLive);`:``}
  ${t.bucketCounts?`bucketCounts[bucketCountsOffset + index] = select(0u, end - start, isLive);`:``}`}))}return t.firstTimes&&t.bucketTimes&&t.firstBuckets&&n.push(b(e,{id:`${t.id}-first-times`,operation:I,variant:`first-times`,bindings:[{name:`firstBuckets`,view:t.firstBuckets,type:`u32`,access:`read`},{name:`bucketTimes`,view:t.bucketTimes,type:`f32`,access:`read`},{name:`firstTimes`,view:t.firstTimes,type:`f32`,access:`read_write`}],invocationCount:t.shape.pairCapacity,declarations:r,body:`let bucket = firstBuckets[firstBucketsOffset + index];
  firstTimes[firstTimesOffset + index] = select(0.0, bucketTimes[bucketTimesOffset + min(bucket, BUCKET_COUNT - 1u)], bucket < BUCKET_COUNT);`})),n}function oe(e,t){return b(e,{id:t.id,operation:I,variant:`overflow`,bindings:[{name:`state`,view:t.state,type:`u32`,access:`read`},{name:`flag`,view:t.flag,type:`u32`,access:`read_write`}],invocationCount:1,declarations:L(t.shape),body:`flag[flagOffset] = select(0u, 1u, state[stateOffset] > HIT_CAPACITY);`})}function H(e,t){return b(e,{id:t.id,operation:I,variant:t.isWordMode?`clock-bucket-times-words`:`clock-bucket-times`,bindings:[{name:`clockParameters`,view:t.clock,type:t.isWordMode?`u32`:`f32`,access:`read`},{name:`bucketTimes`,view:t.bucketTimes,type:`f32`,access:`read_write`}],invocationCount:t.bucketCount,body:`let step = ${t.isWordMode?`bitcast<f32>(clockParameters[clockParametersOffset + 3u])`:`clockParameters[clockParametersOffset + 1u]`};
  bucketTimes[bucketTimesOffset + index] = f32(index) * step;`})}var U=[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`complete`],W=`GPUTrajectoryEncounters`;function G(t,n){e(t,typeof n==`object`&&!!n,`output.hits must supply three packed uint32 columns`);let r=p(n,[`leftRows`,`rightRows`,`buckets`,`status`]);return e(t,r.status!=null&&typeof r.status==`object`,`output.hits.status must supply five uint32 scalars`),Object.freeze({...r,status:m(t,r.status,U,`output.hits.status`)})}function K(e,t){let i={"output.hits.leftRows":t.leftRows,"output.hits.rightRows":t.rightRows,"output.hits.buckets":t.buckets},a=Object.fromEntries(U.map(e=>[`output.hits.status.${e}`,t.status[e]])),o={id:e,contributor:W};for(let[n,r]of Object.entries(i))D(r,[`uint32`],o,n),C(e,n,r,t.leftRows.length);T(e,`output.hits.leftRows.length`,t.leftRows.length,0,n);for(let[t,n]of Object.entries(a))D(n,[`uint32`],o,t),C(e,t,n,1);r(e,[i,a])}function se(e,t){let{id:n,state:r,gridOverflow:i,sortedTracks:a,sortedPartners:o,sortedBuckets:s,output:c}=t,{leftRows:l,rightRows:u,buckets:d,status:f}=c,p=l.length,m=a.length,h=[];return p>0&&h.push(b(e,{id:`${n}-hit-rows`,operation:W,variant:`publish-hit-rows`,bindings:[v(`state`,r),v(`sortedTracks`,a),v(`sortedPartners`,o),v(`sortedBuckets`,s),v(`leftRows`,l,`read_write`),v(`rightRows`,u,`read_write`),v(`buckets`,d,`read_write`)],invocationCount:Math.min(p,m),body:`if (index >= state[stateOffset]) { return; }
  leftRows[leftRowsOffset + index] = sortedTracks[sortedTracksOffset + index];
  rightRows[rightRowsOffset + index] = sortedPartners[sortedPartnersOffset + index];
  buckets[bucketsOffset + index] = sortedBuckets[sortedBucketsOffset + index];`})),h.push(b(e,{id:`${n}-hit-status`,operation:W,variant:`publish-hit-status`,bindings:[v(`state`,r),v(`gridOverflow`,i),v(`countOut`,f.count,`read_write`),v(`requiredCountOut`,f.requiredCount,`read_write`),v(`overflowOut`,f.overflow,`read_write`),v(`candidateOverflowOut`,f.candidateOverflow,`read_write`),v(`completeOut`,f.complete,`read_write`)],invocationCount:1,body:`let observedCount = state[stateOffset];
  let retainedCount = min(observedCount, ${m}u);
  let candidateLoss = observedCount > ${m}u || gridOverflow[gridOverflowOffset] != 0u;
  let outputLoss = retainedCount > ${p}u;
  countOut[countOutOffset] = min(retainedCount, ${p}u);
  requiredCountOut[requiredCountOutOffset] = retainedCount;
  overflowOut[overflowOutOffset] = u32(outputLoss);
  candidateOverflowOut[candidateOverflowOutOffset] = u32(candidateLoss);
  completeOut[completeOutOffset] = u32(!candidateLoss && !outputLoss);`})),h}var q=Object.freeze({...l,measure:`distance`}),J=`GPUTrajectoryEncounters`,Y=class{id;props;columns;rows;spatialContext;maximumDistance;geodesic;constructor(e){let t=p(e,[`id`,`spatialContext`,`samples`,`trackCount`,`bucketCount`,`mask`,`distance`,`cellSize`,`bounds`,`hitCapacity`,`output`,`bucketTimes`]);this.id=t.id??`trajectory-encounters`;let i=p(t.output,[`pairs`,`hits`,`status`]),a=i.hits===void 0?void 0:G(this.id,i.hits),l=Object.freeze({...t,output:Object.freeze({...i,hits:a})});this.props=l;let{id:f}=this;this.spatialContext=u(f,l.spatialContext,q);let m=d(this.spatialContext);T(f,`trackCount`,l.trackCount),T(f,`bucketCount`,l.bucketCount),T(f,`hitCapacity`,l.hitCapacity,1,n);let h=l.trackCount*l.bucketCount;if(h>=2147483647)throw Error(`${f} trackCount * bucketCount must be below 2^31`);if(D(l.samples,[`float32x2`],`${f} samples`),l.samples.length!==h)throw Error(`${f} samples length must equal trackCount * bucketCount`);if(l.mask&&(D(l.mask,[`uint32`],`${f} mask`),l.mask.length!==l.trackCount))throw Error(`${f} mask length must equal trackCount`);if(D(l.distance,[`float32`],`${f} distance`),l.distance.length<1)throw Error(`${f} distance must contain one float32 row`);if(!(Number.isFinite(Math.fround(l.cellSize))&&Math.fround(l.cellSize)>0))throw Error(`${f} cellSize must be a positive finite number`);let[g,_,v,y]=l.bounds;if(E(f,l.bounds,`bounds`),l.bounds.forEach((e,t)=>k(f,`bounds[${t}]`,e)),!(Math.fround(g)<Math.fround(v))||!(Math.fround(_)<Math.fround(y)))throw Error(`${f} bounds collapse in float32`);if(m===void 0)this.maximumDistance=l.cellSize;else{let e=Math.max(Math.abs(_),Math.abs(y));if(g<-180||v>180||e>=90)throw Error(`${f} great-circle bounds need longitudes within [-180, 180] and latitudes within (-90, 90)`);let t=g===-180&&v===180;if(l.cellSize>=(t?120:90))throw Error(`${f} great-circle cellSize must be below ${t?120:90} degrees`);let n=s(l.cellSize),r=s(e),i=Math.asin(Math.sin(n)*Math.cos(r));this.maximumDistance=m*i*(1-1e-6),this.geodesic={radius:m,maximumDistance:this.maximumDistance,wrapColumns:t}}c(`GPUTrajectoryEncounters`,this.spatialContext,this.maximumDistance),this.columns=Math.max(1,Math.floor((Math.fround(v)-Math.fround(g))/l.cellSize)),this.rows=Math.max(1,Math.floor((Math.fround(y)-Math.fround(_))/l.cellSize));let{pairs:b,status:x}=l.output;if(A(f,b),D(x.candidateOverflow,[`uint32`],`${f} status.candidateOverflow`),x.candidateOverflow.length<1)throw Error(`${f} status.candidateOverflow must hold one row`);let S=b.ids.length;for(let[e,t,n]of[[`partners`,b.partners,`uint32`],[`firstBuckets`,b.firstBuckets,`uint32`],[`minimumDistances`,b.minimumDistances,`float32`],[`bucketCounts`,b.bucketCounts,`uint32`],[`firstTimes`,b.firstTimes,`float32`]])if(t&&(D(t,[n],`${f} pairs.${e}`),t.length!==S))throw Error(`${f} pairs.${e} length must equal the capacity`);if(b.firstTimes&&!(l.bucketTimes&&b.firstBuckets))throw Error(`${f} pairs.firstTimes requires bucketTimes and pairs.firstBuckets`);if(l.bucketTimes&&(D(l.bucketTimes,[`float32`],`${f} bucketTimes`),l.bucketTimes.length!==l.bucketCount))throw Error(`${f} bucketTimes length must equal bucketCount`);a&&K(f,a),o(this.id,this.props.output),r(f,[{ids:b.ids,partners:b.partners},{firstBuckets:b.firstBuckets,minimumDistances:b.minimumDistances,bucketCounts:b.bucketCounts},{...b.status}]),O(f,[b.firstTimes],[b.firstBuckets]),O(f,[b.ids,b.status.count,b.status.overflow,b.status.candidateOverflow,b.status.requiredCount,x.candidateOverflow,b.partners,b.firstBuckets,b.minimumDistances,b.bucketCounts,b.firstTimes,...a?[a.leftRows,a.rightRows,a.buckets,...Object.values(a.status)]:[]],[l.samples,l.mask,l.distance,l.bucketTimes])}getCommandNodes(e){a(e,this.id,this.props);let{id:t,props:n,columns:r,rows:o}=this,{pairs:s,hits:c,status:l}=n.output;ee(t,e,[n.samples,n.mask,n.distance,n.bucketTimes,s.ids,s.status.count,s.status.overflow,s.status.candidateOverflow,s.status.requiredCount,l.candidateOverflow,s.partners,s.firstBuckets,s.minimumDistances,s.bucketCounts,s.firstTimes]),w(t,`columns x rows x bucketCount`,r*o*n.bucketCount,te(e.device));let u=n.bounds.map(Math.fround),d={trackCount:n.trackCount,bucketCount:n.bucketCount,hitCapacity:n.hitCapacity,pairCapacity:s.ids.length,columns:r,rows:o,bounds:u,cellSize:n.cellSize,geodesic:this.geodesic},p=n.trackCount*n.bucketCount,m=n.hitCapacity;i(e,t,{"sample positions":p*12,"hit pairs":m*8,"cell offsets":(r*o*n.bucketCount+1)*4,"sort histograms":16*Math.ceil(Math.max(p,m)/256)*4});let v=(n,r)=>f(e,`${t}-${n}`,`uint32`,Math.max(r,1)),x=(n,r)=>f(e,`${t}-${n}`,`float32`,Math.max(r,1)),C=[],T=f(e,`${t}-positions`,`float32x3`,p);S(e.device,t,`cell-offsets`,(r*o*n.bucketCount+1)*4,`raise cellSize or lower bucketCount`);let E=v(`cell-offsets`,r*o*n.bucketCount+1),D=v(`object-ids`,p),O=v(`grid-count`,1),k=v(`grid-overflow`,1),A=v(`state`,1),j=f(e,`${t}-hit-pairs`,`uint32x2`,m),M=v(`hit-buckets`,m),N=x(`hit-distances`,m);C.push(R(e,{id:`${t}-positions`,shape:d,samples:n.samples,trackValid:n.mask,positions:T}),...new g({id:`${t}-grid`,positions:T,gridSize:[r,o,n.bucketCount],bounds:[u[0],u[1],0,u[2],u[3],n.bucketCount],cellOffsets:E,objectIds:D,count:O,overflow:k}).getCommandNodes(e),B(e,{id:`${t}-clear`,state:A}),z(e,{id:`${t}-scan`,shape:d,positions:T,cellOffsets:E,objectIds:D,distance:n.distance,state:A,hitPairs:j,hitBuckets:M,hitDistances:N}));let P={track:F(n.trackCount),partner:F(n.trackCount-1),bucket:F(n.bucketCount-1)},I=P.track+P.partner+P.bucket<=32,L=v(`identity`,m),H=v(`sorted-tracks`,m),U=v(`order`,m),W;if(I){let n=v(`composite-keys`,m);W=v(`composite-sorted-keys`,m),C.push(ne(e,{id:`${t}-composite-keys`,shape:d,bits:P,state:A,hitPairs:j,hitBuckets:M,keys:n,identity:L}),...new _({id:`${t}-composite-sort`,keys:n,values:L,outputKeys:W,outputValues:U,keyBits:P.track+P.partner+P.bucket}).getCommandNodes(e))}else{let n=v(`bucket-keys`,m),r=v(`bucket-sorted-keys`,m),i=v(`bucket-order`,m),a=v(`partner-keys`,m),o=v(`partner-sorted-keys`,m),s=v(`partner-order`,m),c=v(`track-keys`,m);C.push(V(e,{id:`${t}-bucket-keys`,shape:d,variant:`bucket`,state:A,hitPairs:j,hitBuckets:M,keys:n,identity:L}),...new _({id:`${t}-bucket-sort`,keys:n,values:L,outputKeys:r,outputValues:i,keyBits:P.bucket}).getCommandNodes(e),V(e,{id:`${t}-partner-keys`,shape:d,variant:`partner`,state:A,order:i,hitPairs:j,keys:a}),...new _({id:`${t}-partner-sort`,keys:a,values:i,outputKeys:o,outputValues:s,keyBits:P.partner}).getCommandNodes(e),V(e,{id:`${t}-track-keys`,shape:d,variant:`track`,state:A,order:s,hitPairs:j,keys:c}),...new _({id:`${t}-track-sort`,keys:c,values:s,outputKeys:H,outputValues:U,keyBits:P.track}).getCommandNodes(e))}let G=v(`sorted-partners`,m),K=v(`sorted-buckets`,m),q=x(`sorted-distances`,m),Y=v(`run-flags`,m),X=v(`row-ids`,m),Z=v(`run-starts`,m),Q=v(`run-count`,1),$=v(`overflow-flag`,1);return C.push(re(e,{id:`${t}-sorted-hits`,shape:d,state:A,order:U,hitPairs:I?void 0:j,hitBuckets:I?void 0:M,hitDistances:N,sortedPartners:G,sortedBuckets:K,sortedDistances:q,composite:W?{sortedKeys:W,sortedTracks:H,bits:P}:void 0}),...c?se(e,{id:t,state:A,gridOverflow:k,sortedTracks:H,sortedPartners:G,sortedBuckets:K,output:c}):[],ie(e,{id:`${t}-run-flags`,shape:d,state:A,sortedTracks:H,sortedPartners:G,flags:Y,rowIds:X}),...new h({id:`${t}-runs`,input:X,flags:Y,output:Z,count:Q}).getCommandNodes(e),...ae(e,{id:`${t}-reduce`,shape:d,state:A,runStarts:Z,runCount:Q,sortedTracks:H,sortedPartners:G,sortedBuckets:K,sortedDistances:q,ids:s.ids,partners:s.partners,firstBuckets:s.firstBuckets,minimumDistances:s.minimumDistances,bucketCounts:s.bucketCounts,bucketTimes:n.bucketTimes,firstTimes:s.firstTimes}),oe(e,{id:`${t}-overflow`,shape:d,state:A,flag:$}),b(e,{id:`${t}-candidate-overflow`,operation:J,variant:`candidate-overflow`,bindings:[{name:`hitOverflow`,view:$,type:`u32`,access:`read`},{name:`gridOverflow`,view:k,type:`u32`,access:`read`},{name:`candidateOverflow`,view:l.candidateOverflow,type:`u32`,access:`read_write`}],invocationCount:1,body:`candidateOverflow[candidateOverflowOffset] =
  select(0u, 1u, hitOverflow[hitOverflowOffset] != 0u || gridOverflow[gridOverflowOffset] != 0u);`}),y(e,{id:`${t}-publish`,operation:J,requiredCount:Q,output:s,candidateOverflowSources:s.status.candidateOverflow?[l.candidateOverflow]:[]})),C}};export{G as n,H as r,Y as t};