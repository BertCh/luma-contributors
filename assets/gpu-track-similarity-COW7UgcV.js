import{t as e}from"./trajectory-location-membership-BkLK-j6u.js";import{i as t}from"./line-feature-provenance-KIOyDmdZ.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as a}from"./analysis-validation-error-CvcPbFHS.js";import{i as o,n as s,r as c}from"./trajectory-binding-validation-wnXxmVgH.js";import{a as l,b as u,h as d}from"./spatial-context-DmS4L1rK.js";import{t as f}from"./geodesic-wgsl-BfTTZBab.js";import{D as p,_ as m,j as h,w as g,x as _}from"./gpu-contributor-utils-OuVhDNj4.js";var v=`${e}
fn pointWithin(a: vec2f, b: vec2f, radius: f32) -> bool {
  return withinRadius(a, b, radius);
}`;function y(e,t,n){a(e,!t||n.every(e=>[`hausdorff`,`maximumDistance`,`symmetricSegmentPathDistance`,`pairStatus`].includes(e)),`linesA.featureOffsets / linesB.featureOffsets cannot define an ordered traversal for sequence measures; select hausdorff, maximumDistance or symmetricSegmentPathDistance, or supply explicit single-part tracks for Frechet, DTW, EDR, ERP and LCSS`)}function b(e,t,r){let a=r.featureOffsets,o=(a??r.lineOffsets).length-1;if(!a)return{offsets:r.lineOffsets,featureCount:o,nodes:[],segmentHelpers:e=>`fn segmentEnd${e}(row:u32)->vec2f{return load${e}(row+1u);}`};let s=n(e,`${t}-layout`,`uint32`,a.length+r.lineOffsets.length);return{offsets:s,featureCount:o,nodes:[i(e,{id:`${t}-layout`,operation:`GPUTrackSimilarity`,invocationCount:s.length,bindings:[{name:`features`,view:a,type:`u32`,access:`read`},{name:`parts`,view:r.lineOffsets,type:`u32`,access:`read`},{name:`output`,view:s,type:`u32`,access:`read_write`}],body:`if(index<${a.length}u){output[outputOffset+index]=parts[partsOffset+features[featuresOffset+index]];}else{output[outputOffset+index]=parts[partsOffset+index-${a.length}u];}`})],segmentHelpers:e=>`fn segmentEnd${e}(row:u32)->vec2f{
 var low=0u;var high=${r.lineOffsets.length-1}u;
 while(high-low>1u){let middle=(low+high)/2u;if(offsets${e}[offsets${e}Offset+${a.length}u+middle]<=row){low=middle;}else{high=middle;}}
 let end=offsets${e}[offsets${e}Offset+${a.length}u+low+1u];
 return load${e}(select(row,row+1u,row+1u<end));
}`}}var x=4294967295,S=`fn coupledWithin(swapped: bool, startA: u32, countA: u32, startB: u32, countB: u32, rowLong: u32, rowShort: u32, radius: f32) -> bool {
  if (swapped) { return pointWithin(densifiedPointB(startB, countB, rowLong), densifiedPointA(startA, countA, rowShort), radius); }
  return pointWithin(densifiedPointA(startA, countA, rowLong), densifiedPointB(startB, countB, rowShort), radius);
}`,C=`
fn coupledMetric(swapped: bool, startA: u32, countA: u32, startB: u32, countB: u32, rowLong: u32, rowShort: u32) -> f32 {
  if (swapped) {
    return pointMetric(densifiedPointB(startB, countB, rowLong), densifiedPointA(startA, countA, rowShort));
  }
  return pointMetric(densifiedPointA(startA, countA, rowLong), densifiedPointB(startB, countB, rowShort));
}
${S}`,w=`let infinity = 3.402823466e+38;
  let denseA = densifiedCount(countA);
  let denseB = densifiedCount(countB);
  let swapped = denseB > denseA;
  if (lane == 0u) {
    sharedLongCount = max(denseA, denseB);
    sharedShortCount = min(denseA, denseB);
  }
  // Barrier-bearing loops need bounds the compiler can prove uniform across the workgroup.
  let longCount = workgroupUniformLoad(&sharedLongCount);
  let shortCount = workgroupUniformLoad(&sharedShortCount);
  let stripCount = (longCount + LANES - 1u) / LANES;`;function T(e,t,n){return`const WORKGROUP_SIZE: u32 = ${e}u;
const LANES: u32 = ${e}u;
const BAND_RADIUS: u32 = ${n}u;
const NO_BAND: u32 = ${x}u;
var<workgroup> olderDiagonal: array<f32, ${e}>;
var<workgroup> previousDiagonal: array<f32, ${e}>;
var<workgroup> boundaryRow: array<f32, ${t}>;
var<workgroup> sharedLongCount: u32;
var<workgroup> sharedShortCount: u32;
${C}
// Sakoe-Chiba band of tslearn's sakoe_chiba_mask(sz1, sz2, radius), written in long/short roles
// (tslearn's two branches are the same rule with the roles swapped): long index l is in the band
// of short index s when s - radius <= l <= s + (longCount - shortCount) + radius.
fn isInBand(rowLong: u32, rowShort: u32, longCount: u32, shortCount: u32) -> bool {
  if (BAND_RADIUS == NO_BAND) {
    return true;
  }
  return rowLong + BAND_RADIUS >= rowShort && rowLong <= rowShort + (longCount - shortCount) + BAND_RADIUS;
}`}function E(e){return`${e}
  ${w}
  var finalValue = infinity;
  for (var strip = 0u; strip < stripCount; strip++) {
    let firstRow = strip * LANES;
    let rows = min(LANES, longCount - firstRow);
    let diagonalCount = rows + shortCount - 1u;
    olderDiagonal[lane] = infinity;
    previousDiagonal[lane] = infinity;
    workgroupBarrier();
    for (var diagonal = 0u; diagonal < diagonalCount; diagonal++) {
      var value = infinity;
      var column = 0u;
      let isActive = lane < rows && diagonal >= lane && diagonal - lane < shortCount;
      if (isActive) {
        column = diagonal - lane;
        let rowLong = firstRow + lane;
        if (isInBand(rowLong, column, longCount, shortCount)) {
          let cost = finishMetric(coupledMetric(swapped, startA, countA, startB, countB, rowLong, column));
          var up = infinity;
          var upLeft = infinity;
          var left = infinity;
          if (lane > 0u) {
            up = previousDiagonal[lane - 1u];
            upLeft = olderDiagonal[lane - 1u];
          } else if (strip > 0u) {
            up = boundaryRow[column];
            if (column > 0u) { upLeft = boundaryRow[column - 1u]; }
          }
          if (column > 0u) { left = previousDiagonal[lane]; }
          let best = min(min(up, upLeft), left);
          if (rowLong == 0u && column == 0u) {
            value = cost;
          } else if (best < infinity) {
            value = min(best + cost, infinity);
          }
        }
        if (rowLong == longCount - 1u && column == shortCount - 1u) { finalValue = value; }
      }
      workgroupBarrier();
      olderDiagonal[lane] = previousDiagonal[lane];
      previousDiagonal[lane] = value;
      if (isActive && lane == LANES - 1u) { boundaryRow[column] = value; }
      workgroupBarrier();
    }
  }
  if (!skipped && longCount > 0u && lane == (longCount - 1u) % LANES) {
    distances[distancesOffset + pair] = finalValue;
  } else if (skipped && lane == 0u && pair < PAIR_COUNT) {
    distances[distancesOffset + pair] = notANumber;
  }`}function D(e,t,n){return`const WORKGROUP_SIZE: u32 = ${e}u;
const LANES: u32 = ${e}u;
var<workgroup> olderDiagonal: array<f32, ${e}>;
var<workgroup> previousDiagonal: array<f32, ${e}>;
var<workgroup> boundaryRow: array<f32, ${t}>;
// Threshold frame is reachability (0 inside, 1 outside), including ${n?`great-circle`:`planar`} pairs.
var<workgroup> partials: array<vec4f, ${e}>;
var<workgroup> sharedLongCount: u32;
var<workgroup> sharedShortCount: u32;
var<workgroup> sharedDecision: u32;
var<workgroup> sharedReachable: u32;
var<workgroup> reachableCounter: atomic<u32>;
var<workgroup> boundaryReachableCounter: atomic<u32>;
${S}
fn coupledMetric(swapped: bool, startA: u32, countA: u32, startB: u32, countB: u32, rowLong: u32, rowShort: u32) -> f32 {
  return select(1.0, 0.0, coupledWithin(swapped, startA, countA, startB, countB, rowLong, rowShort, frechetEpsilon[frechetEpsilonOffset]));
}
// Short index coupled with long index rowLong by a fixed monotone coupling: proportional
// (floor(l * (S - 1) / (L - 1))) when that product fits 32 bits, otherwise the diagonal min(l, S - 1).
// Each step advances the short index by at most 1 (S <= L), so it is a valid discrete coupling and
// its largest coupled distance is an upper bound of the Frechet distance.
fn getCoupledShortRow(rowLong: u32, longCount: u32, shortCount: u32) -> u32 {
  if (longCount <= 1u || shortCount <= 1u) {
    return 0u;
  }
  if (longCount - 1u <= 0xffffffffu / (shortCount - 1u)) {
    return rowLong * (shortCount - 1u) / (longCount - 1u);
  }
  return min(rowLong, shortCount - 1u);
}`}function O(e){return`${e}
  ${w}
  let epsilon = frechetEpsilon[frechetEpsilonOffset];
  let isEpsilonUsable = (bitcast<u32>(epsilon) & 0x7f800000u) != 0x7f800000u && epsilon >= 0.0;
  let limit = 0.0;
  // Reject endpoints before reading the rest of either track or reducing a coupling bound.
  if (lane == 0u) {
    sharedDecision = 2u;
    if (!skipped && isEpsilonUsable && longCount > 0u) {
      let lower = max(
        coupledMetric(swapped, startA, countA, startB, countB, 0u, 0u),
        coupledMetric(swapped, startA, countA, startB, countB, longCount - 1u, shortCount - 1u)
      );
      if (!(lower > limit)) { sharedDecision = 0u; }
    }
  }
  var decision = workgroupUniformLoad(&sharedDecision);
  if (decision == 2u) {
    if (lane == 0u && pair < PAIR_COUNT) { frechetWithin[frechetWithinOffset + pair] = 0u; }
    return;
  }
  // A fixed coupling accepts in linear work. Do not pay for box reductions on accepted pairs.
  var coupled = 0.0;
  for (var rowLong = lane; rowLong < longCount; rowLong += LANES) {
    let rowShort = getCoupledShortRow(rowLong, longCount, shortCount);
    coupled = max(coupled, coupledMetric(swapped, startA, countA, startB, countB, rowLong, rowShort));
  }
  partials[lane] = vec4f(coupled);
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) { partials[lane] = max(partials[lane], partials[lane + stride]); }
    workgroupBarrier();
  }
  if (lane == 0u && partials[0].x <= limit) { sharedDecision = 1u; }
  decision = workgroupUniformLoad(&sharedDecision);
  // 2. Free-space reachability, 1.0 reachable and 0.0 not.
  if (decision == 0u) {
    var finalValue = 0.0;
    var previousBoundaryCount = 0u;
    for (var strip = 0u; strip < stripCount; strip++) {
      let firstRow = strip * LANES;
      let rows = min(LANES, longCount - firstRow);
      let diagonalCount = rows + shortCount - 1u;
      olderDiagonal[lane] = 0.0;
      previousDiagonal[lane] = 0.0;
      if (lane == 0u) {
        atomicStore(&reachableCounter, 0u);
        atomicStore(&boundaryReachableCounter, 0u);
      }
      workgroupBarrier();
      var lastWrittenColumn = 0u;
      var hasWritten = false;
      // Consecutive anti-diagonals without a reachable cell (meaningful in lane 0 only).
      var deadDiagonals = 0u;
      for (var diagonal = 0u; diagonal < diagonalCount; diagonal++) {
        var value = 0.0;
        var column = 0u;
        let isActive = lane < rows && diagonal >= lane && diagonal - lane < shortCount;
        if (isActive) {
          column = diagonal - lane;
          let rowLong = firstRow + lane;
          {
            var predecessor = rowLong == 0u && column == 0u;
            if (lane > 0u) {
              predecessor = predecessor || previousDiagonal[lane - 1u] > 0.0 || olderDiagonal[lane - 1u] > 0.0;
            } else if (strip > 0u) {
              predecessor = predecessor || boundaryRow[column] > 0.0;
              if (column > 0u) { predecessor = predecessor || boundaryRow[column - 1u] > 0.0; }
            }
            if (column > 0u) { predecessor = predecessor || previousDiagonal[lane] > 0.0; }
            if (predecessor && coupledMetric(swapped, startA, countA, startB, countB, rowLong, column) <= limit) {
              value = 1.0;
              atomicAdd(&reachableCounter, 1u);
            }
          }
          if (rowLong == longCount - 1u && column == shortCount - 1u) { finalValue = value; }
        }
        workgroupBarrier();
        olderDiagonal[lane] = previousDiagonal[lane];
        previousDiagonal[lane] = value;
        if (isActive && lane == LANES - 1u) {
          boundaryRow[column] = value;
          if (value > 0.0) { atomicAdd(&boundaryReachableCounter, 1u); }
        }
        if (lane == 0u) {
          // A cell's predecessors lie on the two previous anti-diagonals (up and left on the
          // last, up-left on the one before) or in the carried row (lane 0, from column
          // diagonal + 1 on). Two dead anti-diagonals and no reachable carried cell end the strip.
          deadDiagonals = select(0u, deadDiagonals + 1u, atomicLoad(&reachableCounter) == 0u);
          let isDead = deadDiagonals >= 2u &&
            (strip == 0u || previousBoundaryCount == 0u || diagonal + 1u >= shortCount);
          sharedReachable = select(1u, 0u, isDead);
          atomicStore(&reachableCounter, 0u);
        }
        lastWrittenColumn = select(lastWrittenColumn, diagonal - (LANES - 1u), diagonal >= LANES - 1u);
        hasWritten = hasWritten || diagonal >= LANES - 1u;
        let isAlive = workgroupUniformLoad(&sharedReachable);
        if (isAlive == 0u) { break; }
      }
      workgroupBarrier();
      // Columns of the carried row this strip never reached are unreachable.
      if (rows == LANES) {
        let firstUnwritten = select(0u, lastWrittenColumn + 1u, hasWritten);
        for (var column = firstUnwritten + lane; column < shortCount; column += LANES) {
          boundaryRow[column] = 0.0;
        }
      }
      if (lane == 0u) {
        sharedReachable = atomicLoad(&boundaryReachableCounter);
      }
      previousBoundaryCount = workgroupUniformLoad(&sharedReachable);
      // A full strip whose last row has no reachable cell cuts every monotone path.
      if (rows == LANES && strip + 1u < stripCount && previousBoundaryCount == 0u) { break; }
    }
    if (lane == (longCount - 1u) % LANES && finalValue > 0.0) {
      sharedDecision = 1u;
    }
    decision = workgroupUniformLoad(&sharedDecision);
  }
  if (lane == 0u && pair < PAIR_COUNT) {
    frechetWithin[frechetWithinOffset + pair] = select(0u, 1u, decision == 1u);
  }`}function k(e,t){return`${e}
  ${w}
  var finalValue = 0.0;
  for (var strip = 0u; strip < stripCount; strip++) {
    let firstRow = strip * LANES;
    let rows = min(LANES, longCount - firstRow);
    olderDiagonal[lane] = 0.0;
    previousDiagonal[lane] = 0.0;
    workgroupBarrier();
    for (var diagonal = 0u; diagonal < rows + shortCount - 1u; diagonal++) {
      var value = 0.0;
      var column = 0u;
      let isActive = lane < rows && diagonal >= lane && diagonal - lane < shortCount;
      if (isActive) {
        column = diagonal - lane;
        let rowLong = firstRow + lane;
        var up = 0.0;
        var previous = 0.0;
        var left = 0.0;
        if (lane > 0u) {
          up = previousDiagonal[lane - 1u];
          if (column > 0u) { previous = olderDiagonal[lane - 1u]; }
        } else if (strip > 0u) {
          up = boundaryRow[column];
          if (column > 0u) { previous = boundaryRow[column - 1u]; }
        }
        if (column > 0u) { left = previousDiagonal[lane]; }
        value = max(up, left);
        if (isInBand(rowLong, column, longCount, shortCount) &&
          coupledWithin(swapped, startA, countA, startB, countB, rowLong, column, f32(${t}))) {
          value = max(value, previous + 1.0);
        }
        if (rowLong == longCount - 1u && column == shortCount - 1u) { finalValue = value; }
      }
      workgroupBarrier();
      olderDiagonal[lane] = previousDiagonal[lane];
      previousDiagonal[lane] = value;
      if (isActive && lane == LANES - 1u) { boundaryRow[column] = value; }
      workgroupBarrier();
    }
  }
  if (!skipped && longCount > 0u && lane == (longCount - 1u) % LANES) {
    distances[distancesOffset + pair] = finalValue / f32(shortCount);
  } else if (skipped && lane == 0u && pair < PAIR_COUNT) {
    distances[distancesOffset + pair] = notANumber;
  }`}function A(e){let t=String(Math.fround(e));return/[.e]/.test(t)?t:`${t}.0`}function j(e,t,n,r,i){let a=e===`edr`?`return 1.0;`:`var point = densifiedPointB(startB, countB, row);
  if (isLong != swapped) { point = densifiedPointA(startA, countA, row); }
  return finishMetric(pointMetric(point, GAP_POINT));`,o=e===`edr`?`return select(1.0, 0.0, coupledWithin(swapped, startA, countA, startB, countB, rowLong, rowShort, f32(${A(r)})));`:`return finishMetric(coupledMetric(swapped, startA, countA, startB, countB, rowLong, rowShort));`;return`const WORKGROUP_SIZE: u32 = ${t}u;
const LANES: u32 = ${t}u;
const GAP_POINT: vec2<f32> = vec2<f32>(${A(i[0])}, ${A(i[1])});
var<workgroup> olderDiagonal: array<f32, ${t}>;
var<workgroup> previousDiagonal: array<f32, ${t}>;
var<workgroup> boundaryRow: array<f32, ${n+1}>;
var<workgroup> sharedLongCount: u32;
var<workgroup> sharedShortCount: u32;
${C}
// Cost of inserting or deleting densified vertex row of the long track (isLong) or of the short one.
fn gapCost(swapped: bool, startA: u32, countA: u32, startB: u32, countB: u32, row: u32, isLong: bool) -> f32 {
  ${a}
}
fn substitutionCost(swapped: bool, startA: u32, countA: u32, startB: u32, countB: u32, rowLong: u32, rowShort: u32) -> f32 {
  ${o}
}`}function M(e){return`${e}
  let infinity = 3.402823466e+38;
  let denseA = densifiedCount(countA);
  let denseB = densifiedCount(countB);
  let swapped = denseB > denseA;
  if (lane == 0u) {
    sharedLongCount = max(denseA, denseB);
    sharedShortCount = min(denseA, denseB);
  }
  // Barrier-bearing loops need bounds the compiler can prove uniform across the workgroup.
  let longCount = workgroupUniformLoad(&sharedLongCount);
  let shortCount = workgroupUniformLoad(&sharedShortCount);
  // Table rows and columns 0 hold the empty prefix; vertex k is row or column k + 1.
  let rowCount = longCount + 1u;
  let columnCount = shortCount + 1u;
  let stripCount = (rowCount + LANES - 1u) / LANES;
  var finalValue = infinity;
  for (var strip = 0u; strip < stripCount; strip++) {
    let firstRow = strip * LANES;
    let rows = min(LANES, rowCount - firstRow);
    let diagonalCount = rows + columnCount - 1u;
    olderDiagonal[lane] = infinity;
    previousDiagonal[lane] = infinity;
    workgroupBarrier();
    for (var diagonal = 0u; diagonal < diagonalCount; diagonal++) {
      var value = infinity;
      var column = 0u;
      let isActive = lane < rows && diagonal >= lane && diagonal - lane < columnCount;
      if (isActive) {
        column = diagonal - lane;
        let row = firstRow + lane;
        var up = infinity;
        var upLeft = infinity;
        var left = infinity;
        if (lane > 0u) {
          up = previousDiagonal[lane - 1u];
          upLeft = olderDiagonal[lane - 1u];
        } else if (strip > 0u) {
          up = boundaryRow[column];
          if (column > 0u) { upLeft = boundaryRow[column - 1u]; }
        }
        if (column > 0u) { left = previousDiagonal[lane]; }
        if (row == 0u && column == 0u) {
          value = 0.0;
        } else if (row == 0u) {
          value = left + gapCost(swapped, startA, countA, startB, countB, column - 1u, false);
        } else if (column == 0u) {
          value = up + gapCost(swapped, startA, countA, startB, countB, row - 1u, true);
        } else {
          value = min(
            upLeft + substitutionCost(swapped, startA, countA, startB, countB, row - 1u, column - 1u),
            min(
              up + gapCost(swapped, startA, countA, startB, countB, row - 1u, true),
              left + gapCost(swapped, startA, countA, startB, countB, column - 1u, false)
            )
          );
        }
        if (row == longCount && column == shortCount) { finalValue = value; }
      }
      workgroupBarrier();
      olderDiagonal[lane] = previousDiagonal[lane];
      previousDiagonal[lane] = value;
      if (isActive && lane == LANES - 1u) { boundaryRow[column] = value; }
      workgroupBarrier();
    }
  }
  if (!skipped && longCount > 0u && lane == longCount % LANES) {
    distances[distancesOffset + pair] = finalValue;
  } else if (skipped && lane == 0u && pair < PAIR_COUNT) {
    distances[distancesOffset + pair] = notANumber;
  }`}function N(e,t=!1,n=!1){let r=e=>`// Metric value from a point to the polyline of track ${e}: every segment, in order.
fn nearestMetricTo${e}(point: vec2<f32>, start: u32, count: u32) -> f32 {
  if (count == 1u) { return pointMetric(point, load${e}(start)); }
  var nearest = ${(e===`A`?t:n)?`pointMetric(point,load${e}(start+count-1u))`:`3.402823466e+38`};
  for (var segment = 0u; segment + 1u < count; segment++) {
    nearest = min(nearest, pointSegmentMetric(point, load${e}(start + segment), load${e}(start + segment + 1u)));
  }
  return nearest;
}`;return`const WORKGROUP_SIZE: u32 = ${e}u;
var<workgroup> partials: array<f32, ${e}>;
${r(`A`)}
${r(`B`)}`}function P(e,t){return`${e}
  var sumAToB = 0.0;
  for (var vertex = lane; vertex < countA; vertex += WORKGROUP_SIZE) {
    sumAToB += finishMetric(nearestMetricToB(loadA(startA + vertex), startB, countB));
  }
  partials[lane] = sumAToB;
  workgroupBarrier();
  for (var stride = ${t/2}u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) { partials[lane] = partials[lane] + partials[lane + stride]; }
    workgroupBarrier();
  }
  let totalAToB = partials[0];
  workgroupBarrier();
  var sumBToA = 0.0;
  for (var vertex = lane; vertex < countB; vertex += WORKGROUP_SIZE) {
    sumBToA += finishMetric(nearestMetricToA(loadB(startB + vertex), startA, countA));
  }
  partials[lane] = sumBToA;
  workgroupBarrier();
  for (var stride = ${t/2}u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) { partials[lane] = partials[lane] + partials[lane + stride]; }
    workgroupBarrier();
  }
  if (lane == 0u && pair < PAIR_COUNT) {
    distances[distancesOffset + pair] = select(0.5 * (totalAToB / f32(countA) + partials[0] / f32(countB)), notANumber, skipped);
  }`}var F=Object.freeze({...l,measure:`distance`}),I=`GPUTrackSimilarity`,L=64,R=256,z=Math.floor(4294967295/R),B=2048,V=4096,H=4294967295,U=2**30;function W(e,t=!1){return`// Metric value (distance in the context's length unit) from a point to polyline ${e}; may stop early once it is at most worst.
fn distanceToPolyline${e}(point: vec2<f32>, start: u32, count: u32, worst: f32, hint: ptr<function, u32>) -> f32 {
  if (count == 1u) {
    return pointMetric(point, load${e}(start));
  }
  let segments = count - 1u;
  var nearest = ${t?`pointMetric(point,load${e}(start+count-1u))`:`3.402823466e+38`};
  var first = *hint;
  if (first >= segments) { first = 0u; }
  for (var step = 0u; step < segments; step++) {
    var j = first + step;
    if (j >= segments) { j -= segments; }
    let squared = pointSegmentMetric(point, load${e}(start + j), segmentEnd${e}(start + j));
    if (squared < nearest) {
      nearest = squared;
      *hint = j;
      if (nearest <= worst) { break; }
    }
  }
  return nearest;
}
// Cooperative minimum over the segments of polyline ${e}: every lane takes a stride of segments.
fn cooperativeDistanceToPolyline${e}(point: vec2<f32>, start: u32, count: u32, lane: u32) -> f32 {
  var nearest = 3.402823466e+38;
  ${t?`if(lane==0u){nearest=pointMetric(point,load${e}(start+count-1u));}`:``}
  if (count == 1u) {
    return pointMetric(point, load${e}(start));
  }
  for (var j = lane; j + 1u < count; j += WORKGROUP_SIZE) {
    nearest = min(nearest, pointSegmentMetric(point, load${e}(start + j), segmentEnd${e}(start + j)));
  }
  return nearest;
}`}function G(e,t){return`{
    let pointCount = uniformDense${e};
    if (pointCount * 8u <= WORKGROUP_SIZE) {
      for (var i = 0u; i < pointCount; i++) {
        let point = densifiedPoint${e}(start${e}, count${e}, i);
        partials[lane] = cooperativeDistanceToPolyline${t}(point, start${t}, count${t}, lane);
        workgroupBarrier();
        for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
          if (lane < stride) { partials[lane] = min(partials[lane], partials[lane + stride]); }
          workgroupBarrier();
        }
        worst = max(worst, partials[0]);
        workgroupBarrier();
      }
    } else {
      let chunk = (pointCount + WORKGROUP_SIZE - 1u) / WORKGROUP_SIZE;
      let chunkStart = min(lane * chunk, pointCount);
      let chunkEnd = min(chunkStart + chunk, pointCount);
      var hint = 0u;
      for (var i = chunkStart; i < chunkEnd; i++) {
        let nearest = distanceToPolyline${t}(densifiedPoint${e}(start${e}, count${e}, i), start${t}, count${t}, worst, &hint);
        worst = max(worst, nearest);
      }
    }
  }`}var K={emptyTrack:1,frechetCapExceeded:2,invalidPair:4,invalidGeometry:8,invalidDecisionThreshold:16};function q(e,t){m(e,`maximumFrechetVertexCount`,t.maximumFrechetVertexCount??256,1,B);let{dynamicTimeWarpingBandRadius:n,lcssBandRadius:r}=t;n!==void 0&&m(e,`dynamicTimeWarpingBandRadius`,n,0,U),r!==void 0&&m(e,`lcssBandRadius`,r,0,U);for(let n of[`lcssTolerance`,`editDistanceTolerance`]){let r=t[n]??1;_(e,n,r,0),a(e,r>=0,`${n} must be nonnegative`)}}function J(e,t){if(t==null)return;a(e,t.length===2,`editDistanceGapPoint must have two coordinates`);let n=t[0],r=t[1];return _(e,`editDistanceGapPoint`,n),_(e,`editDistanceGapPoint`,r),Object.freeze([n,r])}var Y=class{id;props;spatialContext;sphereRadius;maximumFrechetVertexCount;densifySubdivisions;constructor(e){let n=r(e,[`id`,`spatialContext`,`linesA`,`linesB`,`pairA`,`pairB`,`activePairCount`,`densify`,`maximumFrechetVertexCount`,`frechetEpsilon`,`dynamicTimeWarpingBandRadius`,`editDistanceTolerance`,`editDistanceGapPoint`,`lcssTolerance`,`lcssBandRadius`,`output`]);this.id=n.id??`track-similarity`;let{id:i}=this;this.spatialContext=u(i,n.spatialContext,F),this.sphereRadius=d(this.spatialContext);let o=J(i,n.editDistanceGapPoint),s=Object.freeze({...n,...n.spatialContext&&{spatialContext:this.spatialContext},linesA:t(i,n.linesA),linesB:n.linesB&&t(i,n.linesB),...o&&{editDistanceGapPoint:o},output:r(n.output,[`hausdorff`,`frechet`,`frechetWithin`,`dynamicTimeWarping`,`editDistanceOnRealSequence`,`editDistanceWithRealPenalty`,`symmetricSegmentPathDistance`,`longestCommonSubsequence`,`maximumDistance`,`pairStatus`])});this.props=s;let{linesA:l,linesB:f,output:p}=s;if(y(i,!!(l.featureOffsets||f?.featureOffsets),Object.keys(p).filter(e=>p[e])),h(l.positions,[`float32x2`],`${i} linesA.positions`),h(l.lineOffsets,[`uint32`],`${i} linesA.lineOffsets`),a(i,l.lineOffsets.length>=1,`linesA.lineOffsets requires at least 1 row; received ${l.lineOffsets.length}`),f&&(h(f.positions,[`float32x2`],`${i} linesB.positions`),h(f.lineOffsets,[`uint32`],`${i} linesB.lineOffsets`),a(i,f.lineOffsets.length>=1,`linesB.lineOffsets requires at least 1 row; received ${f.lineOffsets.length}`)),h(s.pairA,[`uint32`],`${i} pairA`),h(s.pairB,[`uint32`],`${i} pairB`),a(i,s.pairB.length===s.pairA.length,`pairB.length must equal pairA.length ${s.pairA.length}; received ${s.pairB.length}`),m(i,`pairA.length`,s.pairA.length,0,z),s.activePairCount&&(h(s.activePairCount,[`uint32`],`${i} activePairCount`),s.activePairCount.length<1))throw Error(`${i} activePairCount must contain one uint32 row`);if(!p.hausdorff&&!p.frechet&&!p.maximumDistance&&!p.frechetWithin&&!p.dynamicTimeWarping&&!p.editDistanceOnRealSequence&&!p.editDistanceWithRealPenalty&&!p.symmetricSegmentPathDistance&&!p.longestCommonSubsequence)throw Error(`${i} needs hausdorff, frechet, frechetWithin, dynamicTimeWarping, editDistanceOnRealSequence, editDistanceWithRealPenalty, symmetricSegmentPathDistance, longestCommonSubsequence or maximumDistance output`);if(!!p.frechetWithin!=!!s.frechetEpsilon)throw Error(`${i} output.frechetWithin and frechetEpsilon go together`);if(s.frechetEpsilon&&(h(s.frechetEpsilon,[`float32`],`${i} frechetEpsilon`),s.frechetEpsilon.length<1))throw Error(`${i} frechetEpsilon must contain one float32 row`);q(i,s);for(let[e,t,n]of[[`hausdorff`,p.hausdorff,`float32`],[`frechet`,p.frechet,`float32`],[`frechetWithin`,p.frechetWithin,`uint32`],[`dynamicTimeWarping`,p.dynamicTimeWarping,`float32`],[`editDistanceOnRealSequence`,p.editDistanceOnRealSequence,`float32`],[`editDistanceWithRealPenalty`,p.editDistanceWithRealPenalty,`float32`],[`symmetricSegmentPathDistance`,p.symmetricSegmentPathDistance,`float32`],[`longestCommonSubsequence`,p.longestCommonSubsequence,`float32`],[`maximumDistance`,p.maximumDistance,`float32`],[`pairStatus`,p.pairStatus,`uint32`]])if(t&&(h(t,[n],`${i} ${e}`),t.length!==s.pairA.length))throw Error(`${i} ${e} length must equal the pair capacity`);let _=s.densify??0;if(!(_>=0&&_<=1))throw Error(`${i} densify must be a fraction from 0 to 1`);if(this.densifySubdivisions=_===0?1:Math.round(1/_),this.densifySubdivisions>V)throw Error(`${i} densify must be at least 1 / ${V}`);this.maximumFrechetVertexCount=s.maximumFrechetVertexCount??256,c(this.id,this.props.output),g(i,[p.hausdorff,p.frechet,p.frechetWithin,p.dynamicTimeWarping,p.editDistanceOnRealSequence,p.editDistanceWithRealPenalty,p.symmetricSegmentPathDistance,p.longestCommonSubsequence,p.maximumDistance],[p.pairStatus]),g(i,[p.hausdorff,p.frechet,p.frechetWithin,p.dynamicTimeWarping,p.editDistanceOnRealSequence,p.editDistanceWithRealPenalty,p.symmetricSegmentPathDistance,p.longestCommonSubsequence,p.maximumDistance,p.pairStatus],[l.positions,l.lineOffsets,l.featureOffsets,f?.positions,f?.lineOffsets,f?.featureOffsets,s.pairA,s.pairB,s.activePairCount,s.frechetEpsilon])}getCommandNodes(e){s(e,this.id,this.props);let{id:t,props:r}=this,{linesA:a,linesB:c,output:l}=r;p(t,e,[a.positions,a.lineOffsets,a.featureOffsets,c?.positions,c?.lineOffsets,c?.featureOffsets,r.pairA,r.pairB,r.activePairCount,r.frechetEpsilon,l.hausdorff,l.frechet,l.frechetWithin,l.dynamicTimeWarping,l.editDistanceOnRealSequence,l.editDistanceWithRealPenalty,l.symmetricSegmentPathDistance,l.longestCommonSubsequence,l.maximumDistance,l.pairStatus]);let u=c?.positions??a.positions,d=r.pairA.length;if(d===0)return[];o(e,t,{"pair status":d*4,...l.frechetWithin?{"decision pair ranges":d*4}:{}});let m=b(e,`${t}-a`,a),h=c?b(e,`${t}-b`,c):m,g=m.offsets,_=h.offsets,y=[...m.nodes,...c?h.nodes:[]],x=!!(l.frechet||l.frechetWithin||l.dynamicTimeWarping||l.editDistanceOnRealSequence||l.editDistanceWithRealPenalty||l.longestCommonSubsequence),S=!!(l.hausdorff||x),C=`const PAIR_COUNT: u32 = ${d}u;
const TRACK_COUNT_A: u32 = ${m.featureCount}u;
const TRACK_COUNT_B: u32 = ${h.featureCount}u;
const FRECHET_CAP: u32 = ${this.maximumFrechetVertexCount}u;
const DENSIFY: u32 = ${this.densifySubdivisions}u;
const MAXIMUM_DENSIFIED_VERTICES: u32 = ${H}u;
const STATUS_EMPTY: u32 = ${K.emptyTrack}u;
const STATUS_TOO_LONG: u32 = ${K.frechetCapExceeded}u;
const STATUS_INVALID: u32 = ${K.invalidPair|K.invalidGeometry}u;`,w=l.pairStatus??n(e,`${t}-status`,`uint32`,d),A=[{name:`pairA`,view:r.pairA,type:`u32`,access:`read`},{name:`pairB`,view:r.pairB,type:`u32`,access:`read`},{name:`offsetsA`,view:g,type:`u32`,access:`read`},{name:`offsetsB`,view:_,type:`u32`,access:`read`},{name:`positionsA`,view:a.positions,type:`f32`,access:`read`},{name:`positionsB`,view:u,type:`f32`,access:`read`}];if(r.activePairCount&&A.push({name:`activePairCount`,view:r.activePairCount,type:`u32`,access:`read`}),A.push({name:`status`,view:w,type:`u32`,access:`read_write`}),y.push(i(e,{id:`${t}-status`,operation:I,variant:`status`,bindings:A,invocationCount:d,declarations:C,body:`let a = pairA[pairAOffset + index];
  let b = pairB[pairBOffset + index];
  var flags = 0u;
  ${r.activePairCount?`if (index >= activePairCount[activePairCountOffset]) { flags = 4u; }`:``}
  if (a >= TRACK_COUNT_A || b >= TRACK_COUNT_B) {
    flags = 4u;
  } else if (flags == 0u) {
    let startA = offsetsA[offsetsAOffset + a];
    let endA = offsetsA[offsetsAOffset + a + 1u];
    let startB = offsetsB[offsetsBOffset + b];
    let endB = offsetsB[offsetsBOffset + b + 1u];
    let countA = endA - min(startA, endA);
    let countB = endB - min(startB, endB);
    if (startA > endA || startB > endB || endA > ${a.positions.length}u || endB > ${u.length}u) {
      flags = 4u;
    } else if (countA == 0u || countB == 0u) {
      flags = STATUS_EMPTY;
    } else if (${S} && max(countA - 1u, countB - 1u) > (MAXIMUM_DENSIFIED_VERTICES - 1u) / DENSIFY) {
      // A densified vertex count must fit uint32 before any distance kernel uses it.
      flags = 4u;
    } else if (${x} && min(countA - 1u, countB - 1u) > (FRECHET_CAP - 1u) / DENSIFY) {
      flags = STATUS_TOO_LONG;
    }
  }
  if ((flags & 5u) == 0u) {
    let aStart = offsetsA[offsetsAOffset + a]; let aEnd = offsetsA[offsetsAOffset + a + 1u];
    let bStart = offsetsB[offsetsBOffset + b]; let bEnd = offsetsB[offsetsBOffset + b + 1u];
    for (var row = aStart; row < aEnd; row++) {
      let x = positionsA[positionsAOffset + row * 2u]; let y = positionsA[positionsAOffset + row * 2u + 1u];
      if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u || (bitcast<u32>(y) & 0x7f800000u) == 0x7f800000u ${this.sphereRadius===void 0?``:`|| abs(y) > 90.0`}) { flags = flags | 8u; }
    }
    for (var row = bStart; row < bEnd; row++) {
      let x = positionsB[positionsBOffset + row * 2u]; let y = positionsB[positionsBOffset + row * 2u + 1u];
      if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u || (bitcast<u32>(y) & 0x7f800000u) == 0x7f800000u ${this.sphereRadius===void 0?``:`|| abs(y) > 90.0`}) { flags = flags | 8u; }
    }
  }
  if ((flags & 8u) != 0u) { flags = 8u; }
  status[statusOffset + index] = flags;`})),r.frechetEpsilon&&y.push(i(e,{id:`${t}-threshold-status`,operation:I,invocationCount:d,bindings:[{name:`epsilon`,view:r.frechetEpsilon,type:`f32`,access:`read`},{name:`status`,view:w,type:`u32`,access:`read_write`}],body:`let threshold = epsilon[epsilonOffset];
if ((status[statusOffset + index] & 4u) == 0u && ((bitcast<u32>(threshold) & 0x7f800000u) == 0x7f800000u || threshold < 0.0)) { status[statusOffset + index] |= 16u; }`})),a.positions.length===0||u.length===0){for(let[n,r]of Object.entries(l))r&&n!==`pairStatus`&&y.push(i(e,{id:`${t}-empty-${n}`,operation:I,invocationCount:d,bindings:[{name:`output`,view:r,type:n===`frechetWithin`?`u32`:`f32`,access:`read_write`}],body:n===`frechetWithin`?`output[outputOffset+index]=0u;`:`output[outputOffset+index]=bitcast<f32>(0x7fc00000u | (index & 0u));`}));return y}let F=e=>[{name:`pairA`,view:r.pairA,type:`u32`,access:`read`},{name:`pairB`,view:r.pairB,type:`u32`,access:`read`},{name:`positionsA`,view:a.positions,type:`f32`,access:`read`},{name:`offsetsA`,view:g,type:`u32`,access:`read`},{name:`positionsB`,view:u,type:`f32`,access:`read`},{name:`offsetsB`,view:_,type:`u32`,access:`read`},{name:`status`,view:w,type:`u32`,access:`read`},{name:`distances`,view:e,type:`f32`,access:`read_write`}],z=e=>`let pair = index / WORKGROUP_SIZE;
  let lane = localInvocationIndex;
  let flags = status[statusOffset + min(pair, PAIR_COUNT - 1u)];
  let skipped = pair >= PAIR_COUNT || (flags & ${e}) != 0u;
  var startA = 0u;
  var countA = 0u;
  var startB = 0u;
  var countB = 0u;
  if (!skipped) {
    let a = pairA[pairAOffset + pair];
    let b = pairB[pairBOffset + pair];
    startA = offsetsA[offsetsAOffset + a];
    countA = offsetsA[offsetsAOffset + a + 1u] - startA;
    startB = offsetsB[offsetsBOffset + b];
    countB = offsetsB[offsetsBOffset + b + 1u] - startB;
  }
  // A runtime expression keeps the quiet-NaN bit pattern out of const evaluation.
  let notANumber = bitcast<f32>(0x7fc00000u | (index & 0u));`,B=`fn loadA(row: u32) -> vec2<f32> {
  return vec2<f32>(positionsA[positionsAOffset + row * 2u], positionsA[positionsAOffset + row * 2u + 1u]);
}
fn loadB(row: u32) -> vec2<f32> {
  return vec2<f32>(positionsB[positionsBOffset + row * 2u], positionsB[positionsBOffset + row * 2u + 1u]);
}
${m.segmentHelpers(`A`)}
${h.segmentHelpers(`B`)}
fn densifiedCount(count: u32) -> u32 {
  return select(0u, (count - 1u) * DENSIFY + 1u, count > 0u);
}
fn densifiedPointA(start: u32, count: u32, k: u32) -> vec2<f32> {
  let segment = k / DENSIFY;
  let subStep = k - segment * DENSIFY;
  if (subStep == 0u || segment + 1u >= count) { return loadA(start + min(segment, count - 1u)); }
  return interpolatePoint(loadA(start + segment), segmentEndA(start + segment), f32(subStep) / f32(DENSIFY));
}
fn densifiedPointB(start: u32, count: u32, k: u32) -> vec2<f32> {
  let segment = k / DENSIFY;
  let subStep = k - segment * DENSIFY;
  if (subStep == 0u || segment + 1u >= count) { return loadB(start + min(segment, count - 1u)); }
  return interpolatePoint(loadB(start + segment), segmentEndB(start + segment), f32(subStep) / f32(DENSIFY));
}
${this.sphereRadius===void 0?`fn pointMetric(a: vec2<f32>, b: vec2<f32>) -> f32 {
  let offset = abs(a - b);
  let scale = max(offset.x, offset.y);
  if (scale == 0.0) { return 0.0; }
  let normalized = offset / scale;
  return scale * sqrt(dot(normalized, normalized));
}
fn finishMetric(value: f32) -> f32 {
  return value;
}
fn interpolatePoint(from0: vec2<f32>, to0: vec2<f32>, fraction: f32) -> vec2<f32> {
  return from0 + (to0 - from0) * fraction;
}
fn pointSegmentMetric(point: vec2<f32>, from0: vec2<f32>, to0: vec2<f32>) -> f32 {
  let edge = to0 - from0;
  let scale = max(abs(edge.x), abs(edge.y));
  var t = 0.0;
  if (scale > 0.0) {
    let normalizedEdge = edge / scale;
    t = clamp(dot((point - from0) / scale, normalizedEdge) / dot(normalizedEdge, normalizedEdge), 0.0, 1.0);
  }
  let offset = point - (from0 + edge * t);
  return pointMetric(offset, vec2f(0.0));
}`:`${f}
const SPHERE_RADIUS: f32 = ${this.sphereRadius};
fn pointMetric(a: vec2<f32>, b: vec2<f32>) -> f32 {
  return geodesicHaversineDistance(a, b, SPHERE_RADIUS);
}
fn finishMetric(value: f32) -> f32 {
  return value;
}
// Linear in longitude/latitude with the longitude difference wrapped across the antimeridian.
fn interpolatePoint(from0: vec2<f32>, to0: vec2<f32>, fraction: f32) -> vec2<f32> {
  return from0 + vec2<f32>(geodesicWrapLongitudeDelta(to0.x - from0.x), to0.y - from0.y) * fraction;
}
fn pointSegmentMetric(point: vec2<f32>, from0: vec2<f32>, to0: vec2<f32>) -> f32 {
  let t = geodesicSegmentFraction(point, from0, to0);
  return geodesicSegmentDistance(point, from0, to0, t, SPHERE_RADIUS);
}`}`,V=this.sphereRadius===void 0?v:`fn pointWithin(a: vec2f, b: vec2f, radius: f32) -> bool { return pointMetric(a, b) <= radius; }`;l.hausdorff&&y.push(i(e,{id:`${t}-hausdorff`,operation:I,variant:`hausdorff`,bindings:F(l.hausdorff),workgroupSize:L,invocationCount:d*L,guardIndex:!1,declarations:`${C}
const WORKGROUP_SIZE: u32 = ${L}u;
var<workgroup> partials: array<f32, ${L}>;
var<workgroup> sharedDenseA: u32;
var<workgroup> sharedDenseB: u32;
${B}
${V}
${W(`A`,!!a.featureOffsets)}
${W(`B`,!!(c??a).featureOffsets)}`,body:`${z(`(STATUS_EMPTY | STATUS_INVALID)`)}
  var worst = 0.0;
  let denseA = densifiedCount(countA);
  let denseB = densifiedCount(countB);
  if (lane == 0u) {
    sharedDenseA = denseA;
    sharedDenseB = denseB;
  }
  workgroupBarrier();
  let uniformDenseA = workgroupUniformLoad(&sharedDenseA);
  let uniformDenseB = workgroupUniformLoad(&sharedDenseB);
  ${G(`A`,`B`)}
  ${G(`B`,`A`)}
  partials[lane] = worst;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) { partials[lane] = max(partials[lane], partials[lane + stride]); }
    workgroupBarrier();
  }
  if (lane == 0u && pair < PAIR_COUNT) {
    distances[distancesOffset + pair] = select(finishMetric(partials[0]), notANumber, skipped);
  }`})),l.maximumDistance&&y.push(i(e,{id:`${t}-max-distance`,operation:I,variant:`max-distance`,bindings:F(l.maximumDistance),workgroupSize:L,invocationCount:d*L,guardIndex:!1,declarations:`${C}
const WORKGROUP_SIZE: u32 = ${L}u;
var<workgroup> partials: array<f32, ${L}>;
${B}
${V}`,body:`${z(`(STATUS_EMPTY | STATUS_INVALID)`)}
  var farthest = 0.0;
  // Lanes stride over the longer track and scan the shorter one, so a short track next to a long
  // one does not leave most lanes idle. The maximum is order independent.
  if (countA >= countB) {
    for (var i = lane; i < countA; i += WORKGROUP_SIZE) {
      let point = loadA(startA + i);
      for (var j = 0u; j < countB; j++) {
        farthest = max(farthest, pointMetric(point, loadB(startB + j)));
      }
    }
  } else {
    for (var j = lane; j < countB; j += WORKGROUP_SIZE) {
      let point = loadB(startB + j);
      for (var i = 0u; i < countA; i++) {
        farthest = max(farthest, pointMetric(point, loadA(startA + i)));
      }
    }
  }
  partials[lane] = farthest;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) { partials[lane] = max(partials[lane], partials[lane + stride]); }
    workgroupBarrier();
  }
  if (lane == 0u && pair < PAIR_COUNT) {
    distances[distancesOffset + pair] = select(finishMetric(partials[0]), notANumber, skipped);
  }`})),l.frechet&&y.push(i(e,{id:`${t}-frechet`,operation:I,variant:`frechet`,bindings:F(l.frechet),workgroupSize:R,invocationCount:d*R,guardIndex:!1,declarations:`${C}
const WORKGROUP_SIZE: u32 = ${R}u;
const LANES: u32 = ${R}u;
var<workgroup> olderDiagonal: array<f32, ${R}>;
var<workgroup> previousDiagonal: array<f32, ${R}>;
var<workgroup> boundaryRow: array<f32, ${this.maximumFrechetVertexCount}>;
var<workgroup> sharedLongCount: u32;
var<workgroup> sharedShortCount: u32;
${B}
${V}
// Metric value between densified vertex rowLong of the longer track and rowShort of the other.
fn coupledSquared(swapped: bool, startA: u32, countA: u32, startB: u32, countB: u32, rowLong: u32, rowShort: u32) -> f32 {
  if (swapped) {
    return pointMetric(densifiedPointB(startB, countB, rowLong), densifiedPointA(startA, countA, rowShort));
  }
  return pointMetric(densifiedPointA(startA, countA, rowLong), densifiedPointB(startB, countB, rowShort));
}`,body:`${z(`(STATUS_EMPTY | STATUS_INVALID | STATUS_TOO_LONG)`)}
  let infinity = 3.402823466e+38;
  let denseA = densifiedCount(countA);
  let denseB = densifiedCount(countB);
  let swapped = denseB > denseA;
  if (lane == 0u) {
    sharedLongCount = max(denseA, denseB);
    sharedShortCount = min(denseA, denseB);
  }
  // Barrier-bearing loops need bounds the compiler can prove uniform across the workgroup.
  let longCount = workgroupUniformLoad(&sharedLongCount);
  let shortCount = workgroupUniformLoad(&sharedShortCount);
  var finalValue = infinity;
  let stripCount = (longCount + LANES - 1u) / LANES;
  for (var strip = 0u; strip < stripCount; strip++) {
    let firstRow = strip * LANES;
    let rows = min(LANES, longCount - firstRow);
    let diagonalCount = rows + shortCount - 1u;
    olderDiagonal[lane] = infinity;
    previousDiagonal[lane] = infinity;
    workgroupBarrier();
    for (var diagonal = 0u; diagonal < diagonalCount; diagonal++) {
      var value = infinity;
      var column = 0u;
      let isActive = lane < rows && diagonal >= lane && diagonal - lane < shortCount;
      if (isActive) {
        column = diagonal - lane;
        let cost = coupledSquared(swapped, startA, countA, startB, countB, firstRow + lane, column);
        let hasUp = lane > 0u || strip > 0u;
        let hasLeft = column > 0u;
        var up = infinity;
        var upLeft = infinity;
        var left = infinity;
        if (lane > 0u) {
          up = previousDiagonal[lane - 1u];
          upLeft = olderDiagonal[lane - 1u];
        } else if (strip > 0u) {
          up = boundaryRow[column];
          if (hasLeft) { upLeft = boundaryRow[column - 1u]; }
        }
        if (hasLeft) { left = previousDiagonal[lane]; }
        if (!hasUp && !hasLeft) {
          value = cost;
        } else if (!hasUp) {
          value = max(left, cost);
        } else if (!hasLeft) {
          value = max(up, cost);
        } else {
          value = max(min(min(up, upLeft), left), cost);
        }
        if (firstRow + lane == longCount - 1u && column == shortCount - 1u) { finalValue = value; }
      }
      workgroupBarrier();
      olderDiagonal[lane] = previousDiagonal[lane];
      previousDiagonal[lane] = value;
      if (isActive && lane == LANES - 1u) { boundaryRow[column] = value; }
      workgroupBarrier();
    }
  }
  if (!skipped && longCount > 0u && lane == (longCount - 1u) % LANES) {
    distances[distancesOffset + pair] = finishMetric(finalValue);
  } else if (skipped && lane == 0u && pair < PAIR_COUNT) {
    distances[distancesOffset + pair] = notANumber;
  }`})),l.dynamicTimeWarping&&y.push(i(e,{id:`${t}-dynamic-time-warping`,operation:I,variant:`dynamic-time-warping`,bindings:F(l.dynamicTimeWarping),workgroupSize:R,invocationCount:d*R,guardIndex:!1,declarations:`${C}
${T(R,this.maximumFrechetVertexCount,r.dynamicTimeWarpingBandRadius??4294967295)}
${B}
${V}`,body:E(z(`(STATUS_EMPTY | STATUS_INVALID | STATUS_TOO_LONG)`))}));for(let[n,a,o]of[[`edr`,l.editDistanceOnRealSequence,`edit-distance-on-real-sequence`],[`erp`,l.editDistanceWithRealPenalty,`edit-distance-with-real-penalty`]])a&&y.push(i(e,{id:`${t}-${o}`,operation:I,variant:o,bindings:F(a),workgroupSize:R,invocationCount:d*R,guardIndex:!1,declarations:`${C}
${j(n,R,this.maximumFrechetVertexCount,r.editDistanceTolerance??1,r.editDistanceGapPoint??[0,0])}
${B}
${V}`,body:M(z(`(STATUS_EMPTY | STATUS_INVALID | STATUS_TOO_LONG)`))}));if(l.symmetricSegmentPathDistance&&y.push(i(e,{id:`${t}-symmetric-segment-path`,operation:I,variant:`symmetric-segment-path`,bindings:F(l.symmetricSegmentPathDistance),workgroupSize:L,invocationCount:d*L,guardIndex:!1,declarations:`${C}
${N(L,!!a.featureOffsets,!!(c??a).featureOffsets).replace(`loadA(start + segment + 1u)`,`segmentEndA(start + segment)`).replace(`loadB(start + segment + 1u)`,`segmentEndB(start + segment)`)}
${B}
${V}`,body:P(z(`(STATUS_EMPTY | STATUS_INVALID)`),L)})),l.longestCommonSubsequence&&y.push(i(e,{id:`${t}-longest-common-subsequence`,operation:I,variant:`longest-common-subsequence`,bindings:F(l.longestCommonSubsequence),workgroupSize:R,invocationCount:d*R,guardIndex:!1,declarations:`${C}
${T(R,this.maximumFrechetVertexCount,r.lcssBandRadius??4294967295)}
${B}
${V}`,body:k(z(`(STATUS_EMPTY | STATUS_INVALID | STATUS_TOO_LONG)`),r.lcssTolerance??1)})),l.frechetWithin&&r.frechetEpsilon){let o=n(e,`${t}-range-start-a`,`uint32`,d),s=n(e,`${t}-range-count-a`,`uint32`,d),c=n(e,`${t}-range-start-b`,`uint32`,d),f=n(e,`${t}-range-count-b`,`uint32`,d);for(let[n,a,l,u,p]of[[`A`,r.pairA,g,o,s],[`B`,r.pairB,_,c,f]])y.push(i(e,{id:`${t}-pair-ranges-${n}`,operation:I,invocationCount:d,bindings:[{name:`pairs`,view:a,type:`u32`,access:`read`},{name:`offsets`,view:l,type:`u32`,access:`read`},{name:`status`,view:w,type:`u32`,access:`read`},{name:`starts`,view:u,type:`u32`,access:`read_write`},{name:`counts`,view:p,type:`u32`,access:`read_write`}],body:`var start = 0u; var count = 0u;
if ((status[statusOffset + index] & 15u) == 0u) {
  let row = pairs[pairsOffset + index]; start = offsets[offsetsOffset + row];
  count = offsets[offsetsOffset + row + 1u] - start;
}
starts[startsOffset + index] = start; counts[countsOffset + index] = count;`}));y.push(i(e,{id:`${t}-frechet-decision`,operation:I,variant:`frechet-decision`,bindings:[{name:`rangeStartA`,view:o,type:`u32`,access:`read`},{name:`rangeCountA`,view:s,type:`u32`,access:`read`},{name:`rangeStartB`,view:c,type:`u32`,access:`read`},{name:`rangeCountB`,view:f,type:`u32`,access:`read`},{name:`positionsA`,view:a.positions,type:`f32`,access:`read`},{name:`positionsB`,view:u,type:`f32`,access:`read`},{name:`frechetEpsilon`,view:r.frechetEpsilon,type:`f32`,access:`read`},{name:`frechetWithin`,view:l.frechetWithin,type:`u32`,access:`read_write`}],workgroupSize:R,invocationCount:d*R,guardIndex:!1,declarations:`${C}
${D(R,this.maximumFrechetVertexCount,this.sphereRadius!==void 0)}
${B}
${V}`,body:O(`let pair = index / WORKGROUP_SIZE;
  let lane = localInvocationIndex;
  let startA = rangeStartA[rangeStartAOffset + pair];
  let countA = rangeCountA[rangeCountAOffset + pair];
  let startB = rangeStartB[rangeStartBOffset + pair];
  let countB = rangeCountB[rangeCountBOffset + pair];
  let skipped = countA == 0u || countB == 0u;`)}))}return y}};export{b as a,q as i,K as n,y as o,J as r,v as s,Y as t};