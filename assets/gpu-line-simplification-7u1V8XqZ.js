import{S as e,a as t,b as n,h as r}from"./spatial-context-DmS4L1rK.js";import{c as i,d as a,n as o,o as s}from"./construction-snapshot-DoJVhTks.js";import{t as c}from"./gpu-compaction-By9Qv3eQ.js";import{r as l,s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{_ as d,j as f,v as p,w as m,y as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as g,o as _}from"./trajectory-common-pdQAJP1C.js";import{t as v}from"./gpu-trajectory-track-relative-times-CdRYvPg6.js";import{c as y,i as b,l as x,r as S,s as C}from"./iteration-gate-nodes-BSiTEyn-.js";import{t as w}from"./geodesic-wgsl-BfTTZBab.js";import{t as T}from"./float32-setting-validation-Cq08Hl5a.js";import{r as E}from"./analysis-validation-error-CvcPbFHS.js";import{a as D}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as O}from"./geometry-storage-validation-B30NLr5Y.js";var k=`GPULineSimplification`,A=2139095040,j=`
const LINE_MAXIMUM_FINITE: f32 = bitcast<f32>(0x7f7fffffu);

// Runtime zero: the kernel stores \`leftAnchor >> 31u\`, a row index loaded from memory (rows are
// below 2^31), which the compiler cannot fold, unlike thread IDs or \`arrayLength\` whose ranges it
// knows. ORing it into a
// product's bits keeps the compiler from contracting \`a * b + c\` or \`a * b > c\` into a fused
// multiply-add (an unrounded product), which Metal otherwise does, changing results by a few ULP.
var<private> lineOpaqueZero: u32;

fn lineProduct(left: f32, right: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(left * right) | lineOpaqueZero);
}

fn lineNextUp(value: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) + 1u);
}

fn lineNextDown(value: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) - 1u);
}

fn lineDivideFloor(numerator: f32, denominator: f32) -> f32 {
  if (!(numerator > 0.0)) {
    return 0.0;
  }
  var quotient = numerator / denominator;
  if (!(quotient >= 0.0)) {
    quotient = 0.0;
  }
  quotient = min(quotient, LINE_MAXIMUM_FINITE);
  for (var step = 0u; step < 16u; step++) {
    if (quotient > 0.0 && lineProduct(quotient, denominator) > numerator) {
      quotient = lineNextDown(quotient);
    } else {
      break;
    }
  }
  for (var step = 0u; step < 16u; step++) {
    let next = lineNextUp(quotient);
    if (lineProduct(next, denominator) <= numerator) {
      quotient = next;
    } else {
      break;
    }
  }
  return quotient;
}

fn lineSqrtFloor(value: f32) -> f32 {
  if (!(value > 0.0)) {
    return 0.0;
  }
  var root = sqrt(value);
  if (!(root >= 0.0)) {
    root = 0.0;
  }
  root = min(root, LINE_MAXIMUM_FINITE);
  for (var step = 0u; step < 16u; step++) {
    if (root > 0.0 && lineProduct(root, root) > value) {
      root = lineNextDown(root);
    } else {
      break;
    }
  }
  for (var step = 0u; step < 16u; step++) {
    let next = lineNextUp(root);
    if (lineProduct(next, next) <= value) {
      root = next;
    } else {
      break;
    }
  }
  return root;
}

fn linePointDistance(px: f32, py: f32, ax: f32, ay: f32) -> f32 {
  let deltaX = px - ax;
  let deltaY = py - ay;
  return lineSqrtFloor(lineProduct(deltaX, deltaX) + lineProduct(deltaY, deltaY));
}

fn lineSegmentDistance(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
  let segmentX = bx - ax;
  let segmentY = by - ay;
  let offsetX = px - ax;
  let offsetY = py - ay;
  let lengthSquared = lineProduct(segmentX, segmentX) + lineProduct(segmentY, segmentY);
  let projection = lineProduct(offsetX, segmentX) + lineProduct(offsetY, segmentY);
  if (lengthSquared <= 0.0 || projection <= 0.0) {
    return linePointDistance(px, py, ax, ay);
  }
  if (projection >= lengthSquared) {
    return linePointDistance(px, py, bx, by);
  }
  let segmentLength = lineSqrtFloor(lengthSquared);
  if (segmentLength <= 0.0) {
    return linePointDistance(px, py, ax, ay);
  }
  let cross = abs(lineProduct(segmentX, offsetY) - lineProduct(segmentY, offsetX));
  return lineDivideFloor(cross, segmentLength);
}

fn lineTimeRatioDistance(
  px: f32, py: f32, pt: f32, ax: f32, ay: f32, at: f32, bx: f32, by: f32, bt: f32
) -> f32 {
  let duration = bt - at;
  if (!(duration > 0.0)) {
    return linePointDistance(px, py, ax, ay);
  }
  let elapsed = pt - at;
  var ratio = lineDivideFloor(abs(elapsed), duration);
  if (elapsed < 0.0) {
    ratio = -ratio;
  }
  let expectedX = ax + lineProduct(ratio, bx - ax);
  let expectedY = ay + lineProduct(ratio, by - ay);
  return linePointDistance(px, py, expectedX, expectedY);
}
`;function M(e){return`${w}
const LINE_SPHERE_RADIUS: f32 = ${e};

fn lineGeodesicSegmentDistance(point: vec2<f32>, start: vec2<f32>, end: vec2<f32>) -> f32 {
  let fraction = geodesicSegmentFraction(point, start, end);
  return geodesicSegmentDistance(point, start, end, fraction, LINE_SPHERE_RADIUS);
}

// Great-circle distance to the chord position linearly interpolated (longitude difference wrapped)
// at the timestamp of the point.
fn lineGeodesicTimeRatioDistance(
  point: vec2<f32>, pointTime: f32, start: vec2<f32>, startTime: f32, end: vec2<f32>, endTime: f32
) -> f32 {
  let duration = endTime - startTime;
  if (!(duration > 0.0)) {
    return geodesicHaversineDistance(point, start, LINE_SPHERE_RADIUS);
  }
  let ratio = (pointTime - startTime) / duration;
  let expected = start + vec2<f32>(
    geodesicWrapLongitudeDelta(end.x - start.x),
    end.y - start.y
  ) * ratio;
  return geodesicHaversineDistance(point, expected, LINE_SPHERE_RADIUS);
}
`}var N=e=>`let leftAnchor = leftAnchors[leftAnchorsOffset + ${e}];
  let rightAnchor = rightAnchors[rightAnchorsOffset + ${e}];
  if (!(leftAnchor < ${e} && ${e} < rightAnchor)) {
    return;
  }`;function P(e,t){let n=t.lineOffsets.length-1;return u(e,{id:t.id,operation:k,variant:`importance-init`,bindings:[{name:`lineOffsets`,view:t.lineOffsets,type:`u32`,access:`read`},{name:`leftAnchors`,view:t.scratch.leftAnchors,type:`u32`,access:`read_write`},{name:`rightAnchors`,view:t.scratch.rightAnchors,type:`u32`,access:`read_write`},{name:`importance`,view:t.importance,type:`u32`,access:`read_write`}],invocationCount:t.importance.length,declarations:`const LINE_COUNT: u32 = ${n}u;
const ROW_COUNT: u32 = ${t.importance.length}u;
const ENDPOINT_IMPORTANCE: u32 = ${A}u;`,body:`let firstRow = lineOffsets[lineOffsetsOffset];
  let endRow = lineOffsets[lineOffsetsOffset + LINE_COUNT];
  if (index < firstRow || index >= endRow) {
    leftAnchors[leftAnchorsOffset + index] = index;
    rightAnchors[rightAnchorsOffset + index] = index;
    importance[importanceOffset + index] = 0u;
    return;
  }
  // Last line whose start is <= index (empty lines share a start with the next line).
  var low = 0u;
  var high = LINE_COUNT + 1u;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (lineOffsets[lineOffsetsOffset + middle] <= index) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  let line = low - 1u;
  let lineStart = lineOffsets[lineOffsetsOffset + line];
  let lineLast = min(lineOffsets[lineOffsetsOffset + line + 1u], ROW_COUNT) - 1u;
  if (index == lineStart || index >= lineLast) {
    leftAnchors[leftAnchorsOffset + index] = index;
    rightAnchors[rightAnchorsOffset + index] = index;
    importance[importanceOffset + index] = ENDPOINT_IMPORTANCE;
    return;
  }
  leftAnchors[leftAnchorsOffset + index] = lineStart;
  rightAnchors[rightAnchorsOffset + index] = lineLast;
  importance[importanceOffset + index] = 0u;`})}function F(e,t){let{scratch:n,gate:r}=t,i=t.finishSpanLimit??0,a=t.importance.length,o=[{name:`leftAnchors`,view:n.leftAnchors,type:`u32`,access:`read`},{name:`rightAnchors`,view:n.rightAnchors,type:`u32`,access:`read`}],s={name:`bestKeys`,view:n.bestKeys,type:`atomic<u32>`,access:`read_write`},c={name:`bestRows`,view:n.bestRows,type:`atomic<u32>`,access:`read_write`},l={operation:k,invocationCount:a,condition:r.condition,extraResources:r.extraResources},d=t.metric===`time-ratio`,f=[{name:`positions`,view:t.positions,type:`f32`,access:`read`},...o,{name:`distanceKeys`,view:n.distanceKeys,type:`u32`,access:`read_write`},s];d&&t.timestamps&&f.push({name:`timestamps`,view:t.timestamps,type:`f32`,access:`read`});let p=(e,t)=>`positions[positionsOffset + 2u * ${e} + ${t}u]`,m=e=>`timestamps[timestampsOffset + ${e}]`,h=e=>`vec2<f32>(${p(e,0)}, ${p(e,1)})`,g=t.sphereRadius===void 0?j:`${j}${M(t.sphereRadius)}`,_=t.sphereRadius===void 0?t.metric:`${t.metric}-sphere`,v=(e,n,r)=>t.sphereRadius===void 0?d?`lineTimeRatioDistance(${p(e,0)}, ${p(e,1)}, ${m(e)},
      ${p(n,0)}, ${p(n,1)}, ${m(n)},
      ${p(r,0)}, ${p(r,1)}, ${m(r)})`:`lineSegmentDistance(${p(e,0)}, ${p(e,1)},
      ${p(n,0)}, ${p(n,1)},
      ${p(r,0)}, ${p(r,1)})`:d?`lineGeodesicTimeRatioDistance(${h(e)}, ${m(e)}, ${h(n)}, ${m(n)}, ${h(r)}, ${m(r)})`:`lineGeodesicSegmentDistance(${h(e)}, ${h(n)}, ${h(r)})`,y=v(`index`,`leftAnchor`,`rightAnchor`);return[i>0?u(e,{...l,id:`${t.id}-reset`,variant:`importance-reset-finish-${_}`,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},{name:`leftAnchors`,view:n.leftAnchors,type:`atomic<u32>`,access:`read_write`},{name:`rightAnchors`,view:n.rightAnchors,type:`atomic<u32>`,access:`read_write`},s,c,{name:`importance`,view:t.importance,type:`u32`,access:`read_write`},...d&&t.timestamps?[{name:`timestamps`,view:t.timestamps,type:`f32`,access:`read`}]:[]],declarations:`${g}
const FINISH_SPAN_LIMIT: u32 = ${i}u;

// Distance key of a row against the chord (left, right), as in the distance node.
fn getDistanceKey(row: u32, leftAnchor: u32, rightAnchor: u32) -> u32 {
  let distance = ${v(`row`,`leftAnchor`,`rightAnchor`)};
  return select(bitcast<u32>(distance), 0u, distance <= 0.0);
}

// Decides every interior row of the open interval (first, last) with the recursion the rounds
// would run, depth first from one lane. Importance is min(key, parent) where parent is the
// importance of the split that created the interval; both children of a split row inherit that
// row's importance as parent because it never exceeds either anchor's.
fn finishInterval(first: u32, last: u32) {
  lineOpaqueZero = first >> 31u;
  var stackLeft: array<u32, ${i}>;
  var stackRight: array<u32, ${i}>;
  var stackParent: array<u32, ${i}>;
  stackLeft[0] = first;
  stackRight[0] = last;
  stackParent[0] = min(importance[importanceOffset + first], importance[importanceOffset + last]);
  var depth = 1u;
  while (depth > 0u) {
    depth--;
    let left = stackLeft[depth];
    let right = stackRight[depth];
    let parent = stackParent[depth];
    var bestKey = 0u;
    var bestRow = 0xffffffffu;
    for (var row = left + 1u; row < right; row++) {
      let key = getDistanceKey(row, left, right);
      // Strict comparison keeps the smallest row on ties.
      if (key > bestKey) {
        bestKey = key;
        bestRow = row;
      }
    }
    if (bestKey == 0u) {
      for (var row = left + 1u; row < right; row++) {
        importance[importanceOffset + row] = 0u;
        atomicStore(&leftAnchors[leftAnchorsOffset + row], row);
        atomicStore(&rightAnchors[rightAnchorsOffset + row], row);
      }
      continue;
    }
    let splitImportance = min(bestKey, parent);
    importance[importanceOffset + bestRow] = splitImportance;
    atomicStore(&leftAnchors[leftAnchorsOffset + bestRow], bestRow);
    atomicStore(&rightAnchors[rightAnchorsOffset + bestRow], bestRow);
    if (bestRow > left + 1u) {
      stackLeft[depth] = left;
      stackRight[depth] = bestRow;
      stackParent[depth] = splitImportance;
      depth++;
    }
    if (right > bestRow + 1u) {
      stackLeft[depth] = bestRow;
      stackRight[depth] = right;
      stackParent[depth] = splitImportance;
      depth++;
    }
  }
}`,body:`let leftAnchor = atomicLoad(&leftAnchors[leftAnchorsOffset + index]);
  let rightAnchor = atomicLoad(&rightAnchors[rightAnchorsOffset + index]);
  if (!(leftAnchor < index && index < rightAnchor)) {
    return;
  }
  if (rightAnchor - leftAnchor - 1u <= FINISH_SPAN_LIMIT) {
    // The first interior row finishes the whole interval; its siblings have nothing to reset.
    if (index == leftAnchor + 1u) {
      finishInterval(leftAnchor, rightAnchor);
    }
    return;
  }
  atomicStore(&bestKeys[bestKeysOffset + leftAnchor], 0u);
  atomicStore(&bestRows[bestRowsOffset + leftAnchor], 0xffffffffu);`}):u(e,{...l,id:`${t.id}-reset`,variant:`importance-reset`,bindings:[...o,s,c],body:`${N(`index`)}
  atomicStore(&bestKeys[bestKeysOffset + leftAnchor], 0u);
  atomicStore(&bestRows[bestRowsOffset + leftAnchor], 0xffffffffu);`}),u(e,{...l,id:`${t.id}-distance`,variant:`importance-distance-${_}`,bindings:f,declarations:g,body:`${N(`index`)}
  lineOpaqueZero = leftAnchor >> 31u;
  let distance = ${y};
  // Canonical +0 so equal distances always have equal bits.
  let key = select(bitcast<u32>(distance), 0u, distance <= 0.0);
  distanceKeys[distanceKeysOffset + index] = key;
  atomicMax(&bestKeys[bestKeysOffset + leftAnchor], key);`}),u(e,{...l,id:`${t.id}-argmax`,variant:`importance-argmax`,bindings:[...o,{name:`distanceKeys`,view:n.distanceKeys,type:`u32`,access:`read`},s,c],body:`${N(`index`)}
  if (distanceKeys[distanceKeysOffset + index] == atomicLoad(&bestKeys[bestKeysOffset + leftAnchor])) {
    atomicMin(&bestRows[bestRowsOffset + leftAnchor], index);
  }`}),u(e,{...l,id:`${t.id}-split`,variant:`importance-split`,bindings:[{name:`leftAnchors`,view:n.leftAnchors,type:`u32`,access:`read_write`},{name:`rightAnchors`,view:n.rightAnchors,type:`u32`,access:`read_write`},{name:`distanceKeys`,view:n.distanceKeys,type:`u32`,access:`read`},s,c,{name:`importance`,view:t.importance,type:`u32`,access:`read_write`},{name:`status`,view:t.status,type:`atomic<u32>`,access:`read_write`}],body:`${N(`index`)}
  if (atomicLoad(&bestKeys[bestKeysOffset + leftAnchor]) == 0u) {
    importance[importanceOffset + index] = 0u;
    leftAnchors[leftAnchorsOffset + index] = index;
    rightAnchors[rightAnchorsOffset + index] = index;
    return;
  }
  let splitRow = atomicLoad(&bestRows[bestRowsOffset + leftAnchor]);
  if (index == splitRow) {
    // Non-negative f32 bits order like their values, so u32 min is f32 min.
    let parentImportance = min(
      importance[importanceOffset + leftAnchor],
      importance[importanceOffset + rightAnchor]
    );
    importance[importanceOffset + index] = min(distanceKeys[distanceKeysOffset + index], parentImportance);
    leftAnchors[leftAnchorsOffset + index] = index;
    rightAnchors[rightAnchorsOffset + index] = index;
    return;
  }
  if (index < splitRow) {
    rightAnchors[rightAnchorsOffset + index] = splitRow;
  } else {
    leftAnchors[leftAnchorsOffset + index] = splitRow;
  }
  atomicStore(&status[statusOffset], 1u);`})]}function I(e,t){return u(e,{id:t.id,operation:k,variant:`importance-unresolved`,bindings:[{name:`leftAnchors`,view:t.scratch.leftAnchors,type:`u32`,access:`read`},{name:`rightAnchors`,view:t.scratch.rightAnchors,type:`u32`,access:`read`},{name:`importance`,view:t.importance,type:`u32`,access:`read_write`}],invocationCount:t.importance.length,body:`${N(`index`)}
  importance[importanceOffset + index] = min(
    importance[importanceOffset + leftAnchor],
    importance[importanceOffset + rightAnchor]
  );`})}function L(e,t){let n=t.lineOffsets.length-1;return u(e,{id:t.id,operation:k,variant:`keep-mask`,bindings:[{name:`lineOffsets`,view:t.lineOffsets,type:`u32`,access:`read`},{name:`importance`,view:t.importance,type:`f32`,access:`read`},{name:`parameters`,view:t.parameters,type:`f32`,access:`read`},{name:`outputMask`,view:t.outputMask,type:`u32`,access:`read_write`},{name:`rowIds`,view:t.rowIds,type:`u32`,access:`read_write`}],invocationCount:t.importance.length,declarations:`const LINE_COUNT: u32 = ${n}u;`,body:`rowIds[rowIdsOffset + index] = index;
  let tolerance = parameters[parametersOffset];
  let inLine = index >= lineOffsets[lineOffsetsOffset] &&
    index < lineOffsets[lineOffsetsOffset + LINE_COUNT];
  let keep = inLine && importance[importanceOffset + index] > tolerance;
  outputMask[outputMaskOffset + index] = select(0u, 1u, keep);`})}function R(e,t){let n=t.lineOffsets.length-1,r=[{name:`lineOffsets`,view:t.lineOffsets,type:`u32`,access:`read`},{name:`compactRows`,view:t.compactRows,type:`u32`,access:`read`},{name:`requiredCount`,view:t.requiredCount,type:`u32`,access:`read`}];return t.lineCounts&&r.push({name:`lineCounts`,view:t.lineCounts,type:`u32`,access:`read_write`}),t.lineStarts&&r.push({name:`lineStarts`,view:t.lineStarts,type:`u32`,access:`read_write`}),u(e,{id:t.id,operation:k,variant:`kept-ranges`,bindings:r,invocationCount:n,declarations:`const COMPACT_CAPACITY: u32 = ${t.compactRows.length}u;

// In-kernel lower bound on data-dependent keys; GPUGallopingSearch is a batch node and would
// add a pass and a buffer.
fn lowerBoundKeptRow(row: u32, count: u32) -> u32 {
  var low = 0u;
  var high = count;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (compactRows[compactRowsOffset + middle] < row) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}`,body:`let keptCount = min(requiredCount[requiredCountOffset], COMPACT_CAPACITY);
  let lineStart = lineOffsets[lineOffsetsOffset + index];
  let lineEnd = max(lineOffsets[lineOffsetsOffset + index + 1u], lineStart);
  let first = lowerBoundKeptRow(lineStart, keptCount);
  let last = lowerBoundKeptRow(lineEnd, keptCount);
  ${t.lineCounts?`lineCounts[lineCountsOffset + index] = last - first;`:``}
  ${t.lineStarts?`lineStarts[lineStartsOffset + index] = first;`:``}`})}function z(t,n=new Float32Array(4)){if(n.length<4)throw Error(`Line simplification target must hold 4 elements`);let{tolerance:r}=t;return T(`GPULineSimplification`,`tolerance`,r,!0,!0),E(`GPULineSimplification`,t.method===void 0||[`douglas-peucker`,`visvalingam`].includes(t.method),`method must be douglas-peucker or visvalingam; received ${t.method}`),(t.method??`douglas-peucker`)===`douglas-peucker`&&e(`GPULineSimplification`,t.spatialContext,r),n.set([r,0,0,0]),n}var B=`GPULineSimplification`,V=`let previousRow = previousRows[previousRowsOffset + index];
  let nextRow = nextRows[nextRowsOffset + index];
  if (!(previousRow < index && index < nextRow)) {
    return;
  }`;function H(e,t){let n=t.lineOffsets.length-1,{scratch:r}=t;return u(e,{id:t.id,operation:B,variant:`visvalingam-init`,bindings:[{name:`lineOffsets`,view:t.lineOffsets,type:`u32`,access:`read`},{name:`previousRows`,view:r.previousRows,type:`u32`,access:`read_write`},{name:`nextRows`,view:r.nextRows,type:`u32`,access:`read_write`},{name:`areaKeys`,view:r.areaKeys,type:`u32`,access:`read_write`},{name:`floorKeys`,view:r.floorKeys,type:`u32`,access:`read_write`},{name:`pendingFlags`,view:r.pendingFlags,type:`u32`,access:`read_write`},{name:`importance`,view:t.importance,type:`u32`,access:`read_write`}],invocationCount:t.importance.length,declarations:`const LINE_COUNT: u32 = ${n}u;
const ROW_COUNT: u32 = ${t.importance.length}u;
const ENDPOINT_IMPORTANCE: u32 = ${A}u;`,body:`areaKeys[areaKeysOffset + index] = 0u;
  floorKeys[floorKeysOffset + index] = 0u;
  pendingFlags[pendingFlagsOffset + index] = 0u;
  previousRows[previousRowsOffset + index] = index;
  nextRows[nextRowsOffset + index] = index;
  importance[importanceOffset + index] = 0u;
  let firstRow = lineOffsets[lineOffsetsOffset];
  let endRow = lineOffsets[lineOffsetsOffset + LINE_COUNT];
  if (index < firstRow || index >= endRow) {
    return;
  }
  // Last line whose start is <= index (empty lines share a start with the next line).
  var low = 0u;
  var high = LINE_COUNT + 1u;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (lineOffsets[lineOffsetsOffset + middle] <= index) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  let line = low - 1u;
  let lineStart = lineOffsets[lineOffsetsOffset + line];
  let lineLast = min(lineOffsets[lineOffsetsOffset + line + 1u], ROW_COUNT) - 1u;
  if (index == lineStart || index >= lineLast) {
    importance[importanceOffset + index] = ENDPOINT_IMPORTANCE;
    return;
  }
  previousRows[previousRowsOffset + index] = index - 1u;
  nextRows[nextRowsOffset + index] = index + 1u;`})}function U(e,t){let{scratch:n,gate:r,neighborhoodRadius:i}=t,a={operation:B,invocationCount:t.importance.length,condition:r.condition,extraResources:r.extraResources},o=e=>[{name:`previousRows`,view:n.previousRows,type:`u32`,access:e},{name:`nextRows`,view:n.nextRows,type:`u32`,access:e}],s={name:`floorKeys`,view:n.floorKeys,type:`atomic<u32>`,access:`read_write`},c=(e,t)=>`positions[positionsOffset + 2u * ${e} + ${t}u]`;return[u(e,{...a,id:`${t.id}-area`,variant:`visvalingam-area`,bindings:[{name:`positions`,view:t.positions,type:`f32`,access:`read`},...o(`read`),{name:`areaKeys`,view:n.areaKeys,type:`u32`,access:`read_write`}],declarations:j,body:`${V}
  lineOpaqueZero = previousRow >> 31u;
  let originX = ${c(`previousRow`,0)};
  let originY = ${c(`previousRow`,1)};
  let toMiddleX = ${c(`index`,0)} - originX;
  let toMiddleY = ${c(`index`,1)} - originY;
  let toNextX = ${c(`nextRow`,0)} - originX;
  let toNextY = ${c(`nextRow`,1)} - originY;
  let cross = lineProduct(toMiddleX, toNextY) - lineProduct(toMiddleY, toNextX);
  // abs() makes the key a canonical non-negative f32 whose bits order like its value.
  areaKeys[areaKeysOffset + index] = bitcast<u32>(abs(cross) * 0.5);`}),u(e,{...a,id:`${t.id}-mark`,variant:`visvalingam-mark-${i}`,bindings:[...o(`read`),{name:`areaKeys`,view:n.areaKeys,type:`u32`,access:`read`},s,{name:`pendingFlags`,view:n.pendingFlags,type:`u32`,access:`read_write`},{name:`importance`,view:t.importance,type:`u32`,access:`read_write`},{name:`status`,view:t.status,type:`atomic<u32>`,access:`read_write`}],declarations:`const NEIGHBORHOOD_RADIUS: u32 = ${i}u;

// True when a surviving row within the neighborhood orders before (key, row).
fn hasSmallerNeighbor(row: u32, key: u32, forward: bool) -> bool {
  var cursor = row;
  for (var step = 0u; step < NEIGHBORHOOD_RADIUS; step++) {
    cursor = select(previousRows[previousRowsOffset + cursor], nextRows[nextRowsOffset + cursor], forward);
    // Endpoints and rows outside a line are not undecided interior rows: stop the walk.
    if (!(previousRows[previousRowsOffset + cursor] < cursor &&
        cursor < nextRows[nextRowsOffset + cursor])) {
      return false;
    }
    let neighborKey = areaKeys[areaKeysOffset + cursor];
    if (neighborKey < key || (neighborKey == key && cursor < row)) {
      return true;
    }
  }
  return false;
}`,body:`${V}
  let key = areaKeys[areaKeysOffset + index];
  if (hasSmallerNeighbor(index, key, false) || hasSmallerNeighbor(index, key, true)) {
    atomicStore(&status[statusOffset], 1u);
    return;
  }
  importance[importanceOffset + index] = max(key, atomicLoad(&floorKeys[floorKeysOffset + index]));
  pendingFlags[pendingFlagsOffset + index] = 1u;`}),u(e,{...a,id:`${t.id}-unlink`,variant:`visvalingam-unlink`,bindings:[...o(`read_write`),s,{name:`pendingFlags`,view:n.pendingFlags,type:`u32`,access:`read_write`},{name:`importance`,view:t.importance,type:`u32`,access:`read`}],body:`if (pendingFlags[pendingFlagsOffset + index] == 0u) {
    return;
  }
  let previousRow = previousRows[previousRowsOffset + index];
  let nextRow = nextRows[nextRowsOffset + index];
  let effectiveArea = importance[importanceOffset + index];
  nextRows[nextRowsOffset + previousRow] = nextRow;
  previousRows[previousRowsOffset + nextRow] = previousRow;
  atomicMax(&floorKeys[floorKeysOffset + previousRow], effectiveArea);
  atomicMax(&floorKeys[floorKeysOffset + nextRow], effectiveArea);
  previousRows[previousRowsOffset + index] = index;
  nextRows[nextRowsOffset + index] = index;
  pendingFlags[pendingFlagsOffset + index] = 0u;`})]}function W(e,t){return u(e,{id:t.id,operation:B,variant:`visvalingam-unresolved`,bindings:[{name:`previousRows`,view:t.scratch.previousRows,type:`u32`,access:`read`},{name:`nextRows`,view:t.scratch.nextRows,type:`u32`,access:`read`},{name:`importance`,view:t.importance,type:`u32`,access:`read_write`}],invocationCount:t.importance.length,declarations:`const ENDPOINT_IMPORTANCE: u32 = ${A}u;`,body:`${V}
  importance[importanceOffset + index] = ENDPOINT_IMPORTANCE;`})}var G=[`count`,`overflow`,`candidateOverflow`,`requiredCount`,`converged`,`iterationCount`],K=[`ids`,`outputMask`,`lineCounts`,`lineStarts`,`status`];function q(e,t,n){if(!t)return;let r=o(t,K),i=r.status;if(i){let t=t=>E(e,typeof t==`string`&&G.includes(t),`output.status.${String(t)} is unsupported; use the named selection or convergence diagnostics`);for(let e=i;e&&!s(e);e=Object.getPrototypeOf(e))for(let n of Reflect.ownKeys(e)){if(e!==i){let t=Object.getOwnPropertyDescriptor(e,n);if(n===`constructor`||t&&typeof t.value==`function`)continue}t(n)}}let a=i&&o(i,G),c=r.ids!==void 0;for(let t of[`count`,`overflow`,`requiredCount`,`candidateOverflow`])E(e,c||a?.[t]===void 0,`output.status.${t} requires output.ids for selection; omit selection diagnostics in importance-only mode`);for(let t of[`outputMask`,`lineCounts`,`lineStarts`])E(e,c||r[t]===void 0,`output.${t} requires output.ids for selection`);return E(e,n||a?.converged===void 0&&a?.iterationCount===void 0,`output.status.converged and iterationCount require computeImportance`),Object.freeze({...r,status:a})}function J(e){let t=o(e,[`id`,`positions`,`lineOffsets`,`spatialContext`,`timestamps`,`temporalContext`,`method`,`metric`,`neighborhoodRadius`,`importance`,`computeImportance`,`parameters`,`maximumIterations`,`finishSpanLimit`,`output`]);return Object.freeze({...t,spatialContext:t.spatialContext&&i(t.spatialContext),temporalContext:_(t.temporalContext),output:q(t.id??`line-simplification`,t.output,t.computeImportance!==!1)})}var Y=`GPULineSimplification`,X=Object.freeze({"douglas-peucker":Object.freeze({...t,measure:`distance`}),visvalingam:Object.freeze({...t,measure:`area`})});function Z(e){let{output:t}=e;return{selection:t?.ids?t:void 0,status:t?.status}}var Q=1024,$=4,ee=3,te=class{id;props;spatialContext;sphereRadius;method;neighborhoodRadius;metric;maximumIterations;finishSpanLimit;computeImportance;estimatedCommandNodeCount;constructor(e){e=J(e),this.id=e.id??`line-simplification`,this.method=e.method??`douglas-peucker`,this.spatialContext=n(this.id,e.spatialContext,this.method===`visvalingam`?X.visvalingam:X[`douglas-peucker`]),this.sphereRadius=r(this.spatialContext),this.props=e,this.metric=e.metric??`segment`,this.neighborhoodRadius=e.neighborhoodRadius??3,this.maximumIterations=e.maximumIterations??(this.method===`visvalingam`?256:64),this.computeImportance=e.computeImportance??!0,this.finishSpanLimit=e.finishSpanLimit??32,d(this.id,`finishSpanLimit`,this.finishSpanLimit,0,128);let{id:t,metric:i,maximumIterations:a,method:o,neighborhoodRadius:s}=this,{selection:c,status:l}=Z(e);if(o!==`douglas-peucker`&&o!==`visvalingam`)throw Error(`${t} method must be 'douglas-peucker' or 'visvalingam'`);if(o===`visvalingam`){if(this.sphereRadius!==void 0)throw Error(`${t} method 'visvalingam' is planar only; project positions to a planar frame first`);if(i!==`segment`)throw Error(`${t} method 'visvalingam' does not support metric '${i}'`);d(t,`neighborhoodRadius`,s,1,8)}if(i!==`segment`&&i!==`time-ratio`)throw Error(`${t} metric must be 'segment' or 'time-ratio'`);d(t,`maximumIterations`,a,1,Q),f(e.positions,[`float32x2`],`${t} positions`);let u=e.positions.length;if(u<1)throw Error(`${t} needs at least one position`);if(f(e.lineOffsets,[`uint32`],`${t} lineOffsets`),e.lineOffsets.length<2)throw Error(`${t} lineOffsets needs two rows`);let _=e.lineOffsets.length-1;if(f(e.importance,[`float32`],`${t} importance`),e.importance.length!==u)throw Error(`${t} importance length must equal positions length`);if(i===`time-ratio`&&this.computeImportance){let{timestamps:n,temporalContext:r}=e;E(t,n!=null,`metric 'time-ratio' requires timestamps`),f(n,[`float32`,`uint32x2`],`${t} timestamps`),E(t,n.length===u,`timestamps length must equal positions length (${u})`),g(`${t} temporalContext`,n,r)}if((l?.converged||l?.iterationCount)&&!this.computeImportance)throw Error(`${t} output.status.converged and iterationCount require computeImportance`);for(let[e,n]of[[`converged`,l?.converged],[`iterationCount`,l?.iterationCount]])if(n&&(f(n,[`uint32`],`${t} output.status.${e}`),n.length<1))throw Error(`${t} output.status.${e} needs one row`);if(c){if(!e.parameters)throw Error(`${t} parameters are required to select rows`);if(f(e.parameters,[`float32`],`${t} parameters`),e.parameters.length<4)throw Error(`${t} parameters must hold 4 float32 values`);if(h(t,c),c.outputMask&&(f(c.outputMask,[`uint32`],`${t} output.outputMask`),c.outputMask.length!==u))throw Error(`${t} output.outputMask length must equal positions length`);for(let[e,n]of[[`lineCounts`,c.lineCounts],[`lineStarts`,c.lineStarts]])if(n&&(f(n,[`uint32`],`${t} output.${e}`),n.length!==_))throw Error(`${t} output.${e} length must equal the line count`)}if(!this.computeImportance&&!c)throw Error(`${t} requires computeImportance or selected output`);let v=(o===`visvalingam`?ee:$)+1;this.estimatedCommandNodeCount=(this.computeImportance?3+a*v+ +(i===`time-ratio`&&e.timestamps?.format===`uint32x2`)+(l?.converged||l?.iterationCount?1:0):0)+(c?2+(c.lineCounts||c.lineStarts?1:0):0),p(t,this.estimatedCommandNodeCount);let y=[e.positions,e.lineOffsets,e.timestamps,e.parameters];this.computeImportance||y.push(e.importance),m(t,[this.computeImportance?e.importance:void 0,l?.converged,l?.iterationCount,c?.ids,c?.status.count,c?.status.overflow,c?.status.candidateOverflow,c?.status.requiredCount,c?.outputMask,c?.lineCounts,c?.lineStarts],y)}getCommandNodes(e){let{props:t,id:n}=this,{selection:r,status:i}=Z(t);D(e,n,Object.fromEntries([t.positions,t.lineOffsets,this.computeImportance&&this.metric===`time-ratio`?t.timestamps:void 0,t.importance,r?t.parameters:void 0,i?.converged,i?.iterationCount,r?.ids,r?.status.count,r?.status.overflow,r?.status.candidateOverflow,r?.status.requiredCount,r?.outputMask,r?.lineCounts,r?.lineStarts].map((e,t)=>[String(t),e]))),O(e,n,{rowColumnsAndScan:t.positions.length*4,iterationState:16,iterationDispatch:12});let o=[];if(this.computeImportance){let r;if(this.metric===`time-ratio`&&t.timestamps){if(t.timestamps.format===`uint32x2`){r=a(e,`${n}-relative-times`,`float32`,t.positions.length);let i=new v({id:`${n}-relative-times`,timestamps:t.timestamps,trackOffsets:t.lineOffsets,output:r});o.push(...i.getCommandNodes(e))}else r=t.timestamps}o.push(...this._getImportanceNodes(e,r))}return r&&t.parameters&&o.push(...this._getSelectionNodes(e,r,t.parameters)),o}_getVisvalingamNodes(e){let{props:t,id:n,maximumIterations:r}=this,i=t.positions.length,o={previousRows:a(e,`${n}-previous-rows`,`uint32`,i),nextRows:a(e,`${n}-next-rows`,`uint32`,i),areaKeys:a(e,`${n}-area-keys`,`uint32`,i),floorKeys:a(e,`${n}-floor-keys`,`uint32`,i),pendingFlags:a(e,`${n}-pending-flags`,`uint32`,i)},s=y(e,`${n}-rounds`,Y,i),c=[C(e,{id:`${n}-rounds-reset`,operation:Y,state:s}),H(e,{id:`${n}-init`,lineOffsets:t.lineOffsets,scratch:o,importance:t.importance})];for(let i=0;i<r;i++){let a=`${n}-round-${i}`;c.push(...U(e,{id:a,neighborhoodRadius:this.neighborhoodRadius,positions:t.positions,scratch:o,importance:t.importance,status:s.status,gate:x(s,a)}),b(e,{id:`${a}-gate`,operation:Y,state:s,maximumIterations:r}))}c.push(W(e,{id:`${n}-unresolved`,scratch:o,importance:t.importance}));let l=t.output?.status;return(l?.converged||l?.iterationCount)&&c.push(S(e,{id:`${n}-status`,operation:Y,state:s,converged:l.converged,iterationCount:l.iterationCount})),c}_getImportanceNodes(e,t){if(this.method===`visvalingam`)return this._getVisvalingamNodes(e);let{props:n,id:r,maximumIterations:i}=this,o=n.positions.length,s={leftAnchors:a(e,`${r}-left-anchors`,`uint32`,o),rightAnchors:a(e,`${r}-right-anchors`,`uint32`,o),distanceKeys:a(e,`${r}-distance-keys`,`uint32`,o),bestKeys:a(e,`${r}-best-keys`,`uint32`,o),bestRows:a(e,`${r}-best-rows`,`uint32`,o)},c=y(e,`${r}-rounds`,Y,o),l=[C(e,{id:`${r}-rounds-reset`,operation:Y,state:c}),P(e,{id:`${r}-init`,lineOffsets:n.lineOffsets,scratch:s,importance:n.importance})];for(let a=0;a<i;a++){let o=`${r}-round-${a}`;l.push(...F(e,{id:o,metric:this.metric,positions:n.positions,timestamps:t,scratch:s,importance:n.importance,status:c.status,gate:x(c,o),finishSpanLimit:this.finishSpanLimit,sphereRadius:this.sphereRadius}),b(e,{id:`${o}-gate`,operation:Y,state:c,maximumIterations:i}))}l.push(I(e,{id:`${r}-unresolved`,scratch:s,importance:n.importance}));let u=n.output?.status;return(u?.converged||u?.iterationCount)&&l.push(S(e,{id:`${r}-status`,operation:Y,state:c,converged:u.converged,iterationCount:u.iterationCount})),l}_getSelectionNodes(e,t,n){let{props:r,id:i}=this,o=r.positions.length,s=t.outputMask??a(e,`${i}-keep-mask`,`uint32`,o),u=a(e,`${i}-row-ids`,`uint32`,o),d=a(e,`${i}-compact-rows`,`uint32`,o),f=a(e,`${i}-kept-total`,`uint32`,1),p=[L(e,{id:`${i}-keep-mask`,lineOffsets:r.lineOffsets,importance:r.importance,parameters:n,outputMask:s,rowIds:u}),...new c({id:`${i}-compaction`,input:u,flags:s,output:d,count:f}).getCommandNodes(e),l(e,{id:`${i}-publish`,operation:Y,requiredCount:f,compactIds:d,output:t})];return(t.lineCounts||t.lineStarts)&&p.push(R(e,{id:`${i}-line-ranges`,lineOffsets:r.lineOffsets,compactRows:d,requiredCount:f,lineCounts:t.lineCounts,lineStarts:t.lineStarts})),p}};export{Q as n,z as r,te as t};