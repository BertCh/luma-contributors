import{s as e}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t}from"./binary-search-wgsl-KqEjkes6.js";import{c as n,i as r,p as i}from"./wgsl-common-BKrfDSni.js";import{t as a}from"./line-segmentize-kernels-D9Xa50ky.js";import{n as o}from"./uint64-wgsl-j3I60ZlC.js";var s=4294967295,c=`
${o}
${r}
${n}
${i}

const CLIP_SIGN_BIT = 0x80000000u;
// Six signed float32 products, including a half-step for midpoint rounding, in units of 2^-299.
// A product needs at most 507 + 48 bits; six terms and their sign fit in 18 words.
const CLIP_PRODUCT_WORDS = 18u;

fn compareClipCoordinates(first: f32, second: f32) -> i32 {
  let firstKey = getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(first));
  let secondKey = getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(second));
  return i32(firstKey > secondKey) - i32(firstKey < secondKey);
}

fn getClipSignificand(bits: u32, exponent: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
}

// Coordinates are in (constrained, free) order and sorted by the constrained coordinate.
// The sign of crossing - value is the sign of
// first.y * (second.x - bound) + second.y * (bound - first.x) - value * (second.x - first.x).
// Expand the products so no float subtraction can erase a small bound or a small endpoint.
// With midpoint=true, value is the midpoint between valueWord and the next positive float32.
fn compareRectangleCrossing(
  first: vec2<f32>, second: vec2<f32>, bound: f32, valueWord: u32, midpoint: bool
) -> i32 {
  let firstWords = vec2<u32>(bitcast<u32>(first.x), bitcast<u32>(first.y));
  let secondWords = vec2<u32>(bitcast<u32>(second.x), bitcast<u32>(second.y));
  let boundWord = bitcast<u32>(bound);
  var leftWords = array<u32, 6>(
    firstWords.y, firstWords.y ^ CLIP_SIGN_BIT, secondWords.y, secondWords.y ^ CLIP_SIGN_BIT,
    valueWord, valueWord ^ CLIP_SIGN_BIT
  );
  var rightWords = array<u32, 6>(
    secondWords.x, boundWord, boundWord, firstWords.x, firstWords.x, secondWords.x
  );
  var difference: array<u32, CLIP_PRODUCT_WORDS>;
  for (var term = 0u; term < 6u; term++) {
    let left = leftWords[term];
    let right = rightWords[term];
    let leftExponent = (left >> 23u) & 255u;
    let rightExponent = (right >> 23u) & 255u;
    let halfStep = midpoint && term >= 4u;
    let leftSignificand = getClipSignificand(left, leftExponent);
    let product = multiplyUint32Wide(
      select(leftSignificand, 2u * leftSignificand + 1u, halfStep),
      getClipSignificand(right, rightExponent)
    );
    if (all(product == vec2<u32>(0u))) { continue; }
    let shift = max(leftExponent, 1u) + max(rightExponent, 1u) - 1u - u32(halfStep);
    let firstWord = shift / 32u;
    let offset = shift % 32u;
    let lower = shiftLeftUint64(product, offset);
    let upper = shiftRightUint64(product, 64u - offset);
    let productWords = vec3<u32>(lower.y, lower.x, upper.y);
    let negative = (left ^ right) >> 31u;
    let signMask = 0u - negative;
    var carry = negative;
    for (var word = firstWord; word < CLIP_PRODUCT_WORDS; word++) {
      let relative = word - firstWord;
      if (relative >= 3u && carry == negative) { break; }
      let addend = select(0u, productWords[min(relative, 2u)], relative < 3u) ^ signMask;
      let partial = difference[word] + addend;
      let total = partial + carry;
      carry = u32(partial < addend || total < partial);
      difference[word] = total;
    }
  }
  if ((difference[CLIP_PRODUCT_WORDS - 1u] & CLIP_SIGN_BIT) != 0u) { return -1i; }
  for (var word = 0u; word < CLIP_PRODUCT_WORDS; word++) {
    if (difference[word] != 0u) { return 1i; }
  }
  return 0i;
}

fn getExactRectangleCrossing(start: vec2<f32>, end: vec2<f32>, bound: f32, axis: u32) -> vec2<f32> {
  let startOrdered = select(start, start.yx, axis == 1u);
  let endOrdered = select(end, end.yx, axis == 1u);
  let reversed = compareClipCoordinates(startOrdered.x, endOrdered.x) > 0i;
  let first = select(startOrdered, endOrdered, reversed);
  let second = select(endOrdered, startOrdered, reversed);
  // A true endpoint intersection can copy its free coordinate, including signed zero.
  if (compareClipCoordinates(bound, first.x) == 0i || bitcast<u32>(first.y) == bitcast<u32>(second.y)) {
    return select(vec2<f32>(bound, first.y), vec2<f32>(first.y, bound), axis == 1u);
  }
  if (compareClipCoordinates(bound, second.x) == 0i) {
    return select(vec2<f32>(bound, second.y), vec2<f32>(second.y, bound), axis == 1u);
  }
  let sign = compareRectangleCrossing(first, second, bound, 0u, false);
  let signWord = select(0u, CLIP_SIGN_BIT, sign < 0i);
  let firstMagnitude = vec2<f32>(first.x, bitcast<f32>(bitcast<u32>(first.y) ^ signWord));
  let secondMagnitude = vec2<f32>(second.x, bitcast<f32>(bitcast<u32>(second.y) ^ signWord));
  // Positive finite float32 words are ordered. Search for the floor, then compare the exact
  // midpoint for nearest-even rounding. The free coordinate is between the two endpoint values.
  var lowerWord = 0u;
  var upperWord = max(bitcast<u32>(first.y) & 0x7fffffffu, bitcast<u32>(second.y) & 0x7fffffffu);
  if (sign == 0i) { upperWord = 0u; }
  for (var step = 0u; step < 31u && lowerWord < upperWord; step++) {
    let middle = lowerWord + (upperWord - lowerWord + 1u) / 2u;
    if (compareRectangleCrossing(firstMagnitude, secondMagnitude, bound, middle, false) >= 0i) {
      lowerWord = middle;
    } else {
      upperWord = middle - 1u;
    }
  }
  // A crossing at the largest finite word cannot require rounding up.
  if (lowerWord < 0x7f7fffffu && sign != 0i) {
    let midpointSign = compareRectangleCrossing(firstMagnitude, secondMagnitude, bound, lowerWord, true);
    if (midpointSign > 0i || (midpointSign == 0i && (lowerWord & 1u) != 0u)) {
      lowerWord += 1u;
    }
  }
  let freeCoordinate = bitcast<f32>(lowerWord | signWord);
  return select(vec2<f32>(bound, freeCoordinate), vec2<f32>(freeCoordinate, bound), axis == 1u);
}

fn hasWideClipCoordinates(first: vec2<f32>, second: vec2<f32>) -> bool {
  // Opposite signs at this magnitude can overflow a float32 endpoint difference.
  return any(max(abs(first), abs(second)) >= vec2<f32>(bitcast<f32>(0x7f000000u)));
}

fn isSubnormalClipCoordinate(coordinate: f32) -> bool {
  let magnitude = bitcast<u32>(coordinate) & 0x7fffffffu;
  return magnitude != 0u && magnitude < 0x00800000u;
}

fn hasSubnormalClipPosition(point: vec2<f32>) -> bool {
  return isSubnormalClipCoordinate(point.x) || isSubnormalClipCoordinate(point.y);
}

fn isClipDivisionInRange(difference: f32) -> bool {
  // WGSL specifies f32 division accuracy for divisors with magnitude in [2^-126, 2^126].
  let magnitude = bitcast<u32>(difference) & 0x7fffffffu;
  return magnitude >= 0x00800000u && magnitude <= 0x7e800000u;
}

fn isInteriorClipParameter(parameter: f32) -> bool {
  // A subnormal parameter may already have lost precision or flush before interpolation.
  return parameter >= bitcast<f32>(0x00800000u) && parameter < 1.0;
}

fn losesPolygonCrossingPrecision(
  first: vec2<f32>, second: vec2<f32>, bound: f32, axis: u32, parameter: f32, freeCoordinate: f32
) -> bool {
  let otherAxis = axis ^ 1u;
  let constrainedStart = first[axis];
  let constrainedEnd = second[axis];
  let freeScale = max(abs(first[otherAxis]), abs(second[otherAxis]));
  // Re-evaluate a nonzero face erased in a large subtraction, or a small free coordinate
  // obtained by subtracting values large enough to lose a unit before cancellation.
  let lostBound = bound != 0.0 && abs(bound) <= abs(constrainedStart) * 0.0000002384185791015625 &&
    constrainedStart + parameter * (constrainedEnd - constrainedStart) != bound;
  let cancelledFree = freeScale >= 16777216.0 &&
    abs(freeCoordinate) <= freeScale * 0.0000002384185791015625;
  return lostBound || cancelledFree;
}
`,l=`
${a}
${c}

const NO_CLIP_FACE = 4u;

struct LineClip {
  startParameter: f32,
  endParameter: f32,
  startFace: u32,
  endFace: u32,
  kept: u32,
  recoverStart: u32,
  recoverEnd: u32,
}

fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

fn getLineClipBounds() -> vec4<f32> {
  return vec4<f32>(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
}

fn isOutsideClipFace(order: i32, face: u32) -> bool {
  return select(order > 0i, order < 0i, face < 2u);
}

fn getOutsideFaces(point: vec2<f32>, bounds: vec4<f32>) -> u32 {
  return u32(compareClipCoordinates(point.x, bounds.x) < 0i) |
    (u32(compareClipCoordinates(point.y, bounds.y) < 0i) << 1u) |
    (u32(compareClipCoordinates(point.x, bounds.z) > 0i) << 2u) |
    (u32(compareClipCoordinates(point.y, bounds.w) > 0i) << 3u);
}

// Compare the crossing on one face against the coordinate of another face. The exact
// comparison distinguishes a genuine corner touch from a short interval with equal f32 times.
fn compareClipFaces(
  first: vec2<f32>, second: vec2<f32>, bounds: vec4<f32>, face: u32, otherFace: u32
) -> i32 {
  let axis = face & 1u;
  if (axis == (otherFace & 1u)) {
    return compareClipCoordinates(bounds[face], bounds[otherFace]);
  }
  let firstOrdered = select(first, first.yx, axis == 1u);
  let secondOrdered = select(second, second.yx, axis == 1u);
  let reversed = compareClipCoordinates(firstOrdered.x, secondOrdered.x) > 0i;
  return compareRectangleCrossing(select(firstOrdered, secondOrdered, reversed),
    select(secondOrdered, firstOrdered, reversed), bounds[face], bitcast<u32>(bounds[otherFace]), false);
}

fn getExactClipFace(first: vec2<f32>, second: vec2<f32>, bounds: vec4<f32>, outside: u32) -> u32 {
  var selected = NO_CLIP_FACE;
  // Every face in this mask excludes the same endpoint. A crossing that still violates
  // another face has entered too early or exited too late, so that other face takes over.
  for (var face = 0u; face < 4u; face++) {
    if ((outside & (1u << face)) == 0u) { continue; }
    if (selected == NO_CLIP_FACE) {
      selected = face;
    } else if (isOutsideClipFace(compareClipFaces(first, second, bounds, selected, face), face)) {
      selected = face;
    }
  }
  return selected;
}

fn refineLineClip(
  first: vec2<f32>, second: vec2<f32>, bounds: vec4<f32>,
  outsideStart: u32, outsideEnd: u32, rounded: LineClip, forceRecovery: bool
) -> LineClip {
  let startFace = getExactClipFace(first, second, bounds, outsideStart);
  let endFace = getExactClipFace(first, second, bounds, outsideEnd);
  var kept = false;
  if (startFace == NO_CLIP_FACE) {
    // The first endpoint is already inside. Reject if the exit is that same endpoint.
    kept = compareClipCoordinates(first[endFace & 1u], bounds[endFace]) != 0i;
  } else if (endFace == NO_CLIP_FACE) {
    kept = compareClipCoordinates(second[startFace & 1u], bounds[startFace]) != 0i;
  } else {
    let order = compareClipFaces(first, second, bounds, startFace, endFace);
    kept = order != 0i && !isOutsideClipFace(order, endFace);
  }
  let collapsed = rounded.startParameter >= rounded.endParameter;
  return LineClip(rounded.startParameter, rounded.endParameter, startFace, endFace, u32(kept),
    u32(forceRecovery || collapsed || rounded.recoverStart != 0u || startFace != rounded.startFace),
    u32(forceRecovery || collapsed || rounded.recoverEnd != 0u || endFace != rounded.endFace));
}

fn clipParametersAreClose(first: f32, second: f32) -> bool {
  // With normal interior ratios, leave room for both subtractions and division to round.
  let firstWord = bitcast<u32>(first);
  let secondWord = bitcast<u32>(second);
  return max(firstWord, secondWord) - min(firstWord, secondWord) <= 16u;
}

fn getClip(row: u32) -> LineClip {
  let line = findLine(row);
  let rejected = LineClip(0.0, 1.0, NO_CLIP_FACE, NO_CLIP_FACE, 0u, 0u, 0u);
  if (line == NO_LINE || row + 1u >= min(lineOffsets[lineOffsetsOffset + line + 1u], ROW_COUNT)) {
    return rejected;
  }
  let first = getPosition(row);
  let second = getPosition(row + 1u);
  if (!isFiniteValue(first.x) || !isFiniteValue(first.y) ||
    !isFiniteValue(second.x) || !isFiniteValue(second.y)) {
    return rejected;
  }
  let bounds = getLineClipBounds();
  let outsideStart = getOutsideFaces(first, bounds);
  let outsideEnd = getOutsideFaces(second, bounds);
  if ((outsideStart & outsideEnd) != 0u) { return rejected; }
  var clip = LineClip(0.0, 1.0, NO_CLIP_FACE, NO_CLIP_FACE, 1u, 0u, 0u);
  let outside = outsideStart | outsideEnd;
  if (outside == 0u) { return clip; }
  if (hasWideClipCoordinates(first, second) ||
    hasSubnormalClipPosition(first) || hasSubnormalClipPosition(second)) {
    return refineLineClip(first, second, bounds, outsideStart, outsideEnd, clip, true);
  }

  let delta = second - first;
  var ambiguous = false;
  // Visit faces in the original Liang-Barsky order: left, right, bottom, top.
  for (var side = 0u; side < 4u; side++) {
    let face = (side >> 1u) + 2u * (side & 1u);
    let faceBit = 1u << face;
    if ((outside & faceBit) == 0u) { continue; }
    let axis = face & 1u;
    let difference = delta[axis];
    if (!isClipDivisionInRange(difference) || isSubnormalClipCoordinate(bounds[face])) {
      return refineLineClip(first, second, bounds, outsideStart, outsideEnd, clip, true);
    }
    let parameter = (bounds[face] - first[axis]) / difference;
    ambiguous = ambiguous || !isInteriorClipParameter(parameter);
    if ((outsideStart & faceBit) != 0u) {
      clip.recoverStart = u32(clip.startFace != NO_CLIP_FACE &&
        clipParametersAreClose(parameter, clip.startParameter));
      if (clip.startFace == NO_CLIP_FACE || parameter > clip.startParameter) {
        clip.startFace = face;
        clip.startParameter = parameter;
      }
    } else {
      clip.recoverEnd = u32(clip.endFace != NO_CLIP_FACE &&
        clipParametersAreClose(parameter, clip.endParameter));
      if (clip.endFace == NO_CLIP_FACE || parameter < clip.endParameter) {
        clip.endFace = face;
        clip.endParameter = parameter;
      }
    }
  }
  if (ambiguous || clip.recoverStart != 0u || clip.recoverEnd != 0u ||
    clipParametersAreClose(clip.startParameter, clip.endParameter)) {
    return refineLineClip(first, second, bounds, outsideStart, outsideEnd, clip, false);
  }
  clip.kept = u32(clip.startParameter < clip.endParameter);
  return clip;
}

fn getLineStart(row: u32) -> u32 {
  return lineOffsets[lineOffsetsOffset + findLine(row)];
}

fn isContinuation(row: u32, clip: LineClip) -> bool {
  if (clip.kept == 0u || clip.startFace != NO_CLIP_FACE || row == 0u || row <= getLineStart(row)) {
    return false;
  }
  let previous = getClip(row - 1u);
  return previous.kept != 0u && previous.endFace == NO_CLIP_FACE;
}
`,u=`
fn getClippedCrossing(row: u32, parameter: f32, face: u32, recover: bool) -> vec2<f32> {
  let first = getPosition(row);
  let second = getPosition(row + 1u);
  let bounds = getLineClipBounds();
  let axis = face & 1u;
  let bound = bounds[face];
  if (recover || !isInteriorClipParameter(parameter)) {
    return getExactRectangleCrossing(first, second, bound, axis);
  }

  let point = first + (second - first) * parameter;
  let otherAxis = axis ^ 1u;
  if (compareClipCoordinates(point[otherAxis], bounds[otherAxis]) < 0i ||
    compareClipCoordinates(point[otherAxis], bounds[otherAxis + 2u]) > 0i) {
    return getExactRectangleCrossing(first, second, bound, axis);
  }
  // Correct a rounded constrained coordinate only when it falls outside the rectangle.
  if (compareClipCoordinates(point[axis], bounds[axis]) < 0i ||
    compareClipCoordinates(point[axis], bounds[axis + 2u]) > 0i) {
    return select(vec2<f32>(bound, point.y), vec2<f32>(point.x, bound), axis == 1u);
  }
  return point;
}
`;function d(e){return`const LINE_COUNT: u32 = ${e.lineOffsets.length-1}u;
const ROW_COUNT: u32 = ${e.positions.length}u;
${l}`}function f(e){return[{name:`positions`,view:e.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:e.lineOffsets,type:`u32`,access:`read`},{name:`parameters`,view:e.parameters,type:`f32`,access:`read`}]}function p(t,n){return e(t,{id:n.id,operation:n.operation,variant:`line-count`,bindings:[...f(n),{name:`counts`,view:n.counts,type:`u32`,access:`read_write`},{name:`startFlags`,view:n.startFlags,type:`u32`,access:`read_write`}],invocationCount:n.positions.length,declarations:d(n),body:`let clip = getClip(index);
  let continues = isContinuation(index, clip);
  counts[countsOffset + index] = select(0u, select(2u, 1u, continues), clip.kept != 0u);
  startFlags[startFlagsOffset + index] = select(0u, 1u, clip.kept != 0u && !continues);`})}function m(t,n){let r=n.outputPositions.length,i=n.outputLineOffsets.length-1,a=[...f(n),{name:`starts`,view:n.starts,type:`u32`,access:`read`},{name:`lineIndices`,view:n.lineIndices,type:`u32`,access:`read`},{name:`outPositions`,view:n.outputPositions,type:`f32`,access:`read_write`},{name:`outLineOffsets`,view:n.outputLineOffsets,type:`u32`,access:`read_write`}];return n.outputSourceLineIndices&&a.push({name:`outSourceLineIndices`,view:n.outputSourceLineIndices,type:`u32`,access:`read_write`}),e(t,{id:n.id,operation:n.operation,variant:`line-emit`,bindings:a,invocationCount:n.positions.length,declarations:`${d(n)}
${u}
const CAPACITY: u32 = ${r}u;
const LINE_CAPACITY: u32 = ${i}u;
fn writeVertex(slot: u32, p: vec2<f32>) {
  if (slot < CAPACITY) {
    outPositions[outPositionsOffset + 2u * slot] = p.x;
    outPositions[outPositionsOffset + 2u * slot + 1u] = p.y;
  }
}`,body:`let clip = getClip(index);
  if (clip.kept == 0u) {
    return;
  }
  let continues = isContinuation(index, clip);
  // This exclusive scan has already counted the line on continuation rows.
  let lineIndex = lineIndices[lineIndicesOffset + index] - u32(continues);
  if (lineIndex >= LINE_CAPACITY) { return; }
  var slot = starts[startsOffset + index];
  if (!continues) {
    outLineOffsets[outLineOffsetsOffset + lineIndex] = min(slot, CAPACITY);
    ${n.outputSourceLineIndices?`outSourceLineIndices[outSourceLineIndicesOffset + lineIndex] = findLine(index);`:``}
    if (clip.startFace == NO_CLIP_FACE) {
      writeVertex(slot, getPosition(index));
    } else {
      writeVertex(slot, getClippedCrossing(index, clip.startParameter, clip.startFace, clip.recoverStart != 0u));
    }
    slot += 1u;
  }
  if (clip.endFace == NO_CLIP_FACE) {
    writeVertex(slot, getPosition(index + 1u));
  } else {
    writeVertex(slot, getClippedCrossing(index, clip.endParameter, clip.endFace, clip.recoverEnd != 0u));
  }`})}function h(n,r){let i=[{name:`starts`,view:r.starts,type:`u32`,access:`read`},{name:`lineIndices`,view:r.lineIndices,type:`u32`,access:`read`},{name:`totals`,view:r.totals,type:`u32`,access:`read_write`},{name:`overflowOut`,view:r.overflow,type:`u32`,access:`read_write`}],a=r.starts.length-1;return e(n,{id:r.id,operation:r.operation,variant:`line-publish`,bindings:i,invocationCount:1,declarations:t(`lineIndices`),body:`// The final input vertex cannot start a segment, so the exclusive scans end at the totals.
  let vertexTotal = starts[startsOffset + ${a}u];
  let lineTotal = lineIndices[lineIndicesOffset + ${a}u];
  let lineClamped = min(lineTotal, ${r.lineCapacity}u);
  var vertexPrefix = vertexTotal;
  if (lineClamped < lineTotal) {
    // The exclusive scan first counts the rejected line one row after its start.
    let firstRejected = upperBoundLineIndices(0u, ${r.starts.length}u, lineClamped) - 1u;
    vertexPrefix = starts[startsOffset + firstRejected];
  }
  totals[totalsOffset] = min(vertexPrefix, ${r.capacity}u);
  totals[totalsOffset + 1u] = lineClamped;
  totals[totalsOffset + 2u] = vertexTotal;
  totals[totalsOffset + 3u] = lineTotal;
  overflowOut[overflowOutOffset] = select(0u, 1u, vertexTotal > ${r.capacity}u || lineTotal > ${r.lineCapacity}u);`})}function g(t,n){let r=[{name:`totals`,view:n.totals,type:`u32`,access:`read`},{name:`lineOffsets`,view:n.lineOffsets,type:`u32`,access:`read_write`}],i=[[`count`,n.count,1],[`requiredCount`,n.requiredCount,3],[`vertexCount`,n.vertexCount,0],[`requiredVertexCount`,n.requiredVertexCount,2]],a=[];for(let[e,t,n]of i)t&&(r.push({name:`${e}Out`,view:t,type:`u32`,access:`read_write`}),a.push(`${e}Out[${e}OutOffset] = totals[totalsOffset + ${n}u];`));return n.sourceLineIndices&&r.push({name:`sourceLineIndices`,view:n.sourceLineIndices,type:`u32`,access:`read_write`}),e(t,{id:n.id,operation:n.operation,variant:`line-tail`,bindings:r,invocationCount:n.lineOffsets.length,body:`if (index == 0u) {
    ${a.join(`
    `)}
  }
  if (index >= totals[totalsOffset + 1u]) {
    lineOffsets[lineOffsetsOffset + index] = totals[totalsOffset];
    ${n.sourceLineIndices?`if (index < ${n.sourceLineIndices.length}u) {\n      sourceLineIndices[sourceLineIndicesOffset + index] = ${s}u;\n    }`:``}
  }`})}function _(t,n){return e(t,{id:n.id,operation:n.operation,variant:`polygon-invalid-rings`,bindings:[{name:`positions`,view:n.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:n.ringOffsets,type:`u32`,access:`read`},{name:`invalidRings`,view:n.invalidRings,type:`atomic<u32>`,access:`read_write`}],invocationCount:n.positions.length,declarations:`const LINE_COUNT: u32 = ${n.ringOffsets.length-1}u;
${a}
${i}`,body:`let word = positionsOffset + 2u * index;
  if (!isFiniteValue(positions[word]) || !isFiniteValue(positions[word + 1u])) {
    let ring = findLine(index);
    if (ring != NO_LINE) { atomicStore(&invalidRings[invalidRingsOffset + ring], 1u); }
  }`})}var v=`
${a}
${c}

fn getPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

const BOUND_SLOTS = array<u32, 4>(0u, 2u, 1u, 3u);

fn getBound() -> f32 {
  // left x >= minX, right x <= maxX, bottom y >= minY, top y <= maxY
  return parameters[parametersOffset + BOUND_SLOTS[BOUNDARY]];
}

fn isInside(p: vec2<f32>) -> bool {
  let order = compareClipCoordinates(p[BOUNDARY >> 1u], getBound());
  return select(order <= 0i, order >= 0i, (BOUNDARY & 1u) == 0u);
}

// Previous vertex of the ring that owns \`row\`, or false when the row is outside every ring.
fn getRingPrevious(row: u32) -> vec3<f32> {
  let ring = findLine(row);
  if (ring == NO_LINE || isInvalidRing(ring)) {
    return vec3<f32>(0.0);
  }
  let start = lineOffsets[lineOffsetsOffset + ring];
  let end = min(lineOffsets[lineOffsetsOffset + ring + 1u], INPUT_ROWS);
  let previous = getPosition(select(row - 1u, end - 1u, row == start));
  return vec3<f32>(previous, 1.0);
}
`,y=`
// Keep the original lexicographic interpolation direction for both windings: shared edges
// must produce matching positions even when adjacent rings walk in opposite directions.
fn getIntersection(start: vec2<f32>, end: vec2<f32>) -> vec2<f32> {
  let bound = getBound();
  let axis = BOUNDARY >> 1u;
  let otherAxis = axis ^ 1u;
  let horizontalOrder = compareClipCoordinates(end.x, start.x);
  let swap = horizontalOrder < 0i ||
    (horizontalOrder == 0i && compareClipCoordinates(end.y, start.y) < 0i);
  let first = select(start, end, swap);
  let second = select(end, start, swap);
  if (hasWideClipCoordinates(first, second) || hasSubnormalClipPosition(first) ||
    hasSubnormalClipPosition(second) || isSubnormalClipCoordinate(bound)) {
    return getExactRectangleCrossing(first, second, bound, axis);
  }
  let difference = second[axis] - first[axis];
  if (!isClipDivisionInRange(difference)) {
    return getExactRectangleCrossing(first, second, bound, axis);
  }
  let parameter = (bound - first[axis]) / difference;
  if (!isInteriorClipParameter(parameter)) {
    return getExactRectangleCrossing(first, second, bound, axis);
  }
  let freeCoordinate = first[otherAxis] + parameter * (second[otherAxis] - first[otherAxis]);
  if (losesPolygonCrossingPrecision(first, second, bound, axis, parameter, freeCoordinate)) {
    return getExactRectangleCrossing(first, second, bound, axis);
  }
  return select(vec2<f32>(bound, freeCoordinate), vec2<f32>(freeCoordinate, bound), axis == 1u);
}
`;function b(e){return`const BOUNDARY: u32 = ${e.boundary}u;
const LINE_COUNT: u32 = ${e.ringOffsets.length-1}u;
const INPUT_ROWS: u32 = ${e.positions.length}u;
fn isInvalidRing(ring: u32) -> bool {
  ${e.invalidRings?`return invalidRings[invalidRingsOffset + ring] != 0u;`:`return false;`}
}
${e.positionTurns?v.replace(`positions[positionsOffset + 2u * row],`,`positions[positionsOffset + 2u * row] + 360.0 * f32(positionTurns[positionTurnsOffset + row] - ${e.longitudeCopy??0}i),`):v}`}function x(e){return[{name:`positions`,view:e.positions,type:`f32`,access:`read`},{name:`lineOffsets`,view:e.ringOffsets,type:`u32`,access:`read`},{name:`parameters`,view:e.parameters,type:`f32`,access:`read`},...e.invalidRings?[{name:`invalidRings`,view:e.invalidRings,type:`u32`,access:`read`}]:[],...e.positionTurns?[{name:`positionTurns`,view:e.positionTurns,type:`i32`,access:`read`}]:[]]}function S(t,n){return e(t,{id:n.id,operation:n.operation,variant:`polygon-count`,bindings:[...x(n),{name:`counts`,view:n.counts,type:`u32`,access:`read_write`}],invocationCount:n.positions.length,declarations:b(n),body:`let previous = getRingPrevious(index);
  var count = 0u;
  if (previous.z != 0.0) {
    let endInside = isInside(getPosition(index));
    let startInside = isInside(previous.xy);
    count = select(select(0u, 1u, startInside), select(2u, 1u, startInside), endInside);
  }
  counts[countsOffset + index] = count;`})}function C(t,n){let r=n.outputPositions.length;return e(t,{id:n.id,operation:n.operation,variant:`polygon-emit`,bindings:[...x(n),{name:`starts`,view:n.starts,type:`u32`,access:`read`},{name:`outPositions`,view:n.outputPositions,type:`f32`,access:`read_write`},...n.outputTurns?[{name:`outputTurns`,view:n.outputTurns,type:`i32`,access:`read_write`}]:[]],invocationCount:n.positions.length,declarations:`${b(n)}
${y}
const CAPACITY: u32 = ${r}u;
fn writeVertex(slot: u32, p: vec2<f32>) {
  if (slot < CAPACITY) {
    ${n.outputTurns?`let turn = select(i32(floor((p.x + 180.0) / 360.0)), 0i, abs(p.x) <= 180.0);
    outPositions[outPositionsOffset + 2u * slot] = p.x - 360.0 * f32(turn);
    outputTurns[outputTurnsOffset + slot] = turn;`:`outPositions[outPositionsOffset + 2u * slot] = p.x;`}
    outPositions[outPositionsOffset + 2u * slot + 1u] = p.y;
  }
}
fn writeKeptVertex(slot: u32, row: u32, position: vec2<f32>) {
  ${n.positionTurns&&n.outputTurns?`if (slot < CAPACITY) {
    // Copy the original bits; reconstructing then wrapping a kept vertex loses precision.
    outPositions[outPositionsOffset + 2u * slot] = positions[positionsOffset + 2u * row];
    outPositions[outPositionsOffset + 2u * slot + 1u] = positions[positionsOffset + 2u * row + 1u];
    outputTurns[outputTurnsOffset + slot] = positionTurns[positionTurnsOffset + row] - ${n.longitudeCopy??0}i;
  }`:`writeVertex(slot, position);`}
}`,body:`let previous = getRingPrevious(index);
  if (previous.z == 0.0) {
    return;
  }
  let end = getPosition(index);
  let endInside = isInside(end);
  let startInside = isInside(previous.xy);
  var slot = starts[startsOffset + index];
  if (endInside) {
    if (!startInside) {
      writeVertex(slot, getIntersection(previous.xy, end));
      slot += 1u;
    }
    writeKeptVertex(slot, index, end);
  } else if (startInside) {
    writeVertex(slot, getIntersection(previous.xy, end));
  }`})}function w(t,n){let r=n.starts.length;return e(t,{id:n.id,operation:n.operation,variant:`polygon-offsets`,bindings:[{name:`inputOffsets`,view:n.inputOffsets,type:`u32`,access:`read`},{name:`starts`,view:n.starts,type:`u32`,access:`read`},{name:`counts`,view:n.counts,type:`u32`,access:`read`},{name:`outputOffsets`,view:n.outputOffsets,type:`u32`,access:`read_write`},{name:`stageFlags`,view:n.stageFlags,type:`u32`,access:`read_write`}],invocationCount:n.outputOffsets.length,declarations:`const ROWS: u32 = ${r}u;
const CAPACITY: u32 = ${n.capacity}u;`,body:`let total = starts[startsOffset + ROWS - 1u] + counts[countsOffset + ROWS - 1u];
  let row = inputOffsets[inputOffsetsOffset + index];
  let mapped = select(total, starts[startsOffset + min(row, ROWS - 1u)], row < ROWS);
  outputOffsets[outputOffsetsOffset + index] = min(mapped, CAPACITY);
  if (index == 0u) {
    stageFlags[stageFlagsOffset + ${n.stage}u] = total;
  }`})}function T(t,n){let r=[{name:`stageFlags`,view:n.stageFlags,type:`u32`,access:`read`},{name:`overflowOut`,view:n.overflow,type:`u32`,access:`read_write`}];return n.vertexCount&&r.push({name:`countOut`,view:n.vertexCount,type:`u32`,access:`read_write`}),n.requiredVertexCount&&r.push({name:`totalOut`,view:n.requiredVertexCount,type:`u32`,access:`read_write`}),e(t,{id:n.id,operation:n.operation,variant:`polygon-publish`,bindings:r,invocationCount:1,body:`let finalTotal = stageFlags[stageFlagsOffset + 3u];
  let overflow = stageFlags[stageFlagsOffset] > ${n.capacity}u ||
    stageFlags[stageFlagsOffset + 1u] > ${n.capacity}u ||
    stageFlags[stageFlagsOffset + 2u] > ${n.capacity}u ||
    finalTotal > ${n.capacity}u;
  overflowOut[overflowOutOffset] = select(0u, 1u, overflow);
  ${n.vertexCount?`countOut[countOutOffset] = min(finalTotal, ${n.capacity}u);`:``}
  ${n.requiredVertexCount?`totalOut[totalOutOffset] = stageFlags[stageFlagsOffset + ${n.requiredVertexCountIndex??3}u];`:``}`})}export{_ as a,C as c,g as i,w as l,m as n,T as o,h as r,S as s,p as t};