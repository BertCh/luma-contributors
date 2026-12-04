import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,N as r,O as i,_ as a,j as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as u,s as d}from"./spatial-context-DmS4L1rK.js";import{d as f,n as p,r as m}from"./construction-snapshot-DoJVhTks.js";import{i as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as g}from"./raster-storage-preflight-7PdhsIKy.js";import{n as _}from"./gpu-raster-mask-polygons-B_O2jQwH.js";import{s as v}from"./wgsl-kernel-nodes-fscJqtt3.js";import{l as y,p as b}from"./wgsl-common-BKrfDSni.js";import{n as x,t as S}from"./exact-orientation-wgsl-Dp1z44NC.js";import{n as C}from"./define-run-CmSjKmXo.js";import{a as w}from"./pointer-overlay-BrluZLp7.js";import{ip as T}from"./entry-preview-BpX85BBF.js";var E=`footprint-regularization`,D=Math.fround(Math.PI/4),O=2**31;function k({angleTolerance:e,maximumDisplacement:t,areaTolerance:n=.001}){let r=E;return l(r,`angleTolerance`,e,0,D),l(r,`maximumDisplacement`,t,0,O),l(r,`areaTolerance`,n,0,1),new Float32Array([e,t,n])}var A=`
fn usableSettings(settings: vec3f) -> bool {
  return isFiniteValue(settings.x) && isFiniteValue(settings.y) && isFiniteValue(settings.z) &&
    settings.x > 0.0 && settings.x <= ${D} &&
    settings.y > 0.0 && settings.y <= ${O}.0 &&
    settings.z > 0.0 && settings.z <= 1.0;
}
`,j=[`count`,`ringCount`,`vertexCount`],M=[...j,`complete`,`overflow`,`inputIncomplete`,`approximation`],N=`
${x}
${S}

fn ringBegin(ring: u32, firstVertex: u32) -> u32 {
  return ringOffsets[ringOffsetsOffset + ring] - firstVertex;
}

fn crossProduct(first: vec2f, second: vec2f) -> f32 {
  return first.x * second.y - first.y * second.x;
}

// Tests the coordinates that will actually be stored. Uncertified predicates reject the proposal.
fn edgesContact(first: vec2f, second: vec2f, third: vec2f, fourth: vec2f) -> bool {
  if (any(max(first, second) < min(third, fourth)) ||
      any(max(third, fourth) < min(first, second))) { return false; }
  let firstSide = orientSign(first, second, third);
  let secondSide = orientSign(first, second, fourth);
  let thirdSide = orientSign(third, fourth, first);
  let fourthSide = orientSign(third, fourth, second);
  return firstSide == 2 || secondSide == 2 || thirdSide == 2 || fourthSide == 2 ||
    (firstSide * secondSide <= 0 && thirdSide * fourthSide <= 0);
}

// The boundary-pair check has already excluded contacts with this probe.
fn containsPoint(
  points: ptr<function, FootprintPoints>, first: u32, end: u32, probe: vec2f
) -> i32 {
  var inside = false;
  // end - 1 is the explicitly repeated first point.
  for (var point = first; point + 1u < end; point++) {
    let startPoint = (*points)[point];
    let endPoint = (*points)[point + 1u];
    if ((startPoint.y > probe.y) != (endPoint.y > probe.y)) {
      let side = orientSign(startPoint, endPoint, probe);
      if (side == 2 || side == 0) { return -1; }
      if ((side > 0) == (endPoint.y > startPoint.y)) { inside = !inside; }
    }
  }
  return i32(inside);
}

fn validTopology(
  points: ptr<function, FootprintPoints>,
  nextPoint: ptr<function, FootprintIndices>,
  storedCount: u32,
  firstRing: u32,
  endRing: u32,
  firstVertex: u32
) -> bool {
  // Each loop is bounded by the 64 stored vertices of this one footprint.
  for (var first = 0u; first < storedCount; first++) {
    let second = (*nextPoint)[first];
    if (second == first) { continue; } // Closing duplicate has no outgoing edge.
    let startPoint = (*points)[first];
    let endPoint = (*points)[second];
    if (all(startPoint == endPoint)) { return false; }
    let following = (*points)[(*nextPoint)[second]];
    let turn = orientSign(startPoint, endPoint, following);
    if (turn == 2) { return false; }
    if (turn == 0) {
      let useHorizontal = startPoint.x != endPoint.x;
      let before = select(startPoint.y, startPoint.x, useHorizontal);
      let middle = select(endPoint.y, endPoint.x, useHorizontal);
      let after = select(following.y, following.x, useHorizontal);
      if ((before < middle) == (after < middle)) { return false; }
    }
    for (var third = first + 1u; third < storedCount; third++) {
      let fourth = (*nextPoint)[third];
      if (third == fourth || second == third || fourth == first) { continue; }
      if (edgesContact(startPoint, endPoint, (*points)[third], (*points)[fourth])) {
        return false;
      }
    }
  }

  let shellEnd = ringBegin(firstRing + 1u, firstVertex);
  for (var hole = firstRing + 1u; hole < endRing; hole++) {
    let startHole = ringBegin(hole, firstVertex);
    let endHole = ringBegin(hole + 1u, firstVertex);
    if (containsPoint(points, 0u, shellEnd, (*points)[startHole]) != 1) { return false; }
    for (var other = hole + 1u; other < endRing; other++) {
      let startOther = ringBegin(other, firstVertex);
      let endOther = ringBegin(other + 1u, firstVertex);
      if (containsPoint(points, startHole, endHole, (*points)[startOther]) != 0 ||
          containsPoint(points, startOther, endOther, (*points)[startHole]) != 0) {
        return false;
      }
    }
  }
  return true;
}

// One float32 relative ulp, allowing for determinant truncation toward zero. This also
// bounds the relative error of a single rounding of any normal sum.
const AREA_RELATIVE_ULP: f32 = 0.00000011920928955078125;
const AREA_MINIMUM_ERROR: f32 = 1.1754943508222875e-38;

// Returns twice the signed area, the sum of absolute fan terms and an absolute error bound.
// Each exact determinant can lose one ulp in conversion, and there is at most one addition
// per term. Four further ulps cover rounding of the magnitude sum and error calculation
// for at most 64 terms. Keep the error normal even at the bottom of the coordinate range.
fn ringArea(points: ptr<function, FootprintPoints>, first: u32, end: u32) -> vec3f {
  let origin = (*points)[first];
  var area = vec2f(0.0);
  for (var point = first + 1u; point + 2u < end; point++) {
    let term = orientExactDeterminant(origin, (*points)[point], (*points)[point + 1u]);
    if (!isFiniteValue(term)) { return vec3f(0.0, -1.0, 0.0); }
    area += vec2f(term, abs(term));
  }
  let termCount = end - first - 3u;
  let error = max(AREA_MINIMUM_ERROR, (f32(termCount) + 4.0) * AREA_RELATIVE_ULP * area.y);
  return vec3f(area, error);
}

fn netAreaError(area: vec3f, ringCount: u32) -> vec3f {
  // Ring bounds sum in z. Add the rounding error of the signed shell-minus-holes sum,
  // with two extra ulps for the arithmetic used to combine the bounds.
  let additionError = (f32(ringCount) + 2.0) * AREA_RELATIVE_ULP * area.y;
  return vec3f(area.xy, area.z + additionError);
}

fn usableArea(area: vec3f) -> bool {
  return area.y >= 0.0 && abs(area.x) > area.z;
}

fn preservesArea(original: vec3f, proposed: vec3f, tolerance: f32) -> bool {
  let change = abs(original.x - proposed.x) + original.z + proposed.z;
  return usableArea(original) && usableArea(proposed) && (original.x > 0.0) == (proposed.x > 0.0) &&
    change <= tolerance * (abs(original.x) - original.z) * 0.999999;
}
`,P=`
const MAXIMUM_STORED_VERTICES: u32 = 64u;
alias FootprintPoints = array<vec2f, MAXIMUM_STORED_VERTICES>;
alias FootprintIndices = array<u32, MAXIMUM_STORED_VERTICES>;
alias FootprintOffsets = array<f32, MAXIMUM_STORED_VERTICES>;

${y}
${b}
${A}
${N}

// Leave exponent headroom for differences, lengths and the exact topology predicates.
fn usableCoordinate(value: f32) -> bool {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= 0x2f800000u && magnitude <= 0x4e800000u);
}

fn usablePoint(point: vec2f) -> bool {
  return usableCoordinate(point.x) && usableCoordinate(point.y);
}

fn sourcePoint(vertex: u32) -> vec2f {
  let word = sourcePositionsOffset + 2u * vertex;
  return vec2f(bitcast<f32>(sourcePositions[word]), bitcast<f32>(sourcePositions[word + 1u]));
}

// This covers float32 component subtraction, length, division and the final two products
// and sum when comparing unit directions. The coordinate domain keeps squared lengths normal.
const UNIT_DIRECTION_ROUNDING_MARGIN: f32 = 0.000004;

fn alreadyOrthogonal(
  points: ptr<function, FootprintPoints>, nextPoint: ptr<function, FootprintIndices>, storedCount: u32
) -> bool {
  // Use an existing edge as the axis, avoiding translation and trigonometry. This also
  // preserves rotated orthogonal footprints to the resolution of the direction test.
  let axis = normalize((*points)[(*nextPoint)[0]] - (*points)[0]);
  for (var vertex = 0u; vertex < storedCount; vertex++) {
    let following = (*nextPoint)[vertex];
    if (vertex == following) { continue; }
    let direction = normalize((*points)[following] - (*points)[vertex]);
    if (min(abs(dot(axis, direction)), abs(crossProduct(axis, direction))) >
        UNIT_DIRECTION_ROUNDING_MARGIN) { return false; }
  }
  return true;
}

fn conservativeSine(angle: f32) -> f32 {
  // The alternating Taylor series through the negative x^7 term bounds sin from below
  // on [0, pi/4]. One extra margin covers evaluation and one covers the direction test.
  let squared = angle * angle;
  let lower = angle * (1.0 + squared * (-1.0 / 6.0 + squared * (1.0 / 120.0 - squared / 5040.0)));
  return lower - 2.0 * UNIT_DIRECTION_ROUNDING_MARGIN;
}

fn dominantDirection(
  original: ptr<function, FootprintPoints>, nextPoint: ptr<function, FootprintIndices>, shellEnd: u32
) -> vec2f {
  var harmonic = vec2f(0.0);
  var perimeter = 0.0;
  for (var point = 0u; point + 1u < shellEnd; point++) {
    let edge = (*original)[(*nextPoint)[point]] - (*original)[point];
    let edgeLength = length(edge);
    if (edgeLength == 0.0) { return vec2f(0.0); }
    let direction = edge / edgeLength;
    let doubleAngle = vec2f(direction.x * direction.x - direction.y * direction.y,
      2.0 * direction.x * direction.y);
    let quadrupleAngle = vec2f(doubleAngle.x * doubleAngle.x - doubleAngle.y * doubleAngle.y,
      2.0 * doubleAngle.x * doubleAngle.y);
    harmonic += edgeLength * quadrupleAngle;
    perimeter += edgeLength;
  }
  // No stable common orientation when the length-weighted directions cancel.
  if (length(harmonic) <= 0.00001 * perimeter) { return vec2f(0.0); }
  if (harmonic.x > 0.0 && abs(harmonic.y) <= 0.0000001 * harmonic.x) {
    return vec2f(1.0, 0.0);
  }
  let angle = 0.25 * guardedAtan2(harmonic.y, harmonic.x);
  return vec2f(cos(angle), sin(angle));
}

fn fitRing(
  original: ptr<function, FootprintPoints>,
  proposed: ptr<function, FootprintPoints>,
  first: u32,
  end: u32,
  direction: vec2f
) -> bool {
  let origin = (*original)[first];
  let normal = vec2f(-direction.y, direction.x);
  let count = end - first - 1u; // Unique vertices in the explicitly closed ring.
  var localPoints: FootprintPoints;
  var axes: FootprintIndices;
  var intercepts: FootprintOffsets;
  for (var vertex = 0u; vertex < count; vertex++) {
    let delta = (*original)[first + vertex] - origin;
    localPoints[vertex] = vec2f(dot(delta, direction), dot(delta, normal));
  }
  for (var vertex = 0u; vertex < count; vertex++) {
    let delta = abs(localPoints[(vertex + 1u) % count] - localPoints[vertex]);
    if (max(delta.x, delta.y) == 0.0) { return false; }
    axes[vertex] = u32(delta.y > delta.x);
  }

  // Walk cyclic runs from a corner, giving consecutive edges on one axis a common line.
  var startRun = 0u;
  while (startRun < count) {
    if (axes[startRun] != axes[(startRun + count - 1u) % count]) { break; }
    startRun++;
  }
  if (startRun == count) { return false; }
  var walked = 0u;
  while (walked < count) {
    let axis = axes[(startRun + walked) % count];
    let normalAxis = 1u - axis;
    var endRun = walked;
    var weightedIntercept = 0.0;
    var weight = 0.0;
    while (endRun < count) {
      let current = (startRun + endRun) % count;
      if (axes[current] != axis) { break; }
      let startPoint = localPoints[current];
      let endPoint = localPoints[(current + 1u) % count];
      let segmentWeight = abs(endPoint[axis] - startPoint[axis]);
      weightedIntercept += segmentWeight * 0.5 * (startPoint[normalAxis] + endPoint[normalAxis]);
      weight += segmentWeight;
      endRun++;
    }
    let intercept = weightedIntercept / weight;
    for (var edge = walked; edge < endRun; edge++) {
      intercepts[(startRun + edge) % count] = intercept;
    }
    walked = endRun;
  }

  for (var vertex = 0u; vertex < count; vertex++) {
    let previous = (vertex + count - 1u) % count;
    var location = localPoints[vertex];
    location[1u - axes[previous]] = intercepts[previous];
    location[1u - axes[vertex]] = intercepts[vertex];
    (*proposed)[first + vertex] = origin + (location.x * direction + location.y * normal);
    if (!usablePoint((*proposed)[first + vertex])) { return false; }
  }
  (*proposed)[end - 1u] = (*proposed)[first];
  return true;
}

fn matchRingArea(
  points: ptr<function, FootprintPoints>, first: u32, end: u32, originalArea: vec3f
) -> bool {
  let snappedArea = ringArea(points, first, end);
  if (!usableArea(originalArea) || !usableArea(snappedArea) ||
      (originalArea.x > 0.0) != (snappedArea.x > 0.0)) { return false; }
  let scale = sqrt(abs(originalArea.x)) / sqrt(abs(snappedArea.x));
  let origin = (*points)[first];
  var centerOffset = vec2f(0.0);
  for (var point = first; point + 1u < end; point++) {
    centerOffset += (*points)[point] - origin;
  }
  centerOffset /= f32(end - first - 1u);
  for (var point = first; point + 1u < end; point++) {
    let radial = ((*points)[point] - origin) - centerOffset;
    (*points)[point] += (scale - 1.0) * radial;
    if (!usablePoint((*points)[point])) { return false; }
  }
  (*points)[end - 1u] = (*points)[first];
  return true;
}

fn squareFootprint(firstRing: u32, endRing: u32, settings: vec3f) -> bool {
  let firstVertex = ringOffsets[ringOffsetsOffset + firstRing];
  let storedCount = ringBegin(endRing, firstVertex);
  if (storedCount > MAXIMUM_STORED_VERTICES) { return false; }
  var original: FootprintPoints;
  var proposed: FootprintPoints;
  var nextPoint: FootprintIndices;
  for (var ring = firstRing; ring < endRing; ring++) {
    let first = ringBegin(ring, firstVertex);
    let end = ringBegin(ring + 1u, firstVertex);
    if (end - first < 5u) { return false; }
    for (var point = first; point < end; point++) {
      original[point] = sourcePoint(firstVertex + point);
      if (!usablePoint(original[point])) { return false; }
      nextPoint[point] = point + 1u;
    }
    if (any(original[first] != original[end - 1u])) { return false; }
    nextPoint[end - 2u] = first;
    nextPoint[end - 1u] = end - 1u;
  }
  if (!validTopology(&original, &nextPoint, storedCount, firstRing, endRing, firstVertex)) { return false; }
  if (alreadyOrthogonal(&original, &nextPoint, storedCount)) { return false; }
  let direction = dominantDirection(&original, &nextPoint, ringBegin(firstRing + 1u, firstVertex));
  if (all(direction == vec2f(0.0))) { return false; }
  var originalNet = vec3f(0.0);
  var proposedNet = vec3f(0.0);
  for (var ring = firstRing; ring < endRing; ring++) {
    let first = ringBegin(ring, firstVertex);
    let end = ringBegin(ring + 1u, firstVertex);
    if (!fitRing(&original, &proposed, first, end, direction)) { return false; }
    let originalArea = ringArea(&original, first, end);
    if (!matchRingArea(&proposed, first, end, originalArea)) { return false; }
    let proposedArea = ringArea(&proposed, first, end);
    if (!preservesArea(originalArea, proposedArea, settings.z)) { return false; }
    let areaSign = select(-1.0, 1.0, ring == firstRing);
    originalNet += vec3f(areaSign * abs(originalArea.x), originalArea.yz);
    proposedNet += vec3f(areaSign * abs(proposedArea.x), proposedArea.yz);
  }
  originalNet = netAreaError(originalNet, endRing - firstRing);
  proposedNet = netAreaError(proposedNet, endRing - firstRing);
  if (originalNet.x <= 0.0 || proposedNet.x <= 0.0 ||
      !preservesArea(originalNet, proposedNet, settings.z)) { return false; }

  let normal = vec2f(-direction.y, direction.x);
  let maximumSine = conservativeSine(settings.x);
  var changed = false;
  for (var point = 0u; point < storedCount; point++) {
    let displacement = length(proposed[point] - original[point]);
    if (displacement * 1.000002 > settings.y) { return false; }
    changed = changed || any(proposed[point] != original[point]);
    let following = nextPoint[point];
    if (following == point) { continue; }
    let oldEdge = original[following] - original[point];
    let newEdge = proposed[following] - proposed[point];
    let newLength = length(newEdge);
    if (newLength == 0.0) { return false; }
    let newDirection = newEdge / newLength;
    let oldDirection = normalize(oldEdge);
    if (dot(oldDirection, newDirection) <= UNIT_DIRECTION_ROUNDING_MARGIN ||
        abs(crossProduct(oldDirection, newDirection)) > maximumSine ||
        min(abs(dot(newDirection, direction)), abs(dot(newDirection, normal))) > 0.001) {
      return false;
    }
  }
  if (!changed || !validTopology(&proposed, &nextPoint, storedCount, firstRing, endRing, firstVertex)) {
    return false;
  }

  // Commit only after every ring and metric succeeded; the initial word copy is the fallback.
  for (var point = 0u; point < storedCount; point++) {
    let word = resultOffset + 2u * (firstVertex + point);
    result[word] = bitcast<u32>(proposed[point].x);
    result[word + 1u] = bitcast<u32>(proposed[point].y);
  }
  return true;
}
`,F=`GPUFootprintRegularization`,I=`
const POLYGON_COUNT: u32 = 0u;
const RING_COUNT: u32 = 1u;
const VERTEX_COUNT: u32 = 2u;
const BAD_LAYOUT: u32 = 3u;
const INPUT_LOSS: u32 = 4u;
const CHANGED: u32 = 5u;
`,L=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),R=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`});function z(e,{id:t,input:n,parameters:r,output:i}){let a=[],o=f(e,`${t}-internal-live-state`,`uint32`,6),s=n.polygonOffsets.length-1,c=n.ringOffsets.length-1,l=n.positions.length;function u(n,r){a.push(v(e,{id:`${t}-${n}`,operation:F,variant:n,...r}))}let{count:d,ringCount:p,vertexCount:m,complete:h,overflow:g,inputIncomplete:_}=n.status,y=_?` || sourceIncomplete[sourceIncompleteOffset] != 0u`:``;u(`read-live-counts`,{bindings:[L(`sourceCount`,d),L(`sourceRingCount`,p),L(`sourceVertexCount`,m),L(`sourceComplete`,h),L(`sourceOverflow`,g),..._?[L(`sourceIncomplete`,_)]:[],R(`state`,o)],invocationCount:1,declarations:I,body:`
  let polygons = sourceCount[sourceCountOffset];
  let rings = sourceRingCount[sourceRingCountOffset];
  let vertices = sourceVertexCount[sourceVertexCountOffset];
  state[stateOffset + POLYGON_COUNT] = polygons;
  state[stateOffset + RING_COUNT] = rings;
  state[stateOffset + VERTEX_COUNT] = vertices;
  state[stateOffset + BAD_LAYOUT] = u32(polygons > ${s}u ||
    rings > ${c}u || vertices > ${l}u);
  state[stateOffset + INPUT_LOSS] = u32(sourceComplete[sourceCompleteOffset] != 1u ||
    sourceOverflow[sourceOverflowOffset] != 0u${y});
  state[stateOffset + CHANGED] = 0u;`});for(let[e,t,r,i]of[[`polygon`,n.polygonOffsets,`POLYGON_COUNT`,`RING_COUNT`],[`ring`,n.ringOffsets,`RING_COUNT`,`VERTEX_COUNT`]])u(`check-${e}-offsets`,{bindings:[L(`offsets`,t),R(`state`,o,`atomic<u32>`)],invocationCount:t.length,declarations:I,body:`
  if (atomicLoad(&state[stateOffset + BAD_LAYOUT]) != 0u) { return; }
  let count = atomicLoad(&state[stateOffset + ${r}]);
  if (index > count) { return; }
  let terminal = atomicLoad(&state[stateOffset + ${i}]);
  let current = offsets[offsetsOffset + index];
  var bad = (index == 0u && current != 0u) || (index == count && current != terminal);
  if (index < count) {
    let following = offsets[offsetsOffset + index + 1u];
    bad = bad || following <= current || following > terminal;
  }
  if (bad) { atomicOr(&state[stateOffset + BAD_LAYOUT], 1u); }`});l>0&&u(`copy-live-position-words`,{bindings:[L(`sourcePositions`,n.positions),L(`state`,o),R(`result`,i.positions)],invocationCount:l,declarations:I,body:`
  if (state[stateOffset + BAD_LAYOUT] != 0u || index >= state[stateOffset + VERTEX_COUNT]) { return; }
  result[resultOffset + 2u * index] = sourcePositions[sourcePositionsOffset + 2u * index];
  result[resultOffset + 2u * index + 1u] = sourcePositions[sourcePositionsOffset + 2u * index + 1u];`}),s>0&&l>0&&u(`square-live-footprints`,{bindings:[L(`sourcePositions`,n.positions),L(`ringOffsets`,n.ringOffsets),L(`polygonOffsets`,n.polygonOffsets),L(`settingsWords`,r,`f32`),R(`state`,o,`atomic<u32>`),R(`result`,i.positions),R(`regularized`,i.regularized)],invocationCount:s,declarations:I+P,body:`
  if (atomicLoad(&state[stateOffset + BAD_LAYOUT]) != 0u ||
      index >= atomicLoad(&state[stateOffset + POLYGON_COUNT])) { return; }
  regularized[regularizedOffset + index] = 0u;
  if (atomicLoad(&state[stateOffset + INPUT_LOSS]) != 0u) { return; }
  let settings = vec3f(settingsWords[settingsWordsOffset], settingsWords[settingsWordsOffset + 1u],
    settingsWords[settingsWordsOffset + 2u]);
  if (!usableSettings(settings)) { return; }
  let firstRing = polygonOffsets[polygonOffsetsOffset + index];
  let endRing = polygonOffsets[polygonOffsetsOffset + index + 1u];
  if (squareFootprint(firstRing, endRing, settings)) {
    regularized[regularizedOffset + index] = 1u;
    atomicOr(&state[stateOffset + CHANGED], 1u);
  }`});let b={count:`select(state[stateOffset + POLYGON_COUNT], 0u, bad)`,ringCount:`select(state[stateOffset + RING_COUNT], 0u, bad)`,vertexCount:`select(state[stateOffset + VERTEX_COUNT], 0u, bad)`,complete:`u32(!bad && state[stateOffset + INPUT_LOSS] == 0u)`,overflow:`0u`,inputIncomplete:`u32(bad || state[stateOffset + INPUT_LOSS] != 0u)`,approximation:`state[stateOffset + CHANGED]`};for(let e of M)u(`publish-${e}`,{bindings:[L(`state`,o),R(`destination`,i.status[e])],invocationCount:1,declarations:I,body:`let bad = state[stateOffset + BAD_LAYOUT] != 0u;
  destination[destinationOffset] = ${b[e]};`});return a}var B=5*_,V=7,H=12,U=[`positions`,`ringOffsets`,`polygonOffsets`,`polygonClassValue`,`sourceFeatureRows`,`sourceFeatureIds`,`sourcePolygonArea`],W=[...j,`complete`,`overflow`,`inputIncomplete`,`candidateOverflow`,`converged`,`invalidCount`,`iterationLimitReached`,`requiredCount`,`requiredRingCount`,`requiredVertexCount`,`approximation`,`unresolvedCount`],G=class{id;estimatedCommandNodeCount=H;spatialContext;polygons;input;output;parameters;constructor(t){let{id:n=E,input:r,output:i,spatialContext:o,parameters:l}=p(t,[`id`,`input`,`output`,`spatialContext`,`parameters`]);this.id=n,this.spatialContext=u(`${n} spatialContext`,o,{...d,measure:`distance`}),e(n,r&&typeof r==`object`,`input must be a live polygon port`),e(n,i&&typeof i==`object`,`output must be a caller-owned port`);let f=p(r,[...U,`status`]),g=p(i,[`positions`,`regularized`,`status`]);e(n,f.status&&typeof f.status==`object`,`input.status must provide live polygon status`),e(n,g.status&&typeof g.status==`object`,`output.status must provide regularization status`),this.input={...f,status:p(f.status,W)},this.output={...g,status:m(n,g.status,M)},this.parameters=l,q(n,`input.positions`,this.input.positions,`float32x2`),a(n,`input.positions length`,this.input.positions.length,0,B);for(let e of[`ringOffsets`,`polygonOffsets`]){let t=`input.${e}`;q(n,t,this.input[e],`uint32`),a(n,`${t} length`,this.input[e].length,1,_+1)}let v=this.input.polygonOffsets.length-1;for(let t of[`polygonClassValue`,`sourceFeatureRows`,`sourceFeatureIds`,`sourcePolygonArea`]){let r=this.input[t];if(r===void 0&&(t===`sourceFeatureIds`||t===`sourcePolygonArea`))continue;let i=`input.${t}`;q(n,i,r,t===`sourcePolygonArea`?`float32`:`uint32`),e(n,r.length>=v,`${i} must have at least ${v} rows (polygon capacity)`)}for(let e of W){let t=this.input.status[e];(t!==void 0||e===`complete`||e===`overflow`||e===`count`||e===`ringCount`||e===`vertexCount`)&&q(n,`input.status.${e}`,t,`uint32`,1)}for(let e of M)q(n,`output.status.${e}`,this.output.status[e],`uint32`,1);q(n,`parameters`,l,`float32`,3),q(n,`output.positions`,this.output.positions,`float32x2`,this.input.positions.length),q(n,`output.regularized`,this.output.regularized,`uint32`,v),c(n,this.outputViews,this.inputViews),h(n,this.outputViews,{separateDispatches:!0}),v>0&&this.output.positions.length>0&&h(n,{"output.positions":this.output.positions,"output.regularized":this.output.regularized}),s(n,this.estimatedCommandNodeCount);let{count:y,ringCount:b,vertexCount:x}=this.output.status;this.polygons=Object.freeze({...this.input,positions:this.output.positions,status:Object.freeze({...this.output.status,requiredCount:y,requiredRingCount:b,requiredVertexCount:x})})}getCommandNodes(e){let{id:r,input:a,output:o,parameters:s}=this,c=[...Object.values(this.inputViews),...Object.values(this.outputViews)];return n(r,e,c),i(r,`required storage bindings`,V,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`),g(e,r,c.filter(e=>e&&e.length>0)),t(e.device,r,`live state scratch`,24,`requires space for the live polygon status`),z(e,{id:r,input:a,output:o,parameters:s})}get inputViews(){let{status:e,...t}=this.input;return{...K(`input`,t),...K(`input.status`,e),parameters:this.parameters}}get outputViews(){let{status:e,...t}=this.output;return{...K(`output`,t),...K(`output.status`,e)}}};function K(e,t){return Object.fromEntries(Object.entries(t).map(([t,n])=>[`${e}.${t}`,n]))}function q(e,t,n,i,a){o(n,[i],`${e} ${t}`,e),a!==void 0&&r(e,t,n,a)}var J=[{angle:.37,rings:[[[-.5,0],[8.5,0],[7.5,6],[.5,6]]]},{angle:-.26,rings:[[[-.75,0],[8.75,0],[7.25,6],[.75,6]],[[2.3,2],[1.7,4],[6.3,4],[5.7,2]]]},{angle:.12,rings:[[[0,0],[7,0],[5,4],[0,4]]]}],Y=C({parameters:T,caption:`Muted outlines show the synthetic inputs. Solid outlines show the GPU result.`,createInputs({world:e}){let t=Math.min(e.width/30,e.height/10),n=[],r=[],i=[0],a=[0];for(let[o,{angle:s,rings:c}]of J.entries()){let l=e.width/2+(o-1)*10*t,u=Math.cos(s),d=Math.sin(s);for(let a of c){for(let[i,[o,s]]of[...a,a[0]].entries()){let a=n.length/2;i>0&&r.push(a-1,a),n.push(l+t*((o-4)*u-(s-3)*d),e.height/2+t*((o-4)*d+(s-3)*u))}i.push(n.length/2)}a.push(i.length-1)}return{positions:Float32Array.from(n),edges:Uint32Array.from(r),ringOffsets:Uint32Array.from(i),polygonOffsets:Uint32Array.from(a)}},build(e,t){let n=t.polygonOffsets.length-1,r=t.positions.length/2,i=e.upload(`source-positions`,`float32x2`,t.positions),a=e.allocate(`result-positions`,`float32x2`,r),o=e.upload(`edges`,`uint32x2`,t.edges),s=e.allocate(`parameters`,`float32`,3),c=(t,n)=>e.upload(`source-${t}`,`uint32`,Uint32Array.of(n)).view,l=t=>e.allocate(`result-${t}`,`uint32`,1).view;return e.graph.add(new G({input:{positions:i.view,ringOffsets:e.upload(`ring-offsets`,`uint32`,t.ringOffsets).view,polygonOffsets:e.upload(`polygon-offsets`,`uint32`,t.polygonOffsets).view,polygonClassValue:e.upload(`classes`,`uint32`,new Uint32Array(n).fill(1)).view,sourceFeatureRows:e.upload(`source-rows`,`uint32`,Uint32Array.from({length:n},(e,t)=>t)).view,status:{count:c(`count`,n),ringCount:c(`ring-count`,t.ringOffsets.length-1),vertexCount:c(`vertex-count`,r),complete:c(`complete`,1),overflow:c(`overflow`,0)}},parameters:s.view,output:{positions:a.view,regularized:e.allocate(`regularized`,`uint32`,n).view,status:{count:l(`count`),ringCount:l(`ring-count`),vertexCount:l(`vertex-count`),complete:l(`complete`),overflow:l(`overflow`),inputIncomplete:l(`input-incomplete`),approximation:l(`approximation`)}}})),{outputs:{sourcePositions:i,resultPositions:a,edges:o},update({angleTolerance:e,maximumDisplacement:t}){s.write(k({angleTolerance:e,maximumDisplacement:t}))}}},draw:({outputs:e,theme:t})=>[{layer:`segments`,context:!0,nodes:e.sourcePositions,edges:e.edges,radius:2},{layer:`segments`,nodes:e.resultPositions,edges:e.edges,color:[...t.ink,1]}],interaction:w(T,{kind:`pad`,hint:`set squaring tolerances`,x:`angleTolerance`,y:`maximumDisplacement`,decorate:({angleTolerance:e,maximumDisplacement:t},n)=>({glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:`${e.toFixed(2)} rad · ${t.toFixed(3)} units`})})});export{Y as default};