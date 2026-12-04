import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{l as t}from"./raster-grid-004g_EJ0.js";import{n}from"./raster-grid-metadata-DO6MhI3g.js";import{d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{C as a,D as o,I as s,M as c,N as l,_ as u,j as d,v as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as m}from"./gpu-delaunay-tessellation-J8bZnw0d.js";import{t as h}from"./raster-band-CkYV6eRc.js";import{b as g}from"./spatial-context-DmS4L1rK.js";import{a as _}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as v,t as y}from"./segment-bvh-DZr3zTR3.js";import{n as b,t as x}from"./exact-orientation-wgsl-Dp1z44NC.js";import{f as S,r as C}from"./wgsl-common-BKrfDSni.js";import{d as w,s as T}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as E}from"./signed-distance-field-affine-wgsl-BYCbfdYG.js";import{n as D}from"./define-run-CmSjKmXo.js";import{B as O,V as k}from"./pointer-overlay-BrluZLp7.js";import{Ip as A}from"./entry-preview-BpX85BBF.js";var j=`
// Fourteen terms of up to 72 bits, shifted by up to 180 bits, fit in 256 bits.
const AFFINE_EDGE_MAXIMUM_SPAN: i32 = 180;
const AFFINE_EDGE_SIGN_BIT: u32 = 0x80000000u;
const AFFINE_EDGE_ONE: u32 = 0x3f800000u;

struct AffineEdgeArea { orientation: i32, magnitude: f32 }

// Multiply a 48-bit product by a 24-bit significand. The two partial products start
// 24 bits apart. Accumulating separately incorporates both carries into the same sum.
fn accumulateAffineEdgeTerm(
  accumulator: ptr<function, array<u32, 8>>,
  product: vec2u,
  factorBits: u32,
  shift: u32
) {
  if (factorBits == AFFINE_EDGE_ONE) {
    accumulateShifted(accumulator, product.x, product.y, shift + 23u);
    return;
  }
  let factor = (factorBits & 0x7fffffu) | 0x800000u;
  let lower = multiply24(product.x & 0xffffffu, factor);
  let upper = multiply24((product.x >> 24u) | (product.y << 8u), factor);
  accumulateShifted(accumulator, lower.x, lower.y, shift);
  accumulateShifted(accumulator, upper.x, upper.y, shift + 24u);
}

// Evaluate orient(start, end, P), where P = origin + pixel.x * column + pixel.y * row.
// Expand as cross(start, end) + cross(end - start, P). No vertex difference or
// affine sum is rounded before applying the edge predicate.
fn getAffineEdgeArea(start: vec2f, end: vec2f, pixel: vec2f) -> AffineEdgeArea {
  let startBits = bitcast<vec2u>(start);
  let endBits = bitcast<vec2u>(end);
  let originX = parameters[parametersOffset];
  let originY = parameters[parametersOffset + 1u];
  let columnX = parameters[parametersOffset + 2u];
  let rowX = parameters[parametersOffset + 3u];
  let columnY = parameters[parametersOffset + 4u];
  let rowY = parameters[parametersOffset + 5u];
  let products = array<AffineProduct, 14>(
    makeAffineProduct(startBits.x, endBits.y),
    makeAffineProduct(startBits.y ^ AFFINE_EDGE_SIGN_BIT, endBits.x),
    makeAffineProduct(endBits.x, originY),
    makeAffineProduct(startBits.x ^ AFFINE_EDGE_SIGN_BIT, originY),
    makeAffineProduct(endBits.y ^ AFFINE_EDGE_SIGN_BIT, originX),
    makeAffineProduct(startBits.y, originX),
    makeAffineProduct(endBits.x, columnY),
    makeAffineProduct(startBits.x ^ AFFINE_EDGE_SIGN_BIT, columnY),
    makeAffineProduct(endBits.y ^ AFFINE_EDGE_SIGN_BIT, columnX),
    makeAffineProduct(startBits.y, columnX),
    makeAffineProduct(endBits.x, rowY),
    makeAffineProduct(startBits.x ^ AFFINE_EDGE_SIGN_BIT, rowY),
    makeAffineProduct(endBits.y ^ AFFINE_EDGE_SIGN_BIT, rowX),
    makeAffineProduct(startBits.y, rowX)
  );
  let factors = array<u32, 3>(AFFINE_EDGE_ONE, bitcast<u32>(pixel.x), bitcast<u32>(pixel.y));
  var minimumExponent = 1000;
  var maximumExponent = -1000;
  for (var termIndex = 0u; termIndex < 14u; termIndex++) {
    let product = products[termIndex];
    // Six constant terms, then four terms per pixel axis.
    let factor = factors[(max(termIndex, 2u) - 2u) / 4u];
    if (product.words.y == 0u || factor == 0u) { continue; }
    let exponent = product.exponent + i32(factor >> 23u) - 150;
    minimumExponent = min(minimumExponent, exponent);
    maximumExponent = max(maximumExponent, exponent);
  }
  if (minimumExponent > maximumExponent) { return AffineEdgeArea(0, 0.0); }
  if (maximumExponent - minimumExponent > AFFINE_EDGE_MAXIMUM_SPAN) {
    return AffineEdgeArea(2, 0.0);
  }
  var positive: array<u32, 8>;
  var negative: array<u32, 8>;
  for (var termIndex = 0u; termIndex < 14u; termIndex++) {
    let product = products[termIndex];
    let factor = factors[(max(termIndex, 2u) - 2u) / 4u];
    if (product.words.y == 0u || factor == 0u) { continue; }
    let shift = u32(product.exponent + i32(factor >> 23u) - 150 - minimumExponent);
    if (product.negative) {
      accumulateAffineEdgeTerm(&negative, product.words, factor, shift);
    } else {
      accumulateAffineEdgeTerm(&positive, product.words, factor, shift);
    }
  }
  var orientation = 0;
  for (var slot = 8u; slot > 0u; slot--) {
    let plus = positive[slot - 1u];
    let minus = negative[slot - 1u];
    if (plus != minus) {
      orientation = select(-1, 1, plus > minus);
      break;
    }
  }
  if (orientation <= 0) { return AffineEdgeArea(orientation, 0.0); }

  // Positive determinant. Subtract in word order and retain its top two words to
  // truncate the magnitude to 24 bits, following orientExactDeterminant's convention.
  var borrow = 0u;
  var highestWord = 0u;
  var precedingWord = 0u;
  var lowerWord = 0u;
  var highestSlot = 0u;
  var lowestBit = 0u;
  for (var slot = 0u; slot < 8u; slot++) {
    let plus = positive[slot];
    let minus = negative[slot];
    let difference = plus - minus - borrow;
    borrow = select(0u, 1u, plus < minus || (plus == minus && borrow != 0u));
    if (difference != 0u) {
      if (highestWord == 0u) { lowestBit = slot * 32u + countTrailingZeros(difference); }
      highestWord = difference;
      lowerWord = precedingWord;
      highestSlot = slot;
    }
    precedingWord = difference;
  }
  if (highestWord == 0u) { return AffineEdgeArea(2, 0.0); }
  let highestBit = 31u - countLeadingZeros(highestWord);
  let leadingBit = highestSlot * 32u + highestBit;
  let exponent = minimumExponent + i32(leadingBit);
  if (exponent < -126 || exponent > 127) { return AffineEdgeArea(2, 0.0); }
  var significand = 0u;
  if (highestBit >= 23u) {
    significand = highestWord >> (highestBit - 23u);
  } else {
    significand = (highestWord << (23u - highestBit)) | (lowerWord >> (9u + highestBit));
  }
  if (exponent == 127 && significand == 0xffffffu && leadingBit > 23u &&
      lowestBit < leadingBit - 23u) {
    return AffineEdgeArea(2, 0.0);
  }
  let word = (u32(exponent + 127) << 23u) | (significand & 0x7fffffu);
  return AffineEdgeArea(1, bitcast<f32>(word));
}`,M=2**22,N=2**16,P=2**20,F=`tin-grid`,I=[`count`,`requiredCount`,`overflow`,`invalidCount`,`converged`,`iterationLimitReached`],L=[`candidateOverflow`,`unresolvedCount`,`approximation`,`complete`],R=[...I,...L];[...L];var z=[`complete`,`inputIncomplete`,`invalidCount`,`unresolvedCount`];function B(r,a){e(r,typeof a==`object`&&!!a,`grid must provide raster metadata`);let o=i(a,[`width`,`height`,`affine`,`pixelInterpretation`,`coordinateReferenceSystem`,`level`,`levelZeroOrigin`]);e(r,o.affine?.length===6&&typeof o.affine[Symbol.iterator]==`function`,`grid.affine must contain six finite values`);let s=n(o),c=t(r,{grid:s});return u(r,`grid cells`,c.cellCount,1,M),e(r,c.parameterValues.subarray(0,6).every(e=>e===0||Math.abs(e)>=2**-126),`grid.affine must pack to normal float32 coefficients or zero`),{...c,grid:s}}function V(t,n=new Float32Array(8)){return e(F,n instanceof Float32Array&&n.length>=8,`destination must hold at least 8 float32 words`),n.set(B(F,t).parameterValues),n}var H=`
const LIVE_COUNT: u32 = 0u;
const INPUT_INCOMPLETE: u32 = 1u;
const GRID_INVALID: u32 = 2u;
const INVALID_COUNT: u32 = 3u;
const UNRESOLVED_COUNT: u32 = 4u;`,U=`
fn readTriangle(triangleRow: u32) -> vec3u {
  let word = trianglesOffset + 3u * triangleRow;
  return vec3u(triangles[word], triangles[word + 1u], triangles[word + 2u]);
}`,W=`
fn readPositionBits(pointRow: u32) -> vec2u {
  let word = positionsOffset + 2u * pointRow;
  return vec2u(positions[word], positions[word + 1u]);
}
fn readPosition(pointRow: u32) -> vec2f {
  return bitcast<vec2f>(readPositionBits(pointRow));
}`,G=`
fn supportedCoordinate(coordinate: u32) -> bool {
  let magnitude = coordinate & 0x7fffffffu;
  return magnitude < 0x7f800000u && (magnitude >= 0x00800000u || magnitude == 0u);
}
fn supportedPosition(position: vec2u) -> bool {
  return supportedCoordinate(position.x) && supportedCoordinate(position.y);
}`,K=`
${b}
${x}
fn twiceArea(first: vec2f, second: vec2f, third: vec2f) -> f32 {
  // Only use the f32 determinant well away from cancellation. In the remaining cases the
  // shared predicate forms the magnitude from the exact determinant of the original coordinates.
  let left = (first.x - third.x) * (second.y - third.y);
  let right = (first.y - third.y) * (second.x - third.x);
  let determinant = left - right;
  let productMagnitude = abs(left) + abs(right);
  let minimumNormal = bitcast<f32>(0x00800000u);
  // A nonzero product below the normal range can flush to zero. Fall back before relying on it.
  let leftRepresentable = abs(left) >= minimumNormal || first.x == third.x || second.y == third.y;
  let rightRepresentable = abs(right) >= minimumNormal || first.y == third.y || second.x == third.x;
  if (isFiniteBits(productMagnitude) && isFiniteBits(determinant) &&
      leftRepresentable && rightRepresentable && abs(determinant) >= minimumNormal &&
      abs(determinant) > productMagnitude * 0.125) {
    return determinant;
  }
  return orientExactDeterminant(first, second, third);
}`,q=`
fn writeBounds(triangleRow: u32, minimum: vec2f, maximum: vec2f) {
  let word = triangleRow * 2u;
  minima[minimaOffset + word] = minimum.x;
  minima[minimaOffset + word + 1u] = minimum.y;
  maxima[maximaOffset + word] = maximum.x;
  maxima[maximaOffset + word + 1u] = maximum.y;
}
fn skipBounds(triangleRow: u32) {
  let limit = bitcast<f32>(0x7f7fffffu);
  writeBounds(triangleRow, vec2f(limit), vec2f(-limit));
}
fn indexTriangle(triangleRow: u32) -> bool {
  let rows = readTriangle(triangleRow);
  if (any(rows >= vec3u(POINT_COUNT))) { return false; }
  if (!isFiniteValueBits(sourceValues[sourceValuesOffset + rows.x]) ||
      !isFiniteValueBits(sourceValues[sourceValuesOffset + rows.y]) ||
      !isFiniteValueBits(sourceValues[sourceValuesOffset + rows.z])) { return false; }
  let firstBits = readPositionBits(rows.x);
  let secondBits = readPositionBits(rows.y);
  let thirdBits = readPositionBits(rows.z);
  if (!(supportedPosition(firstBits) && supportedPosition(secondBits) && supportedPosition(thirdBits))) {
    return false;
  }
  let first = bitcast<vec2f>(firstBits);
  let second = bitcast<vec2f>(secondBits);
  let third = bitcast<vec2f>(thirdBits);
  let area = twiceArea(first, second, third);
  if (!isFiniteBits(area) || !(area > 0.0)) { return false; }
  writeBounds(triangleRow, min(first, min(second, third)), max(first, max(second, third)));
  return true;
}`,J=`
const MISSING_TRIANGLE: u32 = 0xffffffffu;
// The source point and triangle row caps both leave the high bit available.
const EXACT_VERTEX_BIT: u32 = 0x80000000u;`,Y=`
// Compare the exact three-term affine sum to its rounded coordinate. Reuse the shared
// affine products and integer accumulator. Four 48-bit terms shifted by 200 bits fit in 256 bits.
fn affineResidualSign(axis: u32, pixel: vec2f, rounded: u32) -> i32 {
  let terms = array<AffineProduct, 4>(
    makeAffineProduct(parameters[parametersOffset + axis], 0x3f800000u),
    makeAffineProduct(parameters[parametersOffset + 2u + 2u * axis], bitcast<u32>(pixel.x)),
    makeAffineProduct(parameters[parametersOffset + 3u + 2u * axis], bitcast<u32>(pixel.y)),
    makeAffineProduct(rounded ^ 0x80000000u, 0x3f800000u)
  );
  var minimumExponent = 1000;
  var maximumExponent = -1000;
  for (var termIndex = 0u; termIndex < 4u; termIndex++) {
    let term = terms[termIndex];
    if (term.words.y != 0u) {
      minimumExponent = min(minimumExponent, term.exponent);
      maximumExponent = max(maximumExponent, term.exponent);
    }
  }
  if (minimumExponent > maximumExponent) { return 0; }
  if (maximumExponent - minimumExponent > ORIENT_MAXIMUM_SPAN) { return 2; }
  var positive: array<u32, 8>;
  var negative: array<u32, 8>;
  for (var termIndex = 0u; termIndex < 4u; termIndex++) {
    let term = terms[termIndex];
    if (term.words.y == 0u) { continue; }
    let shift = u32(term.exponent - minimumExponent);
    if (term.negative) {
      accumulateShifted(&negative, term.words.x, term.words.y, shift);
    } else {
      accumulateShifted(&positive, term.words.x, term.words.y, shift);
    }
  }
  for (var slot = 8u; slot > 0u; slot--) {
    let plus = positive[slot - 1u];
    let minus = negative[slot - 1u];
    if (plus != minus) { return select(-1, 1, plus > minus); }
  }
  return 0;
}

// A nonzero residual puts the exact coordinate strictly between the rounded word and its
// neighbor in the residual's direction. Return their bits in increasing numerical order.
fn getAxisEnvelope(axis: u32, pixel: vec2f, rounded: u32) -> vec2u {
  let invalid = vec2u(0x7fc00000u);
  if (!isNormalOrZero(rounded)) { return invalid; }
  let residual = affineResidualSign(axis, pixel, rounded);
  if (residual == 0) { return vec2u(rounded); }
  if (residual == 2 || (rounded & 0x7fffffffu) == 0u) { return invalid; }
  let negative = (rounded >> 31u) != 0u;
  let neighbor = select(rounded - 1u, rounded + 1u, negative == (residual < 0));
  if (!isNormalOrZero(neighbor)) { return invalid; }
  return select(vec2u(rounded, neighbor), vec2u(neighbor, rounded), residual < 0);
}`,X=`
const OUTSIDE_TRIANGLE: u32 = 0u;
const INSIDE_TRIANGLE: u32 = 1u;
const UNRESOLVED_TRIANGLE: u32 = 2u;
struct Location { weights: vec3f, code: u32, candidateKey: u32 }

fn locateInTriangle(point: vec2f, pixel: vec2f, exactPoint: bool, triangleRow: u32) -> Location {
  let rows = readTriangle(triangleRow);
  let vertices = array<vec2f, 3>(readPosition(rows.x), readPosition(rows.y), readPosition(rows.z));
  if (exactPoint) {
    for (var vertex = 0u; vertex < 3u; vertex++) {
      if (all(point == vertices[vertex])) {
        return Location(vec3f(0.0), INSIDE_TRIANGLE, rows[vertex] | EXACT_VERTEX_BIT);
      }
    }
  }
  var areas = vec3f(0.0);
  var unresolved = false;
  for (var vertex = 0u; vertex < 3u; vertex++) {
    let start = vertices[(vertex + 1u) % 3u];
    let end = vertices[(vertex + 2u) % 3u];
    if (!exactPoint) {
      let area = getAffineEdgeArea(start, end, pixel);
      if (area.orientation < 0) {
        return Location(vec3f(0.0), OUTSIDE_TRIANGLE, MISSING_TRIANGLE);
      }
      areas[vertex] = area.magnitude;
      unresolved = unresolved || area.orientation == 2;
      continue;
    }
    let area = twiceArea(start, end, point);
    if (isFiniteBits(area)) {
      if (area < 0.0) { return Location(vec3f(0.0), OUTSIDE_TRIANGLE, MISSING_TRIANGLE); }
      areas[vertex] = area;
    } else {
      // For an unsupported magnitude, the sign can still disqualify the triangle. Try the
      // remaining edges before calling a candidate unresolved.
      let orientation = orientSign(start, end, point);
      if (orientation < 0) { return Location(vec3f(0.0), OUTSIDE_TRIANGLE, MISSING_TRIANGLE); }
      unresolved = unresolved || orientation != 0;
    }
  }
  let largest = max(areas.x, max(areas.y, areas.z));
  if (unresolved || !(largest > 0.0)) {
    return Location(vec3f(0.0), UNRESOLVED_TRIANGLE, MISSING_TRIANGLE);
  }
  // The three opposite-edge areas sum to the full area. Scale first to avoid overflow.
  let scale = select(1.0, 0.25, largest > bitcast<f32>(0x7e800000u));
  let scaled = (areas * scale) / (largest * scale);
  return Location(scaled / (scaled.x + scaled.y + scaled.z), INSIDE_TRIANGLE, triangleRow);
}

fn storeCandidate(cell: u32, candidateKey: u32, weights: vec3f) {
  let word = candidatesOffset + cell * 4u;
  candidates[word] = candidateKey;
  candidates[word + 1u] = bitcast<u32>(weights.x);
  candidates[word + 2u] = bitcast<u32>(weights.y);
  candidates[word + 3u] = bitcast<u32>(weights.z);
}`,Z=`
  storeCandidate(index, MISSING_TRIANGLE, vec3f(0.0));
  if (atomicLoad(&frameState[frameStateOffset + INPUT_INCOMPLETE]) != 0u ||
      atomicLoad(&frameState[frameStateOffset + GRID_INVALID]) != 0u ||
      atomicLoad(&frameState[frameStateOffset + LIVE_COUNT]) == 0u) { return; }
  let pixel = vec2f(f32(index % WIDTH), f32(index / WIDTH)) + vec2f(PIXEL_SHIFT);
  let pointBits = vec2u(getAffineAxisBits(0u, pixel), getAffineAxisBits(1u, pixel));
  let horizontal = getAxisEnvelope(0u, pixel, pointBits.x);
  let vertical = getAxisEnvelope(1u, pixel, pointBits.y);
  if (!(isNormalOrZero(horizontal.x) && isNormalOrZero(vertical.x))) {
    atomicAdd(&frameState[frameStateOffset + UNRESOLVED_COUNT], 1u);
    return;
  }
  let lower = bitcast<vec2f>(vec2u(horizontal.x, vertical.x));
  let upper = bitcast<vec2f>(vec2u(horizontal.y, vertical.y));
  let exactPoint = all(lower == upper);
  let point = bitcast<vec2f>(pointBits);

  var cursor = 1u;
  var unresolved = false;
  // Each pass consumes a node or advances into its left child. Every node can be visited once.
  for (var visits = 0u; visits < BVH_NODE_COUNT && cursor != 0u; visits++) {
    let word = 2u * (cursor - 1u);
    let minimum = vec2f(nodeMinima[nodeMinimaOffset + word], nodeMinima[nodeMinimaOffset + word + 1u]);
    let maximum = vec2f(nodeMaxima[nodeMaximaOffset + word], nodeMaxima[nodeMaximaOffset + word + 1u]);
    if (all(upper >= minimum) && all(lower <= maximum)) {
      if (cursor < LEAF_CAPACITY) {
        cursor *= 2u;
        continue;
      }
      let triangleRow = leafIds[leafIdsOffset + cursor - LEAF_CAPACITY];
      if (triangleRow < TRIANGLE_CAPACITY) {
        let location = locateInTriangle(point, pixel, exactPoint, triangleRow);
        if (location.code == INSIDE_TRIANGLE) {
          storeCandidate(index, location.candidateKey, location.weights);
          return;
        }
        unresolved = unresolved || location.code == UNRESOLVED_TRIANGLE;
      }
    }
    cursor = nextBVHSubtree(cursor);
  }
  if (unresolved || cursor != 0u) {
    atomicAdd(&frameState[frameStateOffset + UNRESOLVED_COUNT], 1u);
  }`,Q=`
  let word = candidatesOffset + index * 4u;
  let candidateKey = candidates[word];
  if (candidateKey == MISSING_TRIANGLE) {
    outValues[outValuesOffset + index] = bitcast<u32>(getNaN());
    validity[validityOffset + index] = 0u;
    return;
  }
  if ((candidateKey & EXACT_VERTEX_BIT) != 0u) {
    let pointRow = candidateKey & ~EXACT_VERTEX_BIT;
    outValues[outValuesOffset + index] = sourceValues[sourceValuesOffset + pointRow];
    validity[validityOffset + index] = 1u;
    return;
  }
  let rows = readTriangle(candidateKey);
  let sourceWords = vec3u(sourceValues[sourceValuesOffset + rows.x],
    sourceValues[sourceValuesOffset + rows.y], sourceValues[sourceValuesOffset + rows.z]);
  let weights = bitcast<vec3f>(vec3u(candidates[word + 1u], candidates[word + 2u], candidates[word + 3u]));
  let participatingWords = select(vec3u(0u), sourceWords, weights > vec3f(0.0));
  let participating = bitcast<vec3f>(participatingWords);
  let magnitudes = abs(participating);
  let largest = max(magnitudes.x, max(magnitudes.y, magnitudes.z));
  var interpolated = 0.0;
  if (largest <= bitcast<f32>(0x7e800000u)) {
    // Even three terms at 2^126 can be added without overflowing float32.
    interpolated = dot(weights, participating);
  } else {
    // Withhold a mixed-range result if normalizing would flush a participating height.
    let minimum = largest * bitcast<f32>(0x00800000u);
    let nonzero = (participatingWords & vec3u(0x7fffffffu)) != vec3u(0u);
    let tooSmall = magnitudes < vec3f(minimum);
    if ((nonzero.x && tooSmall.x) || (nonzero.y && tooSmall.y) || (nonzero.z && tooSmall.z)) {
      atomicAdd(&frameState[frameStateOffset + UNRESOLVED_COUNT], 1u);
      outValues[outValuesOffset + index] = bitcast<u32>(getNaN());
      validity[validityOffset + index] = 0u;
      return;
    }
    // A convex combination stays in [-largest, largest]. Scale to leave rounding headroom.
    let normalized = (participating * 0.25) / (largest * 0.25);
    interpolated = clamp(dot(weights, normalized), -1.0, 1.0) * largest;
  }
  outValues[outValuesOffset + index] = bitcast<u32>(interpolated);
  validity[validityOffset + index] = 1u;`;function $(e,t){let{id:n,grid:i,cellCount:a,leafCapacity:o,triangles:s,sourceStatus:c,positions:l,values:u,output:d}=t,f=s.length,p=`${n}-internal`,m=r(e,`${p}-frame-state`,`uint32`,5),h=w(`frameState`,m,`read`),g=w(`frameState`,m,`read_write`),_=w(`frameState`,m,`atomic`),x={name:`parameters`,view:t.parameters,type:`u32`,access:`read`},D={WIDTH:i.width,PIXEL_SHIFT:i.pixelInterpretation===`area`?.5:0},O={name:`positions`,view:l,type:`u32`,access:`read`},k=w(`triangles`,s,`read`),A={name:`sourceValues`,view:u,type:`u32`,access:`read`},M=[{name:`outValues`,view:d.values,type:`u32`,access:`read_write`},w(`validity`,d.validity,`read_write`)],N=(t,r)=>T(e,{id:`${n}-${t}`,operation:F,variant:t,...r}),P=e=>e.flatMap(e=>{let t=c[e];return t?[w(e,t,`read`)]:[]}),R=P(L),z=[N(`initialize`,{bindings:[g,x,...P(I)],invocationCount:1,declarations:`${H}
const TRIANGLE_CAPACITY: u32 = ${f}u;
${b}
${E}`,body:`let live = count[countOffset];
  let incomplete = live > TRIANGLE_CAPACITY || live != requiredCount[requiredCountOffset] ||
    overflow[overflowOffset] != 0u
    ${c.invalidCount?`|| invalidCount[invalidCountOffset] != 0u`:``}
    ${c.converged?`|| converged[convergedOffset] != 1u`:``}
    ${c.iterationLimitReached?`|| iterationLimitReached[iterationLimitReachedOffset] != 0u`:``};
  let validGrid = isNormalOrZero(parameters[parametersOffset]) &&
    isNormalOrZero(parameters[parametersOffset + 1u]) && hasInvertiblePackedAxes();
  frameState[frameStateOffset + LIVE_COUNT] = min(live, TRIANGLE_CAPACITY);
  frameState[frameStateOffset + INPUT_INCOMPLETE] = select(0u, 1u, incomplete);
  frameState[frameStateOffset + GRID_INVALID] = select(0u, 1u, !validGrid);
  frameState[frameStateOffset + INVALID_COUNT] = ${o?`0u`:`min(live, TRIANGLE_CAPACITY)`};
  frameState[frameStateOffset + UNRESOLVED_COUNT] = 0u;`})];if(R.length>0&&z.push(N(`check-source-status`,{bindings:[g,...R],invocationCount:1,declarations:H,body:`if (${R.map(({name:e})=>`${e}[${e}Offset] != ${e===`complete`?`1u`:`0u`}`).join(` || `)}) {
    frameState[frameStateOffset + INPUT_INCOMPLETE] = 1u;
  }`})),o>0){let t=r(e,`${p}-triangle-minima`,`float32x2`,f),n=r(e,`${p}-triangle-maxima`,`float32x2`,f),i=r(e,`${p}-cell-candidates`,`uint32x4`,a);z.push(N(`triangle-bounds`,{bindings:[_,O,k,A,w(`minima`,t,`read_write`),w(`maxima`,n,`read_write`)],invocationCount:f,declarations:`${H}
const POINT_COUNT: u32 = ${l.length}u;
${W}
${U}
${G}
${S}
${K}
${q}`,body:`if (index >= atomicLoad(&frameState[frameStateOffset + LIVE_COUNT]) ||
      atomicLoad(&frameState[frameStateOffset + INPUT_INCOMPLETE]) != 0u) {
    skipBounds(index);
    return;
  }
  if (!indexTriangle(index)) {
    skipBounds(index);
    atomicAdd(&frameState[frameStateOffset + INVALID_COUNT], 1u);
  }`}));let{bvh:s,nodes:c}=v(e,{id:p,operation:F,minima:t,maxima:n,leafCapacity:o,spatialSort:!0});z.push(...c,N(`locate-cells`,{bindings:[_,x,O,k,w(`nodeMinima`,s.nodeMinima,`read`),w(`nodeMaxima`,s.nodeMaxima,`read`),w(`leafIds`,s.leafIds,`read`),w(`candidates`,i,`read_write`)],invocationCount:a,constants:D,declarations:`${H}
const LEAF_CAPACITY: u32 = ${o}u;
const BVH_NODE_COUNT: u32 = ${s.nodeCount}u;
const TRIANGLE_CAPACITY: u32 = ${f}u;
${K}
${W}
${U}
${E}
${J}
${Y}
${j}
${y}
${X}`,body:Z}),N(`interpolate`,{bindings:[_,k,A,w(`candidates`,i,`read`),...M],invocationCount:a,declarations:`${H}${C}${U}${J}`,body:Q}))}else z.push(N(`empty-band`,{bindings:M,invocationCount:a,declarations:C,body:`outValues[outValuesOffset + index] = bitcast<u32>(getNaN());
  validity[validityOffset + index] = 0u;`}));return z.push(N(`publish-status`,{bindings:[h,...Object.entries(d.status).map(([e,t])=>w(e,t,`read_write`))],invocationCount:1,declarations:H,body:`let sourceIncomplete = frameState[frameStateOffset + INPUT_INCOMPLETE];
  let invalidGrid = frameState[frameStateOffset + GRID_INVALID] != 0u;
  let rejected = select(frameState[frameStateOffset + INVALID_COUNT], 0u, sourceIncomplete != 0u);
  let unresolved = select(frameState[frameStateOffset + UNRESOLVED_COUNT], ${a}u, invalidGrid);
  inputIncomplete[inputIncompleteOffset] = sourceIncomplete;
  invalidCount[invalidCountOffset] = rejected;
  unresolvedCount[unresolvedCountOffset] = unresolved;
  complete[completeOffset] = select(0u, 1u,
    sourceIncomplete == 0u && rejected == 0u && unresolved == 0u);`})),z}function ee(t,n){e(t,typeof n==`object`&&!!n,`triangulation must provide packed triangles and source status`);let r=i(n,[`triangles`,`status`,`groups`]);return e(t,r.groups===void 0,`triangulation.groups must be absent (one ungrouped TIN)`),r}function te(t,n){e(t,typeof n==`object`&&!!n,`triangulation.status must provide count, requiredCount, overflow and source certification`);let r=i(n,R);return e(t,!!(r.invalidCount||r.converged||r.complete),`triangulation.status must provide invalidCount, converged or complete`),r}function ne(t,n){let r=`output.status must contain complete, inputIncomplete, invalidCount and unresolvedCount`;return e(t,!!n&&typeof n==`object`,r),c(t,n,z,()=>r),i(n,z)}function re(t,n){e(t,typeof n==`object`&&!!n,`output must provide values, validity and scalar status views`);let r=i(n,[`values`,`validity`,`status`]);return Object.freeze({...r,status:ne(t,r.status)})}var ie=class{id;spatialContext;cellCount;estimatedCommandNodeCount;band;grid;output;inputs;triangles;sourceStatus;leafCapacity;constructor(t){let n=i(t,[`id`,`spatialContext`,`grid`,`parameters`,`positions`,`values`,`triangulation`,`output`]),r=n.id??`tin-grid`;this.id=r,this.spatialContext=g(`${r} spatialContext`,n.spatialContext);let{grid:a,cellCount:o}=B(r,n.grid);this.grid=a,this.cellCount=o,this.inputs=i(n,[`parameters`,`positions`,`values`]);let{parameters:c,positions:m,values:_}=this.inputs,{triangles:v,status:y}=ee(r,n.triangulation);this.triangles=v,this.sourceStatus=te(r,y);let b=re(r,n.output),x=b.status;this.output=b;let S={id:r,contributor:`GPUTINGrid`};d(c,[`float32`],S,`parameters`),l(r,`parameters`,c,8),d(m,[`float32x2`],S,`positions`),u(r,`positions.length`,m.length,0,P),d(_,[`float32`],S,`values`),l(r,`values`,_,m.length),d(v,[`uint32x3`],S,`triangulation.triangles`),u(r,`triangulation.triangles.length`,v.length,0,N);for(let t of R){let n=this.sourceStatus[t];if(n===void 0&&t!==`count`&&t!==`requiredCount`&&t!==`overflow`)continue;let i=`triangulation.status.${t}`;e(r,n!==void 0,`${i} must be one packed view`),d(n,[`uint32`],S,i),l(r,i,n,1)}d(b.values,[`float32`],S,`output.values`),d(b.validity,[`uint32`],S,`output.validity`),l(r,`output.values`,b.values,this.cellCount),l(r,`output.validity`,b.validity,this.cellCount);for(let e of z){let t=`output.status.${e}`;d(x[e],[`uint32`],S,t),l(r,t,x[e],1)}let C=this.getOutputViews();p(r,C,this.getInputViews()),e(r,new Set(Object.values(C).map(s)).size===Object.keys(C).length,`output.values, output.validity and output.status must use distinct buffers`),this.band=h(b.values,this.grid,{id:r,validity:b.validity});let w=v.length>0&&m.length>=3,T=w?Math.ceil(Math.log2(v.length)):0;this.leafCapacity=w?2**T:0;let E=Number(L.some(e=>this.sourceStatus[e]!==void 0));this.estimatedCommandNodeCount=E+(w?6+T+(v.length>1?96:0):3),f(r,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,grid:n,cellCount:r,leafCapacity:i,triangles:s,sourceStatus:c,inputs:l,output:d}=this,f={...this.getInputViews(),...this.getOutputViews()};o(t,e,Object.values(f)),_(e,t,Object.fromEntries(Object.entries(f).filter(([,e])=>e&&e.length>0)));let p={"frame state":20,...i?{"triangle bounds":s.length*8,"BVH node planes or children":(2*i-1)*8,"BVH leaf rows":i*4,"Morton sort binding":Math.max(64,s.length*8),"cell candidates":r*16}:{}};for(let[n,r]of Object.entries(p))a(e.device,t,n,r,`reduce triangle capacity or raster size`),u(t,`${n} allocation bytes`,r,1,e.device.limits.maxBufferSize);return $(e,{id:t,grid:n,cellCount:r,leafCapacity:i,triangles:s,sourceStatus:c,...l,output:d})}getInputViews(){return{...this.inputs,"triangulation.triangles":this.triangles,...Object.fromEntries(R.map(e=>[`triangulation.status.${e}`,this.sourceStatus[e]]))}}getOutputViews(){return{"output.values":this.output.values,"output.validity":this.output.validity,...Object.fromEntries(z.map(e=>[`output.status.${e}`,this.output.status[e]]))}}},ae=D({parameters:A,rebuildOn:[`grid.width`,`grid.height`],caption:`Two triangles interpolate four distinct synthetic sites. The raster stops at the hull.`,createInputs({world:e}){let t=Float32Array.of(0,0,0,0,4,0,0,4,3,3);return{positions:t,values:Float32Array.of(0,999,8,12,0),drawPositions:t.map((t,n)=>n%2==0?(t+.5)/6*e.width:(t+1.5)/6*e.height)}},build(e,t,n){let r=n[`grid.width`],i=n[`grid.height`],a={width:r,height:i,affine:[6/r,0,-.5,0,-6/i,4.5],pixelInterpretation:`area`},o=e.upload(`positions`,`float32x2`,t.positions),s=e.upload(`source-values`,`float32`,t.values),c=e.upload(`parameters`,`float32`,V(a)),l=e.allocate(`triangles`,`uint32x3`,8),u=t=>e.allocate(t,`uint32`,1).view,d=e.allocate(`triangle-count`,`uint32`,1),f={triangles:l.view,status:{count:d.view,requiredCount:u(`required-count`),overflow:u(`triangle-overflow`),invalidCount:u(`invalid-sites`),converged:u(`converged`),iterationLimitReached:u(`iteration-limit-reached`),approximation:u(`approximation`)}};e.graph.add(new m({positions:o.view,output:f}));let p=e.allocate(`surface`,`float32`,r*i),h=e.allocate(`validity`,`uint32`,r*i);return e.graph.add(new ie({grid:a,parameters:c.view,positions:o.view,values:s.view,triangulation:f,output:{values:p.view,validity:h.view,status:{complete:u(`complete`),inputIncomplete:u(`input-incomplete`),invalidCount:u(`invalid-triangles`),unresolvedCount:u(`unresolved-cells`)}}})),{outputs:{surface:p,validity:h,triangles:l,count:d,drawPositions:e.upload(`draw-positions`,`float32x2`,t.drawPositions)}}},interaction:{kind:`probe`,hint:`sample a cell`,rest:[.42,.58],resolve(e,{outputs:t,values:n,world:r,peek:i}){let a=n[`grid.width`],o=n[`grid.height`],s=[0,0,r.width,r.height],{column:c,row:l,index:u}=O(a,o,s,e.x,e.y),d=k(a,o,s,c,l),f=i(t.validity)?.[u],p=i(t.surface)?.[u];return{glyphs:[{shape:`crosshair`,at:d}],readout:f===void 0||p===void 0?`Reading cell`:f===0?`No valid sample`:`Cell value ${p.toFixed(2)}`}}},draw:({outputs:e,values:t})=>[{layer:`raster`,values:e.surface,columns:t[`grid.width`],rows:t[`grid.height`],range:[0,12]},{layer:`triangles`,context:!0,positions:e.drawPositions,triangles:e.triangles,count:e.count},{layer:`dots`,context:!0,positions:e.drawPositions,radius:3}]});export{ae as default};