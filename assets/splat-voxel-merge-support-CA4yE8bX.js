import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,s as n,t as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{c as i,d as a,n as o}from"./construction-snapshot-DoJVhTks.js";import{t as s}from"./gpu-scan-DYqXBYCv.js";import{t as c}from"./gpu-grid-coordinate-DwQPYH7E.js";import{C as l,D as u,F as d,N as f,_ as p,j as m,v as h,w as g,x as _}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as v}from"./uint64-wgsl-j3I60ZlC.js";import{t as y}from"./binary-search-wgsl-KqEjkes6.js";import{b}from"./spatial-context-DmS4L1rK.js";import{a as x,s as S}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as C}from"./wgsl-common-BKrfDSni.js";import{t as w}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as T}from"./scaled-quotient-wgsl-UDyhQag6.js";import{t as E}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{t as D}from"./rectangular-grid-coordinate-Dl_1VbQY.js";import{i as O,n as k,r as A,t as j}from"./splat-scene-BBLMb_cA.js";import{r as M}from"./splat-voxel-grid-BAR_1WPC.js";import{r as N}from"./graph-k_NDdRny.js";import{t as P}from"./gpu-splat-principal-axes-dominant-component-wgsl-CGr1o0so.js";var ee=`
${c}
${D}
${T}

fn getSimplifyCellCoordinate(value: f32, origin: f32, cellSize: f32, extent: u32) -> u32 {
  let words = vec3u(bitcast<u32>(value), bitcast<u32>(origin) ^ 0x80000000u,
    bitcast<u32>(cellSize) ^ 0x80000000u);
  // The exact predicate evaluates value - origin - edge * cellSize without rounding the face.
  var difference = value - origin;
  var power = 0;
  if (!isSplatFinite(difference)) {
    difference = value * 0.5 - origin * 0.5;
    power = 1;
  }
  var candidate = 0u;
  if (difference > 0.0) {
    let limit = f32(extent);
    let exponent = frexp(difference).exp - frexp(cellSize).exp + power;
    candidate = extent;
    if (exponent <= frexp(limit).exp) {
      candidate = u32(clamp(getScaledQuotient(difference, cellSize, 1.0, power), 0.0, limit));
    }
  }
  if (isAtOrAboveWideGridEdge(words, vec3u(1u, 1u, candidate))) {
    if (candidate == extent || !isAtOrAboveWideGridEdge(words, vec3u(1u, 1u, candidate + 1u))) {
      return candidate;
    }
  } else {
    if (candidate > 0u && isAtOrAboveWideGridEdge(words, vec3u(1u, 1u, candidate - 1u))) {
      return candidate - 1u;
    }
    if (!isAtOrAboveWideGridEdge(words, vec3u(1u, 1u, 0u))) { return extent; }
  }
  // At most 14 steps with GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS (8192), including the upper face.
  var lower = 0u;
  var upper = extent + 1u;
  for (var step = 0u; step < 14u && upper - lower > 1u; step++) {
    let edge = lower + (upper - lower) / 2u;
    if (isAtOrAboveWideGridEdge(words, vec3u(1u, 1u, edge))) {
      lower = edge;
    } else {
      upper = edge;
    }
  }
  return lower;
}
`;function te(e,t){return`
  ${P}
  ${e%2==0?`
  fn isSimplifyAxisNumeratorNegative(rotation: vec4u, localAxis: u32, component: u32, negate: bool) -> bool {
    var numerator: array<u32, SPLAT_AXIS_NUMERATOR_WORDS>;
    addSplatAxisNumerator(&numerator, rotation, localAxis, component, negate);
    return (numerator[SPLAT_AXIS_NUMERATOR_WORDS - 1u] >> 31u) != 0u;
  }`:``}
  fn getSimplifyNormalKey(scale: vec3f, rotation: vec4f) -> u32 {
    let scaleWords = bitcast<vec3u>(scale);
    let shortest = select(select(2u, 1u, scaleWords.y <= scaleWords.z), 0u,
      scaleWords.x <= scaleWords.y && scaleWords.x <= scaleWords.z);
    let axis = getSplatRotationMatrix(rotation)[shortest];
    let rotationWords = bitcast<vec4u>(rotation);
    let face = getSplatAxisDominantComponent(axis, rotationWords, shortest);
    let dominant = axis[face];
    var plane = axis.yz;
    if (face == 1u) {
      plane = axis.xz;
    } else if (face == 2u) {
      plane = axis.xy;
    }
    // The normal is unit length to float32 roundoff, so its dominant magnitude exceeds 0.5.
    let coordinates = 0.5 * (plane * select(1.0, -1.0, dominant < 0.0) /
      max(abs(dominant), 0.5) + vec2f(1.0));
    var bins = vec2u(clamp(floor(coordinates * ${e}.0), vec2f(0.0), vec2f(${e-1}.0)));
    ${e%2==0?`
    // Use the exact oriented sign on both sides of the rounded central boundary.
    if (abs(coordinates.x - 0.5) <= 0x1p-21f) {
      bins.x = ${e/2}u - u32(isSimplifyAxisNumeratorNegative(
        rotationWords, shortest, select(0u, 1u, face == 0u), dominant < 0.0));
    }
    if (abs(coordinates.y - 0.5) <= 0x1p-21f) {
      bins.y = ${e/2}u - u32(isSimplifyAxisNumeratorNegative(
        rotationWords, shortest, select(2u, 1u, face == 2u), dominant < 0.0));
    }`:``}
    return (face << ${2*t}u) | (bins.x << ${t}u) | bins.y;
  }`}function ne(e,t){return`
  const COLOR_LEVELS: u32 = ${e}u;
  ${t?`fn getSimplifyColorBins(row: u32) -> vec4u {
        let word = vec4u(colors[colorsOffset + row]);
        let bytes = (word >> vec4u(0u, 8u, 16u, 24u)) & vec4u(255u);
        return min(bytes * vec4u(COLOR_LEVELS) / vec4u(255u), vec4u(COLOR_LEVELS - 1u));
      }`:`fn getSimplifyColorBin(channel: f32) -> u32 {
        let word = bitcast<u32>(channel);
        if ((word & 0x80000000u) != 0u) { return 0u; }
        if (word >= 0x3f800000u) { return COLOR_LEVELS - 1u; }
        let shift = 150u - (word >> 23u);
        // The product uses at most 32 bits, so a larger shift contributes bin zero.
        if (shift >= 32u) { return 0u; }
        let significand = (word & 0x7fffffu) | 0x800000u;
        return (significand * COLOR_LEVELS) >> shift;
      }
      fn getSimplifyColorBins(color: vec4f) -> vec4u {
        return vec4u(getSimplifyColorBin(color.x), getSimplifyColorBin(color.y),
          getSimplifyColorBin(color.z), getSimplifyColorBin(color.w));
      }`}`}var F=`
fn isMergeVectorFinite(value: vec3f) -> bool {
  return isSplatFinite(value.x) && isSplatFinite(value.y) && isSplatFinite(value.z);
}
fn getMergeOrigin() -> vec3f {
  return vec3f(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u]);
}
fn getMergeCellSize() -> f32 { return parameters[parametersOffset + 3u]; }
fn getMergeMinimumScale() -> f32 { return parameters[parametersOffset + 4u]; }
fn isMergeParametersValid() -> bool {
  let cellSize = getMergeCellSize();
  let minimumScale = getMergeMinimumScale();
  return isMergeVectorFinite(getMergeOrigin()) &&
    isSplatFinite(cellSize) && cellSize >= 0x1p-126 &&
    isSplatFinite(minimumScale) && minimumScale >= 0x1p-126;
}
`,I=`
${v}

fn getMergeMagnitudeBits(value: f32) -> u32 { return bitcast<u32>(value) & 0x7fffffffu; }
fn getMergeSignificand(bits: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, bits >= 0x800000u);
}
fn getMergeSpacing(bits: u32) -> i32 { return i32(max(1u, bits >> 23u)) - 150; }
`,L=`
${I}

struct MergeFaceTerm {
  words: vec2u,
  exponent: i32,
}

fn makeMergeFaceTerm(words: vec2u, spacing: i32) -> MergeFaceTerm {
  if (all(words == vec2u(0u))) { return MergeFaceTerm(words, -1024); }
  let highest = select(31u - countLeadingZeros(words.y), 63u - countLeadingZeros(words.x), words.x != 0u);
  // Put the leading bit at 62 to leave room for addition.
  return MergeFaceTerm(shiftLeftUint64(words, 62u - highest), spacing + i32(highest));
}

fn compareMergeFaceSum(first: MergeFaceTerm, second: MergeFaceTerm, boundary: MergeFaceTerm) -> i32 {
  let exponent = max(max(first.exponent, second.exponent), boundary.exponent);
  let firstShift = u32(exponent - first.exponent);
  let secondShift = u32(exponent - second.exponent);
  let targetShift = u32(exponent - boundary.exponent);
  let firstWords = shiftRightUint64(first.words, firstShift);
  let secondWords = shiftRightUint64(second.words, secondShift);
  let targetWords = shiftRightUint64(boundary.words, targetShift);
  // If the boundary is largest, it has no discarded bits and at most one summand can
  // discard bits in a close comparison. If a summand is largest and the boundary has
  // discarded bits, their normalized mantissas are already far apart.
  let comparison = compareUint64(addUint64(firstWords, secondWords), targetWords);
  if (comparison != 0) { return comparison; }
  let lost = any(shiftLeftUint64(firstWords, firstShift) != first.words) ||
    any(shiftLeftUint64(secondWords, secondShift) != second.words);
  return select(0, 1, lost);
}

fn isMergeAtOrAboveFace(position: f32, origin: f32, cellSize: f32, face: u32) -> bool {
  let positionBits = getMergeMagnitudeBits(position);
  let originBits = getMergeMagnitudeBits(origin);
  let sizeBits = getMergeMagnitudeBits(cellSize);
  let positionTerm = makeMergeFaceTerm(vec2u(0u, getMergeSignificand(positionBits)), getMergeSpacing(positionBits));
  let originTerm = makeMergeFaceTerm(vec2u(0u, getMergeSignificand(originBits)), getMergeSpacing(originBits));
  let distance = makeMergeFaceTerm(multiplyUint32Wide(getMergeSignificand(sizeBits), face), getMergeSpacing(sizeBits));
  let negativeOrigin = (bitcast<u32>(origin) >> 31u) != 0u && originBits != 0u;
  if ((bitcast<u32>(position) >> 31u) != 0u && positionBits != 0u) {
    return negativeOrigin && compareMergeFaceSum(positionTerm, distance, originTerm) <= 0;
  }
  if (negativeOrigin) {
    return compareMergeFaceSum(positionTerm, originTerm, distance) >= 0;
  }
  return compareMergeFaceSum(originTerm, distance, positionTerm) <= 0;
}
`,R=`
${I}
struct MergeMass {
  fraction: f32,
  exponent: i32,
  words: vec3u,
}

fn makeMergeMass(words: vec3u, exponent: i32) -> MergeMass {
  let mantissa = words.x >> 8u;
  let remainder = words.x & 255u;
  let roundUp = remainder > 128u ||
    (remainder == 128u && (words.y != 0u || words.z != 0u || (mantissa & 1u) != 0u));
  return MergeMass(f32(mantissa + u32(roundUp)) * 0x1p-24, exponent, words);
}
fn getMergeScaleOrder(scale: vec3f) -> vec3u {
  let words = bitcast<vec3u>(scale);
  var order = vec3u(0u, 1u, 2u);
  if (words[order.x] > words[order.y]) { order = order.yxz; }
  if (words[order.y] > words[order.z]) { order = order.xzy; }
  if (words[order.x] > words[order.y]) { order = order.yxz; }
  return order;
}
fn getMergeMass(scale: vec3f, opacity: f32) -> MergeMass {
  if (getMergeMagnitudeBits(opacity) == 0u) { return makeMergeMass(vec3u(0u), 0); }
  let bits = bitcast<vec4u>(vec4f(scale, opacity));
  let significands = vec4u(getMergeSignificand(bits.x), getMergeSignificand(bits.y),
    getMergeSignificand(bits.z), getMergeSignificand(bits.w));
  let shifts = countLeadingZeros(significands) - vec4u(8u);
  let normalized = significands << shifts;
  let pair = multiplyUint32Wide(normalized.x, normalized.y);
  let tripleLow = multiplyUint32Wide(pair.y, normalized.z);
  let tripleHigh = addUint64(multiplyUint32Wide(pair.x, normalized.z), vec2u(0u, tripleLow.x));
  let low = multiplyUint32Wide(tripleLow.y, normalized.w);
  let middle = addUint64(multiplyUint32Wide(tripleHigh.y, normalized.w), vec2u(0u, low.x));
  let high = tripleHigh.x * normalized.w + middle.x;
  // Each normalized factor has 24 bits, so the 96-bit product needs at most three left shifts.
  let shift = countLeadingZeros(high);
  let words = vec3u(high << shift, middle.y << shift, low.y << shift) |
    (vec3u(middle.y >> 1u, low.y >> 1u, 0u) >> vec3u(31u - shift));
  let exponent = getMergeSpacing(bits.x) + getMergeSpacing(bits.y) +
    getMergeSpacing(bits.z) + getMergeSpacing(bits.w) -
    i32(shifts.x + shifts.y + shifts.z + shifts.w + shift) + 96;
  return makeMergeMass(words, exponent);
}

fn isMergeMassGreater(left: MergeMass, right: MergeMass) -> bool {
  if (right.words.x == 0u) { return left.words.x != 0u; }
  if (left.exponent != right.exponent) { return left.exponent > right.exponent; }
  if (left.words.x != right.words.x) { return left.words.x > right.words.x; }
  return isLessUint64(right.words.yz, left.words.yz);
}

struct MergeAlignedMass {
  words: vec4u,
  discarded: bool,
}

// Store 96 fraction bits at the largest input exponent and leave a word for the sum of 4096
// rows. Keep track of each term with omitted bits for a conservative saturation comparison.
fn shiftMergeMass(words: vec3u, shift: i32) -> MergeAlignedMass {
  if (shift == 0) { return MergeAlignedMass(vec4u(0u, words), false); }
  if (shift < 0) {
    let bits = u32(-shift); // The volume comparison bounds this to at most 12.
    let carry = vec4u(words, 0u) >> vec4u(32u - bits);
    return MergeAlignedMass((vec4u(0u, words) << vec4u(bits)) | carry, false);
  }
  if (shift >= 96) { return MergeAlignedMass(vec4u(0u), any(words != vec3u(0u))); }
  let whole = u32(shift) / 32u;
  let bits = u32(shift) % 32u;
  var retained = words;
  var lost = false;
  if (whole == 2u) {
    retained = vec3u(0u, 0u, words.x);
    lost = words.y != 0u || words.z != 0u;
  } else if (whole == 1u) {
    retained = vec3u(0u, words.xy);
    lost = words.z != 0u;
  }
  if (bits != 0u) {
    lost = lost || (retained.z & ((1u << bits) - 1u)) != 0u;
    retained = (retained >> vec3u(bits)) | (vec3u(0u, retained.xy) << vec3u(32u - bits));
  }
  return MergeAlignedMass(vec4u(0u, retained), lost);
}

fn addMergeMassWords(first: vec4u, second: vec4u) -> vec4u {
  let low = addUint64(first.zw, second.zw);
  let high = addUint64(addUint64(first.xy, second.xy),
    vec2u(0u, u32(isLessUint64(low, first.zw))));
  return vec4u(high, low);
}
fn compareMergeMassWords(first: vec4u, second: vec4u) -> i32 {
  let high = compareUint64(first.xy, second.xy);
  return select(compareUint64(first.zw, second.zw), high, high != 0);
}

fn classifyMergeSaturation(sum: vec4u, discardedCount: u32, exponent: i32, volume: MergeMass) -> u32 {
  if (volume.exponent > exponent + 12) { return 0u; }
  let volumeLimit = shiftMergeMass(volume.words, exponent - volume.exponent);
  let comparison = compareMergeMassWords(sum, volumeLimit.words);
  if (comparison > 0 || (comparison == 0 && !volumeLimit.discarded && discardedCount != 0u)) {
    return 1u;
  }
  if (discardedCount != 0u && compareMergeMassWords(
      addMergeMassWords(sum, vec4u(0u, 0u, 0u, discardedCount)), volumeLimit.words) > 0) {
    return 2u; // The sub-quantum terms could change the comparison.
  }
  return 0u;
}

`,z=`
fn readMergeMass(row: u32) -> MergeMass {
  let offset = weightsOffset + 4u * row;
  return makeMergeMass(vec3u(weights[offset], weights[offset + 1u], weights[offset + 2u]),
    bitcast<i32>(weights[offset + 3u]));
}
fn getMergeWeight(mass: MergeMass, maximumExponent: i32) -> f32 {
  if (mass.fraction == 0.0) { return 0.0; }
  return ldexp(mass.fraction, mass.exponent - maximumExponent);
}
`,B=`
fn getMergePosition(row: u32) -> vec3f {
  let offset = positionsOffset + 3u * row;
  return vec3f(positions[offset], positions[offset + 1u], positions[offset + 2u]);
}
fn getMergeScale(row: u32) -> vec3f {
  let offset = scalesOffset + 3u * row;
  return vec3f(scales[offset], scales[offset + 1u], scales[offset + 2u]);
}
`,V=`
fn getMergeCellKey(cell: vec3u) -> u32 {
  return cell.x + COLUMNS * (cell.y + ROWS * cell.z);
}

`,H=`
fn getMergeRotation(row: u32) -> vec4f {
  let offset = rotationsOffset + 4u * row;
  return vec4f(rotations[offset], rotations[offset + 1u], rotations[offset + 2u],
    rotations[offset + 3u]);
}
`,U=`
${w}

fn addMergeWeight(sum: ptr<function, f32>, error: ptr<function, f32>, weight: f32) {
  let next = *sum + weight;
  *error += getAdditionRoundingError(*sum, weight, next);
  *sum = next;
}
fn getMergeWeightTotal(sum: f32, error: f32) -> f32 {
  return sum + error;
}

struct MergeFittedOpacity {
  opacity: f32,
  lostPositiveMass: bool,
}

// The caller checks for zero source mass and classifies exact saturation before this conversion.
fn getMergeFittedOpacity(weightSum: f32, massExponent: i32, volume: MergeMass) -> MergeFittedOpacity {
  let total = frexp(weightSum);
  let exponent = total.exp + massExponent - volume.exponent;
  if (exponent > 1) { return MergeFittedOpacity(1.0, false); }
  let opacity = min(1.0, ldexp(total.fract / volume.fraction, exponent));
  return MergeFittedOpacity(opacity, opacity == 0.0);
}

fn getMergeMaximumComponent(value: vec3f) -> f32 {
  let magnitudes = abs(value);
  return max(magnitudes.x, max(magnitudes.y, magnitudes.z));
}
fn getMergeUnitVector(value: vec3f, exponent: i32) -> vec3f {
  return vec3f(ldexp(value.x, exponent), ldexp(value.y, exponent), ldexp(value.z, exponent));
}
fn getMergeVectorAddError(first: vec3f, second: vec3f, sum: vec3f) -> vec3f {
  return vec3f(getAdditionRoundingError(first.x, second.x, sum.x),
    getAdditionRoundingError(first.y, second.y, sum.y),
    getAdditionRoundingError(first.z, second.z, sum.z));
}

fn getMergeNorm(value: vec3f) -> f32 {
  let largest = getMergeMaximumComponent(value);
  if (!(largest > 0.0)) { return 0.0; }
  let exponent = frexp(largest).exp;
  return ldexp(length(getMergeUnitVector(value, clamp(-exponent, -128, 128))), exponent);
}

// Append a weighted row to a triangular covariance factor using Givens rotations. Store the
// factor as three rows, so the next update can use the same row orientation as the input.
fn appendMergeFactor(rows: ptr<function, mat3x3f>, value: vec3f) {
  var pending = value;
  for (var axis = 0u; axis < 3u; axis++) {
    let offDiagonal = pending[axis];
    if (offDiagonal == 0.0) { continue; }
    let row = (*rows)[axis];
    let diagonal = row[axis];
    if (diagonal == 0.0) {
      (*rows)[axis] = pending;
      return;
    }
    let normal = getMergeNorm(vec3f(diagonal, offDiagonal, 0.0));
    if (!(normal > 0.0)) { continue; }
    let exponent = frexp(normal).exp;
    let shift = clamp(-exponent, -128, 128);
    let rotation = vec2f(ldexp(diagonal, shift), ldexp(offDiagonal, shift)) / ldexp(normal, shift);
    var updated = row * rotation.x + pending * rotation.y;
    updated[axis] = normal;
    (*rows)[axis] = updated;
    pending = pending * rotation.x - row * rotation.y;
    pending[axis] = 0.0;
  }
}

fn rotateMergeFactor(columns: ptr<function, mat3x3f>, axes: ptr<function, mat3x3f>,
  firstAxis: u32, secondAxis: u32) -> bool {
  let first = (*columns)[firstAxis];
  let second = (*columns)[secondAxis];
  let firstLength = getMergeNorm(first);
  let secondLength = getMergeNorm(second);
  if (!(min(firstLength, secondLength) > 0.0)) { return false; }
  // Pair-local normalization tests correlation even beside a much longer third axis.
  let firstShift = clamp(-frexp(firstLength).exp, -128, 128);
  let secondShift = clamp(-frexp(secondLength).exp, -128, 128);
  let correlation = dot(getMergeUnitVector(first, firstShift) / ldexp(firstLength, firstShift),
    getMergeUnitVector(second, secondShift) / ldexp(secondLength, secondShift));
  if (abs(correlation) <= 2.5e-7) { return false; }
  let sharedShift = clamp(-frexp(max(firstLength, secondLength)).exp, -128, 128);
  let firstNorm = ldexp(firstLength, sharedShift);
  let secondNorm = ldexp(secondLength, sharedShift);
  let difference = (secondNorm - firstNorm) * (secondNorm + firstNorm);
  let coupling = 2.0 * firstNorm * secondNorm * correlation;
  let denominator = abs(difference) + getMergeNorm(vec3f(difference, coupling, 0.0));
  if (!(denominator > 0.0) || coupling == 0.0) { return false; }
  let tangent = select(-coupling, coupling, difference >= 0.0) / denominator;
  let cosine = inverseSqrt(1.0 + tangent * tangent);
  let sine = tangent * cosine;
  (*columns)[firstAxis] = first * cosine - second * sine;
  (*columns)[secondAxis] = first * sine + second * cosine;
  let firstVector = (*axes)[firstAxis];
  let secondVector = (*axes)[secondAxis];
  (*axes)[firstAxis] = firstVector * cosine - secondVector * sine;
  (*axes)[secondAxis] = firstVector * sine + secondVector * cosine;
  return true;
}

fn getMergeQuaternion(first: vec3f, second: vec3f) -> vec4f {
  // A cross product fixes the handedness without changing the covariance of the third axis.
  let third = cross(first, second);
  // Select the largest quaternion component before normalizing. This avoids division by the
  // trace near a half turn. Each branch constructs the quaternion times four times that component.
  let magnitudes = vec4f(
    1.0 + first.x + second.y + third.z,
    1.0 + first.x - second.y - third.z,
    1.0 - first.x + second.y - third.z,
    1.0 - first.x - second.y + third.z);
  let largest = max(max(magnitudes.x, magnitudes.y), max(magnitudes.z, magnitudes.w));
  var quaternion: vec4f;
  if (largest == magnitudes.x) {
    quaternion = vec4f(magnitudes.x, second.z - third.y, third.x - first.z, first.y - second.x);
  } else if (largest == magnitudes.y) {
    quaternion = vec4f(second.z - third.y, magnitudes.y, first.y + second.x, first.z + third.x);
  } else if (largest == magnitudes.z) {
    quaternion = vec4f(third.x - first.z, first.y + second.x, magnitudes.z, second.z + third.y);
  } else {
    quaternion = vec4f(first.y - second.x, first.z + third.x, second.z + third.y, magnitudes.w);
  }
  let unit = getSplatUnitQuaternion(quaternion);
  let canonical = select(unit, -unit, unit.x < 0.0);
  return vec4f(abs(canonical.x), canonical.yzw);
}
`,W=`GPUSplatSimplify`,G=`
${F}
fn getMaximumMergedScale() -> f32 { return parameters[parametersOffset + 5u]; }
fn areSimplifyParametersValid() -> bool {
  let maximumScale = getMaximumMergedScale();
  return isMergeParametersValid() && isSplatFinite(maximumScale) &&
    maximumScale >= getMergeMinimumScale();
}
`;function K(e){return`
  fn getSimplifyColor(row: u32) -> vec4f {
    ${e?`return unpack4x8unorm(colors[colorsOffset + row]);`:`let offset = colorsOffset + 4u * row;
         return bitcast<vec4f>(vec4u(colors[offset], colors[offset + 1u], colors[offset + 2u], colors[offset + 3u]));`}
  }
  fn isSimplifyColorFinite(color: vec4f) -> vec4<bool> {
    return vec4<bool>(isSplatFinite(color.x), isSplatFinite(color.y),
      isSplatFinite(color.z), isSplatFinite(color.w));
  }`}function q(e,t){return t===0?``:t===32?`high = low; low = ${e};`:`high = (high << ${t}u) | (low >> ${32-t}u);
    low = (low << ${t}u) | ${e};`}function J(e,r){let{id:i,scene:o,key:s,groupIds:c,voxelBits:l,parameters:u,diagnostics:d}=r,{positions:f,scales:p,rotations:m,opacities:h,mask:g}=o,{voxel:_,colorLevels:v,normalLevels:y,semanticClass:b}=s,x=f.length,S=y===void 0?0:Math.ceil(Math.log2(y)),C=y===void 0?0:2+2*S,w=v===void 0?0:Math.ceil(Math.log2(v)),T=4*w,D=c?32:l+C+T+(b?32:0),k=Math.max(0,D-32),A=2**k,j=2*A,M=3*A,N=a(e,`${i}-geometry-key`,`uint32`,3*x),P=a(e,`${i}-high-keys`,`uint32`,x),F=a(e,`${i}-low-keys`,`uint32`,x),I=a(e,`${i}-source-indices`,`uint32`,x),L=v===void 0?void 0:o.colors,R=b?o.semanticIds:void 0,z=L?.format===`unorm8x4`,U=[n(e,{id:`${i}-geometry-keys`,operation:W,bindings:[t(`positions`,f),t(`scales`,p),t(`rotations`,m),t(`opacities`,h),t(`parameters`,u),t(`geometry`,N,`read_write`),...g?[t(`mask`,g)]:[]],invocationCount:x,constants:_?{COLUMNS:_.dimensions[0],ROWS:_.dimensions[1],LAYERS:_.dimensions[2]}:void 0,declarations:`
        ${O}
        ${G}
        ${B}
        ${H}
        ${_?`
          override COLUMNS: u32;
          override ROWS: u32;
          override LAYERS: u32;
          ${V}
          ${ee}`:``}
        ${y===void 0?``:te(y,S)}
        fn getSimplifyGeometry(row: u32) -> vec3u {
          ${g?`if (mask[maskOffset + row] == 0u) { return vec3u(0u, 0u, 2u); }`:``}
          let position = getMergePosition(row);
          let scale = getMergeScale(row);
          let rotation = getMergeRotation(row);
          if (!isSplatRowValid(position, scale, rotation, opacities[opacitiesOffset + row])) {
            return vec3u(0u, 0u, 3u);
          }
          if (!areSimplifyParametersValid()) { return vec3u(0u, 0u, 1u); }
          var low = 0u;
          var high = 0u;
          ${_?`
            let origin = getMergeOrigin();
            let cellSize = getMergeCellSize();
            let extent = vec3u(COLUMNS, ROWS, LAYERS);
            let coordinate = vec3u(
              getSimplifyCellCoordinate(position.x, origin.x, cellSize, COLUMNS),
              getSimplifyCellCoordinate(position.y, origin.y, cellSize, ROWS),
              getSimplifyCellCoordinate(position.z, origin.z, cellSize, LAYERS));
            if (any(coordinate >= extent)) { return vec3u(0u, 0u, 1u); }
            low = getMergeCellKey(coordinate);`:``}
          ${q(`getSimplifyNormalKey(scale, rotation)`,C)}
          return vec3u(low, high, 0u);
        }`,body:`
        let keyWords = getSimplifyGeometry(index);
        let offset = geometryOffset + 3u * index;
        geometry[offset] = keyWords.x;
        geometry[offset + 1u] = keyWords.y;
        geometry[offset + 2u] = keyWords.z;`}),n(e,{id:`${i}-combine-keys`,operation:W,bindings:[t(`geometry`,N),t(`indices`,I,`read_write`),t(`highKeys`,P,`read_write`),t(`lowKeys`,F,`read_write`),...c?[t(`groupIds`,c)]:[],...R?[t(`semanticIds`,R)]:[],...L?[{name:`colors`,view:L,type:`u32`,access:`read`},t(`diagnostics`,d,`atomic`)]:[]],invocationCount:x,declarations:L?O+K(z)+ne(v,z):void 0,body:`
        let offset = geometryOffset + 3u * index;
        var classification = geometry[offset + 2u];
        var high = geometry[offset + 1u];
        var low = geometry[offset];
        indices[indicesOffset + index] = index;
        if (classification == 0u) {
          ${c?`low = groupIds[groupIdsOffset + index];
              if (low == 0xffffffffu) { classification = 1u; }`:`
              ${L?`
                let color = getSimplifyColor(index);
                if (all(isSimplifyColorFinite(color))) {
                  let bins = getSimplifyColorBins(${z?`index`:`color`});
                  let colorKey = (bins.x << ${3*w}u) | (bins.y << ${2*w}u) |
                    (bins.z << ${w}u) | bins.w;
                  ${q(`colorKey`,T)}
                } else {
                  classification = 1u;
                  atomicOr(&diagnostics[diagnosticsOffset + 1u], 1u);
                }`:``}
              ${R?q(`semanticIds[semanticIdsOffset + index]`,32):``}
              `}
        }
        highKeys[highKeysOffset + index] = select(high, classification << ${k}u, classification != 0u);
        lowKeys[lowKeysOffset + index] = select(low, 0u, classification != 0u);`})],J=E(e,{id:`${i}-key-order`,operation:W,indices:I,indicesAreIdentity:!0,keys:[{view:P,keyBits:k+2},{view:F,keyBits:Math.max(1,Math.min(D,32))}]});return U.push(...J.nodes),{nodes:U,highKeys:P,lowKeys:F,sortedHighKeys:J.sortedPrimaryKeys,sortedRows:J.sortedIndices,passKey:A,maskedKey:j,invalidKey:M}}var Y=`GPUSplatVoxelMerge`,re=`
override COLUMNS: u32;
override ROWS: u32;
`,X=`
const SEGMENT_STRIDE: u32 = 2u;
const FIT_STRIDE: u32 = 15u;
`;function ie(e,i){let{scene:o,id:c,cellCount:l,initialValues:u,maximumRowsPerVoxel:d,maximumOutputRows:f,output:p}=i,{positions:m,scales:h,rotations:g,opacities:_,mask:v}=o,[b,x,w]=i.dimensions,D={COLUMNS:b,ROWS:x,LAYERS:w},k=m.length,{parameters:A,nodes:j}=S(e,`${c}-frame-parameters`,i.parameters??u),M=a(e,`${c}-diagnostics`,`uint32`,2),N=a(e,`${c}-segments`,`uint32`,1+2*f);j.push(n(e,{id:`${c}-initialize`,operation:Y,bindings:[t(`diagnostics`,M,`read_write`),t(`segments`,N,`read_write`)],invocationCount:1,body:`
        diagnostics[diagnosticsOffset] = 0u;
        diagnostics[diagnosticsOffset + 1u] = 0u;
        segments[segmentsOffset] = 0u;
      `}));let P;if(k>0){let o=a(e,`${c}-keys`,`uint32`,k),u=a(e,`${c}-source-rows`,`uint32`,k);j.push(n(e,{id:`${c}-keys`,operation:Y,bindings:[t(`positions`,m),t(`scales`,h),t(`rotations`,g),t(`opacities`,_),...v?[t(`mask`,v)]:[],t(`parameters`,A),t(`keys`,o,`read_write`),t(`sourceRows`,u,`read_write`)],invocationCount:k,constants:{...D,CELL_COUNT:l},declarations:`
        ${re}
        override CELL_COUNT: u32;
        override LAYERS: u32;
        ${O}
        ${T}
        ${L}
        ${F}
        ${V}
        ${B}
        ${H}
        fn getMergeCellCoordinate(position: f32, origin: f32, cellSize: f32, axisCount: u32) -> f32 {
          var difference = position - origin;
          var power = 0;
          if (!isSplatFinite(difference)) {
            difference = position * 0.5 - origin * 0.5;
            power = 1;
          }
          if (difference <= 0.0) { return 0.0; }
          // An obviously out-of-grid quotient may exceed float32. Reject it before scaling.
          let extent = f32(axisCount);
          let exponent = frexp(difference).exp - frexp(cellSize).exp + power;
          if (exponent > frexp(extent).exp) { return extent; }
          return getScaledQuotient(difference, cellSize, 1.0, power);
        }
        fn getMergeCellAxis(position: f32, origin: f32, cellSize: f32, axisCount: u32) -> u32 {
          let coordinate = getMergeCellCoordinate(position, origin, cellSize, axisCount);
          let proposed = min(u32(coordinate), axisCount);
          if (!isMergeAtOrAboveFace(position, origin, cellSize, proposed)) {
            return select(proposed - 1u, axisCount, proposed == 0u);
          }
          if (proposed < axisCount && isMergeAtOrAboveFace(position, origin, cellSize, proposed + 1u)) {
            return proposed + 1u;
          }
          return proposed;
        }
        fn classifyMergeRow(row: u32) -> u32 {
          // Exclusion keys sort after every cell, in contiguous reason groups.
          ${v?`if (mask[maskOffset + row] == 0u) { return CELL_COUNT; }`:``}
          let position = getMergePosition(row);
          let opacity = opacities[opacitiesOffset + row];
          if (!isSplatRowValid(position, getMergeScale(row), getMergeRotation(row), opacity)) {
            return CELL_COUNT + 1u;
          }
          if (!isMergeParametersValid()) { return CELL_COUNT + 3u; }
          let origin = getMergeOrigin();
          let cellSize = getMergeCellSize();
          let cell = vec3u(getMergeCellAxis(position.x, origin.x, cellSize, COLUMNS),
            getMergeCellAxis(position.y, origin.y, cellSize, ROWS),
            getMergeCellAxis(position.z, origin.z, cellSize, LAYERS));
          if (any(cell >= vec3u(COLUMNS, ROWS, LAYERS))) { return CELL_COUNT + 2u; }
          return getMergeCellKey(cell);
        }
      `,body:`
        keys[keysOffset + index] = classifyMergeRow(index);
        sourceRows[sourceRowsOffset + index] = index;
      `}));let b=E(e,{id:`${c}-sort`,operation:Y,indices:u,indicesAreIdentity:!0,keys:[{view:o,keyBits:Math.ceil(Math.log2(l+4))}]});j.push(...b.nodes),P=b.sortedPrimaryKeys;let x=b.sortedIndices,S=a(e,`${c}-head-flags`,`uint32`,k),C=a(e,`${c}-ranks`,`uint32`,k);j.push(n(e,{id:`${c}-mark-heads`,operation:Y,bindings:[t(`sortedKeys`,P),t(`headFlags`,S,`read_write`),t(`diagnostics`,M,`atomic`)],invocationCount:k,constants:{CELL_COUNT:l,ROW_COUNT:k,MAXIMUM_ROWS_PER_VOXEL:d},declarations:`override CELL_COUNT: u32; override ROW_COUNT: u32; override MAXIMUM_ROWS_PER_VOXEL: u32;`,body:`
          let key = sortedKeys[sortedKeysOffset + index];
          let head = key < CELL_COUNT && (index == 0u || key != sortedKeys[sortedKeysOffset + index - 1u]);
          headFlags[headFlagsOffset + index] = u32(head);
          let firstDropped = index + MAXIMUM_ROWS_PER_VOXEL;
          if (head && firstDropped < ROW_COUNT && sortedKeys[sortedKeysOffset + firstDropped] == key) {
            atomicOr(&diagnostics[diagnosticsOffset], 1u);
          }
        `}),...new s({id:`${c}-rank-heads`,input:S,output:C}).getCommandNodes(e),n(e,{id:`${c}-compact-segments`,operation:Y,bindings:[t(`headFlags`,S),t(`ranks`,C),...f>0?[t(`sortedKeys`,P)]:[],t(`segments`,N,`read_write`)],invocationCount:f>0?k:1,declarations:f>0?X+y(`sortedKeys`):void 0,body:f>0?`
          let rank = ranks[ranksOffset + index];
          let head = headFlags[headFlagsOffset + index];
          if (index == ${k-1}u) {
            segments[segmentsOffset] = rank + head;
          }
          if (head == 0u || rank >= ${f}u) { return; }
          let key = sortedKeys[sortedKeysOffset + index];
          let end = upperBoundSortedKeys(index + 1u, min(index + ${d}u, ${k}u), key);
          let segmentOffset = segmentsOffset + 1u + rank * SEGMENT_STRIDE;
          segments[segmentOffset] = index;
          segments[segmentOffset + 1u] = end - index;
        `:`
          let last = ${k-1}u;
          segments[segmentsOffset] = ranks[ranksOffset + last] + headFlags[headFlagsOffset + last];
        `})),p.outputRows&&j.push(f===0?r(e,{id:`${c}-clear-source-map`,operation:Y,view:p.outputRows,type:`u32`,value:`0xffffffffu`}):n(e,{id:`${c}-map-source-rows`,operation:Y,bindings:[t(`sortedRows`,x),t(`headFlags`,S),t(`ranks`,C),t(`segments`,N),t(`outputRows`,p.outputRows,`read_write`)],invocationCount:k,declarations:X,body:`
          // The inclusive head count is the one-based rank of the run containing this row.
          let onePastRank = ranks[ranksOffset + index] + headFlags[headFlagsOffset + index];
          var outputRow = 0xffffffffu;
          if (onePastRank > 0u && onePastRank <= ${f}u) {
            let rank = onePastRank - 1u;
            let segmentOffset = segmentsOffset + 1u + rank * SEGMENT_STRIDE;
            let first = segments[segmentOffset];
            let end = first + segments[segmentOffset + 1u];
            // Excluded keys sort after all occupied runs, beyond the last run's retained end.
            if (index >= first && index < end) {
              outputRow = rank;
            }
          }
          let sourceRow = sortedRows[sortedRowsOffset + index];
          outputRows[outputRowsOffset + sourceRow] = outputRow;
        `})),f>0&&j.push(...ae(e,{...i,parameters:A,diagnostics:M,segments:N,keys:o,sortedRows:x}))}return j.push(...oe(e,{id:c,parameters:A,sortedKeys:P,diagnostics:M,segments:N,output:p,maximumOutputRows:f,cellCount:l,rowCount:k})),p.mask.length>0&&j.push(n(e,{id:`${c}-publish-mask`,operation:Y,bindings:[t(`count`,p.status.count),t(`mask`,p.mask,`read_write`),t(`positions`,p.positions,`read_write`)],invocationCount:p.mask.length,declarations:C,body:`
          let live = index < count[countOffset];
          mask[maskOffset + index] = u32(live);
          if (!live) {
            let offset = positionsOffset + 3u * index;
            let missing = getNaN();
            positions[offset] = missing;
            positions[offset + 1u] = missing;
            positions[offset + 2u] = missing;
          }
        `})),j}function ae(e,r){let{id:i,scene:o,output:s,cellCount:c,maximumOutputRows:l,maximumRowsPerVoxel:u,parameters:d,diagnostics:f,segments:p,keys:m,sortedRows:h}=r,{positions:g,scales:_,rotations:v,opacities:y}=o,b=g.length,x=a(e,`${i}-weights`,`uint32`,4*b),S=a(e,`${i}-fit`,`uint32`,15*l),C=fe,w=[n(e,{id:`${i}-weights`,operation:Y,bindings:[t(`scales`,_),t(`opacities`,y),t(`keys`,m),t(`weights`,x,`read_write`)],invocationCount:b,constants:{CELL_COUNT:c},declarations:`override CELL_COUNT: u32; ${R}`,body:`
        if (keys[keysOffset + index] >= CELL_COUNT) { return; }
        let offset = scalesOffset + 3u * index;
        let scale = vec3f(scales[offset], scales[offset + 1u], scales[offset + 2u]);
        let mass = getMergeMass(scale, opacities[opacitiesOffset + index]);
        let massOffset = weightsOffset + 4u * index;
        weights[massOffset] = mass.words.x;
        weights[massOffset + 1u] = mass.words.y;
        weights[massOffset + 2u] = mass.words.z;
        weights[massOffset + 3u] = bitcast<u32>(mass.exponent);
      `}),n(e,{id:`${i}-fit-moments`,operation:Y,bindings:[t(`positions`,g),t(`scales`,_),t(`rotations`,v),t(`weights`,x),t(`parameters`,d),t(`segments`,p),t(`sortedRows`,h),t(`fit`,S,`read_write`)],invocationCount:l,constants:{MAXIMUM_ROWS_PER_VOXEL:u},declarations:`
        override MAXIMUM_ROWS_PER_VOXEL: u32;
        ${X}
        ${O}
        ${F}
        ${B}
        ${H}
        ${R}
        ${z}
        ${U}
      `,body:`
        if (index >= segments[segmentsOffset]) { return; }
        let segmentOffset = segmentsOffset + 1u + index * SEGMENT_STRIDE;
        let start = segments[segmentOffset];
        let count = min(segments[segmentOffset + 1u], MAXIMUM_ROWS_PER_VOXEL);
        let firstRow = sortedRows[sortedRowsOffset + start];
        var heaviestRow = firstRow;
        var heaviest = makeMergeMass(vec3u(0u), 0);
        for (var member = 0u; member < count; member++) {
          let row = sortedRows[sortedRowsOffset + start + member];
          let mass = readMergeMass(row);
          if (mass.words.x != 0u && isMergeMassGreater(mass, heaviest)) {
            heaviest = mass;
            heaviestRow = row;
          }
        }

        let zeroMass = heaviest.words.x == 0u;
        let anchor = getMergePosition(heaviestRow);
        let anchorScale = getMergeScale(heaviestRow);
        let anchorRotation = getMergeRotation(heaviestRow);
        var identical = true;
        var magnitude = getMergeMaximumComponent(anchorScale);
        var weightSum = 0.0;
        var weightError = 0.0;
        var exactWeight = vec4u(0u);
        var discardedWeightCount = 0u;
        var lostWeight = false;
        for (var member = 0u; member < count; member++) {
          let row = sortedRows[sortedRowsOffset + start + member];
          let mass = readMergeMass(row);
          let weight = select(getMergeWeight(mass, heaviest.exponent), 1.0, zeroMass);
          if (mass.words.x != 0u) {
            let shifted = shiftMergeMass(mass.words, heaviest.exponent - mass.exponent);
            exactWeight = addMergeMassWords(exactWeight, shifted.words);
            discardedWeightCount += u32(shifted.discarded);
          }
          if (weight > 0.0) {
            let position = getMergePosition(row);
            let scale = getMergeScale(row);
            let rotation = getMergeRotation(row);
            identical = identical && all(bitcast<vec3u>(position) == bitcast<vec3u>(anchor)) &&
              all(bitcast<vec3u>(scale) == bitcast<vec3u>(anchorScale)) &&
              all(bitcast<vec4u>(rotation) == bitcast<vec4u>(anchorRotation));
            magnitude = max(magnitude, max(getMergeMaximumComponent(position - anchor),
              getMergeMaximumComponent(scale)));
            addMergeWeight(&weightSum, &weightError, weight);
          } else if (mass.words.x != 0u) {
            lostWeight = true;
          }
        }
        weightSum = getMergeWeightTotal(weightSum, weightError);
        let inverseWeight = 1.0 / max(weightSum, 0.5);
        var rawScale: vec3f;
        var mergedPosition = anchor;
        var mergedRotation: vec4f;
        let numericalFailure = !isSplatFinite(magnitude);
        var unfinished = false;
        if (identical || numericalFailure) {
          let order = getMergeScaleOrder(anchorScale);
          let axes = getSplatRotationMatrix(anchorRotation);
          rawScale = vec3f(anchorScale[order.x], anchorScale[order.y], anchorScale[order.z]);
          mergedRotation = getMergeQuaternion(axes[order.x], axes[order.y]);
        } else {
          let unit = frexp(max(magnitude, 0x1p-126)).exp;
          var weightedOffset = vec3f(0.0);
          var offsetError = vec3f(0.0);
          for (var member = 0u; member < count; member++) {
            let row = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(row), heaviest.exponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let term = weight * getMergeUnitVector(getMergePosition(row) - anchor, -unit);
              let next = weightedOffset + term;
              offsetError += getMergeVectorAddError(weightedOffset, term, next);
              weightedOffset = next;
            }
          }
          let meanOffset = (weightedOffset + offsetError) * inverseWeight;
          mergedPosition = anchor + getMergeUnitVector(meanOffset, unit);
          var factor = mat3x3f();
          // Insert the centre-spread rows before source axes, so a new long direction cannot
          // cancel an already accumulated thin source axis.
          for (var member = 0u; member < count; member++) {
            let row = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(row), heaviest.exponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let offset = getMergeUnitVector(getMergePosition(row) - anchor, -unit) - meanOffset;
              appendMergeFactor(&factor, offset * sqrt(weight * inverseWeight));
            }
          }
          for (var member = 0u; member < count; member++) {
            let row = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(row), heaviest.exponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let scale = getMergeUnitVector(getMergeScale(row), -unit) * sqrt(weight * inverseWeight);
              let axes = getSplatRotationMatrix(getMergeRotation(row));
              appendMergeFactor(&factor, axes[0] * scale.x);
              appendMergeFactor(&factor, axes[1] * scale.y);
              appendMergeFactor(&factor, axes[2] * scale.z);
            }
          }
          var columns = transpose(factor);
          var vectors = mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
          for (var sweep = 0u; sweep < 16u; sweep++) {
            let first = rotateMergeFactor(&columns, &vectors, 0u, 1u);
            let second = rotateMergeFactor(&columns, &vectors, 0u, 2u);
            let third = rotateMergeFactor(&columns, &vectors, 1u, 2u);
            unfinished = first || second || third;
            if (!unfinished) { break; }
          }
          let lengths = vec3f(getMergeNorm(columns[0]), getMergeNorm(columns[1]), getMergeNorm(columns[2]));
          let order = getMergeScaleOrder(lengths);
          rawScale = getMergeUnitVector(vec3f(lengths[order.x], lengths[order.y], lengths[order.z]), unit);
          mergedRotation = getMergeQuaternion(vectors[order.x], vectors[order.y]);
        }
        let minimumScale = getMergeMinimumScale();
        var mergedScale = max(rawScale, vec3f(minimumScale));
        var opacity = 0.0;
        var rowFlags = select(0u, ${C.ZERO_MASS}u, zeroMass);
        if (lostWeight || unfinished) { rowFlags |= ${C.NUMERICAL_APPROXIMATION}u; }
        if (numericalFailure || !isMergeVectorFinite(rawScale) ||
            !isMergeVectorFinite(mergedPosition)) {
          rowFlags |= ${C.NUMERICAL_APPROXIMATION}u;
          mergedPosition = getMergePosition(firstRow);
          mergedScale = vec3f(minimumScale);
          mergedRotation = vec4f(1.0, 0.0, 0.0, 0.0);
        } else {
          if (any(rawScale < vec3f(minimumScale))) { rowFlags |= ${C.SCALE_FLOORED}u; }
          if (!zeroMass) {
            let volume = getMergeMass(mergedScale, 1.0);
            let saturation = classifyMergeSaturation(exactWeight, discardedWeightCount, heaviest.exponent, volume);
            if (saturation == 1u) {
              rowFlags |= ${C.OPACITY_SATURATED}u;
              opacity = 1.0;
            } else {
              if (saturation == 2u) { rowFlags |= ${C.NUMERICAL_APPROXIMATION}u; }
              let fitted = getMergeFittedOpacity(weightSum, heaviest.exponent, volume);
              opacity = fitted.opacity;
              if (fitted.lostPositiveMass) { rowFlags |= ${C.NUMERICAL_APPROXIMATION}u; }
            }
          }
        }

        let offset = fitOffset + index * FIT_STRIDE;
        fit[offset] = bitcast<u32>(mergedPosition.x);
        fit[offset + 1u] = bitcast<u32>(mergedPosition.y);
        fit[offset + 2u] = bitcast<u32>(mergedPosition.z);
        fit[offset + 3u] = bitcast<u32>(mergedScale.x);
        fit[offset + 4u] = bitcast<u32>(mergedScale.y);
        fit[offset + 5u] = bitcast<u32>(mergedScale.z);
        fit[offset + 6u] = bitcast<u32>(mergedRotation.x);
        fit[offset + 7u] = bitcast<u32>(mergedRotation.y);
        fit[offset + 8u] = bitcast<u32>(mergedRotation.z);
        fit[offset + 9u] = bitcast<u32>(mergedRotation.w);
        fit[offset + 10u] = bitcast<u32>(opacity);
        fit[offset + 11u] = rowFlags;
        fit[offset + 12u] = heaviestRow;
        fit[offset + 13u] = bitcast<u32>(heaviest.exponent);
        fit[offset + 14u] = bitcast<u32>(inverseWeight);
      `})];if(o.colors||o.semanticIds){let r=o.colors,a=r?.format===`unorm8x4`,c=o.semanticIds;w.push(n(e,{id:`${i}-attributes`,operation:Y,bindings:[t(`segments`,p),t(`fit`,S,r?`read_write`:`read`),...r&&s.colors?[t(`weights`,x),t(`sortedRows`,h),{name:`colors`,view:r,type:`u32`,access:`read`},{name:`outputColors`,view:s.colors,type:a?`u32`:`f32`,access:`read_write`}]:[],...c&&s.semanticIds?[t(`semanticIds`,c),t(`outputSemanticIds`,s.semanticIds,`read_write`)]:[]],invocationCount:l,constants:r?{MAXIMUM_ROWS_PER_VOXEL:u}:{},declarations:`
        ${X}
        ${r?`override MAXIMUM_ROWS_PER_VOXEL: u32;
          ${O}
          ${R}
          ${z}
          ${K(a)}
        `:``}
      `,body:`
        if (index >= segments[segmentsOffset]) { return; }
        let offset = fitOffset + index * FIT_STRIDE;
        ${c?`
          let heaviestRow = fit[offset + 12u];
          outputSemanticIds[outputSemanticIdsOffset + index] = semanticIds[semanticIdsOffset + heaviestRow];
        `:``}
        ${r?`
          let segmentOffset = segmentsOffset + 1u + index * SEGMENT_STRIDE;
          let start = segments[segmentOffset];
          let count = min(segments[segmentOffset + 1u], MAXIMUM_ROWS_PER_VOXEL);
          let maximumExponent = bitcast<i32>(fit[offset + 13u]);
          let inverseWeight = bitcast<f32>(fit[offset + 14u]);
          let zeroMass = (fit[offset + 11u] & ${C.ZERO_MASS}u) != 0u;
          var approximate = false;
          var color = vec4f(0.0);
          for (var member = 0u; member < count; member++) {
            let row = sortedRows[sortedRowsOffset + start + member];
            let weight = select(getMergeWeight(readMergeMass(row), maximumExponent), 1.0, zeroMass);
            if (weight > 0.0) {
              let value = getSimplifyColor(row);
              let valid = isSimplifyColorFinite(value);
              approximate = approximate || !all(valid);
              color += select(vec4f(0.0), value, valid) * (weight * inverseWeight);
            }
          }
          let valid = isSimplifyColorFinite(color);
          color = select(vec4f(0.0), color, valid);
          if (approximate || !all(valid)) { fit[offset + 11u] |= ${C.COLOR_APPROXIMATION}u; }
          ${a?`outputColors[outputColorsOffset + index] = pack4x8unorm(color);`:`let outputOffset = outputColorsOffset + 4u * index;
          outputColors[outputOffset] = color.x;
          outputColors[outputOffset + 1u] = color.y;
          outputColors[outputOffset + 2u] = color.z;
          outputColors[outputOffset + 3u] = color.w;`}
        `:``}
      `}))}return w.push(n(e,{id:`${i}-publish-scene`,operation:Y,bindings:[t(`segments`,p),t(`fit`,S),t(`positions`,s.positions,`read_write`),t(`scales`,s.scales,`read_write`),t(`rotations`,s.rotations,`read_write`),t(`opacities`,s.opacities,`read_write`),t(`sourceCounts`,s.sourceCounts,`read_write`)],invocationCount:l,declarations:X,body:`
      if (index >= segments[segmentsOffset]) { return; }
      let offset = fitOffset + index * FIT_STRIDE;
      ${[0,1,2].map(e=>`positions[positionsOffset + 3u * index + ${e}u] = bitcast<f32>(fit[offset + ${e}u]);`).join(`
`)}
      ${[0,1,2].map(e=>`scales[scalesOffset + 3u * index + ${e}u] = bitcast<f32>(fit[offset + ${e+3}u]);`).join(`
`)}
      ${[0,1,2,3].map(e=>`rotations[rotationsOffset + 4u * index + ${e}u] = bitcast<f32>(fit[offset + ${e+6}u]);`).join(`
`)}
      opacities[opacitiesOffset + index] = bitcast<f32>(fit[offset + 10u]);
      let segmentOffset = segmentsOffset + 1u + index * SEGMENT_STRIDE;
      sourceCounts[sourceCountsOffset + index] = segments[segmentOffset + 1u];
    `}),n(e,{id:`${i}-publish-row-status`,operation:Y,bindings:[t(`segments`,p),t(`fit`,S),t(`rowStatus`,s.rowStatus,`read_write`),t(`diagnostics`,f,`atomic`)],invocationCount:l,declarations:X,body:`
      if (index >= segments[segmentsOffset]) { return; }
      let rowFlags = fit[fitOffset + index * FIT_STRIDE + 11u];
      rowStatus[rowStatusOffset + index] = rowFlags;
      if (rowFlags != 0u) { atomicOr(&diagnostics[diagnosticsOffset + 1u], 1u); }
    `})),w}function oe(e,r){let{id:i,parameters:a,sortedKeys:o,diagnostics:s,segments:c,output:l,maximumOutputRows:u,cellCount:d,rowCount:f}=r,{count:p,requiredCount:m,overflow:h,invalidCount:g,candidateOverflow:_,approximation:v,complete:b,maskedCount:x}=l.status;return[n(e,{id:`${i}-publish-cardinality`,operation:Y,bindings:[t(`segments`,c),...o?[t(`sortedKeys`,o)]:[],t(`count`,p,`read_write`),t(`requiredCount`,m,`read_write`),t(`overflow`,h,`read_write`),t(`invalidCount`,g,`read_write`),...x?[t(`maskedCount`,x,`read_write`)]:[]],invocationCount:1,constants:{MAXIMUM_OUTPUT_ROWS:u,...o?{ROW_COUNT:f,CELL_COUNT:d}:{}},declarations:`
        override MAXIMUM_OUTPUT_ROWS: u32;
        ${o?`override ROW_COUNT: u32; override CELL_COUNT: u32;
          ${y(`sortedKeys`)}`:``}
      `,body:`
        let required = segments[segmentsOffset];
        count[countOffset] = min(required, MAXIMUM_OUTPUT_ROWS);
        requiredCount[requiredCountOffset] = required;
        overflow[overflowOffset] = u32(required > MAXIMUM_OUTPUT_ROWS);
        ${o?`
          let firstInvalid = lowerBoundSortedKeys(0u, ROW_COUNT, CELL_COUNT + 1u);
          let afterInvalid = lowerBoundSortedKeys(firstInvalid, ROW_COUNT, CELL_COUNT + 2u);
          invalidCount[invalidCountOffset] = afterInvalid - firstInvalid;
          ${x?`maskedCount[maskedCountOffset] = firstInvalid - lowerBoundSortedKeys(0u, firstInvalid, CELL_COUNT);`:``}
        `:`invalidCount[invalidCountOffset] = 0u;
          ${x?`maskedCount[maskedCountOffset] = 0u;`:``}`}
      `}),n(e,{id:`${i}-publish-completeness`,operation:Y,bindings:[t(`diagnostics`,s),t(`parameters`,a),...o?[t(`sortedKeys`,o)]:[],t(`candidateOverflow`,_,`read_write`),t(`approximation`,v,`read_write`),...b?[t(`segments`,c),t(`complete`,b,`read_write`)]:[]],invocationCount:1,constants:{...b?{MAXIMUM_OUTPUT_ROWS:u}:{},...o?{ROW_COUNT:f,CELL_COUNT:d}:{}},declarations:`
        ${b?`override MAXIMUM_OUTPUT_ROWS: u32;`:``}
        ${o?`override ROW_COUNT: u32; override CELL_COUNT: u32;`:``}
        ${O}
        ${F}
      `,body:`
        let candidateLoss = diagnostics[diagnosticsOffset];
        let localizationLoss = ${o?`sortedKeys[sortedKeysOffset + ROW_COUNT - 1u] == CELL_COUNT + 3u`:`false`};
        let approximate = candidateLoss != 0u || diagnostics[diagnosticsOffset + 1u] != 0u ||
          localizationLoss || !isMergeParametersValid();
        candidateOverflow[candidateOverflowOffset] = candidateLoss;
        approximation[approximationOffset] = u32(approximate);
        ${b?`complete[completeOffset] = u32(!approximate && segments[segmentsOffset] <= MAXIMUM_OUTPUT_ROWS);`:``}
      `})]}var Z=`gpu-splat-voxel-merge`,se=1048576,ce=1048576,le=4096,ue=1024,de=1e-6,fe=Object.freeze({OPACITY_SATURATED:1,SCALE_FLOORED:2,ZERO_MASS:4,NUMERICAL_APPROXIMATION:8,COLOR_APPROXIMATION:16});function pe(e,t){return M(Z,t),me(Z,e.minimumScale,t)}function me(e,t=de,n){return _(e,`grid.cellSize`,n.cellSize,2**-126),_(e,`minimumScale`,t,2**-126),new Float32Array([...n.origin,n.cellSize,t])}var Q=[`positions`,`scales`,`rotations`,`opacities`,`colors`,`semanticIds`,`sourceCounts`,`rowStatus`,`mask`,`outputRows`],he={positions:`float32x3`,scales:`float32x3`,rotations:`float32x4`,opacities:`float32`,colors:[`float32x4`,`unorm8x4`],semanticIds:`uint32`,sourceCounts:`uint32`,rowStatus:`uint32`,mask:`uint32`,outputRows:`uint32`},$=[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`invalidCount`,`approximation`,`complete`,`maskedCount`],ge=class{id;spatialContext;estimatedCommandNodeCount;scene;output;parameters;initialValues;dimensions;cellCount;maximumRowsPerVoxel;maximumOutputRows;graphViews;bindingViews;constructor(t){let{id:n=Z,scene:r,grid:a,output:s,outputCapacity:c,parameters:l,spatialContext:u,maximumRowsPerVoxel:_=ue,minimumScale:v}=o(t,[`id`,`scene`,`grid`,`output`,`outputCapacity`,`parameters`,`spatialContext`,`maximumRowsPerVoxel`,`minimumScale`]);this.id=n,this.spatialContext=i(b(n,u,{coordinateSpaces:[`planar`],metrics:[`native`]})),e(n,a!=null,`grid must be given`);let y=o(a,[`origin`,`dimensions`,`cellSize`]),x={...y,origin:y.origin&&[...y.origin],dimensions:y.dimensions&&[...y.dimensions]};this.cellCount=M(n,x),this.dimensions=x.dimensions,this.initialValues=me(n,v,x),this.parameters=l,l!==void 0&&(m(l,[`float32`],`${n} parameters`),f(n,`parameters`,l,5)),e(n,r!=null,`scene must be given`),this.scene=j(r);let S=k(n,this.scene);p(n,`scene row count`,S,0,se,`GPU_SPLAT_VOXEL_MERGE_MAXIMUM_SCENE_ROWS`),p(n,`outputCapacity`,c,0,ce,`GPU_SPLAT_VOXEL_MERGE_MAXIMUM_OUTPUT_CAPACITY`),p(n,`maximumRowsPerVoxel`,_,1,le,`GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL`),this.maximumRowsPerVoxel=_,this.maximumOutputRows=Math.min(c,S,this.cellCount),this.estimatedCommandNodeCount=(S>0?156:3)+Number(c>0)+Number(!l),h(n,this.estimatedCommandNodeCount),e(n,s!=null,`output must be given`);let C=o(s,[...Q,`status`]),w=C.status;A(n,w,$);let T=o(w,$),E={};for(let t of Q){let r=C[t];(t===`colors`||t===`semanticIds`)&&e(n,!!r==!!this.scene[t],`output.${t} must be given exactly when scene.${t} is given`),(r!==void 0||t!==`colors`&&t!==`semanticIds`&&t!==`outputRows`)&&(e(n,r!=null,`output.${t} must be given`),t===`colors`?(m(r,he.colors,`${n} output.colors`),e(n,r.format===this.scene.colors?.format,`output.colors format must match scene.colors`)):m(r,[he[t]],`${n} output.${t}`),f(n,`output.${t}`,r,t===`outputRows`?S:c),E[`output.${t}`]=r)}for(let t of $){let r=T[t];(t!==`complete`&&t!==`maskedCount`||r!==void 0)&&(e(n,r!=null,`output.status.${t} must be given`),m(r,[`uint32`],`${n} output.status.${t}`),f(n,`output.status.${t}`,r,1),E[`output.status.${t}`]=r)}let D=Object.fromEntries(Object.entries(this.scene).map(([e,t])=>[`scene.${e}`,t]));g(n,E,{...D,parameters:l});let O=new Map;for(let[t,r]of Object.entries(E)){let i=r.buffer.defaultBuffer?d(r.buffer.defaultBuffer):r.buffer,a=O.get(i);e(n,a===void 0,`${t} must not share a buffer with ${a}`),O.set(i,t)}this.output={...C,status:T},this.graphViews={...D,parameters:l,...E};let N=S>0,P=this.maximumOutputRows>0;this.bindingViews={...N?D:{},"scene.colors":P?this.scene.colors:void 0,"scene.semanticIds":P?this.scene.semanticIds:void 0,parameters:l,...Object.fromEntries(Object.entries(E).filter(([e])=>e.startsWith(`output.status.`))),...P?Object.fromEntries(Q.filter(e=>e!==`mask`&&e!==`positions`&&e!==`outputRows`).map(e=>[`output.${e}`,C[e]])):{},"output.mask":c>0?C.mask:void 0,"output.positions":c>0?C.positions:void 0,"output.outputRows":N?C.outputRows:void 0}}getCommandNodes(e){let{id:t,scene:n,maximumOutputRows:r}=this;u(t,e,Object.values(this.graphViews)),x(e,t,this.bindingViews);for(let[i,a]of[[`sort and scan scratch`,n.positions.length],[`weight scratch`,r>0?n.positions.length*4:0],[`segment scratch`,1+r*2],[`fit scratch`,r*15],[`diagnostic scratch`,2],[`parameter scratch`,this.parameters?0:5]]){let n=a*Uint32Array.BYTES_PER_ELEMENT;p(t,`${i} allocation byteLength`,n,0,e.device.limits.maxBufferSize,`device maxBufferSize`),l(e.device,t,i,n,`reduce scene row count or outputCapacity`)}return ie(e,{id:t,scene:n,output:this.output,parameters:this.parameters,initialValues:this.initialValues,dimensions:this.dimensions,cellCount:this.cellCount,maximumOutputRows:r,maximumRowsPerVoxel:this.maximumRowsPerVoxel})}},_e=[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`invalidCount`,`approximation`],ve=3072;function ye(e,t,n){let r=Math.max(e.extent.halfEast,400),{halfNorth:i,bottom:a,top:o}=e.extent;return{origin:[-r-16,-i-16,a-16],cellSize:t,dimensions:[Math.ceil((2*r+32)/n),Math.ceil((2*i+32)/n),Math.ceil((o-a+32)/n)]}}function be(e,t,n){let r=e.allocate(`${t}-positions`,`float32x3`,n),i=e.allocate(`${t}-scales`,`float32x3`,n),a=e.allocate(`${t}-rotations`,`float32x4`,n),o=e.allocate(`${t}-opacities`,`float32`,n),s=e.allocate(`${t}-colors`,`float32x4`,n),c=e.allocate(`${t}-semantic-ids`,`uint32`,n),l=e.allocate(`${t}-mask`,`uint32`,n),u=e.allocate(`${t}-source-counts`,`uint32`,n),d=e.allocate(`${t}-row-status`,`uint32`,n),f=N(e,t,_e);return{positions:r,scales:i,sourceCounts:u,semanticIds:c,mask:l,status:f.buffers,views:{positions:r.view,scales:i.view,rotations:a.view,opacities:o.view,colors:s.view,semanticIds:c.view,mask:l.view,sourceCounts:u.view,rowStatus:d.view,status:f.views}}}function xe(e,t){let n=t(e.count)?.[0],r=t(e.overflow)?.[0],i=t(e.candidateOverflow)?.[0],a=t(e.invalidCount)?.[0],o=t(e.approximation)?.[0],s=[r?`overflow`:``,i?`candidate loss`:``,a?`${a} invalid`:``,o?`approx.`:``].filter(Boolean);return{count:n?.toLocaleString(`en-US`)??`…`,diagnostic:s.length?` (${s.join(`, `)})`:``}}export{H as _,ge as a,pe as c,K as d,J as f,z as g,B as h,xe as i,W as l,R as m,be as n,de as o,U as p,ye as r,fe as s,ve as t,G as u};