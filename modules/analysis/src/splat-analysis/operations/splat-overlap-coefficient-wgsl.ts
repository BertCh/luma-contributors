// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** NaN denotes an unresolved coefficient outside the scaled determinant domain. @internal */
export const SPLAT_OVERLAP_RESULT_WGSL = /* wgsl */ `
fn getUnresolvedSplatOverlap() -> f32 {
  var missingWord = 0x7fc00000u;
  return bitcast<f32>(missingWord);
}

fn isSplatOverlapUnresolved(coefficient: f32) -> bool {
  return (bitcast<u32>(coefficient) & 0x7f800000u) == 0x7f800000u;
}
`;

/**
 * Unweighted overlap of two valid scene rows. Include SPLAT_COVARIANCE_WGSL once before this
 * block. Build or cache each row's axes with getSplatOverlapAxes and pass its original quaternion
 * to getSplatBhattacharyyaCoefficient for the exact coincidence test. A NaN means the scaled
 * determinant was too small to resolve. The rounded center difference must preserve the
 * displacement along thin axes to the precision needed by the caller's overlap cutoff.
 *
 * @internal
 */
export const SPLAT_OVERLAP_COEFFICIENT_WGSL = /* wgsl */ `
${SPLAT_OVERLAP_RESULT_WGSL}

fn getSplatOverlapAxes(scale: vec3f, rotation: vec4f) -> mat3x3f {
  // Keep an isotropic Gaussian independent of its input rotation, including in rounded arithmetic.
  if (all(scale == scale.xxx)) {
    return mat3x3f(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));
  }
  return getSplatRotationMatrix(rotation);
}

fn getSplatOverlapRelativeComponent(first: vec4f, second: vec4f) -> splatRotation_FrameDyadic {
  return splatRotation_sumFrameTerms(
    splatRotation_getFrameProduct(first.x, second.x),
    splatRotation_getFrameProduct(first.y, second.y),
    splatRotation_getFrameProduct(first.z, second.z),
    splatRotation_getFrameProduct(first.w, second.w),
    splatRotation_FRAME_DYADIC_ZERO
  );
}

fn isSplatOverlapRelativeExact(rotation: vec4f) -> bool {
  let words = bitcast<vec4u>(rotation) & vec4u(0x7fffffffu);
  let exponents = max(words >> vec4u(23u), vec4u(1u));
  let largest = max(max(exponents.x, exponents.y), max(exponents.z, exponents.w));
  let live = select(exponents, vec4u(largest), words == vec4u(0u));
  let smallest = min(min(live.x, live.y), min(live.z, live.w));
  // Two spans of 32 biased exponents, 48 product bits and two sum bits fit in the
  // shared 121-bit dyadic alignment window, including nonzero subnormal significands.
  return largest - smallest <= 32u;
}

const SPLAT_OVERLAP_QUATERNION_AXIS_PERMUTATIONS = array<vec4u, 3>(
  vec4u(1u, 0u, 3u, 2u), vec4u(2u, 3u, 0u, 1u), vec4u(3u, 2u, 1u, 0u)
);
const SPLAT_OVERLAP_LEFT_AXIS_SIGNS = array<u32, 3>(5u, 9u, 3u);
const SPLAT_OVERLAP_RIGHT_AXIS_SIGNS = array<u32, 3>(9u, 3u, 5u);

fn hasSameSplatOverlapAxis(
  relative: array<splatRotation_FrameDyadic, 4>, firstAxis: u32, secondAxis: u32
) -> bool {
  // With relative = conj(first) * second, the world axes agree up to sign exactly when
  // e_first * relative = +/- relative * e_second. Pure coordinate quaternion products
  // only permute and sign-flip the relative quaternion's four components.
  let left = SPLAT_OVERLAP_QUATERNION_AXIS_PERMUTATIONS[firstAxis];
  let right = SPLAT_OVERLAP_QUATERNION_AXIS_PERMUTATIONS[secondAxis];
  let signs = SPLAT_OVERLAP_LEFT_AXIS_SIGNS[firstAxis] ^ SPLAT_OVERLAP_RIGHT_AXIS_SIGNS[secondAxis];
  var matches = true;
  var matchesNegated = true;
  for (var lane = 0u; lane < 4u; lane++) {
    let first = relative[left[lane]];
    let second = relative[right[lane]];
    if (any(first.words != second.words) || first.exponent != second.exponent) { return false; }
    if (first.words.x != 0u) {
      let difference = first.negative ^ second.negative ^ ((signs >> lane) & 1u);
      matches = matches && difference == 0u;
      matchesNegated = matchesNegated && difference != 0u;
    }
  }
  return matches || matchesNegated;
}

fn countSplatOverlapMatchingScales(matches: vec3<bool>) -> u32 {
  return u32(matches.x) + u32(matches.y) + u32(matches.z);
}

fn hasSameSplatOverlapCovariance(
  firstScale: vec3f, firstRotation: vec4f, secondScale: vec3f, secondRotation: vec4f
) -> bool {
  if (all(firstScale == firstScale.xxx)) { return all(secondScale == firstScale.xxx); }
  let firstWords = bitcast<vec4u>(firstRotation);
  let secondWords = bitcast<vec4u>(secondRotation);
  let difference = firstWords ^ secondWords;
  let activeSigns = select(vec4u(0u), vec4u(0x80000000u),
    (firstWords & vec4u(0x7fffffffu)) != vec4u(0u));
  let signs = difference & activeSigns;
  let sameRotation = all((difference & vec4u(0x7fffffffu)) == vec4u(0u)) &&
    (all(signs == vec4u(0u)) || all(signs == activeSigns));
  if (sameRotation) { return all(firstScale == secondScale); }
  if (!isSplatOverlapRelativeExact(firstRotation) || !isSplatOverlapRelativeExact(secondRotation)) {
    return false;
  }
  let relative = array<splatRotation_FrameDyadic, 4>(
    getSplatOverlapRelativeComponent(firstRotation, secondRotation),
    getSplatOverlapRelativeComponent(firstRotation,
      bitcast<vec4f>(secondWords.yxwz ^ vec4u(0u, 0x80000000u, 0x80000000u, 0u))),
    getSplatOverlapRelativeComponent(firstRotation,
      bitcast<vec4f>(secondWords.zwxy ^ vec4u(0u, 0u, 0x80000000u, 0x80000000u))),
    getSplatOverlapRelativeComponent(firstRotation,
      bitcast<vec4f>(secondWords.wzyx ^ vec4u(0u, 0x80000000u, 0u, 0x80000000u)))
  );
  for (var axis = 0u; axis < 3u; axis++) {
    let axisScale = vec3f(firstScale[axis]);
    let firstMultiplicity = countSplatOverlapMatchingScales(firstScale == axisScale);
    let secondMatches = secondScale == axisScale;
    if (firstMultiplicity != countSplatOverlapMatchingScales(secondMatches)) { return false; }
    // Repeated eigenvalues only need the complement axis to agree.
    if (firstMultiplicity == 1u) {
      let secondAxis = select(select(2u, 1u, secondMatches.y), 0u, secondMatches.x);
      if (!hasSameSplatOverlapAxis(relative, axis, secondAxis)) { return false; }
    }
  }
  return true;
}

fn getSplatOverlapComplementProducts(values: vec3f) -> vec3f {
  return values.yzx * values.zxy;
}

fn getSplatBhattacharyyaCoefficient(
  difference: vec3f, firstScale: vec3f, firstRotation: vec4f, firstAxes: mat3x3f,
  secondScale: vec3f, secondRotation: vec4f, secondAxes: mat3x3f
) -> f32 {
  if (all(difference == vec3f(0.0)) &&
      hasSameSplatOverlapCovariance(firstScale, firstRotation, secondScale, secondRotation)) { return 1.0; }
  let extent = max(firstScale, secondScale);
  let largest = max(extent.x, max(extent.y, extent.z));
  if (largest < 0x1p-126f || !isSplatFinite(difference.x) ||
      !isSplatFinite(difference.y) || !isSplatFinite(difference.z)) { return 0.0; }
  // Scale both covariance factors and their displacement by the same power of two.
  let shift = -frexp(largest).exp;
  let first = ldexp(firstScale, vec3i(shift));
  let second = ldexp(secondScale, vec3i(shift));
  let displacement = ldexp(difference, vec3i(shift));
  // With largest scaled axis <= 1, this separation rounds the coefficient to zero.
  if (!isSplatFinite(displacement.x) || !isSplatFinite(displacement.y) ||
      !isSplatFinite(displacement.z) || any(abs(displacement) >= vec3f(64.0))) {
    return 0.0;
  }
  let firstVariance = first * first;
  let secondVariance = second * second;
  let firstComplements = getSplatOverlapComplementProducts(firstVariance);
  let secondComplements = getSplatOverlapComplementProducts(secondVariance);
  let firstVolume = first.x * first.y * first.z;
  let secondVolume = second.x * second.y * second.z;
  let firstSeparation = transpose(firstAxes) * displacement;
  let secondSeparation = transpose(secondAxes) * displacement;

  // Cauchy–Binet: the determinant of the sum covariance is a positive sum of squared
  // three-column minors of [firstAxes * diag(first), secondAxes * diag(second)].
  // Orthogonality reduces a minor with two axes from the same Gaussian to an axis dot product.
  var determinant = firstVolume * firstVolume + secondVolume * secondVolume;
  // The adjugate quadratic uses the squared two-column minors projected onto the displacement.
  var numerator = dot(firstComplements, firstSeparation * firstSeparation)
                + dot(secondComplements, secondSeparation * secondSeparation);
  for (var firstAxis = 0u; firstAxis < 3u; firstAxis++) {
    let direction = firstAxes[firstAxis];
    let aligned = transpose(secondAxes) * direction;
    determinant += dot(aligned * aligned,
      firstComplements[firstAxis] * secondVariance + firstVariance[firstAxis] * secondComplements);
    for (var secondAxis = 0u; secondAxis < 3u; secondAxis++) {
      let otherDirection = secondAxes[secondAxis];
      if (all(direction == otherDirection) || all(direction == -otherDirection)) { continue; }
      let projectedArea = dot(displacement, cross(direction, otherDirection));
      numerator += firstVariance[firstAxis] * secondVariance[secondAxis] *
        projectedArea * projectedArea;
    }
  }
  // Guard divisors and skip exponentials that are already zero in float32. The mean
  // covariance has half the sum's variance and one eighth of its determinant.
  if (determinant < 0x1p-126f) { return getUnresolvedSplatOverlap(); }
  if (numerator >= 512.0 * determinant) { return 0.0; }
  let shape = sqrt(8.0) * (sqrt(firstVolume) * sqrt(secondVolume)) / sqrt(determinant);
  return min(1.0, shape * exp(-0.25 * (numerator / determinant)));
}
`;
