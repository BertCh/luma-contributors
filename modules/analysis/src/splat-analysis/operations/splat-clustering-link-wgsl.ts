// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Classification bits shared by the shaders and the documented row output. @internal */
export const SPLAT_CLUSTERING_ROW_FLAGS = {
  invalid: 1,
  masked: 2,
  truncated: 4,
  incompleteNeighborhood: 8
} as const;

/** Packed geometry readers; vec3 values occupy three adjacent words. @internal */
export const SPLAT_CLUSTERING_GEOMETRY_WGSL = {
  position: /* wgsl */ `
fn readPosition(row: u32) -> vec3f {
  let base = positionsOffset + row * 3u;
  return vec3f(positions[base], positions[base + 1u], positions[base + 2u]);
}`,
  scale: /* wgsl */ `
fn readScale(row: u32) -> vec3f {
  let base = scalesOffset + row * 3u;
  return vec3f(scales[base], scales[base + 1u], scales[base + 2u]);
}`,
  rotation: /* wgsl */ `
fn readRotation(row: u32) -> vec4f {
  let base = rotationsOffset + row * 4u;
  return vec4f(rotations[base], rotations[base + 1u], rotations[base + 2u], rotations[base + 3u]);
}`
};

/** Float32 distance in a common power-of-two scale, without squaring raw scene lengths. @internal */
export const SPLAT_CLUSTERING_DISTANCE_WGSL = /* wgsl */ `
fn largestComponent(value: vec3f) -> f32 {
  return max(value.x, max(value.y, value.z));
}
fn isFiniteVector(value: vec3f) -> bool {
  return isSplatFinite(value.x) && isSplatFinite(value.y) && isSplatFinite(value.z);
}
fn getClusteringScaleShift(extent: f32) -> i32 {
  // Scale a normal binary32 maximum into [0.5, 1.0). Use the smallest normal exponent
  // for a zero or subnormal maximum.
  let biasedExponent = max(bitcast<u32>(extent) >> 23u, 1u);
  return 126 - i32(biasedExponent);
}
fn isWithinDistance(difference: vec3f, maximumDistance: f32) -> bool {
  if (!isFiniteVector(difference)) { return false; }
  let extent = largestComponent(abs(difference));
  if (extent > maximumDistance) { return false; }
  if (extent == 0.0) { return true; }
  let shift = getClusteringScaleShift(extent);
  return length(ldexp(difference, vec3i(shift))) <= ldexp(maximumDistance, shift);
}
`;

/** Refines ambiguous link cutoffs with the producer's integer-controlled double-single norm. @internal */
export const SPLAT_CLUSTERING_LINK_DISTANCE_WGSL = /* wgsl */ `
fn getClusteringSquaredCoordinateDifference(first: f32, second: f32, scale: vec2f) -> vec2f {
  let difference = mul_fp64(sub_fp64(vec2f(first, 0.0), vec2f(second, 0.0)), scale);
  return mul_fp64(difference, difference);
}

fn isWithinClusteringWideDistance(first: vec3f, second: vec3f, scale: vec2f, cutoff: vec2f) -> bool {
  let distance = sum_fp64(sum_fp64(
    getClusteringSquaredCoordinateDifference(first.x, second.x, scale),
    getClusteringSquaredCoordinateDifference(first.y, second.y, scale)),
    getClusteringSquaredCoordinateDifference(first.z, second.z, scale));
  let bound = mul_fp64(cutoff, cutoff);
  return distance.x < bound.x || (distance.x == bound.x && distance.y <= bound.y);
}

fn isWithinClusteringLinkDistance(first: vec3f, second: vec3f, maximumDistance: f32) -> bool {
  if (!isSplatFinite(maximumDistance) || maximumDistance < 0.0) { return false; }
  let difference = first - second;
  if (!isFiniteVector(difference)) { return false; }
  // An exact zero cutoff distinguishes different coordinate words even on devices that flush
  // subnormals. A sign bit on a zero coordinate does not change its value.
  if ((bitcast<u32>(maximumDistance) & 0x7fffffffu) == 0u) {
    let firstWords = bitcast<vec3u>(first);
    let secondWords = bitcast<vec3u>(second);
    let zero = vec3u(0u);
    let magnitude = vec3u(0x7fffffffu);
    return all(select(firstWords, zero, (firstWords & magnitude) == zero) ==
      select(secondWords, zero, (secondWords & magnitude) == zero));
  }
  let extent = max(largestComponent(abs(difference)), maximumDistance);
  let shift = getClusteringScaleShift(extent);
  let scaledDifference = ldexp(difference, vec3i(shift));
  let cutoff = ldexp(maximumDistance, shift);
  let distanceSquared = dot(scaledDifference, scaledDifference);
  let cutoffSquared = cutoff * cutoff;
  let distanceKey = bitcast<u32>(distanceSquared);
  let cutoffKey = bitcast<u32>(cutoffSquared);
  // Match the producer's conservative 64-key error interval for the rounded squared norms.
  if (min(distanceKey, cutoffKey) >= 0x00800000u &&
      max(distanceKey, cutoffKey) - min(distanceKey, cutoffKey) > 64u) {
    return distanceSquared < cutoffSquared;
  }
  // Keep the scale normal for the refinement even at the largest supported exponent.
  let scale = vec2f(ldexp(1.0, max(shift, -126)), 0.0);
  return isWithinClusteringWideDistance(
    first, second, scale, mul_fp64(vec2f(maximumDistance, 0.0), scale));
}

fn isWithinScaleAwareDistance(
  firstPosition: vec3f, secondPosition: vec3f, firstScale: vec3f, secondScale: vec3f, sigma: f32
) -> bool {
  let difference = firstPosition - secondPosition;
  if (!isFiniteVector(difference)) { return false; }
  let firstRadius = largestComponent(firstScale);
  let secondRadius = largestComponent(secondScale);
  let extent = max(largestComponent(abs(difference)), max(firstRadius, secondRadius));
  // This also keeps each scaled radius below 1, even when their sum in scene units overflows.
  let shift = getClusteringScaleShift(extent);
  let radius: f32 = ldexp(firstRadius, shift) + ldexp(secondRadius, shift);
  let distance = length(ldexp(difference, vec3i(shift)));
  let cutoff = radius * sigma;
  let distanceKey = bitcast<u32>(distance);
  let cutoffKey = bitcast<u32>(cutoff);
  // Keep the existing comparison when well separated, or when squaring a scaled length
  // could underflow the normal range. 64 keys cover the extra rounding of the radius sum
  // and sigma product as well as the scaled length.
  if (min(distanceKey, cutoffKey) < 0x20000000u ||
      max(distanceKey, cutoffKey) - min(distanceKey, cutoffKey) > 64u) {
    return distance <= cutoff;
  }
  let scale = vec2f(ldexp(1.0, max(shift, -126)), 0.0);
  let firstScaledRadius = mul_fp64(vec2f(firstRadius, 0.0), scale);
  let secondScaledRadius = mul_fp64(vec2f(secondRadius, 0.0), scale);
  let wideCutoff = mul_fp64(sum_fp64(firstScaledRadius, secondScaledRadius), vec2f(sigma, 0.0));
  return isWithinClusteringWideDistance(firstPosition, secondPosition, scale, wideCutoff);
}
`;
