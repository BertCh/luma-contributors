// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_FRAME_DYADIC_WGSL} from './splat-frame-dyadic-wgsl';

// Frame and profile also interpolate the original dyadic declarations for their own geometry
// decisions. Reuse the same arithmetic under private shader names so both blocks can coexist.
const SPLAT_ROTATION_DYADIC_NAMES = Array.from(
  SPLAT_FRAME_DYADIC_WGSL.matchAll(/^(?:fn|struct|const) (\w+)/gm),
  match => match[1]
);
const SPLAT_ROTATION_DYADIC_WGSL = SPLAT_FRAME_DYADIC_WGSL.replace(
  new RegExp(`\\b(?:${SPLAT_ROTATION_DYADIC_NAMES.join('|')})\\b`, 'g'),
  name => `splatRotation_${name}`
);

/**
 * Quaternion and covariance helpers shared by every splat kernel, and their host twins.
 *
 * Conventions (see `GPUSplatScene`): quaternions are `[w, x, y, z]` in a `vec4f` as
 * `(w, x, y, z)`, normalized here; scales are linear one-sigma lengths; the covariance is
 * `R diag(scale)^2 R^T`. WGSL matrices are column-major: `matrix[column][row]`.
 *
 * - `getSplatRotationMatrix(rotation)`: rotation matrix of the normalized quaternion; its columns
 *   are the local axes in the scene frame. A zero or nonfinite quaternion gives the identity, and
 *   `isSplatRowValid` reports such a row. Near-zero diagonals are recovered from the original
 *   quaternion words before rounding, so equal sums of squares give an exact zero.
 * - `getSplatCovariance(scale, rotation)`: `R diag(scale^2) R^T`.
 * - `getSplatInverseCovariance(scale, rotation)`: `R diag(1 / scale^2) R^T`.
 *   Both covariance helpers use a NaN matrix when a diagonal variance overflows float32;
 *   underflow can round a variance to zero. The inverse also uses NaN for non-positive scales.
 * - `getSplatShortestAxis(scale, rotation)`: for positive scales, the unit local axis with the
 *   smallest scale (ties take the lowest axis index). The surface normal sign is arbitrary.
 * - `isSplatRowValid(position, scale, rotation, opacity)`: the row validity rule.
 *
 * @internal
 */
export const SPLAT_COVARIANCE_WGSL = /* wgsl */ `
${SPLAT_ROTATION_DYADIC_WGSL}

fn isSplatFinite(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}
fn getSplatUnitQuaternion(rotation: vec4f) -> vec4f {
  let words = bitcast<vec4u>(rotation);
  let magnitudes = words & vec4u(0x7fffffffu);
  let largest = max(max(magnitudes.x, magnitudes.y), max(magnitudes.z, magnitudes.w));
  if (largest == 0u || largest >= 0x7f800000u) { return vec4f(1.0, 0.0, 0.0, 0.0); }
  // Preserve the original normalization when all nonzero inputs and the reciprocal are normal.
  let normalFloor = vec4u(0x00800000u);
  if (largest <= 0x7e800000u &&
      all(select(magnitudes, normalFloor, magnitudes == vec4u(0u)) >= normalFloor)) {
    let scaled = rotation * (1.0 / bitcast<f32>(largest));
    return scaled * inverseSqrt(dot(scaled, scaled));
  }
  return getSplatExponentNormalizedVector(rotation);
}
fn getSplatUnitVector(vector: vec3f) -> vec3f {
  // Directions and normals retain the original power-of-two scaling before normalization.
  return getSplatExponentNormalizedVector(vec4f(vector, 0.0)).xyz;
}
fn getSplatExponentNormalizedVector(vector: vec4f) -> vec4f {
  let words = bitcast<vec4u>(vector);
  let magnitudes = words & vec4u(0x7fffffffu);
  let largest = max(max(magnitudes.x, magnitudes.y), max(magnitudes.z, magnitudes.w));
  if (largest == 0u || largest >= 0x7f800000u) { return vec4f(1.0, 0.0, 0.0, 0.0); }
  // Decode the significands before floating-point arithmetic so subnormal inputs survive FTZ.
  // Shift by a shared exponent to keep even an all-subnormal squared norm positive and normal.
  let exponents = magnitudes >> vec4u(23u);
  let significands = (magnitudes & vec4u(0x007fffffu)) |
    select(vec4u(0u), vec4u(0x00800000u), exponents != vec4u(0u));
  let sharedExponent = i32(max(largest >> 23u, 1u));
  let shifts = vec4i(max(exponents, vec4u(1u))) - vec4i(sharedExponent + 23);
  let shifted = ldexp(vec4f(significands), shifts);
  let scaled = select(shifted, -shifted, (words & vec4u(0x80000000u)) != vec4u(0u));
  return scaled * inverseSqrt(dot(scaled, scaled));
}
fn negateSplatRotationTerm(term: splatRotation_FrameDyadic) -> splatRotation_FrameDyadic {
  return splatRotation_FrameDyadic(term.words, term.exponent, term.negative ^ 1u);
}
fn getSplatOriginalWordDiagonals(rotation: vec4f) -> vec3f {
  let scalar = splatRotation_getFrameProduct(rotation.x, rotation.x);
  let first = splatRotation_getFrameProduct(rotation.y, rotation.y);
  let second = splatRotation_getFrameProduct(rotation.z, rotation.z);
  let third = splatRotation_getFrameProduct(rotation.w, rotation.w);
  let zero = splatRotation_FRAME_DYADIC_ZERO;
  let norm = splatRotation_sumFrameTerms(scalar, first, second, third, zero);
  let numeratorX = splatRotation_sumFrameTerms(scalar, first, negateSplatRotationTerm(second), negateSplatRotationTerm(third), zero);
  let numeratorY = splatRotation_sumFrameTerms(scalar, second, negateSplatRotationTerm(first), negateSplatRotationTerm(third), zero);
  let numeratorZ = splatRotation_sumFrameTerms(scalar, third, negateSplatRotationTerm(first), negateSplatRotationTerm(second), zero);
  // A finite nonzero rotation always has a positive normalized squared norm here.
  let denominator = splatRotation_getFrameDyadicFraction(norm);
  return vec3f(splatRotation_getFrameAlignedFraction(numeratorX, norm.exponent),
    splatRotation_getFrameAlignedFraction(numeratorY, norm.exponent),
    splatRotation_getFrameAlignedFraction(numeratorZ, norm.exponent)) / denominator;
}
fn getSplatRotationFromUnitQuaternion(unit: vec4f) -> mat3x3f {
  let w = unit.x;
  let x = unit.y;
  let y = unit.z;
  let z = unit.w;
  return mat3x3f(
    vec3f(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
    vec3f(2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
    vec3f(2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y))
  );
}
fn correctSplatRotationDiagonal(rotation: vec4f, original: mat3x3f) -> mat3x3f {
  // Recover small diagonal numerators from the input words before normalization can
  // destroy cancellation between unequal pairs of squares. Invalid rotations have the
  // identity diagonal and stay on the fast path.
  let diagonal = vec3f(original[0].x, original[1].y, original[2].z);
  let cancellation: vec3<bool> = abs(diagonal) <= vec3f(0x1p-12f);
  if (!any(cancellation)) { return original; }
  let corrected = select(diagonal, getSplatOriginalWordDiagonals(rotation), cancellation);
  return mat3x3f(
    vec3f(corrected.x, original[0].yz),
    vec3f(original[1].x, corrected.y, original[1].z),
    vec3f(original[2].xy, corrected.z)
  );
}
fn getSplatRotationMatrix(rotation: vec4f) -> mat3x3f {
  let original = getSplatRotationFromUnitQuaternion(getSplatUnitQuaternion(rotation));
  return correctSplatRotationDiagonal(rotation, original);
}
fn getSplatNonfiniteMatrix() -> mat3x3f {
  // WGSL rejects NaN constants. Construct a quiet NaN from a runtime bit pattern.
  var missingWord = 0x7fc00000u;
  let missing = vec3f(bitcast<f32>(missingWord));
  return mat3x3f(missing, missing, missing);
}
fn getSplatScaledCovariance(diagonal: vec3f, rotation: vec4f) -> mat3x3f {
  if (!isSplatFinite(diagonal.x) || !isSplatFinite(diagonal.y) || !isSplatFinite(diagonal.z)) {
    return getSplatNonfiniteMatrix();
  }
  let axes = getSplatRotationMatrix(rotation);
  let scaled = mat3x3f(axes[0] * diagonal.x, axes[1] * diagonal.y, axes[2] * diagonal.z);
  return scaled * transpose(axes);
}
fn getSplatCovariance(scale: vec3f, rotation: vec4f) -> mat3x3f {
  // Absolute float32 encodings at or above 2^64 would overflow upon squaring.
  let magnitudes = bitcast<vec3u>(scale) & vec3u(0x7fffffffu);
  if (any(magnitudes >= vec3u(0x5f800000u))) { return getSplatNonfiniteMatrix(); }
  return getSplatScaledCovariance(scale * scale, rotation);
}
fn getSplatInverseCovariance(scale: vec3f, rotation: vec4f) -> mat3x3f {
  // At scale <= 2^-64 the reciprocal variance cannot fit in float32.
  if (!all(scale > vec3f(0x1p-64f)) ||
      !isSplatFinite(scale.x) || !isSplatFinite(scale.y) || !isSplatFinite(scale.z)) {
    return getSplatNonfiniteMatrix();
  }
  // Invert first: squaring a large scale can overflow even if its reciprocal variance fits.
  let inverseScale = vec3f(1.0) / scale;
  return getSplatScaledCovariance(inverseScale * inverseScale, rotation);
}
fn getSplatShortestAxis(scale: vec3f, rotation: vec4f) -> vec3f {
  let axes = getSplatRotationMatrix(rotation);
  // Positive float encodings sort as unsigned integers, including distinct subnormals.
  let words = bitcast<vec3u>(scale);
  if (words.x <= words.y && words.x <= words.z) { return axes[0]; }
  if (words.y <= words.z) { return axes[1]; }
  return axes[2];
}
fn isSplatRowValid(position: vec3f, scale: vec3f, rotation: vec4f, opacity: f32) -> bool {
  let scaleWords = bitcast<vec3u>(scale);
  let rotationMagnitudes = bitcast<vec4u>(rotation) & vec4u(0x7fffffffu);
  let opacityWord = bitcast<u32>(opacity);
  return isSplatFinite(position.x) && isSplatFinite(position.y) && isSplatFinite(position.z)
    && all(scaleWords > vec3u(0u)) && all(scaleWords < vec3u(0x7f800000u))
    && all(rotationMagnitudes < vec4u(0x7f800000u)) && any(rotationMagnitudes != vec4u(0u))
    && (opacityWord <= 0x3f800000u || opacityWord == 0x80000000u);
}
`;

type Vector3 = readonly [number, number, number];
type Quaternion = readonly [number, number, number, number];

function getOriginalWordDiagonals(rotation: Quaternion): number[] {
  const encoding = new DataView(new ArrayBuffer(8));
  const terms = rotation.map(component => {
    encoding.setFloat64(0, Math.abs(component));
    const bits = encoding.getBigUint64(0);
    const exponent = Number(bits >> 52n);
    const significand = (bits & 0x000fffffffffffffn) | (exponent ? 1n << 52n : 0n);
    return {square: significand * significand, exponent: 2 * Math.max(1, exponent)};
  });
  const commonExponent = Math.min(...terms.map(term => term.exponent));
  const [scalar, first, second, third] = terms.map(
    term => term.square << BigInt(term.exponent - commonExponent)
  );
  const norm = scalar + first + second + third;
  // Float32 input squares fit in Number's exponent range after alignment. For wider host
  // inputs, shift both sides just enough to keep the conversion finite.
  const shift = BigInt(Math.max(0, norm.toString(2).length - 1023));
  const denominator = Number(norm >> shift);
  return [
    scalar + first - second - third,
    scalar + second - first - third,
    scalar + third - first - second
  ].map(numerator => {
    const magnitude = numerator < 0n ? -numerator : numerator;
    const ratio = Number(magnitude >> shift) / denominator;
    return numerator < 0n ? -ratio : ratio;
  });
}

/**
 * Host twin of `getSplatRotationMatrix`: the row-major 3x3 rotation matrix of a `[w, x, y, z]`
 * quaternion, using original component words for cancellation-sensitive diagonals in float64.
 * A zero or nonfinite quaternion gives the identity.
 */
export function getSplatRotationMatrixValues(rotation: Quaternion): number[] {
  const largest = Math.max(...rotation.map(component => Math.abs(component)));
  let [w, x, y, z] = [1, 0, 0, 0];
  if (largest > 0 && Number.isFinite(largest)) {
    const scaled = rotation.map(component => component / largest) as [
      number,
      number,
      number,
      number
    ];
    const length = Math.hypot(...scaled);
    [w, x, y, z] = scaled.map(component => component / length) as [number, number, number, number];
  }
  const diagonal = [1 - 2 * (y * y + z * z), 1 - 2 * (x * x + z * z), 1 - 2 * (x * x + y * y)];
  const cancellation = diagonal.map(value => Math.abs(value) <= 2 ** -12);
  if (cancellation.some(Boolean)) {
    const corrected = getOriginalWordDiagonals(rotation);
    for (let axis = 0; axis < 3; axis++) {
      if (cancellation[axis]) diagonal[axis] = corrected[axis];
    }
  }
  const [diagonalX, diagonalY, diagonalZ] = diagonal;
  return [
    diagonalX,
    2 * (x * y - w * z),
    2 * (x * z + w * y),
    2 * (x * y + w * z),
    diagonalY,
    2 * (y * z - w * x),
    2 * (x * z - w * y),
    2 * (y * z + w * x),
    diagonalZ
  ];
}

/**
 * Host twin of `getSplatCovariance`: the row-major 3x3 covariance `R diag(scale)^2 R^T` of one
 * splat, in float64.
 */
export function getSplatCovarianceValues(scale: Vector3, rotation: Quaternion): number[] {
  const axes = getSplatRotationMatrixValues(rotation);
  const covariance = new Array<number>(9).fill(0);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      let sum = 0;
      for (let axis = 0; axis < 3; axis++) {
        const variance = (scale[axis] as number) ** 2;
        sum += (axes[row * 3 + axis] as number) * variance * (axes[column * 3 + axis] as number);
      }
      covariance[row * 3 + column] = sum;
    }
  }
  return covariance;
}

/**
 * Host twin of `isSplatRowValid`: whether one splat row is finite, has positive scales, a nonzero
 * quaternion and an opacity in `[0, 1]`.
 */
export function isSplatRowValid(
  position: Vector3,
  scale: Vector3,
  rotation: Quaternion,
  opacity: number
): boolean {
  const values = [...position, ...scale, ...rotation, opacity];
  return (
    values.every(value => Number.isFinite(Math.fround(value))) &&
    scale.every(component => Math.fround(component) > 0) &&
    rotation.some(component => Math.fround(component) !== 0) &&
    Math.fround(opacity) >= 0 &&
    Math.fround(opacity) <= 1
  );
}
