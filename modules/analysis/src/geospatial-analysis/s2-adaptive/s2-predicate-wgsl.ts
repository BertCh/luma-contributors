// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  S2_PREDICATE_ERROR_BAND,
  S2_PREDICATE_INVALID,
  S2_PREDICATE_UNCERTAIN,
  type AdaptiveS2PredicateKind
} from './s2-predicate-parameters';

export const S2_PREDICATE_BAND_WGSL = /* wgsl */ `
const S2_PREDICATE_ERROR_BAND: f32 = ${S2_PREDICATE_ERROR_BAND};
const S2_PREDICATE_UNCERTAIN: i32 = ${S2_PREDICATE_UNCERTAIN}i;
const S2_PREDICATE_INVALID: i32 = ${S2_PREDICATE_INVALID}i;

fn isS2Direction(words: vec3u) -> bool {
  // Test the original IEEE words, including subnormals and nonfinite encodings.
  let magnitude = words & vec3u(0x7fffffffu);
  return all(magnitude <= vec3u(0x3f800000u)) && any(magnitude != vec3u(0u));
}

fn getS2OrientationBand(first: vec3f, second: vec3f, third: vec3f) -> i32 {
  let determinant =
    (first.y * second.z - first.z * second.y) * third.x +
    (first.z * second.x - first.x * second.z) * third.y +
    (first.x * second.y - first.y * second.x) * third.z;
  if (abs(determinant) <= S2_PREDICATE_ERROR_BAND) {
    return S2_PREDICATE_UNCERTAIN;
  }
  return select(-1i, 1i, determinant > 0.0);
}
`;

export function getS2PredicateBandBody(predicate: AdaptiveS2PredicateKind): string {
  const directionNames =
    predicate === 'crossing'
      ? ['first', 'second', 'third', 'fourth']
      : ['first', 'second', 'third'];
  const loads = directionNames.map(
    name => `let ${name}Words = vec3u(
    ${name}[${name}Offset + word], ${name}[${name}Offset + word + 1u],
    ${name}[${name}Offset + word + 2u]);`
  );
  const invalid = directionNames.map(name => `!isS2Direction(${name}Words)`).join(' || ');
  const directions = directionNames.map(
    name => `let ${name}Direction = bitcast<vec3f>(${name}Words);`
  );
  return /* wgsl */ `
  let word = index * 3u;
  ${loads.join('\n  ')}
  if (${invalid}) {
    band[bandOffset + index] = S2_PREDICATE_INVALID;
    return;
  }
  ${directions.join('\n  ')}
  let firstSide = getS2OrientationBand(firstDirection, secondDirection, thirdDirection);
  ${
    predicate === 'orientation'
      ? 'band[bandOffset + index] = firstSide;'
      : `
  let secondSide = getS2OrientationBand(firstDirection, secondDirection, fourthDirection);
  let thirdSide = getS2OrientationBand(thirdDirection, fourthDirection, firstDirection);
  let fourthSide = getS2OrientationBand(thirdDirection, fourthDirection, secondDirection);
  // Both straddles must select the same antipode. Certified conflicts take precedence.
  let sides = vec4i(firstSide, -secondSide, -thirdSide, fourthSide);
  if (any(sides == vec4i(1i)) && any(sides == vec4i(-1i))) {
    band[bandOffset + index] = 0i;
    return;
  }
  band[bandOffset + index] = select(
    1i, S2_PREDICATE_UNCERTAIN, any(abs(sides) == vec4i(S2_PREDICATE_UNCERTAIN)));`
  }`;
}
