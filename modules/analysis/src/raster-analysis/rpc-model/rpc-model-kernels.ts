// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  RPC00B_COEFFICIENT_COUNT,
  RPC00B_NUMERATOR_RESIDUAL_INDEX,
  RPC00B_TERM_EXPONENTS,
  RPC00B_TOLERANCE_INDEX
} from './rpc-model-parameters';

const FLOAT32_UNIT_ROUNDOFF = 2 ** -24;

const powerExpressions = [
  ['1.0', 'longitude', 'longitudeSquared', '(longitudeSquared * longitude)'],
  ['1.0', 'latitude', 'latitudeSquared', '(latitudeSquared * latitude)'],
  ['1.0', 'height', 'heightSquared', '(heightSquared * height)']
];
const monomials = RPC00B_TERM_EXPONENTS.map(powers => {
  const factors = powers.flatMap((power, axis) =>
    power > 0 ? [powerExpressions[axis][power]] : []
  );
  return factors.join(' * ') || '1.0';
}).join(',\n    ');

/**
 * Declare evaluateRPC00BLocal(vec3f) -> RPC00BLocalResult in a consuming kernel.
 * Supply readRPC00BParameter(word: u32) -> f32 for the packed camera, plus the shared WGSL
 * isFiniteValue(f32) and getNaN() functions. Pass normalized longitude, latitude and height.
 * The result contains lineSample in the packed pixel convention and uint32 validity.
 */
export const RPC00B_LOCAL_WGSL = /* wgsl */ `
struct RPC00BLocalResult {
  lineSample: vec2f,
  validity: u32,
}

fn evaluateRPC00BLocal(normalizedGround: vec3f) -> RPC00BLocalResult {
  let longitude = normalizedGround.x;
  let latitude = normalizedGround.y;
  let height = normalizedGround.z;
  let invalid = RPC00BLocalResult(vec2f(getNaN()), 0u);
  let tolerance = readRPC00BParameter(${RPC00B_TOLERANCE_INDEX}u);
  if (!isFiniteValue(longitude) || !isFiniteValue(latitude) || !isFiniteValue(height) ||
      !isFiniteValue(tolerance) || tolerance < 0.0 || tolerance >= 1.0) {
    return invalid;
  }
  let longitudeSquared = longitude * longitude;
  let latitudeSquared = latitude * latitude;
  let heightSquared = height * height;
  let terms = array<f32, ${RPC00B_COEFFICIENT_COUNT}>(
    ${monomials}
  );
  var roundedNumerator = vec2f(0.0);
  var numeratorResidual = vec2f(0.0);
  var denominator = vec2f(0.0);
  var denominatorMagnitude = vec2f(0.0);
  var denominatorTermCount = vec2f(0.0);
  for (var termIndex = 0u; termIndex < ${RPC00B_COEFFICIENT_COUNT}u; termIndex++) {
    let term = terms[termIndex];
    let numeratorCoefficients = vec2f(
      readRPC00BParameter(termIndex),
      readRPC00BParameter(${2 * RPC00B_COEFFICIENT_COUNT}u + termIndex)
    );
    let numeratorResidualCoefficients = vec2f(
      readRPC00BParameter(${RPC00B_NUMERATOR_RESIDUAL_INDEX}u + termIndex),
      readRPC00BParameter(${RPC00B_NUMERATOR_RESIDUAL_INDEX + RPC00B_COEFFICIENT_COUNT}u + termIndex)
    );
    let denominatorCoefficients = vec2f(
      readRPC00BParameter(${RPC00B_COEFFICIENT_COUNT}u + termIndex),
      readRPC00BParameter(${3 * RPC00B_COEFFICIENT_COUNT}u + termIndex)
    );
    let denominatorTerms = term * denominatorCoefficients;
    roundedNumerator += term * numeratorCoefficients;
    numeratorResidual += term * numeratorResidualCoefficients;
    denominator += denominatorTerms;
    denominatorMagnitude += abs(denominatorTerms);
    denominatorTermCount += select(vec2f(0.0), vec2f(1.0), denominatorTerms != vec2f(0.0));
  }
  // A finite tolerance in [0, 1) never has this exponent bit set, even for negative zero.
  // Use the runtime word to prevent fast math from regrouping the packed residuals with
  // the larger terms before the rounded polynomial has cancelled.
  let roundingMask = bitcast<u32>(tolerance) & 0x40000000u;
  let evaluatedNumerator = bitcast<vec2f>(bitcast<vec2u>(roundedNumerator) ^ vec2u(roundingMask));
  let numerator = evaluatedNumerator + numeratorResidual;
  // Allow one rounding per coefficient, up to two per cubic monomial, one per product
  // and n - 1 per nonzero-term sum. One extra unit covers the magnitude estimate.
  let roundoffTolerance = (denominatorTermCount + vec2f(4.0)) * ${FLOAT32_UNIT_ROUNDOFF};
  let minimumDenominator = max(vec2f(tolerance), roundoffTolerance) * denominatorMagnitude;
  if (!isFiniteValue(numerator.x) || !isFiniteValue(numerator.y) ||
      !isFiniteValue(denominatorMagnitude.x) || !isFiniteValue(denominatorMagnitude.y) ||
      any(abs(denominator) <= minimumDenominator)) {
    return invalid;
  }
  let lineSample = numerator / denominator;
  if (!isFiniteValue(lineSample.x) || !isFiniteValue(lineSample.y)) {
    return invalid;
  }
  return RPC00BLocalResult(lineSample, 1u);
}
`;
