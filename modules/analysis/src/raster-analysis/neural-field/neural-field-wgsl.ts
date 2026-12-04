// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RASTER_DATE_AXIS_WORDS_WGSL} from '../raster-time-series/raster-irregular-date-axis';
import {
  NEURAL_FIELD_LATITUDE_ROUNDING_TOLERANCE,
  NEURAL_FIELD_LONGITUDE_ROUNDING_TOLERANCE,
  NEURAL_FIELD_MAXIMUM_LONGITUDE,
  type GPURasterNeuralFieldCoordinateFrame
} from './neural-field-parameters';

/** Bindings are either a direct grid or compacted, cyclic minibatch indices. */
export function getNeuralFieldCoordinatesWGSL(
  width: number,
  fit: boolean,
  coordinateFrame: GPURasterNeuralFieldCoordinateFrame,
  temporal?: {cellCount: number; coordinateWidth: number}
): string {
  const coordinateWidth = temporal?.coordinateWidth ?? (coordinateFrame === 'unit-sphere' ? 3 : 2);
  const selectedCell =
    'eligible[eligibleOffset + ((iterations[iterationsOffset] * BATCH_SIZE + sampleIndex) % count)]';
  return `${
    fit
      ? `
  let count = eligibleCount[eligibleCountOffset];
  let activeCount = min(count, BATCH_SIZE);
  // Repeat a live coordinate for padding so the dense network's phase checks see only
  // coordinates already evaluated in this batch. Padding still has zero loss and adjoint.
  let sampleIndex = select(0u, index, index < activeCount);
  let ${temporal ? 'observationIndex' : 'cell'} = ${selectedCell};
  batchCells[batchCellsOffset + index] = ${temporal ? 'observationIndex' : 'cell'};${
    temporal ? `\n  let cell = observationIndex % ${temporal.cellCount}u;` : ''
  }`
      : 'let cell = index;'
  }${
    temporal
      ? `
  let frameIndex = ${fit ? `observationIndex / ${temporal.cellCount}u` : '0u'};
  coordinates[coordinatesOffset + ${coordinateWidth}u * index + ${coordinateWidth - 1}u] =
    normalizedTimes[normalizedTimesOffset + frameIndex];`
      : ''
  }
  let column = f32(cell % ${width}u);
  let row = f32(cell / ${width}u);${
    coordinateFrame === 'unit-sphere'
      ? getNeuralFieldSphereCoordinatesWGSL(coordinateWidth)
      : `
  coordinates[coordinatesOffset + ${coordinateWidth}u * index] = column * grid[gridOffset]
    + row * grid[gridOffset + 1u] + grid[gridOffset + 2u];
  coordinates[coordinatesOffset + ${coordinateWidth}u * index + 1u] = column * grid[gridOffset + 3u]
    + row * grid[gridOffset + 4u] + grid[gridOffset + 5u];`
  }`;
}

/** Send a finite placeholder downstream and propagate invalidity through an integer flag. */
export const NEURAL_FIELD_SPHERE_COORDINATE_DECLARATIONS = /* wgsl */ `
fn writeInvalidSphereCoordinate(coordinateOffset: u32) {
  atomicStore(&coordinateInvalid[coordinateInvalidOffset], 1u);
  coordinates[coordinateOffset] = 0.0;
  coordinates[coordinateOffset + 1u] = 0.0;
  coordinates[coordinateOffset + 2u] = 0.0;
}
`;

function getNeuralFieldSphereCoordinatesWGSL(coordinateWidth: number): string {
  return /* wgsl */ `
  let coordinateOffset = coordinatesOffset + ${coordinateWidth}u * index;
  let longitudeWords = vec3u(grid[gridOffset], grid[gridOffset + 1u], grid[gridOffset + 2u]);
  let latitudeWords = vec3u(grid[gridOffset + 3u], grid[gridOffset + 4u], grid[gridOffset + 5u]);
  const MAXIMUM_FINITE_BITS: u32 = 0x7f7fffffu;
  // 2^100 leaves room for both products by indices below 2^20 and their sum with the origin.
  // A zero-index term can have any finite coefficient because its product is zero.
  const MAXIMUM_ACTIVE_COEFFICIENT_BITS: u32 = 0x71800000u;
  let activeTerms = vec3<bool>(column != 0.0, row != 0.0, true);
  let coefficientLimits = select(
    vec3u(MAXIMUM_FINITE_BITS), vec3u(MAXIMUM_ACTIVE_COEFFICIENT_BITS), activeTerms
  );
  const MAGNITUDE_MASK: vec3u = vec3u(0x7fffffffu);
  if (any((longitudeWords & MAGNITUDE_MASK) > coefficientLimits) ||
      any((latitudeWords & MAGNITUDE_MASK) > coefficientLimits)) {
    writeInvalidSphereCoordinate(coordinateOffset);
    return;
  }
  let longitudeAffine = bitcast<vec3f>(select(vec3u(0u), longitudeWords, activeTerms));
  let latitudeAffine = bitcast<vec3f>(select(vec3u(0u), latitudeWords, activeTerms));
  let longitude = column * longitudeAffine.x + row * longitudeAffine.y + longitudeAffine.z;
  let latitude = column * latitudeAffine.x + row * latitudeAffine.y + latitudeAffine.z;
  const LATITUDE_TOLERANCE: f32 = ${NEURAL_FIELD_LATITUDE_ROUNDING_TOLERANCE};
  const LONGITUDE_LIMIT: f32 = ${NEURAL_FIELD_MAXIMUM_LONGITUDE + NEURAL_FIELD_LONGITUDE_ROUNDING_TOLERANCE};
  if (abs(longitude) > LONGITUDE_LIMIT || abs(latitude) > 90.0 + LATITUDE_TOLERANCE) {
    writeInvalidSphereCoordinate(coordinateOffset);
    return;
  }
  if (abs(latitude) >= 90.0) {
    coordinates[coordinateOffset] = 0.0;
    coordinates[coordinateOffset + 1u] = 0.0;
    coordinates[coordinateOffset + 2u] = sign(latitude);
    return;
  }
  // Reduce longitude before converting to radians. The quadrant formulas keep trig arguments
  // within [-pi/2, pi/2] and give the same coordinates at both spellings of the seam.
  let remainder = longitude % 360.0;
  let wrappedLongitude = remainder - select(0.0, 360.0, remainder >= 180.0)
    + select(0.0, 360.0, remainder < -180.0);
  let absoluteLongitude = abs(wrappedLongitude);
  let acuteLongitude = min(absoluteLongitude, 180.0 - absoluteLongitude);
  const RADIANS_PER_DEGREE: f32 = 0.017453292519943295;
  let colatitude = (90.0 - abs(latitude)) * RADIANS_PER_DEGREE;
  // Near a pole, sin(t) = t within t^3/6. For t <= 2^-12 this is below 2.5e-12,
  // so even small nonzero components are resolved without relying on sin's absolute error bound.
  var radial = colatitude;
  if (colatitude > 0.000244140625) {
    radial = sin(colatitude);
  }
  let cosineLongitude = select(1.0, -1.0, absoluteLongitude > 90.0)
    * sin((90.0 - acuteLongitude) * RADIANS_PER_DEGREE);
  let sineLongitude = sign(wrappedLongitude) * sin(acuteLongitude * RADIANS_PER_DEGREE);
  coordinates[coordinateOffset] = radial * cosineLongitude;
  coordinates[coordinateOffset + 1u] = radial * sineLongitude;
  coordinates[coordinateOffset + 2u] = sin(latitude * RADIANS_PER_DEGREE);`;
}

export const NEURAL_FIELD_TIME_DECLARATIONS = RASTER_DATE_AXIS_WORDS_WGSL;

/** One invocation per acquisition in fit, or one invocation for the decode query. */
export function getNeuralFieldNormalizeTimeWGSL(frameCount?: number): string {
  const range =
    frameCount === undefined
      ? /* wgsl */ `
  let origin = vec2u(normalization[normalizationOffset], normalization[normalizationOffset + 1u]);
  let endpoint = vec2u(normalization[normalizationOffset + 2u], normalization[normalizationOffset + 3u]);`
      : /* wgsl */ `
  let origin = rasterAxisWords(0u);
  let endpoint = rasterAxisWords(${frameCount - 1}u);
  // One invocation persists the range. Every invocation reads the source times directly.
  if (index == 0u) {
    normalization[normalizationOffset] = origin.x;
    normalization[normalizationOffset + 1u] = origin.y;
    normalization[normalizationOffset + 2u] = endpoint.x;
    normalization[normalizationOffset + 3u] = endpoint.y;
  }`;
  const orderCheck =
    frameCount === undefined
      ? ''
      : /* wgsl */ `
  if (index > 0u) {
    if (timeWordsCompare(instant, rasterAxisWords(index - 1u)) <= 0i) {
      atomicStore(&coordinateInvalid[coordinateInvalidOffset], 1u);
      return;
    }
  }`;
  return /* wgsl */ `${range}
  let instant = rasterAxisWords(index);
  let outputWord = normalizedTimesOffset + index;
  normalizedTimes[outputWord] = 0.0;
  if (timeWordsCompare(endpoint, origin) <= 0i) {
    atomicStore(&coordinateInvalid[coordinateInvalidOffset], 1u);
    return;
  }${orderCheck}
  if (timeWordsCompare(instant, origin) == 0i) { return; }
  if (timeWordsCompare(instant, endpoint) == 0i) {
    normalizedTimes[outputWord] = 1.0;
    return;
  }
  normalizedTimes[outputWord] = timeWordsDifferenceToF32(instant, origin) /
    timeWordsDifferenceToF32(endpoint, origin);`;
}

export const NEURAL_FIELD_MASKED_RESIDUAL_WGSL = /* wgsl */ `
  let activeCount = min(eligibleCount[eligibleCountOffset], BATCH_SIZE);
  if (index >= activeCount * BAND_COUNT) {
    adjoints[adjointsOffset + index] = 0.0;
    magnitudes[magnitudesOffset + index] = 0u;
    return;
  }
  let residual = predictions[predictionsOffset + index] - targets[targetsOffset + index];
  if (!isFiniteValue(residual)) {
    atomicStore(&lossInvalid[lossInvalidOffset], 1u);
    magnitudes[magnitudesOffset + index] = 0u;
    adjoints[adjointsOffset + index] = 0.0;
    return;
  }
  magnitudes[magnitudesOffset + index] = bitcast<u32>(residual) & 0x7fffffffu;
  adjoints[adjointsOffset + index] = residual * (2.0 / f32(activeCount * BAND_COUNT));`;

// A residual with exponent at most -55 has an exact square below 2^-108. In units of
// 2^-298 (the square of the smallest positive float32), that fits in twelve 16-bit digits.
export const NEURAL_FIELD_EXACT_LOSS_DIGITS = 12;

export const NEURAL_FIELD_SUBNORMAL_LOSS_RANGE_WGSL = /* wgsl */ `
fn canHaveSubnormalLoss(largestExponent: i32) -> bool {
  // Below this interval every square is below half a subnormal ULP. Above it, even
  // the largest square alone divided by the maximum 65536 terms gives a normal mean.
  return largestExponent >= -75 && largestExponent <= -55;
}
`;

export const NEURAL_FIELD_ACCUMULATE_EXACT_LOSS_WGSL = /* wgsl */ `
fn accumulateExactLoss(bits: u32) {
  let exponentBits = bits >> 23u;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponentBits != 0u);
  let low = significand & 0xffffu;
  let high = significand >> 16u;
  let lowSquare = low * low;
  let middle = (lowSquare >> 16u) + 2u * low * high;
  let highSquare = high * high + (middle >> 16u);
  let digits = array<u32, 3>(lowSquare & 0xffffu, middle & 0xffffu, highSquare);
  // Normal float32 values have a significand in units of 2^(exponentBits - 150).
  // Their exact squares therefore start at bit 2 * (exponentBits - 1) in the sum.
  let shift = 2u * (max(exponentBits, 1u) - 1u);
  let firstDigit = exactLossOffset + shift / 16u;
  var carry = 0u;
  for (var digit = 0u; digit < 3u; digit++) {
    let shifted = (digits[digit] << (shift % 16u)) | carry;
    let value = shifted & 0xffffu;
    if (value != 0u) { atomicAdd(&exactLoss[firstDigit + digit], value); }
    carry = shifted >> 16u;
  }
  if (carry != 0u) { atomicAdd(&exactLoss[firstDigit + 3u], carry); }
}
`;

export const NEURAL_FIELD_ROUND_EXACT_LOSS_WGSL = /* wgsl */ `
fn roundExactLoss(count: u32) -> f32 {
  // At most 65536 terms contribute to each digit. Even with incoming carry,
  // 65536 * 65535 + 65535 fits in u32.
  var digits: array<u32, ${NEURAL_FIELD_EXACT_LOSS_DIGITS + 1}>;
  var carry = 0u;
  var sticky = false;
  for (var digit = 0u; digit < ${NEURAL_FIELD_EXACT_LOSS_DIGITS}u; digit++) {
    let sum = exactLoss[exactLossOffset + digit] + carry;
    digits[digit] = sum & 0xffffu;
    carry = sum >> 16u;
    if (digit < 9u) { sticky = sticky || digits[digit] != 0u; }
  }
  digits[${NEURAL_FIELD_EXACT_LOSS_DIGITS}u] = carry;
  // Divide the upper digits by count. Digit 9 starts at bit 144, five bits below
  // the float32 subnormal quantum (bit 149). The lower digits only affect ties.
  var quotient = 0u;
  var remainder = 0u;
  for (var end = ${NEURAL_FIELD_EXACT_LOSS_DIGITS + 1}u; end > 9u; end--) {
    let dividend = (remainder << 16u) | digits[end - 1u];
    quotient = (quotient << 16u) | (dividend / count);
    remainder = dividend % count;
  }
  let retained = quotient >> 5u;
  let roundBits = quotient & 31u;
  let roundUp = roundBits > 16u ||
    (roundBits == 16u && (sticky || remainder != 0u || (retained & 1u) != 0u));
  return bitcast<f32>(retained + u32(roundUp));
}
`;

export const NEURAL_FIELD_SCALED_LOSS_TERMS_WGSL = /* wgsl */ `
  let bits = magnitudes[magnitudesOffset + index];
  if (bits == 0u) {
    lossTerms[lossTermsOffset + index] = 0.0;
    return;
  }
  let residual = getAdamMagnitudeParts(bitcast<f32>(bits));
  let largest = getAdamMagnitudeParts(bitcast<f32>(maximum[maximumOffset]));
  if (canHaveSubnormalLoss(largest.exponent)) { accumulateExactLoss(bits); }
  let exponentDifference = residual.exponent - largest.exponent;
  // Such terms cannot affect the float32 sum, even if every other term is this small.
  if (exponentDifference < -64) {
    lossTerms[lossTermsOffset + index] = 0.0;
    return;
  }
  let scaled = ldexp(residual.significand, exponentDifference);
  lossTerms[lossTermsOffset + index] = scaled * scaled;`;

export function getNeuralFieldFourierWGSL(
  frequencyCount: number,
  maximumPhase: number,
  temporal = false
): string {
  const width = temporal ? 3 : 2;
  return `
  let row = index / ${frequencyCount}u;
  let frequency = index % ${frequencyCount}u;
  let horizontal = coordinates[coordinatesOffset + ${width}u * row];
  let vertical = coordinates[coordinatesOffset + ${width}u * row + 1u];
  let columnFrequency = frequencies[frequenciesOffset + ${width}u * frequency];
  let rowFrequency = frequencies[frequenciesOffset + ${width}u * frequency + 1u];${
    temporal
      ? `
  let time = coordinates[coordinatesOffset + 3u * row + 2u];
  let timeFrequency = frequencies[frequenciesOffset + 3u * frequency + 2u];`
      : ''
  }
  let cycles = horizontal * columnFrequency + vertical * rowFrequency${temporal ? ' + time * timeFrequency' : ''};
  const TWO_PI: f32 = 6.283185307179586;
  if (!isFiniteValue(cycles) || abs(cycles) > ${maximumPhase}.0 / TWO_PI) {
    features[featuresOffset + 2u * index] = getNaN();
    features[featuresOffset + 2u * index + 1u] = getNaN();
    return;
  }
  var fractionalCycles = cycles;
  if (abs(cycles) > 0.5) {
    // Keep the fractional bits of the float32 significand. This amounts to reducing modulo one
    // before radians, and prevents a compiler from distributing TWO_PI over the subtraction.
    let bits = bitcast<u32>(cycles);
    let exponentBits = (bits >> 23u) & 0xffu;
    let fractionalBitCount = 150u - exponentBits;
    let cycleUnit = 1u << fractionalBitCount;
    let significand = (bits & 0x007fffffu) | 0x00800000u;
    let remainder = significand & (cycleUnit - 1u);
    let centered = i32(remainder) - select(0, i32(cycleUnit), remainder > (cycleUnit >> 1u));
    let sign = select(1.0, -1.0, (bits & 0x80000000u) != 0u);
    fractionalCycles = sign * ldexp(f32(centered), -i32(fractionalBitCount));
  }
  // 32-bit pi rounds up. Keep arguments strictly within the trigonometric accuracy interval.
  const INNER_PI: f32 = 3.141592502593994;
  let phase = clamp(fractionalCycles * TWO_PI, -INNER_PI, INNER_PI);
  features[featuresOffset + 2u * index] = cos(phase);
  features[featuresOffset + 2u * index + 1u] = sin(phase);`;
}
