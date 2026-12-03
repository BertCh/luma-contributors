// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {GRID_HALF_UP_ROUNDING_WGSL} from '../geometry-edit/half-up-rounding';
import {
  CONTINUOUS_BOUNDARY_HAUSDORFF_WGSL,
  GEOMETRY_READ_BOUNDARY_WGSL
} from './geometry-quantization-hausdorff-wgsl';
import {
  GEOMETRY_QUANTIZATION_COORDINATE_LIMIT,
  GEOMETRY_QUANTIZATION_MINIMUM_SPAN,
  GEOMETRY_QUANTIZATION_STAGING_WORDS_PER_VERTEX,
  GEOMETRY_QUANTIZATION_VERTEX_COUNT_BITS,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_FEATURE_VERTICES,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_VERTICES,
  GPU_GEOMETRY_QUANTIZATION_PART_KIND
} from './geometry-quantization-parameters';

const POSITION_DOMAIN_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const COORDINATE_LIMIT: f32 = ${GEOMETRY_QUANTIZATION_COORDINATE_LIMIT}.0;
fn isCodecPosition(point: vec2f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y) &&
    all(abs(point) <= vec2f(COORDINATE_LIMIT));
}
`;

export const PREPARE_POSITIONS_WGSL = POSITION_DOMAIN_WGSL;

// Exact orientation requires normal float32 coordinates (or zero).
export const COVERAGE_POSITION_DOMAIN_WGSL = /* wgsl */ `
fn isCoveragePosition(point: vec2f) -> bool {
  let magnitude = bitcast<vec2u>(point) & vec2u(0x7fffffffu);
  return all((magnitude == vec2u(0u)) | (magnitude >= vec2u(0x00800000u)));
}
`;

export const GRID_WGSL = /* wgsl */ `
${POSITION_DOMAIN_WGSL}
const MINIMUM_GRID_SPAN: f32 = ${GEOMETRY_QUANTIZATION_MINIMUM_SPAN};
fn readExtentMinimum() -> vec2f {
  return vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]);
}
fn readExtentMaximum() -> vec2f {
  return vec2f(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
}
fn validExtent(minimum: vec2f, maximum: vec2f) -> bool {
  return isCodecPosition(minimum) && isCodecPosition(maximum) &&
    all(maximum - minimum >= vec2f(MINIMUM_GRID_SPAN));
}
`;

const PART_KINDS_WGSL = /* wgsl */ `
const POINT_PART: u32 = ${GPU_GEOMETRY_QUANTIZATION_PART_KIND.point}u;
const LINE_PART: u32 = ${GPU_GEOMETRY_QUANTIZATION_PART_KIND.line}u;
const SHELL_PART: u32 = ${GPU_GEOMETRY_QUANTIZATION_PART_KIND.shell}u;
const HOLE_PART: u32 = ${GPU_GEOMETRY_QUANTIZATION_PART_KIND.hole}u;
const MAXIMUM_FEATURE_VERTICES: u32 = ${GPU_GEOMETRY_QUANTIZATION_MAXIMUM_FEATURE_VERTICES}u;
`;

// The scan adds word counts in the high 17 bits and vertex counts in the low 15 bits.
// Across the entire batch, the low field cannot carry into the high field.
export const CODEC_PREFIX_WGSL = /* wgsl */ `
const VERTEX_COUNT_BITS: u32 = ${GEOMETRY_QUANTIZATION_VERTEX_COUNT_BITS}u;
const VERTEX_COUNT_MASK: u32 = ${GPU_GEOMETRY_QUANTIZATION_MAXIMUM_VERTICES}u;
const STAGING_WORDS_PER_VERTEX: u32 = ${GEOMETRY_QUANTIZATION_STAGING_WORDS_PER_VERTEX}u;
fn vertexPrefix(packedCount: u32) -> u32 {
  return packedCount & VERTEX_COUNT_MASK;
}
fn wordPrefix(packedCount: u32) -> u32 {
  return packedCount >> VERTEX_COUNT_BITS;
}
`;

export const VALIDATE_FEATURE_WGSL = /* wgsl */ `
${GRID_WGSL}
${PART_KINDS_WGSL}
${COVERAGE_POSITION_DOMAIN_WGSL}
fn readSourcePosition(row: u32) -> vec2f {
  let word = positionsOffset + row * 2u;
  return vec2f(positions[word], positions[word + 1u]);
}
fn featureIsUsable(feature: u32) -> bool {
  let minimum = readExtentMinimum();
  let maximum = readExtentMaximum();
  if (!validExtent(minimum, maximum)) { return false; }
  for (var level = 0u; level < LEVEL_COUNT; level++) {
    let tolerance = parameters[parametersOffset + 4u + level];
    if (!isFiniteValue(tolerance) || tolerance < 0.0) { return false; }
  }

  let startPart = featureOffsets[featureOffsetsOffset + feature];
  let endPart = featureOffsets[featureOffsetsOffset + feature + 1u];
  let startVertex = partOffsets[partOffsetsOffset + startPart];
  let endVertex = partOffsets[partOffsetsOffset + endPart];
  if (endVertex - startVertex > MAXIMUM_FEATURE_VERTICES) { return false; }
  for (var part = startPart; part < endPart; part++) {
    let kind = partKinds[partKindsOffset + part];
    if (COVERAGE_SIMPLIFICATION &&
        kind != select(HOLE_PART, SHELL_PART, part == startPart)) { return false; }
    let first = partOffsets[partOffsetsOffset + part];
    let end = partOffsets[partOffsetsOffset + part + 1u];
    let size = end - first;
    if (kind == POINT_PART) {
      if (size != 1u) { return false; }
    } else if (kind == LINE_PART) {
      if (size < 2u) { return false; }
    } else if (kind == SHELL_PART || kind == HOLE_PART) {
      if (size < 4u || any(readSourcePosition(first) != readSourcePosition(end - 1u))) {
        return false;
      }
    } else {
      return false;
    }
  }
  for (var row = startVertex; row < endVertex; row++) {
    let point = readSourcePosition(row);
    if (!isCodecPosition(point) || any(point < minimum) || any(point > maximum) ||
        (COVERAGE_SIMPLIFICATION && !isCoveragePosition(point))) {
      return false;
    }
  }
  return true;
}
`;

export const QUANTIZE_LEVEL_WGSL = /* wgsl */ `
${GRID_WGSL}
${GRID_HALF_UP_ROUNDING_WGSL}
fn compareCodecCell(value: f32, minimum: f32, maximum: f32, twiceBoundary: i32) -> i32 {
  var positive: array<u32, 10>;
  var negative: array<u32, 10>;
  let twiceMaximum = 2 * i32(GRID_MAXIMUM);
  // Compare 2M(x-min) with (2k+1)(max-min) using the original operands.
  gridRoundTerm(&positive, &negative, value, twiceMaximum);
  gridRoundTerm(&positive, &negative, minimum, twiceBoundary - twiceMaximum);
  gridRoundTerm(&positive, &negative, maximum, -twiceBoundary);
  for (var word = 9; word >= 0; word--) {
    if (positive[u32(word)] > negative[u32(word)]) { return 1; }
    if (positive[u32(word)] < negative[u32(word)]) { return -1; }
  }
  return 0;
}
fn quantizeAxis(value: f32, minimum: f32, maximum: f32) -> u32 {
  if (value <= minimum) { return 0u; }
  if (value >= maximum) { return GRID_MAXIMUM; }
  let scaled = clamp((value - minimum) / (maximum - minimum), 0.0, 1.0) * f32(GRID_MAXIMUM);
  var cell = clamp(i32(roundHalfUp(scaled)), 0, i32(GRID_MAXIMUM));
  // At 16 bits the f32 quotient is well within one cell. Allow four corrections
  // as in roundGridHalfUp for the rounded arithmetic that only seeds the search.
  for (var correction = 0u; correction < 4u; correction++) {
    if (cell > 0 && compareCodecCell(value, minimum, maximum, 2 * cell - 1) < 0) {
      cell--;
    } else if (cell < i32(GRID_MAXIMUM) &&
        compareCodecCell(value, minimum, maximum, 2 * cell + 1) >= 0) {
      cell++;
    } else { break; }
  }
  return u32(cell);
}
`;

export const PLAN_STREAM_WGSL = /* wgsl */ `
${PART_KINDS_WGSL}
${CODEC_PREFIX_WGSL}
override VARINT_BYTE_LIMIT: u32;
struct WordWriter {
  cursor: u32,
  pendingWord: u32
}
fn appendVarint(base: u32, writer: ptr<function, WordWriter>, difference: i32) {
  var remaining = (bitcast<u32>(difference) << 1u) ^ bitcast<u32>(difference >> 31u);
  for (var byteIndex = 0u; byteIndex < VARINT_BYTE_LIMIT; byteIndex++) {
    let continuation = remaining >= 128u;
    let octet = (remaining & 127u) | select(0u, 128u, continuation);
    let cursor = (*writer).cursor;
    let lane = cursor & 3u;
    (*writer).pendingWord |= octet << (8u * lane);
    (*writer).cursor = cursor + 1u;
    if (lane == 3u) {
      stagingWords[stagingWordsOffset + base + cursor / 4u] = (*writer).pendingWord;
      (*writer).pendingWord = 0u;
    }
    if (!continuation) { break; }
    remaining >>= 7u;
  }
}
`;

// 80 00 is an overlong zero varint and cannot start a canonical legacy stream.
// The next byte identifies the reconstruction version. The header is part of byteCounts.
export const COVERAGE_STREAM_VERSION_WGSL = /* wgsl */ `
const COVERAGE_STREAM_ESCAPE: u32 = 0x0080u;
const COVERAGE_STREAM_TAG: u32 = 0x020080u;
const COVERAGE_STREAM_HEADER_BYTES: u32 = 3u;
`;

// The float estimate only seeds the search. Compare each candidate's rounding interval
// against the exact rational lattice point using the same dyadic accumulator as the encoder.
export const DEQUANTIZE_COVERAGE_AXIS_WGSL = /* wgsl */ `
fn codecFloatKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  return select(0x80000000u + magnitude, 0x80000000u - magnitude, (bits >> 31u) != 0u);
}
fn codecFloatBits(key: u32) -> u32 {
  if (key < 0x80000000u) { return 0x80000000u | (0x80000000u - key); }
  return key - 0x80000000u;
}
fn compareCodecDecodedMidpoint(first: u32, second: u32, minimum: f32, maximum: f32,
    value: i32) -> i32 {
  var positive: array<u32, 10>;
  var negative: array<u32, 10>;
  let denominator = i32(GRID_MAXIMUM);
  // Sign of denominator * (first + second) - 2 * ((denominator - value) * min + value * max).
  gridRoundTerm(&positive, &negative, bitcast<f32>(codecFloatBits(first)), denominator);
  gridRoundTerm(&positive, &negative, bitcast<f32>(codecFloatBits(second)), denominator);
  gridRoundTerm(&positive, &negative, minimum, -2 * (denominator - value));
  gridRoundTerm(&positive, &negative, maximum, -2 * value);
  for (var word = 9; word >= 0; word--) {
    if (positive[u32(word)] > negative[u32(word)]) { return 1; }
    if (positive[u32(word)] < negative[u32(word)]) { return -1; }
  }
  return 0;
}
fn dequantizeCoverageAxis(value: i32, minimum: f32, maximum: f32) -> f32 {
  if (value == 0) { return minimum; }
  if (value == i32(GRID_MAXIMUM)) { return maximum; }
  var lower = codecFloatKey(minimum);
  var upper = codecFloatKey(maximum);
  var key = codecFloatKey(clamp(
    minimum + (f32(value) / f32(GRID_MAXIMUM)) * (maximum - minimum), minimum, maximum));
  // One approximate seed, then at most 32 bisections of the ordered binary32 keys.
  // Midpoint ties belong to the even significand. Interior zero has one key (+0).
  for (var step = 0u; step < 33u && lower < upper; step++) {
    let odd = (codecFloatBits(key) & 1u) != 0u;
    if (key > lower) {
      let comparison = compareCodecDecodedMidpoint(key - 1u, key, minimum, maximum, value);
      if (comparison > 0 || (comparison == 0 && odd)) {
        upper = key - 1u;
        key = lower + (upper - lower) / 2u;
        continue;
      }
    }
    if (key < upper) {
      let comparison = compareCodecDecodedMidpoint(key, key + 1u, minimum, maximum, value);
      if (comparison < 0 || (comparison == 0 && odd)) {
        lower = key + 1u;
        key = lower + (upper - lower) / 2u;
        continue;
      }
    }
    break;
  }
  return bitcast<f32>(codecFloatBits(key));
}
`;

export const DECODE_STREAM_WGSL = /* wgsl */ `
${GRID_WGSL}
override VARINT_BYTE_LIMIT: u32;
struct DecodedDelta {
  valid: bool,
  difference: i32
}
fn readVarint(base: u32, byteCount: u32, cursor: ptr<function, u32>) -> DecodedDelta {
  var value = 0u;
  for (var byteIndex = 0u; byteIndex < VARINT_BYTE_LIMIT; byteIndex++) {
    let byteOffset = *cursor;
    if (byteOffset >= byteCount) { break; }
    let packed = codecWords[codecWordsOffset + base + byteOffset / 4u];
    let octet = (packed >> ((byteOffset & 3u) * 8u)) & 255u;
    *cursor = byteOffset + 1u;
    value |= (octet & 127u) << (7u * byteIndex);
    if ((octet & 128u) == 0u) {
      let valid = (byteIndex == 0u || octet != 0u) && value <= 2u * GRID_MAXIMUM;
      return DecodedDelta(valid, i32(value >> 1u) ^ -i32(value & 1u));
    }
  }
  return DecodedDelta(false, 0);
}
fn dequantizeAxis(value: i32, minimum: f32, maximum: f32) -> f32 {
  if (value == 0) { return minimum; }
  if (value == i32(GRID_MAXIMUM)) { return maximum; }
  return clamp(minimum + (f32(value) / f32(GRID_MAXIMUM)) * (maximum - minimum),
    minimum, maximum);
}
`;

export const DECODE_VERSIONED_STREAM_WGSL = /* wgsl */ `
${DECODE_STREAM_WGSL}
${COVERAGE_STREAM_VERSION_WGSL}
${GRID_HALF_UP_ROUNDING_WGSL}
${DEQUANTIZE_COVERAGE_AXIS_WGSL}
`;

export const MEASURE_ERROR_WGSL = /* wgsl */ `
${PART_KINDS_WGSL}
${GET_NAN_WGSL}
${SCALED_PLANAR_DISTANCE_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${MULTIPLICATION_ROUNDING_ERROR_WGSL}
struct CodecSum {
  value: f32,
  correction: f32
}
struct GeometryMeasures {
  area: CodecSum,
  perimeter: CodecSum
}
fn addCodecTerm(sum: CodecSum, term: f32) -> CodecSum {
  let rounded = sum.value + term;
  return CodecSum(rounded, sum.correction + getAdditionRoundingError(sum.value, term, rounded));
}
fn addCodecProduct(sum: CodecSum, first: f32, second: f32) -> CodecSum {
  let product = first * second;
  let next = addCodecTerm(sum, product);
  return CodecSum(next.value, next.correction + getMultiplicationRoundingError(first, second, product));
}
fn addMeasureChange(change: CodecSum, original: CodecSum, rebuilt: CodecSum) -> CodecSum {
  // First cancel high parts, then pass the original residuals to the accumulator.
  let difference = rebuilt.value - original.value;
  let subtractionError = getAdditionRoundingError(rebuilt.value, -original.value, difference);
  let withDifference = addCodecTerm(change, difference);
  let withSubtractionError = addCodecTerm(withDifference, subtractionError);
  let withRebuiltResidual = addCodecTerm(withSubtractionError, rebuilt.correction);
  return addCodecTerm(withRebuiltResidual, -original.correction);
}
fn readPartOffset(part: u32, decoded: bool) -> u32 {
  if (decoded) { return decodedOffsets[decodedOffsetsOffset + part]; }
  return partOffsets[partOffsetsOffset + part];
}
fn readVertex(row: u32, decoded: bool) -> vec2f {
  if (decoded) {
    let word = decodedPositionsOffset + 2u * row;
    return vec2f(decodedPositions[word], decodedPositions[word + 1u]);
  }
  let word = positionsOffset + 2u * row;
  return vec2f(positions[word], positions[word + 1u]);
}
fn measurePart(part: u32, decoded: bool) -> GeometryMeasures {
  let start = readPartOffset(part, decoded);
  let end = readPartOffset(part + 1u, decoded);
  let kind = partKinds[partKindsOffset + part];
  let isRing = kind == SHELL_PART || kind == HOLE_PART;
  var previous = readVertex(start, decoded);
  var areaSum = CodecSum(0.0, 0.0);
  var lengthSum = CodecSum(0.0, 0.0);
  for (var row = start + 1u; row < end; row++) {
    let point = readVertex(row, decoded);
    let edgeLength = getPlanarPointSegmentDistance(point, previous, previous);
    lengthSum = addCodecTerm(lengthSum, edgeLength);
    if (isRing) {
      // Accumulate each shoelace product and its residual separately. The ring's
      // repeated closing vertex supplies its last edge.
      areaSum = addCodecProduct(areaSum, previous.x, point.y);
      areaSum = addCodecProduct(areaSum, -previous.y, point.x);
    }
    previous = point;
  }
  let negative = areaSum.value + areaSum.correction < 0.0;
  let areaScale = select(0.5, -0.5, negative != (kind == HOLE_PART));
  return GeometryMeasures(
    CodecSum(areaScale * areaSum.value, areaScale * areaSum.correction), lengthSum);
}
${CONTINUOUS_BOUNDARY_HAUSDORFF_WGSL}
${GEOMETRY_READ_BOUNDARY_WGSL}
`;
