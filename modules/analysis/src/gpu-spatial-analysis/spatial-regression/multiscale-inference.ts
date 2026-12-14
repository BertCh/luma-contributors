// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {validateGraphViewsBelongToGraph} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRegressionBindings,
  getRegressionWGSL
} from './gpu-generalized-geographically-weighted-regression';
import type {GPUMultiscaleGeographicallyWeightedRegression} from './gpu-multiscale-geographically-weighted-regression';

/** Full-inference row limit, enforced at MGWR construction. @internal */
export const MGWR_INFERENCE_MAXIMUM_ROW_COUNT = 128;
/** Full-inference n³ × (p+1) × maximumIterations limit, enforced at construction. @internal */
export const MGWR_INFERENCE_MAXIMUM_WORK = 268435456;

const INFERENCE_FLOAT_RANGE_WGSL = /* wgsl */ `
// At most 128 squares of terms below 2^60 sum to less than 2^127.
const INFERENCE_MAXIMUM_NATIVE_TERM_BITS: u32 = 0x5d800000u;
// Use scaling for small sums. At 2^-94, even 128 subnormal terms are below half an ULP.
const INFERENCE_MINIMUM_NATIVE_SUM_BITS: u32 = 0x10800000u;

struct InferenceMagnitude {
  significand: f32,
  exponent: i32,
}

// Decode positive, finite, nonzero float32 words without arithmetic on subnormals.
fn normalizeInferenceMagnitude(magnitude: u32) -> InferenceMagnitude {
  let biasedExponent = magnitude >> 23u;
  if (biasedExponent != 0u) {
    return InferenceMagnitude(bitcast<f32>(0x3f800000u | (magnitude & 0x007fffffu)),
      i32(biasedExponent) - 127);
  }
  let leading = firstLeadingBit(magnitude);
  let fraction = (magnitude << (23u - leading)) & 0x007fffffu;
  return InferenceMagnitude(bitcast<f32>(0x3f800000u | fraction), i32(leading) - 149);
}

// Shift the exponent in bits so the compiler cannot move the scaling past a square.
fn scaleInferenceOperand(value: f32, scaleExponent: i32) -> f32 {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u || magnitude >= 0x7f800000u) { return value; }
  let normalized = normalizeInferenceMagnitude(magnitude);
  let exponent = normalized.exponent - scaleExponent + 127;
  if (exponent <= 0) { return 0.0; }
  return bitcast<f32>((bits & 0x80000000u) | (u32(exponent) << 23u) |
    (bitcast<u32>(normalized.significand) & 0x007fffffu));
}

fn inferenceInfinity() -> f32 {
  var bits = 0x7f800000u;
  return bitcast<f32>(bits);
}

// Restore a power of two, rounding directly to subnormal words when necessary.
fn restoreInferenceMagnitude(value: f32, scaleExponent: i32) -> f32 {
  let bits = bitcast<u32>(value);
  let restoredExponent = i32(bits >> 23u) + scaleExponent;
  if (restoredExponent >= 255) { return inferenceInfinity(); }
  if (restoredExponent > 0) {
    return bitcast<f32>((u32(restoredExponent) << 23u) | (bits & 0x007fffffu));
  }
  if (restoredExponent < -23) { return 0.0; }
  let shift = u32(1 - restoredExponent);
  let significand = 0x00800000u | (bits & 0x007fffffu);
  let units = significand >> shift;
  let remainder = significand & ((1u << shift) - 1u);
  let midpoint = 1u << (shift - 1u);
  let roundUp = remainder > midpoint || (remainder == midpoint && (units & 1u) != 0u);
  let roundedUnits = u32(units + select(0u, 1u, roundUp));
  return bitcast<f32>(roundedUnits);
}`;

const INFERENCE_VARIANCE_WGSL = /* wgsl */ `
// Use units of 2^-299: every squared residual and every float32 variance midpoint
// multiplied by a positive float32 degree count is an integer in these units.
// 18 words cover 128 residual squares even with a difference of opposite extrema.
const INFERENCE_SQUARE_WORDS: u32 = 18u;

fn inferenceSignificand(magnitude: u32) -> u32 {
  return (magnitude & 0x007fffffu) | select(0u, 0x00800000u, magnitude >= 0x00800000u);
}

// A finite magnitude equals its integer significand times 2^(shift - 149).
fn inferenceShift(magnitude: u32) -> u32 {
  return max(1u, magnitude >> 23u) - 1u;
}

fn multiplyInferenceSignificands(left: u32, right: u32) -> vec2u {
  let leftLow = left & 0xffffu;
  let rightLow = right & 0xffffu;
  let leftHigh = left >> 16u;
  let rightHigh = right >> 16u;
  let low = leftLow * rightLow;
  let cross = leftHigh * rightLow + leftLow * rightHigh;
  let middle = (low >> 16u) + (cross & 0xffffu);
  return vec2u((low & 0xffffu) | (middle << 16u),
    leftHigh * rightHigh + (cross >> 16u) + (middle >> 16u));
}

fn shiftInferenceProduct(product: vec2u, shift: u32) -> vec3u {
  if (shift == 0u) { return vec3u(product.x, product.y, 0u); }
  return vec3u(product.x << shift, (product.y << shift) | (product.x >> (32u - shift)),
    product.y >> (32u - shift));
}

fn accumulateInferenceProduct(
  squares: ptr<function, array<u32, 18>>,
  product: vec2u, shift: u32, subtract: bool
) {
  if (product.x == 0u && product.y == 0u) { return; }
  let parts = shiftInferenceProduct(product, shift % 32u);
  let firstWord = shift / 32u;
  var carry = 0u;
  for (var word = firstWord; word < INFERENCE_SQUARE_WORDS; word++) {
    if (word >= firstWord + 3u && carry == 0u) { break; }
    var part = 0u;
    if (word < firstWord + 3u) { part = parts[word - firstWord]; }
    let previous = (*squares)[word] | 0u;
    if (subtract) {
      let difference = previous - part;
      (*squares)[word] = difference - carry;
      carry = select(0u, 1u, previous < part || difference < carry);
    } else {
      let sum = previous + part;
      (*squares)[word] = sum + carry;
      carry = select(0u, 1u, sum < previous || sum + carry < sum);
    }
  }
}

fn accumulateInferenceResidual(squares: ptr<function, array<u32, 18>>, observed: u32, fitted: u32) {
  let observedMagnitude = observed & 0x7fffffffu;
  let fittedMagnitude = fitted & 0x7fffffffu;
  let left = inferenceSignificand(observedMagnitude);
  let right = inferenceSignificand(fittedMagnitude);
  let leftShift = inferenceShift(observedMagnitude);
  let rightShift = inferenceShift(fittedMagnitude);
  // Expand (observed - fitted)^2 exactly, including differences with a wide exponent gap.
  accumulateInferenceProduct(squares, multiplyInferenceSignificands(left, left), 2u * leftShift + 1u, false);
  accumulateInferenceProduct(squares, multiplyInferenceSignificands(right, right), 2u * rightShift + 1u, false);
  let sameSign = ((observed ^ fitted) & 0x80000000u) == 0u;
  accumulateInferenceProduct(squares, multiplyInferenceSignificands(left, right), leftShift + rightShift + 2u, sameSign);
}

fn inferenceRoundsAbove(
  squares: ptr<function, array<u32, 18>>, lower: u32, degrees: u32
) -> bool {
  // Compare with the exact midpoint between lower and its successor (including infinity).
  let midpoint = 2u * inferenceSignificand(lower) + 1u;
  let shift = inferenceShift(lower) + inferenceShift(degrees);
  let parts = shiftInferenceProduct(
    multiplyInferenceSignificands(midpoint, inferenceSignificand(degrees)), shift % 32u);
  let firstWord = shift / 32u;
  for (var position = INFERENCE_SQUARE_WORDS; position > 0u; position--) {
    let word = position - 1u;
    var threshold = 0u;
    if (word >= firstWord && word < firstWord + 3u) { threshold = parts[word - firstWord]; }
    if ((*squares)[word] != threshold) { return (*squares)[word] > threshold; }
  }
  return (lower & 1u) != 0u;
}

fn roundInferenceVariance(squares: ptr<function, array<u32, 18>>, degrees: u32) -> f32 {
  var lower = 0u;
  var upper = 0x7f800000u;
  while (lower < upper) {
    let candidate = lower + (upper - lower) / 2u;
    if (inferenceRoundsAbove(squares, candidate, degrees)) { lower = candidate + 1u; }
    else { upper = candidate; }
  }
  return bitcast<f32>(lower);
}`;

/** Propagate every response derivative through the actual selected backfit history. @internal */
export function createMultiscaleInference<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  contributor: GPUMultiscaleGeographicallyWeightedRegression,
  parameters: GraphDataView<'float32'>,
  state: GraphDataView<'uint32'>
) {
  const {id, props} = contributor;
  const inference = props.inference!;
  const rows = props.response.length,
    columns = props.predictorCount + 1;
  const length = rows * rows * columns;
  let source = createTransientView(graph, `${id}-response-smoother-first`, 'float32', length),
    destination = createTransientView(graph, `${id}-response-smoother-second`, 'float32', length);
  const bindings = getRegressionBindings({...props, parameters});
  const common = getRegressionWGSL(props, {sphereRadius: contributor.sphereRadius});
  validateGraphViewsBelongToGraph(id, graph, Object.values(inference.output));
  return {
    initialize: () =>
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-initialize-response-smoother`,
        operation: 'GPUMultiscaleGeographicallyWeightedRegression',
        variant: 'initialize-full-inference',
        invocationCount: length,
        bindings: [{name: 'smoother', view: source, type: 'f32', access: 'read_write'}],
        body: 'smoother[smootherOffset + index] = 0.0;'
      }),
    advance: (iteration: number, column: number) => {
      const node = createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-response-smoother-${iteration}-${column}`,
        operation: 'GPUMultiscaleGeographicallyWeightedRegression',
        variant: 'full-backfit-smoother',
        invocationCount: rows * rows,
        bindings: [
          ...bindings,
          {name: 'source', view: source, type: 'f32', access: 'read'},
          {name: 'destination', view: destination, type: 'f32', access: 'read_write'},
          {name: 'state', view: state, type: 'u32', access: 'read'}
        ],
        declarations: common,
        body: `let focus = index / ${rows}u; let responseRow = index % ${rows}u; let base = index * ${columns}u; for (var component = 0u; component < ${columns}u; component++) { destination[destinationOffset + base + component] = source[sourceOffset + base + component]; } if (state[stateOffset] != 3u || !included(focus) || !included(responseRow)) { return; }
let bandwidth = parameters[parametersOffset + ${column + 1}u]; var denominator = 0.0; var numerator = 0.0;
for (var row = 0u; row < ${rows}u; row++) { if (!included(row)) { continue; } let value = predictor(row, ${column}u); let weight = spatialWeight(focus,row,bandwidth); denominator += weight * value * value; var partial = select(0.0,1.0,row == responseRow); for (var other = 0u; other < ${columns}u; other++) { if (other != ${column}u) { partial -= predictor(row,other) * source[sourceOffset + (row * ${rows}u + responseRow) * ${columns}u + other]; } } numerator += weight * value * partial; }
destination[destinationOffset + base + ${column}u] = select(getNaN(),numerator / denominator,denominator > 0.0);`
      });
      [source, destination] = [destination, source];
      return node;
    },
    finish: () => [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-full-inference-summary`,
        operation: 'GPUMultiscaleGeographicallyWeightedRegression',
        variant: 'full-inference-summary',
        // contract-allow: single-invocation; full inference requires MGWR_INFERENCE_MAXIMUM_ROW_COUNT = 128 and MGWR_INFERENCE_MAXIMUM_WORK = 268435456, enforced at construction for n³ × (p+1) × maximumIterations.
        invocationCount: 1,
        bindings: [
          {name: 'smoother', view: source, type: 'f32', access: 'read'},
          {name: 'predictors', view: props.predictors, type: 'f32', access: 'read'},
          {name: 'response', view: props.response, type: 'f32', access: 'read'},
          {name: 'fitted', view: props.output.fitted, type: 'f32', access: 'read'},
          {name: 'codes', view: props.output.status.codes, type: 'u32', access: 'read'},
          {name: 'summary', view: inference.output.summary, type: 'f32', access: 'read_write'},
          {name: 'status', view: inference.output.status, type: 'u32', access: 'read_write'}
        ],
        declarations: `${GET_NAN_WGSL}\n${IS_FINITE_VALUE_WGSL}\n${INFERENCE_FLOAT_RANGE_WGSL}\n${INFERENCE_VARIANCE_WGSL}`,
        body: `status[statusOffset] = 1u; for (var slot = 0u; slot < 4u; slot++) { summary[summaryOffset + slot] = getNaN(); } var trace = 0.0; var traceSquared = 0.0; var residualSquares = 0.0; var count = 0u;
var largeResiduals = false;
var maximumResidualBits = 0u;
var maximumTinyOperandBits = 0u;
for (var focus = 0u; focus < ${rows}u; focus++) {
  let code = codes[codesOffset + focus];
  if (code == 1u) { continue; }
  if (code != 0u) { return; }
  count++;
  if (!largeResiduals) {
    let observed = response[responseOffset + focus];
    let predicted = fitted[fittedOffset + focus];
    let observedBits = bitcast<u32>(observed);
    let predictedBits = bitcast<u32>(predicted);
    let oppositeSigns = ((observedBits ^ predictedBits) & 0x80000000u) != 0u;
    let operandMagnitude = max(observedBits & 0x7fffffffu, predictedBits & 0x7fffffffu);
    if (oppositeSigns && operandMagnitude >= 0x7f000000u) {
      // A subtraction of opposite signs can exceed float32 at this magnitude (2^127).
      largeResiduals = true;
    } else {
      let residual = observed - predicted;
      let residualBits = bitcast<u32>(residual) & 0x7fffffffu;
      if (residualBits >= INFERENCE_MAXIMUM_NATIVE_TERM_BITS) {
        largeResiduals = true;
      } else {
        residualSquares += residual * residual;
        maximumResidualBits = max(maximumResidualBits, residualBits);
        // Even if subtraction flushes a subnormal, differing stored operands
        // at this magnitude can be rebased and subtracted in the normal range.
        if (observedBits != predictedBits && operandMagnitude < 0x0d800000u) {
          maximumTinyOperandBits = max(maximumTinyOperandBits, operandMagnitude);
        }
      }
    }
  }
for (var responseRow = 0u; responseRow < ${rows}u; responseRow++) { var influence = 0.0; for (var column = 0u; column < ${columns}u; column++) { var value = 1.0; if (column > 0u) { value = predictors[predictorsOffset + focus * ${columns - 1}u + column - 1u]; } influence += value * smoother[smootherOffset + (focus * ${rows}u + responseRow) * ${columns}u + column]; } traceSquared += influence * influence; if (focus == responseRow) { trace += influence; } } }
let degrees = f32(count) - ${inference.varianceConvention === 'smoother-df' ? '(2.0 * trace - traceSquared)' : 'trace'};
var variance = getNaN();
let degreesBits = bitcast<u32>(degrees);
let residualSquareBits = bitcast<u32>(residualSquares);
let varianceExponent = i32(residualSquareBits >> 23u) - i32(degreesBits >> 23u);
let residualMagnitude = max(maximumResidualBits, maximumTinyOperandBits);
let positiveDegrees = degreesBits > 0u && degreesBits < 0x7f800000u;
if (!largeResiduals && (!positiveDegrees || residualMagnitude == 0u ||
    (residualSquareBits >= INFERENCE_MINIMUM_NATIVE_SUM_BITS &&
      degreesBits >= 0x00800000u && degreesBits < 0x7e800000u &&
      varianceExponent >= -125 && varianceExponent <= 126))) {
  variance = residualSquares / degrees;
} else if (positiveDegrees) {
  // Use exact integer products only outside the ordinary float32 range.
  var residualWords: array<u32, 18>;
  var finiteResiduals = true;
  for (var focus = 0u; focus < ${rows}u; focus++) {
    if (codes[codesOffset + focus] != 0u) { continue; }
    let observed = bitcast<u32>(response[responseOffset + focus]);
    let fittedValue = bitcast<u32>(fitted[fittedOffset + focus]);
    if (observed == fittedValue) { continue; }
    let magnitude = max(observed & 0x7fffffffu, fittedValue & 0x7fffffffu);
    if (magnitude >= 0x7f800000u) {
      finiteResiduals = false;
      variance = select(inferenceInfinity(), getNaN(), magnitude > 0x7f800000u);
      break;
    }
    accumulateInferenceResidual(&residualWords, observed, fittedValue);
  }
  if (finiteResiduals) { variance = roundInferenceVariance(&residualWords, degreesBits); }
} else if (degreesBits == 0u) {
  variance = inferenceInfinity();
}
summary[summaryOffset] = trace; summary[summaryOffset + 1u] = traceSquared; summary[summaryOffset + 2u] = variance; summary[summaryOffset + 3u] = degrees; status[statusOffset] = select(2u,0u,count > 0u && positiveDegrees && variance >= 0.0 && isFiniteValue(variance) && isFiniteValue(traceSquared));`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-full-inference-publish`,
        operation: 'GPUMultiscaleGeographicallyWeightedRegression',
        variant: 'full-inference-publish',
        invocationCount: rows * columns,
        bindings: [
          {name: 'smoother', view: source, type: 'f32', access: 'read'},
          {name: 'predictors', view: props.predictors, type: 'f32', access: 'read'},
          {name: 'codes', view: props.output.status.codes, type: 'u32', access: 'read'},
          {name: 'summary', view: inference.output.summary, type: 'f32', access: 'read'},
          {name: 'status', view: inference.output.status, type: 'u32', access: 'read'},
          {
            name: 'standardErrors',
            view: inference.output.standardErrors,
            type: 'f32',
            access: 'read_write'
          },
          {
            name: 'effective',
            view: inference.output.effectiveParameters,
            type: 'f32',
            access: 'read_write'
          }
        ],
        declarations: `${GET_NAN_WGSL}\n${INFERENCE_FLOAT_RANGE_WGSL}`,
        body: `let focus = index / ${columns}u; let column = index % ${columns}u; standardErrors[standardErrorsOffset + index] = getNaN(); if (focus == 0u) { effective[effectiveOffset + column] = getNaN(); } if (status[statusOffset] != 0u) { return; }
if (codes[codesOffset + focus] == 0u) {
  var sum = 0.0;
  var maximumDerivativeBits = 0u;
  for (var responseRow = 0u; responseRow < ${rows}u; responseRow++) {
    let derivative = smoother[smootherOffset + (focus * ${rows}u + responseRow) * ${columns}u + column];
    let magnitude = bitcast<u32>(derivative) & 0x7fffffffu;
    maximumDerivativeBits = max(maximumDerivativeBits, magnitude);
    if (magnitude < INFERENCE_MAXIMUM_NATIVE_TERM_BITS) { sum += derivative * derivative; }
  }
  let variance = summary[summaryOffset + 2u];
  let varianceBits = bitcast<u32>(variance);
  let sumBits = bitcast<u32>(sum);
  let exponentTotal = i32(sumBits >> 23u) + i32(varianceBits >> 23u) - 254;
  if (maximumDerivativeBits >= 0x7f800000u) {
    standardErrors[standardErrorsOffset + index] = sqrt(bitcast<f32>(maximumDerivativeBits));
  } else if (maximumDerivativeBits == 0u || varianceBits == 0u) {
    standardErrors[standardErrorsOffset + index] = 0.0;
  } else if (maximumDerivativeBits < INFERENCE_MAXIMUM_NATIVE_TERM_BITS &&
      sumBits >= INFERENCE_MINIMUM_NATIVE_SUM_BITS &&
      varianceBits >= 0x00800000u && exponentTotal >= -126 && exponentTotal <= 126) {
    standardErrors[standardErrorsOffset + index] = sqrt(max(0.0, sum * variance));
  } else {
    let scaleExponent = normalizeInferenceMagnitude(maximumDerivativeBits).exponent;
    var scaledSquares = 0.0;
    for (var responseRow = 0u; responseRow < ${rows}u; responseRow++) {
      let derivative = smoother[smootherOffset + (focus * ${rows}u + responseRow) * ${columns}u + column];
      let scaled = scaleInferenceOperand(derivative, scaleExponent);
      scaledSquares += scaled * scaled;
    }
    // Apply the variance to the normalized sum and take the root before restoring the
    // combined exponent. The coefficient variance itself need not fit in float32.
    let normalizedSum = normalizeInferenceMagnitude(bitcast<u32>(scaledSquares));
    let normalizedVariance = normalizeInferenceMagnitude(varianceBits);
    let exponent = normalizedSum.exponent + normalizedVariance.exponent;
    let oddExponent = exponent & 1;
    let oddFactor = select(1.0, 2.0, oddExponent != 0);
    let root = sqrt(normalizedSum.significand * normalizedVariance.significand * oddFactor);
    standardErrors[standardErrorsOffset + index] = restoreInferenceMagnitude(root,
      scaleExponent + (exponent - oddExponent) / 2);
  }
}
if (focus == 0u) { var count = 0.0; for (var row = 0u; row < ${rows}u; row++) { if (codes[codesOffset + row] != 0u) { continue; } var value = 1.0; if (column > 0u) { value = predictors[predictorsOffset + row * ${columns - 1}u + column - 1u]; } count += value * smoother[smootherOffset + (row * ${rows}u + row) * ${columns}u + column]; } effective[effectiveOffset + column] = count; }`
      })
    ]
  };
}
