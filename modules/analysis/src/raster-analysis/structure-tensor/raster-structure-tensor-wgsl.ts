// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SMALLEST_SYMMETRIC_EIGEN_2_WGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import {
  GET_NAN_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';

import {STRUCTURE_TENSOR_SCALED_WGSL} from './structure-tensor-scaled-wgsl';

/** @internal Both sums include the same 2D weights. Division happens only in the vertical pass. */
export function getStructureTensorSmoothingWGSL(
  width: number,
  height: number,
  weights: readonly number[],
  boundaryMode: 'nearest' | 'reflect',
  axis: 'horizontal' | 'vertical'
): {declarations: string; body: string} {
  const horizontal = axis === 'horizontal';
  return {
    declarations: /* wgsl */ `
${horizontal ? '' : STRUCTURE_TENSOR_SCALED_WGSL}
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const RADIUS: i32 = ${weights.length - 1}i;
const WEIGHTS = array<f32, ${weights.length}>(${weights.map(getWGSLFloatLiteral).join(', ')});

fn extendCoordinate(coordinate: i32, extent: i32) -> u32 {
  ${
    boundaryMode === 'nearest'
      ? 'return u32(clamp(coordinate, 0i, extent - 1i));'
      : `let period = 2i * extent;
  let folded = ((coordinate % period) + period) % period;
  return u32(min(folded, period - 1i - folded));`
  }
}
${
  horizontal
    ? ''
    : `
// The horizontal pass leaves headroom for both bounded sums. Restore the factor of two
// together with the division by the surviving weight, then check the final output range.
fn finishTensorIntegration(term: f32, weight: TensorScaled) -> TensorScaled {
  let result = tensorDivide(tensorScaled(term), weight);
  return TensorScaled(result.fraction, result.exponent + 1i);
}
`
}`,
    body: /* wgsl */ `
  let row = index / WIDTH;
  let column = index % WIDTH;
  var weightedTerms = vec4<f32>(0.0);
  var productOverflow = false;
  for (var offset = -RADIUS; offset <= RADIUS; offset += 1i) {
    ${
      horizontal
        ? 'let neighbor = row * WIDTH + extendCoordinate(i32(column) + offset, i32(WIDTH));'
        : 'let neighbor = extendCoordinate(i32(row) + offset, i32(HEIGHT)) * WIDTH + column;'
    }
    let word = sourceTermsOffset + 4u * neighbor;
    let weight = WEIGHTS[u32(abs(offset))];
    let sourceWeight = sourceTerms[word + 3u];
    if (sourceWeight < 0.0) {
      productOverflow = productOverflow || weight > 0.0;
      continue;
    }
    let spatialTerms = vec3<f32>(sourceTerms[word], sourceTerms[word + 1u], sourceTerms[word + 2u]);
    weightedTerms += weight *
      vec4<f32>(${horizontal ? '0.5 * spatialTerms' : 'spatialTerms'}, sourceWeight);
  }
  ${
    horizontal
      ? 'if (productOverflow) { weightedTerms.w = -1.0; }'
      : `let centerWeight = products[productsOffset + 4u * index + 3u];
  var tensorResult = vec4<f32>(0.0);
  if (!productOverflow && centerWeight > 0.0 && weightedTerms.w > 0.0) {
    let weight = tensorScaled(weightedTerms.w);
    let squaredX = finishTensorIntegration(weightedTerms.x, weight);
    let crossProduct = finishTensorIntegration(weightedTerms.y, weight);
    let squaredY = finishTensorIntegration(weightedTerms.z, weight);
    if (tensorFitsFloat32(squaredX) && tensorFitsFloat32(crossProduct) && tensorFitsFloat32(squaredY)) {
      tensorResult = vec4<f32>(tensorToFloat32(squaredX), tensorToFloat32(crossProduct),
        tensorToFloat32(squaredY), 1.0);
    }
  }
  weightedTerms = tensorResult;`
  }
  let word = destinationTermsOffset + 4u * index;
  destinationTerms[word] = weightedTerms.x;
  destinationTerms[word + 1u] = weightedTerms.y;
  destinationTerms[word + 2u] = weightedTerms.z;
  destinationTerms[word + 3u] = weightedTerms.w;`
  };
}

/** @internal Shared finite tests, the rationalized smallest eigenvalue, and signed-zero-safe angle. */
export const STRUCTURE_TENSOR_METRICS_DECLARATIONS = `
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
${SMALLEST_SYMMETRIC_EIGEN_2_WGSL}
${GUARDED_ATAN2_WGSL}
${STRUCTURE_TENSOR_SCALED_WGSL}
override INTEGRATION_RADIUS: u32;

fn tensorHarrisDeterminant(cellTensor: vec3<f32>) -> TensorScaled {
  // Keep the exponents separate: the products can differ by more than the float32 range.
  let diagonal = tensorMultiply(tensorScaled(cellTensor.x), tensorScaled(cellTensor.z));
  let crossSquared = tensorMultiply(tensorScaled(cellTensor.y), tensorScaled(cellTensor.y));
  let determinant = tensorAdd(diagonal, tensorNegate(crossSquared));
  // Each coefficient accumulates at most two passes of N taps, with a margin of eight
  // roundings for product formation and normalization. Weighted |xy| is bounded by
  // sqrt(Axx * Ayy) by Cauchy–Schwarz. Each determinant product uses two coefficients.
  // Eight times the per-coefficient bound covers both products and the final subtraction.
  let tapCount = 2u * INTEGRATION_RADIUS + 1u;
  let relativeRoundoff = 8.0 * f32(2u * tapCount + 8u) * 0x1p-24;
  let roundoff = tensorMultiply(diagonal, tensorScaled(relativeRoundoff));
  let negativeMagnitude = TensorScaled(-abs(determinant.fraction), determinant.exponent);
  if (tensorAdd(roundoff, negativeMagnitude).fraction >= 0.0) {
    return TensorScaled(0.0, 0i);
  }
  return determinant;
}
`;

/** @internal Evaluates eigenvalues, coherence, axial orientation and the Harris response. */
export const STRUCTURE_TENSOR_METRICS_BODY = /* wgsl */ `
  let sourceWord = integratedOffset + 4u * index;
  var cellTensor = vec3<f32>(integrated[sourceWord], integrated[sourceWord + 1u],
    integrated[sourceWord + 2u]);
  let harrisK = parameters[parametersOffset + 4u];
  var usable = integrated[sourceWord + 3u] > 0.0 &&
    isFiniteValue(cellTensor.x) && isFiniteValue(cellTensor.y) && isFiniteValue(cellTensor.z) &&
    isFiniteValue(harrisK) && harrisK >= 0.0 && harrisK <= 1.0;
  var largest = 0.0;
  var smallest = 0.0;
  var cellCoherence = 0.0;
  var angle = 0.0;
  var harris = 0.0;
  let scale = max(cellTensor.x, cellTensor.z);
  if (usable && scale > 0.0) {
    let normalized = cellTensor / scale;
    let difference = normalized.x - normalized.z;
    let twiceCross = 2.0 * normalized.y;
    let gap = length(vec2<f32>(difference, twiceCross));
    let trace = tensorAdd(tensorScaled(cellTensor.x), tensorScaled(cellTensor.z));
    var largestScaled = trace;
    var determinant = TensorScaled(0.0, 0i);
    cellCoherence = 1.0;
    if (INTEGRATION_RADIUS != 0u) {
      let normalizedTrace = normalized.x + normalized.z;
      largestScaled = tensorScaled(scale);
      if (cellTensor.y != 0.0) {
        largestScaled = tensorMultiply(tensorScaled(0.5 * (normalizedTrace + gap)), largestScaled);
      }
      smallest = max(0.0, getSmallestSymmetricEigen2(cellTensor.x, cellTensor.y, cellTensor.z).value);
      cellCoherence = clamp(gap / normalizedTrace, 0.0, 1.0);
      determinant = tensorHarrisDeterminant(cellTensor);
    }
    if (difference != 0.0 || twiceCross != 0.0) {
      angle = select(0.5 * guardedAtan2(twiceCross, difference), 1.5707963267948966,
        twiceCross == 0.0 && difference < 0.0);
    }
    let penalty = tensorMultiply(tensorScaled(harrisK), tensorMultiply(trace, trace));
    let response = tensorAdd(determinant, tensorNegate(penalty));
    usable = tensorFitsFloat32(largestScaled) && tensorFitsFloat32(response);
    if (usable) {
      largest = tensorToFloat32(largestScaled);
      harris = tensorToFloat32(response);
    }
  }
  if (!usable) {
    let missing = getNaN();
    cellTensor = vec3<f32>(missing);
    largest = missing;
    smallest = missing;
    cellCoherence = missing;
    angle = missing;
    harris = missing;
  }
  let tensorWord = tensorOffset + 3u * index;
  tensor[tensorWord] = cellTensor.x;
  tensor[tensorWord + 1u] = cellTensor.y;
  tensor[tensorWord + 2u] = cellTensor.z;
  eigenvalues[eigenvaluesOffset + 2u * index] = largest;
  eigenvalues[eigenvaluesOffset + 2u * index + 1u] = smallest;
  coherence[coherenceOffset + index] = cellCoherence;
  orientation[orientationOffset + index] = angle;
  harrisResponse[harrisResponseOffset + index] = harris;
  validity[validityOffset + index] = u32(usable);`;

/** @internal One bounded window per valid cell; invalid cells never suppress candidates. */
export function getStructureTensorCornerWGSL(
  width: number,
  height: number,
  radius: number,
  response: 'harris' | 'shi-tomasi'
): {declarations: string; body: string} {
  return {
    declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const WIDTH: i32 = ${width}i;
const HEIGHT: i32 = ${height}i;
const SUPPRESSION_RADIUS: i32 = ${radius}i;

fn readResponse(cell: u32) -> f32 {
  return responses[responsesOffset + ${response === 'harris' ? 'cell' : '2u * cell + 1u'}];
}`,
    body: /* wgsl */ `
  flags[flagsOffset + index] = 0u;
  let threshold = parameters[parametersOffset + 5u];
  if (validity[validityOffset + index] == 0u || !isFiniteValue(threshold)) { return; }
  let response = readResponse(index);
  if (!(response > threshold)) { return; }
  let row = i32(index / u32(WIDTH));
  let column = i32(index % u32(WIDTH));
  for (var rowOffset = -SUPPRESSION_RADIUS; rowOffset <= SUPPRESSION_RADIUS; rowOffset += 1i) {
    let neighborRow = row + rowOffset;
    if (neighborRow < 0i || neighborRow >= HEIGHT) { continue; }
    for (var columnOffset = -SUPPRESSION_RADIUS; columnOffset <= SUPPRESSION_RADIUS; columnOffset += 1i) {
      let neighborColumn = column + columnOffset;
      if (neighborColumn < 0i || neighborColumn >= WIDTH) { continue; }
      let neighbor = u32(neighborRow) * u32(WIDTH) + u32(neighborColumn);
      if (validity[validityOffset + neighbor] == 0u) { continue; }
      let neighborResponse = readResponse(neighbor);
      if (neighborResponse > response || (neighborResponse == response && neighbor < index)) { return; }
    }
  }
  flags[flagsOffset + index] = 1u;`
  };
}
