// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterScalarFormat} from '@luma.gl/graph/gpu-raster';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {STRUCTURE_TENSOR_SCALED_WGSL} from './structure-tensor-scaled-wgsl';

/** @internal Tests the encoded matrix once per submission, using exact binary products. */
export const STRUCTURE_TENSOR_BASIS_DECLARATIONS = /* wgsl */ `
${UINT64_WGSL}

fn basisFactor(value: u32) -> vec3<u32> {
  let exponent = (value >> 23u) & 255u;
  let significand = (value & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  if (significand == 0u) { return vec3<u32>(0u); }
  let trailing = countTrailingZeros(significand);
  // Normalize each factor to an odd significand. Then equal products must have equal
  // sign and exponent even when their unscaled values are outside the float32 range.
  return vec3<u32>(significand >> trailing, max(exponent, 1u) + trailing, value >> 31u);
}

fn isTensorBasisUsable(matrix: vec4<u32>) -> bool {
  if (any(((matrix >> vec4<u32>(23u)) & vec4<u32>(255u)) == vec4<u32>(255u))) {
    return false;
  }
  let first = basisFactor(matrix.x);
  let second = basisFactor(matrix.y);
  let third = basisFactor(matrix.z);
  let fourth = basisFactor(matrix.w);
  let diagonalZero = first.x == 0u || fourth.x == 0u;
  let offDiagonalZero = second.x == 0u || third.x == 0u;
  if (diagonalZero || offDiagonalZero) { return diagonalZero != offDiagonalZero; }
  if ((first.z ^ fourth.z) != (second.z ^ third.z) || first.y + fourth.y != second.y + third.y) {
    return true;
  }
  return any(multiplyUint32Wide(first.x, fourth.x) != multiplyUint32Wide(second.x, third.x));
}
`;

/** @internal Forms world-gradient products from paired native raster differences. */
export function getStructureTensorProductsWGSL(
  width: number,
  height: number,
  format: GPURasterScalarFormat,
  noDataValue: number | undefined,
  scale: number,
  hasValidity: boolean,
  sobel: boolean
): {declarations: string; body: string} {
  const scalarType = {float32: 'f32', sint32: 'i32', uint32: 'u32'}[format];
  const sentinel =
    format === 'float32'
      ? noDataValue === undefined || Number.isNaN(noDataValue)
        ? undefined
        : getWGSLFloatLiteral(noDataValue)
      : noDataValue === undefined
        ? undefined
        : format === 'sint32'
          ? `bitcast<i32>(${noDataValue >>> 0}u)`
          : `${noDataValue}u`;
  const checks = [
    hasValidity ? 'inputValidity[inputValidityOffset + cell] != 0u' : '',
    format === 'float32' ? 'isFiniteValue(value)' : '',
    sentinel === undefined ? '' : `value != ${sentinel}`
  ].filter(Boolean);
  return {
    declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${UINT64_WGSL}
${STRUCTURE_TENSOR_SCALED_WGSL}
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const BAND_SCALE: f32 = ${getWGSLFloatLiteral(scale)};
const SOBEL: bool = ${sobel};

struct TensorDerivative {
  gradient: TensorScaled,
  usable: bool,
}

fn tensorSourceCell(coordinate: vec2<i32>) -> u32 {
  // Nearest and half-sample reflection coincide for the one-pixel derivative halo.
  let clipped = clamp(coordinate, vec2<i32>(0i), vec2<i32>(i32(WIDTH) - 1i, i32(HEIGHT) - 1i));
  return u32(clipped.y) * WIDTH + u32(clipped.x);
}

fn tensorSourceValid(cell: u32, value: ${scalarType}) -> bool {
  return ${checks.length ? checks.join(' && ') : 'true'};
}

fn tensorRawDifference(forward: ${scalarType}, backward: ${scalarType}) -> TensorScaled {
  ${
    format === 'float32'
      ? 'return tensorAdd(tensorScaled(forward), tensorNegate(tensorScaled(backward)));'
      : `// Subtract ordered native words before either input is converted to float.
  let forwardKey = ${format === 'sint32' ? 'bitcast<u32>(forward) ^ 0x80000000u' : 'forward'};
  let backwardKey = ${format === 'sint32' ? 'bitcast<u32>(backward) ^ 0x80000000u' : 'backward'};
  let magnitude = f32(max(forwardKey, backwardKey) - min(forwardKey, backwardKey));
  return tensorScaled(select(-magnitude, magnitude, forwardKey >= backwardKey));`
  }
}

fn tensorPairedDifference(coordinate: vec2<i32>, direction: vec2<i32>) -> TensorDerivative {
  let forward = tensorSourceCell(coordinate + direction);
  let backward = tensorSourceCell(coordinate - direction);
  let forwardValue = source[sourceOffset + forward];
  let backwardValue = source[sourceOffset + backward];
  if (!tensorSourceValid(forward, forwardValue) || !tensorSourceValid(backward, backwardValue)) {
    return TensorDerivative(TensorScaled(0.0, 0i), false);
  }
  return TensorDerivative(tensorRawDifference(forwardValue, backwardValue), true);
}

fn tensorSobelSum(first: TensorScaled, second: TensorScaled, third: TensorScaled) -> TensorScaled {
  let sum = tensorAdd(first, second);
  if (first.fraction == 0.0 || second.fraction == 0.0) {
    return tensorAdd(sum, third);
  }
  var larger = first;
  var smaller = second;
  if (second.exponent > first.exponent ||
      (second.exponent == first.exponent && abs(second.fraction) > abs(first.fraction))) {
    larger = second;
    smaller = first;
  }
  // FastTwoSum in the scaled representation. A later cancellation can expose the low addend.
  let residual = tensorAdd(tensorAdd(larger, tensorNegate(sum)), smaller);
  return tensorAdd(tensorAdd(sum, third), residual);
}

fn tensorDerivative(coordinate: vec2<i32>, direction: vec2<i32>) -> TensorDerivative {
  var center = tensorPairedDifference(coordinate, direction);
  if (!SOBEL) {
    center.gradient.exponent -= 1i;
    return center;
  }
  let transverse = direction.yx;
  let first = tensorPairedDifference(coordinate - transverse, direction);
  let last = tensorPairedDifference(coordinate + transverse, direction);
  center.gradient.exponent += 1i;
  return TensorDerivative(tensorSobelSum(first.gradient, center.gradient, last.gradient),
    first.usable && center.usable && last.usable);
}

fn tensorSignificand(fraction: f32) -> u32 {
  return (bitcast<u32>(fraction) & 0x7fffffu) | 0x800000u;
}

fn tensorAffineDot(
  column: TensorScaled, row: TensorScaled, columnFactor: TensorScaled, rowFactor: TensorScaled
) -> TensorScaled {
  let columnNegative = (column.fraction < 0.0) != (columnFactor.fraction < 0.0);
  let rowNegative = (row.fraction < 0.0) != (rowFactor.fraction < 0.0);
  let columnExponent = column.exponent + columnFactor.exponent;
  let rowExponent = row.exponent + rowFactor.exponent;
  if (columnNegative == rowNegative || abs(columnExponent - rowExponent) > 2i ||
      column.fraction == 0.0 || row.fraction == 0.0 ||
      columnFactor.fraction == 0.0 || rowFactor.fraction == 0.0) {
    return tensorAdd(tensorMultiply(columnFactor, column), tensorMultiply(rowFactor, row));
  }
  // Close opposing products can cancel all 24 rounded bits. Align their exact 48-bit
  // significands before taking the difference, then convert the surviving magnitude.
  let exponent = min(columnExponent, rowExponent);
  let columnProduct = shiftLeftUint64(
    multiplyUint32Wide(tensorSignificand(column.fraction), tensorSignificand(columnFactor.fraction)),
    u32(columnExponent - exponent));
  let rowProduct = shiftLeftUint64(
    multiplyUint32Wide(tensorSignificand(row.fraction), tensorSignificand(rowFactor.fraction)),
    u32(rowExponent - exponent));
  var magnitude = columnProduct;
  var subtrahend = rowProduct;
  var negative = columnNegative;
  if (isLessUint64(columnProduct, rowProduct)) {
    magnitude = rowProduct;
    subtrahend = columnProduct;
    negative = rowNegative;
  }
  let difference = uint64ToFloat(subtractUint64(magnitude, subtrahend));
  let result = tensorScaled(select(difference, -difference, negative));
  return TensorScaled(result.fraction, result.exponent + exponent - 48i);
}

fn tensorWorldDerivative(column: TensorScaled, row: TensorScaled, word: u32) -> TensorScaled {
  let columnFactor = tensorScaled(parameters[word]);
  let rowFactor = tensorScaled(parameters[word + 1u]);
  return tensorMultiply(tensorScaled(BAND_SCALE), tensorAffineDot(column, row, columnFactor, rowFactor));
}
`,
    body: /* wgsl */ `
  var terms = vec4<f32>(0.0);
  if (basisValidity[basisValidityOffset] != 0u && tensorSourceValid(index, source[sourceOffset + index])) {
    let coordinate = vec2<i32>(i32(index % WIDTH), i32(index / WIDTH));
    let column = tensorDerivative(coordinate, vec2<i32>(1i, 0i));
    let row = tensorDerivative(coordinate, vec2<i32>(0i, 1i));
    if (column.usable && row.usable) {
      let worldX = tensorWorldDerivative(column.gradient, row.gradient, parametersOffset);
      let worldY = tensorWorldDerivative(column.gradient, row.gradient, parametersOffset + 2u);
      let squaredX = tensorMultiply(worldX, worldX);
      let crossProduct = tensorMultiply(worldX, worldY);
      let squaredY = tensorMultiply(worldY, worldY);
      if (tensorFitsFloat32(squaredX) && tensorFitsFloat32(crossProduct) && tensorFitsFloat32(squaredY)) {
        terms = vec4<f32>(tensorToFloat32(squaredX), tensorToFloat32(crossProduct),
          tensorToFloat32(squaredY), 1.0);
      } else {
        // A negative weight reports overflow. Zero weight is reserved for missing gradients.
        terms.w = -1.0;
      }
    }
  }
  let word = productsOffset + 4u * index;
  products[word] = terms.x;
  products[word + 1u] = terms.y;
  products[word + 2u] = terms.z;
  products[word + 3u] = terms.w;`
  };
}
