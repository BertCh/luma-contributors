// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUSplatSHRotationProps} from './gpu-splat-sh-rotation';
import {SPLAT_SH_BASIS_WGSL, SPLAT_SH_ROW_WGSL} from './splat-sh-basis-wgsl';
import {SPLAT_SH_SUM_WGSL} from './splat-sh-numerics-wgsl';

// One rotation mode word followed by square blocks of width 3, 5 and 7.
export const SPLAT_SH_ROTATION_MATRIX_LENGTHS = [1, 10, 35, 84] as const;

const SPLAT_SH_ROTATION_MODE_WGSL = /* wgsl */ `
const SH_ROTATION_INVALID: f32 = 0.0;
const SH_ROTATION_PROJECTED: f32 = 1.0;
const SH_ROTATION_IDENTITY: f32 = 2.0;
`;

// Fits proper rotation matrices rounded from float64 to float32 with room for the GPU dot products.
const SPLAT_SH_ROTATION_TOLERANCE = 1e-5;
const SPLAT_SH_INVERSE_SQUARE_ROOT_TWO = getWGSLFloatLiteral(Math.SQRT1_2);

const SPLAT_SH_PROJECTION_WGSL = /* wgsl */ `
${SPLAT_SH_BASIS_WGSL}

// The (z, weight) pairs are the four Gauss–Legendre nodes and weights on [-1, 1].
// The eight equally spaced azimuths integrate all Fourier orders through degree six.
// After azimuth averaging the remaining polynomial in z has degree at most six, so
// the product rule integrates the overlap of any two degree-2 or degree-3 harmonics exactly
// in real arithmetic, including after a rotation. No matrix inversion is needed.
const LATITUDE_COUNT: u32 = 4u;
const AZIMUTH_COUNT: u32 = 8u;
const AZIMUTH_WEIGHT: f32 = ${getWGSLFloatLiteral(Math.PI / 4)};
const LATITUDE_RULE = array<vec2f, LATITUDE_COUNT>(
  vec2f(-0.8611363115940526, 0.34785484513745385),
  vec2f(-0.3399810435848563, 0.6521451548625461),
  vec2f(0.3399810435848563, 0.6521451548625461),
  vec2f(0.8611363115940526, 0.34785484513745385)
);
const DIAGONAL: f32 = ${SPLAT_SH_INVERSE_SQUARE_ROOT_TWO};
const AZIMUTH_RULE = array<vec2f, AZIMUTH_COUNT>(
  vec2f(1.0, 0.0), vec2f(DIAGONAL, DIAGONAL),
  vec2f(0.0, 1.0), vec2f(-DIAGONAL, DIAGONAL),
  vec2f(-1.0, 0.0), vec2f(-DIAGONAL, -DIAGONAL),
  vec2f(0.0, -1.0), vec2f(DIAGONAL, -DIAGONAL)
);

fn projectSplatSHRotation(rotation: mat3x3f, targetBasis: u32, sourceBasis: u32) -> f32 {
  var overlap = 0.0;
  for (var latitude = 0u; latitude < LATITUDE_COUNT; latitude++) {
    let rule = LATITUDE_RULE[latitude];
    let radius = sqrt(1.0 - rule.x * rule.x);
    var latitudeOverlap = 0.0;
    for (var azimuth = 0u; azimuth < AZIMUTH_COUNT; azimuth++) {
      let sourceDirection = vec3f(radius * AZIMUTH_RULE[azimuth], rule.x);
      let targetDirection = rotation * sourceDirection;
      latitudeOverlap += getSplatSHBasis(targetBasis, targetDirection)
        * getSplatSHBasis(sourceBasis, sourceDirection);
    }
    overlap += rule.y * latitudeOverlap;
  }
  return AZIMUTH_WEIGHT * overlap;
}
`;

/** @internal Builds the active band matrices once and applies them in parallel over the batch. */
export function createSplatSHRotationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: Pick<
    GPUSplatSHRotationProps,
    'degree' | 'parameters' | 'coefficients' | 'mask' | 'output'
  > & {
    id: string;
    operation: string;
    coefficientCount: number;
    rowCount: number;
    invalidRows: GraphDataView<'uint32'>;
  }
) {
  const {
    id,
    operation,
    degree,
    parameters,
    coefficients,
    mask,
    output,
    rowCount,
    coefficientCount,
    invalidRows
  } = props;
  const matrixLength = SPLAT_SH_ROTATION_MATRIX_LENGTHS[degree];
  const bandMatrices = createTransientView(graph, `${id}-band-matrices`, 'float32', matrixLength);
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-project`,
      operation,
      invocationCount: matrixLength,
      bindings: [
        {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
        {name: 'bandMatrices', view: bandMatrices, type: 'f32', access: 'read_write'}
      ],
      declarations: /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${degree >= 2 ? SPLAT_SH_PROJECTION_WGSL : ''}
${SPLAT_SH_ROTATION_MODE_WGSL}

const ROTATION_TOLERANCE: f32 = ${getWGSLFloatLiteral(SPLAT_SH_ROTATION_TOLERANCE)};
const SH_DEGREE: u32 = ${degree}u;

fn readSplatSHRotationColumn(word: u32) -> vec3f {
  return vec3f(parameters[word], parameters[word + 1u], parameters[word + 2u]);
}

fn isSplatSHRotationColumnValid(column: vec3f) -> bool {
  return isFiniteValue(column.x) && isFiniteValue(column.y) && isFiniteValue(column.z)
    && all(abs(column) <= vec3f(1.0 + ROTATION_TOLERANCE));
}

fn isSplatSHRotationValid(rotation: mat3x3f) -> bool {
  let first = rotation[0];
  let second = rotation[1];
  let third = rotation[2];
  return isSplatSHRotationColumnValid(first)
    && isSplatSHRotationColumnValid(second)
    && isSplatSHRotationColumnValid(third)
    && abs(dot(first, first) - 1.0) <= ROTATION_TOLERANCE
    && abs(dot(second, second) - 1.0) <= ROTATION_TOLERANCE
    && abs(dot(third, third) - 1.0) <= ROTATION_TOLERANCE
    && abs(dot(first, second)) <= ROTATION_TOLERANCE
    && abs(dot(first, third)) <= ROTATION_TOLERANCE
    && abs(dot(second, third)) <= ROTATION_TOLERANCE
    && abs(dot(cross(first, second), third) - 1.0) <= ROTATION_TOLERANCE;
}
`,
      body: /* wgsl */ `
let encodedRotation = mat3x3f(
  readSplatSHRotationColumn(parametersOffset),
  readSplatSHRotationColumn(parametersOffset + 3u),
  readSplatSHRotationColumn(parametersOffset + 6u)
);
let matrixWord = bandMatricesOffset + index;
if (!isSplatSHRotationValid(encodedRotation)) {
  bandMatrices[matrixWord] = SH_ROTATION_INVALID;
  return;
}
if (all(encodedRotation[0] == vec3f(1.0, 0.0, 0.0))
    && all(encodedRotation[1] == vec3f(0.0, 1.0, 0.0))
    && all(encodedRotation[2] == vec3f(0.0, 0.0, 1.0))) {
  // The apply pass can copy the row bit for bit without projecting the bands.
  if (index == 0u) { bandMatrices[matrixWord] = SH_ROTATION_IDENTITY; }
  return;
}
if (index == 0u) {
  bandMatrices[matrixWord] = SH_ROTATION_PROJECTED;
  return;
}
${
  degree > 0
    ? `
// Orthonormalize accepted columns before they enter any band. The cross product
// gives a right-handed frame and removes scale or shear within the acceptance tolerance.
let firstAxis = normalize(encodedRotation[0]);
let thirdAxis = normalize(cross(firstAxis, encodedRotation[1]));
let secondAxis = cross(thirdAxis, firstAxis);
let rotation = mat3x3f(firstAxis, secondAxis, thirdAxis);
if (index < 10u) {
  // Signed permutation from Cartesian axes to the degree-1 ordering (-y, z, -x).
  let basisOrder = mat3x3f(vec3f(0.0, 0.0, -1.0), vec3f(-1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0));
  let firstBand = basisOrder * rotation * transpose(basisOrder);
  let entry = index - 1u;
  bandMatrices[matrixWord] = firstBand[entry % 3u][entry / 3u];
  return;
}
`
    : ''
}
${
  degree >= 2
    ? `
var blockStart = 10u;
for (var band = 2u; band <= SH_DEGREE; band++) {
  let width = 2u * band + 1u;
  let entry = index - blockStart;
  let blockSize = width * width;
  if (entry < blockSize) {
    let firstBasis = band * band;
    bandMatrices[matrixWord] = projectSplatSHRotation(
      rotation, firstBasis + entry / width, firstBasis + entry % width
    );
    return;
  }
  blockStart += blockSize;
}
`
    : ''
}
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-apply`,
      operation,
      invocationCount: rowCount,
      bindings: [
        {name: 'coefficients', view: coefficients, type: 'u32', access: 'read'},
        {name: 'bandMatrices', view: bandMatrices, type: 'f32', access: 'read'},
        ...(mask ? [{name: 'rowMask', view: mask, type: 'u32', access: 'read'} as const] : []),
        {name: 'outputCoefficients', view: output.coefficients, type: 'u32', access: 'read_write'},
        {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
        {name: 'invalidRows', view: invalidRows, type: 'u32', access: 'read_write'}
      ],
      declarations: /* wgsl */ `
${SPLAT_SH_ROW_WGSL}
${SPLAT_SH_SUM_WGSL}
${SPLAT_SH_ROTATION_MODE_WGSL}
const SH_DEGREE: u32 = ${degree}u;
const COEFFICIENT_COUNT: u32 = ${coefficientCount}u;

fn writeSplatSHCoefficient(word: u32, coefficient: vec3f) {
  outputCoefficients[word] = bitcast<u32>(coefficient.x);
  outputCoefficients[word + 1u] = bitcast<u32>(coefficient.y);
  outputCoefficients[word + 2u] = bitcast<u32>(coefficient.z);
}

fn rotateSplatSHRow(firstWord: u32, outputWord: u32) -> bool {
  let rotationMode = bandMatrices[bandMatricesOffset];
  if (rotationMode == SH_ROTATION_INVALID) { return false; }
  if (rotationMode == SH_ROTATION_IDENTITY) {
    let rowWords = 3u * COEFFICIENT_COUNT;
    for (var word = 0u; word < rowWords; word++) {
      if ((coefficients[firstWord + word] & 0x7f800000u) == 0x7f800000u) { return false; }
    }
    for (var word = 0u; word < rowWords; word++) {
      outputCoefficients[outputWord + word] = coefficients[firstWord + word];
    }
    return true;
  }
  var source: array<vec3f, COEFFICIENT_COUNT>;
  for (var basisIndex = 0u; basisIndex < COEFFICIENT_COUNT; basisIndex++) {
    let word = firstWord + basisIndex * 3u;
    let coefficient = vec3f(bitcast<f32>(coefficients[word]), bitcast<f32>(coefficients[word + 1u]),
      bitcast<f32>(coefficients[word + 2u]));
    if (!isSplatSHVectorFinite(coefficient)) { return false; }
    source[basisIndex] = coefficient;
  }

  var rotated: array<vec3f, COEFFICIENT_COUNT>;
  rotated[0] = source[0];
  var matrixWord = bandMatricesOffset + 1u;
  for (var band = 1u; band <= SH_DEGREE; band++) {
    let firstBasis = band * band;
    let width = 2u * band + 1u;
    var maximumCoefficient = vec3f(0.0);
    for (var sourceBasis = 0u; sourceBasis < width; sourceBasis++) {
      maximumCoefficient = max(maximumCoefficient, abs(source[firstBasis + sourceBasis]));
    }
    let scale = getSplatSHSumScale(maximumCoefficient);
    for (var targetBasis = 0u; targetBasis < width; targetBasis++) {
      var rgb = SPLAT_SH_ZERO_SUM;
      for (var sourceBasis = 0u; sourceBasis < width; sourceBasis++) {
        let coefficient = source[firstBasis + sourceBasis] * scale;
        rgb = addSplatSHSum(rgb, bandMatrices[matrixWord + sourceBasis] * coefficient);
      }
      let restored = restoreSplatSHSum(rgb, scale);
      if (!restored.valid) { return false; }
      rotated[firstBasis + targetBasis] = restored.value;
      matrixWord += width;
    }
  }
  for (var basisIndex = 0u; basisIndex < COEFFICIENT_COUNT; basisIndex++) {
    writeSplatSHCoefficient(outputWord + basisIndex * 3u, rotated[basisIndex]);
  }
  return true;
}
`,
      body: /* wgsl */ `
let kept = ${mask ? 'rowMask[rowMaskOffset + index] != 0u' : 'true'};
let rowWord = index * 3u * COEFFICIENT_COUNT;
let outputWord = outputCoefficientsOffset + rowWord;
var valid = false;
if (kept) { valid = rotateSplatSHRow(coefficientsOffset + rowWord, outputWord); }
if (!valid) {
  for (var basisIndex = 0u; basisIndex < COEFFICIENT_COUNT; basisIndex++) {
    writeSplatSHCoefficient(outputWord + basisIndex * 3u, vec3f(getNaN()));
  }
}
validity[validityOffset + index] = u32(valid);
invalidRows[invalidRowsOffset + index] = u32(kept && !valid);
`
    })
  ];
}
