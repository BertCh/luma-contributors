// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {DENSE_SOLVE_STATUS_WGSL} from '../../analysis-core/kernels/dense-solve-wgsl';
import {getSymmetricEigenWGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUTensorFieldEigenOutput} from './gpu-tensor-field-eigen';
import {
  GPU_TENSOR_FIELD_EIGEN_VALIDITY_FLAGS,
  TENSOR_FIELD_EIGEN_ID,
  TENSOR_FIELD_EIGEN_MAXIMUM_TOLERANCE
} from './tensor-field-eigen-parameters';

// Reuse the shared rotations, sweep budget and sorting with a tensor-specific stopping test.
// Restore the diagonal in original units before the shared sort moves the eigenvector columns.
function getTensorJacobiWGSL(dimension: 2 | 3): string {
  const source = getSymmetricEigenWGSL(dimension);
  const start = source.indexOf('  // The stopping test runs');
  const end = source.indexOf('    if (sweep == maximumSweeps)', start);
  const signature = '  tolerance: f32\n';
  const readValue = `    result.values[index] = (*matrix)[index * ${dimension}u + index];`;
  if (start < 0 || end < 0 || !source.includes(signature) || !source.includes(readValue)) {
    throw new Error(
      `${TENSOR_FIELD_EIGEN_ID} shared Jacobi solver must have its expected signature and blocks`
    );
  }
  return `${source.slice(0, start).replace(
    signature,
    `  tolerance: f32,
  scaleExponent: i32,
  originalDiagonal: vec3f,
  isolated: vec3<bool>
`
  )}
  for (var sweep = 0u; sweep <= maximumSweeps; sweep++) {
    if (hasTensorJacobiConverged(matrix, tolerance)) { break; }
${source.slice(end).replace(
  readValue,
  `    let value = (*matrix)[index * ${dimension}u + index];
    if (isolated[index]) {
      result.values[index] = originalDiagonal[index];
    } else if (!isFiniteValue(value) || (scaleExponent < 0 && abs(value) > 0x1.fffffep123)) {
      result.status = DENSE_SOLVE_NONFINITE;
      return result;
    } else {
      result.values[index] = ldexp(value, -scaleExponent);
    }`
)}`;
}

/** @internal Declares one independent symmetric eigensolve per row. */
export function createTensorFieldEigenNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: {
    id: string;
    dimension: 2 | 3;
    tensorCount: number;
    maximumIterations: number;
    tensors: GraphDataView<'float32'>;
    mask?: GraphDataView<'uint32'>;
    parameters: GraphDataView<'float32'>;
    output: GPUTensorFieldEigenOutput;
  }
) {
  const {id, dimension, tensorCount, maximumIterations, tensors, mask, parameters, output} =
    options;
  const flags = GPU_TENSOR_FIELD_EIGEN_VALIDITY_FLAGS;
  return createWGSLKernelNode(graph, {
    id: `${id}-solve`,
    operation: TENSOR_FIELD_EIGEN_ID,
    invocationCount: tensorCount,
    bindings: [
      {name: 'tensors', view: tensors, type: 'f32', access: 'read'},
      {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
      ...(mask ? [{name: 'mask', view: mask, type: 'u32', access: 'read'} as const] : []),
      {name: 'eigenvalues', view: output.eigenvalues, type: 'f32', access: 'read_write'},
      {name: 'eigenvectors', view: output.eigenvectors, type: 'f32', access: 'read_write'},
      {name: 'axes', view: output.axes, type: 'f32', access: 'read_write'},
      {name: 'anisotropy', view: output.anisotropy, type: 'f32', access: 'read_write'},
      {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
    ],
    constants: {MAXIMUM_ITERATIONS: maximumIterations},
    declarations: /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${DENSE_SOLVE_STATUS_WGSL}
const DIMENSION: u32 = ${dimension}u;
const MATRIX_STRIDE: u32 = ${dimension ** 2}u;
const TRIANGLE_STRIDE: u32 = ${(dimension * (dimension + 1)) / 2}u;
const MAXIMUM_TOLERANCE: f32 = ${getWGSLFloatLiteral(TENSOR_FIELD_EIGEN_MAXIMUM_TOLERANCE)};
override MAXIMUM_ITERATIONS: u32;
const TENSOR_HIGH_SCALE_EXPONENT: i32 = -4;

fn tensorMagnitude(values: vec3f) -> f32 {
  let magnitude = abs(values);
  return max(magnitude.x, max(magnitude.y, magnitude.z));
}

fn getTensorScaleExponent(magnitude: f32) -> i32 {
  // WGSL permits ldexp to return zero at shifts <= -127, even for a normal result.
  return clamp(frexp(magnitude).exp, -126, 126);
}

fn readTensorDiagonal(matrix: ptr<function, array<f32, ${dimension ** 2}>>) -> vec3f {
  return vec3f((*matrix)[0], (*matrix)[${dimension + 1}], ${dimension === 3 ? '(*matrix)[8]' : '0.0'});
}

fn readTensorCouplings(matrix: ptr<function, array<f32, ${dimension ** 2}>>) -> vec3f {
  return vec3f((*matrix)[${dimension}], ${dimension === 3 ? '(*matrix)[6], (*matrix)[7]' : '0.0, 0.0'});
}

fn hasTensorJacobiConverged(matrix: ptr<function, array<f32, ${dimension ** 2}>>, tolerance: f32) -> bool {
  let couplings = readTensorCouplings(matrix);
  let couplingMagnitude = tensorMagnitude(couplings);
  if (couplingMagnitude == 0.0) { return true; }
  if (tolerance == 0.0) { return false; }
  let diagonal = readTensorDiagonal(matrix);
  let diagonalMagnitude = tensorMagnitude(diagonal);
  if (diagonalMagnitude == 0.0) { return false; }
  // Scale the two norms independently and compare exponents before mantissas.
  let couplingExponent = getTensorScaleExponent(couplingMagnitude);
  let diagonalExponent = getTensorScaleExponent(diagonalMagnitude);
  let toleranceParts = frexp(tolerance);
  let couplingNorm = frexp(length(ldexp(couplings, vec3i(-couplingExponent))));
  let limitNorm = frexp(length(ldexp(diagonal, vec3i(-diagonalExponent))) * toleranceParts.fract);
  let couplingPower = couplingExponent + couplingNorm.exp;
  let limitPower = diagonalExponent + toleranceParts.exp + limitNorm.exp;
  return couplingPower < limitPower ||
    (couplingPower == limitPower && couplingNorm.fract <= limitNorm.fract);
}

fn tensorBoundaryCorrelation(coupling: f32, firstSlack: f32, secondSlack: f32) -> f32 {
  if (coupling == 0.0) { return 0.0; }
  // A zero diagonal in a PSD matrix requires its entire row to be zero.
  if (firstSlack == 0.0 || secondSlack == 0.0) { return 2.0; }
  return ldexp(coupling, -126) / sqrt(firstSlack * secondSlack);
}

fn tensorShiftIsPositiveSemidefinite(diagonal: vec3f, couplings: vec3f) -> bool {
  let slack = vec3f(0x1.fffffep1) - ldexp(diagonal, vec3i(-126));
  let correlation = vec3f(
    tensorBoundaryCorrelation(-couplings.x, slack.x, slack.y),
    tensorBoundaryCorrelation(-couplings.y, slack.x, slack.z),
    tensorBoundaryCorrelation(-couplings.z, slack.y, slack.z));
  // Reserve 32 float32 epsilons for uncertainty in the principal minors. An
  // isolated exact boundary diagonal is handled by the zero-row test above.
  let margin = 0x1p-18;
  if (tensorMagnitude(correlation) > 1.0 - margin) { return false; }
  let determinant = 1.0 - dot(correlation, correlation) +
    2.0 * correlation.x * correlation.y * correlation.z;
  return determinant > margin;
}

${getTensorJacobiWGSL(dimension)}

fn publishInvalid(row: u32) {
  // contract-allow: single-invocation At most 3 eigenpairs in a local matrix.
  for (var axis = 0u; axis < DIMENSION; axis++) {
    eigenvalues[eigenvaluesOffset + row * DIMENSION + axis] = getNaN();
    axes[axesOffset + row * DIMENSION + axis] = getNaN();
  }
  // contract-allow: single-invocation At most 9 components in the local rotation.
  for (var component = 0u; component < MATRIX_STRIDE; component++) {
    eigenvectors[eigenvectorsOffset + row * MATRIX_STRIDE + component] = getNaN();
  }
  for (var measure = 0u; measure < 4u; measure++) {
    anisotropy[anisotropyOffset + row * 4u + measure] = getNaN();
  }
  validity[validityOffset + row] = 0u;
}

fn readEigenvector(vectors: ptr<function, array<f32, ${dimension ** 2}>>, column: u32) -> vec3f {
  return vec3f((*vectors)[column], (*vectors)[DIMENSION + column],
    ${dimension === 3 ? '(*vectors)[2u * DIMENSION + column]' : '0.0'});
}

// The dominant component fixes the sign. Strict comparisons break magnitude ties in axis order.
fn orientAxis(direction: vec3f) -> vec3f {
  var dominant = direction.x;
  if (abs(direction.y) > abs(dominant)) { dominant = direction.y; }
  if (abs(direction.z) > abs(dominant)) { dominant = direction.z; }
  return select(direction, -direction, dominant < 0.0);
}

fn getTensorAnisotropy(spectrum: vec3f) -> vec4f {
  let largest = max(abs(spectrum.x), max(abs(spectrum.y), abs(spectrum.z)));
  if (largest == 0.0) { return vec4f(0.0); }
  // Work with ratios so neither sum of squares nor trace can overflow or underflow.
  let scaled = ldexp(spectrum, vec3i(-getTensorScaleExponent(largest)));
  let average = (scaled.x + scaled.y + scaled.z) / f32(DIMENSION);
  let centered = vec3f(scaled.xy - vec2f(average), select(0.0, scaled.z - average, DIMENSION == 3u));
  let fractional = sqrt((f32(DIMENSION) / f32(DIMENSION - 1u)) *
    dot(centered, centered) / dot(scaled, scaled));
  let magnitude = abs(scaled);
  let largerPair = max(magnitude.x, magnitude.y);
  let smallerPair = min(magnitude.x, magnitude.y);
  let major = max(largerPair, magnitude.z);
  let middle = max(smallerPair, min(largerPair, magnitude.z));
  let minor = min(smallerPair, magnitude.z);
  let trace = major + middle + minor;
  return vec4f(fractional, (major - middle) / trace, 2.0 * (middle - minor) / trace, 3.0 * minor / trace);
}
`,
    body: /* wgsl */ `
  ${mask ? 'if (mask[maskOffset + index] == 0u) { publishInvalid(index); return; }' : ''}
  let tolerance = parameters[parametersOffset];
  if (!isFiniteValue(tolerance) || tolerance < 0.0 || tolerance > MAXIMUM_TOLERANCE) {
    publishInvalid(index);
    return;
  }
  var matrix: array<f32, ${dimension ** 2}>;
  var vectors: array<f32, ${dimension ** 2}>;
  var largestEntry = 0.0;
  var inputElement = tensorsOffset + index * TRIANGLE_STRIDE;
  // Read the upper triangle in row order, writing the shared solver's lower triangle.
  // contract-allow: single-invocation At most 3 columns in a local matrix.
  for (var column = 0u; column < DIMENSION; column++) {
    // contract-allow: single-invocation At most 3 elements in a local matrix column.
    for (var row = column; row < DIMENSION; row++) {
      let value = tensors[inputElement];
      if (!isFiniteValue(value)) { publishInvalid(index); return; }
      matrix[row * DIMENSION + column] = value;
      largestEntry = max(largestEntry, abs(value));
      inputElement++;
    }
  }

  // Keep the usual input in original units to retain small diagonals in graded tensors.
  // At the extreme ends, rescale by an exact power of two to protect the rotations.
  let diagonal = readTensorDiagonal(&matrix);
  let couplings = readTensorCouplings(&matrix);
  let isolated = vec3<bool>(
    couplings.x == 0.0 && couplings.y == 0.0,
    couplings.x == 0.0 && couplings.z == 0.0,
    couplings.y == 0.0 && couplings.z == 0.0);
  var scaleExponent = 0;
  if (largestEntry > 0x1p125) {
    // The exact spectrum lies in range iff both shifted matrices are PSD.
    // Check before a tolerance or budget exit can hide a small overflowing coupling.
    if (!tensorShiftIsPositiveSemidefinite(diagonal, couplings) ||
        !tensorShiftIsPositiveSemidefinite(-diagonal, -couplings)) {
      publishInvalid(index);
      return;
    }
    let coupledMagnitude = max(tensorMagnitude(select(diagonal, vec3f(0.0), isolated)),
      tensorMagnitude(couplings));
    if (coupledMagnitude > 0x1p125) { scaleExponent = TENSOR_HIGH_SCALE_EXPONENT; }
  } else if (largestEntry > 0.0 && largestEntry < 0x1p-100) {
    scaleExponent = -getTensorScaleExponent(largestEntry);
  }
  if (scaleExponent != 0) {
    // contract-allow: single-invocation At most 9 components in a local matrix.
    for (var element = 0u; element < MATRIX_STRIDE; element++) {
      matrix[element] = ldexp(matrix[element], scaleExponent);
    }
  }
  var eigensystem = getSymmetricEigen_${dimension}(&matrix, &vectors, DIMENSION,
    MAXIMUM_ITERATIONS, tolerance, scaleExponent, diagonal, isolated);
  if (eigensystem.status != DENSE_SOLVE_OK && eigensystem.status != DENSE_SOLVE_NOT_CONVERGED) {
    publishInvalid(index);
    return;
  }
  var spectrum = vec3f(0.0);
  // contract-allow: single-invocation At most 3 eigenpairs in a local matrix.
  for (var axis = 0u; axis < DIMENSION; axis++) {
    let value = eigensystem.values[DIMENSION - 1u - axis];
    if (!isFiniteValue(value)) {
      publishInvalid(index);
      return;
    }
    spectrum[axis] = value;
  }
  let measures = getTensorAnisotropy(spectrum);
  let first = orientAxis(normalize(readEigenvector(&vectors, DIMENSION - 1u)));
  ${
    dimension === 3
      ? /* wgsl */ `
  let candidate = readEigenvector(&vectors, 1u);
  let second = orientAxis(normalize(candidate - dot(first, candidate) * first));
  let third = normalize(cross(first, second));
  var basis = mat3x3f(first, second, third);`
      : /* wgsl */ `
  var basis = mat2x2f(first.xy, vec2f(-first.y, first.x));`
  }
  // contract-allow: single-invocation At most 3 eigenpairs in a local matrix.
  for (var axis = 0u; axis < DIMENSION; axis++) {
    eigenvalues[eigenvaluesOffset + index * DIMENSION + axis] = spectrum[axis];
    axes[axesOffset + index * DIMENSION + axis] = sqrt(abs(spectrum[axis]));
    // contract-allow: single-invocation At most 3 components in a local eigenvector.
    for (var component = 0u; component < DIMENSION; component++) {
      eigenvectors[eigenvectorsOffset + index * MATRIX_STRIDE + axis * DIMENSION + component] = basis[axis][component];
    }
  }
  for (var measure = 0u; measure < 4u; measure++) {
    anisotropy[anisotropyOffset + index * 4u + measure] = measures[measure];
  }
  validity[validityOffset + index] = ${flags.validity}u |
    select(${flags.iterationLimitReached}u, ${flags.converged}u, eigensystem.status == DENSE_SOLVE_OK) |
    (eigensystem.sweeps << ${flags.iterationCountShift}u);
`
  });
}

/** @internal Builds one bounded-neighborhood gradient outer-product mean per raster cell. */
export function createStructureTensorNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: {
    id: string;
    width: number;
    height: number;
    radius: number;
    // Both values are in the canonical float32 representation from getRasterBufferBandNodes.
    column: GraphDataView;
    row: GraphDataView;
    columnValidity: GraphDataView<'uint32'>;
    rowValidity: GraphDataView<'uint32'>;
    tensors: GraphDataView<'float32'>;
  }
) {
  const {id, width, height, radius, column, row, columnValidity, rowValidity, tensors} = options;
  return createWGSLKernelNode(graph, {
    id: `${id}-structure`,
    operation: TENSOR_FIELD_EIGEN_ID,
    invocationCount: width * height,
    bindings: [
      {name: 'columnGradient', view: column, type: 'f32', access: 'read'},
      {name: 'rowGradient', view: row, type: 'f32', access: 'read'},
      {name: 'columnValidity', view: columnValidity, type: 'u32', access: 'read'},
      {name: 'rowValidity', view: rowValidity, type: 'u32', access: 'read'},
      {name: 'tensors', view: tensors, type: 'f32', access: 'read_write'}
    ],
    constants: {WIDTH: width, HEIGHT: height, RADIUS: radius},
    declarations: /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
override WIDTH: u32;
override HEIGHT: u32;
override RADIUS: u32;

fn readGradient(index: u32) -> vec2f {
  return vec2f(columnGradient[columnGradientOffset + index], rowGradient[rowGradientOffset + index]);
}

fn isGradientValid(index: u32, gradient: vec2f) -> bool {
  return columnValidity[columnValidityOffset + index] != 0u &&
    rowValidity[rowValidityOffset + index] != 0u &&
    isFiniteValue(gradient.x) && isFiniteValue(gradient.y);
}

fn restoreTensorComponent(component: f32, scaleExponent: i32) -> f32 {
  if (component == 0.0) { return 0.0; }
  let decomposed = frexp(component);
  let exponent = decomposed.exp + scaleExponent;
  if (exponent > 128) { return getNaN(); }
  if (exponent < -149) { return 0.0; }
  return ldexp(decomposed.fract, exponent);
}
`,
    body: /* wgsl */ `
  let destination = tensorsOffset + index * 3u;
  if (!isGradientValid(index, readGradient(index))) {
    // The solver rejects the row when any triangular element is nonfinite.
    tensors[destination] = getNaN();
    return;
  }
  let center = vec2i(i32(index % WIDTH), i32(index / WIDTH));
  let minimum = max(center - vec2i(i32(RADIUS)), vec2i(0));
  let maximum = min(center + vec2i(i32(RADIUS)), vec2i(i32(WIDTH) - 1, i32(HEIGHT) - 1));
  var largest = vec2f(0.0);
  var validCount = 0u;
  // contract-allow: single-invocation The validated GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SMOOTHING_RADIUS = 4 gives at most 9 rows.
  for (var row = minimum.y; row <= maximum.y; row++) {
    // contract-allow: single-invocation The validated GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SMOOTHING_RADIUS = 4 gives at most 9 columns.
    for (var column = minimum.x; column <= maximum.x; column++) {
      let neighbor = u32(row) * WIDTH + u32(column);
      let gradient = readGradient(neighbor);
      if (!isGradientValid(neighbor, gradient)) { continue; }
      largest = max(largest, abs(gradient));
      validCount++;
    }
  }
  // Separate component scales retain mixed products when the two gradients differ greatly.
  let scaleExponent = clamp(frexp(largest).exp, vec2i(-126), vec2i(126));
  var sum = vec3f(0.0);
  // contract-allow: single-invocation The validated GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SMOOTHING_RADIUS = 4 gives at most 9 rows.
  for (var row = minimum.y; row <= maximum.y; row++) {
    // contract-allow: single-invocation The validated GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SMOOTHING_RADIUS = 4 gives at most 9 columns.
    for (var column = minimum.x; column <= maximum.x; column++) {
      let neighbor = u32(row) * WIDTH + u32(column);
      let gradient = readGradient(neighbor);
      if (!isGradientValid(neighbor, gradient)) { continue; }
      let scaled = ldexp(gradient, -scaleExponent);
      sum += vec3f(scaled.x * scaled.x, scaled.x * scaled.y, scaled.y * scaled.y);
    }
  }
  let mean = sum / f32(validCount);
  tensors[destination] = restoreTensorComponent(mean.x, 2 * scaleExponent.x);
  tensors[destination + 1u] = restoreTensorComponent(mean.y, scaleExponent.x + scaleExponent.y);
  tensors[destination + 2u] = restoreTensorComponent(mean.z, 2 * scaleExponent.y);
`
  });
}
