// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GRAPH_SIGNAL_FILTER_KINDS,
  GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_POLYNOMIAL_DEGREE,
  GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ROW_LENGTH,
  GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_SCALE,
  GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_SIGNAL_MAGNITUDE,
  GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_WEIGHT,
  GPU_GRAPH_SIGNAL_FILTER_MINIMUM_SCALE,
  GPU_GRAPH_SIGNAL_FILTER_MINIMUM_WEIGHT,
  type GPUGraphSignalFilterBand
} from './graph-signal-filter-parameters';

export const GRAPH_SIGNAL_CONTROL_LENGTH = 6;
export const GRAPH_SIGNAL_CONTROL_WGSL = /* wgsl */ `
const USABLE: u32 = 0u;
const INPUT_INCOMPLETE: u32 = 1u;
const ITERATION_COUNT: u32 = 2u;
const CONVERGED: u32 = 3u;
const LAMBDA_BITS: u32 = 4u;
const NUMERICAL_FAILURE: u32 = 5u;
// More than the rounding allowance of 256 positive terms, normalization, and division.
const BOUND_PADDING: f32 = 1.0009765625;
`;

export const VALIDATE_GRAPH_SIGNAL_WGSL = /* wgsl */ `
${IS_FINITE_FLOAT_WGSL}
const MAXIMUM_ROW_LENGTH: u32 = ${GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ROW_LENGTH}u;
const MAXIMUM_SIGNAL_MAGNITUDE: f32 = ${GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_SIGNAL_MAGNITUDE}.0;
override VERTEX_COUNT: u32;
override EDGE_COUNT: u32;
`;

export const VALIDATE_WEIGHTED_GRAPH_SIGNAL_WGSL = /* wgsl */ `
${VALIDATE_GRAPH_SIGNAL_WGSL}
const MINIMUM_WEIGHT: f32 = ${GPU_GRAPH_SIGNAL_FILTER_MINIMUM_WEIGHT};
const MAXIMUM_WEIGHT: f32 = ${GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_WEIGHT}.0;
const MAXIMUM_RECIPROCAL_COMPARISONS: u32 =
  ${1 + Math.ceil(Math.log2(GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_ROW_LENGTH))}u;

fn hasReciprocal(row: u32, neighbor: u32, weight: f32) -> bool {
  var first = offsets[offsetsOffset + neighbor];
  var last = offsets[offsetsOffset + neighbor + 1u];
  if (first > last || last > EDGE_COUNT || last - first > MAXIMUM_ROW_LENGTH) {
    return false;
  }
  let end = last;
  // A lower-bound search over at most 256 entries needs at most nine comparisons.
  for (var comparison = 0u; comparison < MAXIMUM_RECIPROCAL_COMPARISONS && first < last; comparison++) {
    let middle = first + (last - first) / 2u;
    if (neighbors[neighborsOffset + middle] < row) {
      first = middle + 1u;
    } else {
      last = middle;
    }
  }
  if (first == end) { return false; }
  return neighbors[neighborsOffset + first] == row &&
    bitcast<u32>(weights[weightsOffset + first]) == bitcast<u32>(weight);
}
`;

export function getValidateGraphSignalBody(
  hasEdges: boolean,
  writeRowData: boolean,
  writeActiveRows: boolean
): string {
  return /* wgsl */ `
  let value = signal[signalOffset + index];
  let first = offsets[offsetsOffset + index];
  let last = offsets[offsetsOffset + index + 1u];
  var valid = isFiniteFloat(value) && abs(value) <= MAXIMUM_SIGNAL_MAGNITUDE &&
    first <= last && last <= EDGE_COUNT && last - first <= MAXIMUM_ROW_LENGTH &&
    (index != 0u || first == 0u) && (index + 1u != VERTEX_COUNT || last == EDGE_COUNT);
  ${writeRowData ? 'var degree = 0.0; var offDiagonalDegree = 0.0;' : ''}
  ${
    hasEdges
      ? /* wgsl */ `
  if (valid) {
    var previousNeighbor = 0u;
    for (var slot = 0u; slot < MAXIMUM_ROW_LENGTH && slot < last - first; slot++) {
      let edge = first + slot;
      let neighbor = neighbors[neighborsOffset + edge];
      let weight = weights[weightsOffset + edge];
      if (neighbor >= VERTEX_COUNT || (slot != 0u && neighbor <= previousNeighbor) ||
          !isFiniteFloat(weight) || weight < MINIMUM_WEIGHT || weight > MAXIMUM_WEIGHT ||
          !hasReciprocal(index, neighbor, weight)) {
        valid = false;
        break;
      }
      previousNeighbor = neighbor;
      ${writeRowData ? 'degree += weight; if (neighbor != index) { offDiagonalDegree += weight; }' : ''}
    }
  }`
      : ''
  }
  ${
    writeRowData
      ? `var diagonal = 0.0;
  if (offDiagonalDegree > 0.0) { diagonal = offDiagonalDegree / degree; }
  rowData[rowDataOffset + 2u * index] = diagonal;
  rowData[rowDataOffset + 2u * index + 1u] = degree;`
      : ''
  }
  invalidRows[invalidRowsOffset + index] = u32(!valid);
  ${writeActiveRows ? 'activeRows[activeRowsOffset + index] = u32(offDiagonalDegree > 0.0);' : ''}
`;
}

export const NORMALIZE_GRAPH_SIGNAL_BODY = /* wgsl */ `
  if (control[controlOffset + USABLE] == 0u) { return; }
  let first = offsets[offsetsOffset + index];
  let last = offsets[offsetsOffset + index + 1u];
  let degree = rowData[rowDataOffset + 2u * index + 1u];
  for (var slot = 0u; slot < MAXIMUM_ROW_LENGTH && slot < last - first; slot++) {
    let edge = first + slot;
    let neighbor = neighbors[neighborsOffset + edge];
    var normalized = 0.0;
    if (neighbor != index) {
      let weight = weights[weightsOffset + edge];
      let neighborDegree = rowData[rowDataOffset + 2u * neighbor + 1u];
      normalized = sqrt(weight / degree) * sqrt(weight / neighborDegree);
    }
    normalizedWeights[normalizedWeightsOffset + edge] = normalized;
  }
`;

export function getFilterKindsWGSL(filters: readonly GPUGraphSignalFilterBand[]): string {
  const kinds = filters.map(({kind}) => `${GRAPH_SIGNAL_FILTER_KINDS.indexOf(kind)}u`).join(', ');
  return /* wgsl */ `
const FILTER_COUNT: u32 = ${filters.length}u;
const FILTER_KINDS = array<u32, FILTER_COUNT>(${kinds});
const HEAT: u32 = 0u;
const BAND_PASS: u32 = 1u;
`;
}

export function getValidateFilterParametersWGSL(
  filters: readonly GPUGraphSignalFilterBand[]
): string {
  // The filter bank is bounded at construction. Emit one check per captured band.
  const scaleChecks = filters.map(({kind}, index) => {
    const scale = `parameters[parametersOffset + ${1 + 2 * index}u]`;
    if (kind !== 'bandPass') return `if (!validScale(${scale})) { return false; }`;
    return /* wgsl */ `{
    let scale = ${scale};
    let longScale = parameters[parametersOffset + ${2 + 2 * index}u];
    if (!validScale(scale) || !validScale(longScale) || longScale <= scale) { return false; }
  }`;
  });
  return /* wgsl */ `
${IS_FINITE_FLOAT_WGSL}
const MINIMUM_SCALE: f32 = ${GPU_GRAPH_SIGNAL_FILTER_MINIMUM_SCALE};
const MAXIMUM_SCALE: f32 = ${GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_SCALE}.0;

fn validScale(scale: f32) -> bool {
  return isFiniteFloat(scale) && scale >= MINIMUM_SCALE && scale <= MAXIMUM_SCALE;
}

fn validParameters() -> bool {
  let tolerance = parameters[parametersOffset];
  if (!isFiniteFloat(tolerance) || tolerance < 0.0 || tolerance > 2.0) { return false; }
  ${scaleChecks.join('\n  ')}
  return true;
}
`;
}

export const GRAPH_SIGNAL_POWER_ROW_BODY = /* wgsl */ `
  let previous = powerVector[powerVectorOffset + index];
  let diagonal = rowData[rowDataOffset + 2u * index];
  let product = diagonal * previous + sparseProduct[sparseProductOffset + index];
  quotients[quotientsOffset + index] = product / previous;
  // Rescale by the last certified bound to preserve magnitude even on a low-spectrum graph.
  // The identity shift and positive floor keep every divisor positive, including isolates.
  let upper = bitcast<f32>(control[controlOffset + LAMBDA_BITS]);
  nextVector[nextVectorOffset + index] = max(
    (previous + product) / (1.0 + upper), 0.0000152587890625
  );
`;

export const GRAPH_SIGNAL_COEFFICIENT_WGSL = /* wgsl */ `
override POLYNOMIAL_DEGREE: u32;
const QUADRATURE_COUNT: u32 = ${2 * GPU_GRAPH_SIGNAL_FILTER_MAXIMUM_POLYNOMIAL_DEGREE}u;

fn oneMinusExpNegative(argument: f32) -> f32 {
  if (argument < 0.01) {
    return argument * (1.0 - argument * (0.5 - argument / 6.0));
  }
  return 1.0 - exp(-argument);
}

fn transferForPositiveOrders(kind: u32, scale: f32, longScale: f32, lambda: f32) -> f32 {
  // The constant heat response is added when the bands are initialized.
  if (kind == HEAT) { return -oneMinusExpNegative(scale * lambda); }
  if (kind == BAND_PASS) {
    let difference = (longScale - scale) * lambda;
    return exp(-scale * lambda) * oneMinusExpNegative(difference);
  }
  let argument = scale * lambda;
  if (argument <= 1.0) { return argument; }
  if (argument >= 2.0) { return 2.0 / argument; }
  let fraction = argument - 1.0;
  // Hermite interpolation: endpoint values (1, 1) and slopes (1, -1/2).
  return 1.0 + fraction * (1.0 - fraction) * (1.0 - 0.5 * fraction);
}

fn quadratureCosine(phase: u32) -> f32 {
  // Phase units are pi / (2 * QUADRATURE_COUNT). Fold to [0, pi/2] before converting.
  let period = 4u * QUADRATURE_COUNT;
  let wrapped = phase % period;
  let reflected = min(wrapped, period - wrapped);
  let angleIndex = min(reflected, 2u * QUADRATURE_COUNT - reflected);
  let angle = f32(angleIndex) * (3.141592653589793 / f32(2u * QUADRATURE_COUNT));
  let cosine = clamp(cos(angle), 0.0, 1.0);
  return select(cosine, -cosine, reflected > QUADRATURE_COUNT);
}
`;

export const GRAPH_SIGNAL_COEFFICIENT_BODY = /* wgsl */ `
  let band = index / POLYNOMIAL_DEGREE;
  let term = index % POLYNOMIAL_DEGREE + 1u;
  let kind = FILTER_KINDS[band];
  let scale = parameters[parametersOffset + 1u + 2u * band];
  let longScale = parameters[parametersOffset + 2u + 2u * band];
  let upper = bitcast<f32>(control[controlOffset + LAMBDA_BITS]);
  var sum = 0.0;
  for (var sampleIndex = 0u; sampleIndex < QUADRATURE_COUNT; sampleIndex++) {
    let samplePhase = 2u * sampleIndex + 1u;
    let lambda = (0.5 * upper) * (1.0 + quadratureCosine(samplePhase));
    sum += transferForPositiveOrders(kind, scale, longScale, lambda) *
      quadratureCosine(term * samplePhase);
  }
  coefficients[coefficientsOffset + index] = sum * (2.0 / f32(QUADRATURE_COUNT));
`;

const APPLY_SCALED_LAPLACIAN_WGSL = /* wgsl */ `
  let current = currentBasis[currentBasisOffset + index];
  let diagonal = rowData[rowDataOffset + 2u * index];
  let laplacian = diagonal * current - sparseProduct[sparseProductOffset + index];
  let upper = bitcast<f32>(control[controlOffset + LAMBDA_BITS]);
  let scaled = (2.0 / upper) * laplacian;
`;

export function getGraphSignalFirstBasisBody(storeFirstResponse: boolean): string {
  return /* wgsl */ `
  ${APPLY_SCALED_LAPLACIAN_WGSL}
  nextBasis[nextBasisOffset + index] = scaled;
  ${storeFirstResponse ? 'firstResponse[firstResponseOffset + index] = scaled;' : ''}
`;
}

export const GRAPH_SIGNAL_CHEBYSHEV_BODY = /* wgsl */ `
  ${APPLY_SCALED_LAPLACIAN_WGSL}
  // U_k = (T_k(H - I) - (-1)^k I)f, where H = 2L / upper.
  // U_0 = 0, U_1 = Hf, and U_k = 2((H - I)U_(k-1) + (-1)^(k-1) U_1) - U_(k-2).
  let endpointSign = select(-1.0, 1.0, (TERM & 1u) != 0u);
  let shifted = scaled - current;
  var previous = 0.0;
  if (TERM > 2u) { previous = nextBasis[nextBasisOffset + index]; }
  nextBasis[nextBasisOffset + index] =
    2.0 * (shifted + endpointSign * firstResponse[firstResponseOffset + index]) - previous;
`;

export const GRAPH_SIGNAL_ACCUMULATE_BODY = /* wgsl */ `
  let vertex = index % VERTEX_COUNT;
  let band = index / VERTEX_COUNT;
  let coefficient = coefficients[coefficientsOffset + band * POLYNOMIAL_DEGREE + TERM - 1u];
  filtered[filteredOffset + index] += coefficient * basis[basisOffset + vertex];
`;

export const GRAPH_SIGNAL_FINALIZE_VALUES_WGSL = /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_FLOAT_WGSL}
${GRAPH_SIGNAL_CONTROL_WGSL}
`;
