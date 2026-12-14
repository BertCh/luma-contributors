// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {
  GET_QUIET_NAN_SEEDED_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  MATERN_3_2_RANGE_FACTOR,
  MATERN_5_2_RANGE_FACTOR,
  VARIOGRAM_MODEL_SHAPE_WGSL
} from '../../dataframe-analysis/pair-statistics/variogram-model';
import {GPU_RASTER_FILL_PROVENANCE_CODES as PROVENANCE} from './fill-provenance-parameters';
import type {GPURasterFillProvenanceProps} from './gpu-raster-fill-provenance';

const SPREAD_WGSL = /* wgsl */ `
${COMPENSATED_SUM_WGSL}
struct WeightedSpread {
  anchor: f32,
  exponent: i32,
  weight: vec2<f32>,
  mean: vec2<f32>,
  centeredMoment: vec2<f32>
}

fn includeDonor(previous: WeightedSpread, value: f32, weight: f32) -> WeightedSpread {
  // Center on an actual donor. Scaling both values by an exact power of two preserves
  // adjacent float32 samples and also avoids overflow when their signs differ.
  let valueExponent = frexp(max(abs(value), 1.17549435e-38)).exp - 1;
  if (previous.weight.x == 0.0) {
    return WeightedSpread(value, valueExponent, vec2<f32>(weight, 0.0), vec2<f32>(0.0), vec2<f32>(0.0));
  }
  let exponent = max(previous.exponent, valueExponent);
  let scaleShift = previous.exponent - exponent;
  let residual = ldexp(value, -exponent) - ldexp(previous.anchor, -exponent);
  let previousMean = ldexp(previous.mean, vec2<i32>(scaleShift));
  let totalWeight = addCompensatedValue(previous.weight, weight);
  let difference = getCompensated(addCompensatedValue(-previousMean, residual));
  let blend = weight / getCompensated(totalWeight);
  // Merge a singleton with the previous population. The update depends on the old mean,
  // so rounding the new mean onto the new donor cannot erase the second moment.
  let centeredMoment = addCompensatedValue(
    ldexp(previous.centeredMoment, vec2<i32>(2 * scaleShift)),
    (getCompensated(previous.weight) * blend) * (difference * difference));
  return WeightedSpread(previous.anchor, exponent, totalWeight,
    addCompensatedValue(previousMean, blend * difference), centeredMoment);
}

fn getStandardDeviation(spread: WeightedSpread) -> f32 {
  let deviation = sqrt(max(0.0, getCompensated(spread.centeredMoment) / getCompensated(spread.weight)));
  return ldexp(min(deviation, 1.9999998807907104), spread.exponent);
}
`;

const QUADRANT_DECLARATIONS_WGSL = /* wgsl */ `
struct QuadrantDonor {
  index: u32,
  squaredDistance: i32,
  horizontalDistance: i32
}

fn chooseQuadrantDonor(current: QuadrantDonor, candidate: QuadrantDonor) -> QuadrantDonor {
  // Fill visits columns in increasing horizontal distance, retaining the first distance tie.
  if (candidate.squaredDistance < current.squaredDistance ||
      (candidate.squaredDistance == current.squaredDistance &&
       candidate.horizontalDistance < current.horizontalDistance)) {
    return candidate;
  }
  return current;
}
`;

/** Reconstructs donor diagnostics from the fill's calibrated observations and selection rules. */
export function createRasterFillProvenanceNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {grid, method, maximumDistance, output}: GPURasterFillProvenanceProps
): GPUCommandNode<Parameters> {
  const nearest = method === 'nearest';
  const fourQuadrant = method === 'gdal-four-quadrant';
  const code = fourQuadrant
    ? PROVENANCE.gdalFourQuadrant
    : nearest
      ? PROVENANCE.nearest
      : PROVENANCE.inverseDistance;
  return createWGSLKernelNode(graph, {
    id: `${id}-diagnostics`,
    operation: 'GPURasterFillProvenance',
    invocationCount: grid.width * grid.height,
    bindings: [
      {name: 'surfaceValues', view: output.values, type: 'f32', access: 'read'},
      {name: 'surfaceValidity', view: output.validity, type: 'u32', access: 'read'},
      {name: 'fillMask', view: output.filled, type: 'u32', access: 'read'},
      {name: 'provenance', view: output.provenance, type: 'u32', access: 'read_write'},
      {name: 'sampleCount', view: output.sampleCount, type: 'u32', access: 'read_write'},
      {name: 'standardDeviation', view: output.standardDeviation, type: 'f32', access: 'read_write'}
    ],
    declarations: `
const GRID_WIDTH: i32 = ${grid.width}i;
const GRID_HEIGHT: i32 = ${grid.height}i;
const SEARCH_RADIUS: i32 = ${maximumDistance}i;
const SQUARED_SEARCH_RADIUS: i32 = ${maximumDistance ** 2}i;
${GET_QUIET_NAN_SEEDED_WGSL}
${nearest ? '' : SPREAD_WGSL}
${fourQuadrant ? QUADRANT_DECLARATIONS_WGSL : ''}
`,
    body: `
if (surfaceValidity[surfaceValidityOffset + index] == 0u) {
  provenance[provenanceOffset + index] = ${PROVENANCE.unfilled}u;
  sampleCount[sampleCountOffset + index] = 0u;
  standardDeviation[standardDeviationOffset + index] = getQuietNaN(index);
  return;
}
if (fillMask[fillMaskOffset + index] == 0u) {
  provenance[provenanceOffset + index] = ${PROVENANCE.observed}u;
  sampleCount[sampleCountOffset + index] = 0u;
  standardDeviation[standardDeviationOffset + index] = 0.0;
  return;
}

${
  nearest
    ? ''
    : `
let column = i32(index % u32(GRID_WIDTH));
let row = i32(index / u32(GRID_WIDTH));
var contributionCount = 0u;
var spread: WeightedSpread;
${
  fourQuadrant
    ? `
let noDonor = QuadrantDonor(0xffffffffu, SQUARED_SEARCH_RADIUS + 1, 0);
var quadrantDonors = array<QuadrantDonor, 4>(noDonor, noDonor, noDonor, noDonor);
`
    : ''
}

for (var rowOffset = -SEARCH_RADIUS; rowOffset <= SEARCH_RADIUS; rowOffset++) {
  let donorRow = row + rowOffset;
  if (donorRow < 0 || donorRow >= GRID_HEIGHT) { continue; }
  for (var columnOffset = -SEARCH_RADIUS; columnOffset <= SEARCH_RADIUS; columnOffset++) {
    let donorColumn = column + columnOffset;
    let squaredDistance = columnOffset * columnOffset + rowOffset * rowOffset;
    if (squaredDistance == 0 || squaredDistance > SQUARED_SEARCH_RADIUS ||
        donorColumn < 0 || donorColumn >= GRID_WIDTH) { continue; }
    let donorIndex = u32(donorRow) * u32(GRID_WIDTH) + u32(donorColumn);
    // The fill preserves canonical observations. Its estimates never participate as donors.
    if (surfaceValidity[surfaceValidityOffset + donorIndex] == 0u ||
        fillMask[fillMaskOffset + donorIndex] != 0u) { continue; }

    ${
      fourQuadrant
        ? `
    let rowSide = select(0u, 1u, rowOffset > 0);
    let candidate = QuadrantDonor(donorIndex, squaredDistance, abs(columnOffset));
    if (columnOffset <= 0) {
      quadrantDonors[rowSide] = chooseQuadrantDonor(quadrantDonors[rowSide], candidate);
    }
    // At the right edge the fill clamps positive search steps to the center column,
    // so a donor there can win both the left and right quadrant of the same row side.
    if (columnOffset > 0 || (columnOffset == 0 && column == GRID_WIDTH - 1)) {
      let rightQuadrant = rowSide + 2u;
      quadrantDonors[rightQuadrant] = chooseQuadrantDonor(quadrantDonors[rightQuadrant], candidate);
    }
    `
        : `
    spread = includeDonor(spread, surfaceValues[surfaceValuesOffset + donorIndex], 1.0 / sqrt(f32(squaredDistance)));
    contributionCount++;
    `
    }
  }
}

${
  fourQuadrant
    ? `
for (var quadrant = 0u; quadrant < 4u; quadrant++) {
  let donor = quadrantDonors[quadrant];
  if (donor.index == 0xffffffffu) { continue; }
  spread = includeDonor(spread, surfaceValues[surfaceValuesOffset + donor.index], inverseSqrt(f32(donor.squaredDistance)));
  // Repeated quadrant winners carry both weights, but count as one distinct observation.
  if (quadrant < 2u || quadrantDonors[quadrant - 2u].index != donor.index) {
    contributionCount++;
  }
}
`
    : ''
}
`
}
provenance[provenanceOffset + index] = ${code}u;
sampleCount[sampleCountOffset + index] = ${nearest ? '1u' : 'contributionCount'};
standardDeviation[standardDeviationOffset + index] = ${nearest ? '0.0' : 'getStandardDeviation(spread)'};
`
  });
}

const SCALED_VARIANCE_WGSL = /* wgsl */ `
fn getPartialSemivariance(modelCode: u32, distance: f32, range: f32, sill: f32) -> f32 {
  if (sill == 0.0) { return 0.0; }
  let distanceParts = frexp(distance);
  let rangeParts = frexp(range);
  let ratioMantissa = distanceParts.fract / rangeParts.fract;
  let ratioExponent = distanceParts.exp - rangeParts.exp;

  // At a ratio below 2^-27 the leading term has float32 relative accuracy. Multiply
  // its significand by the sill's before applying the exponent, so a tiny shape can
  // still give a representable result. Other lags use the shared model evaluator.
  if (ratioExponent < -27) {
    let sillParts = frexp(sill);
    if (modelCode <= 1u) {
      let coefficient = select(1.5, 3.0, modelCode == 1u);
      return ldexp(sillParts.fract * coefficient * ratioMantissa, sillParts.exp + ratioExponent);
    }
    var coefficient = 3.0;
    if (modelCode == 3u) { coefficient = ${MATERN_3_2_RANGE_FACTOR ** 2 / 2}; }
    if (modelCode == 4u) { coefficient = ${MATERN_5_2_RANGE_FACTOR ** 2 / 6}; }
    return ldexp(sillParts.fract * coefficient * ratioMantissa * ratioMantissa,
      sillParts.exp + 2 * ratioExponent);
  }
  // Cap the lag ratio before evaluating the shared Matérn polynomials.
  let scaledDistance = min(ldexp(ratioMantissa, min(ratioExponent, 6)), 32.0);
  return sill * getVariogramModelShape(modelCode, scaledDistance);
}
`;

/** Evaluates the optional model in a separate pass to preserve the portable binding budget. */
export function createRasterFillSemivarianceNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number,
  parameters: GraphDataView<'float32'>,
  distance: GraphDataView<'float32'>,
  output: GraphDataView<'float32'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-semivariance`,
    operation: 'GPURasterFillProvenance',
    invocationCount: cellCount,
    bindings: [
      {name: 'variogram', view: parameters, type: 'f32', access: 'read'},
      {name: 'nearestObservedDistance', view: distance, type: 'f32', access: 'read'},
      {name: 'semivariance', view: output, type: 'f32', access: 'read_write'}
    ],
    declarations: `${GET_QUIET_NAN_SEEDED_WGSL}\n${IS_FINITE_VALUE_WGSL}\n${VARIOGRAM_MODEL_SHAPE_WGSL}\n${SCALED_VARIANCE_WGSL}`,
    body: `
let distance = nearestObservedDistance[nearestObservedDistanceOffset + index];
let modelCode = variogram[variogramOffset];
let nugget = variogram[variogramOffset + 1u];
let sill = variogram[variogramOffset + 2u];
let range = variogram[variogramOffset + 3u];
var result = getQuietNaN(index);
if (!isFiniteValue(distance)) {
  semivariance[semivarianceOffset + index] = result;
  return;
}
if (distance == 0.0) {
  result = 0.0;
} else if (isFiniteValue(modelCode) && modelCode >= 0.0 && modelCode <= 4.0 &&
    modelCode == floor(modelCode) && nugget >= 0.0 && sill >= 0.0 &&
    isFiniteValue(nugget + sill) && range >= 1.17549435e-38 && isFiniteValue(range)) {
  result = nugget + getPartialSemivariance(u32(modelCode), distance, range, sill);
}
semivariance[semivarianceOffset + index] = result;
`
  });
}
