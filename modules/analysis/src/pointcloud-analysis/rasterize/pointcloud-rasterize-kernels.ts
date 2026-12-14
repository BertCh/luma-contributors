// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  FIXED_POINT_WGSL,
  FIXED_POINT_WORD_COUNT,
  getFixedPointAtomicAddWGSL,
  getFixedPointHeadroomBits
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_ORDERED_KEY_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_POINT_CLOUD_MAXIMUM_IDW_POWER} from '../operations/pointcloud-limits';
import type {GPUPointCloudRasterizeOutput} from './gpu-pointcloud-rasterize';
import {
  GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_RADIUS_CELLS,
  POINT_CLOUD_RASTERIZE_DEFAULT_EMPTY_VALUE,
  POINT_CLOUD_RASTERIZE_DEVIATION_WORD_COUNT,
  POINT_CLOUD_RASTERIZE_MAXIMUM_ORIGIN_MAGNITUDE,
  POINT_CLOUD_RASTERIZE_MAXIMUM_WORLD_RADIUS,
  POINT_CLOUD_RASTERIZE_MINIMUM_NORMAL,
  POINT_CLOUD_RASTERIZE_POPULATION_WORD_COUNT,
  POINT_CLOUD_RASTERIZE_SUM_WORD_COUNT,
  type GPUPointCloudRasterizeGrid
} from './pointcloud-rasterize-parameters';
import {
  RASTERIZE_ADD_WIDE_SUM_WGSL,
  RASTERIZE_FLOAT_PARTS_WGSL,
  RASTERIZE_READ_WIDE_SUM_WGSL,
  RASTERIZE_SUM_LAYOUT_WGSL,
  RASTERIZE_WEIGHT_WGSL
} from './pointcloud-rasterize-sums';

type RasterizeKernelProps = {
  id: string;
  grid: GPUPointCloudRasterizeGrid;
  mode: 'radius' | 'bin';
  positions: GraphDataView<'float32x3'>;
  values?: GraphDataView<'float32'>;
  mask?: GraphDataView<'uint32'>;
  output: GPUPointCloudRasterizeOutput;
  gridValues: Float32Array;
  parameterValues: Float32Array | GraphDataView<'float32'>;
};

const SETTINGS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn readSetting(word: u32) -> f32 {
  return settings[settingsOffset + word];
}
fn getEmptyCellValue() -> f32 {
  let value = readSetting(2u);
  return select(${getWGSLFloatLiteral(POINT_CLOUD_RASTERIZE_DEFAULT_EMPTY_VALUE)}, value, isFiniteValue(value));
}`;

const AFFINE_WGSL = /* wgsl */ `
fn readAffine(word: u32) -> f32 {
  return affine[affineOffset + word];
}
fn getRasterOrigin() -> vec2f {
  return vec2f(readSetting(3u), readSetting(4u));
}
fn getRasterOriginError() -> vec2f {
  return vec2f(readSetting(5u), readSetting(6u));
}
fn getInverseColumn() -> vec2f {
  return vec2f(readAffine(6u), readAffine(7u));
}
fn getInverseRow() -> vec2f {
  return vec2f(readAffine(8u), readAffine(9u));
}
fn getRasterPixel(point: vec2f) -> vec2f {
  // Scaling only large coordinates makes subtraction safe without shrinking small inputs.
  let shift = select(0, -1, any(abs(point) > vec2f(${getWGSLFloatLiteral(POINT_CLOUD_RASTERIZE_MAXIMUM_ORIGIN_MAGNITUDE)})));
  let offset = (ldexp(point, vec2i(shift)) - ldexp(getRasterOrigin(), vec2i(shift))) -
    ldexp(getRasterOriginError(), vec2i(shift));
  let pixel = vec2f(dot(getInverseColumn(), offset), dot(getInverseRow(), offset));
  return ldexp(pixel, vec2i(-shift));
}
fn getRadiusReach(radius: f32) -> vec2f {
  return radius * vec2f(readAffine(10u), readAffine(11u));
}
`;

const RASTER_DISPLACEMENT_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
${MULTIPLICATION_ROUNDING_ERROR_WGSL}

struct RasterizeDisplacement {
  delta: vec2f,
  error: vec2f,
  termScale: vec2f,
  shift: vec2i,
}

struct RasterizeComponent {
  delta: f32,
  error: f32,
  termScale: f32,
}

// Keep the low word of the affine centre before subtracting native point coordinates.
fn getRasterDisplacementComponent(
  coordinate: f32, origin: f32, originError: f32,
  columnScale: f32, rowScale: f32, pixel: vec2f, retainResiduals: bool
) -> RasterizeComponent {
  let columnTerm = columnScale * pixel.x;
  let rowTerm = rowScale * pixel.y;
  let linear = columnTerm + rowTerm;
  let centre = origin + linear;
  let delta = coordinate - centre;
  let termScale = max(max(abs(columnTerm), abs(rowTerm)), max(abs(origin), abs(coordinate)));
  if (!retainResiduals && abs(delta) > termScale * 0.000001) {
    return RasterizeComponent(delta, 0.0, termScale);
  }

  let centreError = getAdditionRoundingError(origin, linear, centre) + originError;
  let linearError = getAdditionRoundingError(columnTerm, rowTerm, linear);
  let productError = getMultiplicationRoundingError(columnScale, pixel.x, columnTerm) +
    getMultiplicationRoundingError(rowScale, pixel.y, rowTerm);
  let linearCorrection = linearError + productError;
  let originCorrected = delta - centreError;
  let corrected = originCorrected - linearCorrection;
  let error = getAdditionRoundingError(coordinate, -centre, delta) +
    getAdditionRoundingError(delta, -centreError, originCorrected) +
    getAdditionRoundingError(originCorrected, -linearCorrection, corrected);
  return RasterizeComponent(corrected, error, termScale);
}

fn getRasterDisplacement(
  point: vec2f, pixel: vec2f, retainResiduals: bool
) -> RasterizeDisplacement {
  let origin = getRasterOrigin();
  let columnAxis = vec2f(readAffine(0u), readAffine(3u));
  let rowAxis = vec2f(readAffine(1u), readAffine(4u));
  let linearMagnitude = abs(columnAxis * pixel.x) + abs(rowAxis * pixel.y);
  // If needed, quarter all world terms exactly before adding them. The shifted sum of the
  // point, the origin, and the largest supported local grid offset is within float32.
  let danger = max(max(abs(point), abs(origin)), linearMagnitude);
  let shift = select(vec2i(0), vec2i(-2),
    danger > vec2f(${getWGSLFloatLiteral(POINT_CLOUD_RASTERIZE_MAXIMUM_ORIGIN_MAGNITUDE / 2)}));
  let scaledPoint = ldexp(point, shift);
  let scaledOrigin = ldexp(origin, shift);
  let scaledOriginError = ldexp(getRasterOriginError(), shift);
  let scaledColumn = ldexp(columnAxis, shift);
  let scaledRow = ldexp(rowAxis, shift);
  let horizontal = getRasterDisplacementComponent(
    scaledPoint.x, scaledOrigin.x, scaledOriginError.x,
    scaledColumn.x, scaledRow.x, pixel, retainResiduals);
  let vertical = getRasterDisplacementComponent(
    scaledPoint.y, scaledOrigin.y, scaledOriginError.y,
    scaledColumn.y, scaledRow.y, pixel, retainResiduals);
  return RasterizeDisplacement(vec2f(horizontal.delta, vertical.delta),
    vec2f(horizontal.error, vertical.error), vec2f(horizontal.termScale, vertical.termScale), shift);
}
`;

const RASTER_BIN_WGSL = /* wgsl */ `
fn isBeforeRasterEdge(point: vec2f, edge: vec2f, columnEdge: bool) -> bool {
  // The two displacement components can cancel in the signed edge test even when
  // neither is close to zero. Keep their residuals until after forming the determinant.
  let displacement = getRasterDisplacement(point, edge, true);
  let normal = select(vec2f(-readAffine(3u), readAffine(0u)),
    vec2f(readAffine(4u), -readAffine(1u)), columnEdge);
  let direction = readAffine(12u);
  if (normal.y == 0.0) {
    return (displacement.delta.x + displacement.error.x) * sign(normal.x) * direction < 0.0;
  }
  if (normal.x == 0.0) {
    return (displacement.delta.y + displacement.error.y) * sign(normal.y) * direction < 0.0;
  }
  let commonShift = min(displacement.shift.x, displacement.shift.y);
  let delta = ldexp(displacement.delta, vec2i(commonShift) - displacement.shift);
  let error = ldexp(displacement.error, vec2i(commonShift) - displacement.shift);
  let extent = max(max(abs(delta.x), abs(delta.y)), max(abs(error.x), abs(error.y)));
  if (extent == 0.0) { return false; }
  let displacementExponent = frexp(extent).exp;
  let normalExponent = frexp(max(abs(normal.x), abs(normal.y))).exp;
  let scaledDelta = ldexp(delta, vec2i(-displacementExponent));
  let scaledNormal = ldexp(normal, vec2i(-normalExponent));
  let products = scaledDelta * scaledNormal;
  let side = products.x + products.y;
  if (abs(side) > (abs(products.x) + abs(products.y)) * 0.000001 +
      ldexp(max(abs(error.x), abs(error.y)), -displacementExponent) * 2.0) {
    return side * direction < 0.0;
  }
  let productError = getMultiplicationRoundingError(scaledDelta.x, scaledNormal.x, products.x) +
    getMultiplicationRoundingError(scaledDelta.y, scaledNormal.y, products.y);
  let correction = getAdditionRoundingError(products.x, products.y, side) + productError +
    dot(ldexp(error, vec2i(-displacementExponent)), scaledNormal);
  return (side + correction) * direction < 0.0;
}

fn getRasterBin(point: vec2f, corner: vec2f) -> vec2i {
  let estimated = floor(corner);
  let lower = estimated + vec2f(CENTRE_SHIFT - 0.5);
  var location = vec2i(estimated);
  // The inverse is only a candidate. Check both forward edges before accepting its pixel.
  if (isBeforeRasterEdge(point, lower, true)) {
    location.x -= 1;
  } else if (!isBeforeRasterEdge(point, lower + vec2f(1.0, 0.0), true)) {
    location.x += 1;
  }
  if (isBeforeRasterEdge(point, lower, false)) {
    location.y -= 1;
  } else if (!isBeforeRasterEdge(point, lower + vec2f(0.0, 1.0), false)) {
    location.y += 1;
  }
  return location;
}
`;

const RASTER_RADIUS_WGSL = /* wgsl */ `
fn scaleRasterDisplacementTerm(value: f32, shift: i32) -> f32 {
  let parts = getRasterizeParts(value);
  if (parts.fraction == 0.0) { return 0.0; }
  return ldexp(parts.fraction, parts.exponent + shift);
}

// Evaluate the cancellation against the boundary in squared units, using an exact
// binary scale so the products are bounded independently of the world-coordinate scale.
fn isInsideRasterRadius(displacement: RasterizeDisplacement, radius: f32) -> bool {
  // Decode before scaling so a radius of 2^127 uses a unit significand. The only
  // powers applied to the displacement are the differences between its exponent and
  // the radius exponent, even when the two world coordinates are close to float32 max.
  let radiusParts = getRasterizeParts(radius);
  let shift = -vec2i(radiusParts.exponent) - displacement.shift;
  let delta = vec2f(scaleRasterDisplacementTerm(displacement.delta.x, shift.x),
    scaleRasterDisplacementTerm(displacement.delta.y, shift.y));
  let error = vec2f(scaleRasterDisplacementTerm(displacement.error.x, shift.x),
    scaleRasterDisplacementTerm(displacement.error.y, shift.y));
  let scaledRadius = radiusParts.fraction;
  // A component with zero residual already certifies exclusion if it reaches the
  // radius. A nonzero residual still needs the compensated squared comparison.
  if ((displacement.error.x == 0.0 && abs(delta.x) >= scaledRadius) ||
      (displacement.error.y == 0.0 && abs(delta.y) >= scaledRadius)) { return false; }
  let squares = delta * delta;
  let boundary = scaledRadius * scaledRadius;
  // Subtract the boundary from the larger square first to preserve a small second square.
  let larger = max(squares.x, squares.y);
  let smaller = min(squares.x, squares.y);
  let difference = larger - boundary;
  let score = difference + smaller;
  let squareError = getMultiplicationRoundingError(delta.x, delta.x, squares.x) +
    getMultiplicationRoundingError(delta.y, delta.y, squares.y) -
    getMultiplicationRoundingError(scaledRadius, scaledRadius, boundary);
  let additionError = getAdditionRoundingError(larger, -boundary, difference) +
    getAdditionRoundingError(difference, smaller, score);
  let displacementError = 2.0 * dot(delta, error) + dot(error, error);
  return score + (squareError + additionError + displacementError) < 0.0;
}

fn getRasterDistance(delta: vec2f, magnitude: f32) -> f32 {
  // Axial distances are the exactly representable displacement magnitude.
  if (min(abs(delta.x), abs(delta.y)) == 0.0) { return magnitude; }
  // Normalize with exponent differences. Dividing by a world-space magnitude above
  // 2^126 can lower to a subnormal reciprocal that flushes to zero before the norm.
  let exponent = getRasterizeParts(magnitude).exponent;
  let scaledDelta = vec2f(scaleRasterDisplacementTerm(delta.x, -exponent),
    scaleRasterDisplacementTerm(delta.y, -exponent));
  return ldexp(length(scaledDelta), exponent);
}
`;

function getSettingsValidityWGSL(mode: RasterizeKernelProps['mode']): string {
  const radiusMinimum = getWGSLFloatLiteral(POINT_CLOUD_RASTERIZE_MINIMUM_NORMAL);
  const radiusMaximum = getWGSLFloatLiteral(POINT_CLOUD_RASTERIZE_MAXIMUM_WORLD_RADIUS);
  return /* wgsl */ `
fn hasRasterizeSettings() -> bool {
  if (!isFiniteValue(readSetting(2u)) || !isFiniteValue(readSetting(3u)) ||
      !isFiniteValue(readSetting(4u)) ||
      !isFiniteValue(readSetting(5u)) || !isFiniteValue(readSetting(6u)) ||
      any(abs(getRasterOriginError()) > abs(getRasterOrigin()) * 5.960464477539063e-8) ||
      any(abs(getRasterOrigin()) > vec2f(${getWGSLFloatLiteral(POINT_CLOUD_RASTERIZE_MAXIMUM_ORIGIN_MAGNITUDE)}))) {
    return false;
  }
  ${
    mode === 'radius'
      ? `let radius = readSetting(0u);
  let power = readSetting(1u);
  return isFiniteValue(radius) && radius >= ${radiusMinimum} && radius <= ${radiusMaximum} &&
    isFiniteValue(power) && power >= ${radiusMinimum} && power <= ${GPU_POINT_CLOUD_MAXIMUM_IDW_POWER}.0 &&
    all(getRadiusReach(radius) <= vec2f(MAXIMUM_RADIUS_CELLS));`
      : 'return true;'
  }
}
`;
}

const CELL_LAYOUT_WGSL = /* wgsl */ `
// One population record: count, ordered min and max, nearest positive distance, first exact row.
const POPULATION_WORDS = ${POINT_CLOUD_RASTERIZE_POPULATION_WORD_COUNT}u;
const CELL_COUNT_WORD = 0u;
const MINIMUM_WORD = 1u;
const MAXIMUM_WORD = 2u;
const NEAREST_DISTANCE_WORD = 3u;
const EXACT_ROW_WORD = 4u;
const NO_ROW = 0xffffffffu;

// Weight, raw value and weighted value each occupy their own group of cell accumulators.
// The final section contains the decoded float32 means.
const SUM_WORDS = ${POINT_CLOUD_RASTERIZE_SUM_WORD_COUNT}u;

// Two 96-bit sums: normalized centred residual and its square.
const DEVIATION_WORDS = ${POINT_CLOUD_RASTERIZE_DEVIATION_WORD_COUNT}u;
`;

const CELL_RANGE_WGSL = /* wgsl */ `
${DECODE_ORDERED_KEY_WGSL}
${FIXED_POINT_WGSL}
fn getMinimum(cell: u32) -> f32 {
  return decodeOrderedKey(population[populationOffset + POPULATION_WORDS * cell + MINIMUM_WORD]);
}
fn getMaximum(cell: u32) -> f32 {
  return decodeOrderedKey(population[populationOffset + POPULATION_WORDS * cell + MAXIMUM_WORD]);
}
fn getValueExponent(cell: u32) -> i32 {
  let exponent = max(getFixedPointExponentBits(getMinimum(cell)), getFixedPointExponentBits(getMaximum(cell)));
  return i32(max(exponent, 1u)) - 127;
}
`;

/** Scatter uses the inverse affine to visit only output cells in a bounded pixel neighbourhood. */
function getScatterBody(props: RasterizeKernelProps, publishCellRows = false): string {
  return /* wgsl */ `
${publishCellRows ? 'cellRows[cellRowsOffset + index] = NO_ROW;\n' : ''}if (!hasRasterizeSettings()) { return; }
${props.mask ? 'if (mask[maskOffset + index] == 0u) { return; }' : ''}
let positionBase = positionsOffset + 3u * index;
let point = vec2f(positions[positionBase], positions[positionBase + 1u]);
let value = ${props.values ? 'inputValues[inputValuesOffset + index]' : 'positions[positionBase + 2u]'};
if (!isFiniteValue(point.x) || !isFiniteValue(point.y) || !isFiniteValue(value)) { return; }

let pixel = getRasterPixel(point);
if (!isFiniteValue(pixel.x) || !isFiniteValue(pixel.y)) { return; }
let dimensions = vec2f(f32(GRID_WIDTH), f32(GRID_HEIGHT));
${
  props.mode === 'bin'
    ? `// Convert native affine coordinates to half-open pixel-corner coordinates.
let corner = pixel + vec2f(0.5 - CENTRE_SHIFT);
// Allow one pixel of slack on both ends for inverse rounding at boundary edges.
if (any(corner < vec2f(-1.0)) || any(corner >= dimensions + vec2f(1.0))) { return; }
let location = getRasterBin(point, corner);
if (any(location < vec2i(0)) || any(vec2u(location) >= vec2u(GRID_WIDTH, GRID_HEIGHT))) { return; }
${
  publishCellRows
    ? `let cellRow = u32(location.y) * GRID_WIDTH + u32(location.x);
cellRows[cellRowsOffset + index] = cellRow;
addObservation(cellRow, index, value, 0.0);`
    : 'addObservation(u32(location.y) * GRID_WIDTH + u32(location.x), index, value, 0.0);'
}`
    : `let radius = readSetting(0u);
let reach = getRadiusReach(radius);
let centred = pixel - vec2f(CENTRE_SHIFT);
let padding = vec2f(1.0);
let lower = max(floor(centred - reach - padding), vec2f(0.0));
let upper = min(ceil(centred + reach + padding), dimensions - vec2f(1.0));
if (any(lower > upper)) { return; }
let first = vec2u(lower);
let last = vec2u(upper);

// The extra four cells cover rounding and the one-cell padding at either end.
// At most (2 * MAXIMUM_RADIUS_CELLS + 5)^2 candidates per input point.
for (var rowOffset = 0u; rowOffset < MAXIMUM_STENCIL_WIDTH; rowOffset += 1u) {
  let row = first.y + rowOffset;
  if (row > last.y) { break; }
  for (var columnOffset = 0u; columnOffset < MAXIMUM_STENCIL_WIDTH; columnOffset += 1u) {
    let column = first.x + columnOffset;
    if (column > last.x) { break; }
    let centre = vec2f(f32(column), f32(row)) + vec2f(CENTRE_SHIFT);
    let displacement = getRasterDisplacement(point, centre, false);
    let restoreLimit = select(
      vec2f(${getWGSLFloatLiteral(2 * POINT_CLOUD_RASTERIZE_MAXIMUM_ORIGIN_MAGNITUDE)}),
      vec2f(${getWGSLFloatLiteral(POINT_CLOUD_RASTERIZE_MAXIMUM_ORIGIN_MAGNITUDE / 2)}),
      displacement.shift < vec2i(0));
    if (any(abs(displacement.delta) > restoreLimit)) { continue; }
    let delta = ldexp(displacement.delta, -displacement.shift);
    let magnitude = max(abs(delta.x), abs(delta.y));
    // Bound the error of the affine subtraction and the rounded norm before falling back.
    let scales = ldexp(displacement.termScale * 0.000002, -displacement.shift);
    let tolerance = max(radius * 0.000002, max(scales.x, scales.y));
    if (magnitude - radius > tolerance) { continue; }
    var distance = getRasterDistance(delta, magnitude);
    if (abs(distance - radius) <= tolerance) {
      let refinedDisplacement = getRasterDisplacement(point, centre, true);
      let corrected = ldexp(refinedDisplacement.delta + refinedDisplacement.error, -refinedDisplacement.shift);
      let correctedMagnitude = max(abs(corrected.x), abs(corrected.y));
      // A large affine origin can make the first filter inconclusive far outside a small radius.
      if (correctedMagnitude * 0.5 > radius || !isInsideRasterRadius(refinedDisplacement, radius)) { continue; }
      distance = getRasterDistance(corrected, correctedMagnitude);
    } else if (distance >= radius) {
      continue;
    }
    addObservation(row * GRID_WIDTH + column, index, value, distance);
  }
}`
}`;
}

export function getPointCloudRasterizeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: RasterizeKernelProps
) {
  const {id, grid, mode, positions, values, mask, output} = props;
  const cellCount = grid.width * grid.height;
  const affine = createSpatialStatisticsParameterNodes(graph, `${id}-affine`, props.gridValues);
  const settings = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-settings`,
    props.parameterValues
  );
  const population = createTransientView(
    graph,
    `${id}-population`,
    'uint32',
    POINT_CLOUD_RASTERIZE_POPULATION_WORD_COUNT * cellCount
  );
  const sums = createTransientView(
    graph,
    `${id}-sums`,
    'uint32',
    (POINT_CLOUD_RASTERIZE_SUM_WORD_COUNT + 1) * cellCount
  );
  const deviations = createTransientView(
    graph,
    `${id}-deviations`,
    'uint32',
    POINT_CLOUD_RASTERIZE_DEVIATION_WORD_COUNT * cellCount
  );
  const nodes = [...affine.nodes, ...settings.nodes];
  const binding = getWGSLKernelBinding;
  const settingsBinding = binding('settings', settings.parameters);
  const affineBinding = binding('affine', affine.parameters);
  const populationRead = binding('population', population);
  const settingsSource = /* wgsl */ `
${SETTINGS_WGSL}
${AFFINE_WGSL}
const MAXIMUM_RADIUS_CELLS = ${GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_RADIUS_CELLS}.0;
${getSettingsValidityWGSL(mode)}
`;
  const headroom = getFixedPointHeadroomBits(positions.length);
  // Normalized values, residuals, and squared residuals have magnitude below 2, 4, and 16.
  const fixedPointUnits = /* wgsl */ `
const WEIGHT_UNIT = ${1 + headroom - 95}i;
const RESIDUAL_UNIT = ${2 + headroom - 95}i;
const SQUARE_UNIT = ${4 + headroom - 95}i;
`;

  const sumAddresses = /* wgsl */ `
${RASTERIZE_SUM_LAYOUT_WGSL}
fn getWeightBase(cell: u32) -> u32 {
  return sumsOffset + ${FIXED_POINT_WORD_COUNT}u * cell;
}
fn getMeanBase(cell: u32) -> u32 {
  return sumsOffset + ${FIXED_POINT_WORD_COUNT}u * ${cellCount}u + MEAN_WORDS * cell;
}
fn getWeightedValueBase(cell: u32) -> u32 {
  return sumsOffset + (${FIXED_POINT_WORD_COUNT}u + MEAN_WORDS) * ${cellCount}u + WEIGHTED_VALUE_WORDS * cell;
}
fn getDecodedMeanWord(cell: u32) -> u32 {
  return sumsOffset + SUM_WORDS * ${cellCount}u + cell;
}
`;
  const complete = output.status?.complete;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-clear`,
      operation: 'pointcloud-rasterize',
      bindings: [
        binding('population', population, 'read_write'),
        binding('sums', sums, 'read_write'),
        binding('deviations', deviations, 'read_write'),
        ...(complete
          ? [settingsBinding, affineBinding, binding('complete', complete, 'read_write')]
          : [])
      ],
      invocationCount: cellCount,
      declarations: `${CELL_LAYOUT_WGSL}${complete ? settingsSource : ''}`,
      body: /* wgsl */ `
let base = populationOffset + POPULATION_WORDS * index;
population[base + CELL_COUNT_WORD] = 0u;
population[base + MINIMUM_WORD] = 0xffffffffu;
population[base + MAXIMUM_WORD] = 0u;
population[base + NEAREST_DISTANCE_WORD] = 0x7f7fffffu;
population[base + EXACT_ROW_WORD] = NO_ROW;
for (var word = 0u; word < SUM_WORDS; word += 1u) {
  sums[sumsOffset + SUM_WORDS * index + word] = 0u;
}
sums[sumsOffset + SUM_WORDS * ${cellCount}u + index] = 0u;
for (var word = 0u; word < DEVIATION_WORDS; word += 1u) {
  deviations[deviationsOffset + DEVIATION_WORDS * index + word] = 0u;
}
${complete ? 'if (index == 0u) { complete[completeOffset] = u32(hasRasterizeSettings()); }' : ''}
`
    })
  );

  const hasPoints = positions.length > 0;
  const pointBindings = [
    binding('positions', positions),
    ...(values ? [binding('inputValues', values)] : []),
    ...(mask ? [binding('mask', mask)] : []),
    settingsBinding,
    affineBinding
  ];
  const scatterDeclarations = /* wgsl */ `
${settingsSource}
${CELL_LAYOUT_WGSL}
const GRID_WIDTH = ${grid.width}u;
const GRID_HEIGHT = ${grid.height}u;
const CENTRE_SHIFT = ${grid.pixelInterpretation === 'area' ? '0.5' : '0.0'};
const MAXIMUM_STENCIL_WIDTH = ${2 * GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_RADIUS_CELLS + 5}u;
${RASTER_DISPLACEMENT_WGSL}
${RASTERIZE_FLOAT_PARTS_WGSL}
${mode === 'bin' ? RASTER_BIN_WGSL : RASTER_RADIUS_WGSL}
`;
  const scatterBody = getScatterBody(props);

  if (hasPoints) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-population`,
        operation: 'pointcloud-rasterize',
        bindings: [
          ...pointBindings,
          binding('population', population, 'atomic'),
          ...(output.cellRows ? [binding('cellRows', output.cellRows, 'read_write')] : [])
        ],
        invocationCount: positions.length,
        declarations: /* wgsl */ `
${scatterDeclarations}
${GET_ORDERED_KEY_WGSL}
fn addObservation(cell: u32, rowIndex: u32, value: f32, distance: f32) {
  let base = populationOffset + POPULATION_WORDS * cell;
  atomicAdd(&population[base + CELL_COUNT_WORD], 1u);
  atomicMin(&population[base + MINIMUM_WORD], getOrderedKey(value));
  atomicMax(&population[base + MAXIMUM_WORD], getOrderedKey(value));
  if (distance == 0.0) {
    atomicMin(&population[base + EXACT_ROW_WORD], rowIndex);
  } else {
    atomicMin(&population[base + NEAREST_DISTANCE_WORD], bitcast<u32>(distance));
  }
}
`,
        body: output.cellRows ? getScatterBody(props, true) : scatterBody
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-sums`,
        operation: 'pointcloud-rasterize',
        bindings: [...pointBindings, populationRead, binding('sums', sums, 'atomic')],
        invocationCount: positions.length,
        declarations: /* wgsl */ `
${scatterDeclarations}
${CELL_RANGE_WGSL}
${fixedPointUnits}
${sumAddresses}
${getFixedPointAtomicAddWGSL('sums')}
${RASTERIZE_ADD_WIDE_SUM_WGSL}
${RASTERIZE_WEIGHT_WGSL}
fn addObservation(cell: u32, rowIndex: u32, value: f32, distance: f32) {
  let base = populationOffset + POPULATION_WORDS * cell;
  addRasterizeWideSum(getMeanBase(cell), MEAN_WORDS, value, 0, MEAN_UNIT);
  if (population[base + EXACT_ROW_WORD] == NO_ROW) {
    let nearest = bitcast<f32>(population[base + NEAREST_DISTANCE_WORD]);
    let weight = getRasterizeWeight(nearest, distance, readSetting(1u));
    let valueParts = getRasterizeParts(value);
    // Accumulate both words of the fraction product before cancellation.
    let product = weight.fraction * valueParts.fraction;
    let productError = getMultiplicationRoundingError(weight.fraction, valueParts.fraction, product);
    let productExponent = weight.exponent + valueParts.exponent;
    let weightedValueBase = getWeightedValueBase(cell);
    addRasterizeWideSum(weightedValueBase, WEIGHTED_VALUE_WORDS, product,
      productExponent, WEIGHTED_VALUE_UNIT);
    addRasterizeWideSum(weightedValueBase, WEIGHTED_VALUE_WORDS, productError,
      productExponent, WEIGHTED_VALUE_UNIT);
    // Put the exponent into the fixed-point unit instead of forming a tiny f32 weight.
    addFixedPointToSums(cell, quantizeFixedPoint(weight.fraction, WEIGHT_UNIT - weight.exponent));
  }
}
`,
        body: scatterBody
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-centre`,
      operation: 'pointcloud-rasterize',
      bindings: [
        populationRead,
        binding('sums', sums, 'read_write'),
        settingsBinding,
        binding('pointCount', output.pointCount, 'read_write'),
        binding('minimum', output.minimum, 'read_write'),
        binding('maximum', output.maximum, 'read_write'),
        binding('validity', output.validity, 'read_write')
      ],
      invocationCount: cellCount,
      declarations: `
${SETTINGS_WGSL}
${CELL_LAYOUT_WGSL}
${CELL_RANGE_WGSL}
${sumAddresses}
${RASTERIZE_FLOAT_PARTS_WGSL}
${RASTERIZE_READ_WIDE_SUM_WGSL}`,
      body: /* wgsl */ `
let count = population[populationOffset + POPULATION_WORDS * index + CELL_COUNT_WORD];
pointCount[pointCountOffset + index] = count;
validity[validityOffset + index] = u32(count > 0u);
if (count == 0u) {
  let emptyValue = getEmptyCellValue();
  minimum[minimumOffset + index] = emptyValue;
  maximum[maximumOffset + index] = emptyValue;
  return;
}
let smallest = getMinimum(index);
let largest = getMaximum(index);
minimum[minimumOffset + index] = smallest;
maximum[maximumOffset + index] = largest;
let total = readRasterizeWideSum(getMeanBase(index), MEAN_WORDS, MEAN_UNIT);
let meanValue = divideRasterizeSum(total, f32(count), smallest, largest);
sums[getDecodedMeanWord(index)] = bitcast<u32>(meanValue);
`
    })
  );

  if (hasPoints) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-deviations`,
        operation: 'pointcloud-rasterize',
        bindings: [
          ...pointBindings,
          populationRead,
          binding('sums', sums),
          binding('deviations', deviations, 'atomic')
        ],
        invocationCount: positions.length,
        declarations: /* wgsl */ `
${scatterDeclarations}
${CELL_RANGE_WGSL}
${fixedPointUnits}
${sumAddresses}
${getFixedPointAtomicAddWGSL('deviations')}
fn addObservation(cell: u32, rowIndex: u32, value: f32, distance: f32) {
  let exponent = getValueExponent(cell);
  let meanValue = bitcast<f32>(sums[getDecodedMeanWord(cell)]);
  let residual = ldexp(value, -exponent) - ldexp(meanValue, -exponent);
  addFixedPointToDeviations(2u * cell, quantizeFixedPoint(residual, RESIDUAL_UNIT));
  addFixedPointToDeviations(2u * cell + 1u, quantizeFixedPoint(residual * residual, SQUARE_UNIT));
}
`,
        body: scatterBody
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: 'pointcloud-rasterize',
      bindings: [
        populationRead,
        binding('sums', sums),
        binding('deviations', deviations),
        settingsBinding,
        ...(hasPoints
          ? [values ? binding('inputValues', values) : binding('positions', positions)]
          : []),
        binding('mean', output.mean, 'read_write'),
        binding('standardDeviation', output.standardDeviation, 'read_write'),
        binding('idw', output.idw, 'read_write')
      ],
      invocationCount: cellCount,
      declarations: /* wgsl */ `
${SETTINGS_WGSL}
${CELL_LAYOUT_WGSL}
${CELL_RANGE_WGSL}
${fixedPointUnits}
${sumAddresses}
${RASTERIZE_FLOAT_PARTS_WGSL}
${RASTERIZE_READ_WIDE_SUM_WGSL}
fn readDeviationSum(cell: u32, word: u32, unitExponent: i32) -> f32 {
  let base = deviationsOffset + DEVIATION_WORDS * cell + word;
  return getFixedPointFloat(vec3u(deviations[base], deviations[base + 1u], deviations[base + 2u]), unitExponent);
}
`,
      body: /* wgsl */ `
let base = populationOffset + POPULATION_WORDS * index;
let count = population[base + CELL_COUNT_WORD];
if (count == 0u) {
  let emptyValue = getEmptyCellValue();
  mean[meanOffset + index] = emptyValue;
  standardDeviation[standardDeviationOffset + index] = emptyValue;
  idw[idwOffset + index] = emptyValue;
  return;
}
let smallest = getMinimum(index);
let largest = getMaximum(index);
if (smallest == largest) {
  mean[meanOffset + index] = smallest;
  standardDeviation[standardDeviationOffset + index] = 0.0;
} else {
  let exponent = getValueExponent(index);
  let normalizedMinimum = ldexp(smallest, -exponent);
  let normalizedMaximum = ldexp(largest, -exponent);
  let residualMean = readDeviationSum(index, 0u, RESIDUAL_UNIT) / f32(count);
  let squaredResidualMean = readDeviationSum(index, 3u, SQUARE_UNIT) / f32(count);
  // Correct for the rounded centre, then take the population standard deviation.
  let deviation = sqrt(max(0.0, squaredResidualMean - residualMean * residualMean));
  mean[meanOffset + index] = bitcast<f32>(sums[getDecodedMeanWord(index)]);
  standardDeviation[standardDeviationOffset + index] =
    ldexp(min(deviation, max(abs(normalizedMinimum), abs(normalizedMaximum))), exponent);
}

${
  hasPoints
    ? `let exactRow = population[base + EXACT_ROW_WORD];
if (exactRow != NO_ROW) {
  idw[idwOffset + index] = ${
    values
      ? 'inputValues[inputValuesOffset + exactRow]'
      : 'positions[positionsOffset + 3u * exactRow + 2u]'
  };
  return;
}`
    : ''
}
if (smallest == largest) {
  idw[idwOffset + index] = smallest;
  return;
}
let weightBase = getWeightBase(index);
let weightTotal = getFixedPointFloat(
  vec3u(sums[weightBase], sums[weightBase + 1u], sums[weightBase + 2u]), WEIGHT_UNIT);
let weightedValue = readRasterizeWideSum(getWeightedValueBase(index), WEIGHTED_VALUE_WORDS, WEIGHTED_VALUE_UNIT);
idw[idwOffset + index] = divideRasterizeSum(weightedValue, weightTotal, smallest, largest);
`
    })
  );
  return nodes;
}
