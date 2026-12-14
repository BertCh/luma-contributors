// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createTransientView} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  validateCapacity,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {FOREST_DYADIC_COORDINATES_WGSL} from '../../analysis-core/kernels/exact-planar-squared-distance-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {getPointCloudKernelNodes} from './pointcloud-kernel-nodes';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS,
  GPU_POINT_CLOUD_MAXIMUM_GRID_CELLS
} from './pointcloud-limits';

import {validatePointCloudGridParameters} from './pointcloud-grid-parameters';

/**
 * Float32 search grid with a half-open upper face. The full-range 3D index resolves cells
 * with integer arithmetic when the displacement can overflow.
 */
export type PointCloudGrid = {
  origin: readonly [number, number, number];
  dimensions: readonly [number, number, number];
  cellSize: number;
};

/** Finite XYZ, including both endpoints of the finite float32 range. */
export const POINT_CLOUD_FINITE_POSITION_TEST =
  'all((bitcast<vec3u>(position) & vec3u(0x7f800000u)) != vec3u(0x7f800000u))';

const POINT_CLOUD_GRID_COORDINATE_WGSL = /* wgsl */ `
${UINT64_WGSL}
const POINT_CLOUD_GRID_OUTSIDE_COORDINATE: f32 = 0x1p+26f;

fn getPointCloudGridWideUnits(word: u32, unitExponent: u32) -> vec2u {
  let magnitude = word & 0x7fffffffu;
  let exponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  if (exponent >= unitExponent) {
    return shiftLeftUint64(vec2u(0u, significand), exponent - unitExponent);
  }
  return vec2u(0u, significand >> min(unitExponent - max(exponent, 1u), 24u));
}

fn getPointCloudGridWideCoordinate(positionWord: u32, originWord: u32, cellSizeWord: u32) -> f32 {
  // A negative displacement of at least 2^127 cannot reach the grid within a legal cutoff.
  if ((positionWord & 0x80000000u) != 0u) { return -POINT_CLOUD_GRID_OUTSIDE_COORDINATE; }
  let sizeExponent = cellSizeWord >> 23u;
  // At least 2^127 apart, a size below 2^103 places the point past every legal axis.
  if (sizeExponent < ${254 - Math.log2(GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS)}u) {
    return POINT_CLOUD_GRID_OUTSIDE_COORDINATE;
  }
  let sizeSignificand = (cellSizeWord & 0x7fffffu) | 0x800000u;
  // Use the last place of the cell size as the integer unit. The top-binade operand
  // is an integer in these units, so at most one operand has a fractional tail.
  // Dropping that tail preserves the comparison to every integer multiple of the size.
  let displacement = addUint64(
    getPointCloudGridWideUnits(positionWord, sizeExponent),
    getPointCloudGridWideUnits(originWord, sizeExponent)
  );
  // At most 49 bits of displacement and at least 24 bits in the divisor.
  var cell: u32;
  if (displacement.x == 0u) {
    cell = displacement.y / sizeSignificand;
  } else {
    cell = divideUint64ByUint32(displacement, sizeSignificand).quotient.y;
  }
  // Convert only exact cell indices to float32 for the shared membership and window code.
  if (cell > ${GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS}u) { return POINT_CLOUD_GRID_OUTSIDE_COORDINATE; }
  return f32(cell);
}

fn getPointCloudGridAxisCoordinate(position: f32, origin: f32, cellSize: f32, offset: f32) -> f32 {
  let positionWord = bitcast<u32>(position);
  let originWord = bitcast<u32>(origin);
  let cellSizeWord = bitcast<u32>(cellSize);
  let magnitude = max(positionWord & 0x7fffffffu, originWord & 0x7fffffffu);
  // A finite coordinate beyond any admitted axis, including the ICP window's one-cell pad.
  if (magnitude >= 0x7f800000u || cellSizeWord == 0u || cellSizeWord >= 0x7f800000u) {
    return POINT_CLOUD_GRID_OUTSIDE_COORDINATE;
  }

  if (((positionWord ^ originWord) & 0x80000000u) != 0u && magnitude >= 0x7f000000u) {
    // Apply the cutoff through the position-space bound in the window helper. Binning
    // the unshifted position here also retains its exact cell in that window.
    return getPointCloudGridWideCoordinate(positionWord, originWord, cellSizeWord);
  }
  let displacement = (position - origin) + offset;
  let displacementWord = bitcast<u32>(displacement);
  let displacementExponent = (displacementWord & 0x7fffffffu) >> 23u;
  let cellSizeExponent = cellSizeWord >> 23u;
  // This exponent gap guarantees a ratio beyond the grid, even with a
  // subnormal cell size. Stop before any unrepresentably large quotient is formed.
  if (displacementExponent > cellSizeExponent + 26u) {
    return select(
      POINT_CLOUD_GRID_OUTSIDE_COORDINATE,
      -POINT_CLOUD_GRID_OUTSIDE_COORDINATE,
      (displacementWord & 0x80000000u) != 0u
    );
  }
  return getScaledQuotient(displacement, cellSize, 1.0, 0);
}

fn getPointCloudGridCoordinate(position: vec3f, origin: vec3f, cellSize: f32, offset: f32) -> vec3f {
  return vec3f(
    getPointCloudGridAxisCoordinate(position.x, origin.x, cellSize, offset),
    getPointCloudGridAxisCoordinate(position.y, origin.y, cellSize, offset),
    getPointCloudGridAxisCoordinate(position.z, origin.z, cellSize, offset)
  );
}

fn getPointCloudGridMemberCoordinate(position: vec3f, origin: vec3f, cellSize: f32) -> vec3f {
  // A negative quotient can round to zero. Check the lower face in position units first.
  if (any(position < origin)) { return vec3f(-1.0); }
  return getPointCloudGridCoordinate(position, origin, cellSize, 0.0);
}

fn getPointCloudGridWindowCoordinate(position: vec3f, origin: vec3f, cellSize: f32, offset: f32) -> vec3f {
  let relativeBound = getPointCloudGridCoordinate(position, origin, cellSize, offset);
  // Moving the cutoff into position units first preserves a small origin term when the
  // position and cutoff cancel. The rounded sum still bounds every eligible float32
  // target coordinate: no representable target lies strictly between it and the exact sum.
  // The legal cutoff is smaller than the spacing of positions in the top binade.
  let cutoffOffset = select(vec3f(offset), vec3f(0.0), abs(position) >= vec3f(0x1p+127f));
  let cutoffPosition = position + cutoffOffset;
  let cutoffBound = getPointCloudGridCoordinate(cutoffPosition, origin, cellSize, 0.0);
  // Only expand the previous window. ICP still performs its inclusive distance test.
  if (offset < 0.0) { return min(relativeBound, cutoffBound); }
  return max(relativeBound, cutoffBound);
}
`;

const POINT_CLOUD_RASTER_GRID_VALIDITY_WGSL = /* wgsl */ `
fn isUsablePointCloudRasterGrid(origin: vec2f, cellSize: f32) -> bool {
  let cellSizeWord = bitcast<u32>(cellSize);
  return isFiniteValue(origin.x) && isFiniteValue(origin.y) &&
    cellSizeWord != 0u && cellSizeWord < 0x7f800000u;
}
`;

/** Exact raster membership for the binning and point lookup kernels. */
export const POINT_CLOUD_RASTER_CELL_WGSL = /* wgsl */ `
${UINT64_WGSL}
${FOREST_DYADIC_COORDINATES_WGSL}
${POINT_CLOUD_RASTER_GRID_VALIDITY_WGSL}
const POINT_CLOUD_RASTER_OUTSIDE: u32 = 0xffffffffu;

fn getRasterFaceLimb(significand: vec2u, exponent: u32, limb: u32) -> i32 {
  let shift = i32(limb * 16u) - i32(exponent);
  if (shift < -15i || shift >= 64i) { return 0i; }
  if (shift < 0i) { return i32((significand.y << u32(-shift)) & 0xffffu); }
  return i32(shiftRightUint64(significand, u32(shift)).y & 0xffffu);
}

// Compare point - origin - boundary * cellSize to zero as an exact integer in units of 2^-149.
// The cell multiplier is at most 2^24. The product needs at most 48 significand bits, with a
// shift of at most 253 bits. Nineteen 16-bit limbs cover even the largest possible face.
fn isAtOrAboveRasterFace(pointWord: u32, originWord: u32, sizeWord: u32, boundary: u32) -> bool {
  let pointExponent = getWordExponent(pointWord);
  let originExponent = getWordExponent(originWord);
  let sizeExponent = getWordExponent(sizeWord);
  let pointSignificand = getWordSignificand(pointWord);
  let originSignificand = getWordSignificand(originWord);
  let faceProduct = multiplyUint32Wide(getWordSignificand(sizeWord), boundary);
  let pointSign = select(1i, -1i, (pointWord & 0x80000000u) != 0u);
  let originSign = select(-1i, 1i, (originWord & 0x80000000u) != 0u);
  let firstBit = min(sizeExponent, min(
    select(pointExponent, sizeExponent, pointSignificand == 0u),
    select(originExponent, sizeExponent, originSignificand == 0u)));
  let endBit = max(sizeExponent + 48u, max(pointExponent, originExponent) + 24u);
  var carry = 0i;
  for (var limb = firstBit / 16u; limb < 19u; limb++) {
    if (limb * 16u >= endBit) { break; }
    let sum = carry + pointSign * getRasterFaceLimb(vec2u(0u, pointSignificand), pointExponent, limb)
      + originSign * getRasterFaceLimb(vec2u(0u, originSignificand), originExponent, limb)
      - getRasterFaceLimb(faceProduct, sizeExponent, limb);
    // The low 16 bits are the nonnegative residue. The signed carry is floor(sum / 2^16).
    carry = sum >> 16u;
  }
  return carry >= 0i;
}

fn getPointCloudRasterAxisCell(point: f32, origin: f32, cellSize: f32, count: u32) -> u32 {
  let pointWord = bitcast<u32>(point);
  let originWord = bitcast<u32>(origin);
  let sizeWord = bitcast<u32>(cellSize);
  let approximate = getScaledQuotient(point - origin, cellSize, 1.0, 0);
  let candidate = u32(clamp(select(0.0, approximate, isFiniteValue(approximate)), 0.0, f32(count - 1u)));
  if (isAtOrAboveRasterFace(pointWord, originWord, sizeWord, candidate)) {
    if (!isAtOrAboveRasterFace(pointWord, originWord, sizeWord, candidate + 1u)) { return candidate; }
    if (candidate + 1u == count) { return POINT_CLOUD_RASTER_OUTSIDE; }
  } else {
    if (candidate == 0u) { return POINT_CLOUD_RASTER_OUTSIDE; }
    if (isAtOrAboveRasterFace(pointWord, originWord, sizeWord, candidate - 1u)) { return candidate - 1u; }
  }

  // The quotient is only a hint. Search the exact faces if it missed by more than a cell.
  if (!isAtOrAboveRasterFace(pointWord, originWord, sizeWord, 0u) ||
      isAtOrAboveRasterFace(pointWord, originWord, sizeWord, count)) {
    return POINT_CLOUD_RASTER_OUTSIDE;
  }
  var lower = 0u;
  var upper = count;
  for (var step = 0u; step < 24u; step++) {
    if (lower + 1u == upper) { break; }
    let middle = lower + (upper - lower) / 2u;
    if (isAtOrAboveRasterFace(pointWord, originWord, sizeWord, middle)) { lower = middle; }
    else { upper = middle; }
  }
  return lower;
}

fn getExactPointCloudRasterCell(
  position: vec2f, origin: vec2f, cellSize: f32, dimensions: vec2u, south: bool
) -> vec2u {
  if (!isFiniteValue(position.x) || !isFiniteValue(position.y) ||
      !isUsablePointCloudRasterGrid(origin, cellSize)) {
    return vec2u(POINT_CLOUD_RASTER_OUTSIDE);
  }
  let column = getPointCloudRasterAxisCell(position.x, origin.x, cellSize, dimensions.x);
  let northRow = getPointCloudRasterAxisCell(position.y, origin.y, cellSize, dimensions.y);
  if (column == POINT_CLOUD_RASTER_OUTSIDE || northRow == POINT_CLOUD_RASTER_OUTSIDE) {
    return vec2u(POINT_CLOUD_RASTER_OUTSIDE);
  }
  return vec2u(column, select(northRow, dimensions.y - 1u - northRow, south));
}
`;

/**
 * Throws unless a 3-D search grid is usable: origin coordinates finite after float32 conversion,
 * finite cell size, integer axis counts up to
 * `GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS` and an inclusive dimensions product <= GPU_POINT_CLOUD_MAXIMUM_GRID_CELLS = 4,294,967,294.
 * For 2-D raster grids this is width * height <= 4,294,967,294 independently of the
 * 16,777,216-cell axis limit and the device storage-binding byte limit.
 *
 * @param id Contributor ID, for the message.
 * @param name Prop name of the grid, for the message.
 * @param grid Grid to check.
 * @internal
 */
export function validatePointCloudSearchGrid(id: string, name: string, grid: PointCloudGrid): void {
  for (const field of ['origin', 'dimensions'] as const) {
    const tuple = grid[field];
    validateRequirement(
      id,
      Array.isArray(tuple) &&
        tuple.length === 3 &&
        [0, 1, 2].every(index => Object.hasOwn(tuple, index)),
      `${name}.${field} must hold exactly three populated entries`
    );
  }
  validateRequirement(
    id,
    grid.origin.every(value => Number.isFinite(value) && Number.isFinite(Math.fround(value))),
    `${name}.origin coordinates must remain finite when converted to float32`
  );
  for (const [axis, dimension] of grid.dimensions.entries()) {
    validateCapacity(
      id,
      `${name}.dimensions[${axis}]`,
      dimension,
      1,
      GPU_POINT_CLOUD_MAXIMUM_GRID_AXIS_CELLS
    );
  }
  validateFiniteNumber(id, `${name}.cellSize`, grid.cellSize);
  validateRequirement(
    id,
    Math.fround(grid.cellSize) > 0,
    `${name}.cellSize must be positive in float32`
  );
  validateMaximumCount(
    id,
    `${name} cell count`,
    grid.dimensions.reduce((product, value) => product * value, 1),
    GPU_POINT_CLOUD_MAXIMUM_GRID_CELLS
  );
}

/** The row direction of a raster grid: its `rowDirection`, `'south'` when the prop is left out. */
export function getPointCloudRowDirection(grid: {
  rowDirection?: 'north' | 'south';
}): 'north' | 'south' {
  return grid.rowDirection ?? 'south';
}

/** Checks packed input and all grid-index/sort scratch before any resource is declared. */
export function validatePointCloudGridIndexBindings<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  positions: GraphDataView<'float32x3'>,
  dimensions: readonly [number, number, number],
  gridParameters?: GraphDataView<'float32'>
): void {
  validateGraphChunkBindingRanges(graph, id, {positions, gridParameters});
  const cells = dimensions.reduce((product, value) => product * value, 1);
  for (const [name, byteLength] of [
    ['grid cell offsets', (cells + 1) * 4],
    ['grid keys and indices', Math.max(positions.length, 1) * 4],
    // Public GPUSort can choose padded bitonic indices or per-workgroup radix histograms.
    [
      'grid sort scratch',
      Math.max(
        2 ** Math.ceil(Math.log2(Math.max(positions.length, 1))),
        16 * Math.ceil(positions.length / 256),
        1
      ) * 4
    ]
  ] as const)
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      byteLength,
      'reduce the point count or grid dimensions'
    );
}

/**
 * @internal Exact reusable grid index. Raster mode ignores Z only for the cell key; `rowDirection`
 * `'south'` (raster mode only) counts rows down from the top edge. Full-range 3D callers
 * use the returned coordinate source and declarations for both grid construction and queries.
 * Full-range raster callers use exact half-open world-space faces in their sorted keys.
 *
 * This stays a local index because the published `GPUGridIndex` (`@luma.gl/graph/api`) cannot
 * serve the five callers. Missing, to be requested upstream:
 * 1. A cell size. `GPUGridIndex` takes `bounds` and `gridSize` and divides the extent, so cell
 *    edges are `(max - min) / gridSize`, not `origin + k * cellSize` in float32. Point-cloud
 *    results (search cells, SMRF and surface rasters, the `cellIndex == index` check of the raster
 *    kernels) depend on the exact float32 cell of every point.
 * 2. A half-open domain. It accepts points on the upper bound; the callers drop them.
 * 3. Ascending point order inside a cell. IDs within a cell are unspecified (atomic scatter); the
 *    neighbour walk breaks distance ties by row ID and sums floats in cell order, so it needs the
 *    stable sort. The GWR family adds a rank sort for the same reason (`gwr-grid-index.ts`).
 * 4. A 3-D grid over a raster mode that ignores Z, and float32x3 positions with a 2-D grid.
 * 5. Grids above 2^24 cells per axis or with cell offsets larger than the caller's storage
 *    binding are rejected here with a named limit; the published class names none.
 * The published API already accepts caller-owned cellOffsets and objectIds views (plus count
 * and overflow); output access is not a migration blocker. The four semantic differences above
 * are confirmed against the installed 10.0.0-alpha.13 public GPUGridIndex contract and kernels.
 */
export function createPointCloudGridIndex<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  positions: GraphDataView<'float32x3'>,
  grid: PointCloudGrid,
  raster = false,
  rowDirection: 'north' | 'south' = 'north',
  gridParameters?: GraphDataView<'float32'>,
  includeFullFiniteRange = false
) {
  validatePointCloudSearchGrid(id, 'grid', grid);
  validatePointCloudGridParameters(id, gridParameters);
  validatePointCloudGridIndexBindings(graph, id, positions, grid.dimensions, gridParameters);
  const cells = grid.dimensions.reduce((product, value) => product * value, 1);
  const allocate = (name: string, length = positions.length) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const keys = allocate('keys');
  const values = allocate('values');
  const sortedKeys = allocate('sorted-keys');
  const sortedIndices = allocate('sorted-indices');
  const offsets = allocate('offsets', cells + 1);
  const south = raster && rowDirection === 'south';
  const exactRasterCells = raster && includeFullFiniteRange;
  // The legacy raster route matches getPointCloudCellSource for callers that read fractional
  // cell coordinates. Both raster routes reverse the integer north row for southward rows.
  const cellSize = gridParameters ? 'readGridParameters(3u)' : getWGSLFloatLiteral(grid.cellSize);
  const origin2D = gridParameters
    ? 'vec2f(readGridParameters(0u),readGridParameters(1u))'
    : `vec2f(${grid.origin.slice(0, 2).map(getWGSLFloatLiteral).join(',')})`;
  const origin3D = gridParameters
    ? 'vec3f(readGridParameters(0u),readGridParameters(1u),readGridParameters(2u))'
    : `vec3f(${grid.origin.map(getWGSLFloatLiteral).join(',')})`;
  const rasterOffset = `getPointCloudQuotient2(position.xy-${origin2D},${cellSize})`;
  const getCoordinate = (offset?: string) => {
    if (raster) return `vec3f(${rasterOffset},0.0)`;
    if (!includeFullFiniteRange) return `getPointCloudQuotient3(position-${origin3D},${cellSize})`;
    return offset === undefined
      ? `getPointCloudGridMemberCoordinate(position,${origin3D},${cellSize})`
      : `getPointCloudGridWindowCoordinate(position,${origin3D},${cellSize},${offset})`;
  };
  const rasterGridGuard = raster && gridParameters ? POINT_CLOUD_RASTER_GRID_VALIDITY_WGSL : '';
  const declarations = raster
    ? IS_FINITE_VALUE_WGSL + (exactRasterCells ? POINT_CLOUD_RASTER_CELL_WGSL : rasterGridGuard)
    : includeFullFiniteRange
      ? POINT_CLOUD_GRID_COORDINATE_WGSL
      : '';
  const bounds = `vec3f(${grid.dimensions.map(value => `${value}.0`).join(',')})`;
  const inside = `all(coordinate>=vec3f(0.0))&&all(coordinate<${bounds})`;
  const cell = south
    ? `vec3u(u32(floor(coordinate.x)),${grid.dimensions[1] - 1}u-u32(floor(coordinate.y)),u32(floor(coordinate.z)))`
    : 'vec3u(floor(coordinate))';
  // Keep the established cutoff for callers using the legacy 3-D query arithmetic.
  const finitePosition = raster
    ? 'isFiniteValue(position.x)&&isFiniteValue(position.y)&&isFiniteValue(position.z)'
    : includeFullFiniteRange
      ? POINT_CLOUD_FINITE_POSITION_TEST
      : 'all(abs(position)<=vec3f(3.402823e38))';
  const keySource = exactRasterCells
    ? `let position = readPositions(index);
writeValues(index, index);
writeKeys(index, 0xffffffffu);
if (!isFiniteValue(position.z)) { return; }
let cell = getExactPointCloudRasterCell(position.xy, ${origin2D}, ${cellSize},
  vec2u(${grid.dimensions[0]}u, ${grid.dimensions[1]}u), ${south});
if (cell.x != POINT_CLOUD_RASTER_OUTSIDE) { writeKeys(index, cell.y * ${grid.dimensions[0]}u + cell.x); }`
    : rasterGridGuard
      ? `let position=readPositions(index);writeValues(index,index);writeKeys(index,0xffffffffu);
if (!isUsablePointCloudRasterGrid(${origin2D}, ${cellSize})) { return; }
let coordinate=${getCoordinate()};if(${finitePosition}&&${inside}){let cell=${cell};writeKeys(index,(cell.z*${grid.dimensions[1]}u+cell.y)*${grid.dimensions[0]}u+cell.x);}`
      : `let position=readPositions(index);let coordinate=${getCoordinate()};writeValues(index,index);writeKeys(index,0xffffffffu);if(${finitePosition}&&${inside}){let cell=${cell};writeKeys(index,(cell.z*${grid.dimensions[1]}u+cell.y)*${grid.dimensions[0]}u+cell.x);}`;
  const nodes = getPointCloudKernelNodes(graph, {
    id: `${id}-keys`,
    length: positions.length,
    inputs: {positions, ...(gridParameters ? {gridParameters} : {})},
    outputs: {keys, values},
    declarations,
    body: keySource
  });
  nodes.push(
    ...new GPUSort({
      id: `${id}-sort`,
      keys,
      values,
      outputKeys: sortedKeys,
      outputValues: sortedIndices,
      // Reserve a distinct largest masked key for the unchanged 0xffffffff invalid-point sentinel.
      keyBits: Math.ceil(Math.log2(cells + 1))
    }).getCommandNodes(graph)
  );
  nodes.push(
    ...getPointCloudKernelNodes(graph, {
      id: `${id}-offsets`,
      length: cells + 1,
      inputs: {sortedKeys},
      outputs: {offsets},
      body: `var lower=0u;var upper=${positions.length}u;while(lower<upper){let middle=lower+(upper-lower)/2u;if(readSortedKeys(middle)<index){lower=middle+1u;}else{upper=middle;}}writeOffsets(index,lower);`
    })
  );
  return {nodes, sortedKeys, sortedIndices, offsets, getCoordinate, inside, declarations};
}
