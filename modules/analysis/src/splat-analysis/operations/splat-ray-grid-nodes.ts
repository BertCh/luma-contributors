// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';
import {createSaturatedCountScanNodes} from '../../analysis-core/kernels/scan-total';
import {createSortedSegmentOffsetsNode} from '../../analysis-core/kernels/sorted-segment-offsets';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatRayGrid} from './gpu-splat-ray-grid';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {snapshotSplatInputStatus} from './splat-frame-port';
import type {GPUSplatRayGridStatus} from './splat-ray-grid-port';
import type {GPUSplatScene} from './splat-scene';

const OPERATION = 'GPUSplatRayGrid';

/** Three uint32 words per box: first cell, clipped width, cells per clipped x/y plane. @internal */
export const SPLAT_RAY_GRID_BOX_BYTE_LENGTH = 12;

/**
 * Captures and validates the original ray-grid status once. Keep this same snapshot for
 * ownership, alias checks, and binding the accepted loss views.
 *
 * @internal
 */
export function snapshotSplatRayGridStatus(
  id: string,
  status: GPUSplatRayGridStatus
): Readonly<GPUSplatRayGridStatus> {
  validateRequirement(id, status != null, 'rayGrid.status must be given');
  const captured = snapshotSplatInputStatus(
    id,
    'rayGrid.status',
    status,
    ['overflow', 'candidateOverflow', 'unresolvedCount', 'complete'],
    '; use overflow, candidateOverflow, unresolvedCount or complete for ray-grid loss'
  );
  for (const name of ['count', 'requiredCount', 'overflow'] as const) {
    validateRequirement(id, captured[name] !== undefined, `rayGrid.status.${name} must be given`);
  }
  // The shared reader accepts diagnostic views of any format. These named grid tallies are uint32.
  for (const name of ['count', 'requiredCount', 'invalidCount'] as const) {
    const view = captured[name];
    if (view !== undefined)
      validateSinglePackedView(view, ['uint32'], `${id} rayGrid.status.${name}`);
  }
  return captured as Readonly<GPUSplatRayGridStatus>;
}

type RayGridNodeProps = {
  id: string;
  rayGrid: GPUSplatRayGrid['port'];
  scene: Readonly<GPUSplatScene>;
  cellCount: number;
  maximumRowCells: number;
  workingPairCount: number;
};

const RAY_GRID_SETTINGS_WGSL = /* wgsl */ `
fn hasUsableGridSettings() -> bool {
  let originWords = bitcast<vec3u>(vec3f(settings[settingsOffset], settings[settingsOffset + 1u], settings[settingsOffset + 2u]));
  let cellSizeWord = bitcast<u32>(settings[settingsOffset + 3u]);
  let supportSigmaWord = bitcast<u32>(settings[settingsOffset + 4u]);
  // The packer requires a finite float32 reciprocal for cell size. 2^-128
  // has an infinite float32 reciprocal; 0x00200001 is its next float32 value.
  return all((originWords & vec3u(0x7f800000u)) != vec3u(0x7f800000u))
    && cellSizeWord >= 0x00200001u && cellSizeWord < 0x7f800000u
    && supportSigmaWord > 0u && supportSigmaWord < 0x7f800000u;
}
`;

const RAY_GRID_BOX_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
${MULTIPLICATION_ROUNDING_ERROR_WGSL}

fn getGridUnitValue(value: f32, exponentShift: i32) -> f32 {
  if (exponentShift == 0) { return value; }
  let word = bitcast<u32>(value);
  let magnitude = word & 0x7fffffffu;
  if (magnitude < 0x00800000u) {
    let promoted = ldexp(f32(magnitude), exponentShift - 149);
    return select(promoted, -promoted, (word >> 31u) != 0u);
  }
  return ldexp(value, exponentShift);
}

fn getGridSum(first: f32, second: f32) -> vec2f {
  let total = first + second;
  return vec2f(total, getAdditionRoundingError(first, second, total));
}

fn addGridWide(first: vec2f, second: vec2f) -> vec2f {
  let leading = getGridSum(first.x, second.x);
  let trailing = getGridSum(first.y, second.y);
  let remainder = getGridSum(leading.y, trailing.x);
  let total = getGridSum(leading.x, remainder.x);
  return getGridSum(total.x, total.y + (remainder.y + trailing.y));
}

fn getGridProduct(first: f32, second: f32) -> vec2f {
  let product = first * second;
  return vec2f(product, getMultiplicationRoundingError(first, second, product));
}

fn getGridWideSquare(value: vec2f) -> vec2f {
  let square = getGridProduct(value.x, value.x);
  return addGridWide(square, vec2f(2.0 * value.x * value.y, 0.0));
}

fn encodeGridExtent(normalized: vec2f, exponent: i32) -> vec2f {
  if (normalized.x <= 0.0 || !isSplatFinite(normalized.x) || !isSplatFinite(normalized.y)) {
    return vec2f(-1.0, 0.0);
  }
  let parts = frexp(normalized.x);
  let extentExponent = exponent + parts.exp;
  // ldexp may flush a subnormal radius. A negative radius marks numerical loss.
  if (extentExponent < -125 || extentExponent > 128) { return vec2f(-1.0, 0.0); }
  return vec2f(ldexp(parts.fract, extentExponent),
    ldexp(ldexp(normalized.y, -parts.exp), extentExponent));
}

fn getGridAxisAlignedExtent(scale: f32, supportFraction: f32, supportExponent: i32) -> vec2f {
  let parts = frexp(scale);
  return encodeGridExtent(getGridProduct(parts.fract, supportFraction), parts.exp + supportExponent);
}

fn getSupportExtent(
  axis: vec3f, scales: vec3f, supportFraction: f32, supportExponent: i32
) -> vec2f {
  // sqrt(Sigma_kk) is the length of the kth row of R diag(scale).
  // Rescale before squaring to keep the norm finite for very large or small splats.
  let weightedAxis = axis * scales;
  let magnitude = abs(weightedAxis);
  let largest = max(magnitude.x, max(magnitude.y, magnitude.z));
  if (largest < 0x1p-126f || !isSplatFinite(largest)) { return vec2f(-1.0, 0.0); }
  let exponent = frexp(largest).exp;
  let normalized = ldexp(weightedAxis, vec3i(-exponent));
  let weightError = ldexp(vec3f(
    getMultiplicationRoundingError(axis.x, scales.x, weightedAxis.x),
    getMultiplicationRoundingError(axis.y, scales.y, weightedAxis.y),
    getMultiplicationRoundingError(axis.z, scales.z, weightedAxis.z)
  ), vec3i(-exponent));
  let squared = addGridWide(addGridWide(
    getGridWideSquare(vec2f(normalized.x, weightError.x)),
    getGridWideSquare(vec2f(normalized.y, weightError.y))),
    getGridWideSquare(vec2f(normalized.z, weightError.z)));
  let root = sqrt(squared.x);
  // Keep the residual against the squared support when taking the square root.
  // At least one normalized weight has magnitude >= 0.5.
  let rootResidual = addGridWide(squared, -getGridProduct(root, root));
  let rootError = rootResidual.x / (2.0 * root);
  let radius = addGridWide(getGridProduct(root, supportFraction),
    getGridProduct(rootError, supportFraction));
  return encodeGridExtent(radius, exponent + supportExponent);
}

fn getAxisExtent(
  axis: u32, axes: mat3x3f, scales: vec3f, quaternion: vec4u,
  supportFraction: f32, supportExponent: i32
) -> vec2f {
  // A pure coordinate-axis rotation preserves its own axis. An isotropic
  // transverse plane is also invariant. Exact quarter turns swap its scales.
  let nextAxis = (axis + 1u) % 3u;
  let lastAxis = (axis + 2u) % 3u;
  let imaginary = quaternion.yzw;
  if (imaginary[nextAxis] == 0u && imaginary[lastAxis] == 0u) {
    return getGridAxisAlignedExtent(scales[axis], supportFraction, supportExponent);
  }
  if (imaginary[axis] == 0u &&
      (imaginary[nextAxis] == 0u || imaginary[lastAxis] == 0u)) {
    let transverseAxis = select(nextAxis, lastAxis, imaginary[lastAxis] == 0u);
    let rotationAxis = select(lastAxis, nextAxis, imaginary[lastAxis] == 0u);
    if (scales[axis] == scales[transverseAxis] || quaternion.x == 0u) {
      return getGridAxisAlignedExtent(scales[axis], supportFraction, supportExponent);
    }
    if (quaternion.x == imaginary[rotationAxis]) {
      return getGridAxisAlignedExtent(scales[transverseAxis], supportFraction, supportExponent);
    }
  }
  return getSupportExtent(axes[axis], scales, supportFraction, supportExponent);
}

fn isGridWideNegative(value: vec2f) -> bool {
  return value.x < 0.0 || (value.x == 0.0 && value.y < 0.0);
}

fn isFaceBeforePlane(face: f32, correction: vec2f, cellFraction: f32, boundary: u32) -> bool {
  let plane = getGridProduct(f32(boundary), cellFraction);
  let difference = addGridWide(getGridSum(face, -plane.x),
    addGridWide(correction, vec2f(-plane.y, 0.0)));
  return isGridWideNegative(difference);
}

// -2 marks numerical loss, -1 is below the grid and dimension is above it.
fn getFaceCell(
  centre: f32, centreError: f32, signedRadius: vec2f, cellSize: f32, dimension: u32
) -> i32 {
  let distance = getGridSum(centre, signedRadius.x);
  // The correction has its own low part. Keep it separate from the leading
  // face until the cell plane cancels the leading distance.
  let correction = addGridWide(getGridSum(centreError, distance.y), vec2f(signedRadius.y, 0.0));
  let face = addGridWide(vec2f(distance.x, 0.0), correction);
  if (!isSplatFinite(distance.x) || !isSplatFinite(face.x)) { return -2; }
  if (isGridWideNegative(face)) { return -1; }

  // Only reject distances safely past the upper edge. The factor of two
  // protects a face just inside the edge from a separately rounded quotient.
  if (face.x / (2.0 * f32(dimension)) > cellSize) { return i32(dimension); }
  let cell = frexp(cellSize);
  // Work in the cell size's exponent so the boundary product and quotient
  // are bounded even when the grid's scene-space extent would overflow.
  let scaledFace = ldexp(distance.x, -cell.exp);
  let scaledCorrection = ldexp(correction, vec2i(-cell.exp));
  if (!isSplatFinite(scaledFace) || !isSplatFinite(scaledCorrection.x) || !isSplatFinite(scaledCorrection.y)) {
    return -2;
  }
  let candidate = min(u32(ldexp(face.x, -cell.exp) / cell.fract), dimension);
  // The quotient locates the candidate to well within one cell. Compare
  // its two faces with product roundoff to resolve near-integer quotients.
  if (candidate > 0u && isFaceBeforePlane(scaledFace, scaledCorrection, cell.fract, candidate)) {
    return i32(candidate) - 1;
  }
  if (candidate < dimension && !isFaceBeforePlane(scaledFace, scaledCorrection, cell.fract, candidate + 1u)) {
    return i32(candidate) + 1;
  }
  return i32(candidate);
}
`;

/** Builds the box counts, scan, diagnostics, pair expansion, sort and CSR commands. @internal */
export function getSplatRayGridNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: RayGridNodeProps
): GPUCommandNode<Parameters>[] {
  const {id, rayGrid, workingPairCount} = props;
  const {cellOffsets, rowCount, status} = rayGrid;
  // For nonempty scenes the count kernel bounds the storage bindings on
  // this route. For empty scenes the status kernel binds every output scalar.
  const storageBindingCount =
    rowCount > 0
      ? 7 + Number(Boolean(props.scene.mask))
      : 5 +
        Number(Boolean(status.invalidCount)) +
        Number(Boolean(status.unresolvedCount)) +
        Number(Boolean(status.complete));
  validateMaximumCount(
    id,
    rowCount > 0 ? 'count-cells storage bindings' : 'empty status storage bindings',
    storageBindingCount,
    graph.device.limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
  const clearOffsets = () =>
    createFillNode(graph, {
      id: `${id}-clear-cell-offsets`,
      operation: OPERATION,
      view: cellOffsets,
      type: 'u32',
      value: '0u'
    });
  if (rowCount === 0) {
    return [createGridStatusNode(graph, props), clearOffsets()];
  }

  const boxes = createTransientView(graph, `${id}-boxes`, 'uint32x3', rowCount);
  const rowCounts = createTransientView(graph, `${id}-row-counts`, 'uint32', rowCount);
  const rowOffsets = createTransientView(graph, `${id}-row-offsets`, 'uint32', rowCount);
  const unresolvedCount =
    status.unresolvedCount ?? createTransientView(graph, `${id}-unresolved-count`, 'uint32', 1);
  return [
    createBoxCountNode(graph, props, boxes, rowCounts),
    ...createSaturatedCountScanNodes(graph, {
      id: `${id}-scan`,
      operation: OPERATION,
      counts: rowCounts,
      offsets: rowOffsets,
      rowCount,
      total: status.requiredCount
    }),
    ...getGridDiagnosticNodes(graph, props, boxes, unresolvedCount),
    createGridStatusNode(graph, props, unresolvedCount),
    ...(workingPairCount > 0 ? getGridPairNodes(graph, props, boxes, rowOffsets) : [clearOffsets()])
  ];
}

function createBoxCountNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, rayGrid, scene, cellCount, maximumRowCells}: RayGridNodeProps,
  boxes: GraphDataView<'uint32x3'>,
  rowCounts: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-count-cells`,
    operation: OPERATION,
    variant: 'count-cells',
    bindings: [
      getWGSLKernelBinding('positions', scene.positions),
      getWGSLKernelBinding('scales', scene.scales),
      getWGSLKernelBinding('rotations', scene.rotations),
      getWGSLKernelBinding('opacities', scene.opacities),
      getWGSLKernelBinding('settings', rayGrid.parameters),
      ...(scene.mask ? [getWGSLKernelBinding('rowMask', scene.mask)] : []),
      getWGSLKernelBinding('boxes', boxes, 'read_write'),
      getWGSLKernelBinding('rowCounts', rowCounts, 'read_write')
    ],
    invocationCount: rayGrid.rowCount,
    constants: {
      GRID_COLUMNS: rayGrid.dimensions[0],
      GRID_ROWS: rayGrid.dimensions[1],
      GRID_LAYERS: rayGrid.dimensions[2],
      GRID_CELL_COUNT: cellCount,
      MAXIMUM_ROW_CELLS: maximumRowCells
    },
    declarations: `${SPLAT_COVARIANCE_WGSL}
${RAY_GRID_SETTINGS_WGSL}
${RAY_GRID_BOX_WGSL}
override GRID_COLUMNS: u32;
override GRID_ROWS: u32;
override GRID_LAYERS: u32;
override GRID_CELL_COUNT: u32;
override MAXIMUM_ROW_CELLS: u32;`,
    body: `let box = boxesOffset + index * 3u;
  // A first-cell word outside the grid classifies rows whose pair count is zero.
  boxes[box] = GRID_CELL_COUNT;
  rowCounts[rowCountsOffset + index] = 0u;
  ${scene.mask ? 'if (rowMask[rowMaskOffset + index] == 0u) { return; }' : ''}
  let positionWord = positionsOffset + index * 3u;
  let scaleWord = scalesOffset + index * 3u;
  let rotationWord = rotationsOffset + index * 4u;
  let position = vec3f(positions[positionWord], positions[positionWord + 1u], positions[positionWord + 2u]);
  let sceneScale = vec3f(scales[scaleWord], scales[scaleWord + 1u], scales[scaleWord + 2u]);
  let rotation = vec4f(rotations[rotationWord], rotations[rotationWord + 1u], rotations[rotationWord + 2u], rotations[rotationWord + 3u]);
  if (!isSplatRowValid(position, sceneScale, rotation, opacities[opacitiesOffset + index])) {
    boxes[box] = GRID_CELL_COUNT + 1u;
    return;
  }
  if (!hasUsableGridSettings()) { return; }
  // For an orthogonal row some rotation coefficient has magnitude >= 1/sqrt(3).
  // Promote scales below 2^-102 so rotation cannot flush terms large enough
  // to change the norm, unless another scale would overflow the exponent shift.
  let scaleWords = bitcast<vec3u>(sceneScale);
  let scaleShift = select(0, 24, any(scaleWords < vec3u(0x0c800000u)));
  if (scaleShift != 0 && any(scaleWords >= vec3u(0x73800000u))) {
    boxes[box] = GRID_CELL_COUNT + 2u;
    return;
  }
  let scale = vec3f(
    getGridUnitValue(sceneScale.x, scaleShift),
    getGridUnitValue(sceneScale.y, scaleShift),
    getGridUnitValue(sceneScale.z, scaleShift)
  );
  let packedCellSize = settings[settingsOffset + 3u];
  let packedSupportSigma = settings[settingsOffset + 4u];
  let supportWord = bitcast<u32>(packedSupportSigma);
  let supportIsSubnormal = supportWord < 0x00800000u;
  let support = frexp(select(packedSupportSigma, f32(supportWord), supportIsSubnormal));
  // Promote the working length unit for very small grids so subnormal scene distances
  // survive the bounds calculations. The threshold is 2^-102 (24 exponents above 2^-126).
  let unitShift = select(0, 24, bitcast<u32>(packedCellSize) < 0x0c800000u);
  let supportExponent = support.exp + select(0, -149, supportIsSubnormal) + unitShift - scaleShift;
  let cellSize = getGridUnitValue(packedCellSize, unitShift);
  let origin = vec3f(
    getGridUnitValue(settings[settingsOffset], unitShift),
    getGridUnitValue(settings[settingsOffset + 1u], unitShift),
    getGridUnitValue(settings[settingsOffset + 2u], unitShift)
  );
  let workingPosition = vec3f(
    getGridUnitValue(position.x, unitShift),
    getGridUnitValue(position.y, unitShift),
    getGridUnitValue(position.z, unitShift)
  );
  let centre = workingPosition - origin;
  let centreError = vec3f(
    getAdditionRoundingError(workingPosition.x, -origin.x, centre.x),
    getAdditionRoundingError(workingPosition.y, -origin.y, centre.y),
    getAdditionRoundingError(workingPosition.z, -origin.z, centre.z)
  );
  let isSphere = all(scaleWords == vec3u(scaleWords.x));
  let quaternion = bitcast<vec4u>(rotation) & vec4u(0x7fffffffu);
  var axes: mat3x3f;
  if (!isSphere) { axes = transpose(getSplatRotationMatrix(rotation)); }
  let dimensionWords = vec3u(GRID_COLUMNS, GRID_ROWS, GRID_LAYERS);
  var lower: vec3i;
  var upper: vec3i;
  // Three scene axes, independent of scene size and grid dimensions.
  for (var axis = 0u; axis < 3u; axis++) {
    var radius: vec2f;
    if (isSphere) {
      radius = getGridAxisAlignedExtent(scale[axis], support.fract, supportExponent);
    } else {
      radius = getAxisExtent(axis, axes, scale, quaternion, support.fract, supportExponent);
    }
    if (radius.x < 0.0) {
      boxes[box] = GRID_CELL_COUNT + 2u;
      return;
    }
    lower[axis] = getFaceCell(centre[axis], centreError[axis], -radius, cellSize, dimensionWords[axis]);
    upper[axis] = getFaceCell(centre[axis], centreError[axis], radius, cellSize, dimensionWords[axis]);
  }
  if (any(lower == vec3i(-2)) || any(upper == vec3i(-2))) {
    boxes[box] = GRID_CELL_COUNT + 2u;
    return;
  }
  let dimensions = vec3i(dimensionWords);
  if (any(upper < vec3i(0)) || any(lower >= dimensions)) { return; }
  let minimum = vec3u(max(lower, vec3i(0)));
  let maximum = vec3u(min(dimensions - vec3i(1), upper));
  // Reversed bounds signal inconsistent geometry, not a wrapping uint32 extent.
  if (any(maximum < minimum)) {
    boxes[box] = GRID_CELL_COUNT + 2u;
    return;
  }
  let extent = maximum - minimum + vec3u(1u);
  let planeCells = extent.x * extent.y;
  let boxCells = planeCells * extent.z;
  if (boxCells > MAXIMUM_ROW_CELLS) {
    boxes[box] = GRID_CELL_COUNT + 2u;
    return;
  }
  boxes[box] = minimum.x + GRID_COLUMNS * (minimum.y + GRID_ROWS * minimum.z);
  boxes[box + 1u] = extent.x;
  boxes[box + 2u] = planeCells;
  rowCounts[rowCountsOffset + index] = boxCells;`
  });
}

function getGridDiagnosticNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, cellCount, rayGrid}: RayGridNodeProps,
  boxes: GraphDataView<'uint32x3'>,
  unresolvedCount: GraphDataView<'uint32'>
): GPUCommandNode<Parameters>[] {
  const {rowCount, status} = rayGrid;
  const unresolvedRows = createTransientView(graph, `${id}-unresolved-rows`, 'uint32', rowCount);
  const invalidRows = status.invalidCount
    ? createTransientView(graph, `${id}-invalid-rows`, 'uint32', rowCount)
    : undefined;
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-diagnostics`,
      operation: OPERATION,
      variant: 'diagnostics',
      bindings: [
        getWGSLKernelBinding('boxes', boxes),
        getWGSLKernelBinding('unresolvedRows', unresolvedRows, 'read_write'),
        ...(invalidRows ? [getWGSLKernelBinding('invalidRows', invalidRows, 'read_write')] : [])
      ],
      invocationCount: rowCount,
      declarations: 'override GRID_CELL_COUNT: u32;',
      constants: {GRID_CELL_COUNT: cellCount},
      body: `let firstCell = boxes[boxesOffset + index * 3u];
  unresolvedRows[unresolvedRowsOffset + index] = select(0u, 1u, firstCell == GRID_CELL_COUNT + 2u);
  ${invalidRows ? 'invalidRows[invalidRowsOffset + index] = select(0u, 1u, firstCell == GRID_CELL_COUNT + 1u);' : ''}`
    }),
    ...new GPUReduction({
      id: `${id}-unresolved-count`,
      operation: 'sum',
      input: unresolvedRows,
      output: unresolvedCount
    }).getCommandNodes(graph),
    ...(status.invalidCount && invalidRows
      ? new GPUReduction({
          id: `${id}-invalid-count`,
          operation: 'sum',
          input: invalidRows,
          output: status.invalidCount
        }).getCommandNodes(graph)
      : [])
  ];
}

function createGridStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, rayGrid}: RayGridNodeProps,
  unresolvedCount?: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const {sceneRows, status} = rayGrid;
  return createWGSLKernelNode(graph, {
    id: `${id}-status`,
    operation: OPERATION,
    variant: 'status',
    bindings: [
      getWGSLKernelBinding('settings', rayGrid.parameters),
      getWGSLKernelBinding('count', status.count, 'read_write'),
      getWGSLKernelBinding(
        'requiredCount',
        status.requiredCount,
        unresolvedCount ? 'read' : 'read_write'
      ),
      getWGSLKernelBinding('overflow', status.overflow, 'read_write'),
      getWGSLKernelBinding('candidateOverflow', status.candidateOverflow, 'read_write'),
      ...(unresolvedCount ? [getWGSLKernelBinding('unresolvedCount', unresolvedCount)] : []),
      ...(!unresolvedCount && status.unresolvedCount
        ? [getWGSLKernelBinding('unresolvedCount', status.unresolvedCount, 'read_write')]
        : []),
      ...(!unresolvedCount && status.invalidCount
        ? [getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write')]
        : []),
      ...(status.complete ? [getWGSLKernelBinding('complete', status.complete, 'read_write')] : [])
    ],
    invocationCount: 1,
    declarations: `${RAY_GRID_SETTINGS_WGSL}
override PAIR_CAPACITY: u32;`,
    constants: {PAIR_CAPACITY: sceneRows.length},
    body: `${
      unresolvedCount
        ? 'let required = requiredCount[requiredCountOffset];\n  let unresolved = unresolvedCount[unresolvedCountOffset];'
        : `let required = 0u;
  let unresolved = 0u;
  requiredCount[requiredCountOffset] = 0u;
  ${status.unresolvedCount ? 'unresolvedCount[unresolvedCountOffset] = 0u;' : ''}
  ${status.invalidCount ? 'invalidCount[invalidCountOffset] = 0u;' : ''}`
    }
  let lostCandidates = unresolved > 0u || !hasUsableGridSettings();
  let lostPairs = required > PAIR_CAPACITY;
  count[countOffset] = min(required, PAIR_CAPACITY);
  overflow[overflowOffset] = select(0u, 1u, lostPairs);
  candidateOverflow[candidateOverflowOffset] = select(0u, 1u, lostCandidates);
  ${status.complete ? 'complete[completeOffset] = select(0u, 1u, !lostPairs && !lostCandidates);' : ''}`
  });
}

function getGridPairNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, rayGrid, cellCount, workingPairCount}: RayGridNodeProps,
  boxes: GraphDataView<'uint32x3'>,
  rowOffsets: GraphDataView<'uint32'>
): GPUCommandNode<Parameters>[] {
  const createPairColumn = (name: string) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', workingPairCount);
  const cellKeys = createPairColumn('cell-keys');
  const sourceRows = createPairColumn('source-rows');
  const sortedKeys = createPairColumn('sorted-keys');
  const sortedRows = createPairColumn('sorted-rows');
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-expand-pairs`,
      operation: OPERATION,
      variant: 'expand-pairs',
      bindings: [
        getWGSLKernelBinding('pairCount', rayGrid.status.count),
        getWGSLKernelBinding('boxes', boxes),
        getWGSLKernelBinding('rowOffsets', rowOffsets),
        getWGSLKernelBinding('cellKeys', cellKeys, 'read_write'),
        getWGSLKernelBinding('sourceRows', sourceRows, 'read_write')
      ],
      invocationCount: workingPairCount,
      constants: {
        SCENE_ROWS: rayGrid.rowCount,
        GRID_COLUMNS: rayGrid.dimensions[0],
        GRID_PLANE: rayGrid.dimensions[0] * rayGrid.dimensions[1],
        GRID_CELL_COUNT: cellCount
      },
      declarations: `${getBinarySearchWGSL('rowOffsets')}
override SCENE_ROWS: u32;
override GRID_COLUMNS: u32;
override GRID_PLANE: u32;
override GRID_CELL_COUNT: u32;`,
      body: `if (index >= pairCount[pairCountOffset]) {
    cellKeys[cellKeysOffset + index] = GRID_CELL_COUNT;
    sourceRows[sourceRowsOffset + index] = 0u;
    return;
  }
  // Upper bound skips zero-count rows sharing the next nonempty row's offset.
  let row = upperBoundRowOffsets(0u, SCENE_ROWS, index) - 1u;
  let localSlot = index - rowOffsets[rowOffsetsOffset + row];
  let box = boxesOffset + row * 3u;
  let width = boxes[box + 1u];
  let planeCells = boxes[box + 2u];
  let planeSlot = localSlot % planeCells;
  let cell = boxes[box] + planeSlot % width + GRID_COLUMNS * (planeSlot / width) +
    GRID_PLANE * (localSlot / planeCells);
  cellKeys[cellKeysOffset + index] = cell;
  sourceRows[sourceRowsOffset + index] = row;`
    }),
    // The expansion starts in ascending scene row order. Stable sorting preserves
    // that order within every cell without a separate scene-row key.
    ...new GPUSort({
      id: `${id}-pair-sort`,
      keys: cellKeys,
      values: sourceRows,
      outputKeys: sortedKeys,
      outputValues: sortedRows,
      keyBits: 32 - Math.clz32(cellCount)
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-pairs`,
      operation: OPERATION,
      variant: 'publish-pairs',
      bindings: [
        getWGSLKernelBinding('count', rayGrid.status.count),
        getWGSLKernelBinding('sortedRows', sortedRows),
        getWGSLKernelBinding('sceneRows', rayGrid.sceneRows, 'read_write')
      ],
      invocationCount: workingPairCount,
      body: `if (index < count[countOffset]) {
    sceneRows[sceneRowsOffset + index] = sortedRows[sortedRowsOffset + index];
  }`
    }),
    createSortedSegmentOffsetsNode(graph, {
      id: `${id}-cell-offsets`,
      operation: OPERATION,
      segmentCount: cellCount,
      sortedKeys,
      segmentOffsets: rayGrid.cellOffsets
    })
  ];
}
