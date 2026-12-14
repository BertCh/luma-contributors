// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding as binding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createRasterCountNodes} from '../remote-sensing/raster-kernel-utils';
import {GPURasterSpectralPoisson} from '../spectral-poisson/index';
import type {GPURasterTerrainWindProps} from './gpu-raster-terrain-wind';
import {
  MAXIMUM_TERRAIN_WIND_INPUT_MAGNITUDE,
  MAXIMUM_TERRAIN_WIND_POTENTIAL_MAGNITUDE,
  MINIMUM_TERRAIN_WIND_DEPTH,
  TERRAIN_WIND_ABSOLUTE_DIVERGENCE_TOLERANCE,
  TERRAIN_WIND_RELATIVE_DIVERGENCE_TOLERANCE,
  TERRAIN_WIND_GEOMETRY_SLOT as SLOT
} from './terrain-wind-parameters';

const OPERATION = 'GPURasterTerrainWind';
/** Geometry upload, reset, prepare, two count nodes, forcing, correction, residual, status, publish. */
export const TERRAIN_WIND_NODE_COUNT = 10;
/** The publication pass binds two scratch fields, one status word and five raster outputs. */
export const TERRAIN_WIND_MAXIMUM_STORAGE_BINDINGS = 8;

const FACE_NEIGHBORS_WGSL = /* wgsl */ `
fn nextColumn(cell: u32) -> u32 {
  let column = cell % WIDTH;
  return cell - column + (column + 1u) % WIDTH;
}
fn previousColumn(cell: u32) -> u32 {
  let column = cell % WIDTH;
  return cell - column + (column + WIDTH - 1u) % WIDTH;
}
fn nextRow(cell: u32) -> u32 {
  return (cell + WIDTH) % CELL_COUNT;
}
fn previousRow(cell: u32) -> u32 {
  return (cell + CELL_COUNT - WIDTH) % CELL_COUNT;
}
fn getColumnFaceFlux(owner: u32) -> f32 {
  return 0.5 * prepared[preparedOffset + owner * 3u + 1u] +
    0.5 * prepared[preparedOffset + nextColumn(owner) * 3u + 1u];
}
fn getRowFaceFlux(owner: u32) -> f32 {
  return 0.5 * prepared[preparedOffset + owner * 3u + 2u] +
    0.5 * prepared[preparedOffset + nextRow(owner) * 3u + 2u];
}
`;

export function getTerrainWindNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPURasterTerrainWindProps,
  geometryValues: Float32Array
): readonly GPUCommandNode<Parameters>[] {
  const {grid, elevation, velocity, parameters, output} = props;
  const {width, height} = grid;
  const cellCount = width * height;
  const scratch = <Format extends 'float32' | 'uint32'>(
    suffix: string,
    format: Format,
    length: number
  ) => createContributorTransientView(graph, `${id}-internal-${suffix}`, format, length);
  // Per cell: thickness, provisional cell flux in the column and row directions.
  const prepared = scratch('prepared', 'float32', 3 * cellCount);
  // Per cell: outgoing column/row discharges, then the centered world x/y velocity.
  const projected = scratch('projected', 'float32', 4 * cellCount);
  const inputValidity = scratch('input-validity', 'uint32', cellCount);
  const forcing = scratch('forcing', 'float32', cellCount);
  const potential = scratch('potential', 'float32', cellCount);
  const potentialValidity = scratch('potential-validity', 'uint32', cellCount);
  const solverComplete = scratch('solver-complete', 'uint32', 1);
  const projectionFailure = scratch('projection-failure', 'uint32', 1);
  const geometry = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-internal-geometry`,
    geometryValues
  );
  const alpha = graph.createDataView(geometry.parameters.buffer, {
    format: 'float32',
    byteOffset: geometry.parameters.byteOffset + SLOT.poissonAlpha * Float32Array.BYTES_PER_ELEMENT,
    length: 1
  });
  const solveNodes = new GPURasterSpectralPoisson({
    id: `${id}-internal-poisson`,
    grid,
    boundary: 'periodic',
    input: {
      id: 'negative-flux-divergence',
      format: 'float32',
      storage: {kind: 'buffer', values: forcing},
      validity: inputValidity
    },
    parameters: alpha,
    output: {values: potential, validity: potentialValidity, status: {complete: solverComplete}}
  }).getCommandNodes(graph);

  // Use the same integer cell count as the scratch views. wgsl_reflect folds the product as f32.
  const topology = /* wgsl */ `
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const CELL_COUNT: u32 = ${cellCount}u;
`;
  const node = (suffix: string, options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) =>
    createWGSLKernelNode(graph, {id: `${id}-${suffix}`, operation: OPERATION, ...options});
  return [
    ...geometry.nodes,
    createFillNode(graph, {
      id: `${id}-reset-projection-failure`,
      operation: OPERATION,
      view: projectionFailure,
      type: 'u32',
      value: '0u'
    }),
    node('prepare', {
      invocationCount: cellCount,
      bindings: [
        binding('sourceElevation', elevation.storage.values),
        binding('ambientVelocity', velocity),
        binding('settings', parameters),
        binding('geometry', geometry.parameters),
        binding('prepared', prepared, 'read_write'),
        binding('inputValidity', inputValidity, 'read_write'),
        ...(elevation.validity ? [binding('elevationValidity', elevation.validity)] : [])
      ],
      declarations: IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
let rawElevation = sourceElevation[sourceElevationOffset + index];
let noData = geometry[geometryOffset + ${SLOT.elevationNoData}u];
let upperSurface = settings[settingsOffset];
let worldVelocity = vec2f(
  ambientVelocity[ambientVelocityOffset + index * 2u],
  ambientVelocity[ambientVelocityOffset + index * 2u + 1u]
);
let columnDirection = vec2f(
  geometry[geometryOffset + ${SLOT.columnDirection}u],
  geometry[geometryOffset + ${SLOT.columnDirection + 1}u]
);
let rowDirection = vec2f(
  geometry[geometryOffset + ${SLOT.rowDirection}u],
  geometry[geometryOffset + ${SLOT.rowDirection + 1}u]
);
let magnitudeLimit = ${MAXIMUM_TERRAIN_WIND_INPUT_MAGNITUDE}f;
var valid = isFiniteValue(rawElevation) && !(isFiniteValue(noData) && rawElevation == noData) &&
  isFiniteValue(upperSurface) && isFiniteValue(worldVelocity.x) && isFiniteValue(worldVelocity.y) &&
  abs(rawElevation) <= magnitudeLimit && abs(upperSurface) <= magnitudeLimit &&
  all(abs(worldVelocity) <= vec2f(magnitudeLimit))
  ${elevation.validity ? '&& elevationValidity[elevationValidityOffset + index] != 0u' : ''};
var depth = 0.0;
var columnFlux = 0.0;
var rowFlux = 0.0;
if (valid) {
  // Calibration words are bounded on the host. These guards keep every product in range before
  // it executes, including the flux products after the calibrated depth check.
  let terrainElevation = rawElevation * geometry[geometryOffset + ${SLOT.elevationScale}u] +
    geometry[geometryOffset + ${SLOT.elevationOffset}u];
  let thickness = upperSurface - terrainElevation;
  valid = thickness >= ${MINIMUM_TERRAIN_WIND_DEPTH}f && thickness <= magnitudeLimit;
  if (valid) {
    depth = thickness;
    columnFlux = depth * dot(worldVelocity, columnDirection);
    rowFlux = depth * dot(worldVelocity, rowDirection);
  }
}
let address = preparedOffset + index * 3u;
prepared[address] = depth;
prepared[address + 1u] = columnFlux;
prepared[address + 2u] = rowFlux;
inputValidity[inputValidityOffset + index] = u32(valid);
`
    }),
    ...createRasterCountNodes(graph, {
      id: `${id}-invalid-input`,
      operation: OPERATION,
      values: inputValidity,
      count: cellCount,
      condition: 'value == 0u',
      output: output.status.invalidCount
    }),
    node('forcing', {
      invocationCount: cellCount,
      bindings: [
        binding('prepared', prepared),
        binding('geometry', geometry.parameters),
        binding('forcing', forcing, 'read_write')
      ],
      declarations: topology + FACE_NEIGHBORS_WGSL,
      body: /* wgsl */ `
let columnSpacing = geometry[geometryOffset + ${SLOT.columnSpacing}u];
let rowSpacing = geometry[geometryOffset + ${SLOT.rowSpacing}u];
let columnDifference = getColumnFaceFlux(index) - getColumnFaceFlux(previousColumn(index));
let rowDifference = getRowFaceFlux(index) - getRowFaceFlux(previousRow(index));
// D(G(potential)) is laplacian(potential), so the positive-definite solve takes -D(flux).
forcing[forcingOffset + index] = -(columnDifference / columnSpacing + rowDifference / rowSpacing);
`
    }),
    ...solveNodes,
    node('project', {
      invocationCount: cellCount,
      bindings: [
        binding('prepared', prepared),
        binding('potential', potential),
        binding('geometry', geometry.parameters),
        binding('solverComplete', solverComplete),
        binding('projected', projected, 'read_write'),
        binding('projectionFailure', projectionFailure, 'atomic')
      ],
      declarations:
        topology +
        FACE_NEIGHBORS_WGSL +
        IS_FINITE_VALUE_WGSL +
        /* wgsl */ `
fn writeProjected(address: u32, values: vec4f) {
  projected[address] = values.x;
  projected[address + 1u] = values.y;
  projected[address + 2u] = values.z;
  projected[address + 3u] = values.w;
}
`,
      body: /* wgsl */ `
let address = projectedOffset + index * 4u;
if (solverComplete[solverCompleteOffset] == 0u) {
  writeProjected(address, vec4f(0.0));
  return;
}
let centerPotential = potential[potentialOffset + index];
let neighborPotential = vec4f(
  potential[potentialOffset + nextColumn(index)],
  potential[potentialOffset + previousColumn(index)],
  potential[potentialOffset + nextRow(index)],
  potential[potentialOffset + previousRow(index)]
);
let potentialLimit = ${MAXIMUM_TERRAIN_WIND_POTENTIAL_MAGNITUDE}f;
if (!(abs(centerPotential) <= potentialLimit && all(abs(neighborPotential) <= vec4f(potentialLimit)))) {
  atomicOr(&projectionFailure[projectionFailureOffset], 1u);
  writeProjected(address, vec4f(0.0));
  return;
}
let columnSpacing = geometry[geometryOffset + ${SLOT.columnSpacing}u];
let rowSpacing = geometry[geometryOffset + ${SLOT.rowSpacing}u];
// Potential differences are at most 2^71. Spacing >= 2^-20 leaves gradient magnitude at most
// 2^91. Corrected flux stays below 2^92, with headroom for the final spacing and depth factors.
let eastFlux = getColumnFaceFlux(index) - (neighborPotential.x - centerPotential) / columnSpacing;
let westFlux = getColumnFaceFlux(previousColumn(index)) -
  (centerPotential - neighborPotential.y) / columnSpacing;
let southFlux = getRowFaceFlux(index) - (neighborPotential.z - centerPotential) / rowSpacing;
let northFlux = getRowFaceFlux(previousRow(index)) -
  (centerPotential - neighborPotential.w) / rowSpacing;
let depth = prepared[preparedOffset + index * 3u];
let columnVelocity = (0.5 * westFlux + 0.5 * eastFlux) / depth;
let rowVelocity = (0.5 * northFlux + 0.5 * southFlux) / depth;
let columnDirection = vec2f(
  geometry[geometryOffset + ${SLOT.columnDirection}u],
  geometry[geometryOffset + ${SLOT.columnDirection + 1}u]
);
let rowDirection = vec2f(
  geometry[geometryOffset + ${SLOT.rowDirection}u],
  geometry[geometryOffset + ${SLOT.rowDirection + 1}u]
);
let worldVelocity = columnVelocity * columnDirection + rowVelocity * rowDirection;
let columnDischarge = eastFlux * rowSpacing;
let rowDischarge = southFlux * columnSpacing;
if (!(isFiniteValue(columnDischarge) && isFiniteValue(rowDischarge) &&
      isFiniteValue(worldVelocity.x) && isFiniteValue(worldVelocity.y))) {
  atomicOr(&projectionFailure[projectionFailureOffset], 1u);
}
writeProjected(address, vec4f(columnDischarge, rowDischarge, worldVelocity));
`
    }),
    node('check-divergence', {
      invocationCount: cellCount,
      bindings: [
        binding('prepared', prepared),
        binding('projected', projected),
        binding('geometry', geometry.parameters),
        binding('projectionFailure', projectionFailure, 'atomic')
      ],
      declarations: topology + FACE_NEIGHBORS_WGSL,
      body: /* wgsl */ `
let westCell = previousColumn(index);
let northCell = previousRow(index);
let east = projected[projectedOffset + index * 4u];
let west = projected[projectedOffset + westCell * 4u];
let south = projected[projectedOffset + index * 4u + 1u];
let north = projected[projectedOffset + northCell * 4u + 1u];
let columnSpacing = geometry[geometryOffset + ${SLOT.columnSpacing}u];
let rowSpacing = geometry[geometryOffset + ${SLOT.rowSpacing}u];
let area = columnSpacing * rowSpacing;
// Use the same rounded discharge words that publication copies to the caller.
let residual = abs((east - west) + (south - north)) / area;
let projectedScale = (abs(east) + abs(west) + abs(south) + abs(north)) / area;
let provisionalScale =
  (abs(getColumnFaceFlux(index)) + abs(getColumnFaceFlux(westCell))) / columnSpacing +
  (abs(getRowFaceFlux(index)) + abs(getRowFaceFlux(northCell))) / rowSpacing;
let tolerance = ${TERRAIN_WIND_ABSOLUTE_DIVERGENCE_TOLERANCE}f +
  ${TERRAIN_WIND_RELATIVE_DIVERGENCE_TOLERANCE}f * max(provisionalScale, projectedScale);
if (!(residual <= tolerance)) {
  atomicOr(&projectionFailure[projectionFailureOffset], 1u);
}
`
    }),
    node('status', {
      invocationCount: 1,
      bindings: [
        binding('solverComplete', solverComplete),
        binding('projectionFailure', projectionFailure),
        binding('completed', output.status.complete, 'read_write')
      ],
      body: /* wgsl */ `
completed[completedOffset] = u32(solverComplete[solverCompleteOffset] != 0u &&
  projectionFailure[projectionFailureOffset] == 0u);
`
    }),
    node('publish', {
      invocationCount: cellCount,
      bindings: [
        binding('completed', output.status.complete),
        binding('prepared', prepared),
        binding('projected', projected),
        binding('depthOut', output.depth, 'read_write'),
        binding('velocityOut', output.velocity, 'read_write'),
        binding('columnDischargeOut', output.faceDischargeX, 'read_write'),
        binding('rowDischargeOut', output.faceDischargeY, 'read_write'),
        binding('validityOut', output.validity, 'read_write')
      ],
      declarations: topology + GET_NAN_WGSL,
      body: /* wgsl */ `
let valid = completed[completedOffset] != 0u;
let missing = getNaN();
let address = projectedOffset + index * 4u;
let columnDischarge = select(missing, projected[address], valid);
let rowDischarge = select(missing, projected[address + 1u], valid);
let column = index % WIDTH;
let row = index / WIDTH;
let columnFaceBase = columnDischargeOutOffset + row * (WIDTH + 1u);
columnDischargeOut[columnFaceBase + column + 1u] = columnDischarge;
rowDischargeOut[rowDischargeOutOffset + index + WIDTH] = rowDischarge;
// The last cell owns both copies of the seam face. No two invocations write the same word.
if (column == WIDTH - 1u) {
  columnDischargeOut[columnFaceBase] = columnDischarge;
}
if (row == HEIGHT - 1u) {
  rowDischargeOut[rowDischargeOutOffset + column] = rowDischarge;
}
depthOut[depthOutOffset + index] = select(missing, prepared[preparedOffset + index * 3u], valid);
velocityOut[velocityOutOffset + index * 2u] = select(missing, projected[address + 2u], valid);
velocityOut[velocityOutOffset + index * 2u + 1u] = select(missing, projected[address + 3u], valid);
validityOut[validityOutOffset + index] = u32(valid);
`
    })
  ];
}
