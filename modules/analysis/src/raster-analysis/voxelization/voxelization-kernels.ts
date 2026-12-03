// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {VOXEL_GRID_COMPARISON_WGSL} from './voxelization-predicates-wgsl';
import type {GPUVolumeVoxelizationOutput} from './gpu-volume-voxelization';
import {
  GPU_VOLUME_VOXELIZATION_MAXIMUM_LOCAL_COORDINATE,
  type GPUVolumeVoxelizationGrid
} from './voxelization-parameters';

export const VOLUME_VOXELIZATION_OPERATION = 'GPUVolumeVoxelization';

export const VOLUME_GRID_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn isFinitePosition(position: vec3f) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y) && isFiniteValue(position.z);
}
fn getOrigin() -> vec3f {
  return vec3f(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u]);
}
fn getVoxelSize() -> f32 {
  return parameters[parametersOffset + 3u];
}
`;

export const VOLUME_LOCAL_POSITION_WGSL = /* wgsl */ `
${VOLUME_GRID_WGSL}
${VOXEL_GRID_COMPARISON_WGSL}
const MAXIMUM_LOCAL_COORDINATE: f32 = ${GPU_VOLUME_VOXELIZATION_MAXIMUM_LOCAL_COORDINATE}.0;
struct LocalVoxelPosition {
  coordinates: vec3f,
  valid: bool,
}
fn isWithinLocalVoxelBounds(position: vec3f) -> bool {
  if (!isFinitePosition(position)) { return false; }
  let origin = getOrigin();
  let size = getVoxelSize();
  for (var axis = 0u; axis < 3u; axis++) {
    if (compareVoxelPlane(position[axis], origin[axis], size, MAXIMUM_LOCAL_COORDINATE) > 0 ||
        compareVoxelPlane(position[axis], origin[axis], size, -MAXIMUM_LOCAL_COORDINATE) < 0) {
      return false;
    }
  }
  return true;
}
fn halveLargeOperand(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  if ((bits & 0x7fffffffu) >= 0x01000000u) {
    // Adjust the exponent by bits to preserve the half-scale before subtracting.
    return bitcast<f32>(bits - 0x00800000u);
  }
  return 0.5 * value;
}
fn getLocalVoxelPosition(position: vec3f) -> LocalVoxelPosition {
  if (!isWithinLocalVoxelBounds(position)) { return LocalVoxelPosition(vec3f(0.0), false); }
  let origin = getOrigin();
  let size = getVoxelSize();
  var normalized = vec3f(0.0);
  for (var axis = 0u; axis < 3u; axis++) {
    let coordinate = position[axis];
    let corner = origin[axis];
    // The guard bounds the quotient. Only large opposite-sign subtraction can overflow.
    let oppositeSigns = ((bitcast<u32>(coordinate) ^ bitcast<u32>(corner)) >> 31u) != 0u;
    if (corner == 0.0 && size == 1.0) {
      normalized[axis] = coordinate;
    } else if (oppositeSigns && max(abs(coordinate), abs(corner)) > 8.50705917e37) {
      normalized[axis] = (halveLargeOperand(coordinate) - halveLargeOperand(corner)) / halveLargeOperand(size);
    } else {
      normalized[axis] = (coordinate - corner) / size;
    }
  }
  return LocalVoxelPosition(normalized, true);
}
`;

export const VOLUME_DIMENSIONS_WGSL = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override DEPTH: u32;
fn getVolumeIndex(cell: vec3u) -> u32 {
  return cell.x + WIDTH * (cell.y + HEIGHT * cell.z);
}
`;

export const VOLUME_MARK_OCCUPANCY_WGSL = /* wgsl */ `
fn markOccupied(voxel: u32) {
  atomicOr(&occupancy[occupancyOffset + voxel / 32u], 1u << (voxel % 32u));
}
`;

export function getVolumeDimensions(grid: GPUVolumeVoxelizationGrid) {
  const [width, height, depth] = grid.dimensions;
  return {WIDTH: width, HEIGHT: height, DEPTH: depth};
}

// Diagnostics words: invalid rows, candidate overflow, invalid placement, unsafe offset/XY data.
export function createVolumeDiagnostics<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPUVolumeVoxelizationGrid
) {
  const diagnostics = createTransientView(graph, `${id}-diagnostics`, 'uint32', 4);
  const reset = createWGSLKernelNode(graph, {
    id: `${id}-reset-diagnostics`,
    operation: VOLUME_VOXELIZATION_OPERATION,
    variant: 'reset-diagnostics',
    bindings: [
      getWGSLKernelBinding('parameters', grid.parameters),
      getWGSLKernelBinding('diagnostics', diagnostics, 'read_write')
    ],
    invocationCount: 1,
    declarations: VOLUME_GRID_WGSL,
    body: `let size = getVoxelSize();
  let sizeWord = bitcast<u32>(size);
  let validPlacement = isFinitePosition(getOrigin()) && sizeWord >= 0x00800000u && sizeWord < 0x7f800000u;
  diagnostics[diagnosticsOffset] = 0u;
  diagnostics[diagnosticsOffset + 1u] = 0u;
  diagnostics[diagnosticsOffset + 2u] = select(1u, 0u, validPlacement);
  diagnostics[diagnosticsOffset + 3u] = 0u;`
  });
  return {diagnostics, reset};
}

export type VolumeDiagnostics = ReturnType<typeof createVolumeDiagnostics>['diagnostics'];

export function createVolumeStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  diagnostics: VolumeDiagnostics,
  status: GPUVolumeVoxelizationOutput['status']
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-status`,
    operation: VOLUME_VOXELIZATION_OPERATION,
    variant: 'publish-status',
    bindings: [
      getWGSLKernelBinding('diagnostics', diagnostics),
      getWGSLKernelBinding('invalidCount', status.invalidCount, 'read_write'),
      getWGSLKernelBinding('candidateOverflow', status.candidateOverflow, 'read_write'),
      getWGSLKernelBinding('complete', status.complete, 'read_write')
    ],
    invocationCount: 1,
    body: `let invalidRows = diagnostics[diagnosticsOffset];
  let overflow = diagnostics[diagnosticsOffset + 1u];
  let invalidPlacement = diagnostics[diagnosticsOffset + 2u];
  invalidCount[invalidCountOffset] = invalidRows;
  candidateOverflow[candidateOverflowOffset] = overflow;
  complete[completeOffset] = select(0u, 1u, (invalidRows | overflow | invalidPlacement) == 0u);`
  });
}

export function createVolumeBinaryDensityNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  diagnostics: VolumeDiagnostics,
  cellCount: number,
  output: GPUVolumeVoxelizationOutput
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-density`,
    operation: VOLUME_VOXELIZATION_OPERATION,
    variant: 'publish-binary-density',
    bindings: [
      getWGSLKernelBinding('diagnostics', diagnostics),
      getWGSLKernelBinding('occupancy', output.occupancy, 'read_write'),
      getWGSLKernelBinding('density', output.density, 'read_write')
    ],
    invocationCount: output.occupancy.length,
    declarations: 'override CELL_COUNT: u32;',
    constants: {CELL_COUNT: cellCount},
    body: `var bits = occupancy[occupancyOffset + index];
  if (diagnostics[diagnosticsOffset + 1u] != 0u) {
    bits = 0u;
    occupancy[occupancyOffset + index] = 0u;
  }
  for (var bit = 0u; bit < 32u; bit++) {
    let voxel = index * 32u + bit;
    if (voxel < CELL_COUNT) {
      density[densityOffset + voxel] = (bits >> bit) & 1u;
    }
  }`
  });
}

export function createVolumePackOccupancyNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number,
  output: GPUVolumeVoxelizationOutput
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-pack-occupancy`,
    operation: VOLUME_VOXELIZATION_OPERATION,
    variant: 'pack-point-occupancy',
    bindings: [
      getWGSLKernelBinding('density', output.density),
      getWGSLKernelBinding('occupancy', output.occupancy, 'read_write')
    ],
    invocationCount: output.occupancy.length,
    declarations: 'override CELL_COUNT: u32;',
    constants: {CELL_COUNT: cellCount},
    body: `var bits = 0u;
  for (var bit = 0u; bit < 32u; bit++) {
    let voxel = index * 32u + bit;
    if (voxel < CELL_COUNT && density[densityOffset + voxel] != 0u) {
      bits |= 1u << bit;
    }
  }
  occupancy[occupancyOffset + index] = bits;`
  });
}
