// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUPointCloudVoxelDownsample} from '@luma.gl/graph/gpu-pointcloud';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUVolumeVoxelizationOutput,
  GPUVolumeVoxelizationPointCloud
} from './gpu-volume-voxelization';
import {VOXEL_GRID_COMPARISON_WGSL} from './voxelization-predicates-wgsl';
import type {GPUVolumeVoxelizationGrid} from './voxelization-parameters';
import {
  createVolumePackOccupancyNode,
  getVolumeDimensions,
  VOLUME_DIMENSIONS_WGSL,
  VOLUME_GRID_WGSL,
  VOLUME_VOXELIZATION_OPERATION,
  type VolumeDiagnostics
} from './voxelization-kernels';

export function createVolumePointNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPUVolumeVoxelizationGrid,
  input: GPUVolumeVoxelizationPointCloud,
  output: GPUVolumeVoxelizationOutput,
  diagnostics: VolumeDiagnostics
) {
  const cellCount = output.density.length;
  const pack = createVolumePackOccupancyNode(graph, id, cellCount, output);
  if (input.positions.length === 0) {
    return [
      createFillNode(graph, {
        id: `${id}-clear-density`,
        operation: VOLUME_VOXELIZATION_OPERATION,
        view: output.density,
        type: 'u32',
        value: '0u'
      }),
      pack
    ];
  }
  const normalized = createTransientView(
    graph,
    `${id}-normalized`,
    'float32x3',
    input.positions.length
  );
  const normalize = createWGSLKernelNode(graph, {
    id: `${id}-normalize`,
    operation: VOLUME_VOXELIZATION_OPERATION,
    variant: 'normalize-points',
    bindings: [
      getWGSLKernelBinding('positions', input.positions),
      getWGSLKernelBinding('parameters', grid.parameters),
      getWGSLKernelBinding('diagnostics', diagnostics, 'atomic'),
      getWGSLKernelBinding('normalized', normalized, 'read_write')
    ],
    invocationCount: input.positions.length,
    declarations: `${VOLUME_GRID_WGSL}
${VOLUME_DIMENSIONS_WGSL}
${VOXEL_GRID_COMPARISON_WGSL}`,
    constants: getVolumeDimensions(grid),
    body: `var position = vec3f(-1.0);
  if (atomicLoad(&diagnostics[diagnosticsOffset + 2u]) == 0u) {
    let start = positionsOffset + index * 3u;
    let coordinate = vec3f(positions[start], positions[start + 1u], positions[start + 2u]);
    if (isFinitePosition(coordinate)) {
      let origin = getOrigin();
      let size = getVoxelSize();
      // Integer bin coordinates let the published point counter use its exact unit grid.
      position = vec3f(
        f32(getPointVoxelAxis(coordinate.x, origin.x, size, WIDTH)),
        f32(getPointVoxelAxis(coordinate.y, origin.y, size, HEIGHT)),
        f32(getPointVoxelAxis(coordinate.z, origin.z, size, DEPTH))
      );
    } else {
      atomicAdd(&diagnostics[diagnosticsOffset], 1u);
    }
  }
  let destination = normalizedOffset + index * 3u;
  normalized[destination] = position.x;
  normalized[destination + 1u] = position.y;
  normalized[destination + 2u] = position.z;`
  });
  const counts = new GPUPointCloudVoxelDownsample({
    id: `${id}-count-points`,
    positions: normalized,
    origin: [0, 0, 0],
    voxelSize: 1,
    gridSize: grid.dimensions,
    counts: output.density,
    representatives: createTransientView(graph, `${id}-point-representatives`, 'uint32', cellCount),
    output: createTransientView(graph, `${id}-representative-positions`, 'float32x3', cellCount)
  });
  return [normalize, ...counts.getCommandNodes(graph), pack];
}
