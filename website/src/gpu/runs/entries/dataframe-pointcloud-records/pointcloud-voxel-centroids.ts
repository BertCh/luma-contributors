// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUPointCloudVoxelCentroidsParameterValues,
  GPUPointCloudVoxelCentroids,
  GPU_POINT_CLOUD_VOXEL_CENTROIDS_PARAMETER_LENGTH
} from '@luma-contributors/analysis/pointcloud-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './pointcloud-voxel-centroids.parameters';

const POINT_COUNT = 300;

export default defineOperationRun({
  parameters,
  caption: 'Synthetic XYZ returns in plan view. Brighter centroids represent more returns.',
  createInputs({random, world}) {
    const positions = new Float32Array(POINT_COUNT * 3);
    const plan = new Float32Array(POINT_COUNT * 2);
    const mask = new Uint32Array(POINT_COUNT).fill(1);
    for (let point = 0; point < POINT_COUNT; point++) {
      const across = 0.09 + 0.82 * random();
      const upper = point % 3 === 0;
      const x = across * world.width;
      const y =
        (upper ? 0.68 : 0.33) + 0.12 * Math.sin(across * 2 * Math.PI) + (random() - 0.5) * 0.15;
      const z = (upper ? 0.12 : 0.02) + 0.09 * random();
      positions.set([x, y, z], point * 3);
      plan.set([x, y], point * 2);
    }
    // Keep two cases from the GPU fixture: a masked return and a point on the minimum Z face.
    mask[0] = 0;
    positions[5] = 0;
    const gridSize = [Math.ceil((world.width + 0.22) / 0.06), 17, 4] as const;
    return {positions, plan, mask, gridSize};
  },
  build(builder, {positions, plan, mask, gridSize}) {
    const voxelCount = gridSize[0] * gridSize[1] * gridSize[2];
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_POINT_CLOUD_VOXEL_CENTROIDS_PARAMETER_LENGTH
    );
    const counts = builder.allocate('counts', 'uint32', voxelCount);
    const centroids = builder.allocate('centroids', 'float32x3', voxelCount);
    const representatives = builder.allocate('representatives', 'uint32', voxelCount);
    const complete = builder.allocate('complete', 'uint32', 1);
    builder.graph.add(
      new GPUPointCloudVoxelCentroids({
        positions: builder.upload('positions', 'float32x3', positions).view,
        mask: builder.upload('mask', 'uint32', mask).view,
        parameters: settings.view,
        gridSize,
        output: {
          counts: counts.view,
          centroids: centroids.view,
          representatives: representatives.view,
          status: {complete: complete.view}
        }
      })
    );
    const projected = builder.allocate('projected', 'float32x2', voxelCount);
    const populations = builder.allocate('populations', 'float32', voxelCount);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'display-voxel-centroids',
          operation: 'VoxelCentroidRunDisplay',
          invocationCount: voxelCount,
          bindings: [
            {name: 'counts', view: counts.view, type: 'u32', access: 'read'},
            {name: 'centroids', view: centroids.view, type: 'f32', access: 'read'},
            {name: 'projected', view: projected.view, type: 'f32', access: 'read_write'},
            {name: 'populations', view: populations.view, type: 'f32', access: 'read_write'}
          ],
          body: `let population = counts[countsOffset + index];
let centroidStart = centroidsOffset + 3u * index;
let projectedStart = projectedOffset + 2u * index;
projected[projectedStart] = select(-10.0, centroids[centroidStart], population > 0u);
projected[projectedStart + 1u] = select(-10.0, centroids[centroidStart + 1u], population > 0u);
populations[populationsOffset + index] = f32(population);`
        })
      ]
    });
    return {
      outputs: {plan: builder.upload('plan', 'float32x2', plan), projected, populations},
      update: ({origin, voxelSize}) =>
        settings.write(
          getGPUPointCloudVoxelCentroidsParameterValues({origin: [origin, 0, 0], voxelSize})
        )
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'resize and shift',
    x: 'voxelSize',
    y: 'origin',
    decorate({voxelSize, origin}, pointer) {
      const column = Math.max(0, Math.floor((pointer.x - origin) / voxelSize));
      const x = origin + column * voxelSize;
      const y = Math.floor(pointer.y / voxelSize) * voxelSize;
      return {
        glyphs: [{shape: 'box', minimum: [x, y], maximum: [x + voxelSize, y + voxelSize]}]
      };
    }
  }),
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.plan, radius: 1.5},
    {
      layer: 'dots',
      positions: outputs.projected,
      values: outputs.populations,
      range: [-1, 5],
      logarithmic: true,
      radius: 12,
      sizeByValue: true
    }
  ]
});
