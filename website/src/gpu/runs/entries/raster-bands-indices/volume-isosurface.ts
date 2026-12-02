// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUVolumeIsosurfaceParameterValues,
  GPU_VOLUME_ISOSURFACE_PARAMETER_LENGTH,
  GPUVolumeIsosurface,
  type GPUVolumeIsosurfaceGrid
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './volume-isosurface.parameters';

const GRID = {nx: 13, ny: 13, nz: 9, origin: [-3, -3, -2], spacing: [0.5, 0.5, 0.5]} as const;
const VERTEX_CAPACITY = 2048;
const TRIANGLE_CAPACITY = 4096;

export default defineOperationRun({
  parameters,
  caption: 'Change the isovalue or stretch the same sampled volume along z.',
  createInputs({world}) {
    const {nx, ny, nz} = GRID;
    // The closed torus fixture from the GPU spec, with x varying fastest.
    const samples = Float32Array.from({length: nx * ny * nz}, (_, row) => {
      const horizontal = GRID.origin[0] + (row % nx) * GRID.spacing[0];
      const vertical = GRID.origin[1] + (Math.floor(row / nx) % ny) * GRID.spacing[1];
      const depth = GRID.origin[2] + Math.floor(row / (nx * ny)) * GRID.spacing[2];
      return (Math.hypot(horizontal, vertical) - 1.65) ** 2 + depth ** 2 - 0.62 ** 2;
    });
    return {samples, world};
  },
  build(builder, {samples, world}) {
    const values = builder.upload('samples', 'float32', samples);
    const controls = builder.allocate(
      'parameters',
      'float32',
      GPU_VOLUME_ISOSURFACE_PARAMETER_LENGTH
    );
    const positions = builder.allocate('positions', 'float32x3', VERTEX_CAPACITY);
    const triangles = builder.allocate('triangles', 'uint32x3', TRIANGLE_CAPACITY);
    const count = builder.allocate('count', 'uint32', 1);
    const vertexCount = builder.allocate('vertex-count', 'uint32', 1);
    builder.graph.add(
      new GPUVolumeIsosurface({
        grid: GRID,
        values: values.view,
        parameters: controls.view,
        output: {
          positions: positions.view,
          normals: builder.allocate('normals', 'float32x3', VERTEX_CAPACITY).view,
          triangles: triangles.view,
          sourceCellRows: builder.allocate('source-cell-rows', 'uint32', TRIANGLE_CAPACITY).view,
          status: {
            count: count.view,
            vertexCount: vertexCount.view,
            requiredCount: builder.allocate('required-count', 'uint32', 1).view,
            requiredVertexCount: builder.allocate('required-vertex-count', 'uint32', 1).view,
            overflow: builder.allocate('overflow', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view
          }
        }
      })
    );

    const projected = builder.allocate('projected', 'float32x2', VERTEX_CAPACITY);
    const scale = Math.min(world.width / 5.6, world.height / 4.6);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'project-isosurface',
          operation: 'VolumeIsosurfaceDisplay',
          invocationCount: VERTEX_CAPACITY,
          bindings: [
            {name: 'positions', view: positions.view, type: 'f32', access: 'read'},
            {name: 'vertexCount', view: vertexCount.view, type: 'u32', access: 'read'},
            {name: 'projected', view: projected.view, type: 'f32', access: 'read_write'}
          ],
          body: `
if (index >= vertexCount[vertexCountOffset]) { return; }
let source = positionsOffset + 3u * index;
let horizontal = positions[source];
let vertical = 0.66 * positions[source + 1u] + 0.75 * positions[source + 2u];
let targetIndex = projectedOffset + 2u * index;
projected[targetIndex] = ${(world.width / 2).toFixed(8)} + ${scale.toFixed(8)} * horizontal;
projected[targetIndex + 1u] = 0.5 + ${scale.toFixed(8)} * vertical;`
        })
      ]
    });

    return {
      outputs: {projected, triangles, count},
      update(current) {
        const depthSpacing = current['grid.spacing'];
        const grid: GPUVolumeIsosurfaceGrid = {
          ...GRID,
          origin: [GRID.origin[0], GRID.origin[1], -((GRID.nz - 1) * depthSpacing) / 2],
          spacing: [GRID.spacing[0], GRID.spacing[1], depthSpacing]
        };
        controls.write(getGPUVolumeIsosurfaceParameterValues(grid, current.isovalue));
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust the surface',
    x: 'isovalue',
    y: 'grid.spacing',
    decorate: (_, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs}) => [
    {
      layer: 'triangles',
      positions: outputs.projected,
      triangles: outputs.triangles,
      count: outputs.count
    }
  ]
});
