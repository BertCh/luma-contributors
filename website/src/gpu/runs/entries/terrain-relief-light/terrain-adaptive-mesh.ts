// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUTerrainAdaptiveMeshParameterValues,
  GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH,
  GPUTerrainAdaptiveMesh
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './terrain-adaptive-mesh.parameters';

const GRID_SIDES = [17, 33, 65] as const;

export default defineOperationRun({
  parameters,
  caption: 'Move across the tile to see how vertical tolerance changes the triangulation.',
  createInputs: ({world}) => world,
  rebuildOn: ['grid.width'],
  buildCache: GRID_SIDES.length,
  build(builder, world, values) {
    const side = GRID_SIDES[values['grid.width']];
    const sampleCount = side ** 2;
    const grid = makeGPURasterMetadata({
      width: side,
      height: side,
      cellSize: [world.width / side, world.height / side],
      origin: [0, world.height]
    });
    // As in the mixed-depth GPU fixture, a sloping tile has rough relief in just one region.
    const heights = Float32Array.from({length: sampleCount}, (_, index) => {
      const column = ((index % side) + 0.5) / side;
      const row = (Math.floor(index / side) + 0.5) / side;
      const ridge = (column - 0.34 - 0.07 * Math.sin(7 * row)) / 0.13;
      const relief = Math.exp(-(ridge ** 2) - ((row - 0.58) / 0.34) ** 2);
      return 18 * column + 22 * row + relief * (72 + 12 * Math.cos(28 * row + 19 * column));
    });
    const elevation = builder.upload('elevation', 'float32', heights);
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH
    );
    const vertices = builder.allocate('vertices', 'float32x3', sampleCount);
    const triangles = builder.allocate('triangles', 'uint32x3', 2 * (side - 1) ** 2);
    const statusWord = (id: string) => builder.allocate(id, 'uint32', 1);
    const count = statusWord('count');
    const vertexCount = statusWord('vertex-count');
    builder.graph.add(
      new GPUTerrainAdaptiveMesh({
        grid,
        elevation: makeGPURasterBand(elevation.view, grid),
        parameters: settings.view,
        output: {
          vertices: vertices.view,
          vertexSourceRows: builder.allocate('vertex-source-rows', 'uint32', sampleCount).view,
          triangles: triangles.view,
          status: {
            count: count.view,
            vertexCount: vertexCount.view,
            requiredCount: statusWord('required-count').view,
            requiredVertexCount: statusWord('required-vertex-count').view,
            overflow: statusWord('overflow').view,
            complete: statusWord('complete').view,
            validity: statusWord('validity').view,
            approximation: statusWord('approximation').view,
            invalidCount: statusWord('invalid-count').view,
            iterationCount: statusWord('iteration-count').view
          }
        }
      })
    );
    const positions = builder.allocate('positions', 'float32x2', sampleCount);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'terrain-mesh-plan-view',
          operation: 'TerrainAdaptiveMeshDisplay',
          invocationCount: sampleCount,
          bindings: [
            {name: 'vertices', view: vertices.view, type: 'f32', access: 'read'},
            {name: 'vertexCount', view: vertexCount.view, type: 'u32', access: 'read'},
            {name: 'positions', view: positions.view, type: 'f32', access: 'read_write'}
          ],
          body: `
if (index >= vertexCount[vertexCountOffset]) { return; }
let vertex = verticesOffset + 3u * index;
let position = positionsOffset + 2u * index;
positions[position] = vertices[vertex];
positions[position + 1u] = vertices[vertex + 1u];`
        })
      ]
    });
    return {
      outputs: {side, elevation, positions, triangles, count},
      update: ({maxError}) =>
        settings.write(getGPUTerrainAdaptiveMeshParameterValues(grid, maxError))
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'level',
    hint: 'adjust error tolerance',
    x: 'maxError',
    decorate: (_values, pointer) => ({glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}]})
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.elevation,
      columns: outputs.side,
      rows: outputs.side,
      range: [0, 110],
      ramp: 'grey',
      smoothing: true
    },
    {
      layer: 'triangles',
      positions: outputs.positions,
      triangles: outputs.triangles,
      count: outputs.count
    }
  ]
});
