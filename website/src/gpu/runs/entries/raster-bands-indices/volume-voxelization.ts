// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUVolumeVoxelizationParameterValues,
  GPUVolumeVoxelization
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './volume-voxelization.parameters';

const DIMENSIONS = [20, 20, 16] as const;
const [WIDTH, HEIGHT, DEPTH] = DIMENSIONS;
const COLUMN_COUNT = WIDTH * HEIGHT;
const CELL_COUNT = COLUMN_COUNT * DEPTH;

export default defineOperationRun({
  parameters,
  caption:
    'Color shows occupied layer counts. Adjust voxel size and the second footprint’s top height.',
  createInputs: () => ({
    // Adapt the headless extrusion fixture: a courtyard ring, its hole and an overlapping building.
    positions: Float32Array.from(
      [
        [1, 1, 5, 1, 5, 5, 1, 5],
        [2, 2, 4, 2, 4, 4, 2, 4],
        [0.45, 0.55, 2.8, 0.55, 2.8, 1.8, 0.45, 1.8]
      ].flat()
    )
  }),
  build(builder, {positions}) {
    const placement = builder.allocate('placement', 'float32', 4);
    const heightRanges = builder.allocate('heights', 'float32x2', 2);
    const occupancy = builder.allocate('occupancy', 'uint32', Math.ceil(CELL_COUNT / 32));
    builder.graph.add(
      new GPUVolumeVoxelization({
        grid: {dimensions: DIMENSIONS, parameters: placement.view},
        input: {
          kind: 'extruded-polygons',
          positions: builder.upload('positions', 'float32x2', positions).view,
          featureOffsets: builder.upload('features', 'uint32', Uint32Array.of(0, 1, 2)).view,
          polygonOffsets: builder.upload('polygons', 'uint32', Uint32Array.of(0, 2, 3)).view,
          ringOffsets: builder.upload('rings', 'uint32', Uint32Array.of(0, 4, 8, 12)).view,
          heightRanges: heightRanges.view,
          crossingCapacity: 128
        },
        output: {
          occupancy: occupancy.view,
          density: builder.allocate('density', 'uint32', CELL_COUNT).view,
          status: {
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            candidateOverflow: builder.allocate('candidate-overflow', 'uint32', 1).view,
            complete: builder.allocate('complete', 'uint32', 1).view
          }
        }
      })
    );

    const occupiedLayers = builder.allocate('occupied-layers', 'float32', COLUMN_COUNT);
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'display-occupied-layers',
          operation: 'VolumeVoxelizationDisplay',
          invocationCount: COLUMN_COUNT,
          bindings: [
            {name: 'occupancy', view: occupancy.view, type: 'u32', access: 'read'},
            {name: 'occupiedLayers', view: occupiedLayers.view, type: 'f32', access: 'read_write'}
          ],
          body: `
// Display rows start at the top. The volume keeps its original Cartesian order.
let column = index % ${WIDTH}u + ${WIDTH}u * (${HEIGHT - 1}u - index / ${WIDTH}u);
var layerCount = 0u;
for (var layer = 0u; layer < ${DEPTH}u; layer++) {
  let voxel = column + ${COLUMN_COUNT}u * layer;
  layerCount += (occupancy[occupancyOffset + (voxel >> 5u)] >> (voxel & 31u)) & 1u;
}
occupiedLayers[occupiedLayersOffset + index] = f32(layerCount);`
        })
      ]
    });

    return {
      outputs: {occupiedLayers},
      update(current) {
        placement.write(
          getGPUVolumeVoxelizationParameterValues({origin: [0, 0, 0], voxelSize: current.voxelSize})
        );
        heightRanges.write(Float32Array.of(0.5, 2.5, 0.75, current['input.heightRanges']));
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'adjust voxel fill',
    x: 'voxelSize',
    y: 'input.heightRanges',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `voxelSize ${values.voxelSize.toFixed(2)} m · top ${values['input.heightRanges'].toFixed(2)} m`
    })
  }),
  draw: ({outputs}) => [
    {
      layer: 'raster',
      values: outputs.occupiedLayers,
      columns: WIDTH,
      rows: HEIGHT,
      range: [0, DEPTH]
    }
  ]
});
