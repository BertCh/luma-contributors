// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSignedDistanceFieldParameterValues,
  GPUSignedDistanceField,
  GPU_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {formatNumber, snapToParameter} from '../../interaction';
import {findNearestSegment} from '../../pick';
import {parameters} from './signed-distance-field.parameters';
import {drawRaster, makeWorldGrid} from './support/bands';

const [distanceParameter] = parameters;

export default defineOperationRun({
  parameters,
  rebuildOn: ['grid.width'],
  caption: 'Negative inside the fill, positive outside and zero at an edge.',
  createInputs: ({world}) => {
    // Like the GPU test, use a shell, a same-winding hole and a disjoint triangle.
    const rings = [
      [
        [0.12, 0.23],
        [0.53, 0.23],
        [0.61, 0.43],
        [0.49, 0.77],
        [0.21, 0.77],
        [0.12, 0.57]
      ],
      [
        [0.26, 0.39],
        [0.43, 0.39],
        [0.44, 0.6],
        [0.27, 0.6]
      ],
      [
        [0.7, 0.29],
        [0.91, 0.35],
        [0.75, 0.68]
      ]
    ].map(ring => ring.map(([x, y]) => [x * world.width, y]));
    const positions = Float32Array.from(rings.flat(2));
    const segments = Float32Array.from(
      rings.flatMap(ring =>
        ring.flatMap((point, index) => [...point, ...ring[(index + 1) % ring.length]])
      )
    );
    let vertexCount = 0;
    const ringOffsets = Uint32Array.of(0, ...rings.map(ring => (vertexCount += ring.length)));
    return {world, positions, ringOffsets, segments};
  },
  build(builder, inputs, values) {
    const {grid, columns, rows, cellCount} = makeWorldGrid(inputs.world, values['grid.width']);
    const parameterBuffer = builder.allocate(
      'parameters',
      'float32',
      GPU_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH
    );
    const distances = builder.allocate('distances', 'float32', cellCount);
    const outline = builder.upload('outline', 'float32x4', inputs.segments);
    builder.graph.add(
      new GPUSignedDistanceField({
        grid,
        positions: builder.upload('positions', 'float32x2', inputs.positions).view,
        ringOffsets: builder.upload('ring-offsets', 'uint32', inputs.ringOffsets).view,
        parameters: parameterBuffer.view,
        output: {
          distances: distances.view,
          validity: builder.allocate('validity', 'uint32', cellCount).view,
          status: {complete: builder.allocate('complete', 'uint32', 1).view}
        }
      })
    );
    return {
      outputs: {distances, outline, columns, rows},
      update: ({maximumDistance}) =>
        parameterBuffer.write(getGPUSignedDistanceFieldParameterValues({maximumDistance}, grid))
    };
  },
  interaction: {
    kind: 'reach',
    hint: 'set distance clamp',
    rest: [0.34, 0.08],
    resolve: (pointer, {inputs}) => {
      const edge = findNearestSegment(inputs.segments, pointer.x, pointer.y);
      if (!edge) return {};
      const maximumDistance = snapToParameter(distanceParameter, edge.distance);
      return {
        values: {maximumDistance},
        glyphs: [{shape: 'line', from: edge.point, to: [pointer.x, pointer.y]}],
        readout: `maximumDistance ${formatNumber(maximumDistance)}`
      };
    }
  },
  draw: ({outputs, theme}) => [
    drawRaster(outputs, outputs.distances, {
      ramp: 'diverging',
      range: [-distanceParameter.max, distanceParameter.max]
    }),
    {layer: 'lines', context: true, segments: outputs.outline, color: [...theme.ink, 0.7]}
  ]
});
