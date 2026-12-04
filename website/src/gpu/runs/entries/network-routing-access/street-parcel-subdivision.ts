// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUStreetParcelSubdivisionParameterValues,
  GPUStreetParcelSubdivision
} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {bindAxes, type Point} from '../../interaction';
import {parameters} from './street-parcel-subdivision.parameters';

// The headless clipping fixture's two convex shells and a separate comparison block.
const SHELLS: readonly (readonly Point[])[] = [
  [
    [0, 0],
    [6, 0],
    [6, 4],
    [0, 4]
  ],
  [
    [3, 6],
    [4, 6],
    [7, 6],
    [7, 8],
    [3, 8]
  ],
  [
    [8, 1],
    [11, 1],
    [11, 4],
    [8, 4]
  ]
];
const FIRST_Y = 0;
const SECOND_Y = 8;

function displayPoint(x: number, y: number, width: number): Point {
  return [((x + 1) / 13) * width, (y + 1) / 10];
}

export default defineOperationRun({
  parameters,
  caption: 'One directed line cuts synthetic blocks. Colors distinguish the two children.',
  createInputs({world}) {
    const positions = Float32Array.from(SHELLS.flatMap(shell => shell.flat()));
    const ringOffsets = [0];
    const segments = SHELLS.flatMap(shell => {
      ringOffsets.push(ringOffsets[ringOffsets.length - 1] + shell.length);
      return shell.flatMap(([x, y], vertex) => [
        ...displayPoint(x, y, world.width),
        ...displayPoint(...shell[(vertex + 1) % shell.length], world.width)
      ]);
    });
    return {positions, ringOffsets, segments: Float32Array.from(segments), width: world.width};
  },
  build(builder, inputs) {
    const parentCount = SHELLS.length;
    const parentVertexCount = inputs.positions.length / 2;
    const childCapacity = 2 * parentCount;
    const vertexCapacity = parentVertexCount + 4 * parentCount;
    const words = (id: string, values: readonly number[]) =>
      builder.upload(id, 'uint32', Uint32Array.from(values)).view;
    const allocateWords = (id: string, length = 1) => builder.allocate(id, 'uint32', length);
    const parentOffsets = Array.from({length: parentCount + 1}, (_, row) => row);
    const line = builder.allocate('cut-line', 'float32x4', 1);
    const positions = builder.allocate('child-positions', 'float32x2', vertexCapacity);
    const ringOffsets = allocateWords('child-ring-offsets', childCapacity + 1);
    const count = allocateWords('child-count');
    builder.graph.add(
      new GPUStreetParcelSubdivision({
        blocks: {
          geometry: {
            kind: 'polygons',
            positions: builder.upload('block-positions', 'float32x2', inputs.positions).view,
            featureOffsets: words('block-feature-offsets', parentOffsets),
            polygonOffsets: words('block-polygon-offsets', parentOffsets),
            ringOffsets: words('block-ring-offsets', inputs.ringOffsets)
          },
          sourceFeatureRows: words('block-source-rows', inputs.ringOffsets.slice(0, -1)),
          boundaryHalfEdges: words(
            'block-half-edges',
            Array.from({length: parentVertexCount}, (_, vertex) => 2 * vertex)
          ),
          status: {
            count: words('block-count', [parentCount]),
            requiredCount: words('block-required-count', [parentCount]),
            overflow: words('block-overflow', [0]),
            inputIncomplete: words('block-input-incomplete', [0]),
            candidateOverflow: words('block-candidate-overflow', [0]),
            invalidCount: words('block-invalid-count', [0]),
            unresolvedCount: words('block-unresolved-count', [0]),
            complete: words('block-complete', [1])
          }
        },
        parameters: line.view,
        output: {
          geometry: {
            kind: 'polygons',
            positions: positions.view,
            featureOffsets: allocateWords('child-feature-offsets', childCapacity + 1).view,
            polygonOffsets: allocateWords('child-polygon-offsets', childCapacity + 1).view,
            ringOffsets: ringOffsets.view
          },
          sourceFeatureRows: allocateWords('child-parent-rows', childCapacity).view,
          boundaryHalfEdges: allocateWords('child-half-edges', vertexCapacity).view,
          subdivisionCodes: allocateWords('subdivision-codes', parentCount).view,
          status: {
            count: count.view,
            requiredCount: allocateWords('child-required-count').view,
            overflow: allocateWords('child-overflow').view,
            inputIncomplete: allocateWords('child-input-incomplete').view,
            candidateOverflow: allocateWords('child-candidate-overflow').view,
            invalidCount: allocateWords('child-invalid-count').view,
            unresolvedCount: allocateWords('child-unresolved-count').view,
            complete: allocateWords('child-complete').view
          }
        }
      })
    );
    return {
      outputs: {
        context: builder.upload('block-boundaries', 'float32x4', inputs.segments),
        positions,
        ringOffsets,
        count
      },
      update: values =>
        line.write(
          getGPUStreetParcelSubdivisionParameterValues(
            [values['parameters.firstX'], FIRST_Y],
            [values['parameters.secondX'], SECOND_Y]
          )
        )
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const [positionBytes, offsetBytes, countBytes] = await Promise.all([
      read(outputs.positions),
      read(outputs.ringOffsets),
      read(outputs.count)
    ]);
    const count = new Uint32Array(countBytes.buffer, countBytes.byteOffset, 1)[0];
    if (!count) return undefined;
    const offsets = new Uint32Array(offsetBytes.buffer, offsetBytes.byteOffset, count + 1);
    const vertexCount = offsets[count];
    const positions = new Float32Array(
      positionBytes.buffer,
      positionBytes.byteOffset,
      2 * vertexCount
    );
    for (let vertex = 0; vertex < vertexCount; vertex++) {
      const coordinate = 2 * vertex;
      positions.set(
        displayPoint(positions[coordinate], positions[coordinate + 1], inputs.width),
        coordinate
      );
    }
    const indices: number[] = [];
    const owners: number[] = [];
    for (let child = 0; child < count; child++) {
      // The GPU only publishes convex rings, so the display mesh can use a triangle fan.
      const first = offsets[child];
      for (let vertex = first + 1; vertex + 1 < offsets[child + 1]; vertex++) {
        indices.push(first, vertex, vertex + 1);
        owners.push(child);
      }
    }
    return {
      positions: upload('display-positions', 'float32x2', positions),
      indices: upload('display-indices', 'uint32', Uint32Array.from(indices)),
      owners: upload('display-owners', 'uint32', Uint32Array.from(owners)),
      values: upload(
        'display-sides',
        'uint32',
        Uint32Array.from({length: count}, (_, child) => child % 2)
      ),
      triangleCount: owners.length
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'steer the cut',
    x: 'parameters.firstX',
    y: 'parameters.secondX',
    decorate: (values, _pointer, {world}) => ({
      glyphs: [
        {
          shape: 'arrow',
          from: displayPoint(values['parameters.firstX'], FIRST_Y, world.width),
          to: displayPoint(values['parameters.secondX'], SECOND_Y, world.width)
        }
      ],
      readout: `firstX ${values['parameters.firstX']} → secondX ${values['parameters.secondX']}`
    })
  }),
  draw: ({outputs, extra}) => [
    {layer: 'lines', context: true, segments: outputs.context, radius: 1.4},
    ...(extra ? [{layer: 'polygons' as const, ...extra, alpha: 0.65}] : [])
  ]
});
