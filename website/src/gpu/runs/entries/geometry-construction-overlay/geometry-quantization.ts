// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUGeometryQuantizationParameterValues,
  GPUGeometryQuantization,
  GPU_GEOMETRY_QUANTIZATION_PART_KIND,
  GPU_GEOMETRY_QUANTIZATION_WORDS_PER_VERTEX
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './geometry-quantization.parameters';
import {
  addPackedSegments,
  createPackedSegments,
  HIGHLIGHT_COLOR,
  OUTPUT_COLOR
} from './shared/lines';

export default defineOperationRun({
  parameters,
  rebuildOn: ['bits'],
  caption: 'Synthetic line and polygon with a hole. The blue outlines are decoded on the GPU.',
  createInputs: ({world}) => {
    // Like the codec fixture, the line is followed by a feature with a closed shell and hole.
    const parts = [
      [
        [0.08, 0.29],
        [0.12, 0.44],
        [0.18, 0.48],
        [0.21, 0.56],
        [0.17, 0.64],
        [0.23, 0.71],
        [0.28, 0.67],
        [0.31, 0.56],
        [0.38, 0.58],
        [0.42, 0.74],
        [0.46, 0.76]
      ],
      [
        [0.52, 0.27],
        [0.5, 0.43],
        [0.55, 0.55],
        [0.53, 0.68],
        [0.63, 0.79],
        [0.73, 0.81],
        [0.77, 0.74],
        [0.87, 0.76],
        [0.93, 0.59],
        [0.89, 0.47],
        [0.92, 0.33],
        [0.8, 0.22],
        [0.69, 0.25],
        [0.61, 0.21],
        [0.52, 0.27]
      ],
      [
        [0.65, 0.41],
        [0.66, 0.57],
        [0.76, 0.62],
        [0.82, 0.52],
        [0.76, 0.38],
        [0.65, 0.41]
      ]
    ];
    const positions = Float32Array.from(
      parts.flatMap(part => part.flatMap(([x, y]) => [x * world.width, y]))
    );
    const partOffsets = Uint32Array.of(
      0,
      parts[0].length,
      parts[0].length + parts[1].length,
      positions.length / 2
    );
    return {
      positions,
      partOffsets,
      extent: [0, 0, world.width, world.height] as const,
      index: createPointIndex(positions),
      focus: -1
    };
  },
  build(builder, inputs, values) {
    const vertexCount = inputs.positions.length / 2;
    const partOffsets = builder.allocate('decoded-part-offsets', 'uint32', 4);
    const positions = builder.allocate('decoded-positions', 'float32x2', vertexCount);
    const byteCounts = builder.allocate('byte-counts', 'uint32', 2);
    const errors = builder.allocate('errors', 'float32x4', 2);
    const parameterBuffer = builder.allocate('extent-and-tolerances', 'float32', 5);
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    const {line, shell, hole} = GPU_GEOMETRY_QUANTIZATION_PART_KIND;
    builder.graph.add(
      new GPUGeometryQuantization({
        positions: builder.upload('source-positions', 'float32x2', inputs.positions).view,
        featureOffsets: builder.upload('feature-offsets', 'uint32', Uint32Array.of(0, 1, 3)).view,
        partOffsets: builder.upload('source-part-offsets', 'uint32', inputs.partOffsets).view,
        partKinds: builder.upload('part-kinds', 'uint32', Uint32Array.of(line, shell, hole)).view,
        parameters: parameterBuffer.view,
        output: {
          levels: [
            {
              bits: values.bits,
              words: builder.allocate(
                'words',
                'uint32',
                GPU_GEOMETRY_QUANTIZATION_WORDS_PER_VERTEX * vertexCount
              ).view,
              wordOffsets: builder.allocate('word-offsets', 'uint32', 3).view,
              byteCounts: byteCounts.view,
              positions: positions.view,
              partOffsets: partOffsets.view,
              errors: errors.view
            }
          ],
          validity: builder.allocate('validity', 'uint32', 2).view,
          sourceFeatureRows: builder.allocate('source-feature-rows', 'uint32', 2).view,
          status: {
            invalidCount: status('invalid-count'),
            complete: status('complete'),
            approximation: status('approximation'),
            iterationCount: status('iteration-count'),
            converged: status('converged'),
            iterationLimitReached: status('iteration-limit-reached')
          }
        }
      })
    );
    return {
      outputs: {
        original: builder.upload(
          'original',
          'float32x4',
          createPackedSegments(inputs.positions, inputs.partOffsets, false)
        ),
        decoded: addPackedSegments(builder, 'decoded', positions, partOffsets),
        byteCounts,
        errors
      },
      update: current =>
        parameterBuffer.write(
          getGPUGeometryQuantizationParameterValues({
            extent: inputs.extent,
            tolerances: [current.tolerances]
          })
        )
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect feature error',
    rest: [0.21, 0.44],
    resolve(pointer, {inputs, outputs, peek}) {
      const row = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.focus);
      inputs.focus = row;
      const feature = row < inputs.partOffsets[1] ? 0 : 1;
      const byteCount = peek(outputs.byteCounts)?.[feature];
      const error = peek(outputs.errors)?.[4 * feature];
      const featureName = feature === 0 ? 'Line' : 'Polygon';
      return {
        glyphs: [{shape: 'dot', at: [inputs.positions[row * 2], inputs.positions[row * 2 + 1]]}],
        readout:
          byteCount === undefined || error === undefined
            ? featureName
            : `${featureName} · ${byteCount} B · Hausdorff ${error.toFixed(3)}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'lines', context: true, segments: outputs.original, radius: 2},
    {layer: 'lines', segments: outputs.decoded.segments, color: OUTPUT_COLOR, radius: 2},
    {layer: 'dots', positions: outputs.decoded.points, color: HIGHLIGHT_COLOR, radius: 3}
  ]
});
