// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUAntimeridianLineCut} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {addPackedSegments, createPackedSegments} from './shared/lines';
import {parameters} from './antimeridian-line-cut.parameters';

export default defineOperationRun({
  parameters,
  caption: 'Drag a synthetic route endpoint. Pieces from the same input line share a color.',
  createInputs: ({world}) => ({
    transform: {
      scale: [world.width / 400, world.height / 100] as const,
      offset: [world.width / 2, world.height / 2] as const
    },
    offsets: Uint32Array.of(0, 3, 6)
  }),
  build(builder, inputs) {
    const positions = builder.allocate('longitude-latitude', 'float32x2', 6);
    const lineOffsets = builder.upload('input-offsets', 'uint32', inputs.offsets);
    const cutPositions = builder.allocate('cut-positions', 'float32x2', 16);
    const cutOffsets = builder.allocate('cut-offsets', 'uint32', 9);
    const sourceFeatureRows = builder.allocate('source-rows', 'uint32', 8);
    const inputLines = builder.allocate('input-lines', 'float32x4', 4);
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1);
    const count = scalar('count');
    builder.graph.add(
      new GPUAntimeridianLineCut({
        positions: positions.view,
        lineOffsets: lineOffsets.view,
        output: {
          geometry: {kind: 'lines', positions: cutPositions.view, lineOffsets: cutOffsets.view},
          sourceFeatureRows: sourceFeatureRows.view,
          status: {
            count: count.view,
            requiredCount: scalar('required-count').view,
            vertexCount: scalar('vertex-count').view,
            requiredVertexCount: scalar('required-vertex-count').view,
            overflow: scalar('overflow').view,
            invalidCount: scalar('invalid-count').view,
            complete: scalar('complete').view
          }
        }
      })
    );
    const drawing = addPackedSegments(builder, 'pieces', cutPositions, cutOffsets, {
      lineCount: count,
      lineValues: sourceFeatureRows,
      transform: inputs.transform
    });
    return {
      outputs: {inputLines, ...drawing},
      update({longitude, latitude}) {
        const coordinates = Float32Array.of(
          92,
          -23,
          140,
          4,
          longitude,
          latitude,
          -100,
          -31,
          -151,
          -19,
          129,
          -34
        );
        positions.write(coordinates);
        const {scale, offset} = inputs.transform;
        const drawingPositions = coordinates.map(
          (value, index) => value * scale[index % 2] + offset[index % 2]
        );
        inputLines.write(createPackedSegments(drawingPositions, inputs.offsets, false));
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'drag',
    hint: 'move the endpoint',
    x: 'longitude',
    y: 'latitude',
    decorate: ({longitude, latitude}, _pointer, {world}) => ({
      glyphs: [
        {
          shape: 'crosshair',
          at: [world.width * (0.5 + longitude / 400), world.height * (0.5 + latitude / 100)]
        }
      ],
      readout: `Endpoint ${longitude}°, ${latitude}°`
    })
  }),
  draw: ({outputs}) => [
    {layer: 'lines', context: true, segments: outputs.inputLines, radius: 1.5},
    {
      layer: 'segments',
      nodes: outputs.points,
      edges: outputs.edges,
      values: outputs.lineIds,
      radius: 3.5
    }
  ]
});
