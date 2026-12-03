// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUAntimeridianLineCut} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {clamp} from '../../interaction';
import {addPackedSegments, createPackedSegments} from './shared/lines';
import {parameters} from './antimeridian-line-cut.parameters';

const POINTER_ENDPOINT = [129, -34] as const;

export default defineOperationRun({
  parameters,
  caption: 'Drag the orange route endpoint. The sliders move the blue endpoint.',
  createInputs: ({world}) => ({
    transform: {
      scale: [world.width / 400, world.height / 100] as const,
      offset: [world.width / 2, world.height / 2] as const
    },
    offsets: Uint32Array.of(0, 3, 6),
    endpoint: [...POINTER_ENDPOINT] as [number, number]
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
          ...inputs.endpoint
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
  interaction: {
    kind: 'drag',
    hint: 'move orange endpoint',
    rest: [0.5 + POINTER_ENDPOINT[0] / 400, 0.5 - POINTER_ENDPOINT[1] / 100],
    resolve(pointer, {inputs}) {
      const {scale, offset} = inputs.transform;
      const longitude = Math.round(clamp((pointer.x - offset[0]) / scale[0], -180, 180));
      const latitude = Math.round(clamp((pointer.y - offset[1]) / scale[1], -45, 45));
      const rerun = longitude !== inputs.endpoint[0] || latitude !== inputs.endpoint[1];
      inputs.endpoint = [longitude, latitude];
      return {
        rerun,
        glyphs: [
          {
            shape: 'crosshair',
            at: [longitude * scale[0] + offset[0], latitude * scale[1] + offset[1]]
          }
        ],
        readout: `Endpoint ${longitude}°, ${latitude}°`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'lines', context: true, segments: outputs.inputLines, radius: 1.5},
    {
      layer: 'segments',
      nodes: outputs.points,
      edges: outputs.edges,
      values: outputs.lineIds,
      radius: 5.5
    }
  ]
});
