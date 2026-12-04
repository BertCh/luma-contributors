// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUFootprintRegularizationParameterValues,
  GPU_FOOTPRINT_REGULARIZATION_PARAMETER_LENGTH,
  GPUFootprintRegularization
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './footprint-regularization.parameters';

// Exaggerate the headless fixtures' wall offsets so the changes show on small cards.
const FOOTPRINTS = [
  {
    angle: 0.37,
    rings: [
      [
        [-0.5, 0],
        [8.5, 0],
        [7.5, 6],
        [0.5, 6]
      ]
    ]
  },
  {
    angle: -0.26,
    rings: [
      [
        [-0.75, 0],
        [8.75, 0],
        [7.25, 6],
        [0.75, 6]
      ],
      [
        [2.3, 2],
        [1.7, 4],
        [6.3, 4],
        [5.7, 2]
      ]
    ]
  },
  {
    angle: 0.12,
    rings: [
      [
        [0, 0],
        [7, 0],
        [5, 4],
        [0, 4]
      ]
    ]
  }
] as const;

export default defineOperationRun({
  parameters,
  caption: 'Muted outlines show the synthetic inputs. Solid outlines show the GPU result.',
  createInputs({world}) {
    const scale = Math.min(world.width / 30, world.height / 10);
    const positions: number[] = [];
    const edges: number[] = [];
    const ringOffsets = [0];
    const polygonOffsets = [0];
    for (const [polygon, {angle, rings}] of FOOTPRINTS.entries()) {
      const center = world.width / 2 + (polygon - 1) * 10 * scale;
      const cosine = Math.cos(angle);
      const sine = Math.sin(angle);
      for (const ring of rings) {
        for (const [vertex, [x, y]] of [...ring, ring[0]].entries()) {
          const row = positions.length / 2;
          if (vertex > 0) edges.push(row - 1, row);
          positions.push(
            center + scale * ((x - 4) * cosine - (y - 3) * sine),
            world.height / 2 + scale * ((x - 4) * sine + (y - 3) * cosine)
          );
        }
        ringOffsets.push(positions.length / 2);
      }
      polygonOffsets.push(ringOffsets.length - 1);
    }
    return {
      positions: Float32Array.from(positions),
      edges: Uint32Array.from(edges),
      ringOffsets: Uint32Array.from(ringOffsets),
      polygonOffsets: Uint32Array.from(polygonOffsets)
    };
  },
  build(builder, inputs) {
    const polygonCount = inputs.polygonOffsets.length - 1;
    const positionCount = inputs.positions.length / 2;
    const sourcePositions = builder.upload('source-positions', 'float32x2', inputs.positions);
    const resultPositions = builder.allocate('result-positions', 'float32x2', positionCount);
    const edges = builder.upload('edges', 'uint32x2', inputs.edges);
    const settings = builder.allocate(
      'parameters',
      'float32',
      GPU_FOOTPRINT_REGULARIZATION_PARAMETER_LENGTH
    );
    const sourceStatus = (name: string, value: number) =>
      builder.upload(`source-${name}`, 'uint32', Uint32Array.of(value)).view;
    const resultStatus = (name: string) => builder.allocate(`result-${name}`, 'uint32', 1).view;
    builder.graph.add(
      new GPUFootprintRegularization({
        input: {
          positions: sourcePositions.view,
          ringOffsets: builder.upload('ring-offsets', 'uint32', inputs.ringOffsets).view,
          polygonOffsets: builder.upload('polygon-offsets', 'uint32', inputs.polygonOffsets).view,
          polygonClassValue: builder.upload(
            'classes',
            'uint32',
            new Uint32Array(polygonCount).fill(1)
          ).view,
          sourceFeatureRows: builder.upload(
            'source-rows',
            'uint32',
            Uint32Array.from({length: polygonCount}, (_, row) => row)
          ).view,
          status: {
            count: sourceStatus('count', polygonCount),
            ringCount: sourceStatus('ring-count', inputs.ringOffsets.length - 1),
            vertexCount: sourceStatus('vertex-count', positionCount),
            complete: sourceStatus('complete', 1),
            overflow: sourceStatus('overflow', 0)
          }
        },
        parameters: settings.view,
        output: {
          positions: resultPositions.view,
          regularized: builder.allocate('regularized', 'uint32', polygonCount).view,
          status: {
            count: resultStatus('count'),
            ringCount: resultStatus('ring-count'),
            vertexCount: resultStatus('vertex-count'),
            complete: resultStatus('complete'),
            overflow: resultStatus('overflow'),
            inputIncomplete: resultStatus('input-incomplete'),
            approximation: resultStatus('approximation')
          }
        }
      })
    );
    return {
      outputs: {sourcePositions, resultPositions, edges},
      update({angleTolerance, maximumDisplacement}) {
        settings.write(
          getGPUFootprintRegularizationParameterValues({angleTolerance, maximumDisplacement})
        );
      }
    };
  },
  draw: ({outputs, theme}) => [
    {
      layer: 'segments',
      context: true,
      nodes: outputs.sourcePositions,
      edges: outputs.edges,
      radius: 2
    },
    {
      layer: 'segments',
      nodes: outputs.resultPositions,
      edges: outputs.edges,
      color: [...theme.ink, 1]
    }
  ],
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'set squaring tolerances',
    x: 'angleTolerance',
    y: 'maximumDisplacement',
    decorate: ({angleTolerance, maximumDisplacement}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `${angleTolerance.toFixed(2)} rad · ${maximumDisplacement.toFixed(3)} units`
    })
  })
});
