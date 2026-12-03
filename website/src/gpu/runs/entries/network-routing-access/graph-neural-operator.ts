// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGraphNeuralOperator} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './graph-neural-operator.parameters';

export default defineOperationRun({
  parameters,
  caption:
    'Node colors show one message-passing layer with illustrative weights. The isolated node receives its self update and bias.',
  createInputs({world}) {
    // Keep the directed CSR, self edge and isolate from the dense-reference fixture.
    return {
      positions: Float32Array.of(
        0.18 * world.width,
        0.39,
        0.37 * world.width,
        0.74,
        0.56 * world.width,
        0.33,
        0.82 * world.width,
        0.6
      ),
      edges: Uint32Array.of(0, 1, 0, 2, 1, 2),
      offsets: Uint32Array.of(0, 3, 4, 5, 5),
      neighbors: Uint32Array.of(0, 1, 2, 0, 1),
      edgeWeights: Float32Array.of(1, 3, 4, 2, 4),
      features: Float32Array.of(0.85, -0.7, 0.35, -0.6)
    };
  },
  build(builder, inputs) {
    const vertexCount = inputs.features.length;
    const message = builder.allocate('message-weights', 'float32', 1);
    const updateBias = builder.allocate('update-bias', 'float32', 1);
    const prediction = builder.allocate('prediction', 'float32', vertexCount);
    builder.graph.add(
      new GPUGraphNeuralOperator({
        topology: {
          offsets: builder.upload('offsets', 'uint32', inputs.offsets).view,
          neighbors: builder.upload('neighbors', 'uint32', inputs.neighbors).view,
          weights: builder.upload('edge-weights', 'float32', inputs.edgeWeights).view
        },
        inputChannelCount: 1,
        messageChannelCount: 1,
        outputChannelCount: 1,
        input: builder.upload('input-features', 'float32', inputs.features).view,
        weights: {
          message: message.view,
          update: builder.upload('update-weights', 'float32', Float32Array.of(0.35, 1)).view,
          updateBias: updateBias.view
        },
        output: {
          values: prediction.view,
          validity: builder.allocate('validity', 'uint32', vertexCount).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            inputIncomplete: builder.allocate('input-incomplete', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {
        prediction,
        positions: builder.upload('positions', 'float32x2', inputs.positions),
        edges: builder.upload('edges', 'uint32x2', inputs.edges)
      },
      update(values) {
        message.write(Float32Array.of(values['weights.message']));
        updateBias.write(Float32Array.of(values['weights.updateBias']));
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'message and bias',
    x: 'weights.message',
    y: 'weights.updateBias',
    decorate(values, pointer) {
      return {
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `message ${values['weights.message'].toFixed(2)} · updateBias ${values['weights.updateBias'].toFixed(2)}`
      };
    }
  }),
  draw: ({outputs}) => [
    {layer: 'segments', context: true, nodes: outputs.positions, edges: outputs.edges, radius: 2},
    {layer: 'dots', context: true, positions: outputs.positions, radius: 11},
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.prediction,
      radius: 11,
      ramp: 'diverging',
      range: [-2.1, 2.1]
    }
  ]
});
