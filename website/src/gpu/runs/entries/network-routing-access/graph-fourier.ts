// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGraphFourier} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text/index';
import {parameters} from './graph-fourier.parameters';

const BASE_SIGNAL = Float32Array.of(3, -2, 1, 4);
const VERTEX_COUNT = BASE_SIGNAL.length;
const MODE_COUNT = VERTEX_COUNT;
const MODE_X = Float32Array.of(0.5, 1.5, 2.5, 3.5);
const EIGENVALUE_LABELS = ['0', '1', '1', '2'];
const PLOT = [0.14, 0.21, 0.93, 0.49] as const;
const COEFFICIENT_RANGE = [-8, 8] as const;

export default defineOperationRun({
  parameters,
  caption:
    'Signed coefficients for a four-vertex cycle. The two eigenvalue-1 modes rotate together.',
  createInputs({world}) {
    const left = 0.32 * world.width;
    const right = 0.68 * world.width;
    const positions = Float32Array.of(left, 0.78, right, 0.78, right, 0.56, left, 0.56);
    return {positions, index: createPointIndex(positions), vertex: 0};
  },
  build(builder, inputs) {
    const positions = builder.upload('positions', 'float32x2', inputs.positions);
    const edges = builder.upload('cycle', 'uint32x2', Uint32Array.of(0, 1, 1, 2, 2, 3, 3, 0));
    const modePositions = builder.upload('mode-positions', 'float32', MODE_X);
    const signal = builder.allocate('signal', 'float32', VERTEX_COUNT);
    const vectors = builder.allocate('basis-vectors', 'float32', MODE_COUNT * VERTEX_COUNT);
    const coefficients = builder.allocate('coefficients', 'float32', MODE_COUNT);
    builder.graph.add(
      new GPUGraphFourier({
        signal: signal.view,
        basis: {vectors: vectors.view},
        output: {
          coefficients: coefficients.view,
          basisNormSquared: builder.allocate('basis-norm-squared', 'float32', MODE_COUNT).view,
          validity: builder.allocate('validity', 'uint32', MODE_COUNT).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            inputIncomplete: builder.allocate('input-incomplete', 'uint32', 1).view
          }
        }
      })
    );
    const signalValues = BASE_SIGNAL.slice();
    return {
      outputs: {positions, edges, modePositions, signal, coefficients},
      update(values) {
        signalValues.set(BASE_SIGNAL);
        signalValues[inputs.vertex] = values.signal;
        signal.write(signalValues);

        // The test's weight-two cycle has two eigenvalue-1 modes. At 45°, this gives the
        // rotated basis in the GPU fixture. The eigenvalue-0 and eigenvalue-2 modes stay fixed.
        const angle = (values['basis.vectors'] * Math.PI) / 180;
        const cosine = Math.cos(angle) * Math.SQRT1_2;
        const sine = Math.sin(angle) * Math.SQRT1_2;
        vectors.write(
          Float32Array.of(
            0.5,
            0.5,
            0.5,
            0.5,
            cosine,
            sine,
            -cosine,
            -sine,
            -sine,
            cosine,
            sine,
            -cosine,
            0.5,
            -0.5,
            0.5,
            -0.5
          )
        );
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'choose a vertex',
    rest: ({inputs, toUnit}) => toUnit([inputs.positions[0], inputs.positions[1]]),
    resolve(pointer, {inputs, values}) {
      const vertex = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.vertex);
      const changed = vertex !== inputs.vertex;
      inputs.vertex = vertex;
      return {
        rerun: changed,
        glyphs: [
          {shape: 'crosshair', at: [inputs.positions[2 * vertex], inputs.positions[2 * vertex + 1]]}
        ],
        readout: `Vertex ${vertex + 1} · signal ${values.signal.toFixed(2)}`
      };
    }
  },
  draw: ({outputs, world}) => {
    const {grid, ...labels} = createChartAxes({
      rectangle: getChartRectangle(world, PLOT),
      x: {categories: EIGENVALUE_LABELS, title: 'Eigenvalue'},
      y: {range: COEFFICIENT_RANGE, ticks: [-8, 0, 8], title: 'Coefficient'}
    });
    return [
      {layer: 'segments', context: true, nodes: outputs.positions, edges: outputs.edges},
      {
        layer: 'dots',
        context: true,
        positions: outputs.positions,
        values: outputs.signal,
        ramp: 'diverging',
        range: [-6, 6],
        radius: 7
      },
      {layer: 'text', ...grid},
      {
        layer: 'chart',
        kind: 'line',
        values: outputs.coefficients,
        rectangle: PLOT,
        range: COEFFICIENT_RANGE,
        radius: 2
      },
      {
        layer: 'chart',
        kind: 'scatter',
        values: outputs.coefficients,
        xValues: outputs.modePositions,
        xRange: [0, MODE_COUNT],
        rectangle: PLOT,
        range: COEFFICIENT_RANGE,
        radius: 6
      },
      {layer: 'text', ...labels}
    ];
  }
});
