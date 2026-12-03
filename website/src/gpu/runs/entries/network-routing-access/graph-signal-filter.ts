// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUGraphSignalFilterParameterValues,
  GPUGraphSignalFilter
} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './graph-signal-filter.parameters';

const COLUMN_COUNT = 10;
const ROW_COUNT = 6;
const VERTEX_COUNT = COLUMN_COUNT * ROW_COUNT;
const FIRST_RIGHT_COLUMN = COLUMN_COUNT / 2;
const BRIDGE_ROW = 3;
const DEFAULT_SOURCE = BRIDGE_ROW * COLUMN_COUNT + FIRST_RIGHT_COLUMN - 2;
// Keep the color scale fixed so weak responses can be compared across pulses and settings.
const RESPONSE_RANGE = [-0.045, 0.045] as const;

export default defineOperationRun({
  parameters,
  caption: 'Warm and cool colors show the signed band-pass response to a unit pulse.',
  createInputs({world}) {
    const positions = new Float32Array(VERTEX_COUNT * 2);
    const offsets = new Uint32Array(VERTEX_COUNT + 1);
    const neighbors: number[] = [];
    const weights: number[] = [];
    const edges: number[] = [];
    // As in the weighted-path GPU test, CSR rows are sorted and reciprocal weights match.
    for (let vertex = 0; vertex < VERTEX_COUNT; vertex++) {
      const column = vertex % COLUMN_COUNT;
      const row = Math.floor(vertex / COLUMN_COUNT);
      const spacedColumn = column + Number(column >= FIRST_RIGHT_COLUMN);
      positions[2 * vertex] = world.width * (0.1 + (0.8 * spacedColumn) / COLUMN_COUNT);
      positions[2 * vertex + 1] = 0.22 + (0.6 * row) / (ROW_COUNT - 1);
      const addNeighbor = (neighbor: number, weight: number) => {
        neighbors.push(neighbor);
        weights.push(weight);
        if (neighbor > vertex) edges.push(vertex, neighbor);
      };
      if (row > 0) addNeighbor(vertex - COLUMN_COUNT, 3);
      if (column > 0 && (column !== FIRST_RIGHT_COLUMN || row === BRIDGE_ROW))
        addNeighbor(vertex - 1, 2);
      if (column < COLUMN_COUNT - 1 && (column !== FIRST_RIGHT_COLUMN - 1 || row === BRIDGE_ROW))
        addNeighbor(vertex + 1, 2);
      if (row < ROW_COUNT - 1) addNeighbor(vertex + COLUMN_COUNT, 3);
      offsets[vertex + 1] = neighbors.length;
    }
    return {
      positions,
      offsets,
      neighbors: Uint32Array.from(neighbors),
      weights: Float32Array.from(weights),
      edges: Uint32Array.from(edges),
      index: createPointIndex(positions),
      source: DEFAULT_SOURCE,
      signal: new Float32Array(VERTEX_COUNT)
    };
  },
  build(builder, inputs) {
    const positions = builder.upload('positions', 'float32x2', inputs.positions);
    const edges = builder.upload('edges', 'uint32x2', inputs.edges);
    const signal = builder.allocate('signal', 'float32', VERTEX_COUNT);
    const parameterBuffer = builder.allocate('parameters', 'float32', 3);
    const filtered = builder.allocate('filtered', 'float32', VERTEX_COUNT);
    builder.graph.add(
      new GPUGraphSignalFilter({
        topology: {
          offsets: builder.upload('offsets', 'uint32', inputs.offsets).view,
          neighbors: builder.upload('neighbors', 'uint32', inputs.neighbors).view,
          weights: builder.upload('weights', 'float32', inputs.weights).view,
          status: {complete: builder.upload('topology-complete', 'uint32', Uint32Array.of(1)).view}
        },
        signal: signal.view,
        filters: [{name: 'pulse response', kind: 'bandPass'}],
        parameters: parameterBuffer.view,
        polynomialDegree: 16,
        maximumIterations: 1,
        output: {
          filtered: filtered.view,
          validity: builder.allocate('validity', 'uint32', VERTEX_COUNT).view,
          lambdaUpperBound: builder.allocate('lambda-upper-bound', 'float32', 1).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit-reached', 'uint32', 1).view,
            inputIncomplete: builder.allocate('input-incomplete', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {positions, edges, filtered},
      update({scale, longScale}) {
        inputs.signal.fill(0);
        inputs.signal[inputs.source] = 1;
        signal.write(inputs.signal);
        parameterBuffer.write(
          getGPUGraphSignalFilterParameterValues([{kind: 'bandPass', scale, longScale}])
        );
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move the pulse',
    rest: ({inputs, toUnit}) =>
      toUnit([inputs.positions[2 * DEFAULT_SOURCE], inputs.positions[2 * DEFAULT_SOURCE + 1]]),
    resolve(pointer, {inputs, values}) {
      const source = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.source);
      const changed = source !== inputs.source;
      inputs.source = source;
      return {
        rerun: changed,
        glyphs: [
          {shape: 'crosshair', at: [inputs.positions[2 * source], inputs.positions[2 * source + 1]]}
        ],
        readout: `signal at vertex ${source + 1} · scales ${values.scale.toFixed(2)} / ${values.longScale.toFixed(2)}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'segments', context: true, nodes: outputs.positions, edges: outputs.edges, radius: 2},
    {
      layer: 'segments',
      nodes: outputs.positions,
      edges: outputs.edges,
      values: outputs.filtered,
      radius: 5,
      ramp: 'diverging',
      range: RESPONSE_RANGE
    },
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.filtered,
      radius: 11,
      ramp: 'diverging',
      range: RESPONSE_RANGE
    }
  ]
});
