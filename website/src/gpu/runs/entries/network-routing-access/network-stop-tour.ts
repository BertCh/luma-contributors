// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUNetworkStopTour} from '@luma-contributors/analysis/gpu-network';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {parameters} from './network-stop-tour.parameters';

const STOP_COUNT = 5;
// The directed matrix from the headless fixed-end fixture has a hand-proven optimum of 12.
const COSTS = Float32Array.of(
  0,
  8,
  2,
  10,
  50,
  9,
  0,
  9,
  4,
  11,
  12,
  3,
  0,
  10,
  9,
  13,
  7,
  10,
  0,
  3,
  51,
  11,
  13,
  20,
  0
);

export default defineOperationRun({
  parameters,
  rebuildOn: ['method', 'maximumIterations'],
  caption: 'Five stops with asymmetric costs. Probe a stop to see its next directed leg.',
  createInputs: ({world}) => {
    const stops: [number, number][] = [
      [world.width * 0.12, 0.5],
      [world.width * 0.36, 0.79],
      [world.width * 0.36, 0.24],
      [world.width * 0.66, 0.72],
      [world.width * 0.88, 0.37]
    ];
    const positions = Float32Array.from(stops.flat());
    return {stops, positions, index: createPointIndex(positions), picked: 0};
  },
  build(builder, {positions}, values) {
    const method = values.method === 0 ? 'exact' : 'two-opt';
    const nodes = builder.upload('positions', 'float32x2', positions);
    const axes = builder.upload('stop-axes', 'uint32', Uint32Array.of(0, 1, 2, 3, 4));
    const costs = builder.upload('matrix-costs', 'float32', COSTS);
    const stopRows = builder.allocate('stop-rows', 'uint32', STOP_COUNT);
    const cost = builder.allocate('tour-cost', 'float32', 1);
    builder.graph.add(
      new GPUNetworkStopTour({
        matrix: {
          values: costs.view,
          startNodes: axes.view,
          targetNodes: axes.view,
          rowCount: STOP_COUNT,
          columnCount: STOP_COUNT,
          startsPerRow: 1,
          direction: 'start-to-target'
        },
        method,
        ...(method === 'two-opt'
          ? {
              maximumIterations: values.maximumIterations,
              // This seed needs two strict improvements to reach the exact optimum.
              initialOrder: builder.upload('seed-order', 'uint32', Uint32Array.of(0, 1, 3, 2, 4))
                .view
            }
          : {}),
        output: {
          stopRows: stopRows.view,
          sourceStopIds: builder.allocate('source-stop-ids', 'uint32', STOP_COUNT).view,
          stopNodes: builder.allocate('stop-nodes', 'uint32', STOP_COUNT).view,
          cost: cost.view,
          validity: builder.allocate('validity', 'uint32', 1).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            converged: builder.allocate('converged', 'uint32', 1).view,
            iterationCount: builder.allocate('iteration-count', 'uint32', 1).view,
            iterationLimitReached: builder.allocate('iteration-limit', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {outputs: {nodes, stopRows, cost}};
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a stop',
    rest: [0.12, 0.5],
    resolve(pointer, {inputs, outputs, peek}) {
      const stop = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.picked);
      inputs.picked = stop;
      const order = peek(outputs.stopRows);
      const cost = peek(outputs.cost)?.[0];
      const position = order?.indexOf(stop) ?? -1;
      const next = order && position >= 0 ? order[position + 1] : undefined;
      const at = inputs.stops[stop];
      if (!at) return {};
      if (next === undefined || next >= STOP_COUNT) {
        return {
          glyphs: [{shape: 'ring', at, radius: 0.038}],
          readout: position === STOP_COUNT - 1 ? `Finish · total ${cost ?? '…'}` : `Stop ${stop}`
        };
      }
      return {
        glyphs: [{shape: 'arrow', from: at, to: inputs.stops[next]}],
        readout: `${stop} → ${next} costs ${COSTS[stop * STOP_COUNT + next]} · total ${cost ?? '…'}`
      };
    }
  },
  draw: ({outputs}) => [
    {layer: 'dots', context: true, positions: outputs.nodes, radius: 7},
    {layer: 'paths', nodes: outputs.nodes, ids: outputs.stopRows, count: STOP_COUNT, radius: 2.4}
  ]
});
