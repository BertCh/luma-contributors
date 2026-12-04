// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUPairwiseResistanceOperation} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun} from '../../define-run';
import {getChartPosition, getChartWorldX} from '../../pick';
import {createResistanceNetwork, runResistanceStage} from './cpu-resistance-connectivity';
import {parameters} from './cpu-pairwise-resistance.parameters';

const CHART = [0.09, 0.14, 0.93, 0.52] as const;

export default defineOperationRun({
  parameters,
  caption: 'Each bar is one certified CPU resistance. Hover a slot to see the two focal nodes.',
  createInputs: ({world}) => ({
    ...createResistanceNetwork(world, 0.55),
    focalNodes: Uint32Array.of(2, 0, 4, 3, 1)
  }),
  build(builder, {positions, visibleEdges}) {
    return {
      outputs: {
        nodes: builder.upload('nodes', 'float32x2', positions),
        edges: builder.upload('edges', 'uint32x2', visibleEdges)
      }
    };
  },
  async afterRun({device, inputs, values, upload}) {
    const {vertexCount, edges, conductances} = inputs;
    const focalNodes = inputs.focalNodes.subarray(0, values.focalCount);
    const operation = new CPUPairwiseResistanceOperation({
      edges: 'edges',
      conductances: 'conductances',
      focalNodes: 'focalNodes',
      edgeCount: conductances.length,
      focalCount: focalNodes.length,
      vertexCount,
      maximumIterations: values.maximumIterations,
      output: {
        pairs: 'pairs',
        resistance: 'resistance',
        validity: 'validity',
        status: {
          complete: 'complete',
          invalidCount: 'invalidCount',
          unresolvedCount: 'unresolvedCount',
          iterationLimitReached: 'iterationLimitReached'
        }
      }
    });
    const result = await runResistanceStage(
      device,
      operation,
      {
        edges: {format: 'uint32x2', values: edges},
        conductances: {format: 'float32', values: conductances},
        focalNodes: {format: 'uint32', values: focalNodes}
      },
      ['pairs', 'resistance', 'validity', 'complete']
    );
    const certified = Float32Array.from(result['resistance'], (value, row) =>
      result['validity'][row] === 1 ? value : NaN
    );
    return {
      pairs: result['pairs'],
      certified,
      complete: result['complete'][0] === 1,
      bars: upload('resistance', 'float32', certified)
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'inspect focal pairs',
    rest: [0.3, 0.68],
    resolveAfterRun: true,
    resolve(pointer, {inputs, world, extra}) {
      if (!extra) return {readout: 'Solving…'};
      const {certified, pairs, complete} = extra;
      const {u} = getChartPosition(CHART, world, pointer.x, pointer.y);
      const row = Math.min(certified.length - 1, Math.floor(u * certified.length));
      const first = pairs[2 * row];
      const second = pairs[2 * row + 1];
      const x = getChartWorldX(CHART, world, (row + 0.5) / certified.length);
      const value = certified[row];
      return {
        glyphs: [
          {shape: 'line', from: [x, CHART[1] * world.height], to: [x, CHART[3] * world.height]},
          ...[first, second].map(node => ({
            shape: 'ring' as const,
            at: [inputs.positions[2 * node], inputs.positions[2 * node + 1]] as const,
            radius: 0.033
          }))
        ],
        readout: `${first} ↔ ${second} · ${Number.isFinite(value) ? `${value.toFixed(3)} Ω` : complete ? 'disconnected' : 'uncertified'}`
      };
    }
  },
  draw: ({outputs, extra}) => [
    {layer: 'segments', context: true, nodes: outputs.nodes, edges: outputs.edges},
    {layer: 'dots', context: true, positions: outputs.nodes, radius: 5},
    ...(extra
      ? [
          {
            layer: 'chart' as const,
            kind: 'bars' as const,
            values: extra.bars,
            rectangle: CHART,
            range: [0, 1.5] as const
          }
        ]
      : [])
  ]
});
