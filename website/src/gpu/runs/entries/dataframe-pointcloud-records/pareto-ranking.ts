// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUParetoRankingParameterValues,
  GPUParetoRanking,
  GPU_PARETO_RANKING_MISSING_ROW
} from '@luma-contributors/analysis/dataframe-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {chooseSticky, createPointIndex} from '../../pick';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './pareto-ranking.parameters';

const OBJECTIVE_COUNT = 2;
const WEIGHTS = [
  [1, 0],
  [0, 1],
  [1, 1],
  [5, 2],
  [0, 0]
];
const COST_RANGE = [0, 6] as const;
const BENEFIT_RANGE = [0, 7] as const;

function createInputs({world}: {world: {width: number; height: number}}) {
  // The three-front test's finite rows, with the masked candidate moved inside the plot.
  const objectives = Float32Array.of(1, 1, 2, 3, 3, 6, 2, 3, 3, 2, 4, 4, 5, 1, 5, 5);
  const mask = Uint32Array.of(2, 1, 1, 1, 1, 1, 1, 0);
  const rectangle = getChartRectangle(world, [0.1, 0.22, 0.9, 0.86]);
  const [left, bottom, right, top] = rectangle;
  const positions = objectives.map((value, index) =>
    index % OBJECTIVE_COUNT === 0
      ? left + ((right - left) * value) / COST_RANGE[1]
      : bottom + ((top - bottom) * value) / BENEFIT_RANGE[1]
  );
  // Separate the two equal candidates for picking, keeping their objective inputs identical.
  positions[2] -= world.width * 0.017;
  positions[6] += world.width * 0.017;
  const axes = createChartAxes({
    rectangle,
    x: {range: COST_RANGE, ticks: [0, 2, 4, 6], title: 'Cost'},
    y: {range: BENEFIT_RANGE, ticks: [0, 2, 4, 6], title: 'Benefit'}
  });
  return {objectives, mask, positions, axes, index: createPointIndex(positions), focus: -1};
}

type Outputs = {
  positions: RunBuffer<'float32x2'>;
  rank: RunBuffer<'uint32'>;
  validity: RunBuffer<'uint32'>;
  crowdingDistance: RunBuffer<'float32'>;
  bestFraction: RunBuffer<'float32'>;
};

export default defineOperationRun<ReturnType<typeof createInputs>, Outputs>({
  parameters,
  caption:
    'Color shows Pareto front and halos show weighted win share for illustrative candidates.',
  createInputs,
  rebuildOn: ['maximumIterations'],
  build(builder, inputs, values) {
    const objectives = builder.upload('objectives', 'float32', inputs.objectives);
    const mask = builder.upload('mask', 'uint32', inputs.mask);
    const positions = builder.upload('positions', 'float32x2', inputs.positions);
    const rowCount = inputs.mask.length;
    const weightVectorCount = WEIGHTS.length;
    const parameterBuffer = builder.allocate(
      'parameters',
      'float32',
      (1 + weightVectorCount) * OBJECTIVE_COUNT
    );
    const rank = builder.allocate('rank', 'uint32', rowCount);
    const validity = builder.allocate('validity', 'uint32', rowCount);
    const crowdingDistance = builder.allocate('crowding-distance', 'float32', rowCount);
    const bestFraction = builder.allocate('best-fraction', 'float32', rowCount);
    const status = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUParetoRanking({
        objectives: objectives.view,
        mask: mask.view,
        objectiveCount: OBJECTIVE_COUNT,
        weightVectorCount,
        maximumIterations: values.maximumIterations,
        parameters: parameterBuffer.view,
        output: {
          rank: rank.view,
          validity: validity.view,
          crowdingDistance: crowdingDistance.view,
          dominanceCount: builder.allocate('dominance-count', 'uint32', rowCount).view,
          bestRows: builder.allocate('best-rows', 'uint32', weightVectorCount).view,
          bestFraction: bestFraction.view,
          status: {
            iterationCount: status('iteration-count'),
            converged: status('converged'),
            iterationLimitReached: status('iteration-limit-reached'),
            unresolvedCount: status('unresolved-count'),
            invalidCount: status('invalid-count')
          }
        }
      })
    );
    return {
      outputs: {positions, rank, validity, crowdingDistance, bestFraction},
      update: current => {
        parameterBuffer.write(
          getGPUParetoRankingParameterValues({
            directions: ['minimize', current.directions === 0 ? 'maximize' : 'minimize'],
            weights: WEIGHTS
          })
        );
      }
    };
  },
  interaction: {
    kind: 'probe',
    hint: 'probe a candidate',
    rest: ({inputs, world}) => [
      inputs.positions[4] / world.width,
      1 - inputs.positions[5] / world.height
    ],
    resolve(pointer, {inputs, outputs, peek}) {
      const row = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.focus);
      inputs.focus = row;
      if (row < 0) return {readout: 'probe a candidate'};
      const rank = peek(outputs.rank)?.[row];
      const valid = peek(outputs.validity)?.[row];
      const distance = peek(outputs.crowdingDistance)?.[row];
      const fraction = peek(outputs.bestFraction)?.[row];
      const front =
        rank === undefined
          ? '…'
          : rank === GPU_PARETO_RANKING_MISSING_ROW
            ? 'unresolved'
            : `front ${rank}`;
      const wins = fraction === undefined ? '…' : `${Math.round(fraction * 100)}% wins`;
      const crowding =
        distance === Infinity
          ? ' · boundary'
          : distance !== undefined && Number.isFinite(distance)
            ? ` · crowd ${distance.toFixed(2)}`
            : '';
      return {
        glyphs: [
          {
            shape: 'ring',
            at: [inputs.positions[row * 2], inputs.positions[row * 2 + 1]],
            radius: 0.055
          }
        ],
        readout: valid === 0 ? 'masked candidate' : `${front} · ${wins}${crowding}`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {layer: 'text', context: true, ...inputs.axes.grid},
    {layer: 'dots', context: true, positions: outputs.positions, radius: 6},
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.bestFraction,
      radius: 27,
      range: [0, 1],
      fade: true
    },
    {
      layer: 'dots',
      positions: outputs.positions,
      values: outputs.rank,
      radius: 17,
      ramp: 'categorical',
      fade: true
    },
    {layer: 'text', context: true, ...inputs.axes}
  ]
});
