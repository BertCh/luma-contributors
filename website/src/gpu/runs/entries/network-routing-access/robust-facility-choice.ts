// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURobustFacilityChoiceParameterValues,
  GPURobustFacilityChoice,
  GPU_ROBUST_FACILITY_CHOICE_SELECTION
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './robust-facility-choice.parameters';

const DECISION_COUNT = 3;
const SCENARIO_COUNT = 4;
const SCORE_RANGE = [0, 26] as const;
const DECISIONS = ['A', 'B', 'C'];
const CRITERIA = [
  {score: 'maximumRegret', label: 'Max regret', winner: 'minimaxRegret'},
  {score: 'conditionalValueAtRisk', label: 'Cost CVaR', winner: 'conditionalValueAtRisk'},
  {score: 'expectedCost', label: 'Mean cost', winner: 'expectedCost'}
] as const;

export default defineOperationRun({
  parameters,
  caption: 'Three facility plans across four synthetic scenarios. A star marks each lowest score.',
  // DISTINCT_WINNERS_COSTS from the headless spec, shifted by 8 for nonnegative costs.
  createInputs: () => ({costs: Float32Array.of(0, 10, 22, 18, 6, 6, 19, 15, 7, 9, 18, 14)}),
  build(builder, inputs) {
    const costs = builder.upload('costs', 'float32', inputs.costs);
    const confidence = builder.allocate('parameters', 'float32', 1);
    const scenarioMinimum = builder.allocate('scenario-minimum', 'float32', SCENARIO_COUNT);
    const regrets = builder.allocate('regrets', 'float32', DECISION_COUNT * SCENARIO_COUNT);
    const maximumRegret = builder.allocate('maximum-regret', 'float32', DECISION_COUNT);
    const conditionalValueAtRisk = builder.allocate('cost-cvar', 'float32', DECISION_COUNT);
    const expectedCost = builder.allocate('expected-cost', 'float32', DECISION_COUNT);
    const selectedDecisions = builder.allocate('selected-decisions', 'uint32', CRITERIA.length);
    const complete = builder.allocate('complete', 'uint32', 1);
    const invalidCount = builder.allocate('invalid-count', 'uint32', 1);
    builder.graph.add(
      new GPURobustFacilityChoice({
        decisionCount: DECISION_COUNT,
        scenarioCount: SCENARIO_COUNT,
        costs: costs.view,
        parameters: confidence.view,
        output: {
          scenarioMinimum: scenarioMinimum.view,
          regrets: regrets.view,
          maximumRegret: maximumRegret.view,
          conditionalValueAtRisk: conditionalValueAtRisk.view,
          expectedCost: expectedCost.view,
          selectedDecisions: selectedDecisions.view,
          status: {complete: complete.view, invalidCount: invalidCount.view}
        }
      })
    );
    return {
      outputs: {maximumRegret, conditionalValueAtRisk, expectedCost, selectedDecisions},
      update: values => {
        inputs.costs[SCENARIO_COUNT - 1] = values.costs;
        costs.write(inputs.costs);
        confidence.write(getGPURobustFacilityChoiceParameterValues(values.alpha));
      }
    };
  },
  interaction: bindAxes<unknown, {selectedDecisions: RunBuffer<'uint32'>}>(parameters, {
    kind: 'pad',
    hint: 'vary risk, cost',
    x: 'alpha',
    y: 'costs',
    decorate: (values, pointer, {outputs, peek}) => {
      const selection = peek(outputs.selectedDecisions);
      const winners = selection ? Array.from(selection) : [];
      const labels = winners.map(decision => DECISIONS[decision] ?? '–').join('/');
      return {
        focus: winners,
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `alpha ${values.alpha.toFixed(3)} · A cost ${values.costs}${labels ? ` · ${labels}` : ''}`
      };
    }
  }),
  draw: ({interaction, outputs, world}) =>
    CRITERIA.flatMap(({score, label, winner}, index) => {
      const rectangle = [0.04 + index / 3, 0.33, 0.29 + index / 3, 0.86] as const;
      const selected = Array.isArray(interaction.focus)
        ? interaction.focus[GPU_ROBUST_FACILITY_CHOICE_SELECTION[winner]]
        : undefined;
      const axes = createChartAxes({
        rectangle: getChartRectangle(world, rectangle),
        x: {
          categories: DECISIONS.map((decision, row) =>
            row === selected ? `${decision}*` : decision
          ),
          title: label
        },
        y: {range: SCORE_RANGE, ticks: [10, 20]}
      });
      return [
        {layer: 'text', ...axes.grid},
        {layer: 'chart', kind: 'bars', values: outputs[score], range: SCORE_RANGE, rectangle},
        {layer: 'text', labels: axes.labels, rules: axes.rules}
      ];
    })
});
