// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURobustFacilityChoiceParameterValues,
  GPUFacilityScenarioEvaluation,
  GPU_ROBUST_FACILITY_CHOICE_SELECTION
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {defineOperationRun, type RunBuffer, type RunLayer} from '../../define-run';
import {bindAxes} from '../../interaction';
import {createChartAxes, getChartRectangle} from '../../text';
import {parameters} from './facility-scenario-evaluation.parameters';

const CANDIDATE_IDS = [91, 12, 43];
const SELECT_COUNT = 2;
const SCENARIO_COUNT = 4;
const DEMAND_COUNT = 4;
const DECISION_COUNT = CANDIDATE_IDS.length;
const CELL_COUNT = DECISION_COUNT * SCENARIO_COUNT;
const COST_RANGE = [0, 26] as const;
const CRITERIA = [
  {score: 'maximumRegret', label: 'Max regret', winner: 'minimaxRegret'},
  {score: 'conditionalValueAtRisk', label: 'Cost CVaR', winner: 'conditionalValueAtRisk'},
  {score: 'expectedCost', label: 'Mean cost', winner: 'expectedCost'}
] as const;

export default defineOperationRun({
  parameters,
  caption: 'Four synthetic demand scenarios per plan. Stars mark the winning candidate IDs.',
  // The headless fixture enumerates all two-site plans over these three facilities.
  createInputs: () => ({
    demand: Float32Array.of(0, 6, 7, 1, 4, 0, 3, 4, 4, 1, 0, 10, 4, 1, 0, 8),
    travelCosts: Float32Array.of(0, 1, 1, 2, 1, 0, 1, 2, 1, 1, 0, 2),
    selectedFacilities: Uint32Array.of(1, 2, 2, 0, 0, 1)
  }),
  build(builder, inputs) {
    const demand = builder.upload('demand', 'float32', inputs.demand);
    const confidence = builder.allocate('parameters', 'float32', 1);
    const costs = builder.allocate('costs', 'float32', CELL_COUNT);
    const maximumRegret = builder.allocate('maximum-regret', 'float32', DECISION_COUNT);
    const conditionalValueAtRisk = builder.allocate('cost-cvar', 'float32', DECISION_COUNT);
    const expectedCost = builder.allocate('expected-cost', 'float32', DECISION_COUNT);
    const selectedDecisionIds = builder.allocate(
      'selected-decision-ids',
      'uint32',
      CRITERIA.length
    );
    builder.graph.add(
      new GPUFacilityScenarioEvaluation({
        decisionCount: DECISION_COUNT,
        scenarioCount: SCENARIO_COUNT,
        candidateIds: builder.upload('candidate-ids', 'uint32', Uint32Array.from(CANDIDATE_IDS))
          .view,
        parameters: confidence.view,
        scenario: {
          kind: 'demand',
          facilityCount: 3,
          selectCount: SELECT_COUNT,
          demandCount: DEMAND_COUNT,
          selectedFacilities: builder.upload('facility-rows', 'uint32', inputs.selectedFacilities)
            .view,
          travelCosts: builder.upload('travel-costs', 'float32', inputs.travelCosts).view,
          demand: demand.view
        },
        output: {
          costs: costs.view,
          scenarioMinimum: builder.allocate('scenario-minimum', 'float32', SCENARIO_COUNT).view,
          regrets: builder.allocate('regrets', 'float32', CELL_COUNT).view,
          maximumRegret: maximumRegret.view,
          conditionalValueAtRisk: conditionalValueAtRisk.view,
          expectedCost: expectedCost.view,
          selectedDecisions: builder.allocate('selected-decisions', 'uint32', CRITERIA.length).view,
          selectedDecisionIds: selectedDecisionIds.view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            invalidCount: builder.allocate('invalid-count', 'uint32', 1).view,
            inputIncomplete: builder.allocate('input-incomplete', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {costs, maximumRegret, conditionalValueAtRisk, expectedCost, selectedDecisionIds},
      update: values => {
        inputs.demand[0] = values.demand;
        demand.write(inputs.demand);
        confidence.write(getGPURobustFacilityChoiceParameterValues(values.alpha));
      }
    };
  },
  interaction: bindAxes<unknown, {selectedDecisionIds: RunBuffer<'uint32'>}>(parameters, {
    kind: 'pad',
    hint: 'vary risk and demand',
    x: 'alpha',
    y: 'demand',
    decorate: (values, pointer, {outputs, peek}) => {
      const selected = peek(outputs.selectedDecisionIds);
      return {
        focus: selected ? Array.from(selected) : [],
        glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
        readout: `alpha ${values.alpha.toFixed(3)} · demand ${values.demand}`
      };
    }
  }),
  draw: ({interaction, outputs, world}) => {
    const costRectangle = [0.08, 0.69, 0.94, 0.91] as const;
    const costAxes = createChartAxes({
      rectangle: getChartRectangle(world, costRectangle),
      x: {categories: CANDIDATE_IDS.map(String), title: 'Scenario costs by plan'},
      y: {range: COST_RANGE, ticks: [10, 20]}
    });
    return [
      {layer: 'text', ...costAxes.grid},
      {
        layer: 'chart',
        kind: 'bars',
        values: outputs.costs,
        range: COST_RANGE,
        rectangle: costRectangle
      },
      {layer: 'text', labels: costAxes.labels, rules: costAxes.rules},
      ...CRITERIA.flatMap<RunLayer>(({score, label, winner}, index) => {
        const rectangle = [0.04 + index / 3, 0.23, 0.29 + index / 3, 0.52] as const;
        const selected = Array.isArray(interaction.focus)
          ? interaction.focus[GPU_ROBUST_FACILITY_CHOICE_SELECTION[winner]]
          : undefined;
        const axes = createChartAxes({
          rectangle: getChartRectangle(world, rectangle),
          x: {
            categories: CANDIDATE_IDS.map(candidate =>
              candidate === selected ? `${candidate}*` : String(candidate)
            ),
            title: label
          },
          y: {range: COST_RANGE, ticks: [10, 20]}
        });
        return [
          {layer: 'text', ...axes.grid},
          {layer: 'chart', kind: 'bars', values: outputs[score], range: COST_RANGE, rectangle},
          {layer: 'text', labels: axes.labels, rules: axes.rules}
        ];
      })
    ];
  }
});
