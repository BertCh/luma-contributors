// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {COUNTER_RANDOM_STREAM_WGSL} from '../../../analysis-core/counter-random-stream/index';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  MAXIMUM_MULTILEVEL_MONTE_CARLO_COST,
  MINIMUM_MULTILEVEL_MONTE_CARLO_COST,
  MONTE_CARLO_PARAMETER_WORD
} from '../../../analysis-core/multilevel-monte-carlo/multilevel-monte-carlo-parameters';
import {RUNOFF_PARAMETER_SLOT} from '../terrain-surface-runoff-parameters';

export const RESET_RUNOFF_SCENARIO_WGSL = /* wgsl */ `
  if (index < CELL_COUNT) {
    depth[depthOffset + index] = 0.0;
    remainder[remainderOffset + index] = 0.0;
    maximumDepth[maximumDepthOffset + index] = 0.0;
  }
  discharge[dischargeOffset + index] = 0.0;
`;

export const PREPARE_RUNOFF_SCENARIO_DECLARATIONS_WGSL =
  COUNTER_RANDOM_STREAM_WGSL +
  GET_NAN_WGSL +
  IS_FINITE_VALUE_WGSL +
  /* wgsl */ `
override TIME_STEP: f32;
override COLUMN_SPACING: f32;
override ROW_SPACING: f32;
override SCENARIO_LANE: u32;
override SAMPLE_INDEX: u32;
override FORCING_SEED: u32 = 0u;
`;

export function getPrepareRunoffScenarioWGSL(
  usesMonteCarloKey: boolean,
  multiplierRow: number | undefined
): string {
  return /* wgsl */ `
  var value = templateWords[templateWordsOffset + index];
  if (index == ${RUNOFF_PARAMETER_SLOT.rainfallRate}u) {
    let scenario = SCENARIO_LANE + ${usesMonteCarloKey ? 'seedWords[seedWordsOffset + 1u]' : '0u'};
    let seed = ${usesMonteCarloKey ? 'seedWords[seedWordsOffset]' : 'FORCING_SEED'};
    let draw = counterRandomUniform(CounterRandomKey(seed, scenario, SAMPLE_INDEX, 0u, 0u));
    let minimumRate = forcing[forcingOffset];
    let rateRange = forcing[forcingOffset + 1u];
    let multiplier = ${multiplierRow === undefined ? '1.0' : `multipliers[multipliersOffset + ${multiplierRow}u]`};
    let accepted = isFiniteValue(minimumRate) && minimumRate >= 0.0 &&
      isFiniteValue(rateRange) && rateRange >= 0.0 &&
      isFiniteValue(minimumRate + rateRange) &&
      isFiniteValue(multiplier) && multiplier >= 0.0 &&
      templateWords[templateWordsOffset] == COLUMN_SPACING &&
      templateWords[templateWordsOffset + 1u] == ROW_SPACING;
    let rainRate = (minimumRate + rateRange * draw) * multiplier;
    value = select(getNaN(), rainRate, accepted);
  } else if (index == ${RUNOFF_PARAMETER_SLOT.timeStep}u) {
    value = TIME_STEP;
  }
  settings[settingsOffset + index] = value;
`;
}

export const PUBLISH_RUNOFF_SCENARIO_DECLARATIONS_WGSL = GET_NAN_WGSL + IS_FINITE_VALUE_WGSL;

export function getPublishEagerRunoffCostWGSL(coarseCount: number, fineCount: number): string {
  return /* wgsl */ `
  let coarseCost = bitcast<f32>(settings[settingsOffset + ${MONTE_CARLO_PARAMETER_WORD.costs}u]);
  let fineCost = bitcast<f32>(settings[settingsOffset + ${MONTE_CARLO_PARAMETER_WORD.costs + 1}u]);
  let minimumCost = ${getWGSLFloatLiteral(MINIMUM_MULTILEVEL_MONTE_CARLO_COST)};
  let maximumCost = ${getWGSLFloatLiteral(MAXIMUM_MULTILEVEL_MONTE_CARLO_COST)};
  let valid = isFiniteValue(coarseCost) && coarseCost >= minimumCost && coarseCost <= maximumCost &&
    isFiniteValue(fineCost) && fineCost >= minimumCost && fineCost <= maximumCost;
  let cost = ${coarseCount}.0 * coarseCost + ${fineCount}.0 * fineCost;
  eagerCost[eagerCostOffset] = select(getNaN(), cost, valid);
`;
}

export function getPublishRunoffScenarioWGSL(
  outputIndex: string,
  observationIndex: number,
  observationCount: number,
  objective: boolean
): string {
  const destination = `result[resultOffset + ${outputIndex}]`;
  return /* wgsl */ `
  var value = stored[storedOffset];
  var valid = complete[completeOffset] == 1u && isFiniteValue(value);
  ${
    objective
      ? /* wgsl */ `
  let observed = observedVolume[observedVolumeOffset + ${observationIndex}u];
  valid = valid && isFiniteValue(observed) && observed >= 0.0;
  let error = value - observed;
  value = error * (error / ${observationCount}.0);
  ${
    observationIndex > 0
      ? `
  let previous = ${destination};
  valid = valid && isFiniteValue(previous);
  value += previous;
  `
      : ''
  }
  `
      : ''
  }
  ${destination} = select(getNaN(), value, valid && isFiniteValue(value));
`;
}
