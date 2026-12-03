// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  validateOperationGraphNames
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUParetoRanking,
  type GPUParetoRankingOutput,
  type GPUParetoRankingStatus
} from './gpu-pareto-ranking';
import {
  GPU_PARETO_RANKING_MAXIMUM_ITERATIONS,
  GPU_PARETO_RANKING_MAXIMUM_OBJECTIVE_COUNT,
  GPU_PARETO_RANKING_MAXIMUM_ROW_COUNT,
  GPU_PARETO_RANKING_MAXIMUM_WEIGHT_VECTOR_COUNT
} from './pareto-ranking-parameters';

/** Named graph values and fixed dimensions shared by the GPU and CPU Pareto operations. */
export type ParetoRankingOperationProps = {
  id?: string;
  rowCount: number;
  objectiveCount: number;
  weightVectorCount: number;
  maximumIterations?: number;
  objectives: string;
  parameters: string;
  mask?: string;
  output: Record<Exclude<keyof GPUParetoRankingOutput, 'status'>, string> & {
    status: Record<keyof GPUParetoRankingStatus, string>;
  };
};

/** @internal Validate and snapshot the port map common to both operation forms. */
export function getParetoRankingOperationPorts(inputProps: ParetoRankingOperationProps) {
  const props = captureConstructionFields(inputProps, [
    'id',
    'rowCount',
    'objectiveCount',
    'weightVectorCount',
    'maximumIterations',
    'objectives',
    'parameters',
    'mask',
    'output'
  ]);
  const {rowCount, objectiveCount, weightVectorCount, maximumIterations} = props;
  const id = props.id ?? 'GPUParetoRanking';
  validateCapacity(id, 'rowCount', rowCount, 1, GPU_PARETO_RANKING_MAXIMUM_ROW_COUNT);
  validateCapacity(
    id,
    'objectiveCount',
    objectiveCount,
    1,
    GPU_PARETO_RANKING_MAXIMUM_OBJECTIVE_COUNT
  );
  validateCapacity(
    id,
    'weightVectorCount',
    weightVectorCount,
    1,
    GPU_PARETO_RANKING_MAXIMUM_WEIGHT_VECTOR_COUNT
  );
  if (maximumIterations !== undefined) {
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_PARETO_RANKING_MAXIMUM_ITERATIONS
    );
  }
  validateRequirement(id, Boolean(props.output), 'output must contain result names');
  const {status, ...output} = captureConstructionFields(props.output, [
    'rank',
    'crowdingDistance',
    'dominanceCount',
    'validity',
    'bestRows',
    'bestFraction',
    'status'
  ]);
  validateRequirement(id, Boolean(status), 'output.status must contain status names');
  const statusNames = captureWritableStatusFields(
    id,
    status,
    ['iterationCount', 'converged', 'iterationLimitReached', 'unresolvedCount', 'invalidCount'],
    'output.status',
    'resource-names'
  );
  // Specify each required name, so a property missing from the caller's object is also refused.
  const outputs = {
    rank: {value: output.rank, format: 'uint32', length: rowCount},
    crowdingDistance: {value: output.crowdingDistance, format: 'float32', length: rowCount},
    dominanceCount: {value: output.dominanceCount, format: 'uint32', length: rowCount},
    validity: {value: output.validity, format: 'uint32', length: rowCount},
    bestRows: {value: output.bestRows, format: 'uint32', length: weightVectorCount},
    bestFraction: {value: output.bestFraction, format: 'float32', length: rowCount},
    iterationCount: {value: statusNames.iterationCount, format: 'uint32', length: 1},
    converged: {value: statusNames.converged, format: 'uint32', length: 1},
    iterationLimitReached: {value: statusNames.iterationLimitReached, format: 'uint32', length: 1},
    unresolvedCount: {value: statusNames.unresolvedCount, format: 'uint32', length: 1},
    invalidCount: {value: statusNames.invalidCount, format: 'uint32', length: 1}
  } as const;
  const inputs: Record<string, string> = {
    objectives: props.objectives,
    parameters: props.parameters
  };
  if (props.mask !== undefined) inputs['mask'] = props.mask;
  validateOperationGraphNames(
    id,
    inputs,
    Object.fromEntries(Object.entries(outputs).map(([name, {value}]) => [name, value]))
  );
  return {id, rowCount, objectiveCount, weightVectorCount, maximumIterations, inputs, outputs};
}

/** GPU Pareto ranking in a mixed GPUGraph. The named packed inputs may change on each execution. */
export class GPUParetoRankingOperation extends GPUContributorOperation {
  constructor(props: ParetoRankingOperationProps) {
    const {id, rowCount, objectiveCount, weightVectorCount, maximumIterations, inputs, outputs} =
      getParetoRankingOperationPorts(props);
    super({
      id,
      inputs,
      outputs,
      createContributor: getView => {
        const objectives = getView('objectives', 'float32');
        validateRequirement(
          id,
          objectives.length === rowCount * objectiveCount,
          `objectives must have ${rowCount * objectiveCount} rows`
        );
        return new GPUParetoRanking({
          id,
          objectiveCount,
          weightVectorCount,
          maximumIterations,
          objectives,
          parameters: getView('parameters', 'float32'),
          mask: inputs['mask'] === undefined ? undefined : getView('mask', 'uint32'),
          output: {
            rank: getView<'uint32'>('rank'),
            crowdingDistance: getView<'float32'>('crowdingDistance'),
            dominanceCount: getView<'uint32'>('dominanceCount'),
            validity: getView<'uint32'>('validity'),
            bestRows: getView<'uint32'>('bestRows'),
            bestFraction: getView<'float32'>('bestFraction'),
            status: {
              iterationCount: getView<'uint32'>('iterationCount'),
              converged: getView<'uint32'>('converged'),
              iterationLimitReached: getView<'uint32'>('iterationLimitReached'),
              unresolvedCount: getView<'uint32'>('unresolvedCount'),
              invalidCount: getView<'uint32'>('invalidCount')
            }
          }
        });
      }
    });
  }
}
