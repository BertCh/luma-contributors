// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  COREGIONALIZATION_FIT_STATUS_FIELDS,
  GPUCoregionalizationFit
} from './gpu-coregionalization-fit';
import {
  validateCoregionalizationFitOptions,
  type CoregionalizationFitOptions
} from './coregionalization-parameters';

/** Same logical values and props for the GPU operation and its CPU twin. */
export type CoregionalizationFitOperationProps = CoregionalizationFitOptions & {
  id?: string;
  distances: string;
  semivariances: string;
  pairCounts: string;
  parameters: string;
  output: {
    matrices: string;
    loadings: string;
    diagnostics: string;
    status: {
      validity: string;
      iterationCount: string;
      converged: string;
      iterationLimitReached: string;
      invalidCount: string;
    };
  };
};

/** @internal Keep both operation forms on the same construction-time shape and port contract. */
export function snapshotCoregionalizationFitOperationProps(
  props: CoregionalizationFitOperationProps
): CoregionalizationFitOperationProps {
  const snapshot = captureConstructionFields(props, [
    'id',
    'layout',
    'variableCount',
    'structureCount',
    'maximumIterations',
    'distances',
    'semivariances',
    'pairCounts',
    'parameters',
    'output'
  ]);
  const id = snapshot.id ?? 'coregionalization-fit';
  const output = captureConstructionFields(snapshot.output, [
    'matrices',
    'loadings',
    'diagnostics',
    'status'
  ]);
  validateRequirement(
    id,
    output.status !== null && typeof output.status === 'object',
    'output.status must contain all five status names'
  );
  const status = captureWritableStatusFields(
    id,
    output.status,
    COREGIONALIZATION_FIT_STATUS_FIELDS,
    'output.status',
    'resource-names'
  );
  for (const field of COREGIONALIZATION_FIT_STATUS_FIELDS) {
    validateRequirement(
      id,
      typeof status[field] === 'string' && status[field].length > 0,
      `output.status.${field} must be a non-empty graph value name`
    );
  }
  return Object.freeze({
    ...snapshot,
    output: Object.freeze({...output, status})
  });
}

/**
 * LMC fitter as a GPUGraph operation.
 * Compile-time: shape and sweep budget. Per-frame: input graph values.
 */
export class GPUCoregionalizationFitOperation extends GPUContributorOperation {
  constructor(props: CoregionalizationFitOperationProps) {
    props = snapshotCoregionalizationFitOperationProps(props);
    const id = props.id ?? 'coregionalization-fit';
    validateCoregionalizationFitOptions(id, props, true);
    const length = props.structureCount * props.variableCount ** 2;
    super({
      id,
      inputs: {
        distances: props.distances,
        semivariances: props.semivariances,
        pairCounts: props.pairCounts,
        parameters: props.parameters
      },
      outputs: {
        matrices: {value: props.output.matrices, format: 'float32', length},
        loadings: {value: props.output.loadings, format: 'float32', length},
        diagnostics: {value: props.output.diagnostics, format: 'float32x4', length: 1},
        ...Object.fromEntries(
          Object.entries(props.output.status).map(([name, value]) => [
            name,
            {value, format: 'uint32' as const, length: 1}
          ])
        )
      },
      createContributor: getView =>
        new GPUCoregionalizationFit({
          ...props,
          distances: getView('distances', 'float32'),
          semivariances: getView('semivariances', 'float32'),
          pairCounts: getView('pairCounts', 'uint32'),
          parameters: getView('parameters', 'float32'),
          output: {
            matrices: getView<'float32'>('matrices'),
            loadings: getView<'float32'>('loadings'),
            diagnostics: getView<'float32x4'>('diagnostics'),
            status: {
              validity: getView<'uint32'>('validity'),
              iterationCount: getView<'uint32'>('iterationCount'),
              converged: getView<'uint32'>('converged'),
              iterationLimitReached: getView<'uint32'>('iterationLimitReached'),
              invalidCount: getView<'uint32'>('invalidCount')
            }
          }
        })
    });
  }
}
