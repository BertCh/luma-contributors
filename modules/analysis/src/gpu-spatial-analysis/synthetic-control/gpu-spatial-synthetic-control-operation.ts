// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  DIFFERENCE_STATUS_FIELDS,
  GPUSpatialSyntheticControl,
  SYNTHETIC_STATUS_FIELDS,
  type GPUSpatialDifferenceInDifferencesOutput,
  type GPUSpatialSyntheticControlOutput
} from './gpu-spatial-synthetic-control';
import {
  SPATIAL_DIFFERENCE_IN_DIFFERENCES_INFERENCE,
  SPATIAL_SYNTHETIC_CONTROL_INFERENCE,
  validateSpatialCausalPanel,
  validateSpatialSyntheticControlOptions,
  type SpatialCausalPanelOptions,
  type SpatialSyntheticControlOptions
} from './spatial-causal-parameters';

type NamedOutput<Output extends {status: object}> = Record<
  Exclude<keyof Output, 'status'>,
  string
> & {
  status: Record<keyof Output['status'], string>;
};

const NAMED_WEIGHTS_STATUS_FIELDS = [
  'overflow',
  'candidateOverflow',
  'invalidCount',
  'inputIncomplete',
  'complete',
  'requiredCount'
] as const;

type NamedPanel = {id?: string; outcomes: string; parameters: string};

/** The same graph-value names and options build the GPU operation and its float64 CPU twin. */
export type SpatialSyntheticControlOperationProps =
  | (NamedPanel &
      SpatialSyntheticControlOptions & {
        method?: 'synthetic-control';
        output: NamedOutput<GPUSpatialSyntheticControlOutput>;
      })
  | (NamedPanel &
      SpatialCausalPanelOptions & {
        method: 'difference-in-differences';
        treatment: string;
        clusterIds: string;
        spatialWeights: {
          offsets: string;
          neighbors: string;
          weights: string;
          status?: Partial<Record<(typeof NAMED_WEIGHTS_STATUS_FIELDS)[number], string>>;
        };
        output: NamedOutput<GPUSpatialDifferenceInDifferencesOutput>;
      });

/** @internal The adapters share shape, named destinations and construction snapshots. */
export function getSpatialCausalOperationPlan(
  props: SpatialSyntheticControlOperationProps,
  gpu = true
) {
  const method = props.method;
  const id =
    props.id ??
    (method === 'difference-in-differences'
      ? 'spatial-difference-in-differences'
      : 'spatial-synthetic-control');
  validateRequirement(
    id,
    method === undefined ||
      method === 'synthetic-control' ||
      method === 'difference-in-differences',
    "method must be 'synthetic-control' or 'difference-in-differences'"
  );
  const panel = captureConstructionFields(props, [
    'unitCount',
    'periodCount',
    'preTreatmentPeriodCount'
  ]);
  const capturedPanel = captureConstructionFields(props, ['outcomes', 'parameters']);
  const panelInputs = {outcomes: capturedPanel.outcomes, parameters: capturedPanel.parameters};
  const {unitCount, periodCount} = panel;

  if (method === 'difference-in-differences') {
    validateSpatialCausalPanel(id, panel, false, gpu);
    const fields = captureConstructionFields(props, [
      'treatment',
      'clusterIds',
      'spatialWeights',
      'output'
    ]);
    validateRequirement(id, fields.output != null, 'output must be a graph value name map');
    validateRequirement(
      id,
      fields.spatialWeights != null,
      'spatialWeights must be a graph value name map'
    );
    const values = captureConstructionFields(fields.output, [
      'exposure',
      'coefficients',
      'standardErrors',
      'validity',
      'clusterCount',
      'status'
    ]);
    validateRequirement(id, values.status != null, 'output.status must be a graph value name map');
    const status = captureWritableStatusFields(
      id,
      values.status,
      DIFFERENCE_STATUS_FIELDS,
      'output.status',
      'resource-names'
    );
    const weights = captureConstructionFields(fields.spatialWeights, [
      'offsets',
      'neighbors',
      'weights',
      'status'
    ]);
    if (weights.status) {
      for (const field of ['converged', 'iterationLimitReached', 'unresolvedCount'] as const) {
        validateRequirement(
          id,
          Reflect.get(weights.status, field) === undefined,
          `spatialWeights.status.${field} cannot be qualified; verify the CSR is complete, then omit this input`
        );
      }
    }
    const weightStatus =
      weights.status && captureConstructionFields(weights.status, NAMED_WEIGHTS_STATUS_FIELDS);
    validateRequirement(
      id,
      weightStatus?.requiredCount === undefined || Boolean(weightStatus.overflow),
      'spatialWeights.status.requiredCount requires an overflow flag'
    );
    const inputs: Record<string, string> = {
      ...panelInputs,
      treatment: fields.treatment,
      clusterIds: fields.clusterIds,
      offsets: weights.offsets,
      neighbors: weights.neighbors,
      weights: weights.weights
    };
    for (const field of NAMED_WEIGHTS_STATUS_FIELDS) {
      const name = weightStatus?.[field];
      if (name !== undefined) inputs[`weights-${field}`] = name;
    }
    const outputs: Record<string, GPUContributorOperationOutput> = {
      exposure: {value: values.exposure, format: 'float32', length: unitCount},
      coefficients: {value: values.coefficients, format: 'float32', length: 3},
      standardErrors: {value: values.standardErrors, format: 'float32', length: 3},
      validity: {value: values.validity, format: 'uint32', length: 1},
      clusterCount: {value: values.clusterCount, format: 'uint32', length: 1},
      complete: {value: status.complete, format: 'uint32', length: 1},
      invalidCount: {value: status.invalidCount, format: 'uint32', length: 1},
      inputIncomplete: {value: status.inputIncomplete, format: 'uint32', length: 1}
    };
    return {
      id,
      method,
      inputs,
      outputs,
      options: panel,
      weightStatus,
      inference: SPATIAL_DIFFERENCE_IN_DIFFERENCES_INFERENCE
    };
  }

  const fields = captureConstructionFields(props, [
    'treatedUnitRow',
    'maximumIterations',
    'output'
  ]);
  const options = {
    ...panel,
    treatedUnitRow: fields.treatedUnitRow,
    maximumIterations: fields.maximumIterations
  };
  validateSpatialSyntheticControlOptions(id, options, gpu);
  validateRequirement(id, fields.output != null, 'output must be a graph value name map');
  const values = captureConstructionFields(fields.output, [
    'weights',
    'counterfactual',
    'effects',
    'fitErrors',
    'placeboStatistics',
    'pValue',
    'validity',
    'status'
  ]);
  validateRequirement(id, values.status != null, 'output.status must be a graph value name map');
  const status = captureWritableStatusFields(
    id,
    values.status,
    SYNTHETIC_STATUS_FIELDS,
    'output.status',
    'resource-names'
  );
  const outputs: Record<string, GPUContributorOperationOutput> = {
    weights: {value: values.weights, format: 'float32', length: unitCount},
    counterfactual: {value: values.counterfactual, format: 'float32', length: periodCount},
    effects: {value: values.effects, format: 'float32', length: periodCount},
    fitErrors: {value: values.fitErrors, format: 'float32x2', length: unitCount},
    placeboStatistics: {value: values.placeboStatistics, format: 'float32', length: unitCount},
    pValue: {value: values.pValue, format: 'float32', length: 1},
    validity: {value: values.validity, format: 'uint32', length: unitCount},
    complete: {value: status.complete, format: 'uint32', length: 1},
    iterationCount: {value: status.iterationCount, format: 'uint32', length: 1},
    converged: {value: status.converged, format: 'uint32', length: 1},
    iterationLimitReached: {value: status.iterationLimitReached, format: 'uint32', length: 1},
    unresolvedCount: {value: status.unresolvedCount, format: 'uint32', length: 1}
  };
  return {
    id,
    method: 'synthetic-control' as const,
    inputs: panelInputs,
    outputs,
    options,
    inference: SPATIAL_SYNTHETIC_CONTROL_INFERENCE
  };
}

/** GPUGraph operation with compile-time method and panel options and per-frame logical vector values. */
export class GPUSpatialSyntheticControlOperation extends GPUContributorOperation {
  readonly inference: GPUSpatialSyntheticControl['inference'];

  constructor(props: SpatialSyntheticControlOperationProps) {
    const plan = getSpatialCausalOperationPlan(props);
    super({
      id: plan.id,
      inputs: plan.inputs,
      outputs: plan.outputs,
      createContributor(getView) {
        const inputs = {
          id: plan.id,
          outcomes: getView('outcomes', 'float32'),
          parameters: getView('parameters', 'float32')
        };
        if (plan.method === 'difference-in-differences') {
          const status = Object.fromEntries(
            NAMED_WEIGHTS_STATUS_FIELDS.flatMap(field =>
              plan.weightStatus?.[field] === undefined
                ? []
                : [[field, getView(`weights-${field}`, 'uint32')] as const]
            )
          );
          return new GPUSpatialSyntheticControl({
            ...inputs,
            ...plan.options,
            method: plan.method,
            treatment: getView('treatment', 'uint32'),
            clusterIds: getView('clusterIds', 'uint32'),
            spatialWeights: {
              offsets: getView('offsets', 'uint32'),
              neighbors: getView('neighbors', 'uint32'),
              weights: getView('weights', 'float32'),
              status
            },
            output: {
              exposure: getView<'float32'>('exposure'),
              coefficients: getView<'float32'>('coefficients'),
              standardErrors: getView<'float32'>('standardErrors'),
              validity: getView<'uint32'>('validity'),
              clusterCount: getView<'uint32'>('clusterCount'),
              status: {
                complete: getView<'uint32'>('complete'),
                invalidCount: getView<'uint32'>('invalidCount'),
                inputIncomplete: getView<'uint32'>('inputIncomplete')
              }
            }
          });
        }
        return new GPUSpatialSyntheticControl({
          ...inputs,
          ...plan.options,
          method: plan.method,
          output: {
            weights: getView<'float32'>('weights'),
            counterfactual: getView<'float32'>('counterfactual'),
            effects: getView<'float32'>('effects'),
            fitErrors: getView<'float32x2'>('fitErrors'),
            placeboStatistics: getView<'float32'>('placeboStatistics'),
            pValue: getView<'float32'>('pValue'),
            validity: getView<'uint32'>('validity'),
            status: {
              complete: getView<'uint32'>('complete'),
              iterationCount: getView<'uint32'>('iterationCount'),
              converged: getView<'uint32'>('converged'),
              iterationLimitReached: getView<'uint32'>('iterationLimitReached'),
              unresolvedCount: getView<'uint32'>('unresolvedCount')
            }
          }
        });
      }
    });
    this.inference = plan.inference;
  }
}
