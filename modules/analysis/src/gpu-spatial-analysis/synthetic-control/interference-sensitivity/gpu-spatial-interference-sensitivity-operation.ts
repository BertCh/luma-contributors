// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../../analysis-core/operations/gpu-contributor-operation';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  getSpatialCausalOperationPlan,
  type SpatialSyntheticControlOperationProps
} from '../gpu-spatial-synthetic-control-operation';
import {
  SPATIAL_DIFFERENCE_IN_DIFFERENCES_INFERENCE,
  validateSpatialCausalPanel
} from '../spatial-causal-parameters';
import {GPUSpatialInterferenceSensitivity} from './gpu-spatial-interference-sensitivity';
import {
  captureInterferenceConfigurations,
  SPATIAL_INTERFERENCE_SENSITIVITY_ID
} from './interference-sensitivity-parameters';

type NamedDifferenceProps = Extract<
  SpatialSyntheticControlOperationProps,
  {method: 'difference-in-differences'}
>;

/** Shared graph value names for the GPU operation and its CPU twin. */
export type SpatialInterferenceSensitivityOperationProps = Omit<
  NamedDifferenceProps,
  'method' | 'spatialWeights' | 'output'
> & {
  configurations: readonly {
    spatialWeights: NamedDifferenceProps['spatialWeights'];
    output: NamedDifferenceProps['output'] & {supportCounts: string};
  }[];
};

/** @internal Snapshot and validate graph port declarations for both operation forms. */
export function getSpatialInterferenceOperationPlan(
  props: SpatialInterferenceSensitivityOperationProps,
  gpu: boolean
) {
  const {id = SPATIAL_INTERFERENCE_SENSITIVITY_ID, configurations} = captureConstructionFields(
    props,
    ['id', 'configurations']
  );
  const options = captureConstructionFields(props, [
    'unitCount',
    'periodCount',
    'preTreatmentPeriodCount'
  ]);
  const panelInputs = captureConstructionFields(props, [
    'outcomes',
    'parameters',
    'treatment',
    'clusterIds'
  ]);
  const capturedConfigurations = captureInterferenceConfigurations(id, configurations, gpu);
  validateSpatialCausalPanel(id, options, false, gpu);
  const inputs: Record<string, string> = {...panelInputs};
  const outputs: Record<string, GPUContributorOperationOutput> = {};
  const configurationPlans = capturedConfigurations.map((configuration, configurationIndex) => {
    const name = `configurations[${configurationIndex}]`;
    const prefix = `configuration-${configurationIndex}-`;
    validateRequirement(
      id,
      typeof configuration === 'object' && configuration !== null,
      `${name} must supply spatialWeights and output`
    );
    const {spatialWeights, output} = captureConstructionFields(configuration, [
      'spatialWeights',
      'output'
    ]);
    validateRequirement(
      id,
      typeof output === 'object' && output !== null,
      `${name}.output must be a graph value name map`
    );
    const {supportCounts} = captureConstructionFields(output, ['supportCounts']);
    const plan = getSpatialCausalOperationPlan(
      {
        ...options,
        ...panelInputs,
        id: `${id}-configuration-${configurationIndex}`,
        method: 'difference-in-differences',
        spatialWeights,
        output
      },
      gpu
    );
    const weightStatus =
      plan.method === 'difference-in-differences' ? plan.weightStatus : undefined;
    for (const [port, value] of Object.entries(plan.inputs)) {
      if (!Object.hasOwn(panelInputs, port)) inputs[prefix + port] = value;
    }
    for (const [port, descriptor] of Object.entries(plan.outputs)) {
      outputs[prefix + port] = descriptor;
    }
    outputs[prefix + 'supportCounts'] = {value: supportCounts, format: 'uint32x4', length: 1};
    return {prefix, weightStatus};
  });
  return {id, options, inputs, outputs, configurations: configurationPlans};
}

/** Spatial interference sensitivity with logical graph names in place of packed views. */
export class GPUSpatialInterferenceSensitivityOperation extends GPUContributorOperation {
  readonly inference = SPATIAL_DIFFERENCE_IN_DIFFERENCES_INFERENCE;

  constructor(props: SpatialInterferenceSensitivityOperationProps) {
    const plan = getSpatialInterferenceOperationPlan(props, true);
    super({
      id: plan.id,
      inputs: plan.inputs,
      outputs: plan.outputs,
      createContributor(getView) {
        return new GPUSpatialInterferenceSensitivity({
          ...plan.options,
          id: plan.id,
          outcomes: getView('outcomes', 'float32'),
          parameters: getView('parameters', 'float32'),
          treatment: getView('treatment', 'uint32'),
          clusterIds: getView('clusterIds', 'uint32'),
          configurations: plan.configurations.map(({prefix, weightStatus}) => ({
            spatialWeights: {
              offsets: getView(prefix + 'offsets', 'uint32'),
              neighbors: getView(prefix + 'neighbors', 'uint32'),
              weights: getView(prefix + 'weights', 'float32'),
              status: Object.fromEntries(
                Object.entries(weightStatus ?? {}).flatMap(([field, name]) =>
                  name === undefined
                    ? []
                    : [[field, getView(`${prefix}weights-${field}`, 'uint32')] as const]
                )
              )
            },
            output: {
              exposure: getView<'float32'>(prefix + 'exposure'),
              coefficients: getView<'float32'>(prefix + 'coefficients'),
              standardErrors: getView<'float32'>(prefix + 'standardErrors'),
              validity: getView<'uint32'>(prefix + 'validity'),
              clusterCount: getView<'uint32'>(prefix + 'clusterCount'),
              supportCounts: getView<'uint32x4'>(prefix + 'supportCounts'),
              status: {
                complete: getView<'uint32'>(prefix + 'complete'),
                invalidCount: getView<'uint32'>(prefix + 'invalidCount'),
                inputIncomplete: getView<'uint32'>(prefix + 'inputIncomplete')
              }
            }
          }))
        });
      }
    });
  }
}
