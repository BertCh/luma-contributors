// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../../analysis-core/operations/cpu-analysis-operation';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../../analysis-core/operations/cpu-operation-rows';
import {validateOperationGraphNames} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  getTypedArrayName,
  validateMaximumCount,
  validateRequirement,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  computeSpatialDifferenceInDifferencesOnCPU,
  type CPUSpatialDifferenceInDifferencesRows
} from '../cpu-spatial-causal-fit';
import {
  SPATIAL_DIFFERENCE_IN_DIFFERENCES_INFERENCE,
  validateSpatialCausalPanel,
  type SpatialCausalPanelOptions
} from '../spatial-causal-parameters';
import {
  getSpatialInterferenceOperationPlan,
  type SpatialInterferenceSensitivityOperationProps
} from './gpu-spatial-interference-sensitivity-operation';
import {
  captureInterferenceConfigurations,
  SPATIAL_INTERFERENCE_SENSITIVITY_ID
} from './interference-sensitivity-parameters';

type ConfigurationRows = Pick<
  CPUSpatialDifferenceInDifferencesRows,
  'offsets' | 'neighbors' | 'weights' | 'inputIncomplete'
>;

export type CPUSpatialInterferenceSensitivityRows = Omit<
  CPUSpatialDifferenceInDifferencesRows,
  keyof ConfigurationRows
> & {
  configurations: readonly ConfigurationRows[];
};

/**
 * Preferred sensitivity evaluator for a host-resident panel. Returns one fit and support
 * count row per configuration in caller order.
 *
 * What differs from the GPU contributor:
 * - Inherits float64 fitting and exposure accumulation, CSR content validation, and the
 *   removal of the GPU-only panel and CSR limits from computeSpatialDifferenceInDifferencesOnCPU.
 * - Accepts any nonempty configuration array. The GPU limit bounds graph command nodes.
 * - Support counts use the published float32 exposures. GPU and CPU exposure accumulation
 *   can differ near float32 underflow and overflow.
 */
export function computeSpatialInterferenceSensitivityOnCPU(
  rows: CPUSpatialInterferenceSensitivityRows,
  options: SpatialCausalPanelOptions
) {
  return fitSpatialInterferenceSensitivityOnCPU(SPATIAL_INTERFERENCE_SENSITIVITY_ID, rows, options);
}

function fitSpatialInterferenceSensitivityOnCPU(
  id: string,
  rows: CPUSpatialInterferenceSensitivityRows,
  options: SpatialCausalPanelOptions
) {
  const {configurations, outcomes, parameters, treatment, clusterIds} = rows;
  const capturedConfigurations = captureInterferenceConfigurations(id, configurations, false);
  validateSpatialCausalPanel(id, options, false, false);
  validateViewLength(id, 'outcomes', outcomes, options.unitCount * options.periodCount);
  validateViewLength(id, 'parameters', parameters, 1);
  validateViewLength(id, 'treatment', treatment, options.unitCount);
  validateViewLength(id, 'clusterIds', clusterIds, options.unitCount);
  return capturedConfigurations.map((configuration, configurationIndex) => {
    const path = `configurations[${configurationIndex}]`;
    validateRequirement(
      id,
      typeof configuration === 'object' && configuration !== null,
      `${path} must supply offsets, neighbors and weights`
    );
    const {offsets, neighbors, weights, inputIncomplete} = configuration;
    validateRequirement(
      id,
      getTypedArrayName(offsets) === 'Uint32Array',
      `${path}.offsets must be a Uint32Array`
    );
    validateRequirement(
      id,
      getTypedArrayName(neighbors) === 'Uint32Array',
      `${path}.neighbors must be a Uint32Array`
    );
    validateRequirement(
      id,
      getTypedArrayName(weights) === 'Float32Array',
      `${path}.weights must be a Float32Array`
    );
    validateViewLength(id, `${path}.offsets`, offsets, options.unitCount + 1);
    validateMaximumCount(id, `${path}.neighbors length`, neighbors.length, 0xffffffff);
    validateViewLength(id, `${path}.weights`, weights, neighbors.length);
    const fit = computeSpatialDifferenceInDifferencesOnCPU(
      {outcomes, parameters, treatment, clusterIds, offsets, neighbors, weights, inputIncomplete},
      options
    );
    const supportCounts = new Uint32Array(4);
    if (fit.inputIncomplete[0] === 0) {
      for (let unit = 0; unit < options.unitCount; unit++) {
        const group = treatment[unit];
        const dose = fit.exposure[unit];
        if (group > 1 || !Number.isFinite(dose) || dose < 0) {
          supportCounts.fill(0);
          break;
        }
        supportCounts[2 * group + Number(dose > 0)]++;
      }
    }
    return {...fit, supportCounts};
  });
}

/** CPU twin with the same named inputs, outputs and count layout as the GPU operation. */
export class CPUSpatialInterferenceSensitivityOperation extends CPUAnalysisOperation {
  readonly inference = SPATIAL_DIFFERENCE_IN_DIFFERENCES_INFERENCE;

  constructor(props: SpatialInterferenceSensitivityOperationProps) {
    const plan = getSpatialInterferenceOperationPlan(props, false);
    const {id} = plan;
    const outputs = Object.entries(plan.outputs);
    validateOperationGraphNames(
      id,
      plan.inputs,
      Object.fromEntries(outputs.map(([port, descriptor]) => [port, descriptor.value]))
    );
    super({
      id,
      inputs: plan.inputs,
      outputs: Object.fromEntries(
        outputs.map(([, descriptor]) => [
          descriptor.value,
          {type: 'vector', format: descriptor.format, length: descriptor.length}
        ])
      ),
      execute({inputs}) {
        const floats = (port: string) => getCPUOperationFloat32Rows(id, inputs, port);
        const integers = (port: string) => getCPUOperationUint32Rows(id, inputs, port);
        const configurations = plan.configurations.map(({prefix, weightStatus}) => {
          let inputIncomplete = false;
          for (const [field, value] of Object.entries(weightStatus ?? {})) {
            if (value === undefined) continue;
            const port = `${prefix}weights-${field}`;
            const word = integers(port);
            validateViewLength(id, port, word, 1);
            if (field === 'complete' ? word[0] === 0 : field !== 'requiredCount' && word[0] !== 0) {
              inputIncomplete = true;
            }
          }
          return {
            offsets: integers(prefix + 'offsets'),
            neighbors: integers(prefix + 'neighbors'),
            weights: floats(prefix + 'weights'),
            inputIncomplete
          };
        });
        const fits = fitSpatialInterferenceSensitivityOnCPU(
          id,
          {
            outcomes: floats('outcomes'),
            parameters: floats('parameters'),
            treatment: integers('treatment'),
            clusterIds: integers('clusterIds'),
            configurations
          },
          plan.options
        );
        const results: Record<string, Float32Array | Uint32Array> = Object.create(null);
        for (const [index, {prefix}] of plan.configurations.entries()) {
          const {inference: _inference, ...fit} = fits[index];
          for (const [port, values] of Object.entries(fit)) {
            results[plan.outputs[prefix + port].value] = values;
          }
        }
        return results;
      }
    });
  }
}
