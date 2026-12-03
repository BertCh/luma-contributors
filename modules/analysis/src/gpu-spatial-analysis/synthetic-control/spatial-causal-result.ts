// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getSpatialCausalOperationPlan,
  type SpatialSyntheticControlOperationProps
} from './gpu-spatial-synthetic-control-operation';

/** Attach the estimand and assumptions to the packed CPU readback of either graph operation. */
export function readSpatialCausalResult(
  props: SpatialSyntheticControlOperationProps,
  rows: Readonly<Record<string, Float32Array | Uint32Array | Int32Array>>
) {
  const plan = getSpatialCausalOperationPlan(props, false);
  const floats = (port: string) => {
    const descriptor = plan.outputs[port];
    const values = rows[descriptor.value];
    validateRequirement(
      plan.id,
      values instanceof Float32Array,
      `result.${port} must be packed ${descriptor.format} rows`
    );
    validateViewLength(
      plan.id,
      `result.${port}`,
      values,
      descriptor.length * (descriptor.format === 'float32x2' ? 2 : 1)
    );
    return values;
  };
  const integers = (port: string) => {
    const descriptor = plan.outputs[port];
    const values = rows[descriptor.value];
    validateRequirement(
      plan.id,
      values instanceof Uint32Array,
      `result.${port} must be packed uint32 rows`
    );
    validateViewLength(plan.id, `result.${port}`, values, descriptor.length);
    return values;
  };

  const common = {complete: integers('complete')[0]};
  if (plan.method === 'difference-in-differences') {
    return {
      method: plan.method,
      inference: plan.inference,
      exposure: floats('exposure'),
      coefficients: floats('coefficients'),
      standardErrors: floats('standardErrors'),
      validity: integers('validity')[0],
      clusterCount: integers('clusterCount')[0],
      status: {
        ...common,
        invalidCount: integers('invalidCount')[0],
        inputIncomplete: integers('inputIncomplete')[0]
      }
    };
  }
  return {
    method: plan.method,
    inference: plan.inference,
    weights: floats('weights'),
    counterfactual: floats('counterfactual'),
    effects: floats('effects'),
    fitErrors: floats('fitErrors'),
    placeboStatistics: floats('placeboStatistics'),
    pValue: floats('pValue')[0],
    validity: integers('validity'),
    status: {
      ...common,
      iterationCount: integers('iterationCount')[0],
      converged: integers('converged')[0],
      iterationLimitReached: integers('iterationLimitReached')[0],
      unresolvedCount: integers('unresolvedCount')[0]
    }
  };
}
