// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import {validateOperationGraphNames} from '../../analysis-core/operations/gpu-contributor-operation';
import {validateViewLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSpatialSyntheticControl} from './gpu-spatial-synthetic-control';
import {
  computeSpatialDifferenceInDifferencesOnCPU,
  computeSpatialSyntheticControlOnCPU
} from './cpu-spatial-causal-fit';
import {
  getSpatialCausalOperationPlan,
  type SpatialSyntheticControlOperationProps
} from './gpu-spatial-synthetic-control-operation';

/** Preferred CPU operation when the panel is host-resident. Formats and destinations match the GPU form. */
export class CPUSpatialSyntheticControlOperation extends CPUAnalysisOperation {
  readonly inference: GPUSpatialSyntheticControl['inference'];

  constructor(props: SpatialSyntheticControlOperationProps) {
    const plan = getSpatialCausalOperationPlan(props, false);
    const {id} = plan;
    const outputs = Object.entries(plan.outputs);
    validateOperationGraphNames(
      id,
      plan.inputs,
      Object.fromEntries(outputs.map(([name, descriptor]) => [name, descriptor.value]))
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
        const floats = (name: string) => getCPUOperationFloat32Rows(id, inputs, name);
        const integers = (name: string) => getCPUOperationUint32Rows(id, inputs, name);
        const panel = {outcomes: floats('outcomes'), parameters: floats('parameters')};
        let rows: Record<string, Float32Array | Uint32Array>;
        if (plan.method === 'difference-in-differences') {
          let inputIncomplete = false;
          for (const field of [
            'complete',
            'overflow',
            'candidateOverflow',
            'inputIncomplete',
            'invalidCount',
            'requiredCount'
          ] as const) {
            if (plan.weightStatus?.[field] === undefined) continue;
            const name = `weights-${field}`;
            const value = integers(name);
            validateViewLength(id, name, value, 1);
            if (
              field === 'complete' ? value[0] === 0 : field !== 'requiredCount' && value[0] !== 0
            ) {
              inputIncomplete = true;
            }
          }
          const {inference: _inference, ...result} = computeSpatialDifferenceInDifferencesOnCPU(
            {
              ...panel,
              treatment: integers('treatment'),
              clusterIds: integers('clusterIds'),
              offsets: integers('offsets'),
              neighbors: integers('neighbors'),
              weights: floats('weights'),
              inputIncomplete
            },
            plan.options
          );
          rows = result;
        } else {
          const {inference: _inference, ...result} = computeSpatialSyntheticControlOnCPU(
            panel,
            plan.options
          );
          rows = result;
        }
        return Object.fromEntries(
          outputs.map(([name, descriptor]) => [descriptor.value, rows[name]])
        );
      }
    });
    this.inference = plan.inference;
  }
}
