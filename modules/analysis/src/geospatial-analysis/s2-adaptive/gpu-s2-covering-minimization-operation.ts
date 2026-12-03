// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import type {CPUS2CoveringMinimizationOperationProps} from './cpu-s2-covering-minimization-operation';
import {GPUS2CoveringMinimization} from './gpu-s2-covering-minimization';
import {
  S2_COVERING_MINIMIZATION_STATUS_FIELDS,
  validateGPUS2CoveringMinimizationOptions
} from './s2-covering-minimization-parameters';

/** Logical graph value names shared with the CPU operation. */
export type GPUS2CoveringMinimizationOperationProps = CPUS2CoveringMinimizationOperationProps;

/** S2 covering minimization as a resident GPUGraph operation. */
export class GPUS2CoveringMinimizationOperation extends GPUContributorOperation {
  constructor(props: GPUS2CoveringMinimizationOperationProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'inputCapacity',
      'maximumCellCount',
      'minimumLevel',
      'mode',
      'input',
      'output'
    ]);
    const options = validateGPUS2CoveringMinimizationOptions(captured);
    const {id, maximumCellCount} = options;
    validateRequirement(
      id,
      captured.input != null && typeof captured.input === 'object',
      'input must name cells, counts and status'
    );
    validateRequirement(
      id,
      captured.output != null && typeof captured.output === 'object',
      'output must name cells and status'
    );
    const input = captureConstructionFields(captured.input, ['cells', 'counts', 'status']);
    const output = captureConstructionFields(captured.output, ['cells', 'status']);
    validateRequirement(
      id,
      output.status != null && typeof output.status === 'object',
      'output.status must name seven scalar destinations'
    );
    const status = captureWritableStatusFields(
      id,
      output.status,
      S2_COVERING_MINIMIZATION_STATUS_FIELDS,
      'output.status',
      'resource-names'
    );
    super({
      id,
      inputs: {cells: input.cells, counts: input.counts, status: input.status},
      outputs: {
        minimizedCells: {value: output.cells, format: 'uint32x2', length: maximumCellCount},
        ...Object.fromEntries(
          S2_COVERING_MINIMIZATION_STATUS_FIELDS.map(field => [
            field,
            {value: status[field], format: 'uint32' as const, length: 1}
          ])
        )
      },
      emptyOutputPorts: ['minimizedCells'],
      createContributor: getView =>
        new GPUS2CoveringMinimization({
          ...options,
          input: {
            cells: getView('cells', 'uint32x2'),
            counts: getView('counts', 'uint32x2'),
            status: getView('status', 'uint32')
          },
          output: {
            cells: getView<'uint32x2'>('minimizedCells'),
            status: {
              count: getView<'uint32'>('count'),
              requiredCount: getView<'uint32'>('requiredCount'),
              overflow: getView<'uint32'>('overflow'),
              complete: getView<'uint32'>('complete'),
              approximation: getView<'uint32'>('approximation'),
              inputIncomplete: getView<'uint32'>('inputIncomplete'),
              invalidCount: getView<'uint32'>('invalidCount')
            }
          }
        })
    });
  }
}
