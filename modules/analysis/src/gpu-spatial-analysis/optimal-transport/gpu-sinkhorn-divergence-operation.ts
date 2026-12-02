// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUSpatialContext} from '../../analysis-core/contracts/index';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureSinkhornGrid,
  captureSinkhornOutput,
  GPUSinkhornDivergence
} from './gpu-sinkhorn-divergence';

const SINKHORN_OPERATION_FIELDS = [
  'id',
  'spatialContext',
  'grid',
  'source',
  'target',
  'parameters',
  'maximumIterations',
  'transportRadius',
  'output'
] as const;

/** Shared graph-value props. Grid metadata is static; masses and packed parameters are vectors. */
export type SinkhornDivergenceOperationProps = {
  id?: string;
  spatialContext?: GPUSpatialContext;
  grid: GPURasterMetadata;
  source: string;
  target: string;
  parameters: string;
  maximumIterations?: number;
  transportRadius?: number;
  output: {
    divergence: string;
    components?: string;
    marginalError?: string;
    status?: {
      converged?: string;
      iterationLimitReached?: string;
      iterationCount?: string;
      invalidCount?: string;
      approximation?: string;
    };
  };
};

/** Captures the shared graph-value props while the operation selects its destination fields. @internal */
export function captureSinkhornOperationFields(props: SinkhornDivergenceOperationProps) {
  const fields = captureConstructionFields(props, SINKHORN_OPERATION_FIELDS);
  return {...fields, grid: captureSinkhornGrid(fields.grid)};
}

/** Vector operation form. */
export class GPUSinkhornDivergenceOperation extends GPUContributorOperation {
  constructor(props: SinkhornDivergenceOperationProps) {
    const fields = captureSinkhornOperationFields(props);
    const output = captureSinkhornOutput(
      fields.id ?? 'sinkhorn-divergence',
      fields.output,
      'resource-names'
    );
    const outputs: Record<string, GPUContributorOperationOutput> = {
      divergence: {value: output.divergence, format: 'float32', length: 1}
    };
    if (output.components !== undefined)
      outputs['components'] = {value: output.components, format: 'float32', length: 3};
    if (output.marginalError !== undefined)
      outputs['marginalError'] = {value: output.marginalError, format: 'float32', length: 1};
    for (const [port, value] of Object.entries(output.status))
      if (value !== undefined) outputs[port] = {value, format: 'uint32', length: 1};
    super({
      id: fields.id ?? 'sinkhorn-divergence',
      inputs: {source: fields.source, target: fields.target, parameters: fields.parameters},
      outputs,
      createContributor: getView =>
        new GPUSinkhornDivergence({
          ...fields,
          source: getView('source', 'float32'),
          target: getView('target', 'float32'),
          parameters: getView('parameters', 'float32'),
          output: {
            divergence: getView<'float32'>('divergence'),
            components:
              output.components !== undefined ? getView<'float32'>('components') : undefined,
            marginalError:
              output.marginalError !== undefined ? getView<'float32'>('marginalError') : undefined,
            status: Object.fromEntries(
              Object.entries(output.status)
                .filter(([, value]) => value !== undefined)
                .map(([port]) => [port, getView<'uint32'>(port)])
            )
          }
        })
    });
  }
}
