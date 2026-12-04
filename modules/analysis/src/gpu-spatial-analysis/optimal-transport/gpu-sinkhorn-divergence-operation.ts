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
  captureSinkhornCrossPlan,
  captureSinkhornGrid,
  captureSinkhornOutput,
  GPUSinkhornDivergence,
  resolveSinkhornSpatialContext,
  SINKHORN_CROSS_PLAN_FIELDS,
  type GPUSinkhornDivergenceOutput,
  validateSinkhornGPUGrid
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
    /** Graph destinations for all five cross factors, with the direct contributor's layout. */
    crossPlan?: Record<keyof NonNullable<GPUSinkhornDivergenceOutput['crossPlan']>, string>;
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
  const id = fields.id ?? 'sinkhorn-divergence';
  return {
    ...fields,
    id,
    grid: captureSinkhornGrid(fields.grid),
    spatialContext: resolveSinkhornSpatialContext(id, fields.spatialContext)
  };
}

/** Builds the shared port descriptors with the selected backend's validated cell count. @internal */
export function getSinkhornOperationOutputs(
  id: string,
  destinations: SinkhornDivergenceOperationProps['output'],
  getCellCount: () => number
): Record<string, GPUContributorOperationOutput> {
  const output = captureSinkhornOutput(id, destinations, 'resource-names');
  const crossPlan = captureSinkhornCrossPlan(id, destinations.crossPlan, 'graph value names');
  const outputs: Record<string, GPUContributorOperationOutput> = {
    divergence: {value: output.divergence, format: 'float32', length: 1}
  };
  if (output.components !== undefined)
    outputs['components'] = {value: output.components, format: 'float32', length: 3};
  if (output.marginalError !== undefined)
    outputs['marginalError'] = {value: output.marginalError, format: 'float32', length: 1};
  if (crossPlan) {
    const cellCount = getCellCount();
    for (const port of SINKHORN_CROSS_PLAN_FIELDS) {
      outputs[port] = {
        value: crossPlan[port],
        format: 'float32',
        length: port === 'epsilon' ? 1 : cellCount
      };
    }
  }
  for (const [port, value] of Object.entries(output.status))
    if (value !== undefined) outputs[port] = {value, format: 'uint32', length: 1};
  return outputs;
}

/**
 * Vector operation form. To compose with GPUTransportMorph, pass the five cross factors together
 * with the solver's parameters, transportRadius, converged and invalidCount. The published
 * epsilon is the live schedule value. Budget exhaustion publishes the current factors and
 * leaves converged at zero. Unusable solves publish NaN factors.
 */
export class GPUSinkhornDivergenceOperation extends GPUContributorOperation {
  constructor(props: SinkhornDivergenceOperationProps) {
    const fields = captureSinkhornOperationFields(props);
    const {id} = fields;
    const outputs = getSinkhornOperationOutputs(id, fields.output, () =>
      validateSinkhornGPUGrid(id, fields.grid)
    );
    const statusPorts = Object.keys(outputs).filter(port => outputs[port].format === 'uint32');
    super({
      id,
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
              outputs['components'] !== undefined ? getView<'float32'>('components') : undefined,
            marginalError:
              outputs['marginalError'] !== undefined
                ? getView<'float32'>('marginalError')
                : undefined,
            ...(outputs['epsilon'] !== undefined && {
              crossPlan: {
                sourceLogMass: getView<'float32'>('sourceLogMass'),
                targetLogMass: getView<'float32'>('targetLogMass'),
                sourcePotential: getView<'float32'>('sourcePotential'),
                targetPotential: getView<'float32'>('targetPotential'),
                epsilon: getView<'float32'>('epsilon')
              }
            }),
            status: Object.fromEntries(statusPorts.map(port => [port, getView<'uint32'>(port)]))
          }
        })
    });
  }
}
