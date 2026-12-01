// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSpatialWeightsInformation} from '../spatial-weights/spatial-weights';
import {
  GPUNeighborhoodSummary,
  type GPUNeighborhoodSummaryStatistic
} from './gpu-neighborhood-summary';
import {
  NEIGHBORHOOD_CAPACITY_LOSS_FIELDS,
  NEIGHBORHOOD_STOPPING_FIELDS,
  snapshotNeighborhoodWeightsStatus,
  validateNeighborhoodChunkLossBindings,
  validateNeighborhoodWeightsCertificates,
  type NeighborhoodWeightsChunkMetadata
} from './neighborhood-weights-status';

const AGGREGATE_LOSS_FIELDS = [
  ...NEIGHBORHOOD_CAPACITY_LOSS_FIELDS,
  ...NEIGHBORHOOD_STOPPING_FIELDS
];
const VALUES_FORMATS = ['float32', 'uint32'] as const;

/** Graph-value properties shared by both neighborhood operations. */
export type NeighborhoodSummaryOperationProps = {
  id?: string;
  rowCount: number;
  /** Names of the CSR graph values and the upstream loss views used by the summary. */
  weights: {
    offsets: string;
    neighbors: string;
    weights: string;
    information?: GPUSpatialWeightsInformation;
    /**
     * Matrix-level capacity loss, an exhausted iteration budget or zero convergence suppresses
     * included rows. Aggregate any child loss flags before binding them here.
     * Construction rejects `complete`, `requiredCount`, `unresolvedCount`, `invalidCount` and
     * `approximation`.
     */
    status?: {
      /** Unsupported positive certificate: rejected at construction; use the pure CPU helper. */
      complete?: string;
      overflow?: string;
      candidateOverflow?: string;
      iterationLimitReached?: string;
      converged?: string;
    };
  };
  values?: string;
  /** Assert the graph values format. When omitted, use the bound float32 or uint32 format. */
  valuesFormat?: 'float32' | 'uint32';
  categories?: string;
  mask?: string;
  includeFocal?: boolean;
  focalWeight?: number;
  statistics?: readonly GPUNeighborhoodSummaryStatistic[];
  maximumNeighbors?: number;
  output: {table?: string; modes?: string; entropy?: string; status?: {overflow: string}};
};

/** @internal Capture and validate the binding names shared by both named forms. */
export function snapshotNeighborhoodSummaryOperationProps(
  props: NeighborhoodSummaryOperationProps
): NeighborhoodSummaryOperationProps {
  const id = props.id ?? 'neighborhood-summary';
  const {status, chunks, ...weights} =
    props.weights as NeighborhoodSummaryOperationProps['weights'] &
      NeighborhoodWeightsChunkMetadata<string>;
  const weightsStatus = snapshotNeighborhoodWeightsStatus(status);
  validateNeighborhoodWeightsCertificates(id, 'weights.status', weightsStatus);
  chunks?.forEach((chunk, index) => {
    const chunkStatus = snapshotNeighborhoodWeightsStatus(chunk.weights.status);
    const path = `weights.chunks[${index}].weights.status`;
    validateNeighborhoodWeightsCertificates(id, path, chunkStatus);
    validateNeighborhoodChunkLossBindings(id, path, chunkStatus, AGGREGATE_LOSS_FIELDS);
  });
  return {
    ...props,
    statistics: props.statistics ? [...props.statistics] : undefined,
    weights: {
      ...weights,
      information: props.weights.information ? {...props.weights.information} : undefined,
      status: weightsStatus
    },
    output: {...props.output, status: props.output.status ? {...props.output.status} : undefined}
  };
}

/** Vector operation form. */
export class GPUNeighborhoodSummaryOperation extends GPUContributorOperation {
  constructor(props: NeighborhoodSummaryOperationProps) {
    props = snapshotNeighborhoodSummaryOperationProps(props);
    const id = props.id ?? 'neighborhood-summary';
    validateRequirement(
      id,
      props.valuesFormat === undefined || VALUES_FORMATS.includes(props.valuesFormat),
      'valuesFormat must be float32 or uint32'
    );
    const valuesFormats = props.valuesFormat === undefined ? VALUES_FORMATS : [props.valuesFormat];
    const outputs: Record<string, GPUContributorOperationOutput> = {};
    for (const port of ['table', 'modes', 'entropy'] as const) {
      const value = props.output[port];
      if (value !== undefined)
        outputs[port] = {
          value,
          format: port === 'modes' ? 'uint32' : 'float32',
          length: props.rowCount * (port === 'table' ? (props.statistics ?? []).length : 1)
        };
    }
    if (props.output.status)
      outputs['overflow'] = {value: props.output.status.overflow, format: 'uint32', length: 1};
    super({
      id,
      inputs: {
        offsets: props.weights.offsets,
        neighbors: props.weights.neighbors,
        weights: props.weights.weights,
        ...(props.weights.status?.overflow !== undefined
          ? {weightsOverflow: props.weights.status.overflow}
          : {}),
        ...(props.weights.status?.candidateOverflow !== undefined
          ? {weightsCandidateOverflow: props.weights.status.candidateOverflow}
          : {}),
        ...(props.weights.status?.iterationLimitReached !== undefined
          ? {weightsIterationLimitReached: props.weights.status.iterationLimitReached}
          : {}),
        ...(props.weights.status?.converged !== undefined
          ? {weightsConverged: props.weights.status.converged}
          : {}),
        ...(props.values !== undefined ? {values: props.values} : {}),
        ...(props.categories !== undefined ? {categories: props.categories} : {}),
        ...(props.mask !== undefined ? {mask: props.mask} : {})
      },
      outputs,
      createContributor: getView =>
        new GPUNeighborhoodSummary({
          id: props.id,
          weights: {
            offsets: getView('offsets', 'uint32'),
            neighbors: getView('neighbors', 'uint32'),
            weights: getView('weights', 'float32'),
            information: props.weights.information,
            status:
              props.weights.status !== undefined
                ? {
                    ...(props.weights.status.overflow !== undefined
                      ? {overflow: getView('weightsOverflow', 'uint32')}
                      : {}),
                    ...(props.weights.status.candidateOverflow !== undefined
                      ? {candidateOverflow: getView('weightsCandidateOverflow', 'uint32')}
                      : {}),
                    ...(props.weights.status.iterationLimitReached !== undefined
                      ? {iterationLimitReached: getView('weightsIterationLimitReached', 'uint32')}
                      : {}),
                    ...(props.weights.status.converged !== undefined
                      ? {converged: getView('weightsConverged', 'uint32')}
                      : {})
                  }
                : undefined
          },
          values: props.values !== undefined ? getView('values', valuesFormats) : undefined,
          categories: props.categories !== undefined ? getView('categories', 'uint32') : undefined,
          mask: props.mask !== undefined ? getView('mask', 'uint32') : undefined,
          includeFocal: props.includeFocal,
          focalWeight: props.focalWeight,
          statistics: props.statistics,
          maximumNeighbors: props.maximumNeighbors,
          output: {
            table: props.output.table !== undefined ? getView<'float32'>('table') : undefined,
            modes: props.output.modes !== undefined ? getView<'uint32'>('modes') : undefined,
            entropy: props.output.entropy !== undefined ? getView<'float32'>('entropy') : undefined,
            status:
              props.output.status !== undefined
                ? {overflow: getView<'uint32'>('overflow')}
                : undefined
          }
        })
    });
  }
}
