// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPULocalKriging,
  GPU_LOCAL_KRIGING_MAXIMUM_NEIGHBOR_COUNT,
  GPU_LOCAL_KRIGING_MAXIMUM_SUPPORT_COUNT,
  GPU_LOCAL_KRIGING_TILED_MAXIMUM_NEIGHBOR_COUNT,
  type GPULocalKrigingProps
} from './gpu-local-kriging';
import {snapshotInterpolationConstructionProps} from './interpolation-construction-snapshot';
import {
  snapshotLocalKrigingCoregionalizationFit,
  type LocalKrigingCoregionalizationFit
} from './local-kriging-fit-parameters';

/** Graph value names in place of packed local kriging views. */
export type LocalKrigingOperationProps = Omit<
  GPULocalKrigingProps,
  | 'positions'
  | 'observations'
  | 'supports'
  | 'parameters'
  | 'coregionalizationFit'
  | 'sampleDrift'
  | 'queryDrift'
  | 'neighborhoodWeights'
  | 'neighborhoods'
  | 'neighborhoodOffsets'
  | 'neighborhoodStatus'
  | 'output'
> & {
  /** Number of prediction rows. Supports have queryCount * supportCount rows. */
  queryCount: number;
  positions: string;
  observations: string;
  supports: string;
  parameters?: string;
  coregionalizationFit?: LocalKrigingCoregionalizationFit<string, string>;
  sampleDrift?: string;
  queryDrift?: string;
  neighborhoods?: string;
  neighborhoodOffsets?: string;
  neighborhoodStatus?: {overflow?: string; candidateOverflow?: string};
  output: {values: string; status: string; weights?: string};
};

/**
 * Packed-vector graph operation for GPULocalKriging. Counts, layout and graph port names are
 * compile-time. Graph contents are per-frame. A resident CSR uses neighborhoods,
 * neighborhoodOffsets and the optional neighborhoodStatus names.
 */
export class GPULocalKrigingOperation extends GPUContributorOperation {
  constructor(props: LocalKrigingOperationProps) {
    props = snapshotInterpolationConstructionProps(
      props,
      [
        'coKrigingMean',
        'coregionalization',
        'coregionalizationFit',
        'coregionalizationModels',
        'covariance',
        'covarianceStructureCount',
        'driftCount',
        'emptyNeighborhood',
        'id',
        'layout',
        'means',
        'mode',
        'neighborCount',
        'neighborhoodCapacity',
        'neighborhoodOffsets',
        'neighborhoodStatus',
        'neighborhoods',
        'observations',
        'output',
        'parameters',
        'positions',
        'queryCount',
        'queryDrift',
        'sampleDrift',
        'sampleIndex',
        'searchRadius',
        'solver',
        'spatialContext',
        'supportCount',
        'supports',
        'targetVariable',
        'variableCount'
      ],
      ['values', 'status', 'weights']
    );
    const id = props.id ?? 'local-kriging';
    const {queryCount} = props;
    validateCapacity(id, 'queryCount', queryCount, 0);
    const supportCount = props.supportCount ?? 1;
    validateCapacity(id, 'supportCount', supportCount, 1, GPU_LOCAL_KRIGING_MAXIMUM_SUPPORT_COUNT);
    const neighborCount = props.neighborCount ?? 16;
    validateCapacity(
      id,
      'neighborCount',
      neighborCount,
      1,
      props.solver === 'tiled'
        ? GPU_LOCAL_KRIGING_TILED_MAXIMUM_NEIGHBOR_COUNT
        : GPU_LOCAL_KRIGING_MAXIMUM_NEIGHBOR_COUNT
    );
    const fit =
      props.coregionalizationFit === undefined
        ? undefined
        : snapshotLocalKrigingCoregionalizationFit(id, props.coregionalizationFit);
    const {neighborhoodStatus} = props;
    validateRequirement(
      id,
      !neighborhoodStatus ||
        !('complete' in neighborhoodStatus) ||
        neighborhoodStatus.complete === undefined,
      'neighborhoodStatus.complete requires a completeness-aware consumer'
    );
    const optionalInputs = {
      parameters: props.parameters,
      sampleDrift: props.sampleDrift,
      queryDrift: props.queryDrift,
      neighborhoods: props.neighborhoods,
      neighborhoodOffsets: props.neighborhoodOffsets,
      neighborhoodOverflow: neighborhoodStatus?.overflow,
      neighborhoodCandidateOverflow: neighborhoodStatus?.candidateOverflow
    };
    super({
      id,
      inputs: {
        positions: props.positions,
        observations: props.observations,
        supports: props.supports,
        ...Object.fromEntries(
          Object.entries(optionalInputs).filter(
            (entry): entry is [string, string] => entry[1] !== undefined
          )
        ),
        ...(fit && {
          fitParameters: fit.parameters,
          fitMatrices: fit.output.matrices,
          fitValidity: fit.output.status.validity,
          fitConverged: fit.output.status.converged,
          fitIterationLimitReached: fit.output.status.iterationLimitReached
        })
      },
      outputs: {
        values: {value: props.output.values, format: 'float32x4', length: queryCount},
        status: {value: props.output.status, format: 'uint32', length: queryCount},
        ...(props.output.weights !== undefined && {
          weights: {
            value: props.output.weights,
            format: 'float32' as const,
            length: queryCount * neighborCount
          }
        })
      },
      emptyOutputPorts: ['values', 'status', 'weights'],
      createContributor: getView => {
        const supports = getView('supports', ['float32x2', 'float32x4']);
        validateViewLength(id, 'supports', supports, queryCount * supportCount);
        return new GPULocalKriging({
          ...props,
          positions: getView('positions', 'float32x2'),
          observations: getView('observations', 'float32x4'),
          supports,
          parameters:
            optionalInputs.parameters !== undefined ? getView('parameters', 'float32') : undefined,
          sampleDrift:
            optionalInputs.sampleDrift !== undefined
              ? getView('sampleDrift', ['float32', 'float32x4'])
              : undefined,
          queryDrift:
            optionalInputs.queryDrift !== undefined
              ? getView('queryDrift', ['float32', 'float32x4'])
              : undefined,
          neighborhoods:
            optionalInputs.neighborhoods !== undefined
              ? getView('neighborhoods', 'uint32')
              : undefined,
          neighborhoodOffsets:
            optionalInputs.neighborhoodOffsets !== undefined
              ? getView('neighborhoodOffsets', 'uint32')
              : undefined,
          neighborhoodStatus: neighborhoodStatus && {
            overflow:
              optionalInputs.neighborhoodOverflow !== undefined
                ? getView('neighborhoodOverflow', 'uint32')
                : undefined,
            candidateOverflow:
              optionalInputs.neighborhoodCandidateOverflow !== undefined
                ? getView('neighborhoodCandidateOverflow', 'uint32')
                : undefined
          },
          coregionalizationFit: fit && {
            variableCount: fit.variableCount,
            structureCount: fit.structureCount,
            parameters: getView('fitParameters', 'float32'),
            output: {
              matrices: getView('fitMatrices', 'float32'),
              status: {
                validity: getView('fitValidity', 'uint32'),
                converged: getView('fitConverged', 'uint32'),
                iterationLimitReached: getView('fitIterationLimitReached', 'uint32')
              }
            }
          },
          output: {
            values: getView<'float32x4'>('values'),
            status: getView<'uint32'>('status'),
            weights: props.output.weights !== undefined ? getView<'float32'>('weights') : undefined
          }
        });
      }
    });
  }
}
