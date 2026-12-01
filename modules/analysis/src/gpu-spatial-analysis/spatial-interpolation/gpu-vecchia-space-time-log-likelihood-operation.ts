// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {snapshotVecchiaLossProps} from './vecchia-neighborhood-status';

import {snapshotVecchiaSpaceTimeLogLikelihoodOperationProps} from './interpolation-operation-snapshots';

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUVecchiaSpaceTimeLogLikelihood,
  type GPUVecchiaSpaceTimeLogLikelihoodProps
} from './gpu-vecchia-space-time-log-likelihood';

/** Names of graph values in place of packed views. Shared by the GPU operation and CPU twin. */
export type VecchiaSpaceTimeLogLikelihoodOperationProps = Pick<
  GPUVecchiaSpaceTimeLogLikelihoodProps,
  'id' | 'spatialContext' | 'neighborCount' | 'temporalContext'
> & {
  /** Explicit length of positions and all per-site outputs. Compile-time. */
  rowCount: number;
  positions: string;
  times: string;
  observations: string;
  neighborhoodOffsets: string;
  neighborhoods: string;
  neighborhoodStatus?: {overflow?: string; candidateOverflow?: string};
  parameters: string;
  output: {
    conditionals: string;
    conditionalStatus: string;
    siteTerms: string;
    siteStatus: string;
    logLikelihood: string;
    status: string;
    neighborhoodStatus?: string;
  };
};

/**
 * Vector operation form of GPUVecchiaSpaceTimeLogLikelihood.
 * Counts and contexts are compile-time; the packed parameters graph value is per-frame.
 */
export class GPUVecchiaSpaceTimeLogLikelihoodOperation extends GPUContributorOperation {
  constructor(props: VecchiaSpaceTimeLogLikelihoodOperationProps) {
    props = snapshotVecchiaLossProps(props, snapshotVecchiaSpaceTimeLogLikelihoodOperationProps);
    const id = props.id ?? 'vecchia-space-time-log-likelihood';
    super({
      id,
      inputs: {
        positions: props.positions,
        times: props.times,
        observations: props.observations,
        neighborhoodOffsets: props.neighborhoodOffsets,
        neighborhoods: props.neighborhoods,
        ...(props.neighborhoodStatus?.overflow !== undefined
          ? {neighborhoodOverflow: props.neighborhoodStatus.overflow}
          : {}),
        ...(props.neighborhoodStatus?.candidateOverflow !== undefined
          ? {neighborhoodCandidateOverflow: props.neighborhoodStatus.candidateOverflow}
          : {}),
        parameters: props.parameters
      },
      outputs: {
        conditionals: {
          value: props.output.conditionals,
          format: 'float32x4',
          length: props.rowCount
        },
        conditionalStatus: {
          value: props.output.conditionalStatus,
          format: 'uint32',
          length: props.rowCount
        },
        siteTerms: {value: props.output.siteTerms, format: 'float32', length: props.rowCount},
        siteStatus: {value: props.output.siteStatus, format: 'uint32', length: props.rowCount},
        logLikelihood: {value: props.output.logLikelihood, format: 'float32', length: 2},
        ...(props.output.neighborhoodStatus !== undefined
          ? {
              neighborhoodStatus: {
                value: props.output.neighborhoodStatus,
                format: 'uint32' as const,
                length: 3
              }
            }
          : {}),
        status: {value: props.output.status, format: 'uint32', length: 3}
      },
      createContributor: getView =>
        new GPUVecchiaSpaceTimeLogLikelihood({
          id,
          spatialContext: props.spatialContext,
          temporalContext: props.temporalContext,
          neighborCount: props.neighborCount,
          positions: getView('positions', 'float32x2'),
          times: getView('times', 'float32'),
          observations: getView('observations', 'float32x4'),
          neighborhoodOffsets: getView('neighborhoodOffsets', 'uint32'),
          neighborhoods: getView('neighborhoods', 'uint32'),
          parameters: getView('parameters', 'float32'),
          neighborhoodStatus: {
            overflow:
              props.neighborhoodStatus?.overflow !== undefined
                ? getView('neighborhoodOverflow', 'uint32')
                : undefined,
            candidateOverflow:
              props.neighborhoodStatus?.candidateOverflow !== undefined
                ? getView('neighborhoodCandidateOverflow', 'uint32')
                : undefined
          },
          output: {
            conditionals: getView<'float32x4'>('conditionals'),
            conditionalStatus: getView<'uint32'>('conditionalStatus'),
            siteTerms: getView<'float32'>('siteTerms'),
            siteStatus: getView<'uint32'>('siteStatus'),
            logLikelihood: getView<'float32'>('logLikelihood'),
            ...(props.output.neighborhoodStatus !== undefined
              ? {neighborhoodStatus: getView<'uint32'>('neighborhoodStatus')}
              : {}),
            status: getView<'uint32'>('status')
          }
        })
    });
  }
}
