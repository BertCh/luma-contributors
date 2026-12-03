// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {snapshotRegressionWeights} from './regression-weights-snapshot';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotRegressionOperationProps} from './regression-construction-snapshot';
import {
  GPUSpatialPanelErrorMaximumLikelihood,
  type GPUSpatialPanelErrorMaximumLikelihoodProps
} from './gpu-spatial-panel-error-maximum-likelihood';
import type {SpatialErrorMaximumLikelihoodOperationProps} from './gpu-spatial-error-maximum-likelihood-operation';
import {validatePanelErrorClusterAxis} from './panel-error-clustered-covariance';

/** Named values replace views; entityCount is the whole entity CSR row count. */
export type SpatialPanelErrorMaximumLikelihoodOperationProps = Omit<
  SpatialErrorMaximumLikelihoodOperationProps,
  'rowCount' | 'weights' | 'output'
> &
  Pick<GPUSpatialPanelErrorMaximumLikelihoodProps, 'periodCount' | 'effects'> & {
    entityCount: number;
    weights: {
      offsets: string;
      neighbors: string;
      weights: string;
      status?: {
        complete?: string;
        overflow?: string;
        candidateOverflow?: string;
        count?: string;
        requiredCount?: string;
      };
    };
    diagnostics?: {tests: string; status: string};
    output: SpatialErrorMaximumLikelihoodOperationProps['output'] & {
      clusteredCovariance?: {
        axis: 'entity' | 'time';
        clusterIds?: string;
        matrix: string;
        validity: string;
      };
    };
  };

/** Capture panel scalars and nested diagnostic port maps before either execution form. @internal */
export function snapshotPanelErrorOperationProps(
  props: SpatialPanelErrorMaximumLikelihoodOperationProps
): SpatialPanelErrorMaximumLikelihoodOperationProps {
  validateRequirement(
    props.id ?? 'spatial-panel-error-maximum-likelihood',
    !('exactSpectrumRepetitionCount' in props),
    'exactSpectrumRepetitionCount is not a panel prop; supply entityCount or entityCount * periodCount eigenvalues'
  );
  props = captureConstructionFields(props, [
    'id',
    'weights',
    'entityCount',
    'periodCount',
    'effects',
    'predictorCount',
    'predictors',
    'response',
    'maximumPower',
    'logDeterminant',
    'eigenvalues',
    'traceMode',
    'traceProbeCount',
    'traceParameters',
    'tailExtrapolation',
    'tileRowCount',
    'diagnostics',
    'output'
  ]);
  const {entityCount, periodCount, effects, diagnostics, output} = props;
  const cluster = output.clusteredCovariance;
  const weights = snapshotRegressionWeights(props.weights);
  const captured = snapshotRegressionOperationProps({...props, weights});
  return Object.freeze({
    ...captured,
    weights,
    entityCount,
    periodCount,
    effects,
    output: Object.freeze({
      ...captured.output,
      ...(cluster
        ? {
            clusteredCovariance: captureConstructionFields(cluster, [
              'axis',
              'clusterIds',
              'matrix',
              'validity'
            ])
          }
        : {})
    }),
    diagnostics: diagnostics && captureConstructionFields(diagnostics, ['tests', 'status'])
  });
}

/** Balanced fixed-effects error ML operation. */
export class GPUSpatialPanelErrorMaximumLikelihoodOperation extends GPUContributorOperation {
  constructor(props: SpatialPanelErrorMaximumLikelihoodOperationProps) {
    props = snapshotPanelErrorOperationProps(props);
    const id = props.id ?? 'spatial-panel-error-maximum-likelihood';
    const cluster = props.output.clusteredCovariance;
    if (cluster) {
      validatePanelErrorClusterAxis(id, cluster.axis);
      for (const name of ['matrix', 'validity', 'clusterIds'] as const) {
        const value = cluster[name];
        if (name === 'clusterIds' && value === undefined) continue;
        validateRequirement(
          id,
          typeof value === 'string' && value.length > 0,
          `output.clusteredCovariance.${name} must name a non-empty graph value`
        );
      }
    }
    for (const name of ['count', 'requiredCount', 'complete'] as const) {
      const value = props.weights.status?.[name];
      if (value !== undefined)
        validateRequirement(
          id,
          typeof value === 'string' && value.length > 0,
          `weights.status.${name} must name a non-empty graph value`
        );
    }
    super({
      id,
      inputs: {
        offsets: props.weights.offsets,
        neighbors: props.weights.neighbors,
        weights: props.weights.weights,
        ...(props.weights.status?.complete !== undefined
          ? {complete: props.weights.status.complete}
          : {}),
        ...(props.weights.status?.count ? {count: props.weights.status.count} : {}),
        ...(props.weights.status?.requiredCount
          ? {requiredCount: props.weights.status.requiredCount}
          : {}),
        predictors: props.predictors,
        response: props.response,
        ...(cluster?.clusterIds !== undefined ? {clusterIds: cluster.clusterIds} : {}),
        ...(props.weights.status?.overflow !== undefined
          ? {overflow: props.weights.status.overflow}
          : {}),
        ...(props.weights.status?.candidateOverflow !== undefined
          ? {candidateOverflow: props.weights.status.candidateOverflow}
          : {}),
        ...(props.eigenvalues !== undefined ? {eigenvalues: props.eigenvalues} : {}),
        ...(props.traceParameters !== undefined ? {traceParameters: props.traceParameters} : {})
      },
      outputs: {
        table: {
          value: props.output.table,
          format: 'float32',
          length: (props.predictorCount + 2) * 4
        },
        summary: {value: props.output.summary, format: 'float32', length: 22},
        code: {value: props.output.status.code, format: 'uint32', length: 1},
        ...(cluster
          ? {
              covariance: {
                value: cluster.matrix,
                format: 'float32' as const,
                length: props.predictorCount ** 2
              },
              covarianceValidity: {
                value: cluster.validity,
                format: 'uint32' as const,
                length: 1
              }
            }
          : {}),
        ...(props.output.status.converged !== undefined
          ? {
              converged: {
                value: props.output.status.converged,
                format: 'uint32' as const,
                length: 1
              }
            }
          : {}),
        ...(props.output.residuals !== undefined
          ? {
              residuals: {
                value: props.output.residuals,
                format: 'float32' as const,
                length: props.entityCount * props.periodCount
              }
            }
          : {}),
        ...(props.output.powerTraceStandardErrors !== undefined
          ? {
              powerTraceStandardErrors: {
                value: props.output.powerTraceStandardErrors,
                format: 'float32' as const,
                length: props.maximumPower ?? 128
              }
            }
          : {}),
        ...(props.diagnostics
          ? {
              diagnosticTests: {
                value: props.diagnostics.tests,
                format: 'float32' as const,
                length: 6
              },
              diagnosticStatus: {
                value: props.diagnostics.status,
                format: 'uint32' as const,
                length: 1
              }
            }
          : {})
      },
      createContributor: getView => {
        // entityCount specifies named output shapes; it must agree with the resolved entity
        // graph even when a caller omits residuals (whose output length would expose it).
        validateRequirement(
          id,
          getView('offsets', 'uint32').length === props.entityCount + 1,
          'entityCount must equal weights.offsets.length - 1'
        );
        return new GPUSpatialPanelErrorMaximumLikelihood({
          ...props,
          id,
          weights: {
            offsets: getView('offsets', 'uint32'),
            neighbors: getView('neighbors', 'uint32'),
            weights: getView('weights', 'float32'),
            status: props.weights.status
              ? {
                  complete:
                    props.weights.status.complete !== undefined
                      ? getView('complete', 'uint32')
                      : undefined,
                  count: props.weights.status.count ? getView('count', 'uint32') : undefined,
                  requiredCount: props.weights.status.requiredCount
                    ? getView('requiredCount', 'uint32')
                    : undefined,
                  overflow:
                    props.weights.status.overflow !== undefined
                      ? getView('overflow', 'uint32')
                      : undefined,
                  candidateOverflow:
                    props.weights.status.candidateOverflow !== undefined
                      ? getView('candidateOverflow', 'uint32')
                      : undefined
                }
              : undefined
          },
          predictors: getView('predictors', 'float32'),
          response: getView('response', 'float32'),
          eigenvalues:
            props.eigenvalues !== undefined ? getView('eigenvalues', 'float32') : undefined,
          traceParameters:
            props.traceParameters !== undefined ? getView('traceParameters', 'uint32') : undefined,
          output: {
            table: getView<'float32'>('table'),
            summary: getView<'float32'>('summary'),
            residuals:
              props.output.residuals !== undefined ? getView<'float32'>('residuals') : undefined,
            powerTraceStandardErrors:
              props.output.powerTraceStandardErrors !== undefined
                ? getView<'float32'>('powerTraceStandardErrors')
                : undefined,
            ...(cluster
              ? {
                  clusteredCovariance: {
                    axis: cluster.axis,
                    clusterIds:
                      cluster.clusterIds !== undefined
                        ? getView('clusterIds', 'uint32')
                        : undefined,
                    matrix: getView<'float32'>('covariance'),
                    validity: getView<'uint32'>('covarianceValidity')
                  }
                }
              : {}),
            status: {
              code: getView<'uint32'>('code'),
              converged:
                props.output.status.converged !== undefined
                  ? getView<'uint32'>('converged')
                  : undefined
            }
          },
          diagnostics: props.diagnostics
            ? {
                tests: getView<'float32'>('diagnosticTests'),
                status: getView<'uint32'>('diagnosticStatus')
              }
            : undefined
        });
      }
    });
  }
}
