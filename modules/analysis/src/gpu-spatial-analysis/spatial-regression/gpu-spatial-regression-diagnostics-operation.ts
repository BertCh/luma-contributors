// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPUSpatialRegressionDiagnostics,
  type GPUSpatialRegressionDiagnosticsProps
} from './gpu-spatial-regression-diagnostics';
import {
  GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_LENGTH,
  GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TESTS_LENGTH
} from './spatial-regression-diagnostics-parameters';

/** Whole CSR graph values and explicit input row count. Unused weights metadata is omitted. */
export type SpatialRegressionDiagnosticsOperationProps = Pick<
  GPUSpatialRegressionDiagnosticsProps,
  'id' | 'predictorCount' | 'restandardizeRows' | 'tileRowCount'
> & {
  rowCount: number;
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
  predictors: string;
  response: string;
  residuals: string;
  mask?: string;
  output: {tests: string; summary: string; status: {code: string}};
};

/** Capture declared operation ports once for contract, lowering and CPU execution. @internal */
export function snapshotDiagnosticsOperationProps(
  props: SpatialRegressionDiagnosticsOperationProps
): SpatialRegressionDiagnosticsOperationProps {
  const captured = captureConstructionFields(props, [
    'id',
    'rowCount',
    'predictorCount',
    'restandardizeRows',
    'tileRowCount',
    'weights',
    'predictors',
    'response',
    'residuals',
    'mask',
    'output'
  ]);
  const weights = captureConstructionFields(captured.weights, [
    'offsets',
    'neighbors',
    'weights',
    'status'
  ]);
  const output = captureConstructionFields(captured.output, ['tests', 'summary', 'status']);
  return Object.freeze({
    ...captured,
    weights: Object.freeze({
      ...weights,
      ...(weights.status
        ? {
            status: captureConstructionFields(weights.status, [
              'complete',
              'overflow',
              'candidateOverflow',
              'count',
              'requiredCount'
            ])
          }
        : {})
    }),
    output: Object.freeze({...output, status: captureConstructionFields(output.status, ['code'])})
  });
}

/** GPU spatial regression report as a graph operation, with the contributor's minimum sizes. */
export class GPUSpatialRegressionDiagnosticsOperation extends GPUContributorOperation {
  constructor(props: SpatialRegressionDiagnosticsOperationProps) {
    props = snapshotDiagnosticsOperationProps(props);
    const id = props.id ?? 'spatial-regression-diagnostics';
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
        ...(props.weights.status?.count ? {weightsCount: props.weights.status.count} : {}),
        ...(props.weights.status?.requiredCount
          ? {weightsRequiredCount: props.weights.status.requiredCount}
          : {}),
        ...(props.weights.status?.overflow ? {weightsOverflow: props.weights.status.overflow} : {}),
        ...(props.weights.status?.candidateOverflow
          ? {weightsCandidateOverflow: props.weights.status.candidateOverflow}
          : {}),
        predictors: props.predictors,
        response: props.response,
        residuals: props.residuals,
        ...(props.mask ? {mask: props.mask} : {})
      },
      outputs: {
        tests: {
          value: props.output.tests,
          format: 'float32',
          length: GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TESTS_LENGTH
        },
        summary: {
          value: props.output.summary,
          format: 'float32',
          length: GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_LENGTH
        },
        code: {value: props.output.status.code, format: 'uint32', length: 1}
      },
      createContributor: getView => {
        validateRequirement(
          id,
          getView('response', 'float32').length === props.rowCount,
          'response length must equal rowCount'
        );
        return new GPUSpatialRegressionDiagnostics({
          ...props,
          id,
          weights: {
            offsets: getView('offsets', 'uint32'),
            neighbors: getView('neighbors', 'uint32'),
            weights: getView('weights', 'float32'),
            status: {
              complete:
                props.weights.status?.complete !== undefined
                  ? getView('complete', 'uint32')
                  : undefined,
              count: props.weights.status?.count ? getView('weightsCount', 'uint32') : undefined,
              requiredCount: props.weights.status?.requiredCount
                ? getView('weightsRequiredCount', 'uint32')
                : undefined,
              overflow: props.weights.status?.overflow
                ? getView('weightsOverflow', 'uint32')
                : undefined,
              candidateOverflow: props.weights.status?.candidateOverflow
                ? getView('weightsCandidateOverflow', 'uint32')
                : undefined
            }
          },
          predictors: getView('predictors', 'float32'),
          response: getView('response', 'float32'),
          residuals: getView('residuals', 'float32'),
          mask: props.mask ? getView('mask', 'uint32') : undefined,
          output: {
            tests: getView<'float32'>('tests'),
            summary: getView<'float32'>('summary'),
            status: {code: getView<'uint32'>('code')}
          }
        });
      }
    });
  }
}
