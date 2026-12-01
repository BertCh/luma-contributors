// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {snapshotRegressionOperationProps} from './regression-construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {validateCompleteRegressionWeights} from './cpu-regression-weights';
import {GPUSpatialErrorGM, type GPUSpatialErrorGMProps} from './gpu-spatial-error-gm';
import {
  GPU_SPATIAL_ERROR_GM_SUMMARY_LENGTH,
  GPU_SPATIAL_ERROR_GM_TABLE_STRIDE
} from './spatial-error-gm-parameters';

/** Graph names replace views; rowCount supplies the response and whole CSR row count. */
export type SpatialErrorGMOperationProps = Pick<
  GPUSpatialErrorGMProps,
  'id' | 'predictorCount' | 'estimator' | 'traceMode' | 'traceProbeCount' | 'tileRowCount'
> & {
  rowCount: number;
  weights: {offsets: string; neighbors: string; weights: string};
  predictors: string;
  response: string;
  traceParameters?: string;
  output: {status: {code: string}; table: string; summary: string; residuals?: string};
};

/**
 * Whole-CSR GM operation.
 * Compile-time: all props. Per-frame: contents of the input graph values, including trace seed.
 * Chunked weights are outside this operation's packed-vector contract.
 */
export class GPUSpatialErrorGMOperation extends GPUContributorOperation {
  constructor(props: SpatialErrorGMOperationProps) {
    props = snapshotRegressionOperationProps(props);
    const id = props.id ?? 'spatial-error-gm';
    validateCompleteRegressionWeights(id, props.weights);
    super({
      id,
      inputs: {
        ...props.weights,
        predictors: props.predictors,
        response: props.response,
        ...(props.traceParameters ? {traceParameters: props.traceParameters} : {})
      },
      outputs: {
        code: {value: props.output.status.code, format: 'uint32', length: 1},
        table: {
          value: props.output.table,
          format: 'float32',
          length: (props.predictorCount + 2) * GPU_SPATIAL_ERROR_GM_TABLE_STRIDE
        },
        summary: {
          value: props.output.summary,
          format: 'float32',
          length: GPU_SPATIAL_ERROR_GM_SUMMARY_LENGTH
        },
        ...(props.output.residuals
          ? {
              residuals: {
                value: props.output.residuals,
                format: 'float32' as const,
                length: props.rowCount
              }
            }
          : {})
      },
      createContributor: getView => {
        validateRequirement(
          id,
          getView('response', 'float32').length === props.rowCount,
          'response length must equal rowCount'
        );
        return new GPUSpatialErrorGM({
          ...props,
          id,
          weights: {
            offsets: getView('offsets', 'uint32'),
            neighbors: getView('neighbors', 'uint32'),
            weights: getView('weights', 'float32')
          },
          predictors: getView('predictors', 'float32'),
          response: getView('response', 'float32'),
          traceParameters: props.traceParameters ? getView('traceParameters', 'uint32') : undefined,
          output: {
            status: {code: getView<'uint32'>('code')},
            table: getView<'float32'>('table'),
            summary: getView<'float32'>('summary'),
            residuals: props.output.residuals ? getView<'float32'>('residuals') : undefined
          }
        });
      }
    });
  }
}
