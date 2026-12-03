// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {resolveGPUTemporalContext} from '../../analysis-core/contracts/temporal-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUGeographicallyTemporallyWeightedRegressionProps} from '../spatial-regression/gpu-geographically-temporally-weighted-regression';

/** One invocation scans a bounded training neighborhood per query. */
export const GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_TRAINING_ROW_COUNT = 4096;
/** Caps the number of independent prediction invocations per submission. */
export const GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_QUERY_ROW_COUNT = 65536;
/** Caps the aggregate dense search independently of the separate row limits. */
export const GPU_LOCAL_REGRESSION_PREDICTION_MAXIMUM_PAIR_COUNT = 8388608;

/** Both the original GTWR parameters and the search output start with these two words. */
export const GTWR_PREDICTION_PARAMETER_LENGTH = 2;

export const GTWR_PREDICTION_SPATIAL_SUPPORT = {
  coordinateSpaces: ['planar'],
  metrics: ['native'],
  measure: 'distance'
} as const;

export type GTWRPredictionOptions = Pick<
  GPUGeographicallyTemporallyWeightedRegressionProps,
  'kernel' | 'adaptive' | 'temporalContext'
>;

/** Validate and snapshot the scalar kernel options and the common training/query time context. */
export function captureGTWRPredictionOptions(id: string, options: GTWRPredictionOptions) {
  const {kernel, adaptive, temporalContext} = captureConstructionFields(options, [
    'kernel',
    'adaptive',
    'temporalContext'
  ]);
  validateRequirement(
    id,
    kernel === undefined || kernel === 'gaussian' || kernel === 'bisquare',
    'model.kernel must be gaussian or bisquare'
  );
  validateRequirement(
    id,
    adaptive === undefined || typeof adaptive === 'boolean',
    'model.adaptive must be a boolean'
  );
  validateRequirement(
    id,
    typeof temporalContext === 'object' && temporalContext !== null,
    'model.temporalContext must declare a shared float32-relative time context'
  );
  const context = captureConstructionFields(temporalContext, [
    'unit',
    'epoch',
    'encoding',
    'timeZone',
    'axis'
  ]);
  const axis = context.axis;
  let capturedAxis = axis;
  switch (axis?.kind) {
    case 'regular': {
      const step = axis.step;
      capturedAxis = Object.freeze({
        kind: 'regular',
        step:
          typeof step === 'object' && step !== null
            ? captureConstructionFields(step, ['calendarUnit', 'interval'])
            : step
      });
      break;
    }
    case 'irregular':
      capturedAxis = Object.freeze({kind: 'irregular'});
      break;
  }
  const capturedContext = Object.freeze({...context, axis: capturedAxis});
  resolveGPUTemporalContext(`${id} model.temporalContext`, capturedContext, {
    encodings: ['float32-relative']
  });
  return {kernel, adaptive, temporalContext: capturedContext};
}
