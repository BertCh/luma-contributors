// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {SpatialLagImpactsOperationProps} from './gpu-spatial-lag-impacts-operation';

/** Capture impacts topology and port maps once, preserving live GPU view contents. @internal */
export function snapshotSpatialLagImpactsProps<
  Props extends Omit<
    SpatialLagImpactsOperationProps,
    'coefficients' | 'traces' | 'status' | 'parameters' | 'output'
  > & {
    coefficients: unknown;
    traces: {powerTraces: unknown; powerSums: unknown; infinityNorm: unknown};
    status?: unknown;
    parameters?: unknown;
    output: {impacts: unknown};
  }
>(input: Props) {
  const props = captureConstructionFields(input, [
    'id',
    'coefficients',
    'coefficientStride',
    'rhoIndex',
    'firstPredictorIndex',
    'predictorCount',
    'rowCount',
    'maximumPower',
    'traces',
    'status',
    'rhoBound',
    'parameters',
    'output'
  ]);
  const traceFields = ['powerTraces', 'powerSums', 'infinityNorm'] as const;
  const outputFields = ['impacts'] as const;
  return Object.freeze({
    ...props,
    traces: captureConstructionFields<Props['traces'], typeof traceFields>(
      props.traces,
      traceFields
    ),
    output: captureConstructionFields<Props['output'], typeof outputFields>(
      props.output,
      outputFields
    )
  });
}
