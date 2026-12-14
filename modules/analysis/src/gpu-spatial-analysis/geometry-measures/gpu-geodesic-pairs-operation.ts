// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput,
  type GPUContributorOperationProps
} from '../../analysis-core/operations/gpu-contributor-operation';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_GEODESIC_DEFAULT_ITERATIONS} from './geodesic-kernels';
import {
  GPUGeodesicPairs,
  captureGeodesicOutput,
  GEODESIC_PAIR_COLUMNS,
  GEODESIC_STATUS_COLUMNS,
  resolveGeodesicSpatialContext,
  validateGeodesicOptions
} from './gpu-geodesic-pairs';

/** Graph-value properties shared by the GPU operation and CPU twin. */
export type GeodesicPairsOperationProps = {
  id?: string;
  spatialContext: GPUSpatialContext;
  origins: string;
  targets: string;
  pairCount: number;
  maximumIterations?: number;
  output: {
    distances?: string;
    initialBearings?: string;
    finalBearings?: string;
    midpoints?: string;
    status?: {converged?: string; approximation?: string; iterationLimitReached?: string};
  };
};

/** GPU geodesic pairs as an operation. */
export class GPUGeodesicPairsOperation extends GPUContributorOperation {
  constructor(props: GeodesicPairsOperationProps) {
    super(prepareGeodesicPairsOperation(props).declaration);
  }
}

/** Capture the same options and graph-value contract for both implementations. @internal */
export function prepareGeodesicPairsOperation(input: GeodesicPairsOperationProps) {
  const captured = captureConstructionFields(input, [
    'id',
    'origins',
    'targets',
    'pairCount',
    'maximumIterations',
    'spatialContext',
    'output'
  ]);
  const id = captured.id ?? 'geodesic-pairs';
  validateCapacity(id, 'pairCount', captured.pairCount);
  const {model, radius, ellipsoid, spatialContext} = resolveGeodesicSpatialContext(
    id,
    captured.spatialContext
  );
  const props: GeodesicPairsOperationProps = Object.freeze({
    ...captured,
    spatialContext,
    output: captureGeodesicOutput(id, captured.output, GEODESIC_PAIR_COLUMNS, 'resource-names')
  });
  validateGeodesicOptions(
    id,
    model,
    radius,
    props.maximumIterations ?? GPU_GEODESIC_DEFAULT_ITERATIONS,
    ellipsoid
  );
  validateRequirement(
    id,
    props.output.status?.converged === undefined || model === 'wgs84',
    "output.status.converged requires metric 'ellipsoidal'"
  );
  const outputs: Record<string, GPUContributorOperationOutput> = {};
  for (const port of GEODESIC_PAIR_COLUMNS) {
    if (props.output[port] !== undefined)
      outputs[port] = {
        value: props.output[port]!,
        format: port === 'midpoints' ? 'float32x2' : 'float32',
        length: props.pairCount
      };
  }
  for (const port of GEODESIC_STATUS_COLUMNS) {
    const value = props.output.status?.[port];
    if (value !== undefined) outputs[port] = {value, format: 'uint32', length: props.pairCount};
  }
  validateRequirement(id, Object.keys(outputs).length > 0, 'output requires at least one column');
  const declaration: GPUContributorOperationProps = {
    id,
    inputs: {origins: props.origins, targets: props.targets},
    outputs,
    createContributor: getView =>
      new GPUGeodesicPairs({
        id: props.id,
        spatialContext: props.spatialContext,
        origins: getView('origins', 'float32x2'),
        targets: getView('targets', 'float32x2'),
        maximumIterations: props.maximumIterations,
        output: {
          distances:
            props.output.distances !== undefined ? getView<'float32'>('distances') : undefined,
          initialBearings:
            props.output.initialBearings !== undefined
              ? getView<'float32'>('initialBearings')
              : undefined,
          finalBearings:
            props.output.finalBearings !== undefined
              ? getView<'float32'>('finalBearings')
              : undefined,
          midpoints:
            props.output.midpoints !== undefined ? getView<'float32x2'>('midpoints') : undefined,
          status: {
            converged:
              props.output.status?.converged !== undefined
                ? getView<'uint32'>('converged')
                : undefined,
            approximation:
              props.output.status?.approximation !== undefined
                ? getView<'uint32'>('approximation')
                : undefined,
            iterationLimitReached:
              props.output.status?.iterationLimitReached !== undefined
                ? getView<'uint32'>('iterationLimitReached')
                : undefined
          }
        }
      })
  };
  return {props, declaration};
}
