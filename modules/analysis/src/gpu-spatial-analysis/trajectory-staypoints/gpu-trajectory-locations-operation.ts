// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureTrajectoryLocationsStatus,
  GPUTrajectoryLocations,
  GPU_TRAJECTORY_LOCATIONS_MAXIMUM_ITERATIONS,
  type GPUTrajectoryLocationsProps
} from './gpu-trajectory-locations';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';

/** Graph values in place of views, with the staypoint table capacity explicit. */
export type TrajectoryLocationsOperationProps = Pick<
  GPUTrajectoryLocationsProps,
  'id' | 'spatialContext' | 'maximumIterations'
> & {
  centroids: string;
  tracks: string;
  count: string;
  staypointStatus?: {overflow?: string; candidateOverflow?: string};
  parameters: string;
  capacity: number;
  output: {
    locationIds: string;
    centers?: string;
    status: {
      count: string;
      iterationCount?: string;
      converged?: string;
      complete?: string;
      iterationLimitReached: string;
    };
  };
};

/** @internal Snapshot graph value names without retaining caller-owned port maps. */
export function snapshotTrajectoryLocationsOperationProps(
  input: TrajectoryLocationsOperationProps
): TrajectoryLocationsOperationProps;
export function snapshotTrajectoryLocationsOperationProps(
  input: TrajectoryLocationsOperationProps
): TrajectoryLocationsOperationProps | ReturnType<typeof captureTrajectoryLocationsOperationProps> {
  return captureTrajectoryLocationsOperationProps(input);
}

// Carry the empty status through to the GPU constructor's existing diagnostic.
function captureTrajectoryLocationsOperationProps(input: TrajectoryLocationsOperationProps) {
  const props = captureConstructionFields(input, [
    'id',
    'spatialContext',
    'maximumIterations',
    'centroids',
    'tracks',
    'count',
    'staypointStatus',
    'parameters',
    'capacity',
    'output'
  ]);
  const output = captureConstructionFields(props.output, ['locationIds', 'centers', 'status']);
  return Object.freeze({
    ...props,
    staypointStatus: props.staypointStatus
      ? captureConstructionFields(props.staypointStatus, ['overflow', 'candidateOverflow'])
      : undefined,
    spatialContext: props.spatialContext
      ? snapshotConstructionSpatialContext(props.spatialContext)
      : undefined,
    output: Object.freeze({
      ...output,
      status: captureTrajectoryLocationsStatus(output.status)
    })
  });
}

/**
 * GPU locations operation. Bind `output.status.iterationLimitReached` to a one-row uint32
 * value for solver exhaustion.
 */
export class GPUTrajectoryLocationsOperation extends GPUContributorOperation {
  constructor(input: TrajectoryLocationsOperationProps) {
    const props = captureTrajectoryLocationsOperationProps(input);
    const id = props.id ?? 'trajectory-locations';
    const {status} = props.output;
    validateRequirement(
      id,
      typeof status?.iterationLimitReached === 'string' && status.iterationLimitReached.length > 0,
      `output.status.iterationLimitReached is required; pass the name of a one-row uint32 graph value, received ${status?.iterationLimitReached}`
    );
    if (props.maximumIterations !== undefined)
      validateCapacity(
        id,
        'maximumIterations',
        props.maximumIterations,
        0,
        GPU_TRAJECTORY_LOCATIONS_MAXIMUM_ITERATIONS
      );
    const {output, capacity} = props;
    super({
      id,
      inputs: {
        centroids: props.centroids,
        tracks: props.tracks,
        count: props.count,
        ...(props.staypointStatus?.overflow !== undefined
          ? {stayOverflow: props.staypointStatus.overflow}
          : {}),
        ...(props.staypointStatus?.candidateOverflow !== undefined
          ? {stayCandidateOverflow: props.staypointStatus.candidateOverflow}
          : {}),
        parameters: props.parameters
      },
      outputs: {
        ...(output.status.complete !== undefined
          ? {complete: {value: output.status.complete, format: 'uint32' as const, length: 1}}
          : {}),
        locationIds: {value: output.locationIds, format: 'uint32', length: capacity},
        locationCount: {value: status.count, format: 'uint32', length: 1},
        ...(output.status.iterationCount !== undefined
          ? {iterationCount: {value: output.status.iterationCount, format: 'uint32', length: 1}}
          : {}),
        ...(output.centers !== undefined
          ? {centers: {value: output.centers, format: 'float32x2', length: capacity}}
          : {}),
        ...(output.status.converged !== undefined
          ? {converged: {value: output.status.converged, format: 'uint32', length: 1}}
          : {}),
        iterationLimitReached: {
          value: status.iterationLimitReached,
          format: 'uint32',
          length: 1
        }
      },
      createContributor: getView =>
        new GPUTrajectoryLocations({
          id,
          spatialContext: props.spatialContext,
          maximumIterations: props.maximumIterations,
          centroids: getView('centroids', 'float32x2'),
          tracks: getView('tracks', 'uint32'),
          count: getView('count', 'uint32'),
          staypointStatus: {
            overflow:
              props.staypointStatus?.overflow !== undefined
                ? getView('stayOverflow', 'uint32')
                : undefined,
            candidateOverflow:
              props.staypointStatus?.candidateOverflow !== undefined
                ? getView('stayCandidateOverflow', 'uint32')
                : undefined
          },
          parameters: getView('parameters', 'float32'),
          output: {
            locationIds: getView<'uint32'>('locationIds'),
            centers: output.centers !== undefined ? getView<'float32x2'>('centers') : undefined,
            status: {
              count: getView<'uint32'>('locationCount'),
              complete:
                output.status.complete !== undefined ? getView<'uint32'>('complete') : undefined,
              iterationCount:
                output.status.iterationCount !== undefined
                  ? getView<'uint32'>('iterationCount')
                  : undefined,
              converged:
                output.status.converged !== undefined ? getView<'uint32'>('converged') : undefined,
              iterationLimitReached: getView<'uint32'>('iterationLimitReached')
            }
          }
        })
    });
  }
}
