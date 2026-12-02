// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  snapshotTrajectoryTemporalContext,
  validateTrajectoryTimeColumns
} from '../trajectory-analysis/trajectory-common';
import {GPUTrajectoryKalman, type GPUTrajectoryKalmanProps} from './gpu-trajectory-kalman';

/** Graph-value names replacing Kalman views. Output lengths are explicit observation counts. */
export type TrajectoryKalmanOperationProps = Omit<
  GPUTrajectoryKalmanProps,
  'positions' | 'timestamps' | 'trackOffsets' | 'parameters' | 'output'
> & {
  positions: string;
  timestamps: string;
  trackOffsets: string;
  parameters: string;
  rowCount: number;
  timestampFormat?: 'float32' | 'uint32x2';
  output: {
    filteredState: string;
    filteredCovariance: string;
    status: string;
    smoothedState?: string;
    smoothedCovariance?: string;
  };
};

/** @internal Capture the compile-time options shared by both operation forms. */
export function snapshotKalmanOperationProps(
  input: TrajectoryKalmanOperationProps
): TrajectoryKalmanOperationProps {
  const props = captureConstructionFields(input, [
    'id',
    'spatialContext',
    'temporalContext',
    'positions',
    'timestamps',
    'trackOffsets',
    'timeUnitsPerSecond',
    'covarianceMode',
    'parameters',
    'rowCount',
    'timestampFormat',
    'output'
  ]);
  return {
    ...props,
    spatialContext:
      props.spatialContext && snapshotConstructionSpatialContext(props.spatialContext),
    temporalContext: snapshotTrajectoryTemporalContext(props.temporalContext),
    output: captureConstructionFields(props.output, [
      'filteredState',
      'filteredCovariance',
      'status',
      'smoothedState',
      'smoothedCovariance'
    ])
  };
}

/**
 * Vector operation form. Inputs are per-frame
 * vectors; all other props are compile-time. CPUTrajectoryKalmanOperation is its float64 twin.
 * Contributor validation runs when the graph resolves its views.
 */
export class GPUTrajectoryKalmanOperation extends GPUContributorOperation {
  constructor(input: TrajectoryKalmanOperationProps) {
    const props = snapshotKalmanOperationProps(input);
    const id = props.id ?? 'trajectory-kalman';
    validateTrajectoryTimeColumns(id, props);
    validateRequirement(
      id,
      props.covarianceMode === undefined ||
        props.covarianceMode === 'isotropic' ||
        props.covarianceMode === 'full',
      `covarianceMode must be isotropic or full; received ${props.covarianceMode}`
    );
    const covarianceLength = props.rowCount * (props.covarianceMode === 'full' ? 4 : 1);
    super({
      id,
      inputs: {
        positions: props.positions,
        timestamps: props.timestamps,
        trackOffsets: props.trackOffsets,
        parameters: props.parameters
      },
      outputs: {
        filteredState: {
          value: props.output.filteredState,
          format: 'float32x4',
          length: props.rowCount
        },
        filteredCovariance: {
          value: props.output.filteredCovariance,
          format: 'float32x4',
          length: covarianceLength
        },
        status: {value: props.output.status, format: 'uint32', length: props.rowCount},
        ...(props.output.smoothedState === undefined
          ? {}
          : {
              smoothedState: {
                value: props.output.smoothedState,
                format: 'float32x4' as const,
                length: props.rowCount
              }
            }),
        ...(props.output.smoothedCovariance === undefined
          ? {}
          : {
              smoothedCovariance: {
                value: props.output.smoothedCovariance,
                format: 'float32x4' as const,
                length: covarianceLength
              }
            })
      },
      createContributor: getView =>
        new GPUTrajectoryKalman({
          id: props.id,
          spatialContext: props.spatialContext,
          temporalContext: props.temporalContext,
          timeUnitsPerSecond: props.timeUnitsPerSecond,
          covarianceMode: props.covarianceMode,
          positions: getView('positions', 'float32x2'),
          timestamps:
            props.timestampFormat === 'uint32x2'
              ? getView('timestamps', 'uint32x2')
              : getView('timestamps', 'float32'),
          trackOffsets: getView('trackOffsets', 'uint32'),
          parameters: getView('parameters', 'float32'),
          output: {
            filteredState: getView<'float32x4'>('filteredState'),
            filteredCovariance: getView<'float32x4'>('filteredCovariance'),
            status: getView<'uint32'>('status'),
            smoothedState:
              props.output.smoothedState === undefined
                ? undefined
                : getView<'float32x4'>('smoothedState'),
            smoothedCovariance:
              props.output.smoothedCovariance === undefined
                ? undefined
                : getView<'float32x4'>('smoothedCovariance')
          }
        })
    });
  }
}
