// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUModalSplit, type GPUModalSplitProps} from './gpu-modal-split';
import {resolveGPUTemporalContext} from '../../analysis-core/contracts/temporal-context';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotTrajectoryTemporalContext} from '../trajectory-analysis/trajectory-common';
import {resolveModalSpeedOptions} from './modal-split-options';
import {
  snapshotConstructionSpatialContext,
  captureConstructionFields
} from '../../analysis-core/kernels/construction-snapshot';

/**
 * Graph-value form. In prediction mode the optional input modes port is omitted: the contributor
 * would write it in place. Its writable modes table is instead the output or transient scratch.
 */
export type ModalSplitOperationProps = Pick<
  GPUModalSplitProps,
  'id' | 'metric' | 'modeCount' | 'spatialContext' | 'temporalContext' | 'unknownModePolicy'
> & {
  positions: string;
  timestamps: string;
  trackOffsets: string;
  timestampFormat?: 'float32' | 'uint32x2';
  rowCount: number;
  trackCount: number;
  triplegCapacity: number;
  triplegs: {
    tracks: string;
    startRows: string;
    endRows: string;
    status: {count: string; overflow?: string; candidateOverflow?: string};
  };
  output: {modalSplit: string; predictedModes?: string};
} & (
    | {modes: string; modeSpeedUpperBoundsFloat32?: never}
    | {modes?: never; modeSpeedUpperBoundsFloat32: readonly number[]}
  );

/** @internal Capture compile-time settings and nested port maps for both operation forms. */
export function snapshotModalSplitOperationProps(input: ModalSplitOperationProps) {
  const props = captureConstructionFields(input, [
    'id',
    'metric',
    'modeCount',
    'spatialContext',
    'temporalContext',
    'positions',
    'timestamps',
    'trackOffsets',
    'timestampFormat',
    'rowCount',
    'trackCount',
    'triplegCapacity',
    'triplegs',
    'modes',
    'modeSpeedUpperBoundsFloat32',
    'unknownModePolicy',
    'output'
  ]);
  const triplegs = captureConstructionFields(props.triplegs, [
    'tracks',
    'startRows',
    'endRows',
    'status'
  ]);
  const captured = {
    ...props,
    temporalContext: snapshotTrajectoryTemporalContext(props.temporalContext),
    spatialContext: props.spatialContext
      ? snapshotConstructionSpatialContext(props.spatialContext)
      : undefined,
    triplegs: {
      ...triplegs,
      status: captureConstructionFields(triplegs.status, ['count', 'overflow', 'candidateOverflow'])
    },
    output: captureConstructionFields(props.output, ['modalSplit', 'predictedModes'])
  };
  const bounds = resolveModalSpeedOptions(props.id ?? 'modal-split', props);
  return bounds
    ? ({...captured, modes: undefined, modeSpeedUpperBoundsFloat32: bounds} as const)
    : ({
        ...captured,
        modes: props.modes!,
        modeSpeedUpperBoundsFloat32: undefined
      } as const);
}

/** GPU modal aggregation operation. */
export class GPUModalSplitOperation extends GPUContributorOperation {
  constructor(input: ModalSplitOperationProps) {
    const props = snapshotModalSplitOperationProps(input);
    const id = props.id ?? 'modal-split';
    const timestampFormat = props.timestampFormat === undefined ? 'float32' : props.timestampFormat;
    validateRequirement(
      id,
      timestampFormat === 'float32' || timestampFormat === 'uint32x2',
      'timestampFormat must be float32 or uint32x2'
    );
    if (props.temporalContext) {
      resolveGPUTemporalContext(id, props.temporalContext, {
        encodings: [timestampFormat === 'uint32x2' ? 'int64-words' : 'float32-relative'],
        axisKinds: ['irregular']
      });
    }
    const predictedModes = props.output.predictedModes;
    super({
      id,
      emptyOutputPorts: ['modalSplit', 'predictedModes'],
      inputs: {
        positions: props.positions,
        timestamps: props.timestamps,
        trackOffsets: props.trackOffsets,
        triplegTracks: props.triplegs.tracks,
        triplegStartRows: props.triplegs.startRows,
        triplegEndRows: props.triplegs.endRows,
        triplegCount: props.triplegs.status.count,
        ...(props.triplegs.status.overflow !== undefined
          ? {triplegOverflow: props.triplegs.status.overflow}
          : {}),
        ...(props.triplegs.status.candidateOverflow !== undefined
          ? {triplegCandidateOverflow: props.triplegs.status.candidateOverflow}
          : {}),
        ...(!props.modeSpeedUpperBoundsFloat32 && props.modes !== undefined
          ? {modes: props.modes}
          : {})
      },
      outputs: {
        modalSplit: {
          value: props.output.modalSplit,
          format: 'float32',
          length: props.trackCount * props.modeCount
        },
        ...(predictedModes !== undefined
          ? {
              predictedModes: {
                value: predictedModes,
                format: 'uint32',
                length: props.triplegCapacity
              }
            }
          : {})
      },
      createContributor: getView =>
        new GPUModalSplit({
          id,
          spatialContext: props.spatialContext,
          temporalContext: props.temporalContext,
          metric: props.metric,
          modeCount: props.modeCount,
          modeSpeedUpperBoundsFloat32: props.modeSpeedUpperBoundsFloat32,
          unknownModePolicy: props.unknownModePolicy,
          positions: getView('positions', 'float32x2'),
          timestamps: getView('timestamps', timestampFormat),
          trackOffsets: getView('trackOffsets', 'uint32'),
          triplegs: {
            tracks: getView('triplegTracks', 'uint32'),
            startRows: getView('triplegStartRows', 'uint32'),
            endRows: getView('triplegEndRows', 'uint32'),
            status: {
              count: getView('triplegCount', 'uint32'),
              overflow:
                props.triplegs.status.overflow !== undefined
                  ? getView('triplegOverflow', 'uint32')
                  : undefined,
              candidateOverflow:
                props.triplegs.status.candidateOverflow !== undefined
                  ? getView('triplegCandidateOverflow', 'uint32')
                  : undefined
            }
          },
          modes:
            !props.modeSpeedUpperBoundsFloat32 && props.modes !== undefined
              ? getView('modes', 'uint32')
              : undefined,
          output: {
            modalSplit: getView<'float32'>('modalSplit'),
            predictedModes:
              predictedModes !== undefined ? getView<'uint32'>('predictedModes') : undefined
          }
        })
    });
  }
}
