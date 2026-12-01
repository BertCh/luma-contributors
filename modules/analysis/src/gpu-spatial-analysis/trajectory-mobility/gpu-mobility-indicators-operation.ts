// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RequireTrajectoryOutput} from '../trajectory-analysis/trajectory-output-choice';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUMobilityIndicators,
  type GPUMobilityIndicatorsProps,
  type GPUMobilityIndicatorsOutput
} from './gpu-mobility-indicators';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {resolveGyrationCenter} from './gyration-center';
import {
  snapshotConstructionSpatialContext,
  captureConstructionFields
} from '../../analysis-core/kernels/construction-snapshot';

/** Graph-value names and explicit input lengths shared by both operation classes. */
export type MobilityIndicatorsOperationProps = Pick<
  GPUMobilityIndicatorsProps,
  'id' | 'spatialContext' | 'trackCount' | 'maximumEntropySequenceRows' | 'gyrationCenter'
> & {
  timestamps: string;
  timestampFormat?: 'float32' | 'uint32x2';
  rowCount: number;
  staypointCapacity: number;
  staypoints: {
    tracks: string;
    centroids: string;
    startRows: string;
    durations: string;
    locationIds?: string;
    status: {
      count: string;
      overflow?: string;
      candidateOverflow?: string;
      locationIterationLimitReached?: string;
    };
  };
  triplegCapacity?: number;
  triplegs?: {
    tracks: string;
    startRows: string;
    endRows: string;
    status: {count: string; overflow?: string; candidateOverflow?: string};
    staypointFinishRows: string;
  };
  output: RequireTrajectoryOutput<{
    radiusOfGyration?: string;
    jumpLengths?: string;
    waitingTimes?: string;
    randomEntropy?: string;
    uncorrelatedEntropy?: string;
    realEntropy?: string;
    homeLocations?: string;
    workLocations?: string;
    trackingQuality?: string;
    status?: {candidateOverflow?: string; excludedLocationCount?: string};
  }>;
};

/** @internal Capture settings and nested maps shared by both operation forms. */
export function snapshotMobilityIndicatorsOperationProps(input: MobilityIndicatorsOperationProps) {
  const props = captureConstructionFields(input, [
    'id',
    'spatialContext',
    'trackCount',
    'maximumEntropySequenceRows',
    'gyrationCenter',
    'timestamps',
    'timestampFormat',
    'rowCount',
    'staypointCapacity',
    'staypoints',
    'triplegCapacity',
    'triplegs',
    'output'
  ]);
  const stays = captureConstructionFields(props.staypoints, [
    'tracks',
    'centroids',
    'startRows',
    'durations',
    'locationIds',
    'status'
  ]);
  const legs =
    props.triplegs &&
    captureConstructionFields(props.triplegs, [
      'tracks',
      'startRows',
      'endRows',
      'status',
      'staypointFinishRows'
    ]);
  const output = captureConstructionFields(props.output, [
    'radiusOfGyration',
    'jumpLengths',
    'waitingTimes',
    'randomEntropy',
    'uncorrelatedEntropy',
    'realEntropy',
    'homeLocations',
    'workLocations',
    'trackingQuality',
    'status'
  ]);
  return {
    ...props,
    spatialContext: props.spatialContext
      ? snapshotConstructionSpatialContext(props.spatialContext)
      : undefined,
    staypoints: {
      ...stays,
      status: captureConstructionFields(stays.status, [
        'count',
        'overflow',
        'candidateOverflow',
        'locationIterationLimitReached'
      ])
    },
    triplegs: legs && {
      ...legs,
      status: captureConstructionFields(legs.status, ['count', 'overflow', 'candidateOverflow'])
    },
    // The tuple selects every indicator, preserving the input’s at-least-one guarantee.
    output: {
      ...output,
      status:
        output.status &&
        captureConstructionFields(output.status, ['candidateOverflow', 'excludedLocationCount'])
    } as RequireTrajectoryOutput<
      typeof output,
      Exclude<keyof MobilityIndicatorsOperationProps['output'], 'status'>
    >
  } as const;
}

export class GPUMobilityIndicatorsOperation extends GPUContributorOperation {
  constructor(input: MobilityIndicatorsOperationProps) {
    const props = snapshotMobilityIndicatorsOperationProps(input);
    const id = props.id ?? 'mobility-indicators';
    resolveGyrationCenter(id, props.gyrationCenter, props.spatialContext);
    const outputs: Record<string, GPUContributorOperationOutput> = {};
    for (const port of [
      'radiusOfGyration',
      'jumpLengths',
      'waitingTimes',
      'randomEntropy',
      'uncorrelatedEntropy',
      'realEntropy',
      'homeLocations',
      'workLocations',
      'trackingQuality'
    ] as const) {
      const value = props.output[port];
      if (value !== undefined)
        outputs[port] = {
          value,
          format: port === 'homeLocations' || port === 'workLocations' ? 'uint32' : 'float32',
          length:
            port === 'jumpLengths' || port === 'waitingTimes'
              ? props.staypointCapacity
              : props.trackCount
        };
    }
    validateRequirement(id, Object.keys(outputs).length > 0, 'requires at least one output');
    for (const port of ['candidateOverflow', 'excludedLocationCount'] as const) {
      const value = props.output.status?.[port];
      if (value !== undefined) outputs[port] = {value, format: 'uint32', length: 1};
    }
    super({
      id,
      inputs: {
        timestamps: props.timestamps,
        stayTracks: props.staypoints.tracks,
        centroids: props.staypoints.centroids,
        stayStartRows: props.staypoints.startRows,
        durations: props.staypoints.durations,
        ...(props.staypoints.locationIds !== undefined
          ? {locationIds: props.staypoints.locationIds}
          : {}),
        stayCount: props.staypoints.status.count,
        ...(props.staypoints.status.locationIterationLimitReached !== undefined
          ? {locationIterationLimitReached: props.staypoints.status.locationIterationLimitReached}
          : {}),
        ...(props.staypoints.status.overflow !== undefined
          ? {stayOverflow: props.staypoints.status.overflow}
          : {}),
        ...(props.staypoints.status.candidateOverflow !== undefined
          ? {stayCandidateOverflow: props.staypoints.status.candidateOverflow}
          : {}),
        ...(props.triplegs
          ? {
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
              stayFinishRows: props.triplegs.staypointFinishRows
            }
          : {})
      },
      outputs,
      createContributor: getView => {
        const optionalFloatView = (port: string) =>
          outputs[port] ? getView<'float32'>(port) : undefined;
        const optionalIntegerView = (port: string) =>
          outputs[port] ? getView<'uint32'>(port) : undefined;
        return new GPUMobilityIndicators({
          id,
          spatialContext: props.spatialContext,
          gyrationCenter: props.gyrationCenter,
          trackCount: props.trackCount,
          maximumEntropySequenceRows: props.maximumEntropySequenceRows,
          timestamps:
            props.timestampFormat === 'uint32x2'
              ? getView('timestamps', 'uint32x2')
              : getView('timestamps', 'float32'),
          staypoints: {
            tracks: getView('stayTracks', 'uint32'),
            centroids: getView('centroids', 'float32x2'),
            startRows: getView('stayStartRows', 'uint32'),
            durations: getView('durations', 'float32'),
            locationIds:
              props.staypoints.locationIds !== undefined
                ? getView('locationIds', 'uint32')
                : undefined,
            status: {
              count: getView('stayCount', 'uint32'),
              locationIterationLimitReached:
                props.staypoints.status.locationIterationLimitReached !== undefined
                  ? getView('locationIterationLimitReached', 'uint32')
                  : undefined,
              overflow:
                props.staypoints.status.overflow !== undefined
                  ? getView('stayOverflow', 'uint32')
                  : undefined,
              candidateOverflow:
                props.staypoints.status.candidateOverflow !== undefined
                  ? getView('stayCandidateOverflow', 'uint32')
                  : undefined
            }
          },
          triplegs: props.triplegs
            ? {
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
                },
                staypointFinishRows: getView('stayFinishRows', 'uint32')
              }
            : undefined,
          output: {
            radiusOfGyration: optionalFloatView('radiusOfGyration'),
            jumpLengths: optionalFloatView('jumpLengths'),
            waitingTimes: optionalFloatView('waitingTimes'),
            randomEntropy: optionalFloatView('randomEntropy'),
            uncorrelatedEntropy: optionalFloatView('uncorrelatedEntropy'),
            realEntropy: optionalFloatView('realEntropy'),
            homeLocations: optionalIntegerView('homeLocations'),
            workLocations: optionalIntegerView('workLocations'),
            trackingQuality: optionalFloatView('trackingQuality'),
            status: {
              candidateOverflow: optionalIntegerView('candidateOverflow'),
              excludedLocationCount: optionalIntegerView('excludedLocationCount')
            }
          } as GPUMobilityIndicatorsOutput
        });
      }
    });
  }
}
