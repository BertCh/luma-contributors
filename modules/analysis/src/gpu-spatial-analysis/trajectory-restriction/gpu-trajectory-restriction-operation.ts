// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUContributorOperationOutput} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  snapshotTrajectoryTemporalContext,
  validateTrajectoryTimeColumns
} from '../trajectory-analysis/trajectory-common';
import {
  GPUTrajectoryRestriction,
  type GPUTrajectoryRestrictionProps
} from './gpu-trajectory-restriction';

/** Graph value names instead of views; all lengths formerly inferred from views are explicit. */
export type TrajectoryRestrictionOperationProps = Pick<
  GPUTrajectoryRestrictionProps,
  | 'id'
  | 'spatialContext'
  | 'temporalContext'
  | 'pairwiseTracks'
  | 'intervalsPerPair'
  | 'polygonRingVertexCounts'
  | 'timeBoundary'
  | 'geometryBoundary'
  | 'intervalsPerSegment'
  | 'mergeIntervals'
> & {
  positions: string;
  timestamps: string;
  trackOffsets: string;
  timestampFormat?: 'float32' | 'uint32x2';
  timeOrigin?: string;
  /** Seven scalars followed by polygon coordinates, as documented by GPUTrajectoryRestriction. */
  parameters: string;
  rowCount: number;
  trackCount: number;
  pairs?: {first: string; second: string; count?: string};
  /** Required with pairs; static pair counts are inferred from pairwiseTracks. */
  pairCapacity?: number;
  /** Required with compactIntervals. */
  compactCapacity?: number;
  output: {
    intervals: string;
    positions: string;
    status: string;
    relationships: string;
    compactIntervals?: string;
    compactPositions?: string;
    compactSources?: string;
    compactStatus?: string;
    compactSummary?: string;
  };
};

/** @internal Capture the compile-time options shared by both operation forms. */
export function snapshotRestrictionOperationProps(
  input: TrajectoryRestrictionOperationProps
): TrajectoryRestrictionOperationProps {
  const props = captureConstructionFields(input, [
    'id',
    'spatialContext',
    'temporalContext',
    'positions',
    'timestamps',
    'trackOffsets',
    'timestampFormat',
    'timeOrigin',
    'parameters',
    'rowCount',
    'trackCount',
    'pairs',
    'pairwiseTracks',
    'pairCapacity',
    'compactCapacity',
    'intervalsPerPair',
    'polygonRingVertexCounts',
    'timeBoundary',
    'geometryBoundary',
    'intervalsPerSegment',
    'mergeIntervals',
    'output'
  ]);
  return {
    ...props,
    spatialContext:
      props.spatialContext && snapshotConstructionSpatialContext(props.spatialContext),
    temporalContext: snapshotTrajectoryTemporalContext(props.temporalContext),
    pairs: props.pairs && captureConstructionFields(props.pairs, ['first', 'second', 'count']),
    pairwiseTracks: props.pairwiseTracks?.map(pair => [...pair] as const),
    polygonRingVertexCounts: props.polygonRingVertexCounts?.slice(),
    output: captureConstructionFields(props.output, [
      'intervals',
      'positions',
      'status',
      'relationships',
      'compactIntervals',
      'compactPositions',
      'compactSources',
      'compactStatus',
      'compactSummary'
    ])
  };
}

/**
 * Vector operation form of GPUTrajectoryRestriction, including word time and optional compaction.
 * Numeric parameters remain a per-frame value.
 * The inherited empty-output adapter preserves zero-row tracks/pairs without padding graph values.
 */
export class GPUTrajectoryRestrictionOperation extends GPUContributorOperation {
  constructor(input: TrajectoryRestrictionOperationProps) {
    const props = snapshotRestrictionOperationProps(input);
    validateTrajectoryTimeColumns(props.id ?? 'trajectory-restriction', props);
    const pairCount = props.pairs ? props.pairCapacity! : props.pairwiseTracks?.length;
    const intervalCount =
      pairCount === undefined
        ? props.rowCount * (props.intervalsPerSegment ?? 1)
        : pairCount * props.intervalsPerPair!;
    const outputs: Record<string, GPUContributorOperationOutput> = {
      intervals: {value: props.output.intervals, format: 'float32x2', length: intervalCount},
      positions: {value: props.output.positions, format: 'float32x4', length: intervalCount},
      status: {value: props.output.status, format: 'uint32', length: intervalCount},
      relationships: {
        value: props.output.relationships,
        format: 'uint32x4',
        length: pairCount ?? props.trackCount
      }
    };
    for (const [port, format] of [
      ['compactIntervals', 'float32x2'],
      ['compactPositions', 'float32x4'],
      ['compactSources', 'uint32x2'],
      ['compactStatus', 'uint32'],
      ['compactSummary', 'uint32']
    ] as const) {
      if (props.output[port] !== undefined)
        outputs[port] = {
          value: props.output[port]!,
          format,
          length: port === 'compactSummary' ? 3 : props.compactCapacity!
        };
    }
    super({
      id: props.id ?? 'trajectory-restriction',
      inputs: {
        sourcePositions: props.positions,
        timestamps: props.timestamps,
        trackOffsets: props.trackOffsets,
        parameters: props.parameters,
        ...(props.timeOrigin !== undefined ? {timeOrigin: props.timeOrigin} : {}),
        ...(props.pairs
          ? {
              pairFirst: props.pairs.first,
              pairSecond: props.pairs.second,
              ...(props.pairs.count !== undefined ? {pairCount: props.pairs.count} : {})
            }
          : {})
      },
      outputs,
      createContributor: getView =>
        new GPUTrajectoryRestriction({
          id: props.id,
          spatialContext: props.spatialContext,
          temporalContext: props.temporalContext,
          positions: getView('sourcePositions', 'float32x2'),
          timestamps:
            props.timestampFormat === 'uint32x2'
              ? getView('timestamps', 'uint32x2')
              : getView('timestamps', 'float32'),
          trackOffsets: getView('trackOffsets', 'uint32'),
          parameters: getView('parameters', 'float32'),
          timeOrigin: props.timeOrigin !== undefined ? getView('timeOrigin', 'uint32') : undefined,
          pairwiseTracks: props.pairwiseTracks,
          pairs: props.pairs
            ? {
                first: getView('pairFirst', 'uint32'),
                second: getView('pairSecond', 'uint32'),
                count: props.pairs.count !== undefined ? getView('pairCount', 'uint32') : undefined
              }
            : undefined,
          intervalsPerPair: props.intervalsPerPair,
          polygonRingVertexCounts: props.polygonRingVertexCounts,
          timeBoundary: props.timeBoundary,
          geometryBoundary: props.geometryBoundary,
          intervalsPerSegment: props.intervalsPerSegment,
          mergeIntervals: props.mergeIntervals,
          output: {
            intervals: getView<'float32x2'>('intervals'),
            positions: getView<'float32x4'>('positions'),
            status: getView<'uint32'>('status'),
            relationships: getView<'uint32x4'>('relationships'),
            compactIntervals:
              props.output.compactIntervals !== undefined
                ? getView<'float32x2'>('compactIntervals')
                : undefined,
            compactPositions:
              props.output.compactPositions !== undefined
                ? getView<'float32x4'>('compactPositions')
                : undefined,
            compactSources:
              props.output.compactSources !== undefined
                ? getView<'uint32x2'>('compactSources')
                : undefined,
            compactStatus:
              props.output.compactStatus !== undefined
                ? getView<'uint32'>('compactStatus')
                : undefined,
            compactSummary:
              props.output.compactSummary !== undefined
                ? getView<'uint32'>('compactSummary')
                : undefined
          }
        }),
      emptyOutputPorts: Object.keys(outputs).filter(port => port !== 'compactSummary')
    });
  }
}
