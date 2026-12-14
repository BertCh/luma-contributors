// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import {usePipeline, type PipelineOptions} from '../core/analysis';
import {definePipeline} from '../core/pipeline';
import {
  createPointInPolygonSession,
  type PointInPolygonSetup,
  type PointInPolygonInput,
  type PointInPolygonResult
} from './point-in-polygon';

export {
  type PointInPolygonSetup,
  type PointInPolygonInput,
  type PolygonStatistics,
  type PointInPolygonStatus,
  type PointInPolygonResult,
  createPointInPolygonSession
} from './point-in-polygon';

export const pointInPolygonPipeline = definePipeline<
  PointInPolygonSetup,
  PointInPolygonInput,
  PointInPolygonResult
>({
  create: createPointInPolygonSession,
  setupKey: ({
    data,
    pointCount,
    boundaryRule,
    candidateCapacity,
    geographic,
    statistics,
    verify
  }) => [
    data,
    pointCount,
    boundaryRule ?? 'half-open',
    candidateCapacity,
    geographic ?? false,
    statistics ?? false,
    verify ?? false
  ],
  inputKey: ({positions, positionRevision, values, valueRevision}) => [
    positions,
    positionRevision,
    values,
    valueRevision
  ]
});

export type PointInPolygonOptions = Omit<PointInPolygonSetup, 'statistics'> &
  PointInPolygonInput &
  PipelineOptions;

/** Keep polygon membership resident across observation changes and map styling. */
export function usePointInPolygon(options: PointInPolygonOptions) {
  const {
    data,
    pointCount,
    boundaryRule,
    candidateCapacity,
    geographic,
    verify,
    positions,
    positionRevision,
    values,
    valueRevision
  } = options;
  return usePipeline(
    pointInPolygonPipeline,
    {
      data,
      pointCount,
      boundaryRule,
      candidateCapacity,
      geographic,
      verify,
      statistics: values !== undefined
    },
    {positions, positionRevision, values, valueRevision},
    options
  );
}
