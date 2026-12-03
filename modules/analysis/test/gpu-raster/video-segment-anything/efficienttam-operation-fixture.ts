// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getEfficientTAMCheckpointLayout} from '../../../src/raster-analysis/video-segment-anything/efficienttam-weights';
import type {GPUVideoSegmentAnythingOperationProps} from '../../../src/raster-analysis/video-segment-anything/gpu-video-segment-anything-operation';
import {FIXTURE_CONFIGURATION, FIXTURE_GRID} from './efficienttam-fixture';

export type FixtureFrameOperationProps = Extract<
  GPUVideoSegmentAnythingOperationProps,
  {memory: string}
>;

export function createFixtureFrameOperationProps(
  stage: FixtureFrameOperationProps['stage'] = 'initialize'
): FixtureFrameOperationProps {
  const {groups} = getEfficientTAMCheckpointLayout(FIXTURE_CONFIGURATION);
  return {
    id: `named-${stage}`,
    stage,
    grid: {...FIXTURE_GRID},
    configuration: {
      ...FIXTURE_CONFIGURATION,
      windowLayers: [...FIXTURE_CONFIGURATION.windowLayers]
    },
    image: [
      {values: 'red-values', validity: 'red-validity'},
      {values: 'green-values'},
      {values: 'blue-values'}
    ],
    weights: Object.fromEntries(Array.from(groups.keys(), group => [group, `weight-${group}`])),
    memory: 'history-bank',
    memoryState: 'history-state',
    points:
      stage === 'initialize'
        ? {count: 1, coordinates: 'point-coordinates', labels: 'point-labels'}
        : undefined,
    output: {
      maskLogits: 'mask-logits',
      lowResolutionLogits: 'low-logits',
      iou: 'predicted-iou',
      objectScoreLogit: 'object-score',
      status: {complete: 'frame-complete'}
    }
  };
}
