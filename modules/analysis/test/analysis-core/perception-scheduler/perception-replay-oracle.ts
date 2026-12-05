// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  PerceptionFrame,
  PerceptionSchedulerProps
} from '../../../src/analysis-core/perception-scheduler/index';

export const REPLAY_SCHEDULER: PerceptionSchedulerProps = {
  gpuTimeBudgetMilliseconds: 8,
  // The consumers intentionally precede their producers in the declaration.
  stages: [
    {
      id: 'language',
      outputSlot: 'language-output',
      targetRate: 'on-demand',
      dependencies: [{stageId: 'depth'}],
      sourceFrameDependency: 'depth',
      resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 3}]
    },
    {
      id: 'mask',
      outputSlot: 'mask-output',
      targetRate: 3.125,
      dependencies: [{stageId: 'depth', freshness: 'current-frame'}],
      resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 2}]
    },
    {
      id: 'depth',
      outputSlot: 'depth-output',
      targetRate: 5,
      dependencies: [{stageId: 'flow'}],
      resolutions: [
        {width: 2, height: 1, estimatedGPUTimeMilliseconds: 2},
        {width: 4, height: 1, estimatedGPUTimeMilliseconds: 2.5}
      ]
    },
    {
      id: 'flow',
      outputSlot: 'flow-output',
      targetRate: 'every-frame',
      resolutions: [{width: 1, height: 1, estimatedGPUTimeMilliseconds: 1}]
    }
  ]
};

export const REPLAY_ORDER = ['flow', 'depth', 'mask', 'language'] as const;

export const REPLAY_FRAMES: readonly PerceptionFrame[] = [
  {frameId: 10, timestampMicroseconds: 0},
  {frameId: 11, timestampMicroseconds: 100_000, requestedStageIds: ['language']},
  {frameId: 13, timestampMicroseconds: 200_000},
  {frameId: 14, timestampMicroseconds: 320_000, interacting: true},
  {frameId: 15, timestampMicroseconds: 350_000, requestedStageIds: ['language'], queueBusy: true},
  {frameId: 16, timestampMicroseconds: 430_000}
];

/**
 * Hand-enumerated replay. The declared depth and mask periods are 200 and 320 milliseconds.
 * At 320 ms the mask pulls in depth even though only 120 ms have elapsed since its last update.
 * Depth uses width 4 in quiet frames and width 2 under interaction. The request at 350 ms
 * survives the busy queue.
 *
 * GPU words in flow/depth/mask/language order encode decimal provenance. Flow appends 1 to the
 * frame counter; depth appends its input width to flow; mask appends 3 and language appends 9 to
 * the depth they actually read. The initialized values hold until that stage runs again.
 */
export const REPLAY_ORACLE = [
  {
    submissions: ['flow', 'depth', 'mask'],
    sourceFrames: [10, 10, 10, undefined],
    values: [101, 1014, 10143, 0]
  },
  {
    submissions: ['flow', 'language'],
    sourceFrames: [11, 10, 10, 10],
    values: [111, 1014, 10143, 10149]
  },
  {
    submissions: ['flow', 'depth'],
    sourceFrames: [13, 13, 10, 10],
    values: [131, 1314, 10143, 10149]
  },
  {
    submissions: ['flow', 'depth', 'mask'],
    sourceFrames: [14, 14, 14, 10],
    values: [141, 1412, 14123, 10149]
  },
  {submissions: [], sourceFrames: [14, 14, 14, 10], values: [141, 1412, 14123, 10149]},
  {
    submissions: ['flow', 'language'],
    sourceFrames: [16, 14, 14, 14],
    values: [161, 1412, 14123, 14129]
  }
] as const;
