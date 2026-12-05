// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  PerceptionScheduler,
  type PerceptionStage,
  type PerceptionStageRun
} from '../../../src/analysis-core/perception-scheduler/index';
import {
  ANALYSIS_SIZE,
  REPLAY_HEIGHT,
  REPLAY_WIDTH,
  type DepthInterval,
  type ReplayStage,
  type ReplayStep
} from './perception-replay';

export const REPLAY_SCHEDULER_BUDGET_MILLISECONDS = 16;
export const REPLAY_SCHEDULER_DEPTH_TARGET_HERTZ = 16;
export const REPLAY_SCHEDULER_STAGE_ESTIMATE_MILLISECONDS = 1;
export function getReplayDepthTargetHertz(cadenceSetting: DepthInterval): number {
  return (REPLAY_SCHEDULER_DEPTH_TARGET_HERTZ * 4) / cadenceSetting;
}

const ANALYSIS_RESOLUTIONS = [
  {
    width: ANALYSIS_SIZE,
    height: ANALYSIS_SIZE,
    estimatedGPUTimeMilliseconds: REPLAY_SCHEDULER_STAGE_ESTIMATE_MILLISECONDS
  }
];
const CURRENT_PREPROCESSING = {stageId: 'preprocessing', freshness: 'current-frame'} as const;
const CACHED_DEPTH = {stageId: 'depth', freshness: 'cached'} as const;

type ReplaySourceFrame = Pick<
  ReplayStep,
  'frameIndex' | 'timestampMicroseconds' | 'refreshMask' | 'maskSourceFrame' | 'maskAge'
>;

function getStage(
  id: ReplayStage,
  dependencies: PerceptionStage['dependencies'] = [],
  targetRate: PerceptionStage['targetRate'] = 'every-frame',
  sourceFrameDependency?: ReplayStage
): PerceptionStage {
  return {
    id,
    outputSlot: id,
    targetRate,
    dependencies,
    resolutions: ANALYSIS_RESOLUTIONS,
    sourceFrameDependency
  };
}

export function createProductionReplayScheduler(depthInterval: DepthInterval = 4) {
  // The two depth writers are mutually exclusive. Register them before the shared depth consumers
  // and require a current depth publication before enqueueing those consumers.
  const scheduler = new PerceptionScheduler({
    gpuTimeBudgetMilliseconds: REPLAY_SCHEDULER_BUDGET_MILLISECONDS,
    stages: [
      {
        ...getStage('preprocessing'),
        resolutions: [
          {
            width: REPLAY_WIDTH,
            height: REPLAY_HEIGHT,
            estimatedGPUTimeMilliseconds: REPLAY_SCHEDULER_STAGE_ESTIMATE_MILLISECONDS
          }
        ]
      },
      getStage('depth', [CURRENT_PREPROCESSING], getReplayDepthTargetHertz(depthInterval)),
      getStage('opticalFlow', [CURRENT_PREPROCESSING]),
      getStage('maskPropagation', [{stageId: 'opticalFlow', freshness: 'current-frame'}]),
      getStage('depthReprojection', [CURRENT_PREPROCESSING, CACHED_DEPTH], 'every-frame', 'depth'),
      getStage('unprojection', [CURRENT_PREPROCESSING, CACHED_DEPTH], 'every-frame', 'depth'),
      getStage(
        'fusion',
        [{stageId: 'unprojection', freshness: 'current-frame'}],
        'every-frame',
        'unprojection'
      )
    ]
  });
  return (
    frame: ReplaySourceFrame,
    submitStage: (stage: ReplayStage, run: PerceptionStageRun) => void
  ) => {
    const {frameIndex, timestampMicroseconds} = frame;
    let currentDepthSubmitted = false;
    const result = scheduler.runFrame(
      {frameId: frameIndex, timeMilliseconds: timestampMicroseconds / 1000},
      run => {
        const stage = run.stageId as ReplayStage;
        if (stage === 'opticalFlow' && frameIndex === 0) return false;
        if (stage === 'maskPropagation' && frame.refreshMask) return false;
        if (stage === 'depthReprojection' && run.sourceFrameId === frameIndex) return false;
        if (stage === 'unprojection' && !currentDepthSubmitted) return false;
        submitStage(stage, run);
        if (stage === 'depth' || stage === 'depthReprojection') currentDepthSubmitted = true;
        return true;
      }
    );

    for (const error of result.errors.values()) throw error;

    const inference = result.outputs.get('depth');
    if (!inference || !currentDepthSubmitted) {
      throw new Error(`Production replay frame ${frameIndex} has no current depth publication`);
    }
    const step: ReplayStep = {
      ...frame,
      estimateFlow: result.status.get('opticalFlow') === 'submitted',
      refreshDepth: inference.submittedFrameId === frameIndex,
      depthSourceFrame: inference.sourceFrameId,
      depthAge: inference.ageFrames
    };
    return {
      step,
      stages: result.submissions.map(run => run.stageId as ReplayStage),
      admissions: {
        submissions: result.submissions,
        outputs: Object.fromEntries(result.outputs),
        status: Object.fromEntries(result.status),
        ratesHz: Object.fromEntries(result.ratesHz),
        estimatedGPUTimeMilliseconds: result.estimatedGPUTimeMilliseconds
      }
    };
  };
}

export type ProductionReplayAdmissions = ReturnType<
  ReturnType<typeof createProductionReplayScheduler>
>['admissions'];
