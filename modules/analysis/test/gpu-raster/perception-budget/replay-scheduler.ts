// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  PerceptionScheduler,
  type PerceptionFrame,
  type PerceptionStage,
  type PerceptionStageRun
} from '../../../src/analysis-core/perception-scheduler/index';
import {
  ANALYSIS_SIZE,
  REPLAY_HEIGHT,
  REPLAY_HERTZ,
  REPLAY_WIDTH,
  type DepthInterval,
  type ReplayStage,
  type ReplayStep
} from './perception-replay';

export const REPLAY_SCHEDULER_BUDGET_MILLISECONDS = 16;
export const REPLAY_SCHEDULER_DEPTH_TARGET_HERTZ = getReplayDepthTargetHertz(4);
export const REPLAY_SCHEDULER_STAGE_ESTIMATE_MILLISECONDS = 1;
export function getReplayDepthTargetHertz(cadenceSetting: DepthInterval): number {
  // The clip rounds each 30 Hz timestamp to a whole microsecond. Use the minimum
  // elapsed time across the intended number of frames as the scheduler's period.
  return 1_000_000 / Math.floor((cadenceSetting * 1_000_000) / REPLAY_HERTZ);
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

type ReplaySourceFrame = Pick<ReplayStep, 'frameIndex' | 'timestampMicroseconds' | 'refreshMask'>;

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
      {
        ...getStage(
          'depthReprojection',
          [CURRENT_PREPROCESSING, CACHED_DEPTH],
          'every-frame',
          'depth'
        ),
        fallbackFor: 'depth'
      },
      getStage('unprojection', [CURRENT_PREPROCESSING, CACHED_DEPTH], 'every-frame', 'depth'),
      getStage(
        'fusion',
        [{stageId: 'unprojection', freshness: 'current-frame'}],
        'every-frame',
        'unprojection'
      )
    ]
  });
  // The replay uploads detection results outside the scheduled GPU graphs.
  type MaskSource = Pick<
    PerceptionStageRun,
    'sourceFrameId' | 'sourceTimestampMicroseconds' | 'sourceTimeMilliseconds'
  >;
  let previousFrame: ReplaySourceFrame | undefined;
  let detection: MaskSource | undefined;
  let publishedMaskSource: MaskSource | undefined;
  return (
    frame: ReplaySourceFrame,
    submitStage: (stage: ReplayStage, run: PerceptionStageRun) => void,
    timings?: PerceptionFrame['timings']
  ) => {
    const {frameIndex, timestampMicroseconds} = frame;
    const seedsEpoch =
      !previousFrame ||
      frameIndex <= previousFrame.frameIndex ||
      timestampMicroseconds < previousFrame.timestampMicroseconds;
    if (seedsEpoch) {
      detection = undefined;
      publishedMaskSource = undefined;
    }
    previousFrame = frame;
    if (frame.refreshMask) {
      detection = {
        sourceFrameId: frameIndex,
        sourceTimestampMicroseconds: timestampMicroseconds,
        sourceTimeMilliseconds: timestampMicroseconds / 1000
      };
    }
    let currentDepthSubmitted = false;
    const result = scheduler.runFrame(
      {frameId: frameIndex, timestampMicroseconds, timings},
      run => {
        const stage = run.stageId as ReplayStage;
        if (stage === 'opticalFlow' && seedsEpoch) return false;
        if (stage === 'maskPropagation' && (frame.refreshMask || !detection)) return false;
        if (stage === 'unprojection' && !currentDepthSubmitted) return false;
        if (stage === 'maskPropagation') {
          submitStage(stage, {...run, ...detection});
          publishedMaskSource = detection;
        } else {
          submitStage(stage, run);
        }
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
      maskSourceFrame: detection?.sourceFrameId ?? null,
      maskAge: detection ? frameIndex - detection.sourceFrameId : null,
      estimateFlow: result.status.get('opticalFlow') === 'submitted',
      refreshDepth: inference.submittedFrameId === frameIndex,
      depthSourceFrame: inference.sourceFrameId,
      depthAge: inference.ageFrames
    };
    const outputs = Object.fromEntries(result.outputs);
    const mask = outputs['maskPropagation'];
    if (mask && publishedMaskSource) {
      const age =
        BigInt(timestampMicroseconds) - BigInt(publishedMaskSource.sourceTimestampMicroseconds);
      const ageAsNumber = Number(age);
      outputs['maskPropagation'] = {
        ...mask,
        ...publishedMaskSource,
        ageFrames: frameIndex - publishedMaskSource.sourceFrameId,
        ageMicroseconds: Number.isSafeInteger(ageAsNumber) ? ageAsNumber : age,
        ageMilliseconds: ageAsNumber / 1000
      };
    }
    return {
      step,
      stages: result.submissions.map(run => run.stageId as ReplayStage),
      admissions: {
        submissions: result.submissions.map(run =>
          run.stageId === 'maskPropagation' ? {...run, ...publishedMaskSource} : run
        ),
        outputs,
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
