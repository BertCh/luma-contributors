// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {commands} from 'vitest/browser';
import {submitGPUCommandGraphWithTimings} from '../../../src/computation-record/submit-timed-command-graph';
import {
  GPU_FRAME_STAMP_LAYOUT,
  packGPUFrameStamp
} from '../../../src/analysis-core/contracts/camera-geometry';
import {isSoftwareDevice, readFloat32, readUint32} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  ANALYSIS_SIZE,
  createReplaySchedule,
  FRAME_COUNT,
  getReplayMaskBox,
  MASK_INTERVAL,
  renderReplayFrame,
  renderReplayMask,
  REPLAY_HEIGHT,
  REPLAY_HERTZ,
  REPLAY_STAGES,
  REPLAY_WIDTH,
  type DepthInterval,
  type ReplayStage,
  type ReplayStep
} from './perception-replay';
import {
  getReplayTimingCoverage,
  requireReplayOutputEvidence,
  requireReplayStageCounts,
  requireReplayTimingCoverage,
  type ReplayTimingCoverage
} from './replay-evidence';
import {
  createReplayPipeline,
  FLOW_ITERATIONS,
  MODEL_INPUT_LIMIT,
  VOLUME_DIMENSIONS
} from './replay-pipeline';
import {getReplayCameraToWorld} from './replay-production-stages';
import {
  createProductionReplayScheduler,
  getReplayDepthTargetHertz,
  REPLAY_SCHEDULER_BUDGET_MILLISECONDS,
  REPLAY_SCHEDULER_DEPTH_TARGET_HERTZ,
  REPLAY_SCHEDULER_STAGE_ESTIMATE_MILLISECONDS,
  type ProductionReplayAdmissions
} from './replay-scheduler';
import {
  COMPETING_COPY_BYTES,
  COMPETING_COPY_SENTINEL,
  CONTENTION_REPLAY_PLAN,
  getPerceptionReportPath,
  REPLAY_STAGE_CONTRIBUTORS
} from './replay-report';

const environment = import.meta.env;
const runBenchmark = environment['VITE_PERCEPTION_BUDGET_BENCHMARK'] === 'true';
const MAXIMUM_IN_FLIGHT_FRAMES = 4;
const PROFILE_FRAME_COUNT = 16;
const WARMUP_FRAME_COUNT = 4;

type Pipeline = ReturnType<typeof createReplayPipeline>;
type Clip = ReturnType<typeof prepareClip>;
type FrameSubmission = {
  schedule: ReplayStep;
  stages: ReplayStage[];
  admissions?: ProductionReplayAdmissions;
};

function prepareClip() {
  return createReplaySchedule(FRAME_COUNT, 4).map(({frameIndex, timestampMicroseconds}) => {
    const mask = renderReplayMask(frameIndex);
    return {
      rgba: renderReplayFrame(frameIndex),
      cameraToWorld: getReplayCameraToWorld(frameIndex),
      mask,
      maskBox: getReplayMaskBox(mask),
      stamp: packGPUFrameStamp({frameIndex, timestampMicroseconds})
    };
  });
}

function queueFor(device: Device): GPUQueue {
  return (device.handle as GPUDevice).queue;
}

function getStage(pipeline: Pipeline, stageName: ReplayStage) {
  const stage = pipeline.stages.get(stageName);
  if (!stage) throw new Error(`Missing compiled replay stage ${stageName}`);
  return stage;
}

function commitFrame(device: Device, pipeline: Pipeline, step: ReplayStep, stages: ReplayStage[]) {
  const encoder = device.createCommandEncoder();
  try {
    pipeline.endFrame(encoder, step, stages);
    device.submit(encoder.finish());
  } finally {
    encoder.destroy();
  }
}

function submitProductionFrame(
  device: Device,
  pipeline: Pipeline,
  frame: ReplayStep,
  admit: ReturnType<typeof createProductionReplayScheduler>
): FrameSubmission {
  const {step, stages, admissions} = admit(frame, (stage, run) => {
    if (stage === 'depthReprojection') {
      pipeline.prepareDepthReprojection(frame.frameIndex, run.sourceFrameId);
    }
    // The scheduler gets a publication acknowledgement only after a real device submission.
    submitGPUCommandGraphWithTimings(
      device,
      getStage(pipeline, stage),
      {
        parameters: undefined
      },
      {timestamps: false}
    ).destroy();
  });
  commitFrame(device, pipeline, step, stages);
  return {schedule: step, stages, admissions};
}

function getAdmissionCounts(frames: readonly FrameSubmission[]) {
  return REPLAY_STAGES.map(stage => frames.filter(frame => frame.stages.includes(stage)).length);
}

function summarize(samples: readonly number[]) {
  if (!samples.length) return null;
  const sorted = [...samples].sort((left, right) => left - right);
  const quantile = (fraction: number) => sorted[Math.ceil(fraction * sorted.length) - 1];
  return {
    count: samples.length,
    minimum: sorted[0],
    median: quantile(0.5),
    percentile95: quantile(0.95),
    maximum: sorted[sorted.length - 1]
  };
}

async function verifyReplay(
  pipeline: Pipeline,
  scheduledCounts: readonly number[],
  separateCopy: boolean,
  label: string
) {
  const outputEvidence = await pipeline.readExecutionEvidence();
  const status = pipeline.status;
  const [
    [firstPreprocessedSample],
    [preprocessingComplete],
    [depthComplete],
    [flowComplete],
    [unprojectionComplete],
    [fusionComplete],
    [integratedVoxels]
  ] = await Promise.all([
    readFloat32(status.preprocessedColor, 1),
    readUint32(status.colorComplete, 1),
    readUint32(status.depthComplete, 1),
    readUint32(status.flowComplete, 1),
    readUint32(status.unprojectionComplete, 1),
    readUint32(status.fusionComplete, 1),
    readUint32(status.integratedVoxels, 1)
  ]);
  requireReplayStageCounts(label, scheduledCounts, outputEvidence.counts);
  requireReplayOutputEvidence(label, outputEvidence);
  expect(firstPreprocessedSample, label).toBeGreaterThan(0);
  expect(firstPreprocessedSample, label).toBeLessThanOrEqual(1);
  expect(preprocessingComplete, label).toBe(1);
  expect(depthComplete, label).toBe(1);
  expect(flowComplete, label).toBe(1);
  expect(unprojectionComplete, label).toBe(1);
  expect(fusionComplete, label).toBe(1);
  expect(integratedVoxels, label).toBeGreaterThan(0);
  expect(outputEvidence.competingCopySentinel, label).toBe(
    separateCopy ? COMPETING_COPY_SENTINEL : 0
  );
  return {
    ...outputEvidence,
    firstPreprocessedSample,
    preprocessingComplete,
    depthComplete,
    flowComplete,
    unprojectionComplete,
    fusionComplete,
    integratedVoxels
  };
}

/** Normal path: one unprofiled command buffer per frame, bounded queue depth, no interstage waits. */
async function measureReplay(
  device: Device,
  pipeline: Pipeline,
  clip: Clip,
  frameCount: number,
  depthInterval: DepthInterval,
  separateCopy = false
) {
  const schedule = createReplaySchedule(frameCount, 4);
  const admit = createProductionReplayScheduler(depthInterval);
  const queue = queueFor(device);
  pipeline.reset();
  await queue.onSubmittedWorkDone();
  const frameSamples: (FrameSubmission & {
    framesAhead: number;
    hostSubmitMilliseconds: number;
    submissionToCompletionMilliseconds: number;
    frameReadyToCompletionMilliseconds: number;
  })[] = [];
  const pending = new Map<number, Promise<void>>();
  const start = performance.now();
  for (const step of schedule) {
    if (pending.size === MAXIMUM_IN_FLIGHT_FRAMES) {
      // Fences signal in submission order; a callback measures host-observed completion.
      await pending.values().next().value;
    }
    const framesAhead = pending.size;
    const frameStart = performance.now();
    pipeline.startFrame(step, clip[step.frameIndex]);
    if (separateCopy) pipeline.submitCompetingCopy();
    const frame = submitProductionFrame(device, pipeline, step, admit);
    const submitted = performance.now();
    pending.set(
      step.frameIndex,
      queue.onSubmittedWorkDone().then(() => {
        const completed = performance.now();
        frameSamples[step.frameIndex] = {
          ...frame,
          framesAhead,
          hostSubmitMilliseconds: submitted - frameStart,
          submissionToCompletionMilliseconds: completed - submitted,
          frameReadyToCompletionMilliseconds: completed - frameStart
        };
        pending.delete(step.frameIndex);
      })
    );
  }
  await Promise.all(pending.values());
  const elapsedMilliseconds = performance.now() - start;
  const scheduledStageCounts = getAdmissionCounts(frameSamples);
  // Independent counts for a 30 Hz clip starting at frame zero. Detection refreshes
  // at frames 0, 6, … and the first frame has no optical-flow predecessor.
  const inferenceCount = Math.ceil(frameCount / depthInterval);
  expect(scheduledStageCounts).toEqual([
    frameCount,
    inferenceCount,
    frameCount - 1,
    frameCount - Math.ceil(frameCount / 6),
    frameCount - inferenceCount,
    frameCount,
    frameCount
  ]);
  const evidence = await verifyReplay(
    pipeline,
    scheduledStageCounts,
    separateCopy,
    `${frameCount} frames, scheduler depth cadence setting ${depthInterval}, competing copy ${separateCopy}`
  );
  const lastVideoIdentity = await readUint32(pipeline.videoIdentity);
  const [lastObjectAge] = await readUint32(pipeline.objectAge, 1);
  expect(lastObjectAge).toBe(frameSamples[frameCount - 1].schedule.maskAge);
  const stampWords = GPU_FRAME_STAMP_LAYOUT.wordCount;
  expect(lastVideoIdentity.slice(0, stampWords)).toEqual([...clip[frameCount - 1].stamp]);
  expect(lastVideoIdentity.slice(stampWords, stampWords + 4)).toEqual([
    REPLAY_WIDTH,
    REPLAY_HEIGHT,
    ANALYSIS_SIZE,
    ANALYSIS_SIZE
  ]);
  expect(scheduledStageCounts[REPLAY_STAGES.indexOf('preprocessing')]).toBe(frameCount);
  expect(scheduledStageCounts[REPLAY_STAGES.indexOf('depth')]).toBeGreaterThan(0);
  expect(scheduledStageCounts[REPLAY_STAGES.indexOf('depthReprojection')]).toBeGreaterThan(0);
  expect(scheduledStageCounts[REPLAY_STAGES.indexOf('unprojection')]).toBe(frameCount);
  expect(scheduledStageCounts[REPLAY_STAGES.indexOf('fusion')]).toBe(frameCount);
  const elapsedSeconds = elapsedMilliseconds / 1000;
  const maskRefreshes = schedule.filter(step => step.refreshMask).length;
  const stageRates = Object.fromEntries(
    REPLAY_STAGES.map((stageName, index) => {
      const gpuExecutions = evidence.counts[index];
      return [
        stageName,
        {
          gpuExecutions,
          scheduledRuns: scheduledStageCounts[index],
          scheduledHertz: (scheduledStageCounts[index] * REPLAY_HERTZ) / frameCount,
          achievedHertz: elapsedSeconds > 0 ? gpuExecutions / elapsedSeconds : null
        }
      ];
    })
  );
  return {
    depthCadenceSetting: depthInterval,
    depthTargetHertz: getReplayDepthTargetHertz(depthInterval),
    frameCount,
    competingCopies: separateCopy ? frameCount : 0,
    elapsedMilliseconds,
    achievedFramesPerSecond: elapsedSeconds > 0 ? frameCount / elapsedSeconds : null,
    stageRates,
    evidence,
    lastVideoIdentity,
    lastObjectAge,
    syntheticMaskRefresh: {
      runs: maskRefreshes,
      scheduledHertz: (maskRefreshes * REPLAY_HERTZ) / frameCount,
      achievedHertz: elapsedSeconds > 0 ? maskRefreshes / elapsedSeconds : null
    },
    submitMilliseconds: summarize(frameSamples.map(sample => sample.hostSubmitMilliseconds)),
    frameReadyToCompletionMilliseconds: summarize(
      frameSamples.map(sample => sample.frameReadyToCompletionMilliseconds)
    ),
    submissionToCompletionMilliseconds: summarize(
      frameSamples.map(sample => sample.submissionToCompletionMilliseconds)
    ),
    queueCompletionMillisecondsWithDepth: summarize(
      frameSamples
        .filter(sample => sample.schedule.refreshDepth)
        .map(sample => sample.submissionToCompletionMilliseconds)
    ),
    queueCompletionMillisecondsWithoutDepth: summarize(
      frameSamples
        .filter(sample => !sample.schedule.refreshDepth)
        .map(sample => sample.submissionToCompletionMilliseconds)
    ),
    frameSamples
  };
}

/** Separate timestamp replay; draining between stages makes the timestamp observer effect explicit. */
async function profileStages(
  device: Device,
  pipeline: Pipeline,
  clip: Clip,
  frames: readonly FrameSubmission[]
) {
  const queue = queueFor(device);
  const samples = new Map<ReplayStage, {coverage: ReplayTimingCoverage[]; wall: number[]}>();
  for (const stageName of REPLAY_STAGES) samples.set(stageName, {coverage: [], wall: []});
  pipeline.reset();
  await queue.onSubmittedWorkDone();
  for (const {schedule: step, stages} of frames) {
    pipeline.startFrame(step, clip[step.frameIndex]);
    if (stages.includes('depthReprojection')) {
      pipeline.prepareDepthReprojection(step.frameIndex, step.depthSourceFrame);
    }
    await queue.onSubmittedWorkDone(); // Exclude source ingest and parameter writes from stage samples.
    for (const stageName of stages) {
      const stageSamples = samples.get(stageName);
      if (!stageSamples) throw new Error(`Missing replay timing bucket ${stageName}`);
      const start = performance.now();
      const submission = submitGPUCommandGraphWithTimings(device, getStage(pipeline, stageName), {
        parameters: undefined
      });
      try {
        await queue.onSubmittedWorkDone();
        stageSamples.wall.push(performance.now() - start);
        const timings = await submission.readTimings();
        stageSamples.coverage.push(
          getReplayTimingCoverage(submission.encoding.stats.nodes, timings?.nodes)
        );
      } finally {
        submission.destroy();
      }
    }
    commitFrame(device, pipeline, step, stages);
    await queue.onSubmittedWorkDone();
  }
  const counts = getAdmissionCounts(frames);
  const timestampsAvailable = device.features.has('timestamp-query');
  return Object.fromEntries(
    [...samples.entries()].map(([stageName, values], index) => {
      requireReplayTimingCoverage(stageName, counts[index], timestampsAvailable, values.coverage);
      expect(values.wall, stageName).toHaveLength(counts[index]);
      const completeSamples = values.coverage.flatMap(sample =>
        sample.gpuMilliseconds === null ? [] : [sample.gpuMilliseconds]
      );
      const partialRuns = values.coverage.filter(
        sample => sample.gpuMilliseconds === null && sample.timedPassSubtotalMilliseconds !== null
      ).length;
      return [
        stageName,
        {
          scheduledRuns: counts[index],
          gpuMilliseconds:
            completeSamples.length === counts[index] ? summarize(completeSamples) : null,
          completeGpuSamples: completeSamples,
          partialGpuRuns: partialRuns,
          gpuCoverage: values.coverage,
          isolatedWallMilliseconds: summarize(values.wall),
          isolatedWallSamples: values.wall
        }
      ];
    })
  );
}

async function captureReplay(device: Device, clip: Clip) {
  const pipeline = createReplayPipeline(device, true);
  try {
    // The contributor-specific nodes make the report attribution part of the executable spec.
    for (const [stage, nodeId] of [
      ['preprocessing', 'production-video-frame-tensor-horizontal'],
      ['maskPropagation', 'production-object-propagation-propagate-boxes'],
      ['depthReprojection', 'production-depth-reprojection-project'],
      ['unprojection', 'production-depth-unprojection-points'],
      ['fusion', 'production-depth-tsdf-fusion-integrate']
    ] as const) {
      expect(getStage(pipeline, stage).stats.nodeOrder, REPLAY_STAGE_CONTRIBUTORS[stage]).toContain(
        nodeId
      );
    }
    // Warm both paths before alternating the order of the matched measurements.
    await measureReplay(device, pipeline, clip, WARMUP_FRAME_COUNT, 4);
    await measureReplay(device, pipeline, clip, WARMUP_FRAME_COUNT, 4, true);
    const contentionRuns: Awaited<ReturnType<typeof measureReplay>>[] = [];
    for (const {depthInterval, separateCopy} of CONTENTION_REPLAY_PLAN) {
      contentionRuns.push(
        await measureReplay(device, pipeline, clip, FRAME_COUNT, depthInterval, separateCopy)
      );
    }
    const higherDepthLoad = await measureReplay(device, pipeline, clip, FRAME_COUNT, 2);
    const stageTimings = await profileStages(
      device,
      pipeline,
      clip,
      contentionRuns[0].frameSamples.slice(0, PROFILE_FRAME_COUNT)
    );
    return {contentionRuns, higherDepthLoad, stageTimings, memory: pipeline.memory};
  } finally {
    await queueFor(device)
      .onSubmittedWorkDone()
      .finally(() => pipeline.destroy());
  }
}

it.skipIf(!runBenchmark)(
  'SP-BUDGET-01 reports resident perception throughput and phase timings on the scheduled production replay',
  {timeout: 600_000},
  async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const clip = prepareClip();
    const {contentionRuns, higherDepthLoad, stageTimings, memory} = await captureReplay(
      device,
      clip
    );
    const recordedAt = new Date().toISOString();
    const sourceRevision = environment['VITE_BENCHMARK_REVISION'] ?? null;
    const reportPath = getPerceptionReportPath(
      recordedAt,
      `${device.info.vendor}-${device.info.renderer}`,
      sourceRevision,
      crypto.randomUUID()
    );
    const report = {
      schemaVersion: 4,
      benchmark: 'SP-BUDGET-01',
      recordedAt,
      reportPath,
      sourceRevision,
      sourceState: environment['VITE_BENCHMARK_SOURCE_STATE'] ?? null,
      device: device.info,
      softwareAdapter: isSoftwareDevice(device),
      userAgent: navigator.userAgent,
      timestampQueriesAvailable: device.features.has('timestamp-query'),
      workload: {
        frameCount: FRAME_COUNT,
        videoSize: [REPLAY_WIDTH, REPLAY_HEIGHT],
        analysisSize: [ANALYSIS_SIZE, ANALYSIS_SIZE],
        replayHertz: REPLAY_HERTZ,
        contributors: REPLAY_STAGE_CONTRIBUTORS,
        preprocessing:
          'RGBA8-unorm VideoFrame copy, bilinear stretch, identity RGB normalization, NCHW output',
        maskRefreshEveryFrames: MASK_INTERVAL,
        maximumInFlightFrames: MAXIMUM_IN_FLIGHT_FRAMES,
        warmupFramesPerCondition: WARMUP_FRAME_COUNT,
        profiledFrames: PROFILE_FRAME_COUNT,
        volumeDimensions: VOLUME_DIMENSIONS,
        depthModel: 'Reduced Depth Anything V2 fixture with deterministic pseudo-random weights',
        depthEncoderGrid: [MODEL_INPUT_LIMIT, MODEL_INPUT_LIMIT],
        flowModel: 'RAFT Small with deterministic pseudo-random weights',
        flowIterations: FLOW_ITERATIONS
      },
      designTargets: {
        source: 'dev-docs/roadmap.md SP-SCHED-01 and SP-BUDGET-01',
        milliseconds: {
          preprocessing: [0.5, 2],
          classicalFlow: [2, 8],
          tracking: [1, 3],
          depth: [20, 50],
          detection: [10, 40],
          segmentation: [20, 100],
          fusion: [1, 10]
        },
        hertz: {depth: [10, 30], detection: [2, 10], segmentation: [2, 10], matching: [2, 10]},
        cadence: {
          depthEveryFrames: [2, 4],
          geometry: 'every frame',
          flow: 'every frame',
          tracking: 'every frame',
          matching: 'keyframes',
          language: 'on demand'
        }
      },
      method: {
        throughput:
          'Unpaced throughput on one queue. Stage rates use GPU execution counters. The measured path includes media upload, counter dispatches, encoding, cache copies and the final drain.',
        contention:
          'Same scheduler depth target and in-flight limit in both conditions. Each competing frame submits a separate fixed device buffer copy just before its perception submission. Conditions run in paired AB and BA order.',
        phaseGpu:
          'A GPU stage cost requires timestamps for every executed contributor node. The counter is excluded. Partial coverage records a timed subtotal and missing node IDs; wall time is retained.',
        phaseWall:
          'Host encode, submit and queue completion in the serialized replay, before timing readback.',
        memory:
          'Resident allocation lower bound from caller buffers (including competing-copy buffers), the texture payload and compiled transients. Node-owned allocations, driver storage, media staging and profiling allocations are outside this sum.',
        scope:
          'Synthetic mask refresh and supplied camera poses. RAFT flow, pseudo-metric depth, no display or model-accuracy measurement.'
      },
      memory,
      stageTimings,
      scheduling: {
        scheduler: 'PerceptionScheduler',
        budgetMilliseconds: REPLAY_SCHEDULER_BUDGET_MILLISECONDS,
        baselineDepthTargetHertz: REPLAY_SCHEDULER_DEPTH_TARGET_HERTZ,
        initialStageEstimateMilliseconds: REPLAY_SCHEDULER_STAGE_ESTIMATE_MILLISECONDS,
        submission: 'A command buffer per admitted stage, with cache copies at frame end',
        profiling: 'Serial replay of admitted stage order and source IDs from the throughput run'
      },
      contention: {
        competingCopyBytesPerFrame: COMPETING_COPY_BYTES,
        runs: contentionRuns,
        withoutCompetingCopyMilliseconds: summarize(
          contentionRuns
            .filter(run => run.competingCopies === 0)
            .flatMap(run => run.frameSamples.map(frame => frame.frameReadyToCompletionMilliseconds))
        ),
        withCompetingCopyMilliseconds: summarize(
          contentionRuns
            .filter(run => run.competingCopies > 0)
            .flatMap(run => run.frameSamples.map(frame => frame.frameReadyToCompletionMilliseconds))
        )
      },
      depthCadenceComparison: {
        baselineRunIndices: [0, 3],
        higherTargetRun: higherDepthLoad
      }
    };
    console.log(`PERCEPTION_BUDGET_REPORT ${JSON.stringify(report)}`);
    await commands.writeFile(reportPath, `${JSON.stringify(report, null, 2)}\n`);
  }
);
