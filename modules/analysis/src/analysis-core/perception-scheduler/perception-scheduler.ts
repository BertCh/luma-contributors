// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../kernels/gpu-contributor-utils';
import {
  admitPerceptionStages,
  planPerceptionFrame,
  type PerceptionTimingHistory
} from './perception-schedule-policy';
import {
  getPerceptionSchedulerConfiguration,
  MICROSECONDS_PER_MILLISECOND,
  NANOSECONDS_PER_MILLISECOND,
  type PerceptionSchedulerConfiguration
} from './perception-scheduler-parameters';
import type {
  PerceptionCachedOutput,
  PerceptionClockStatus,
  PerceptionFrame,
  PerceptionFrameResult,
  PerceptionSchedulerProps,
  PerceptionStageRun,
  PerceptionStageSubmission
} from './perception-scheduler-types';

function getFrameTimestampMicroseconds(frame: PerceptionFrame): bigint | undefined {
  const {timeMilliseconds, timestampMicroseconds} = frame;
  const value =
    timestampMicroseconds ??
    (typeof timeMilliseconds === 'number'
      ? Math.round(timeMilliseconds * MICROSECONDS_PER_MILLISECOND)
      : undefined);
  if (typeof value === 'number' && Number.isSafeInteger(value)) return BigInt(value);
  if (typeof value === 'bigint' && BigInt.asIntN(64, value) === value) return value;
  return undefined;
}

function getHostMicroseconds(value: bigint): number | bigint {
  const numeric = Number(value);
  return Number.isSafeInteger(numeric) ? numeric : value;
}

/**
 * A host scheduler for caller-owned, queue-ordered perception outputs.
 *
 * Construction-time: stage IDs, output slots, dependencies, target rates, prepared resolution
 * choices and the GPU-time allowance. Per-frame: source clock, motion, interaction, requests, queue
 * availability and observed GPU costs. A numeric rate sets the minimum interval between normal
 * periodic submissions. A dependency can pull in a stage outside its own cadence.
 *
 * runFrame is synchronous. It owns no GPU data, and publishes a slot only after enqueue succeeds.
 * A published slot is usable by subsequent same-queue work. The underlying stage owns its validity.
 */
export class PerceptionScheduler {
  readonly id: string;
  private readonly configuration: PerceptionSchedulerConfiguration;
  private readonly outputs = new Map<string, PerceptionCachedOutput>();
  private requests = new Set<string>();
  private timings: PerceptionTimingHistory = new Map();
  private latestClock?: {frameId: number; timestampMicroseconds: bigint};
  private clockEpoch = 0;
  private running = false;

  constructor(props: PerceptionSchedulerProps) {
    this.configuration = getPerceptionSchedulerConfiguration(props);
    this.id = this.configuration.id;
  }

  /**
   * Submits in dependency order. Return true after enqueueing a publishing writer and false if
   * no work ran. A thrown error reports a failure before queued writes. Return an invalidating
   * failure if writes may have been queued. Unrelated stages can proceed.
   * The callback uses the stage run's input size and actual cached dependencies.
   */
  runFrame(
    frame: PerceptionFrame,
    submitStage: (run: PerceptionStageRun) => PerceptionStageSubmission
  ): PerceptionFrameResult {
    validateRequirement(
      this.id,
      !this.running,
      'runFrame must be called outside a submission callback'
    );
    this.running = true;
    try {
      const timestampMicroseconds = getFrameTimestampMicroseconds(frame);
      if (
        !Number.isSafeInteger(frame.frameId) ||
        frame.frameId < 0 ||
        timestampMicroseconds === undefined
      ) {
        this.resetClock();
        return {
          clockStatus: 'invalidInput',
          clockEpoch: this.clockEpoch,
          submissions: [],
          outputs: new Map(),
          status: new Map(
            [...this.configuration.stages.keys()].map(stageId => [stageId, 'invalidInput'] as const)
          ),
          ratesHz: new Map(),
          estimatedGPUTimeMilliseconds: 0,
          errors: new Map(),
          timings: [],
          queueBusy: frame.queueBusy ?? false
        };
      }

      const previous = this.latestClock;
      const reset =
        previous !== undefined &&
        (frame.frameId <= previous.frameId ||
          timestampMicroseconds < previous.timestampMicroseconds);
      if (reset) this.resetClock();
      this.latestClock = {frameId: frame.frameId, timestampMicroseconds};
      return this.submitFrame(frame, timestampMicroseconds, reset ? 'reset' : 'ok', submitStage);
    } finally {
      this.running = false;
    }
  }

  private resetClock(): void {
    this.clockEpoch++;
    this.latestClock = undefined;
    this.outputs.clear();
    this.requests.clear();
    this.timings = new Map();
  }

  private submitFrame(
    frame: PerceptionFrame,
    timestampMicroseconds: bigint,
    clockStatus: Exclude<PerceptionClockStatus, 'invalidInput'>,
    submitStage: (run: PerceptionStageRun) => PerceptionStageSubmission
  ): PerceptionFrameResult {
    const {frameId, queueBusy = false} = frame;
    const timingInputs =
      clockStatus === 'reset' ? [] : (frame.timings ?? []).map(timing => ({...timing}));
    const submittedTimestampMicroseconds = getHostMicroseconds(timestampMicroseconds);
    const submittedTimeMilliseconds = Number(timestampMicroseconds) / MICROSECONDS_PER_MILLISECOND;
    const {stages, dependencyOrder, fallbacksByPrimary} = this.configuration;
    const policy = planPerceptionFrame(
      this.configuration,
      {outputs: this.outputs, requests: this.requests, timings: this.timings},
      {...frame, frameId, queueBusy, timings: timingInputs},
      timestampMicroseconds,
      this.clockEpoch
    );
    const {requests, timings, status, ratesHz, budgetNanoseconds} = policy;
    const outputs = new Map<string, PerceptionCachedOutput>();
    const errors = new Map<string, unknown>();
    const submissions: PerceptionStageRun[] = [];
    for (const output of this.outputs.values()) {
      outputs.set(output.outputSlot, getAgedOutput(output, frameId, timestampMicroseconds));
    }

    const attempted = new Set<string>();
    const dueStages = new Set(policy.due.map(({stageId}) => stageId));
    const submittedDependencies = new Set<string>();
    let remainingNanoseconds = budgetNanoseconds;
    let reconsider: boolean;
    do {
      reconsider = false;
      const {scheduled, unavailable} = admitPerceptionStages(
        this.configuration,
        policy,
        this.outputs,
        new Set([...attempted, ...submittedDependencies]),
        frameId,
        remainingNanoseconds
      );
      for (const stageId of unavailable) status.set(stageId, 'dependency-unavailable');
      // Try other reservations before a consumer commits to an older cached producer.
      // A skip may release enough budget to run the producer first. Keep dependencies
      // ordered within each group, including consumers descended from a waiting stage.
      const waiting = new Set<string>();
      const ready: string[] = [];
      for (const stageId of dependencyOrder) {
        const selected = scheduled.get(stageId);
        if (!selected) continue;
        const hasWaitingDependency = stages
          .get(stageId)!
          .dependencies.some(({stageId: producer}) => {
            // A fallback declared before this reader may write the same resident
            // data. Keep their order even when only the fallback would wait.
            const fallback = fallbacksByPrimary.get(producer);
            if (waiting.has(producer) || (fallback !== undefined && waiting.has(fallback))) {
              return true;
            }
            if (
              !dueStages.has(producer) ||
              scheduled.has(producer) ||
              attempted.has(producer) ||
              submittedDependencies.has(producer)
            )
              return false;
            const {costs, cheapest} = policy.resolutionCosts.get(producer)!;
            return selected.costNanoseconds + costs[cheapest] <= remainingNanoseconds;
          });
        if (hasWaitingDependency) waiting.add(stageId);
        else ready.push(stageId);
      }
      for (const stageId of [...ready, ...waiting]) {
        const selected = scheduled.get(stageId);
        if (!selected) continue;
        attempted.add(stageId);
        const stage = stages.get(stageId)!;
        const dependencies: PerceptionCachedOutput[] = [];
        for (const dependency of stage.dependencies) {
          const output = outputs.get(stages.get(dependency.stageId)!.outputSlot);
          if (
            output &&
            (dependency.freshness !== 'current-frame' || output.submittedFrameId === frameId)
          ) {
            dependencies.push(output);
          }
        }
        if (dependencies.length !== stage.dependencies.length) {
          status.set(stageId, 'dependency-unavailable');
          reconsider = true;
          break;
        }

        const {resolutionIndex, costNanoseconds} = selected;
        const resolution = stage.resolutions[resolutionIndex];
        const sourceOutput = dependencies.find(
          output => output.stageId === stage.sourceFrameDependency
        );
        const sourceTimestampMicroseconds =
          sourceOutput?.sourceTimestampMicroseconds ?? submittedTimestampMicroseconds;
        const source = {
          stageId,
          outputSlot: stage.outputSlot,
          submittedFrameId: frameId,
          submittedTimestampMicroseconds,
          submittedTimeMilliseconds,
          sourceFrameId: sourceOutput?.sourceFrameId ?? frameId,
          sourceTimestampMicroseconds,
          sourceTimeMilliseconds:
            Number(sourceTimestampMicroseconds) / MICROSECONDS_PER_MILLISECOND,
          resolutionIndex,
          resolution
        };
        const run = Object.freeze({
          ...source,
          clockEpoch: this.clockEpoch,
          estimatedGPUTimeMilliseconds: costNanoseconds / NANOSECONDS_PER_MILLISECOND,
          dependencies: Object.freeze(dependencies)
        });
        let submission: PerceptionStageSubmission;
        try {
          submission = submitStage(run);
        } catch (error) {
          errors.set(stageId, error);
          status.set(stageId, 'failed');
          reconsider = true;
          break;
        }
        if (!submission) {
          status.set(stageId, 'skipped');
          reconsider = true;
          break;
        }
        remainingNanoseconds -= costNanoseconds;
        if (submission !== true) {
          if ('invalidateOutput' in submission) {
            this.outputs.delete(stageId);
            outputs.delete(stage.outputSlot);
            errors.set(stageId, submission.error);
            status.set(stageId, 'failed');
          } else {
            status.set(stageId, 'skipped');
          }
          if (fallbacksByPrimary.has(stageId)) {
            // The fallback reservation was released for this writer. Reconsider
            // it against the remaining budget and the actual cached publication.
            reconsider = true;
            break;
          }
          continue;
        }

        const output = getAgedOutput(source, frameId, timestampMicroseconds);
        this.outputs.set(stageId, output);
        outputs.set(stage.outputSlot, output);
        submissions.push(run);
        // Lock only the slots this submission actually read. A cached intermediate
        // can remain in use while an earlier producer refreshes its own slot.
        for (const dependency of dependencies) submittedDependencies.add(dependency.stageId);
        requests.delete(stageId);
        status.set(stageId, 'submitted');
        const fallback = fallbacksByPrimary.get(stageId);
        if (fallback !== undefined) {
          const fallbackStatus = status.get(fallback);
          if (fallbackStatus === 'budget' || fallbackStatus === 'dependency-unavailable') {
            status.set(fallback, 'skipped');
          }
        }
      }
    } while (reconsider);

    this.requests = requests;
    this.timings = timings;
    return {
      clockStatus,
      clockEpoch: this.clockEpoch,
      submissions,
      outputs,
      status,
      ratesHz,
      estimatedGPUTimeMilliseconds:
        (budgetNanoseconds - remainingNanoseconds) / NANOSECONDS_PER_MILLISECOND,
      errors,
      timings: timingInputs,
      queueBusy
    };
  }
}

function getAgedOutput(
  source: Omit<PerceptionCachedOutput, 'ageFrames' | 'ageMicroseconds' | 'ageMilliseconds'>,
  frameId: number,
  timestampMicroseconds: bigint
): PerceptionCachedOutput {
  const age = timestampMicroseconds - BigInt(source.sourceTimestampMicroseconds);
  return Object.freeze({
    ...source,
    ageFrames: frameId - source.sourceFrameId,
    ageMicroseconds: getHostMicroseconds(age),
    ageMilliseconds: Number(age) / MICROSECONDS_PER_MILLISECOND
  });
}
