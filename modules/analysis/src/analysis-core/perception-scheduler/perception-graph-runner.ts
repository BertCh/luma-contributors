// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CommandBuffer, Device} from '@luma.gl/core/api';
import {GPUCommandGraphSubmissionPacer} from '@luma.gl/graph/api/diagnostics';
import {type CompiledGPUCommandGraph, type GPUCommandGraphEncodeOptions} from '@luma.gl/graph/api';
import {
  submitGPUCommandGraphWithTimings,
  type GPUCommandGraphTimedSubmission
} from '../../computation-record/submit-timed-command-graph';
import {validateRequirement} from '../kernels/gpu-contributor-utils';
import type {PerceptionScheduler} from './perception-scheduler';
import type {
  PerceptionFrame,
  PerceptionFrameResult,
  PerceptionStageRun,
  PerceptionStageSubmission,
  PerceptionTiming
} from './perception-scheduler-types';

export type PerceptionGraphStage<Parameters> = Readonly<{
  compiled: CompiledGPUCommandGraph<Parameters>;
  encodeOptions: GPUCommandGraphEncodeOptions<Parameters>;
  /** The slot writer. Required for a multi-node graph containing conditional or indirect nodes. */
  outputNodeId?: string;
}>;

export type PerceptionGraphRunnerProps<Parameters> = Readonly<{
  device: Device;
  scheduler: PerceptionScheduler;
  /**
   * Resolve resident bindings and a compiled graph for the selected input shape. Call
   * reportOutputWrite before any preparation-time queue operation that may mutate the output slot.
   * Without this notification the runner assumes preparation leaves the cached slot untouched.
   */
  prepareStage: (
    run: PerceptionStageRun,
    reportOutputWrite: () => void
  ) => PerceptionGraphStage<Parameters> | undefined;
  /** Defaults to true. Timestamped graphs use separate compute passes. */
  timestamps?: boolean;
}>;

export type PerceptionGraphCompletion = Readonly<{
  timings: readonly PerceptionTiming[];
  timingErrors: ReadonlyMap<string, unknown>;
  queueError?: unknown;
}>;

export type PerceptionGraphFrameResult = PerceptionFrameResult &
  Readonly<{
    /** Handles a batch's fence without waiting for diagnostic readback. */
    queueCompletion?: Promise<Pick<PerceptionGraphCompletion, 'queueError'>>;
    /** Reports fence and timing diagnostics once both have settled. */
    completion?: Promise<PerceptionGraphCompletion>;
  }>;

type TimedStage = {
  run: PerceptionStageRun;
  submitted: GPUCommandGraphTimedSubmission;
  published: boolean;
};

/**
 * Adapts PerceptionScheduler to compiled graphs on one device. Call after submitting display
 * work. Only one perception batch is tracked in flight. The caller owns all compiled graphs,
 * all stage data, and their retirement after queued use. This runner owns transient timing
 * queries and fences. Give each runner its own scheduler for the lifetime of a source stream.
 */
export class PerceptionGraphRunner<Parameters = void> {
  private readonly device: Device;
  private readonly submissionDevice: Device;
  private readonly scheduler: PerceptionScheduler;
  private readonly prepareStage: PerceptionGraphRunnerProps<Parameters>['prepareStage'];
  private readonly timestamps: boolean;
  private readonly pacer = new GPUCommandGraphSubmissionPacer({
    dutyCycle: 1,
    minimumCooldownMilliseconds: 0,
    maximumCooldownMilliseconds: 0
  });
  private timings: readonly PerceptionTiming[] = [];
  private clockEpoch = 0;
  private readingTimestamps = false;
  private enqueueAttempted = false;
  private queueTrackingFailed = false;

  constructor({
    device,
    scheduler,
    prepareStage,
    timestamps = true
  }: PerceptionGraphRunnerProps<Parameters>) {
    validateRequirement(
      scheduler.id,
      typeof prepareStage === 'function',
      'prepareStage must be a function'
    );
    this.device = device;
    // Observe the public submit call without changing the shared profiler or the underlying device.
    // Keep this view stable so the profiler can retry query cleanup on subsequent calls.
    const submit = (commandBuffer?: CommandBuffer) => {
      this.enqueueAttempted = true;
      device.submit(commandBuffer);
    };
    this.submissionDevice = new Proxy(device, {
      get(original, property) {
        if (property === 'submit') return submit;
        const value = Reflect.get(original, property, original);
        return typeof value === 'function' ? value.bind(original) : value;
      }
    });
    this.scheduler = scheduler;
    this.prepareStage = prepareStage;
    this.timestamps = timestamps;
  }

  /**
   * Submit admitted GPU work immediately and use settled timestamp queries on the next frame.
   * Supply separately measured costs in frame.timings when hardware timings are unavailable.
   */
  runFrame(frame: PerceptionFrame): PerceptionGraphFrameResult {
    const timedStages: TimedStage[] = [];
    let attemptedSubmission = false;
    const timestamps = this.timestamps && !this.readingTimestamps;
    const result = this.scheduler.runFrame(
      {
        ...frame,
        queueBusy: Boolean(frame.queueBusy || this.queueTrackingFailed || !this.pacer.isReady()),
        timings: [...this.timings, ...(frame.timings ?? [])]
      },
      (run): PerceptionStageSubmission => {
        this.enqueueAttempted = false;
        let preparationWroteOutput = false;
        const reportOutputWrite = () => {
          preparationWroteOutput = true;
          this.enqueueAttempted = true;
        };
        const skippedWriter = () => {
          validateRequirement(
            this.scheduler.id,
            !preparationWroteOutput,
            'prepareStage must enqueue its writer after modifying a published slot'
          );
        };
        try {
          const graph = this.prepareStage(run, reportOutputWrite);
          if (!graph) {
            skippedWriter();
            return false;
          }
          validateRequirement(
            this.scheduler.id,
            graph.compiled.device === this.device,
            'prepareStage must return a compiled graph on the runner device'
          );
          const {compiled, encodeOptions, outputNodeId} = graph;
          const {nodes, conditionalNodeCount} = compiled.preflight;
          const usesIndirect = (node: (typeof nodes)[number]) =>
            node.resources?.some(resource => resource.usage === 'indirect');
          validateRequirement(
            this.scheduler.id,
            nodes.length <= 1 || outputNodeId !== undefined || conditionalNodeCount === 0,
            'prepareStage.outputNodeId must identify the writer for a conditional multi-node graph'
          );
          validateRequirement(
            this.scheduler.id,
            nodes.length <= 1 || outputNodeId !== undefined || !nodes.some(usesIndirect),
            'prepareStage.outputNodeId must identify the writer for a multi-node graph with indirect work'
          );
          // createFillNode emits this metadata for its zero-component compute
          // variant. Other nodes can record work with an unspecified command count.
          const isEmptyFill = (node: (typeof nodes)[number]) =>
            node.type === 'compute' &&
            node.variant === 'fill' &&
            node.commandCount === 0 &&
            node.resources?.length === 0;
          const outputNode =
            outputNodeId === undefined
              ? nodes.length === 1
                ? nodes[0]
                : undefined
              : nodes.find(node => node.id === outputNodeId);
          validateRequirement(
            this.scheduler.id,
            outputNodeId === undefined || outputNode !== undefined,
            'prepareStage.outputNodeId must name a node in the compiled graph'
          );
          validateRequirement(
            this.scheduler.id,
            !outputNode || (outputNode.condition?.source !== 'gpu' && !usesIndirect(outputNode)),
            'prepareStage.outputNodeId must name a writer whose execution is known at encode time'
          );
          if (nodes.every(isEmptyFill)) {
            skippedWriter();
            return false;
          }
          const submitted = submitGPUCommandGraphWithTimings(
            this.submissionDevice,
            compiled,
            encodeOptions,
            {timestamps}
          );
          const timedStage = {run, submitted, published: false};
          timedStages.push(timedStage);
          const stats = submitted.encoding.stats;
          if (stats.nodeCount === 0) {
            skippedWriter();
            return false;
          }
          if (outputNode) {
            const encoded = stats.nodes.find(node => node.id === outputNode.id);
            if (isEmptyFill(outputNode) || !encoded || encoded.condition?.outcome === 'skipped') {
              skippedWriter();
              return {enqueued: true};
            }
          }
          timedStage.published = true;
          return true;
        } catch (error) {
          if (this.enqueueAttempted) return {invalidateOutput: true, error};
          throw error;
        } finally {
          attemptedSubmission ||= this.enqueueAttempted;
        }
      }
    );
    this.clockEpoch = result.clockEpoch;
    this.timings = [];
    return attemptedSubmission
      ? {...result, ...this.trackBatch(timedStages, this.clockEpoch)}
      : result;
  }

  private trackBatch(
    stages: readonly TimedStage[],
    clockEpoch: number
  ): Pick<PerceptionGraphFrameResult, 'queueCompletion' | 'completion'> {
    let queueCompletion: Promise<void>;
    try {
      const fence = this.device.createFence();
      queueCompletion = fence.signaled.finally(() => fence.destroy());
    } catch (error) {
      this.queueTrackingFailed = true;
      queueCompletion = Promise.reject(error);
    }
    const fenceOutcome = queueCompletion.then(
      (): Pick<PerceptionGraphCompletion, 'queueError'> => ({}),
      (queueError: unknown) => {
        this.queueTrackingFailed = true;
        return {queueError};
      }
    );
    const queueOutcome = this.pacer.trackSubmission(fenceOutcome).then(() => fenceOutcome);
    const readingTimestamps = stages.some(({submitted}) => submitted.timestamped);
    if (readingTimestamps) this.readingTimestamps = true;
    const timingOutcomes = Promise.allSettled(
      stages.map(async ({run, submitted, published}): Promise<PerceptionTiming | undefined> => {
        const report = await submitted.readTimings();
        const gpuTimeMilliseconds = report?.gpuTimeMilliseconds;
        if (
          !published ||
          !report ||
          gpuTimeMilliseconds === undefined ||
          !Number.isFinite(gpuTimeMilliseconds) ||
          gpuTimeMilliseconds <= 0
        ) {
          return undefined;
        }
        const reportedDurations = new Map<string, number | undefined>(
          report.nodes
            .filter(node => node.condition?.outcome !== 'skipped')
            .map(node => [node.id, node.gpuTimeMilliseconds])
        );
        for (const node of submitted.encoding.stats.nodes) {
          if (node.condition?.outcome === 'skipped') continue;
          const duration = reportedDurations.get(node.id);
          if (duration === undefined || !Number.isFinite(duration) || duration < 0) {
            return undefined;
          }
        }
        return Object.freeze({
          stageId: run.stageId,
          submittedFrameId: run.submittedFrameId,
          clockEpoch,
          resolutionIndex: run.resolutionIndex,
          gpuTimeMilliseconds,
          source: 'gpu'
        });
      })
    );
    const diagnostics = timingOutcomes.then(outcomes => {
      const timings: PerceptionTiming[] = [];
      const timingErrors = new Map<string, unknown>();
      for (const [index, outcome] of outcomes.entries()) {
        if (outcome.status === 'rejected') {
          timingErrors.set(stages[index].run.stageId, outcome.reason);
        } else if (outcome.value) {
          timings.push(outcome.value);
        }
      }
      if (readingTimestamps) {
        if (clockEpoch === this.clockEpoch) this.timings = Object.freeze(timings);
        this.readingTimestamps = false;
      }
      return {timings, timingErrors};
    });
    return {
      queueCompletion: queueOutcome,
      completion: Promise.all([queueOutcome, diagnostics]).then(([queueStatus, timingStatus]) => ({
        ...queueStatus,
        ...timingStatus
      }))
    };
  }
}
