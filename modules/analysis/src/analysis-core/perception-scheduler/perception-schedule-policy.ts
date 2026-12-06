// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  MAXIMUM_GPU_TIME_MILLISECONDS,
  NANOSECONDS_PER_MILLISECOND,
  type PerceptionSchedulerConfiguration
} from './perception-scheduler-parameters';
import type {
  PerceptionCachedOutput,
  PerceptionFrame,
  PerceptionStageStatus,
  PerceptionTiming
} from './perception-scheduler-types';

export type PerceptionTimingHistory = ReadonlyMap<string, ReadonlyMap<number, PerceptionTiming>>;
type ResolutionCosts = {costs: readonly number[]; preferred: number; cheapest: number};
type ScheduledResolution = {resolutionIndex: number; costNanoseconds: number};

type PerceptionPolicyState = Readonly<{
  outputs: ReadonlyMap<string, PerceptionCachedOutput>;
  requests: ReadonlySet<string>;
  timings: PerceptionTimingHistory;
}>;

export function planPerceptionFrame(
  configuration: PerceptionSchedulerConfiguration,
  state: PerceptionPolicyState,
  frame: PerceptionFrame,
  timestampMicroseconds: bigint,
  clockEpoch: number
) {
  const {stages, gpuTimeBudgetMilliseconds} = configuration;
  const requests = new Set(state.requests);
  for (const stageId of frame.requestedStageIds ?? []) {
    if (stages.has(stageId)) requests.add(stageId);
  }
  const timings = updatePerceptionTimingHistory(configuration, state.timings, frame, clockEpoch);
  const activeStageCount = [...stages.values()].filter(
    stage => stage.targetRate !== 'on-demand' || requests.has(stage.id)
  ).length;
  const motionMagnitude = frame.motionMagnitude ?? 0;
  const motionUrgency = motionMagnitude > 0 ? Math.min(1, motionMagnitude) : 0;
  const urgency = frame.interacting ? 1 : motionUrgency;
  const budgetNanoseconds = Math.round(gpuTimeBudgetMilliseconds * NANOSECONDS_PER_MILLISECOND);
  // Favor smaller inputs when the view changes quickly. Admission controls achieved throughput.
  const stageShare = budgetNanoseconds / (Math.max(1, activeStageCount) * (1 + urgency));
  const resolutionCosts = new Map<string, ResolutionCosts>();
  const ratesHz = new Map<string, number>();
  const status = new Map<string, PerceptionStageStatus>();
  const due: {stageId: string; priority: number; lastFrameId: number}[] = [];
  for (const [stageId, stage] of stages) {
    const previousOutput = state.outputs.get(stageId);
    const costs = stage.resolutions.map((resolution, index) => {
      const milliseconds =
        timings.get(stageId)?.get(index)?.gpuTimeMilliseconds ??
        resolution.estimatedGPUTimeMilliseconds;
      return Math.max(1, Math.round(milliseconds * NANOSECONDS_PER_MILLISECOND));
    });
    const cheapest = costs.reduce((best, cost, index) => (cost < costs[best] ? index : best), 0);
    let preferred = cheapest;
    for (const [index, cost] of costs.entries()) {
      if (cost <= stageShare) preferred = index;
    }
    resolutionCosts.set(stageId, {costs, cheapest, preferred});

    let periodicDue = false;
    if (typeof stage.targetRate === 'number') {
      ratesHz.set(stageId, stage.targetRate);
      periodicDue =
        !previousOutput ||
        timestampMicroseconds - BigInt(previousOutput.submittedTimestampMicroseconds) >=
          stage.periodMicroseconds!;
    }
    const critical = stage.targetRate === 'every-frame';
    const requested = requests.has(stageId);
    const isDue = critical || requested || periodicDue;
    status.set(stageId, isDue ? (frame.queueBusy ? 'queue-busy' : 'budget') : 'not-due');
    if (isDue && !frame.queueBusy) {
      due.push({
        stageId,
        priority: critical ? 0 : requested ? 1 : 2,
        lastFrameId: previousOutput?.submittedFrameId ?? -1
      });
    }
  }

  due.sort((left, right) => left.priority - right.priority || left.lastFrameId - right.lastFrameId);
  return {due, requests, timings, status, ratesHz, budgetNanoseconds, resolutionCosts};
}

/** Admit another set of runnable bundles using the actual outcomes of earlier work this frame. */
export function admitPerceptionStages(
  configuration: PerceptionSchedulerConfiguration,
  policy: ReturnType<typeof planPerceptionFrame>,
  outputs: ReadonlyMap<string, PerceptionCachedOutput>,
  attempted: ReadonlySet<string>,
  frameId: number,
  remainingNanoseconds: number
) {
  const {stages, fallbacksByPrimary} = configuration;
  const {due, resolutionCosts} = policy;
  const scheduled = new Map<string, ScheduledResolution>();
  const unavailable = new Set<string>();
  let remaining = remainingNanoseconds;
  for (const {stageId} of due) {
    if (attempted.has(stageId)) continue;
    const primary = stages.get(stageId)!.fallbackFor;
    if (primary !== undefined) {
      if (scheduled.has(primary)) continue;
      const cachedPrimary = outputs.get(primary);
      if (!cachedPrimary) {
        unavailable.add(stageId);
        continue;
      }
      if (cachedPrimary.submittedFrameId === frameId) continue;
    }
    const required = new Set<string>();
    function collect(stageId: string): boolean {
      if (scheduled.has(stageId) || required.has(stageId)) return true;
      if (attempted.has(stageId)) return false;
      const fallback = fallbacksByPrimary.get(stageId);
      if (fallback !== undefined && outputs.get(fallback)?.submittedFrameId === frameId)
        return false;
      for (const dependency of stages.get(stageId)!.dependencies) {
        const output = outputs.get(dependency.stageId);
        const available =
          output &&
          (dependency.freshness !== 'current-frame' || output.submittedFrameId === frameId);
        if (!available && !collect(dependency.stageId)) return false;
      }
      required.add(stageId);
      return true;
    }
    if (!collect(stageId)) {
      unavailable.add(stageId);
      continue;
    }

    const bundle = new Map<string, ScheduledResolution>();
    let afterBundle = remaining;
    // A due producer can replace its reserved fallback. Commit the replacement
    // only if the whole producer bundle fits after releasing that reservation.
    const replacedFallbacks: string[] = [];
    for (const requiredId of required) {
      const fallback = fallbacksByPrimary.get(requiredId);
      const reservation = fallback === undefined ? undefined : scheduled.get(fallback);
      if (fallback !== undefined && reservation) {
        afterBundle += reservation.costNanoseconds;
        replacedFallbacks.push(fallback);
      }
    }
    for (const requiredId of required) {
      const {costs, cheapest} = resolutionCosts.get(requiredId)!;
      const costNanoseconds = costs[cheapest];
      if (costNanoseconds > afterBundle) {
        afterBundle = -1;
        break;
      }
      afterBundle -= costNanoseconds;
      bundle.set(requiredId, {resolutionIndex: cheapest, costNanoseconds});
    }
    // A partial dependency bundle cannot make this stage runnable.
    if (afterBundle >= 0) {
      remaining = afterBundle;
      for (const fallback of replacedFallbacks) scheduled.delete(fallback);
      for (const [requiredId, selected] of bundle) scheduled.set(requiredId, selected);
    }
  }

  // Spend spare budget on quality only after reserving minimum costs for admitted work.
  for (const [stageId, selected] of scheduled) {
    const {costs, preferred} = resolutionCosts.get(stageId)!;
    for (let index = preferred; index > selected.resolutionIndex; index--) {
      const additionalCost = costs[index] - selected.costNanoseconds;
      if (additionalCost <= remaining) {
        remaining -= additionalCost;
        scheduled.set(stageId, {resolutionIndex: index, costNanoseconds: costs[index]});
        break;
      }
    }
  }
  return {scheduled, unavailable};
}

function updatePerceptionTimingHistory(
  configuration: PerceptionSchedulerConfiguration,
  history: PerceptionTimingHistory,
  frame: PerceptionFrame,
  clockEpoch: number
): PerceptionTimingHistory {
  if (!frame.timings?.length) return history;
  const next = new Map(history);
  for (const timing of frame.timings) {
    const stage = configuration.stages.get(timing.stageId);
    if (
      !Number.isInteger(timing.resolutionIndex) ||
      !stage?.resolutions[timing.resolutionIndex] ||
      !Number.isSafeInteger(timing.submittedFrameId) ||
      (timing.clockEpoch !== undefined && timing.clockEpoch !== clockEpoch) ||
      timing.submittedFrameId < 0 ||
      timing.submittedFrameId >= frame.frameId ||
      !Number.isFinite(timing.gpuTimeMilliseconds) ||
      timing.gpuTimeMilliseconds <= 0 ||
      timing.gpuTimeMilliseconds > MAXIMUM_GPU_TIME_MILLISECONDS
    ) {
      continue;
    }
    const previous = next.get(timing.stageId)?.get(timing.resolutionIndex);
    if (
      previous &&
      (previous.submittedFrameId > timing.submittedFrameId ||
        (previous.submittedFrameId === timing.submittedFrameId &&
          (previous.source === 'gpu' || timing.source !== 'gpu')))
    ) {
      continue;
    }
    const stageTimings = new Map(next.get(timing.stageId));
    stageTimings.set(timing.resolutionIndex, {...timing});
    next.set(timing.stageId, stageTimings);
  }
  return next;
}
