// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '../kernels/gpu-contributor-utils';
import type {
  PerceptionResolution,
  PerceptionSchedulerProps,
  PerceptionStage,
  PerceptionStageDependency
} from './perception-scheduler-types';

// Keep dependency walks, timing storage, and stage selection bounded per display frame.
export const PERCEPTION_SCHEDULER_MAXIMUM_STAGES = 64;
export const PERCEPTION_SCHEDULER_MAXIMUM_RESOLUTIONS = 8;

// Fixed admission units keep sums exact and independent of floating-point subtraction order.
export const NANOSECONDS_PER_MILLISECOND = 1_000_000;
export const MICROSECONDS_PER_MILLISECOND = 1000;
const MICROSECONDS_PER_SECOND = 1_000_000;
export const MAXIMUM_GPU_TIME_MILLISECONDS = Math.floor(
  Number.MAX_SAFE_INTEGER / NANOSECONDS_PER_MILLISECOND
);

type ConfiguredStage = PerceptionStage & {
  readonly dependencies: readonly PerceptionStageDependency[];
  readonly periodMicroseconds?: bigint;
};

export type PerceptionSchedulerConfiguration = Readonly<{
  id: string;
  gpuTimeBudgetMilliseconds: number;
  stages: ReadonlyMap<string, ConfiguredStage>;
  dependencyOrder: readonly string[];
  fallbacksByPrimary: ReadonlyMap<string, string>;
}>;

export function getPerceptionSchedulerConfiguration(
  props: PerceptionSchedulerProps
): PerceptionSchedulerConfiguration {
  const id = props.id ?? 'perception-scheduler';
  const {gpuTimeBudgetMilliseconds, stages: declaredStages} = props;
  validateRequirement(
    id,
    Number.isFinite(gpuTimeBudgetMilliseconds) &&
      gpuTimeBudgetMilliseconds >= 0 &&
      gpuTimeBudgetMilliseconds <= MAXIMUM_GPU_TIME_MILLISECONDS,
    `gpuTimeBudgetMilliseconds must be finite and non-negative, at most ${MAXIMUM_GPU_TIME_MILLISECONDS}`
  );
  validateRequirement(
    id,
    Array.isArray(declaredStages),
    `stages must be an array of 1 to ${PERCEPTION_SCHEDULER_MAXIMUM_STAGES} stages`
  );
  validateCapacity(
    id,
    'stages.length',
    declaredStages.length,
    1,
    PERCEPTION_SCHEDULER_MAXIMUM_STAGES
  );

  const stages = new Map<string, ConfiguredStage>();
  const outputSlots = new Set<string>();
  for (const [stageIndex, stage] of declaredStages.entries()) {
    const path = `stages[${stageIndex}]`;
    validateRequirement(
      id,
      stage !== null && typeof stage === 'object',
      `${path} must describe a stage`
    );
    const {
      id: stageId,
      outputSlot,
      targetRate,
      sourceFrameDependency,
      fallbackFor,
      resolutions: declaredResolutions,
      dependencies = []
    } = stage;
    validateRequirement(
      id,
      typeof stageId === 'string' && stageId.trim().length > 0 && !stages.has(stageId),
      `${path}.id must be a unique non-empty stage ID`
    );
    validateRequirement(
      id,
      typeof outputSlot === 'string' &&
        outputSlot.trim().length > 0 &&
        !outputSlots.has(outputSlot),
      `${path}.outputSlot must be a unique non-empty output slot`
    );
    validateRequirement(
      id,
      targetRate === 'every-frame' ||
        targetRate === 'on-demand' ||
        (typeof targetRate === 'number' &&
          targetRate > 0 &&
          Number.isFinite(targetRate) &&
          Number.isFinite(MICROSECONDS_PER_SECOND / targetRate)),
      `${path}.targetRate must be 'every-frame', 'on-demand', or positive finite Hertz with a finite microsecond period`
    );
    validateRequirement(
      id,
      Array.isArray(declaredResolutions),
      `${path}.resolutions must be an array of 1 to ${PERCEPTION_SCHEDULER_MAXIMUM_RESOLUTIONS} resolutions`
    );
    validateCapacity(
      id,
      `${path}.resolutions.length`,
      declaredResolutions.length,
      1,
      PERCEPTION_SCHEDULER_MAXIMUM_RESOLUTIONS
    );
    const resolutions: PerceptionResolution[] = [];
    for (const [resolutionIndex, resolution] of declaredResolutions.entries()) {
      const {width, height, estimatedGPUTimeMilliseconds} = resolution;
      const resolutionPath = `${path}.resolutions[${resolutionIndex}]`;
      validateCapacity(id, `${resolutionPath}.width`, width, 1, Number.MAX_SAFE_INTEGER);
      validateCapacity(id, `${resolutionPath}.height`, height, 1, Number.MAX_SAFE_INTEGER);
      validateRequirement(
        id,
        Number.isFinite(estimatedGPUTimeMilliseconds) &&
          estimatedGPUTimeMilliseconds > 0 &&
          estimatedGPUTimeMilliseconds <= MAXIMUM_GPU_TIME_MILLISECONDS,
        `${resolutionPath}.estimatedGPUTimeMilliseconds must be positive and finite, at most ${MAXIMUM_GPU_TIME_MILLISECONDS}`
      );
      const previous = resolutions[resolutionIndex - 1];
      validateRequirement(
        id,
        !previous ||
          (width >= previous.width &&
            height >= previous.height &&
            (width > previous.width || height > previous.height)),
        `${path}.resolutions must increase in size without decreasing either dimension`
      );
      resolutions.push(Object.freeze({width, height, estimatedGPUTimeMilliseconds}));
    }

    validateRequirement(id, Array.isArray(dependencies), `${path}.dependencies must be an array`);
    validateCapacity(
      id,
      `${path}.dependencies.length`,
      dependencies.length,
      0,
      declaredStages.length - 1
    );
    const dependencyIds = new Set<string>();
    const capturedDependencies = dependencies.map(
      ({stageId: dependencyId, freshness}: PerceptionStageDependency, index: number) => {
        const dependencyPath = `${path}.dependencies[${index}]`;
        validateRequirement(
          id,
          typeof dependencyId === 'string' &&
            dependencyId.trim().length > 0 &&
            dependencyId !== stageId &&
            !dependencyIds.has(dependencyId),
          `${dependencyPath}.stageId must name a unique other stage`
        );
        validateRequirement(
          id,
          freshness === undefined || freshness === 'cached' || freshness === 'current-frame',
          `${dependencyPath}.freshness must be 'cached' or 'current-frame'`
        );
        dependencyIds.add(dependencyId);
        return {stageId: dependencyId, freshness};
      }
    );
    validateRequirement(
      id,
      sourceFrameDependency === undefined || dependencyIds.has(sourceFrameDependency),
      `${path}.sourceFrameDependency must name a declared dependency`
    );

    stages.set(stageId, {
      id: stageId,
      outputSlot,
      targetRate,
      periodMicroseconds:
        typeof targetRate === 'number'
          ? BigInt(Math.ceil(MICROSECONDS_PER_SECOND / targetRate))
          : undefined,
      sourceFrameDependency,
      fallbackFor,
      dependencies: capturedDependencies,
      resolutions
    });
    outputSlots.add(outputSlot);
  }

  const fallbacksByPrimary = new Map<string, string>();
  for (const stage of stages.values()) {
    const primary = stage.fallbackFor;
    if (primary === undefined) continue;
    validateRequirement(
      id,
      stage.dependencies.some(
        dependency => dependency.stageId === primary && dependency.freshness !== 'current-frame'
      ) &&
        stages.has(primary) &&
        stages.get(primary)?.fallbackFor === undefined &&
        !fallbacksByPrimary.has(primary),
      `stage "${stage.id}" fallbackFor must name a cached dependency with no other fallback`
    );
    validateRequirement(
      id,
      ![...stages.values()].some(candidate =>
        candidate.dependencies.some(dependency => dependency.stageId === stage.id)
      ),
      `stage "${stage.id}" fallbackFor is supported on stages without dependents`
    );
    fallbacksByPrimary.set(primary, stage.id);
  }

  const dependencyOrder: string[] = [];
  const visiting = new Set<string>();
  const visited = new Set<string>();
  function visit(stageId: string): void {
    if (visited.has(stageId)) return;
    const stage = stages.get(stageId);
    validateRequirement(
      id,
      stage !== undefined,
      `stages.dependencies must name declared stages (missing "${stageId}")`
    );
    validateRequirement(
      id,
      !visiting.has(stageId),
      `stages.dependencies must be acyclic (cycle at "${stageId}")`
    );
    visiting.add(stageId);
    for (const dependency of stage.dependencies) visit(dependency.stageId);
    visiting.delete(stageId);
    visited.add(stageId);
    dependencyOrder.push(stageId);
  }

  for (const stageId of stages.keys()) visit(stageId);
  return {id, gpuTimeBudgetMilliseconds, stages, dependencyOrder, fallbacksByPrimary};
}
