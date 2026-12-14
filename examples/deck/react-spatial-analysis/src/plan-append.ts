// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  parsePipelinePlan,
  PipelinePlan,
  PipelinePlanStage
} from '@luma-contributors/react/planner';

export type PlanState = {plan: PipelinePlan; error?: string};

export function appendPipelineStage(
  state: PlanState,
  stage: PipelinePlanStage,
  parse: typeof parsePipelinePlan
): PlanState {
  try {
    return {plan: parse({...state.plan, stages: [...state.plan.stages, stage]})};
  } catch (problem) {
    return {
      plan: state.plan,
      error: problem instanceof Error ? problem.message : String(problem)
    };
  }
}
