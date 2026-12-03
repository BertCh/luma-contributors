// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {
  createGatedLoopNodes,
  createIterationFinalizeNode,
  createIterationGateNode,
  createIterationGateSlotTable,
  createIterationGroupGateNode,
  createIterationResetNode,
  createIterationState,
  getIterationCondition,
  ITERATION_GATE_INTERVAL,
  ITERATION_GATE_MAXIMUM_GROUP_SIZE,
  ITERATION_GATE_WORKGROUP_SIZE,
  MAXIMUM_GATED_ITERATIONS,
  validateIterationBudget
} from './iteration-gate-nodes';
export type {GatedRound, IterationGateSlotTable, IterationState} from './iteration-gate-nodes';
