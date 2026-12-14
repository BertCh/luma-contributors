// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUFacilityScenarioCandidateOutput} from './gpu-facility-scenario-evaluation';

const bind = getWGSLKernelBinding;

export type FacilityScenarioCandidateGeneration = {
  readonly mask?: GraphDataView<'uint32'>;
  readonly eligibilityComplete?: GraphDataView<'uint32'>;
  readonly output: GPUFacilityScenarioCandidateOutput;
};

/** One invocation per capacity row, with no shared writes except the scalars owned by row zero. */
export function buildFacilityScenarioCandidateNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  decisionCount: number,
  facilityCount: number,
  selectCount: number,
  generation: FacilityScenarioCandidateGeneration
): GPUCommandNode<Parameters> {
  const {mask, eligibilityComplete, output} = generation;
  const {ids, selectedFacilities, status} = output;
  return createWGSLKernelNode(graph, {
    id: `${id}-internal-generate-candidates`,
    operation: 'GPUFacilityScenarioEvaluation',
    variant: 'generate-facility-candidates',
    invocationCount: decisionCount,
    constants: {
      FACILITY_COUNT: facilityCount,
      SELECT_COUNT: selectCount,
      DECISION_CAPACITY: decisionCount
    },
    bindings: [
      ...(mask ? [bind('mask', mask)] : []),
      ...(eligibilityComplete ? [bind('eligibilityComplete', eligibilityComplete)] : []),
      bind('candidateIds', ids, 'read_write'),
      bind('selectedFacilities', selectedFacilities, 'read_write'),
      bind('count', status.count, 'read_write'),
      bind('requiredCount', status.requiredCount, 'read_write'),
      bind('overflow', status.overflow, 'read_write'),
      bind('complete', status.complete, 'read_write')
    ],
    declarations: /* wgsl */ `
override FACILITY_COUNT: u32;
override SELECT_COUNT: u32;
override DECISION_CAPACITY: u32;
const MISSING_ROW: u32 = 0xffffffffu;

// With at most 32 facilities and eight selections, even the maximum product
// before division is 8 * choose(32, 8) = 84,146,400, within uint32.
fn getCombinationCount(facilityCount: u32, selectCount: u32) -> u32 {
  if (facilityCount < selectCount) { return 0u; }
  var combinations = 1u;
  for (var pickedCount = 1u; pickedCount <= selectCount; pickedCount++) {
    combinations = combinations * (facilityCount - pickedCount + 1u) / pickedCount;
  }
  return combinations;
}`,
    body: /* wgsl */ `
  ${
    mask
      ? `var eligibleMask = 0u;
  for (var facilityRow = 0u; facilityRow < FACILITY_COUNT; facilityRow++) {
    if (mask[maskOffset + facilityRow] != 0u) {
      eligibleMask |= 1u << facilityRow;
    }
  }`
      : 'let eligibleMask = 0xffffffffu >> (32u - FACILITY_COUNT);'
  }
  let eligibleCount = countOneBits(eligibleMask);
  let required = getCombinationCount(eligibleCount, SELECT_COUNT);
  let retained = min(required, DECISION_CAPACITY);
  if (index == 0u) {
    let dropped = required > DECISION_CAPACITY;
    let certified = ${eligibilityComplete ? 'eligibilityComplete[eligibilityCompleteOffset] == 1u' : 'true'};
    count[countOffset] = retained;
    requiredCount[requiredCountOffset] = required;
    overflow[overflowOffset] = select(0u, 1u, dropped);
    complete[completeOffset] = select(0u, 1u, !dropped && certified);
  }

  let rowOffset = selectedFacilitiesOffset + index * SELECT_COUNT;
  if (index >= retained) {
    candidateIds[candidateIdsOffset + index] = MISSING_ROW;
    for (var slot = 0u; slot < SELECT_COUNT; slot++) {
      selectedFacilities[rowOffset + slot] = MISSING_ROW;
    }
    return;
  }

  // Skip the lexicographic block for each possible next facility using its suffix count.
  var rank = index;
  var remainingMask = eligibleMask;
  var slot = 0u;
  var identity = 0u;
  for (var eligibleRow = 0u; eligibleRow < eligibleCount && slot < SELECT_COUNT; eligibleRow++) {
    let facilityRow = firstTrailingBit(remainingMask);
    remainingMask &= remainingMask - 1u;
    let suffixCount = getCombinationCount(eligibleCount - eligibleRow - 1u, SELECT_COUNT - slot - 1u);
    if (rank < suffixCount) {
      selectedFacilities[rowOffset + slot] = facilityRow;
      identity |= 1u << facilityRow;
      slot++;
    } else {
      rank -= suffixCount;
    }
  }
  candidateIds[candidateIdsOffset + index] = identity;`
  });
}
