// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getSegmentSumDispatchShape,
  SEGMENT_WORKGROUP_SIZE
} from '../../analysis-core/kernels/sorted-segment-sums';

export const ACCESSIBILITY_INVERSE_OPERATION = 'GPUAccessibilityInverse';
export const ACCESSIBILITY_DISPATCH_SLOT = {
  observations: 0,
  sum: 1,
  gradient: 2,
  control: 3
} as const;

const DISPATCH_WORD_COUNT = 3;

export function getAccessibilityDispatchPlan(
  observationCount: number,
  segmentCount: number,
  coordinateCount: number,
  maximumIterations: number
) {
  const groupCounts = [
    Math.ceil(observationCount / getAutomaticWGSLKernelWorkgroupSize(observationCount)),
    getSegmentSumDispatchShape(segmentCount)[0] / SEGMENT_WORKGROUP_SIZE,
    Math.ceil(coordinateCount / getAutomaticWGSLKernelWorkgroupSize(coordinateCount)),
    1
  ];
  const roundWordCount = groupCounts.length * DISPATCH_WORD_COUNT;
  // Include a successor for the last evaluation so its shader matches every earlier round.
  const evenRoundCount = Math.ceil((maximumIterations + 2) / 2);
  const oddRoundCount = Math.floor((maximumIterations + 2) / 2);
  return {groupCounts, roundWordCount, evenRoundCount, oddRoundCount};
}

export function preflightAccessibilityDispatch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  plan: ReturnType<typeof getAccessibilityDispatchPlan>,
  coordinateCount: number,
  observationCount: number,
  segmentCount: number
): void {
  const {device} = graph;
  for (const [name, wordCount] of [
    ['observation and facility contribution scratch', segmentCount * observationCount],
    ['iteration gate', plan.evenRoundCount * plan.roundWordCount],
    ['prediction Jacobian scratch', coordinateCount * observationCount],
    ['prediction Gram matrix scratch', coordinateCount ** 2],
    ['reduction segment offsets', segmentCount + 1]
  ] as const) {
    const byteLength = wordCount * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      byteLength,
      'reduce positions.length, initialFacilities.length or maximumIterations'
    );
    validateMaximumCount(id, `${name} byteLength`, byteLength, device.limits.maxBufferSize);
  }
  validateMaximumCount(
    id,
    'storage bindings per kernel',
    8,
    device.limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(
    id,
    'reduction workgroup size X',
    SEGMENT_WORKGROUP_SIZE,
    device.limits.maxComputeWorkgroupSizeX
  );
  validateMaximumCount(
    id,
    'reduction workgroup invocations',
    SEGMENT_WORKGROUP_SIZE,
    device.limits.maxComputeInvocationsPerWorkgroup
  );
  validateMaximumCount(
    id,
    'reduction workgroup storage bytes',
    SEGMENT_WORKGROUP_SIZE * Float32Array.BYTES_PER_ELEMENT,
    device.limits.maxComputeWorkgroupStorageSize
  );
  validateMaximumCount(
    id,
    'indirect workgroups per dimension',
    Math.max(...plan.groupCounts),
    device.limits.maxComputeWorkgroupsPerDimension
  );
  validateMaximumCount(
    id,
    'diagnostic workgroups per dimension',
    coordinateCount ** 2,
    device.limits.maxComputeWorkgroupsPerDimension
  );
}

export function createAccessibilityDispatch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {
    groupCounts,
    roundWordCount,
    evenRoundCount,
    oddRoundCount
  }: ReturnType<typeof getAccessibilityDispatchPlan>
) {
  const evenDispatch = createTransientView(
    graph,
    `${id}-even-dispatch`,
    'uint32',
    evenRoundCount * roundWordCount,
    Buffer.STORAGE | Buffer.INDIRECT
  );
  const oddDispatch = createTransientView(
    graph,
    `${id}-odd-dispatch`,
    'uint32',
    oddRoundCount * roundWordCount,
    Buffer.STORAGE | Buffer.INDIRECT
  );
  const declarations = /* wgsl */ `
const DISPATCH_WORD_COUNT: u32 = ${DISPATCH_WORD_COUNT}u;
const ROUND_WORD_COUNT: u32 = ${roundWordCount}u;
const GROUP_COUNTS = array<u32, ${groupCounts.length}>(${groupCounts.map(count => `${count}u`).join(', ')});
`;
  const initialize = createWGSLKernelNode(graph, {
    id: `${id}-initialize-dispatch`,
    operation: ACCESSIBILITY_INVERSE_OPERATION,
    invocationCount: evenRoundCount * groupCounts.length,
    bindings: [
      getWGSLKernelBinding('evenDispatch', evenDispatch, 'read_write'),
      getWGSLKernelBinding('oddDispatch', oddDispatch, 'read_write')
    ],
    declarations,
    body: `let word = index * DISPATCH_WORD_COUNT;
  var groups = 0u;
  if (index < ${groupCounts.length}u) { groups = GROUP_COUNTS[index]; }
  evenDispatch[evenDispatchOffset + word] = groups;
  evenDispatch[evenDispatchOffset + word + 1u] = 1u;
  evenDispatch[evenDispatchOffset + word + 2u] = 1u;
  if (index < ${oddRoundCount * groupCounts.length}u) {
    oddDispatch[oddDispatchOffset + word] = 0u;
    oddDispatch[oddDispatchOffset + word + 1u] = 1u;
    oddDispatch[oddDispatchOffset + word + 2u] = 1u;
  }`
  });

  function getRoundView(round: number) {
    return round % 2 === 0 ? evenDispatch : oddDispatch;
  }
  function getGate(round: number, slot: number) {
    const view = getRoundView(round);
    return {
      condition: {
        id: `${id}-dispatch-${round}-${slot}`,
        source: 'gpu' as const,
        mode: 'indirect' as const,
        buffer: view.buffer,
        byteOffset:
          (Math.floor(round / 2) * roundWordCount + slot * DISPATCH_WORD_COUNT) *
          Uint32Array.BYTES_PER_ELEMENT
      },
      extraResources: [{buffer: view, usage: 'indirect' as const}]
    };
  }
  return {
    initialize,
    getGate,
    getNextBinding: (round: number) =>
      getWGSLKernelBinding('nextDispatch', getRoundView(round + 1), 'read_write'),
    armSuccessorWGSL: groupCounts
      .map(
        (count, slot) =>
          `nextDispatch[nextDispatchOffset + nextRoundWord + ${slot * DISPATCH_WORD_COUNT}u] = ${count}u;`
      )
      .join('\n    '),
    roundWordCount
  };
}

/** The accessibility stop kernel supplies both Adam dispatches after checking loss and budget. */
export function gateAccessibilityAdamNodes<Parameters>(
  nodes: readonly GPUCommandNode<Parameters>[],
  dispatch: ReturnType<typeof createAccessibilityDispatch<Parameters>>,
  round: number
): GPUCommandNode<Parameters>[] {
  return nodes.map((node, index) => {
    validateRequirement(node.id, node.type === 'compute', 'Adam dispatch must be a compute node');
    const slot =
      index === 0 ? ACCESSIBILITY_DISPATCH_SLOT.control : ACCESSIBILITY_DISPATCH_SLOT.gradient;
    const {condition, extraResources} = dispatch.getGate(round + 1, slot);
    return {
      ...node,
      condition,
      resources: [
        ...(node.resources ?? []).filter(resource => resource.usage !== 'indirect'),
        ...extraResources
      ]
    };
  });
}
