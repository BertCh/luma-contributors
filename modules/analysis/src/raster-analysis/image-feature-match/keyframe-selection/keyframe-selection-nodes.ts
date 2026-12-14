// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {
  getAutomaticWGSLKernelWorkgroupSize,
  type WGSLKernelProps
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {KeyframeSelectionPlan} from './gpu-keyframe-selection';
import {
  COMPARE_KEYFRAME_TRACKS_BODY,
  COMPARE_KEYFRAME_TRACKS_DECLARATIONS,
  getInitializeKeyframesBody,
  INITIALIZE_KEYFRAMES_DECLARATIONS,
  KEYFRAME_BEARING_WORD_COUNT,
  KEYFRAME_STATE_WORD_COUNT,
  PREPARE_KEYFRAME_BEARINGS_BODY,
  PREPARE_KEYFRAME_BEARINGS_DECLARATIONS,
  PUBLISH_KEYFRAME_COMPLETENESS_BODY,
  PUBLISH_KEYFRAME_COMPLETENESS_DECLARATIONS,
  PUBLISH_KEYFRAME_COUNT_BODY,
  PUBLISH_KEYFRAME_COUNT_DECLARATIONS,
  PUBLISH_KEYFRAME_MATCHES_BODY,
  PUBLISH_KEYFRAME_MATCHES_DECLARATIONS,
  PUBLISH_KEYFRAMES_BODY,
  PUBLISH_KEYFRAMES_DECLARATIONS,
  SELECT_KEYFRAME_BODY,
  SELECT_KEYFRAME_DECLARATIONS,
  VALIDATE_KEYFRAME_POSES_BODY,
  VALIDATE_KEYFRAME_POSES_DECLARATIONS
} from './keyframe-selection-kernels';
import {KEYFRAME_POSE_WORD_COUNT} from './keyframe-selection-parameters';

const binding = getWGSLKernelBinding;
const OPERATION = 'GPUKeyframeSelection';
// The published scalar GPUReduction uses 256 lanes and three 32-bit scratch words per lane.
const REDUCTION_WORKGROUP_SIZE = 256;
const REDUCTION_WORKGROUP_BYTES = REDUCTION_WORKGROUP_SIZE * 3 * 4;

export function createKeyframeSelectionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: KeyframeSelectionPlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    frameCount,
    trackCount,
    maximumIterations,
    capacity,
    matches,
    parameters,
    poses: poseView,
    extrinsicDirection,
    positions,
    mask,
    observationComplete,
    output
  } = plan;
  validateRequirement(
    id,
    graph === plan.graph,
    'input and output views must belong to the target graph'
  );
  const bearingCount = maximumIterations * trackCount;
  const bearingWords = bearingCount * KEYFRAME_BEARING_WORD_COUNT;
  const matchCount = matches?.status?.count;
  const matchComplete = matches?.status?.complete;
  const matchOverflow = matches?.status?.overflow;
  const matchCapacity = matches?.frameRows.length ?? 0;
  const {limits} = graph.device;
  const initializerBindings =
    2 + [observationComplete, matchCount, matchComplete, matchOverflow].filter(Boolean).length;
  const maximumBindings = maximumIterations > 0 ? 7 : Math.max(5, initializerBindings);
  validateRequirement(
    id,
    limits.maxStorageBuffersPerShaderStage >= maximumBindings,
    `device.maxStorageBuffersPerShaderStage must be at least ${maximumBindings} for this route`
  );
  const maximumInvocations = Math.max(
    frameCount * KEYFRAME_POSE_WORD_COUNT,
    bearingCount,
    matchCapacity
  );
  const automaticWorkgroupSize = getAutomaticWGSLKernelWorkgroupSize(maximumInvocations);
  const requiredWorkgroupSize =
    maximumIterations > 0 ? REDUCTION_WORKGROUP_SIZE : automaticWorkgroupSize;
  validateRequirement(
    id,
    limits.maxComputeWorkgroupSizeX >= requiredWorkgroupSize,
    `device.maxComputeWorkgroupSizeX must be at least ${requiredWorkgroupSize} for this route`
  );
  validateRequirement(
    id,
    limits.maxComputeInvocationsPerWorkgroup >= requiredWorkgroupSize,
    `device.maxComputeInvocationsPerWorkgroup must be at least ${requiredWorkgroupSize} for this route`
  );
  validateRequirement(
    id,
    maximumIterations === 0 || limits.maxComputeWorkgroupStorageSize >= REDUCTION_WORKGROUP_BYTES,
    `device.maxComputeWorkgroupStorageSize must be at least ${REDUCTION_WORKGROUP_BYTES} bytes for track reductions`
  );
  const maximumDispatchWorkgroups = Math.ceil(maximumInvocations / automaticWorkgroupSize);
  validateRequirement(
    id,
    maximumDispatchWorkgroups <= limits.maxComputeWorkgroupsPerDimension ** 3,
    `device.maxComputeWorkgroupsPerDimension must accommodate ${maximumDispatchWorkgroups} workgroups across three axes`
  );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'input and output storage bindings',
    plan.largestBindingByteLength,
    'use smaller views'
  );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'keyframe scratch storage bindings',
    4 * Math.max(bearingWords, frameCount, KEYFRAME_STATE_WORD_COUNT),
    'reduce trackCount or maximumIterations'
  );

  // Read the original IEEE words for exact threshold checks, including subnormal ratios.
  const parameterWords = graph.createDataView(parameters.buffer, {
    format: 'uint32',
    length: parameters.length,
    byteOffset: parameters.byteOffset
  });
  // Transport the exact IEEE encodings, including signed zero, across the compact gather.
  const poses = graph.createDataView(poseView.buffer, {
    format: 'uint32',
    length: poseView.length,
    byteOffset: poseView.byteOffset
  });
  const retainedPoses = graph.createDataView(output.poses.buffer, {
    format: 'uint32',
    length: output.poses.length,
    byteOffset: output.poses.byteOffset
  });
  const cameraToWorld = Number(extrinsicDirection === 'camera-to-world');
  const nodes: GPUCommandNode<Parameters>[] = [];
  function kernel(
    name: string,
    props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>
  ): void {
    nodes.push(createWGSLKernelNode(graph, {id: `${id}-${name}`, operation: OPERATION, ...props}));
  }
  const transient = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-${name}`, format, length);
  const state = transient('state', 'uint32', KEYFRAME_STATE_WORD_COUNT);
  const frameRanks = transient('frame-ranks', 'uint32', frameCount);
  const poseValidity = transient('pose-validity', 'uint32', frameCount);
  // At most 256 tracks make comparison, both reduction passes, and decision single-workgroup
  // dispatches. Use a second triple for the full bearing grid.
  const dispatch =
    maximumIterations > 0 &&
    createWGSLDispatchGate(graph, {
      id: `${id}-dispatch`,
      operation: OPERATION,
      shapes: [[trackCount], [bearingCount]]
    });
  kernel('initialize', {
    invocationCount: 1,
    bindings: [
      binding('state', state, 'read_write'),
      binding('parameterWords', parameterWords),
      ...(observationComplete ? [binding('observationComplete', observationComplete)] : []),
      ...(matchCount ? [binding('sourceMatchCount', matchCount)] : []),
      ...(matchComplete ? [binding('matchComplete', matchComplete)] : []),
      ...(matchOverflow ? [binding('matchOverflow', matchOverflow)] : []),
      ...(dispatch ? [dispatch.binding] : [])
    ],
    declarations: INITIALIZE_KEYFRAMES_DECLARATIONS,
    body:
      getInitializeKeyframesBody(
        Boolean(observationComplete),
        Boolean(matchCount),
        Boolean(matchComplete),
        Boolean(matchOverflow),
        matchCapacity
      ) + (dispatch ? `${dispatch.armWGSL}\nif (!parametersValid) { ${dispatch.disarmWGSL} }` : '')
  });
  kernel('initialize-frames', {
    invocationCount: frameCount,
    bindings: [
      binding('poses', poses),
      binding('frameRanks', frameRanks, 'read_write'),
      binding('poseValidity', poseValidity, 'read_write')
    ],
    constants: {CAMERA_TO_WORLD: cameraToWorld},
    declarations: VALIDATE_KEYFRAME_POSES_DECLARATIONS,
    body: VALIDATE_KEYFRAME_POSES_BODY
  });

  if (dispatch) {
    const roundDispatch = dispatch.getGate(0);
    const bearings = transient('bearings', 'float32', bearingWords);
    const trackCounts = transient('track-counts', 'uint32', trackCount);
    const trackAngles = transient('track-angles', 'uint32', trackCount);
    const summedCounts = transient('summed-counts', 'uint32', 1);
    const summedAngles = transient('summed-angles', 'uint32', 1);
    kernel('prepare-bearings', {
      invocationCount: bearingCount,
      bindings: [
        binding('state', state),
        binding('poseValidity', poseValidity),
        binding('poses', poses),
        binding('positions', positions),
        binding('mask', mask),
        binding('parameters', parameters),
        binding('bearings', bearings, 'read_write')
      ],
      constants: {
        FRAME_COUNT: frameCount,
        BUDGET: maximumIterations,
        CAMERA_TO_WORLD: cameraToWorld
      },
      declarations: PREPARE_KEYFRAME_BEARINGS_DECLARATIONS,
      body: PREPARE_KEYFRAME_BEARINGS_BODY,
      ...dispatch.getGate(1)
    });
    // Each examined frame may change the reference, so each comparison depends on the last decision.
    for (let frameRow = 0; frameRow < maximumIterations; frameRow++) {
      kernel(`compare-${frameRow}`, {
        invocationCount: trackCount,
        bindings: [
          binding('state', state),
          binding('poses', poses),
          binding('bearings', bearings),
          binding('trackCounts', trackCounts, 'read_write'),
          binding('trackAngles', trackAngles, 'read_write')
        ],
        constants: {BUDGET: maximumIterations, FRAME_ROW: frameRow, CAMERA_TO_WORLD: cameraToWorld},
        declarations: COMPARE_KEYFRAME_TRACKS_DECLARATIONS,
        body: COMPARE_KEYFRAME_TRACKS_BODY,
        ...roundDispatch
      });
      const reductions = [
        ...new GPUReduction({
          id: `${id}-reduce-counts-${frameRow}`,
          input: trackCounts,
          output: summedCounts,
          operation: 'sum'
        }).getCommandNodes(graph),
        ...new GPUReduction({
          id: `${id}-reduce-angles-${frameRow}`,
          input: trackAngles,
          output: summedAngles,
          operation: 'sum'
        }).getCommandNodes(graph)
      ];
      for (const node of reductions) {
        validateRequirement(
          id,
          node.type === 'compute',
          'track reductions must declare compute nodes'
        );
        nodes.push({
          ...node,
          condition: roundDispatch.condition,
          resources: [...(node.resources ?? []), ...roundDispatch.extraResources]
        });
      }
      kernel(`select-${frameRow}`, {
        invocationCount: 1,
        bindings: [
          binding('state', state, 'read_write'),
          binding('frameRanks', frameRanks, 'read_write'),
          binding('summedCounts', summedCounts),
          binding('summedAngles', summedAngles),
          binding('parameterWords', parameterWords),
          binding('poses', poses)
        ],
        constants: {FRAME_ROW: frameRow, CAMERA_TO_WORLD: cameraToWorld},
        declarations: SELECT_KEYFRAME_DECLARATIONS,
        body: SELECT_KEYFRAME_BODY,
        ...roundDispatch
      });
    }
  }
  kernel('publish-keyframes', {
    invocationCount: frameCount * KEYFRAME_POSE_WORD_COUNT,
    bindings: [
      binding('frameRanks', frameRanks),
      binding('poses', poses),
      binding('retainedIds', output.ids, 'read_write'),
      binding('retainedPoses', retainedPoses, 'read_write')
    ],
    constants: {CAPACITY: capacity},
    declarations: PUBLISH_KEYFRAMES_DECLARATIONS,
    body: PUBLISH_KEYFRAMES_BODY
  });
  if (matches) {
    kernel('publish-matches', {
      invocationCount: matches.frameRows.length,
      bindings: [
        binding('state', state),
        binding('frameRanks', frameRanks),
        binding('matchFrameRows', matches.frameRows),
        binding('matchValidity', matches.validity, 'read_write')
      ],
      constants: {FRAME_COUNT: frameCount, CAPACITY: capacity},
      declarations: PUBLISH_KEYFRAME_MATCHES_DECLARATIONS,
      body: PUBLISH_KEYFRAME_MATCHES_BODY
    });
  }
  const {status} = output;
  kernel('publish-count', {
    invocationCount: 1,
    bindings: [
      binding('state', state),
      binding('count', status.count, 'read_write'),
      binding('requiredCount', status.requiredCount, 'read_write'),
      binding('overflow', status.overflow, 'read_write'),
      binding('invalidCount', status.invalidCount, 'read_write')
    ],
    constants: {CAPACITY: capacity},
    declarations: PUBLISH_KEYFRAME_COUNT_DECLARATIONS,
    body: PUBLISH_KEYFRAME_COUNT_BODY
  });
  kernel('publish-completeness', {
    invocationCount: 1,
    bindings: [
      binding('state', state),
      binding('iterationCount', status.iterationCount, 'read_write'),
      binding('iterationLimitReached', status.iterationLimitReached, 'read_write'),
      binding('complete', status.complete, 'read_write'),
      binding('approximation', status.approximation, 'read_write')
    ],
    constants: {FRAME_COUNT: frameCount, BUDGET: maximumIterations, CAPACITY: capacity},
    declarations: PUBLISH_KEYFRAME_COMPLETENESS_DECLARATIONS,
    body: PUBLISH_KEYFRAME_COMPLETENESS_BODY
  });
  return nodes;
}
