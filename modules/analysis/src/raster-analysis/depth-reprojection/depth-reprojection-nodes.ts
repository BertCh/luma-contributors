// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCompaction} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraph, type GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createWGSLActiveCountDispatch,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DEPTH_REPROJECTION_OWNERS_WGSL,
  DEPTH_REPROJECTION_STAMP_WGSL,
  EDGE_WORDS,
  EDGE_WORKGROUP_SIZE,
  PROJECTED_WORDS,
  RESOLVED_WORDS,
  getDepthReprojectionClearWGSL,
  getDepthReprojectionEdgesWGSL,
  getDepthReprojectionProjectWGSL,
  getDepthReprojectionPublishWGSL,
  getDepthReprojectionResolveWGSL
} from './depth-reprojection-kernels';
import type {DepthReprojectionPlan} from './gpu-depth-reprojection';

const OPERATION = 'GPUDepthReprojection';
const MAXIMUM_STORAGE_BINDINGS = 8;

export function createDepthReprojectionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: DepthReprojectionPlan
): readonly GPUCommandNode<Parameters>[] {
  const {id, grid, outputGrid, fillRadius, input, freshDepth, output} = plan;
  validateRequirement(id, graph.device.type === 'webgpu', 'graph.device must support WebGPU');
  const requiredBindings = Math.max(
    7 + Number(Boolean(input.validity)),
    6 +
      Number(Boolean(plan.previousToCurrentValidity)) +
      Number(Boolean(output.status?.approximation)),
    6 + Number(Boolean(freshDepth)) + Number(Boolean(freshDepth?.validity)),
    7 + Number(Boolean(plan.previousAge))
  );
  validateRequirement(
    id,
    graph.device.limits.maxStorageBuffersPerShaderStage >= requiredBindings,
    `graph.device maxStorageBuffersPerShaderStage must be at least ${requiredBindings} (up to ${MAXIMUM_STORAGE_BINDINGS})`
  );
  validateGraphChunkBindingRanges(graph, id, {...plan.namedInputs, ...plan.namedOutputs});
  const scratchWords = {
    camera: 1,
    projected: PROJECTED_WORDS * grid.pixelCount,
    nearest: outputGrid.pixelCount,
    owner: outputGrid.pixelCount,
    rightEdges: EDGE_WORDS * grid.pixelCount,
    downEdges: EDGE_WORDS * grid.pixelCount,
    edgeAddresses: grid.pixelCount,
    compactedEdges: grid.pixelCount,
    edgeCount: 1,
    resolved: RESOLVED_WORDS * outputGrid.pixelCount
  };
  for (const [name, words] of Object.entries(scratchWords)) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      `${name} scratch`,
      words * Uint32Array.BYTES_PER_ELEMENT,
      'reduce grid or outputGrid pixel count'
    );
  }
  const allocate = (name: keyof typeof scratchWords) =>
    createContributorTransientView(graph, `${id}-internal-${name}`, 'uint32', scratchWords[name]);
  const projected = allocate('projected');
  const camera = allocate('camera');
  const nearest = allocate('nearest');
  const owner = allocate('owner');
  const rightEdges = allocate('rightEdges');
  const downEdges = allocate('downEdges');
  const edgeAddresses = allocate('edgeAddresses');
  const compactedEdges = allocate('compactedEdges');
  const edgeCount = allocate('edgeCount');
  const resolved = allocate('resolved');
  const approximation = output.status?.approximation;
  const outputDimensions = {OUTPUT_WIDTH: outputGrid.width, OUTPUT_HEIGHT: outputGrid.height};
  const dimensions = {WIDTH: grid.width, HEIGHT: grid.height, ...outputDimensions};
  const cameraInputs = [
    getWGSLKernelBinding('parameters', plan.parameters),
    getWGSLKernelBinding('previousToCurrent', plan.previousToCurrent)
  ];
  const cameraState = getWGSLKernelBinding('cameraState', camera);
  const frameGap = getWGSLKernelBinding('frameGap', plan.frameGap);
  const sourceUsable = input.validity ? [getWGSLKernelBinding('sourceUsable', input.validity)] : [];
  const edgesDispatch = createWGSLActiveCountDispatch(graph, {
    id: `${id}-internal-edge-dispatch`,
    operation: OPERATION,
    count: edgeCount,
    maximumItemCount: grid.pixelCount,
    workgroupSize: EDGE_WORKGROUP_SIZE,
    invocationsPerItem: EDGE_WORKGROUP_SIZE
  });

  return [
    createWGSLKernelNode(graph, {
      id: `${id}-clear`,
      operation: OPERATION,
      invocationCount: outputGrid.pixelCount,
      bindings: [
        getWGSLKernelBinding('nearestDepth', nearest, 'read_write'),
        getWGSLKernelBinding('owner', owner, 'read_write'),
        getWGSLKernelBinding('cameraState', camera, 'read_write'),
        ...cameraInputs,
        frameGap,
        ...(plan.previousToCurrentValidity
          ? [getWGSLKernelBinding('poseUsable', plan.previousToCurrentValidity)]
          : []),
        ...(approximation
          ? [getWGSLKernelBinding('approximation', approximation, 'read_write')]
          : [])
      ],
      ...getDepthReprojectionClearWGSL(
        Boolean(approximation),
        Boolean(plan.previousToCurrentValidity)
      )
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-project`,
      operation: OPERATION,
      invocationCount: grid.pixelCount,
      constants: {WIDTH: grid.width, ...outputDimensions},
      bindings: [
        getWGSLKernelBinding('previousDepth', input.values),
        ...cameraInputs,
        cameraState,
        getWGSLKernelBinding('projected', projected, 'read_write'),
        getWGSLKernelBinding('nearestDepth', nearest, 'atomic'),
        ...sourceUsable
      ],
      ...getDepthReprojectionProjectWGSL(Boolean(input.validity))
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-owners`,
      operation: OPERATION,
      invocationCount: grid.pixelCount,
      bindings: [
        getWGSLKernelBinding('projected', projected),
        getWGSLKernelBinding('nearestDepth', nearest),
        getWGSLKernelBinding('owner', owner, 'atomic')
      ],
      ...DEPTH_REPROJECTION_OWNERS_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-edges`,
      operation: OPERATION,
      invocationCount: grid.pixelCount,
      constants: dimensions,
      bindings: [
        ...cameraInputs,
        cameraState,
        getWGSLKernelBinding('previousDepth', input.values),
        getWGSLKernelBinding('rightEdges', rightEdges, 'read_write'),
        getWGSLKernelBinding('downEdges', downEdges, 'read_write'),
        getWGSLKernelBinding('edgeAddresses', edgeAddresses, 'read_write'),
        ...sourceUsable
      ],
      ...getDepthReprojectionEdgesWGSL(Boolean(input.validity))
    }),
    ...new GPUCompaction({
      id: `${id}-internal-edge-compaction`,
      // Source index plus one carries the payload and acts as the nonzero selection flag.
      input: edgeAddresses,
      flags: edgeAddresses,
      output: compactedEdges,
      count: edgeCount
    }).getCommandNodes(graph),
    edgesDispatch.updateNode,
    createWGSLKernelNode(graph, {
      id: `${id}-stamp-edges`,
      operation: OPERATION,
      invocationCount: grid.pixelCount * EDGE_WORKGROUP_SIZE,
      workgroupSize: EDGE_WORKGROUP_SIZE,
      constants: outputDimensions,
      condition: edgesDispatch.condition,
      extraResources: [{buffer: edgesDispatch.condition.buffer, usage: 'indirect'}],
      bindings: [
        getWGSLKernelBinding('edgeCount', edgeCount),
        getWGSLKernelBinding('compactedEdges', compactedEdges),
        getWGSLKernelBinding('rightEdges', rightEdges),
        getWGSLKernelBinding('downEdges', downEdges),
        getWGSLKernelBinding('owner', owner, 'atomic')
      ],
      ...DEPTH_REPROJECTION_STAMP_WGSL
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-resolve`,
      operation: OPERATION,
      invocationCount: outputGrid.pixelCount,
      constants: fillRadius
        ? {...dimensions, FILL_RADIUS: fillRadius}
        : {WIDTH: grid.width, HEIGHT: grid.height, OUTPUT_WIDTH: outputGrid.width},
      bindings: [
        getWGSLKernelBinding('nearestDepth', nearest),
        getWGSLKernelBinding('owner', owner),
        ...cameraInputs,
        cameraState,
        getWGSLKernelBinding('resolved', resolved, 'read_write'),
        frameGap,
        ...(plan.previousAge ? [getWGSLKernelBinding('previousAge', plan.previousAge)] : [])
      ],
      ...getDepthReprojectionResolveWGSL(Boolean(plan.previousAge), fillRadius > 0)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      invocationCount: outputGrid.pixelCount,
      bindings: [
        getWGSLKernelBinding('resolved', resolved),
        getWGSLKernelBinding('depthOut', output.depth, 'read_write'),
        getWGSLKernelBinding('validityOut', output.validity, 'read_write'),
        getWGSLKernelBinding('ageOut', output.age, 'read_write'),
        getWGSLKernelBinding('pixelStatusOut', output.pixelStatus, 'read_write'),
        getWGSLKernelBinding('fractionOut', output.propagatedFraction, 'read_write'),
        ...(freshDepth ? [getWGSLKernelBinding('freshDepth', freshDepth.values)] : []),
        ...(freshDepth?.validity ? [getWGSLKernelBinding('freshUsable', freshDepth.validity)] : [])
      ],
      ...getDepthReprojectionPublishWGSL(Boolean(freshDepth), Boolean(freshDepth?.validity))
    })
  ];
}
