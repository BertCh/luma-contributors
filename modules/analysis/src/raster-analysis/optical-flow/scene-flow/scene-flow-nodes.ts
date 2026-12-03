// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandNode
} from '@luma.gl/graph/gpu-core';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {RasterSceneFlowPlan} from './gpu-raster-scene-flow';
import {
  getSceneFlowGatherKernel,
  getSceneFlowLiftKernel,
  getSceneFlowPrepareBody,
  SCENE_FLOW_PREPARE_DECLARATIONS
} from './scene-flow-kernels';

const OPERATION = 'GPURasterSceneFlow';

/** Declares the fixed three-pass graph and its one graph-owned scratch plane. @internal */
export function createRasterSceneFlowNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: RasterSceneFlowPlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    width,
    height,
    pixelCount,
    flow,
    firstDepth,
    secondDepth,
    mask,
    inputComplete,
    parameters,
    output,
    namedViews
  } = plan;
  validateGraphChunkBindingRanges(graph, id, namedViews);
  const scratchBytes = pixelCount * Float32Array.BYTES_PER_ELEMENT;
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'matchedDepth scratch',
    scratchBytes,
    'reduce the shared image dimensions'
  );
  validateMaximumCount(
    id,
    'matchedDepth scratch byteLength',
    scratchBytes,
    graph.device.limits.maxBufferSize,
    'maxBufferSize'
  );
  // Gather binds six base views plus two optional masks. Lift binds seven plus source validity.
  const maximumBindingCount = Math.max(
    6 + Number(mask !== undefined) + Number(secondDepth.validity !== undefined),
    7 + Number(firstDepth.validity !== undefined)
  );
  validateMaximumCount(
    id,
    'kernel storage binding count',
    maximumBindingCount,
    graph.device.limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );

  const matchedDepth = createTransientView(graph, `${id}-matched-depth`, 'float32', pixelCount);
  const calibration = getWGSLKernelBinding('parameters', parameters);
  const flowBindings = [
    getWGSLKernelBinding('horizontal', flow.u),
    getWGSLKernelBinding('vertical', flow.v)
  ];
  const prepare = createWGSLKernelNode(graph, {
    id: `${id}-prepare`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      calibration,
      ...(inputComplete ? [getWGSLKernelBinding('inputComplete', inputComplete)] : []),
      getWGSLKernelBinding('complete', output.status.complete, 'read_write'),
      getWGSLKernelBinding('approximation', output.status.approximation, 'read_write')
    ],
    declarations: SCENE_FLOW_PREPARE_DECLARATIONS,
    body: getSceneFlowPrepareBody(inputComplete !== undefined)
  });
  const gather = createWGSLKernelNode(graph, {
    id: `${id}-gather`,
    operation: OPERATION,
    invocationCount: pixelCount,
    bindings: [
      ...flowBindings,
      calibration,
      getWGSLKernelBinding('secondDepthValues', secondDepth.values),
      ...(secondDepth.validity
        ? [getWGSLKernelBinding('secondDepthValidity', secondDepth.validity)]
        : []),
      ...(mask ? [getWGSLKernelBinding('mask', mask)] : []),
      getWGSLKernelBinding('complete', output.status.complete),
      getWGSLKernelBinding('matchedDepth', matchedDepth, 'read_write')
    ],
    ...getSceneFlowGatherKernel(width, height, mask !== undefined, secondDepth.validity !== undefined)
  });
  const lift = createWGSLKernelNode(graph, {
    id: `${id}-lift`,
    operation: OPERATION,
    invocationCount: pixelCount,
    bindings: [
      ...flowBindings,
      calibration,
      getWGSLKernelBinding('firstDepthValues', firstDepth.values),
      ...(firstDepth.validity
        ? [getWGSLKernelBinding('firstDepthValidity', firstDepth.validity)]
        : []),
      getWGSLKernelBinding('matchedDepth', matchedDepth),
      getWGSLKernelBinding('displacement', output.displacement, 'read_write'),
      getWGSLKernelBinding('validity', output.validity, 'read_write')
    ],
    ...getSceneFlowLiftKernel(width, height, firstDepth.validity !== undefined)
  });
  return [prepare, gather, lift];
}
