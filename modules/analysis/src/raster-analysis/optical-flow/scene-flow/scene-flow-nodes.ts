// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../../analysis-core/kernels/contributor-transient-view';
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
  getSceneFlowPrepareDeclarations,
  getSceneFlowVisibilityKernel
} from './scene-flow-kernels';

const OPERATION = 'GPURasterSceneFlow';

/** Declares three or four fixed passes and one graph-owned scratch plane. @internal */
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
    predictedSecondDepth,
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
  const hasVisibility = predictedSecondDepth !== undefined;
  // Visibility uses at most six bindings and consumes the optional source validity before lift.
  // Lift binds seven base views plus either source validity or rowStatus.
  const maximumBindingCount = Math.max(
    6 + Number(mask !== undefined) + Number(secondDepth.validity !== undefined),
    7 + Number(hasVisibility || firstDepth.validity !== undefined)
  );
  validateMaximumCount(
    id,
    'kernel storage binding count',
    maximumBindingCount,
    graph.device.limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );

  const matchedDepth = createContributorTransientView(
    graph,
    `${id}-internal-matched-depth`,
    'float32',
    pixelCount
  );
  const calibration = getWGSLKernelBinding('parameters', parameters);
  const flowBindings = [
    getWGSLKernelBinding('horizontal', flow.u),
    getWGSLKernelBinding('vertical', flow.v)
  ];
  const sourceDepthValues = getWGSLKernelBinding('firstDepthValues', firstDepth.values);
  const sourceValidityBindings = firstDepth.validity
    ? [getWGSLKernelBinding('firstDepthValidity', firstDepth.validity)]
    : [];
  const prepare = createWGSLKernelNode(graph, {
    id: `${id}-prepare`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      hasVisibility ? {...calibration, type: 'u32'} : calibration,
      ...(inputComplete ? [getWGSLKernelBinding('inputComplete', inputComplete)] : []),
      getWGSLKernelBinding('complete', output.status.complete, 'read_write'),
      getWGSLKernelBinding('approximation', output.status.approximation, 'read_write')
    ],
    declarations: getSceneFlowPrepareDeclarations(hasVisibility),
    body: getSceneFlowPrepareBody(inputComplete !== undefined, hasVisibility)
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
    ...getSceneFlowGatherKernel(
      width,
      height,
      mask !== undefined,
      secondDepth.validity !== undefined,
      hasVisibility
    )
  });
  const visibility = predictedSecondDepth
    ? createWGSLKernelNode(graph, {
        id: `${id}-visibility`,
        operation: OPERATION,
        invocationCount: pixelCount,
        bindings: [
          calibration,
          sourceDepthValues,
          ...sourceValidityBindings,
          getWGSLKernelBinding('predictedSecondDepthValues', predictedSecondDepth.values),
          ...(predictedSecondDepth.validity
            ? [getWGSLKernelBinding('predictedSecondDepthValidity', predictedSecondDepth.validity)]
            : []),
          getWGSLKernelBinding('matchedDepth', matchedDepth, 'read_write')
        ],
        ...getSceneFlowVisibilityKernel(
          firstDepth.validity !== undefined,
          predictedSecondDepth.validity !== undefined
        )
      })
    : undefined;
  const lift = createWGSLKernelNode(graph, {
    id: `${id}-lift`,
    operation: OPERATION,
    invocationCount: pixelCount,
    bindings: [
      ...flowBindings,
      calibration,
      sourceDepthValues,
      ...(hasVisibility ? [] : sourceValidityBindings),
      getWGSLKernelBinding('matchedDepth', matchedDepth),
      getWGSLKernelBinding('displacement', output.displacement, 'read_write'),
      getWGSLKernelBinding('validity', output.validity, 'read_write'),
      ...(output.rowStatus
        ? [getWGSLKernelBinding('rowStatus', output.rowStatus, 'read_write')]
        : [])
    ],
    ...getSceneFlowLiftKernel(
      width,
      height,
      !hasVisibility && firstDepth.validity !== undefined,
      hasVisibility
    )
  });
  return visibility ? [prepare, gather, visibility, lift] : [prepare, gather, lift];
}
