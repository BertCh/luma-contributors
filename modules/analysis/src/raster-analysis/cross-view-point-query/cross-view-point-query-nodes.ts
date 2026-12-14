// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  CROSS_VIEW_PREPARE_DECLARATIONS,
  getCrossViewPrepareBody,
  getCrossViewQueryKernel
} from './cross-view-point-query-kernels';
import {CROSS_VIEW_POINT_QUERY_CALIBRATION_LENGTH} from './cross-view-point-query-parameters';
import type {CrossViewPointQueryPlan} from './gpu-cross-view-point-query';

const OPERATION = 'GPUCrossViewPointQuery';

/** @internal Two query passes, plus a GPU observation mask when B provenance is supplied. */
export function createCrossViewPointQueryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: CrossViewPointQueryPlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    firstGrid,
    secondGrid,
    queryCount,
    queryPixels,
    parameters,
    viewAToViewB,
    viewAToViewBValidity,
    firstDepth,
    secondDepth,
    observationMask,
    output
  } = plan;
  validateRequirement(id, graph.device.type === 'webgpu', 'graph.device must support WebGPU');
  validateGraphChunkBindingRanges(graph, id, plan.namedViews);
  const calibrationBytes =
    CROSS_VIEW_POINT_QUERY_CALIBRATION_LENGTH * Float32Array.BYTES_PER_ELEMENT;
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'calibration scratch',
    calibrationBytes,
    'use a device that supports the calibration record'
  );
  validateMaximumCount(
    id,
    'calibration scratch byteLength',
    calibrationBytes,
    graph.device.limits.maxBufferSize,
    'maxBufferSize'
  );
  const queryBindings = [
    getWGSLKernelBinding('queryPixels', queryPixels),
    getWGSLKernelBinding('firstValues', firstDepth.values),
    ...(firstDepth.validity ? [getWGSLKernelBinding('firstValidity', firstDepth.validity)] : []),
    ...(secondDepth ? [getWGSLKernelBinding('secondValues', secondDepth.values)] : []),
    getWGSLKernelBinding('pixels', output.pixels, 'read_write'),
    getWGSLKernelBinding('rowStatus', output.rowStatus, 'read_write'),
    ...(output.epipolarLines
      ? [getWGSLKernelBinding('epipolarLines', output.epipolarLines, 'read_write')]
      : [])
  ];
  const prepareBindings = [
    getWGSLKernelBinding('parameters', parameters),
    getWGSLKernelBinding('viewAToViewB', viewAToViewB),
    ...(viewAToViewBValidity ? [getWGSLKernelBinding('poseValidity', viewAToViewBValidity)] : []),
    getWGSLKernelBinding('complete', output.status.complete, 'read_write'),
    getWGSLKernelBinding('approximation', output.status.approximation, 'read_write')
  ];
  const queryBindingCount = queryBindings.length + Number(secondDepth?.validity !== undefined) + 1;
  validateMaximumCount(
    id,
    'kernel storage binding count',
    Math.max(queryBindingCount, prepareBindings.length + 1),
    graph.device.limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
  const secondPixelCount = secondGrid.width * secondGrid.height;
  if (observationMask) {
    const maskBytes = secondPixelCount * Uint32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'observed depth mask scratch',
      maskBytes,
      'reduce secondGrid dimensions'
    );
    validateMaximumCount(
      id,
      'observed depth mask scratch byteLength',
      maskBytes,
      graph.device.limits.maxBufferSize,
      'maxBufferSize'
    );
  }

  const calibration = createContributorTransientView(
    graph,
    `${id}-internal-calibration`,
    'float32',
    CROSS_VIEW_POINT_QUERY_CALIBRATION_LENGTH
  );
  let secondValidity = secondDepth?.validity;
  const observationNodes: GPUCommandNode<Parameters>[] = [];
  if (observationMask) {
    const observedValidity = createContributorTransientView(
      graph,
      `${id}-internal-observed-validity`,
      'uint32',
      secondPixelCount
    );
    observationNodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-observed-validity`,
        operation: OPERATION,
        invocationCount: secondPixelCount,
        bindings: [
          getWGSLKernelBinding('depthValidity', observationMask.validity),
          {
            ...getWGSLKernelBinding('propagatedFraction', observationMask.propagatedFraction),
            type: 'u32'
          },
          getWGSLKernelBinding('observedValidity', observedValidity, 'read_write')
        ],
        body: /* wgsl */ `
  let fractionBits = propagatedFraction[propagatedFractionOffset + index];
  // Test the two float32 zero encodings directly so a flushed subnormal cannot count as fresh.
  let fresh = (fractionBits & 0x7fffffffu) == 0u;
  observedValidity[observedValidityOffset + index] =
    select(0u, 1u, depthValidity[depthValidityOffset + index] != 0u && fresh);
`
      })
    );
    secondValidity = observedValidity;
  }
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-prepare`,
      operation: OPERATION,
      invocationCount: 1,
      // The bounded dispatcher requires two lanes and guards the unused lane.
      workgroupSize: 2,
      bindings: [
        ...prepareBindings,
        getWGSLKernelBinding('calibration', calibration, 'read_write')
      ],
      declarations: CROSS_VIEW_PREPARE_DECLARATIONS,
      body: getCrossViewPrepareBody(viewAToViewBValidity !== undefined)
    }),
    ...observationNodes,
    createWGSLKernelNode(graph, {
      id: `${id}-query`,
      operation: OPERATION,
      invocationCount: queryCount,
      workgroupSize: 64,
      bindings: [
        ...queryBindings,
        ...(secondValidity ? [getWGSLKernelBinding('secondValidity', secondValidity)] : []),
        getWGSLKernelBinding('calibration', calibration)
      ],
      ...getCrossViewQueryKernel(
        firstGrid,
        secondGrid,
        firstDepth.validity !== undefined,
        secondDepth !== undefined,
        secondValidity !== undefined
      )
    })
  ];
}
