// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, type GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {resolvePlaneSweepProps} from './gpu-image-plane-sweep-depth';
import {
  getPlaneSweepCameraBody,
  getPlaneSweepScoreWGSL,
  getPlaneSweepSelectBody,
  PLANE_SWEEP_CAMERA_WGSL,
  PLANE_SWEEP_PUBLISH_BODY,
  PLANE_SWEEP_SCORE_BODY,
  PLANE_SWEEP_SELECT_WGSL
} from './plane-sweep-kernels';
import {
  PLANE_SWEEP_RESULT_WORDS,
  PLANE_SWEEP_SCORE_WORDS,
  PLANE_SWEEP_WARP_WORDS,
  PLANE_SWEEP_WORD_BYTES
} from './plane-sweep-parameters';

const OPERATION = 'GPUImagePlaneSweepDepth';

export function createPlaneSweepNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ReturnType<typeof resolvePlaneSweepProps>
) {
  const {
    id, device, width, height, pixelCount, viewCount, planeCount, minimumSupport,
    hypothesisCount, inputs, outputs
  } = plan;
  validateRequirement(id, graph.device === device, 'device must match the graph device');
  validateGraphViewsBelongToGraph(id, graph, [...Object.values(inputs), ...Object.values(outputs)]);
  const geometryWords = planeCount + viewCount * PLANE_SWEEP_WARP_WORDS;
  const scoreWords = hypothesisCount * PLANE_SWEEP_SCORE_WORDS;
  const resultWords = pixelCount * PLANE_SWEEP_RESULT_WORDS;
  for (const [name, words] of Object.entries({sweepGeometry: geometryWords, scores: scoreWords, results: resultWords})) {
    const bytes = words * PLANE_SWEEP_WORD_BYTES;
    validateGPUStorageBindingByteLength(device, id, name, bytes, 'reduce the grid or planeCount');
    validateMaximumCount(id, `${name} byteLength`, bytes, device.limits.maxBufferSize, 'maxBufferSize');
  }
  validateMaximumCount(
    id,
    'kernel storage bindings',
    inputs.inputComplete === undefined ? 6 : 7,
    device.limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );

  const sweepGeometry = createTransientView(graph, `${id}-sweep-geometry`, 'float32', geometryWords);
  const scores = createTransientView(graph, `${id}-scores`, 'float32', scoreWords);
  const results = createTransientView(graph, `${id}-results`, 'uint32', resultWords);
  const parameters = getWGSLKernelBinding('parameters', inputs.parameters);
  const geometry = getWGSLKernelBinding('sweepGeometry', sweepGeometry);
  const cameraConstants = {VIEW_COUNT: viewCount, MINIMUM_SUPPORT: minimumSupport, PLANE_COUNT: planeCount};
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-calibrate`,
      operation: OPERATION,
      // contract-allow: single-invocation -- Checks PLANE_SWEEP_MAXIMUM_PLANE_COUNT = 64 depths and PLANE_SWEEP_MAXIMUM_VIEW_COUNT = 8 camera records.
      invocationCount: 1,
      bindings: [
        parameters,
        getWGSLKernelBinding('intrinsics', inputs.intrinsics),
        getWGSLKernelBinding('extrinsics', inputs.extrinsics),
        getWGSLKernelBinding('sweepGeometry', sweepGeometry, 'read_write'),
        getWGSLKernelBinding('complete', outputs.complete, 'read_write'),
        getWGSLKernelBinding('approximation', outputs.approximation, 'read_write'),
        ...(inputs.inputComplete ? [getWGSLKernelBinding('inputComplete', inputs.inputComplete)] : [])
      ],
      constants: cameraConstants,
      declarations: PLANE_SWEEP_CAMERA_WGSL,
      body: getPlaneSweepCameraBody(Boolean(inputs.inputComplete))
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-score`,
      operation: OPERATION,
      invocationCount: hypothesisCount,
      bindings: [
        parameters,
        getWGSLKernelBinding('complete', outputs.complete),
        geometry,
        getWGSLKernelBinding('imageValues', inputs.imageValues),
        ...(inputs.imageMask ? [getWGSLKernelBinding('imageMask', inputs.imageMask)] : []),
        getWGSLKernelBinding('scores', scores, 'read_write')
      ],
      constants: {...cameraConstants, WIDTH: width, HEIGHT: height},
      declarations: getPlaneSweepScoreWGSL(Boolean(inputs.imageMask)),
      body: PLANE_SWEEP_SCORE_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-select`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        geometry,
        getWGSLKernelBinding('scores', scores),
        ...(inputs.priorValues ? [getWGSLKernelBinding('priorValues', inputs.priorValues)] : []),
        ...(inputs.priorMask ? [getWGSLKernelBinding('priorMask', inputs.priorMask)] : []),
        getWGSLKernelBinding('results', results, 'read_write')
      ],
      constants: {PLANE_COUNT: planeCount},
      declarations: PLANE_SWEEP_SELECT_WGSL,
      body: getPlaneSweepSelectBody(Boolean(inputs.priorValues), Boolean(inputs.priorMask))
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      invocationCount: pixelCount,
      bindings: [
        getWGSLKernelBinding('results', results),
        getWGSLKernelBinding('depth', outputs.depth, 'read_write'),
        getWGSLKernelBinding('selectedPlane', outputs.selectedPlane, 'read_write'),
        getWGSLKernelBinding('support', outputs.support, 'read_write'),
        getWGSLKernelBinding('ambiguity', outputs.ambiguity, 'read_write'),
        getWGSLKernelBinding('validity', outputs.validity, 'read_write')
      ],
      body: PLANE_SWEEP_PUBLISH_BODY
    })
  ];
}
