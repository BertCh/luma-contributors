// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {createContributorTransientView} from '../../../analysis-core/kernels/contributor-transient-view';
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
  getPlaneSweepPointsBody,
  getPlaneSweepPointsWGSL,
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
// luma.gl's aligned storage view bindings begin at 256-byte boundaries.
const SCRATCH_BINDING_ALIGNMENT = 256;

export function getPlaneSweepScratchLayout<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ReturnType<typeof resolvePlaneSweepProps>
) {
  const {
    id,
    device,
    pixelCount,
    viewCount,
    planeCount,
    hypothesisCount,
    inputs,
    outputs,
    points,
    referenceImageWindow
  } = plan;
  validateRequirement(id, graph.device === device, 'device must match the graph device');
  validateGraphViewsBelongToGraph(id, graph, [
    ...Object.values(inputs),
    ...Object.values(outputs),
    ...Object.values(points ?? {})
  ]);
  const geometryWords = planeCount + viewCount * PLANE_SWEEP_WARP_WORDS;
  const scoreWords = hypothesisCount * PLANE_SWEEP_SCORE_WORDS;
  const resultWords = pixelCount * PLANE_SWEEP_RESULT_WORDS;
  for (const {name, words} of [
    {name: 'sweepGeometry', words: geometryWords},
    {name: 'scores', words: scoreWords},
    {name: 'results', words: resultWords}
  ]) {
    const bytes = words * PLANE_SWEEP_WORD_BYTES;
    validateGPUStorageBindingByteLength(device, id, name, bytes, 'reduce the grid or planeCount');
    validateMaximumCount(
      id,
      `${name} byteLength`,
      bytes,
      device.limits.maxBufferSize,
      'maxBufferSize'
    );
  }
  validateMaximumCount(
    id,
    'kernel storage bindings',
    inputs.inputComplete || (points && referenceImageWindow) ? 7 : 6,
    device.limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );

  const alignment = Math.max(
    SCRATCH_BINDING_ALIGNMENT,
    device.limits.minStorageBufferOffsetAlignment
  );
  const alignBytes = (bytes: number) => Math.ceil(bytes / alignment) * alignment;
  const scoresOffset = alignBytes(geometryWords * PLANE_SWEEP_WORD_BYTES);
  const resultsOffset = alignBytes(scoresOffset + scoreWords * PLANE_SWEEP_WORD_BYTES);
  const scratchBytes = resultsOffset + resultWords * PLANE_SWEEP_WORD_BYTES;
  validateMaximumCount(
    id,
    'scratch byteLength',
    scratchBytes,
    device.limits.maxBufferSize,
    'maxBufferSize'
  );
  return {geometryWords, scoreWords, resultWords, scoresOffset, resultsOffset, scratchBytes};
}

export function createPlaneSweepNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ReturnType<typeof resolvePlaneSweepProps>,
  scratchLayout: ReturnType<typeof getPlaneSweepScratchLayout>
) {
  const {
    id,
    width,
    height,
    pixelCount,
    viewCount,
    planeCount,
    minimumSupport,
    hypothesisCount,
    inputs,
    outputs,
    points,
    referenceImageWindow
  } = plan;
  const {geometryWords, scoreWords, resultWords, scoresOffset, resultsOffset, scratchBytes} =
    scratchLayout;
  const scratch = createContributorTransientView(
    graph,
    `${id}-internal-scratch`,
    'uint32',
    scratchBytes / PLANE_SWEEP_WORD_BYTES
  );
  const sweepGeometry = graph.createDataView(scratch.buffer, {
    format: 'float32',
    length: geometryWords
  });
  const scores = graph.createDataView(scratch.buffer, {
    format: 'float32',
    length: scoreWords,
    byteOffset: scoresOffset
  });
  const results = graph.createDataView(scratch.buffer, {
    format: 'uint32',
    length: resultWords,
    byteOffset: resultsOffset
  });
  const parameters = getWGSLKernelBinding('parameters', inputs.parameters);
  // WebGPU permits disjoint writable storage ranges of one buffer in a dispatch. A dispatch
  // cannot mix read-only and writable storage usage on that buffer even with disjoint ranges.
  const geometry = getWGSLKernelBinding('sweepGeometry', sweepGeometry, 'read_write');
  const scoreBinding = getWGSLKernelBinding('scores', scores, 'read_write');
  const cameraConstants = {
    VIEW_COUNT: viewCount,
    MINIMUM_SUPPORT: minimumSupport,
    PLANE_COUNT: planeCount
  };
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
        geometry,
        getWGSLKernelBinding('complete', outputs.complete, 'read_write'),
        getWGSLKernelBinding('approximation', outputs.approximation, 'read_write'),
        ...(inputs.inputComplete
          ? [getWGSLKernelBinding('inputComplete', inputs.inputComplete)]
          : [])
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
        scoreBinding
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
        scoreBinding,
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
    }),
    ...(points
      ? [
          createWGSLKernelNode(graph, {
            id: `${id}-unproject`,
            operation: OPERATION,
            invocationCount: pixelCount,
            bindings: [
              getWGSLKernelBinding('results', results),
              getWGSLKernelBinding('intrinsics', inputs.intrinsics),
              getWGSLKernelBinding('extrinsics', inputs.extrinsics),
              ...(inputs.sourcePixelOrigin
                ? [getWGSLKernelBinding('sourcePixelOrigin', inputs.sourcePixelOrigin)]
                : []),
              getWGSLKernelBinding('positions', points.positions, 'read_write'),
              getWGSLKernelBinding('pixelRows', points.pixelRows, 'read_write'),
              getWGSLKernelBinding('pointValidity', points.validity, 'read_write')
            ],
            constants: {
              WIDTH: width,
              ...(referenceImageWindow
                ? {
                    HEIGHT: height,
                    SOURCE_WIDTH: referenceImageWindow.sourceWidth,
                    SOURCE_HEIGHT: referenceImageWindow.sourceHeight
                  }
                : {})
            },
            declarations: getPlaneSweepPointsWGSL(Boolean(referenceImageWindow)),
            body: getPlaneSweepPointsBody(Boolean(referenceImageWindow))
          })
        ]
      : [])
  ];
}
