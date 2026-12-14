// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, CommandEncoder} from '@luma.gl/core';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../../src/analysis-core/kernels/wgsl-common';
import type {ReplayStep} from './perception-replay';

type DepthViews = {depth: GraphDataView<'float32'>; validity: GraphDataView<'uint32'>};
type DepthBuffers = {depth: Buffer; validity: Buffer};

/** Publish only fresh depth to the cache used as a reprojection source. */
export function retainInferredReplayDepth(
  encoder: CommandEncoder,
  step: ReplayStep,
  current: DepthBuffers,
  inferred: DepthBuffers
) {
  if (!step.refreshDepth) return;
  encoder.copyBufferToBuffer({
    sourceBuffer: current.depth,
    destinationBuffer: inferred.depth,
    size: current.depth.byteLength
  });
  encoder.copyBufferToBuffer({
    sourceBuffer: current.validity,
    destinationBuffer: inferred.validity,
    size: current.validity.byteLength
  });
}

/** Gives the random model's relative inverse depth a bounded positive scale for geometry load. */
export function addReplayDepthCalibration(
  graph: GPUCommandGraph,
  input: DepthViews & {complete: GraphDataView<'uint32'>},
  output: DepthViews
) {
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'calibrate-replay-depth',
      operation: 'PerceptionBudget',
      invocationCount: output.depth.length,
      bindings: [
        getWGSLKernelBinding('relativeDepth', input.depth),
        getWGSLKernelBinding('sourceValidity', input.validity),
        getWGSLKernelBinding('sourceComplete', input.complete),
        getWGSLKernelBinding('metricDepth', output.depth, 'read_write'),
        getWGSLKernelBinding('destinationValidity', output.validity, 'read_write')
      ],
      declarations: IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
let inverseDepth = relativeDepth[relativeDepthOffset + index];
let usable = sourceComplete[sourceCompleteOffset] == 1u &&
  sourceValidity[sourceValidityOffset + index] != 0u &&
  isFiniteValue(inverseDepth) && inverseDepth >= 0.0;
var depth = 0.0;
if (usable) { depth = 2.0 / (1.0 + min(inverseDepth, 1.0)); }
metricDepth[metricDepthOffset + index] = depth;
destinationValidity[destinationValidityOffset + index] = u32(usable);
`
    })
  );
}
