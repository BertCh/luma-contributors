// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getNeuralSafetensorsFloat32,
  parseNeuralSafetensors,
  validateCapacity,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {
  getImageGeometryWeightLayout,
  type ImageGeometryWeightLayout
} from '@luma-contributors/analysis/raster-analysis';
import {
  PerceptionWeightCache,
  preflightPerceptionWeights,
  type PerceptionWeightDeviceLimits
} from '../../shared/weights/index';
import {getImageGeometryWeightBufferPlans} from '../../shared/weights/src/image-geometry-weight-plan';

export type WalkaroundWeights = {
  layout: ImageGeometryWeightLayout;
  shards: Float32Array[];
};

export type WalkaroundWeightSource = {url: string; sha256: string; bytes: number};
const MODEL_ID = 'moge-2-vit-s-normal';
const WALKAROUND_ID = 'walkaround';
// Bounds the decoded HTTP body and float32 weight expansion separately.
const MAXIMUM_FILE_BYTES = 256 * 1024 * 1024;
const MAXIMUM_RESIDENT_BYTES = 256 * 1024 * 1024;

/** Verifies the caller's manifest and device packing budget before expanding any tensors. */
export async function loadWeights(
  source: WalkaroundWeightSource,
  limits: PerceptionWeightDeviceLimits,
  signal: AbortSignal,
  report: (message: string) => void,
  layoutOverride?: ImageGeometryWeightLayout
): Promise<WalkaroundWeights> {
  signal.throwIfAborted();
  validateCapacity(WALKAROUND_ID, 'weights.bytes', source.bytes, 1, MAXIMUM_FILE_BYTES);
  const layout = layoutOverride ?? getImageGeometryWeightLayout();
  preflightPerceptionWeights(
    [
      {
        id: MODEL_ID,
        buffers: getImageGeometryWeightBufferPlans(layout)
      }
    ],
    limits,
    MAXIMUM_RESIDENT_BYTES
  );
  const cache = new PerceptionWeightCache({
    version: 'walkaround-v1',
    models: [
      {
        ...source,
        id: MODEL_ID,
        dtype: 'caller-supplied',
        licence: 'declared by checkpoint publisher'
      }
    ]
  });
  const bytes = await cache.load(MODEL_ID, {
    signal,
    onProgress: progress =>
      report(`MoGe-2 weights · ${Math.floor((100 * progress.loadedBytes) / progress.totalBytes)}%`)
  });
  signal.throwIfAborted();
  report('Validating and packing MoGe-2 tensors…');
  signal.throwIfAborted();
  const checkpoint = parseNeuralSafetensors(bytes);
  const tensors = Object.entries(layout.tensors).map(([name, description]) => {
    const tensor = checkpoint.tensors.get(name);
    validateRequirement(
      WALKAROUND_ID,
      tensor !== undefined &&
        tensor.shape.length === description.shape.length &&
        tensor.shape.every((extent, axis) => extent === description.shape[axis]),
      `weights tensor ${name} must have shape [${description.shape.join(', ')}]`
    );
    validateRequirement(
      WALKAROUND_ID,
      tensor.dtype === 'F32' || tensor.dtype === 'F16' || tensor.dtype === 'BF16',
      `weights tensor ${name}.dtype must be F32, F16 or BF16`
    );
    return {tensor, description};
  });
  const shards = layout.bufferLengths.map(length => new Float32Array(length));
  for (const {tensor, description} of tensors) {
    shards[description.buffer].set(getNeuralSafetensorsFloat32(tensor), description.offset);
  }
  return {layout, shards};
}
