// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {MobileSAMWeight} from '../segment-anything/mobile-sam-program';
import {planEfficientTAMFrame} from './efficienttam-frame';
import {
  captureEfficientTAMConfiguration,
  VIDEO_SEGMENT_ANYTHING_ID,
  type EfficientTAMConfiguration
} from './efficienttam-parameters';

export type EfficientTAMCheckpointTensors = Readonly<
  Record<
    string,
    {
      shape: readonly number[];
      values: Float32Array;
    }
  >
>;

export function getEfficientTAMCheckpointLayout(configuration?: EfficientTAMConfiguration) {
  const model = captureEfficientTAMConfiguration(VIDEO_SEGMENT_ANYTHING_ID, configuration);
  const grid = {width: model.imageSize, height: model.imageSize};
  const imageValidity = [false, false, false];
  const plans = [
    planEfficientTAMFrame(model, grid, {
      initialize: true,
      imageValidity,
      pointCount: 1,
      hasBox: false,
      hasMask: false
    }),
    planEfficientTAMFrame(model, grid, {
      initialize: false,
      imageValidity,
      pointCount: 0,
      hasBox: false,
      hasMask: false
    }),
    planEfficientTAMFrame(model, grid, {
      initialize: true,
      imageValidity,
      pointCount: 0,
      hasBox: false,
      hasMask: true
    })
  ];
  const groups = new Map<string, number>();
  const weights = new Map<string, MobileSAMWeight>();
  for (const plan of plans) {
    for (const [name, group] of plan.weightGroups)
      groups.set(name, Math.max(groups.get(name) ?? 0, group.length));
    for (const [name, weight] of plan.weights) {
      const existing = weights.get(name);
      validateRequirement(
        VIDEO_SEGMENT_ANYTHING_ID,
        !existing ||
          (existing.group === weight.group &&
            existing.offset === weight.offset &&
            existing.length === weight.length &&
            existing.packing === weight.packing),
        `checkpoint tensor ${name} must have a consistent layout across frame stages`
      );
      weights.set(name, weight);
    }
  }
  return {groups, weights};
}

/**
 * Pack named float32 tensors in their original PyTorch shapes and row-major order.
 * Accepts the checkpoint's model state dict after caller-side decoding to typed arrays.
 * Upload the returned arrays to caller-owned STORAGE buffers.
 */
export function prepareEfficientTAMWeights(
  checkpoint: EfficientTAMCheckpointTensors,
  configuration?: EfficientTAMConfiguration
): Readonly<Record<string, Float32Array>> {
  const id = VIDEO_SEGMENT_ANYTHING_ID;
  validateRequirement(id, Boolean(checkpoint), 'checkpoint must supply named float32 tensors');
  const {groups, weights} = getEfficientTAMCheckpointLayout(configuration);
  const packed: Record<string, Float32Array> = Object.fromEntries(
    Array.from(groups, ([name, length]) => [name, new Float32Array(length)])
  );
  for (const [name, weight] of weights) {
    const source = checkpoint[name];
    const {shape, length, offset, group, packing} = weight;
    validateRequirement(
      id,
      Array.isArray(source?.shape) &&
        source.shape.length === shape.length &&
        shape.every((size, axis) => size === source.shape[axis]),
      `checkpoint ${name}.shape must equal [${shape.join(', ')}]`
    );
    validateRequirement(
      id,
      source.values instanceof Float32Array && source.values.length === length,
      `checkpoint ${name}.values must be Float32Array with ${length} rows`
    );
    validateRequirement(
      id,
      source.values.every(Number.isFinite),
      `checkpoint ${name}.values must be finite`
    );
    const destination = packed[group].subarray(offset, offset + length);
    if (packing === 'transpose') {
      const columns = length / shape[0];
      for (let row = 0; row < shape[0]; row++) {
        for (let column = 0; column < columns; column++)
          destination[column * shape[0] + row] = source.values[row * columns + column];
      }
    } else {
      destination.set(source.values);
    }
  }
  return packed;
}
