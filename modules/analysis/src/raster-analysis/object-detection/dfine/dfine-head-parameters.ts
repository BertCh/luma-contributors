// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  IMAGE_OBJECT_DETECTION_MAXIMUM_CLASS_COUNT,
  IMAGE_OBJECT_DETECTION_WEIGHT_ALIGNMENT,
  type ImageObjectDetectionWeightLayout
} from '../object-detection-parameters';

export const DFINE_HEAD_ID = 'dfine-object-detection-head';
export const DFINE_HEAD_LAYER_COUNT = 3;
export const DFINE_HEAD_BIN_COUNT = 33;
export const DFINE_HEAD_SIDE_COUNT = 4;
export const DFINE_HEAD_DISTRIBUTION_WIDTH = DFINE_HEAD_SIDE_COUNT * DFINE_HEAD_BIN_COUNT;
export const DFINE_HEAD_QUALITY_WIDTH = 64;
export const DFINE_HEAD_QUALITY_TOP_COUNT = 4;
export const DFINE_HEAD_DEFAULT_CLASS_COUNT = 80;
// Both supported head layouts fit in 4 MiB, including tensor-start alignment.
export const DFINE_HEAD_MAXIMUM_WEIGHT_BUFFER_BYTES = 4 * 1024 * 1024;

// Stock D-FINE-N/S inference topology. The decoder body runs outside this contributor.
const COMMON_TOPOLOGY = {queryCount: 300, inputSize: 640} as const;

export type DFineObjectDetectionHeadModel = 'nano' | 'small';
export type DFineObjectDetectionHeadWeightLayout = ImageObjectDetectionWeightLayout;

export function resolveDFineHeadTopology(id: string, model: DFineObjectDetectionHeadModel) {
  validateRequirement(id, model === 'nano' || model === 'small', "model must be 'nano' or 'small'");
  return {...COMMON_TOPOLOGY, hiddenWidth: model === 'nano' ? 128 : 256};
}

export type DFineHeadTopology = ReturnType<typeof resolveDFineHeadTopology>;

/** Plan float32 head weights. Dense matrices are [inputWidth, outputWidth]. */
export function getDFineObjectDetectionHeadWeightLayout(options: {
  model: DFineObjectDetectionHeadModel;
  classCount?: number;
  maximumBufferBytes?: number;
}): DFineObjectDetectionHeadWeightLayout {
  const {
    model,
    classCount = DFINE_HEAD_DEFAULT_CLASS_COUNT,
    maximumBufferBytes = DFINE_HEAD_MAXIMUM_WEIGHT_BUFFER_BYTES
  } = captureConstructionFields(options, ['model', 'classCount', 'maximumBufferBytes']);
  return planDFineHeadWeights(
    DFINE_HEAD_ID,
    resolveDFineHeadTopology(DFINE_HEAD_ID, model),
    classCount,
    maximumBufferBytes
  );
}

export function planDFineHeadWeights(
  id: string,
  {hiddenWidth}: DFineHeadTopology,
  classCount: number,
  maximumBufferBytes: number
): DFineObjectDetectionHeadWeightLayout {
  validateCapacity(id, 'classCount', classCount, 1, IMAGE_OBJECT_DETECTION_MAXIMUM_CLASS_COUNT);
  validateCapacity(
    id,
    'weights.maximumBufferBytes',
    maximumBufferBytes,
    4,
    DFINE_HEAD_MAXIMUM_WEIGHT_BUFFER_BYTES
  );
  const bufferLengths = [0];
  const tensors: Record<string, DFineObjectDetectionHeadWeightLayout['tensors'][string]> = {};
  const alignment = IMAGE_OBJECT_DETECTION_WEIGHT_ALIGNMENT / 4;
  const append = (name: string, ...shape: number[]) => {
    const length = shape.reduce((product, dimension) => product * dimension, 1);
    validateMaximumCount(id, `weights.${name} bytes`, length * 4, maximumBufferBytes);
    let buffer = bufferLengths.length - 1;
    let offset = Math.ceil(bufferLengths[buffer] / alignment) * alignment;
    if ((offset + length) * 4 > maximumBufferBytes) {
      buffer = bufferLengths.push(0) - 1;
      offset = 0;
    }
    tensors[name] = {buffer, offset, shape};
    bufferLengths[buffer] = offset + length;
  };
  const linear = (name: string, inputWidth: number, outputWidth: number) => {
    append(`${name}.weight`, inputWidth, outputWidth);
    append(`${name}.bias`, outputWidth);
  };
  const boxHead = (name: string, outputWidth: number) => {
    linear(`${name}.layers.0`, hiddenWidth, hiddenWidth);
    linear(`${name}.layers.1`, hiddenWidth, hiddenWidth);
    linear(`${name}.layers.2`, hiddenWidth, outputWidth);
  };
  boxHead('pre_bbox_head', DFINE_HEAD_SIDE_COUNT);
  for (let layerIndex = 0; layerIndex < DFINE_HEAD_LAYER_COUNT; layerIndex++) {
    boxHead(`dec_bbox_head.${layerIndex}`, DFINE_HEAD_DISTRIBUTION_WIDTH);
  }
  const finalLayer = DFINE_HEAD_LAYER_COUNT - 1;
  linear(`dec_score_head.${finalLayer}`, hiddenWidth, classCount);
  const quality = `decoder.lqe_layers.${finalLayer}.reg_conf`;
  linear(
    `${quality}.layers.0`,
    DFINE_HEAD_SIDE_COUNT * (DFINE_HEAD_QUALITY_TOP_COUNT + 1),
    DFINE_HEAD_QUALITY_WIDTH
  );
  linear(`${quality}.layers.1`, DFINE_HEAD_QUALITY_WIDTH, 1);
  return {maximumBufferBytes, bufferLengths, tensors};
}
