// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getNeuralSafetensorsFloat32,
  parseNeuralSafetensors
} from '../../analysis-core/neural-kernels/index';

export const MULTIVIEW_DEPTH_ID = 'image-multiview-depth';
export const MULTIVIEW_DEPTH_PATCH_SIZE = 14;
/** Bounds dense cross-view attention and the reference selection reduction. */
export const MULTIVIEW_DEPTH_MAXIMUM_VIEWS = 8;
/** Bounds image activations to the released positional grid extent. */
export const MULTIVIEW_DEPTH_MAXIMUM_AXIS = 518;
export const MULTIVIEW_DEPTH_WEIGHT_SHARD_BYTES = 8 * 1024 * 1024;
/** Caps the single allocation made by the caller's checkpoint packer. */
const MAXIMUM_WEIGHT_SHARD_BYTES = 1024 * 1024 * 1024;
/** Leaves room for an aligned prefix and the upper edge of a final partial dispatch. */
export const MULTIVIEW_DEPTH_MAXIMUM_WORD_COUNT = 0xffffffff - 256;
export const MULTIVIEW_DEPTH_WEIGHT_ALIGNMENT = 256;
export const MULTIVIEW_DEPTH_WORD_BYTES = Float32Array.BYTES_PER_ELEMENT;

export type MultiviewDepthModel = {
  readonly width: number;
  readonly headCount: number;
  readonly positionGridSize: number;
  readonly projectionWidths: readonly [number, number, number, number];
  readonly fusionWidth: number;
  readonly predictionWidth: number;
};

export const MULTIVIEW_DEPTH_SMALL = {
  width: 384,
  headCount: 6,
  positionGridSize: 37,
  projectionWidths: [48, 96, 192, 384],
  fusionWidth: 64,
  predictionWidth: 32
} as const satisfies MultiviewDepthModel;

export const MULTIVIEW_DEPTH_BLOCK_COUNT = 12;
export const MULTIVIEW_DEPTH_ALTERNATION_START = 4;
export const MULTIVIEW_DEPTH_TAPS = [5, 7, 9, 11] as const;
export const MULTIVIEW_DEPTH_BACKBONE = 'model.backbone.pretrained';
export const MULTIVIEW_DEPTH_HEAD = 'model.head';
export const MULTIVIEW_DEPTH_CAMERA = 'model.cam_dec';
export const MULTIVIEW_DEPTH_CAMERA_ENCODER = 'model.cam_enc';
export const MULTIVIEW_DEPTH_CAMERA_POSE_WIDTH = 9;
// DA3 Small inherits these CameraEnc defaults. The trunk attends over at most eight poses.
export const MULTIVIEW_DEPTH_CAMERA_ENCODER_HEAD_COUNT = 16;
export const MULTIVIEW_DEPTH_CAMERA_ENCODER_BLOCK_COUNT = 4;

export function validateMultiviewDepthGrid(
  id: string,
  grid: {width: number; height: number},
  viewCount: number
) {
  validateCapacity(id, 'viewCount', viewCount, 1, MULTIVIEW_DEPTH_MAXIMUM_VIEWS);
  validateRequirement(
    id,
    grid !== null && typeof grid === 'object',
    'grid must supply width and height'
  );
  const {width, height} = captureConstructionFields(grid, ['width', 'height']);
  for (const [name, size] of Object.entries({width, height})) {
    validateCapacity(
      id,
      `grid.${name}`,
      size,
      MULTIVIEW_DEPTH_PATCH_SIZE,
      MULTIVIEW_DEPTH_MAXIMUM_AXIS
    );
    validateRequirement(
      id,
      size % MULTIVIEW_DEPTH_PATCH_SIZE === 0,
      `grid.${name} must be a multiple of ${MULTIVIEW_DEPTH_PATCH_SIZE}`
    );
  }
  return {width, height};
}

type MultiviewDepthTensor = {
  readonly name: string;
  readonly shape: readonly number[];
  readonly shard: number;
  /** Offset in float32 elements. */
  readonly offset: number;
  readonly length: number;
};

export type MultiviewDepthWeightLayout = {
  readonly tensors: readonly MultiviewDepthTensor[];
  readonly shardLengths: readonly number[];
};

/** Schema of the Small depth and camera decoders, with an optional camera encoder suffix. */
export function planMultiviewDepthWeights(
  id: string,
  model: MultiviewDepthModel,
  maximumShardBytes: number,
  includeCameraEncoder = false
): MultiviewDepthWeightLayout {
  const {width, headCount, positionGridSize, projectionWidths, fusionWidth, predictionWidth} =
    model;
  const words = maximumShardBytes / MULTIVIEW_DEPTH_WORD_BYTES;
  const alignment = MULTIVIEW_DEPTH_WEIGHT_ALIGNMENT / MULTIVIEW_DEPTH_WORD_BYTES;
  validateCapacity(
    id,
    'maximumShardBytes',
    maximumShardBytes,
    MULTIVIEW_DEPTH_WEIGHT_ALIGNMENT,
    MAXIMUM_WEIGHT_SHARD_BYTES
  );
  validateRequirement(
    id,
    maximumShardBytes % MULTIVIEW_DEPTH_WEIGHT_ALIGNMENT === 0,
    `maximumShardBytes must be a multiple of ${MULTIVIEW_DEPTH_WEIGHT_ALIGNMENT}`
  );

  const tensors: MultiviewDepthTensor[] = [];
  const shardLengths = [0];
  function tensor(name: string, ...shape: number[]) {
    const length = shape.reduce((product, dimension) => product * dimension, 1);
    validateCapacity(
      id,
      `weights tensor ${name} byteLength`,
      length * MULTIVIEW_DEPTH_WORD_BYTES,
      1,
      maximumShardBytes
    );
    let shard = shardLengths.length - 1;
    let offset = Math.ceil(shardLengths[shard] / alignment) * alignment;
    if (offset + length > words) {
      shardLengths.push(0);
      shard++;
      offset = 0;
    }
    tensors.push({name, shape, shard, offset, length});
    shardLengths[shard] = offset + length;
  }

  function affine(name: string, width: number) {
    tensor(`${name}.weight`, width);
    tensor(`${name}.bias`, width);
  }
  function linear(name: string, input: number, output: number) {
    tensor(`${name}.weight`, output, input);
    tensor(`${name}.bias`, output);
  }
  function convolution(name: string, input: number, output: number, kernel: number, bias = true) {
    tensor(`${name}.weight`, output, input, kernel, kernel);
    if (bias) tensor(`${name}.bias`, output);
  }

  const backbone = MULTIVIEW_DEPTH_BACKBONE;
  const head = MULTIVIEW_DEPTH_HEAD;
  const scratch = `${head}.scratch`;
  const camera = MULTIVIEW_DEPTH_CAMERA;
  convolution(`${backbone}.patch_embed.proj`, 3, width, MULTIVIEW_DEPTH_PATCH_SIZE);
  tensor(`${backbone}.cls_token`, 1, 1, width);
  tensor(`${backbone}.pos_embed`, 1, positionGridSize ** 2 + 1, width);
  tensor(`${backbone}.camera_token`, 1, 2, width);
  for (let block = 0; block < MULTIVIEW_DEPTH_BLOCK_COUNT; block++) {
    const name = `${backbone}.blocks.${block}`;
    affine(`${name}.norm1`, width);
    linear(`${name}.attn.qkv`, width, 3 * width);
    if (block >= MULTIVIEW_DEPTH_ALTERNATION_START) {
      affine(`${name}.attn.q_norm`, width / headCount);
      affine(`${name}.attn.k_norm`, width / headCount);
    }
    linear(`${name}.attn.proj`, width, width);
    tensor(`${name}.ls1.gamma`, width);
    affine(`${name}.norm2`, width);
    linear(`${name}.mlp.fc1`, width, 4 * width);
    linear(`${name}.mlp.fc2`, 4 * width, width);
    tensor(`${name}.ls2.gamma`, width);
  }
  affine(`${backbone}.norm`, width);
  affine(`${head}.norm`, width * 2);
  for (const [level, projectionWidth] of projectionWidths.entries()) {
    convolution(`${head}.projects.${level}`, width * 2, projectionWidth, 1);
    if (level !== 2) {
      const kernel = [4, 2, 1, 3][level];
      // The transposed kernels are IOHW. The input and output widths are equal.
      convolution(`${head}.resize_layers.${level}`, projectionWidth, projectionWidth, kernel);
    }
    convolution(`${scratch}.layer${level + 1}_rn`, projectionWidth, fusionWidth, 3, false);
    const refinement = `${scratch}.refinenet${level + 1}`;
    for (const unit of level === 3 ? [2] : [1, 2]) {
      convolution(`${refinement}.resConfUnit${unit}.conv1`, fusionWidth, fusionWidth, 3);
      convolution(`${refinement}.resConfUnit${unit}.conv2`, fusionWidth, fusionWidth, 3);
    }
    convolution(`${refinement}.out_conv`, fusionWidth, fusionWidth, 1);
  }
  convolution(`${scratch}.output_conv1`, fusionWidth, fusionWidth / 2, 3);
  convolution(`${scratch}.output_conv2.0`, fusionWidth / 2, predictionWidth, 3);
  convolution(`${scratch}.output_conv2.2`, predictionWidth, 2, 1);
  linear(`${camera}.backbone.0`, width * 2, width * 2);
  linear(`${camera}.backbone.2`, width * 2, width * 2);
  linear(`${camera}.fc_t`, width * 2, 3);
  linear(`${camera}.fc_qvec`, width * 2, 4);
  linear(`${camera}.fc_fov.0`, width * 2, 2);
  if (includeCameraEncoder) {
    // Keep the lengths and offsets of every image-only shard intact.
    shardLengths.push(0);
    const encoder = MULTIVIEW_DEPTH_CAMERA_ENCODER;
    linear(`${encoder}.pose_branch.fc1`, MULTIVIEW_DEPTH_CAMERA_POSE_WIDTH, width / 2);
    linear(`${encoder}.pose_branch.fc2`, width / 2, width);
    affine(`${encoder}.token_norm`, width);
    for (let block = 0; block < MULTIVIEW_DEPTH_CAMERA_ENCODER_BLOCK_COUNT; block++) {
      const name = `${encoder}.trunk.${block}`;
      affine(`${name}.norm1`, width);
      linear(`${name}.attn.qkv`, width, 3 * width);
      linear(`${name}.attn.proj`, width, width);
      tensor(`${name}.ls1.gamma`, width);
      affine(`${name}.norm2`, width);
      linear(`${name}.mlp.fc1`, width, 4 * width);
      linear(`${name}.mlp.fc2`, 4 * width, width);
      tensor(`${name}.ls2.gamma`, width);
    }
    affine(`${encoder}.trunk_norm`, width);
  }
  return {tensors, shardLengths};
}

/** Lengths and tensor offsets for float32 graph views in the released DA3-SMALL layout. */
export function getMultiviewDepthWeightLayout(
  maximumShardBytes = MULTIVIEW_DEPTH_WEIGHT_SHARD_BYTES,
  includeCameraEncoder = false
): MultiviewDepthWeightLayout {
  return planMultiviewDepthWeights(
    MULTIVIEW_DEPTH_ID,
    MULTIVIEW_DEPTH_SMALL,
    maximumShardBytes,
    includeCameraEncoder
  );
}

/**
 * Validate and copy the required DA3-SMALL tensors from caller-supplied safetensors bytes.
 * Set includeCameraEncoder for the camera-conditioned route. Extra tensors are allowed.
 * The returned float32 shards are in the order accepted by GPUImageMultiviewDepth.
 */
export function packMultiviewDepthSafetensors(
  source: ArrayBuffer | Uint8Array,
  maximumShardBytes = MULTIVIEW_DEPTH_WEIGHT_SHARD_BYTES,
  includeCameraEncoder = false
): Float32Array[] {
  return packMultiviewDepthWeightLayout(
    source,
    getMultiviewDepthWeightLayout(maximumShardBytes, includeCameraEncoder)
  );
}

export function packMultiviewDepthWeightLayout(
  source: ArrayBuffer | Uint8Array,
  layout: MultiviewDepthWeightLayout
): Float32Array[] {
  const id = MULTIVIEW_DEPTH_ID;
  const checkpoint = parseNeuralSafetensors(source);
  const required = layout.tensors.map(({name, shape}) => {
    const tensor = checkpoint.tensors.get(name);
    validateRequirement(id, tensor !== undefined, `weights must include tensor ${name}`);
    validateRequirement(
      id,
      tensor.shape.length === shape.length &&
        shape.every((size, axis) => tensor.shape[axis] === size),
      `weights tensor ${name} must have shape [${shape.join(', ')}]`
    );
    validateRequirement(
      id,
      tensor.dtype === 'F32' || tensor.dtype === 'F16' || tensor.dtype === 'BF16',
      `weights tensor ${name} dtype must be F32, F16 or BF16`
    );
    return tensor;
  });
  const shards = layout.shardLengths.map(length => new Float32Array(length));
  for (const [index, {shard, offset}] of layout.tensors.entries()) {
    shards[shard].set(getNeuralSafetensorsFloat32(required[index]), offset);
  }
  return shards;
}
