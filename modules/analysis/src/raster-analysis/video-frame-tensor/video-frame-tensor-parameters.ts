// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  pixelCentreToEdge,
  pixelEdgeToCentre,
  type GPUCameraPixel,
  type GPUPinholeIntrinsics
} from '../../analysis-core/contracts/camera-geometry';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUCameraRigPinholeIntrinsics} from '../camera-rig-frames/camera-rig-frames-parameters';
import {IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE} from '../image-geometry/image-geometry-parameters';
import type {
  GPUModelTensorDtype,
  GPUModelTensorLayout,
  GPUModelTensorSize
} from '../model-tensor/index';
import {MAXIMUM_FLOAT16} from '../model-tensor/model-tensor-parameters';

/** Keeps all image coordinates and filter indexing within the supported GPU storage layout. */
export const MAXIMUM_VIDEO_FRAME_AXIS = 8192;
/** At most 192 nonzero Lanczos coefficients on either axis of one output pixel. */
export const MAXIMUM_VIDEO_FRAME_DOWNSCALE = 32;
export const VIDEO_FRAME_TENSOR_PARAMETER_WORD_COUNT = 7;
export const VIDEO_FRAME_CROP_ORIGIN_WORD_COUNT = 2;
/** The video crop record is the edge-origin boundary of the pixel-centre camera contract. */
export const VIDEO_FRAME_CROP_PIXEL_ORIGIN = 'edge-origin' as const;
export const VIDEO_FRAME_DEFAULT_ID = 'video-frame-tensor';
// Floating filter rows have L1 norm <= 2; leave room for float32 products and sums.
export const VIDEO_FRAME_FILTERED_COLOR_LIMIT = 4.01;
// Together these bounds keep the normalization guard and the pixel division finite in float32.
export const MAXIMUM_VIDEO_FRAME_ABSOLUTE_MEAN = 65504;
export const MINIMUM_VIDEO_FRAME_STANDARD_DEVIATION = 2 ** -16;
export const MAXIMUM_VIDEO_FRAME_FLOAT32 = Math.fround(3.4028234663852886e38);

export type GPUVideoFrameTensorPreset =
  | 'custom'
  | 'moge-2'
  | 'moge-2-raw'
  | 'depth-anything-v2'
  | 'sam'
  | 'sam-2'
  | 'efficienttam'
  | 'efficienttam-live'
  | 'rf-detr'
  | 'dinov2-classification'
  | 'tinyclip'
  | 'smolvlm-single-view'
  | 'florence-2';

export type GPUVideoFrameResizeMode = 'stretch' | 'letterbox' | 'center-crop';
export type GPUVideoFrameFilter = 'bilinear' | 'bicubic' | 'lanczos3';
export type GPUVideoFrameCropOrigin = readonly [left: number, top: number];
export type GPUVideoFrameRGB = readonly [red: number, green: number, blue: number];

/** Rectangle in pixel-edge coordinates, with an exclusive right and bottom edge. */
export type GPUVideoFrameRectangle = Readonly<{
  left: number;
  top: number;
  width: number;
  height: number;
}>;

export type GPUVideoFrameTensorNormalization = {
  /** Channel means in encoded RGB units, where a byte value of 255 is 1. */
  mean?: GPUVideoFrameRGB;
  standardDeviation?: GPUVideoFrameRGB;
  /** Fill in normalized units, shared by all channels. Defaults to zero. */
  fillValue?: number;
};

export type GPUVideoFrameTensorSettings = GPUVideoFrameTensorNormalization & {
  /** Model input profile. Defaults to custom (identity normalization and bilinear stretch). */
  preset?: GPUVideoFrameTensorPreset;
  /** Fixed [width, height] network grid, overriding the preset's default grid. */
  tensorSize?: GPUModelTensorSize;
  /** Enable the checkpoint's 2048-long-edge pass for full-frame SmolVLM single-view input. */
  smolvlmInitialResize?: boolean;
  /** Integer edge-origin crop, applied before resizing and before filter edge handling. */
  sourceCrop?: GPUVideoFrameRectangle;
  /** Overrides the preset's geometry. */
  resizeMode?: GPUVideoFrameResizeMode;
  /** Overrides the preset's filter. */
  filter?: GPUVideoFrameFilter;
  /** Overrides widening and weight renormalization at cropped edges. */
  antialias?: boolean;
  layout?: GPUModelTensorLayout;
  dtype?: GPUModelTensorDtype;
};

export type GPUVideoFrameCropTransform = Readonly<{
  pixelOrigin: typeof VIDEO_FRAME_CROP_PIXEL_ORIGIN;
  sourceCrop: GPUVideoFrameRectangle;
  tensorContent: GPUVideoFrameRectangle;
  /** Source edge = tensor edge * scale + offset. For geometry use the pixel-centre adapters. */
  tensorToSource: readonly [scaleX: number, scaleY: number, offsetX: number, offsetY: number];
}>;

export type GPUVideoFrameTensorPlan = Readonly<{
  preset: GPUVideoFrameTensorPreset;
  sourceSize: GPUModelTensorSize;
  tensorSize: GPUModelTensorSize;
  inputShape: readonly [batch: 1, number, number, number];
  /** Length of the packed tensor, in uint32-sized storage words. */
  tensorWordCount: number;
  layout: GPUModelTensorLayout;
  dtype: GPUModelTensorDtype;
  filter: GPUVideoFrameFilter;
  antialias: boolean;
  /** True when resize rounds and clips to RGB bytes after each separable pass. */
  byteResize: boolean;
  cropTransform: GPUVideoFrameCropTransform;
  /** Aspect-preserving byte resize before the final single-view stretch, when enabled. */
  initialResizeSize?: GPUModelTensorSize;
  /** Virtual resized grid before extracting the center crop or surrounding it with padding. */
  resizedSize: GPUModelTensorSize;
  /** First retained pixel in resizedSize, in [column, row] order. */
  resizedOrigin: readonly [number, number];
}>;

const ZERO_RGB = Object.freeze([0, 0, 0] as const);
const UNIT_RGB = Object.freeze([1, 1, 1] as const);
const HALF_RGB = Object.freeze([0.5, 0.5, 0.5] as const);
const IMAGENET_MEAN = Object.freeze([0.485, 0.456, 0.406] as const);
const IMAGENET_DEVIATION = Object.freeze([0.229, 0.224, 0.225] as const);
const CLIP_MEAN = Object.freeze([0.48145466, 0.4578275, 0.40821073] as const);
const CLIP_DEVIATION = Object.freeze([0.26862954, 0.26130258, 0.27577711] as const);
export const SMOLVLM_LONGEST_EDGE = 2048;
const PATCH_SIZE = 14;
const MOGE_DEFAULT_TOKEN_COUNT = 3600;

type VideoPreset = {
  side?: number;
  mode: GPUVideoFrameResizeMode;
  filter: GPUVideoFrameFilter;
  antialias: boolean;
  byteResize?: boolean;
  mean?: GPUVideoFrameRGB;
  deviation?: GPUVideoFrameRGB;
};

const STRETCH_LINEAR = {mode: 'stretch', filter: 'bilinear', antialias: false} as const;
const IMAGENET = {mean: IMAGENET_MEAN, deviation: IMAGENET_DEVIATION};
const VIDEO_PRESETS: Record<GPUVideoFrameTensorPreset, VideoPreset> = {
  custom: STRETCH_LINEAR,
  'moge-2': {...STRETCH_LINEAR, ...IMAGENET, antialias: true},
  'moge-2-raw': {...STRETCH_LINEAR, antialias: true},
  'depth-anything-v2': {...STRETCH_LINEAR, ...IMAGENET, filter: 'bicubic', side: 518},
  sam: {
    ...IMAGENET,
    mode: 'letterbox',
    filter: 'bilinear',
    antialias: true,
    byteResize: true,
    side: 1024
  },
  'sam-2': {...STRETCH_LINEAR, ...IMAGENET, antialias: true, side: 1024},
  efficienttam: {...STRETCH_LINEAR, ...IMAGENET, antialias: true, side: 512},
  'efficienttam-live': {...STRETCH_LINEAR, ...IMAGENET, side: 512},
  'rf-detr': {...STRETCH_LINEAR, ...IMAGENET, side: 384},
  'dinov2-classification': {
    ...IMAGENET,
    mode: 'center-crop',
    filter: 'bicubic',
    antialias: true,
    byteResize: true,
    side: 224
  },
  tinyclip: {
    mean: CLIP_MEAN,
    deviation: CLIP_DEVIATION,
    mode: 'center-crop',
    filter: 'bicubic',
    antialias: true,
    byteResize: true,
    side: 224
  },
  'florence-2': {
    ...IMAGENET,
    mode: 'stretch',
    filter: 'bicubic',
    antialias: true,
    byteResize: true,
    side: 768
  },
  'smolvlm-single-view': {
    mode: 'stretch',
    filter: 'lanczos3',
    antialias: true,
    byteResize: true,
    mean: HALF_RGB,
    deviation: HALF_RGB,
    side: 512
  }
};

/** Map a tensor pixel centre into source pixel-centre coordinates for SP geometry consumers. */
export function mapGPUVideoFrameTensorPixelToSource(
  transform: GPUVideoFrameCropTransform,
  [column, row]: GPUCameraPixel
): GPUCameraPixel {
  const [scaleX, scaleY, offsetX, offsetY] = transform.tensorToSource;
  return [
    pixelEdgeToCentre(pixelCentreToEdge(column) * scaleX + offsetX),
    pixelEdgeToCentre(pixelCentreToEdge(row) * scaleY + offsetY)
  ];
}

/** Express source pinhole calibration on the resized tensor grid, in integer pixel centres. */
export function getGPUVideoFrameTensorIntrinsics(
  transform: GPUVideoFrameCropTransform,
  sourceIntrinsics: GPUPinholeIntrinsics | GPUCameraRigPinholeIntrinsics
): GPUPinholeIntrinsics {
  const [scaleX, scaleY, offsetX, offsetY] = transform.tensorToSource;
  const {fx, fy, cx, cy} =
    'fx' in sourceIntrinsics
      ? sourceIntrinsics
      : {
          fx: sourceIntrinsics[0],
          fy: sourceIntrinsics[1],
          cx: sourceIntrinsics[2],
          cy: sourceIntrinsics[3]
        };
  return {
    fx: fx / scaleX,
    fy: fy / scaleY,
    cx: pixelEdgeToCentre((pixelCentreToEdge(cx) - offsetX) / scaleX),
    cy: pixelEdgeToCentre((pixelCentreToEdge(cy) - offsetY) / scaleY)
  };
}

/** Plan allocation sizes and the image coordinate transform without a graph or device. */
export function getGPUVideoFrameTensorPlan(
  sourceSize: GPUModelTensorSize,
  settings: GPUVideoFrameTensorSettings = {},
  id: string = VIDEO_FRAME_DEFAULT_ID
): GPUVideoFrameTensorPlan {
  return planVideoFrameTensor(id, sourceSize, settings);
}

export function getSmolVLMInitialResizeSize([
  width,
  height
]: GPUModelTensorSize): GPUModelTensorSize {
  const wide = width >= height;
  const aspect = width / height;
  const shortEdge = Math.floor(
    wide ? SMOLVLM_LONGEST_EDGE / aspect : SMOLVLM_LONGEST_EDGE * aspect
  );
  const evenShortEdge = Math.max(1, shortEdge + (shortEdge % 2));
  return Object.freeze(
    wide ? [SMOLVLM_LONGEST_EDGE, evenShortEdge] : [evenShortEdge, SMOLVLM_LONGEST_EDGE]
  );
}

export function planVideoFrameTensor(
  id: string,
  sourceDimensions: GPUModelTensorSize,
  settings: GPUVideoFrameTensorSettings
): GPUVideoFrameTensorPlan {
  const sourceSize = captureVideoFrameSize(id, 'sourceSize', sourceDimensions);
  const {
    preset = 'custom',
    sourceCrop = {left: 0, top: 0, width: sourceSize[0], height: sourceSize[1]},
    layout = 'NCHW',
    dtype = 'float32'
  } = settings;
  const profile = getVideoPreset(id, preset);
  const {
    resizeMode = profile.mode,
    filter = profile.filter,
    antialias = profile.antialias
  } = settings;
  validateRequirement(id, layout === 'NCHW' || layout === 'NHWC', 'layout must be NCHW or NHWC');
  validateRequirement(
    id,
    dtype === 'float32' || dtype === 'float16',
    'dtype must be float32 or float16'
  );
  validateRequirement(
    id,
    resizeMode === 'stretch' || resizeMode === 'letterbox' || resizeMode === 'center-crop',
    'resizeMode must be stretch, letterbox or center-crop'
  );
  validateRequirement(
    id,
    filter === 'bilinear' || filter === 'bicubic' || filter === 'lanczos3',
    'filter must be bilinear, bicubic or lanczos3'
  );
  validateRequirement(id, typeof antialias === 'boolean', 'antialias must be a boolean');
  validateRequirement(
    id,
    Boolean(sourceCrop),
    'sourceCrop must supply left, top, width and height'
  );
  const {left, top, width, height} = sourceCrop;
  validateCapacity(id, 'sourceCrop.left', left, 0, sourceSize[0] - 1);
  validateCapacity(id, 'sourceCrop.top', top, 0, sourceSize[1] - 1);
  validateCapacity(id, 'sourceCrop.width', width, 1, sourceSize[0] - left);
  validateCapacity(id, 'sourceCrop.height', height, 1, sourceSize[1] - top);

  const {smolvlmInitialResize} = settings;
  validateRequirement(
    id,
    smolvlmInitialResize === undefined || typeof smolvlmInitialResize === 'boolean',
    'smolvlmInitialResize must be a boolean'
  );
  if (smolvlmInitialResize) {
    validateRequirement(
      id,
      preset === 'smolvlm-single-view',
      'smolvlmInitialResize requires the smolvlm-single-view preset'
    );
    validateRequirement(
      id,
      width === sourceSize[0] && height === sourceSize[1],
      'smolvlmInitialResize requires the full source'
    );
    validateRequirement(
      id,
      resizeMode === 'stretch',
      'smolvlmInitialResize requires resizeMode stretch'
    );
  }
  const initialResizeSize = smolvlmInitialResize
    ? getSmolVLMInitialResizeSize(sourceSize)
    : undefined;
  const tensorSize = captureVideoFrameSize(
    id,
    'tensorSize',
    settings.tensorSize ?? getDefaultSize(preset, profile, width, height)
  );
  const [tensorWidth, tensorHeight] = tensorSize;
  if (preset === 'moge-2-raw') {
    validateCapacity(id, 'tensorSize.width', tensorWidth, 1, IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE);
    validateCapacity(id, 'tensorSize.height', tensorHeight, 1, IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE);
  }
  let contentLeft = 0;
  let contentTop = 0;
  let contentWidth = tensorWidth;
  let contentHeight = tensorHeight;
  let resizedWidth = tensorWidth;
  let resizedHeight = tensorHeight;
  let resizedLeft = 0;
  let resizedTop = 0;
  if (resizeMode === 'letterbox') {
    const fitWidth = tensorWidth * height <= tensorHeight * width;
    const scaleNumerator = fitWidth ? tensorWidth : tensorHeight;
    const scaleDenominator = fitWidth ? width : height;
    resizedWidth = contentWidth = Math.max(
      1,
      Math.round((width * scaleNumerator) / scaleDenominator)
    );
    resizedHeight = contentHeight = Math.max(
      1,
      Math.round((height * scaleNumerator) / scaleDenominator)
    );
    if (preset !== 'sam') {
      contentLeft = Math.floor((tensorWidth - contentWidth) / 2);
      contentTop = Math.floor((tensorHeight - contentHeight) / 2);
    }
  } else if (resizeMode === 'center-crop') {
    // DINOv2 classification eval resizes the short edge to 256 before the default 224 crop.
    const coverWidth = tensorWidth * height >= tensorHeight * width;
    const scaleNumerator =
      (coverWidth ? tensorWidth : tensorHeight) * (preset === 'dinov2-classification' ? 8 : 1);
    const scaleDenominator =
      (coverWidth ? width : height) * (preset === 'dinov2-classification' ? 7 : 1);
    resizedWidth = Math.floor((width * scaleNumerator) / scaleDenominator);
    resizedHeight = Math.floor((height * scaleNumerator) / scaleDenominator);
    resizedLeft = roundHalfEven((resizedWidth - tensorWidth) / 2);
    resizedTop = roundHalfEven((resizedHeight - tensorHeight) / 2);
  }
  const scaleX = width / resizedWidth;
  const scaleY = height / resizedHeight;
  if (antialias) {
    validateFiniteNumber(
      id,
      'sourceCrop.width / resized width',
      (initialResizeSize?.[0] ?? width) / resizedWidth,
      0,
      MAXIMUM_VIDEO_FRAME_DOWNSCALE
    );
    validateFiniteNumber(
      id,
      'sourceCrop.height / resized height',
      (initialResizeSize?.[1] ?? height) / resizedHeight,
      0,
      MAXIMUM_VIDEO_FRAME_DOWNSCALE
    );
  }
  const pixelCount = tensorWidth * tensorHeight;
  return Object.freeze({
    preset,
    sourceSize,
    tensorSize,
    inputShape: Object.freeze(
      layout === 'NCHW'
        ? ([1, 3, tensorHeight, tensorWidth] as const)
        : ([1, tensorHeight, tensorWidth, 3] as const)
    ),
    tensorWordCount: dtype === 'float32' ? 3 * pixelCount : Math.ceil((3 * pixelCount) / 2),
    layout,
    dtype,
    filter,
    antialias,
    byteResize: profile.byteResize ?? false,
    cropTransform: Object.freeze({
      pixelOrigin: VIDEO_FRAME_CROP_PIXEL_ORIGIN,
      sourceCrop: Object.freeze({left, top, width, height}),
      tensorContent: Object.freeze({
        left: contentLeft,
        top: contentTop,
        width: contentWidth,
        height: contentHeight
      }),
      tensorToSource: Object.freeze([
        scaleX,
        scaleY,
        left + (resizedLeft - contentLeft) * scaleX,
        top + (resizedTop - contentTop) * scaleY
      ] as const)
    }),
    ...(initialResizeSize ? {initialResizeSize} : {}),
    resizedSize: Object.freeze([resizedWidth, resizedHeight] as const),
    resizedOrigin: Object.freeze([resizedLeft, resizedTop] as const)
  });
}

/** Pack the seven replay parameters: mean RGB, standard deviation RGB, normalized fill. */
export function getGPUVideoFrameTensorParameterValues(
  settings: GPUVideoFrameTensorNormalization &
    Pick<GPUVideoFrameTensorSettings, 'preset' | 'dtype'> = {},
  id: string = VIDEO_FRAME_DEFAULT_ID
): Float32Array {
  return packVideoFrameTensorParameters(id, settings);
}

export function packVideoFrameTensorParameters(
  id: string,
  settings: GPUVideoFrameTensorNormalization & Pick<GPUVideoFrameTensorSettings, 'preset' | 'dtype'>
): Float32Array {
  const profile = getVideoPreset(id, settings.preset ?? 'custom');
  const {
    mean = profile.mean ?? ZERO_RGB,
    standardDeviation = profile.deviation ?? UNIT_RGB,
    fillValue = 0,
    dtype = 'float32'
  } = settings;
  validateRequirement(
    id,
    dtype === 'float32' || dtype === 'float16',
    'dtype must be float32 or float16'
  );
  const limit = dtype === 'float16' ? MAXIMUM_FLOAT16 : MAXIMUM_VIDEO_FRAME_FLOAT32;
  validateRequirement(
    id,
    Array.isArray(mean) && mean.length === 3,
    'mean must have three RGB values'
  );
  validateRequirement(
    id,
    Array.isArray(standardDeviation) && standardDeviation.length === 3,
    'standardDeviation must have three RGB values'
  );
  // Index each caller value once. The arrays may expose accessors.
  const means = [mean[0], mean[1], mean[2]];
  const deviations = [standardDeviation[0], standardDeviation[1], standardDeviation[2]];
  for (let channel = 0; channel < 3; channel++) {
    validateFiniteNumber(
      id,
      `mean[${channel}]`,
      means[channel],
      -MAXIMUM_VIDEO_FRAME_ABSOLUTE_MEAN,
      MAXIMUM_VIDEO_FRAME_ABSOLUTE_MEAN
    );
    validateFiniteNumber(
      id,
      `standardDeviation[${channel}]`,
      deviations[channel],
      MINIMUM_VIDEO_FRAME_STANDARD_DEVIATION
    );
    const encodedMean = Math.fround(means[channel]);
    const encodedDeviation = Math.fround(deviations[channel]);
    validateFiniteNumber(
      id,
      `mean[${channel}] and standardDeviation[${channel}] normalized magnitude`,
      Math.fround(Math.abs(encodedMean) + Math.fround(VIDEO_FRAME_FILTERED_COLOR_LIMIT)) /
        encodedDeviation,
      0,
      limit
    );
  }
  validateFiniteNumber(id, 'fillValue', fillValue, -limit, limit);
  return new Float32Array([...means, ...deviations, fillValue]);
}

function getVideoPreset(id: string, preset: GPUVideoFrameTensorPreset): VideoPreset {
  validateRequirement(
    id,
    Object.hasOwn(VIDEO_PRESETS, preset),
    'preset must name a supported video frame tensor preset'
  );
  return VIDEO_PRESETS[preset];
}

export function captureVideoFrameSize(
  id: string,
  name: string,
  size: GPUModelTensorSize
): GPUModelTensorSize {
  validateRequirement(
    id,
    Array.isArray(size) && size.length === 2,
    `${name} must be [width, height]`
  );
  const [width, height] = size;
  validateCapacity(id, `${name}.width`, width, 1, MAXIMUM_VIDEO_FRAME_AXIS);
  validateCapacity(id, `${name}.height`, height, 1, MAXIMUM_VIDEO_FRAME_AXIS);
  return Object.freeze([width, height] as const);
}

function getDefaultSize(
  preset: GPUVideoFrameTensorPreset,
  profile: VideoPreset,
  width: number,
  height: number
): GPUModelTensorSize {
  if (preset === 'moge-2-raw') {
    const longest = Math.max(width, height);
    if (longest <= IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE) return [width, height];
    return [
      Math.max(1, Math.round((width * IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE) / longest)),
      Math.max(1, Math.round((height * IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE) / longest))
    ];
  }
  if (preset === 'moge-2') {
    const aspect = width / height;
    return [
      PATCH_SIZE * Math.max(1, roundHalfEven(Math.sqrt(MOGE_DEFAULT_TOKEN_COUNT * aspect))),
      PATCH_SIZE * Math.max(1, roundHalfEven(Math.sqrt(MOGE_DEFAULT_TOKEN_COUNT / aspect)))
    ];
  }
  const side = profile.side;
  if (side === undefined) return [width, height];
  if (preset === 'depth-anything-v2') {
    const shortEdge = Math.min(width, height);
    const minimumPatches = side / PATCH_SIZE;
    return [
      PATCH_SIZE * Math.max(minimumPatches, roundHalfEven((width * minimumPatches) / shortEdge)),
      PATCH_SIZE * Math.max(minimumPatches, roundHalfEven((height * minimumPatches) / shortEdge))
    ];
  }
  return [side, side];
}

function roundHalfEven(value: number): number {
  const lower = Math.floor(value);
  return value - lower === 0.5 ? lower + (lower % 2) : Math.round(value);
}
