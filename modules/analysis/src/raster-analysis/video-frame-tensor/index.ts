// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPUVideoFrameTensor} from './gpu-video-frame-tensor';
export type {
  GPUVideoFrameTensorOutput,
  GPUVideoFrameTensorProps,
  GPUVideoFrameTextureSource
} from './gpu-video-frame-tensor';
export {
  getGPUVideoFrameTensorIntrinsics,
  getGPUVideoFrameTensorParameterValues,
  getGPUVideoFrameTensorPlan,
  mapGPUVideoFrameTensorPixelToSource,
  MAXIMUM_VIDEO_FRAME_AXIS,
  MAXIMUM_VIDEO_FRAME_DOWNSCALE,
  MAXIMUM_VIDEO_FRAME_ABSOLUTE_MEAN,
  MINIMUM_VIDEO_FRAME_STANDARD_DEVIATION,
  VIDEO_FRAME_CROP_ORIGIN_WORD_COUNT,
  VIDEO_FRAME_CROP_PIXEL_ORIGIN,
  VIDEO_FRAME_TENSOR_PARAMETER_WORD_COUNT
} from './video-frame-tensor-parameters';
export type {
  GPUVideoFrameCropOrigin,
  GPUVideoFrameCropTransform,
  GPUVideoFrameFilter,
  GPUVideoFrameRectangle,
  GPUVideoFrameResizeMode,
  GPUVideoFrameRGB,
  GPUVideoFrameTensorNormalization,
  GPUVideoFrameTensorPlan,
  GPUVideoFrameTensorPreset,
  GPUVideoFrameTensorSettings
} from './video-frame-tensor-parameters';
export {
  getGPUVideoFrameStampWords,
  VIDEO_FRAME_IDENTITY_WORD_COUNT,
  VIDEO_FRAME_STAMP_WORD_COUNT,
  VideoFrameReplaySource
} from './video-frame-replay-source';
export type {
  GPUVideoFrameIdentity,
  GPUVideoFrameStamp,
  VideoFrameReplayEntry,
  VideoFrameReplayInput
} from './video-frame-replay-source';

export {GPUSmolVLMFrameTiles} from './gpu-smolvlm-frame-tiles';
export type {
  GPUSmolVLMFrameTilesOutput,
  GPUSmolVLMFrameTilesProps
} from './gpu-smolvlm-frame-tiles';
export {
  getGPUSmolVLMFramePlan,
  SMOLVLM_FRAME_TILE_SIZE,
  SMOLVLM_MAXIMUM_FRAME_TILE_COUNT
} from './smolvlm-frame-parameters';
export type {GPUSmolVLMFramePlan, GPUSmolVLMFrameTile} from './smolvlm-frame-parameters';

export {getGPUVideoFrameBatchCamera, getGPUVideoFrameRGBBands} from './video-frame-model-views';
