// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPUMultiCameraAssociation} from './gpu-multi-camera-association';
export type {
  GPUMultiCameraAssociationCamera,
  GPUMultiCameraAssociationOutput,
  GPUMultiCameraAssociationProps
} from './gpu-multi-camera-association';
export {
  getGPUMultiCameraAssociationTrackStateWordCount,
  GPU_MULTI_CAMERA_CALIBRATION_LAYOUT,
  GPU_MULTI_CAMERA_DETECTION_LAYOUT,
  GPU_MULTI_CAMERA_TRACK_LAYOUT,
  GPU_MULTI_CAMERA_VISIBILITY,
  MULTI_CAMERA_MISSING
} from './multi-camera-association-layout';
export {
  getGPUMultiCameraAssociationParameterValues,
  GPU_MULTI_CAMERA_MAXIMUM_CAMERA_COUNT,
  GPU_MULTI_CAMERA_MAXIMUM_DETECTION_COUNT,
  GPU_MULTI_CAMERA_MAXIMUM_EMBEDDING_DIMENSION,
  GPU_MULTI_CAMERA_MAXIMUM_TRACK_COUNT,
  GPU_MULTI_CAMERA_PARAMETER_LAYOUT
} from './multi-camera-association-parameters';
export type {GPUMultiCameraAssociationSettings} from './multi-camera-association-parameters';
