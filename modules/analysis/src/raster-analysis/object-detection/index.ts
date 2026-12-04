// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {GPUImageObjectDetection} from './gpu-image-object-detection';
export type {
  GPUImageObjectDetectionOutput,
  GPUImageObjectDetectionProps
} from './gpu-image-object-detection';
export {GPUImageObjectDetectionOperation} from './gpu-image-object-detection-operation';
export type {ImageObjectDetectionOperationProps} from './gpu-image-object-detection-operation';
export {
  IMAGE_OBJECT_DETECTION_PARAMETER_LENGTH,
  getGPUImageObjectDetectionParameterValues,
  getImageObjectDetectionWeightLayout
} from './object-detection-parameters';
export type {
  ImageObjectDetectionModel,
  ImageObjectDetectionWeightLayout
} from './object-detection-parameters';

export {
  getDFineObjectDetectionHeadWeightLayout,
  GPUDFineObjectDetectionHead,
  GPUDFineObjectDetectionHeadOperation
} from './dfine/index';
export type {
  DFineObjectDetectionHeadModel,
  DFineObjectDetectionHeadOperationProps,
  DFineObjectDetectionHeadWeightLayout,
  GPUDFineObjectDetectionHeadOutput,
  GPUDFineObjectDetectionHeadProps
} from './dfine/index';

export {getGPUDetectionBoxPrompt} from './detection-box-prompt';
