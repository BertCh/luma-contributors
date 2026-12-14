// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPU_FRAME_STAMP_LAYOUT} from '../../analysis-core/contracts/camera-geometry';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUModelTensorInputOutput} from '../model-tensor/index';
import {
  validateModelTensorResources,
  validateModelTensorView
} from '../model-tensor/model-tensor-kernels';
import {captureVideoFrameSize, type GPUVideoFrameTensorPlan} from './video-frame-tensor-parameters';

type FramePlan = Pick<GPUVideoFrameTensorPlan, 'tensorSize' | 'layout' | 'dtype'>;
type FloatFrame = GPUModelTensorInputOutput & {tensor: GraphDataView<'float32'>};
type CameraBatch = Pick<GPUModelTensorInputOutput, 'tensor' | 'validity'> & {
  cameraValidity: GraphDataView<'uint32'>;
  frameStamps?: GraphDataView<'uint32'>;
};
const WORD_BYTES = Uint32Array.BYTES_PER_ELEMENT;

function getPlanPixelCount(id: string, plan: FramePlan): number {
  validateRequirement(
    id,
    plan?.layout === 'NCHW' && plan.dtype === 'float32',
    'plan must have NCHW layout and float32 dtype'
  );
  const [width, height] = captureVideoFrameSize(id, 'plan.tensorSize', plan.tensorSize);
  return width * height;
}

/**
 * Makes zero-copy views over one camera from GPUCameraRigFrames.
 * The per-camera certificate reports successful preprocessing of the selected camera.
 * Pixel validity still identifies padding. The whole-batch certificate is independent.
 */
export function getGPUVideoFrameBatchCamera<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  batch: CameraBatch,
  plan: FramePlan,
  cameraIndex: number,
  id = 'video-frame-batch-camera'
): Readonly<{image: FloatFrame; frameStamp?: GraphDataView<'uint32'>}> {
  const pixelCount = getPlanPixelCount(id, plan);
  validateRequirement(
    id,
    Boolean(batch?.cameraValidity),
    'batch.cameraValidity must supply one word per camera'
  );
  const {tensor, validity, cameraValidity, frameStamps} = batch;
  const cameraCount = cameraValidity.length;
  validateCapacity(id, 'cameraIndex', cameraIndex, 0, cameraCount - 1);
  validateModelTensorView(id, 'batch.tensor', tensor, 'float32', 3 * pixelCount * cameraCount);
  validateModelTensorView(id, 'batch.validity', validity, 'uint32', pixelCount * cameraCount);
  validateModelTensorView(id, 'batch.cameraValidity', cameraValidity, 'uint32', cameraCount);
  const stampWords = GPU_FRAME_STAMP_LAYOUT.wordCount;
  if (frameStamps !== undefined) {
    validateModelTensorView(
      id,
      'batch.frameStamps',
      frameStamps,
      'uint32',
      stampWords * cameraCount
    );
  }
  validateModelTensorResources(
    id,
    graph.device,
    graph,
    {tensor, validity, cameraValidity, frameStamps},
    {}
  );
  const cameraSlice = <Format extends 'float32' | 'uint32'>(
    view: GraphDataView,
    format: Format,
    length: number
  ) =>
    graph.createDataView(view.buffer, {
      format,
      length,
      byteOffset: view.byteOffset + cameraIndex * length * WORD_BYTES
    });
  return {
    image: {
      tensor: cameraSlice(tensor, 'float32', 3 * pixelCount),
      validity: cameraSlice(validity, 'uint32', pixelCount),
      status: {complete: cameraSlice(cameraValidity, 'uint32', 1)}
    },
    frameStamp: frameStamps && cameraSlice(frameStamps, 'uint32', stampWords)
  };
}

/**
 * Adapts a raw planar RGB video tensor to legacy raster-band model inputs. Caller selects the
 * consumer's units and grid at preprocessing. Use producer validity that already encodes outright
 * failure (GPUVideoFrameTensor or GPUCameraRigFrames). This adapter adds no normalization.
 */
export function getGPUVideoFrameRGBBands<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  image: Pick<GPUModelTensorInputOutput, 'tensor' | 'validity'>,
  plan: FramePlan,
  id = 'video-frame-rgb-bands'
) {
  const pixelCount = getPlanPixelCount(id, plan);
  validateRequirement(id, Boolean(image), 'image must supply tensor and validity');
  const {tensor, validity} = image;
  validateModelTensorView(id, 'image.tensor', tensor, 'float32', 3 * pixelCount);
  validateModelTensorView(id, 'image.validity', validity, 'uint32', pixelCount);
  validateModelTensorResources(id, graph.device, graph, {tensor, validity}, {});
  const band = (name: string, channel: number) => {
    const values = graph.createDataView(tensor.buffer, {
      format: 'float32',
      length: pixelCount,
      byteOffset: tensor.byteOffset + channel * pixelCount * WORD_BYTES
    });
    return {id: name, format: 'float32', storage: {kind: 'buffer', values}, validity} as const;
  };
  return [band('red', 0), band('green', 1), band('blue', 2)] as const;
}
