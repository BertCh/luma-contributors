// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {SparseReconstruction} from '@luma.gl/graph/gpu-sfm';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {resolveMultiviewDepthCameraConditioning} from './multiview-depth-camera-conditioning';
import {validateMultiviewDepthGrid} from './multiview-depth-parameters';

/**
 * Convert calibrated upstream SfM cameras to the RGB stack's view order and integer pixel centers.
 * Inputs must already use the processed image resolution. The optional positive translation scale
 * converts reconstruction units to caller units without changing the world axes or origin.
 * Only explicitly unregistered images may be missing. Their matrix rows and mask are zero.
 */
export function prepareMultiviewDepthCameras(
  reconstruction: SparseReconstruction & {
    unregisteredImageIds?: readonly string[];
  },
  imageIds: readonly string[],
  grid: {width: number; height: number},
  translationScale = 1
) {
  const id = 'prepareMultiviewDepthCameras';
  const {width, height} = validateMultiviewDepthGrid(id, grid, imageIds.length);
  validateFiniteNumber(id, 'translationScale', translationScale, 2 ** -126);
  validateRequirement(id, new Set(imageIds).size === imageIds.length, 'imageIds must be unique');

  const cameras = new Map(reconstruction.cameras.map(camera => [camera.imageId, camera]));
  const missing = new Set(reconstruction.unregisteredImageIds);
  validateRequirement(
    id,
    cameras.size === reconstruction.cameras.length &&
      reconstruction.cameras.every(camera => !missing.has(camera.imageId)),
    'reconstruction.cameras must have unique registered image IDs'
  );
  const intrinsics = new Float32Array(imageIds.length * 9);
  const extrinsics = new Float32Array(imageIds.length * 12);
  const mask = new Uint32Array(imageIds.length);
  for (const [view, imageId] of imageIds.entries()) {
    const camera = cameras.get(imageId);
    if (!camera) {
      validateRequirement(
        id,
        missing.has(imageId),
        `imageIds[${view}] must identify a registered or explicitly unregistered image`
      );
      continue;
    }
    const [focalX, focalY, centerX, centerY] = camera.intrinsics;
    intrinsics.set([focalX, 0, centerX - 0.5, 0, focalY, centerY - 0.5, 0, 0, 1], view * 9);
    validateRequirement(
      id,
      camera.worldToCamera.length === 12,
      `camera for imageIds[${view}] must supply 12 worldToCamera words`
    );
    for (const [word, value] of camera.worldToCamera.entries()) {
      extrinsics[view * 12 + word] = word % 4 === 3 ? value * translationScale : value;
    }
    mask[view] = 1;
  }
  const cameraConditioning = {intrinsics, extrinsics, mask};
  const {poses} = resolveMultiviewDepthCameraConditioning(
    id,
    cameraConditioning,
    imageIds.length,
    width,
    height
  );
  return {cameraConditioning, cameraPoseValues: poses};
}
