// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  estimateMultiViewReconstruction,
  refineSparseReconstruction,
  type ImageLocation,
  type ImagePairMatches,
  type SparseReconstruction
} from '@luma.gl/graph/gpu-sfm';
import {expect, it} from 'vitest';
import {
  packMultiviewDepthCameraPoses,
  prepareMultiviewDepthCameras
} from '../../../src/raster-analysis/multiview-depth/index';

const GRID = {width: 336, height: 252};

it('conditions depth in RGB order from calibrated matches, retaining an unregistered view', () => {
  const cameras = ['first', 'second', 'third', 'absent'].map(imageId => ({
    imageId,
    intrinsics: [220, 224, 168, 126] as const
  }));
  const landmarks = Array.from({length: 32}, (_, row) => [
    Math.sin(row * 1.7),
    Math.cos(row * 2.3),
    4 + Math.sin(row)
  ]);
  const pixels = [0, 1, -0.5].map(center =>
    landmarks.map(
      ([x, y, z]): ImageLocation => [168 + (220 * (x - center)) / z, 126 + (224 * y) / z]
    )
  );
  const pairs = [1, 2].map(
    (right): ImagePairMatches => ({
      imageIds: ['first', cameras[right].imageId],
      matches: pixels[0].map((pixel, row) => [pixel, pixels[right][row]])
    })
  );
  const seed = estimateMultiViewReconstruction(cameras, pairs);
  const {reconstruction} = refineSparseReconstruction(seed);
  expect(reconstruction.points).toHaveLength(landmarks.length);
  expect(seed.unregisteredImageIds).toEqual(['absent']);

  const {cameraConditioning, cameraPoseValues} = prepareMultiviewDepthCameras(
    {...reconstruction, unregisteredImageIds: seed.unregisteredImageIds},
    ['third', 'absent', 'second', 'first'],
    GRID,
    2
  );
  expect([...cameraConditioning.mask]).toEqual([1, 0, 1, 1]);
  expect([...cameraConditioning.intrinsics.slice(0, 9)]).toEqual([
    220, 0, 167.5, 0, 224, 125.5, 0, 0, 1
  ]);
  expect(cameraConditioning.extrinsics.slice(12, 24)).toEqual(new Float32Array(12));
  expect(cameraPoseValues).toEqual(packMultiviewDepthCameraPoses(cameraConditioning, GRID, 4));
  expect(cameraPoseValues).toHaveLength(27);
  expect(cameraPoseValues[0]).toBeCloseTo(-1);
  expect(cameraPoseValues[9]).toBeCloseTo(2);
  expect(cameraPoseValues[18]).toBeCloseTo(0);
});

it('scales only translation, preserves world-to-camera rotation and rejects ambiguous IDs', () => {
  const model: SparseReconstruction = {
    cameras: [
      {
        imageId: 'side',
        intrinsics: [220, 224, 161, 135],
        worldToCamera: [0, -1, 0, 3, 1, 0, 0, -2, 0, 0, 1, 4]
      }
    ],
    points: []
  };
  const {cameraConditioning, cameraPoseValues} = prepareMultiviewDepthCameras(
    model,
    ['side'],
    GRID,
    0.5
  );
  expect([...cameraConditioning.extrinsics]).toEqual([0, -1, 0, 1.5, 1, 0, 0, -1, 0, 0, 1, 2]);
  expect([...cameraPoseValues.slice(0, 3)]).toEqual([1, 1.5, -2]);
  expect(model.cameras[0].worldToCamera[3]).toBe(3);
  expect(() => prepareMultiviewDepthCameras(model, ['other'], GRID)).toThrow(/imageIds\[0\]/);
  expect(() => prepareMultiviewDepthCameras(model, ['side', 'side'], GRID)).toThrow(/unique/);
  expect(() => prepareMultiviewDepthCameras(model, ['side'], GRID, 0)).toThrow(/translationScale/);
  expect(() =>
    prepareMultiviewDepthCameras({...model, unregisteredImageIds: ['side']}, ['side'], GRID)
  ).toThrow(/registered image IDs/);
  model.cameras[0].worldToCamera[0] = 1;
  expect(() => prepareMultiviewDepthCameras(model, ['side'], GRID)).toThrow(/rotation/);
});
