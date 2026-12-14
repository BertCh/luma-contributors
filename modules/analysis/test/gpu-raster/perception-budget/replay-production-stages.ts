// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Texture} from '@luma.gl/core';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPU_PINHOLE_RECORD_LAYOUT,
  packGPUPinholeRecord,
  packGPUPoseRecord,
  pixelEdgeToCentre
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  getGPUDepthReprojectionParameterValues,
  GPUDepthReprojection,
  type GPUDepthReprojectionOutput
} from '../../../src/raster-analysis/depth-reprojection/index';
import {GPUVideoFrameTensor} from '../../../src/raster-analysis/video-frame-tensor/index';
import {CAMERA_STEP, FOCAL_LENGTH} from './perception-replay';
import {REPLAY_TEXTURE_USAGE} from './replay-video-tensor';

export const PRODUCTION_VIDEO_TEXTURE_FORMAT = 'rgba8unorm';

export function addProductionVideoTensor(
  graph: GPUCommandGraph,
  texture: Texture,
  size: readonly [number, number],
  frameStamp: GraphDataView<'uint32'>,
  output: {
    tensor: GraphDataView<'float32'>;
    validity: GraphDataView<'uint32'>;
    status: {complete: GraphDataView<'uint32'>};
    frameIdentity: GraphDataView<'uint32'>;
  }
) {
  const {width, height} = texture;
  const source = graph.createTextureView(
    graph.importTexture(
      {
        id: 'replay-video',
        format: PRODUCTION_VIDEO_TEXTURE_FORMAT,
        width,
        height,
        usage: REPLAY_TEXTURE_USAGE
      },
      texture
    )
  );
  graph.add(
    new GPUVideoFrameTensor({
      id: 'production-video-frame-tensor',
      device: graph.device,
      source: {kind: 'texture', view: source},
      preset: 'custom',
      tensorSize: size,
      resizeMode: 'stretch',
      filter: 'bilinear',
      antialias: false,
      layout: 'NCHW',
      dtype: 'float32',
      frameStamp,
      output
    })
  );
}

export function getReplayPinholeRecord(grid: {width: number; height: number}) {
  return packGPUPinholeRecord({
    fx: FOCAL_LENGTH,
    fy: FOCAL_LENGTH,
    cx: pixelEdgeToCentre(grid.width / 2),
    cy: pixelEdgeToCentre(grid.height / 2)
  });
}

export function getProductionReprojectionParameters(grid: {width: number; height: number}) {
  const pinhole = getReplayPinholeRecord(grid);
  const {fx, fy, cx, cy} = GPU_PINHOLE_RECORD_LAYOUT;
  const intrinsics = {
    fx: pinhole[fx],
    fy: pinhole[fy],
    cx: pinhole[cx],
    cy: pinhole[cy]
  };
  return getGPUDepthReprojectionParameterValues({previous: intrinsics, current: intrinsics});
}

export function getProductionReprojectionTransform(frameIndex: number, sourceFrameIndex: number) {
  // Source camera to current camera, row-major [R | t]. Both optical axes are parallel.
  return packGPUPoseRecord([
    1,
    0,
    0,
    CAMERA_STEP * (sourceFrameIndex - frameIndex),
    0,
    1,
    0,
    0,
    0,
    0,
    1,
    0
  ]);
}

export function getReplayCameraToWorld(frameIndex: number) {
  return getProductionReprojectionTransform(0, frameIndex);
}

export function addProductionDepthReprojection(
  graph: GPUCommandGraph,
  grid: {width: number; height: number},
  input: {depth: GraphDataView<'float32'>; validity: GraphDataView<'uint32'>},
  previousToCurrent: GraphDataView<'float32'>,
  frameGap: GraphDataView<'uint32'>,
  parameters: GraphDataView<'float32'>,
  output: GPUDepthReprojectionOutput
) {
  graph.add(
    new GPUDepthReprojection({
      id: 'production-depth-reprojection',
      grid,
      input: {
        id: 'inferred-depth',
        format: 'float32',
        storage: {kind: 'buffer', values: input.depth},
        validity: input.validity
      },
      parameters,
      previousToCurrent,
      frameGap,
      fillRadius: 0,
      output
    })
  );
}
