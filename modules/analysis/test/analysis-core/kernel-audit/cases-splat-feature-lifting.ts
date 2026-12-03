// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSplatTileLayout,
  GPUSplatFeatureLifting,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT,
  GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_VIEW_COUNT,
  GPU_SPLAT_FEATURE_LIFTING_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  type GPUSplatFramePort
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function makeFrame(
  {view, maximumRows}: KernelAuditContext,
  width: number,
  height: number,
  rowCount: number
): GPUSplatFramePort {
  const tileSize = GPU_SPLAT_MAXIMUM_TILE_SIZE;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  return {
    cameraKind: 'orthographic',
    width,
    height,
    tileSize,
    rowCount,
    records: view('float32', rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE),
    tileOffsets: view('uint32', tileCount + 1),
    sceneRows: view('uint32', maximumRows(4)),
    cameraParameters: view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
    status: {
      count: view('uint32', 1),
      requiredCount: view('uint32', 1),
      overflow: view('uint32', 1),
      precisionCullCount: view('uint32', 1)
    }
  };
}

function makeOutput({view}: KernelAuditContext, rowCount: number) {
  return {
    weightSum: view('float32', rowCount),
    scores: view('float32', rowCount),
    labels: view('uint32', rowCount),
    validity: view('uint32', rowCount),
    status: {
      candidateOverflow: view('uint32', 1),
      precisionCullCount: view('uint32', 1),
      inputIncomplete: view('uint32', 1),
      complete: view('uint32', 1),
      approximation: view('uint32', 1)
    }
  };
}

export const SPLAT_FEATURE_LIFTING_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatFeatureLifting',
    name: 'maximum feature width with binding-limited images and accumulator',
    build: context => {
      const {graph, view, maximumRows} = context;
      const featureCount = GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_FEATURE_COUNT;
      const width = 256;
      const height = Math.floor(maximumRows(4 * featureCount) / width);
      const rowCount = Math.floor((maximumRows(4) - 1) / (3 * (featureCount + 1)));
      const frame = makeFrame(context, width, height, rowCount);
      graph.add(
        new GPUSplatFeatureLifting({
          mode: 'feature',
          featureCount,
          views: [
            {
              frame,
              values: view('float32', width * height * featureCount),
              validity: view('uint32', width * height),
              status: {complete: view('uint32', 1)}
            }
          ],
          query: view('float32', featureCount),
          parameters: view('float32', GPU_SPLAT_FEATURE_LIFTING_PARAMETER_LENGTH),
          maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS,
          output: {...makeOutput(context, rowCount), mean: view('float32', rowCount * featureCount)}
        })
      );
    }
  },
  {
    exportName: 'GPUSplatFeatureLifting',
    name: 'maximum view count with binary masks and float32 logits',
    build: context => {
      const {graph, view, maximumRows} = context;
      const width = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
      const height = Math.floor(maximumRows(4) / width);
      const rowCount = maximumRows(4 * GPU_SPLAT_FRAME_RECORD_STRIDE);
      const frame = makeFrame(context, width, height, rowCount);
      const validity = view('uint32', width * height);
      const status = {complete: view('uint32', 1)};
      const binaryMask = {frame, values: view('uint32', width * height), validity, status};
      const logitMask = {frame, values: view('float32', width * height), validity, status};
      graph.add(
        new GPUSplatFeatureLifting({
          mode: 'mask',
          views: Array.from({length: GPU_SPLAT_FEATURE_LIFTING_MAXIMUM_VIEW_COUNT}, (_, index) =>
            index % 2 === 0 ? binaryMask : logitMask
          ),
          maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS,
          output: makeOutput(context, rowCount)
        })
      );
    }
  }
];
