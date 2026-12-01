// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatContribution,
  getSplatTileLayout,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_CONTRIBUTION_MAXIMUM_FRAME_COUNT,
  GPU_SPLAT_CONTRIBUTION_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  type GPUSplatFramePort
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

type Overrides = {
  width?: number;
  height?: number;
  tileSize?: number;
  maximumTileSplats?: number;
  extraFrame?: boolean;
  extraPixel?: boolean;
  extraRow?: boolean;
};

function buildContribution(context: KernelAuditContext, overrides: Overrides = {}): void {
  const {graph, view, maximumRows} = context;
  const width = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
  const height = width;
  const tileSize = GPU_SPLAT_MAXIMUM_TILE_SIZE;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const rowCount =
    maximumRows(4 * GPU_SPLAT_FRAME_RECORD_STRIDE) + Number(Boolean(overrides.extraRow));
  const frame: GPUSplatFramePort = {
    cameraKind: 'perspective',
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
      precisionCullCount: view('uint32', 1),
      overflow: view('uint32', 1)
    }
  };
  // Reuse one maximal port to model repeated coverage by the same station without reserving
  // fake buffers per frame. Shorten the final image by the smallest possible axis increment
  // that can get a batch of 64 maximal shapes below the uint32 ceiling.
  const additionalFrames = Array.from(
    {length: GPU_SPLAT_CONTRIBUTION_MAXIMUM_FRAME_COUNT - 1},
    () => frame
  );
  if (!overrides.extraPixel)
    additionalFrames[additionalFrames.length - 1] = {...frame, height: height - 1};
  if (overrides.extraFrame) additionalFrames.push(frame);
  graph.add(
    context.construct(GPUSplatContribution, {
      frame: {
        ...frame,
        width: overrides.width ?? width,
        height: overrides.height ?? height,
        tileSize: overrides.tileSize ?? tileSize
      },
      additionalFrames,
      accumulate: true,
      scene: {
        positions: view('float32x3', rowCount),
        scales: view('float32x3', rowCount),
        rotations: view('float32x4', rowCount),
        opacities: view('float32', rowCount),
        mask: view('uint32', rowCount)
      },
      parameters: view('float32', GPU_SPLAT_CONTRIBUTION_PARAMETER_LENGTH),
      maximumTileSplats: overrides.maximumTileSplats ?? GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      output: {
        weights: view('float32', rowCount),
        pixelCounts: view('uint32', rowCount),
        maximumWeights: view('float32', rowCount),
        mask: view('uint32', rowCount),
        status: {keptCount: view('uint32', 1), candidateOverflow: view('uint32', 1)}
      }
    })
  );
}

/** Maximal core-binding contribution batch and construction refusals above each cap. */
export const SPLAT_CONTRIBUTION_CASES: KernelAuditCase[] = [
  {
    name: 'core binding maximum and 64 frames',
    build: (context: KernelAuditContext) => buildContribution(context)
  },
  {
    name: 'width one above 8192',
    build: (context: KernelAuditContext) => buildContribution(context, {width: 8193})
  },
  {
    name: 'height one above 8192',
    build: (context: KernelAuditContext) => buildContribution(context, {height: 8193})
  },
  {
    name: 'tile edge one above 64',
    build: (context: KernelAuditContext) => buildContribution(context, {tileSize: 65})
  },
  {
    name: 'walk cap one above 65536',
    build: (context: KernelAuditContext) => buildContribution(context, {maximumTileSplats: 65537})
  },
  {
    name: 'frame count one above 64',
    build: (context: KernelAuditContext) => buildContribution(context, {extraFrame: true})
  },
  {
    name: 'term count one above uint32',
    build: (context: KernelAuditContext) => buildContribution(context, {extraPixel: true})
  },
  {
    name: 'row count one above core frame binding',
    build: (context: KernelAuditContext) => buildContribution(context, {extraRow: true})
  }
].map(entry => ({...entry, exportName: 'GPUSplatContribution'}));
