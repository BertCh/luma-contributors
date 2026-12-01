// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSplatTileLayout,
  GPUSplatOrthomosaic,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_ORTHOMOSAIC_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function buildOrthomosaic(
  context: KernelAuditContext,
  overrides: {
    width?: number;
    height?: number;
    tileSize?: number;
    maximumTileSplats?: number;
    bindingLimitExceeded?: boolean;
  } = {}
): void {
  const {graph, view, maximumRows} = context;
  const width = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
  const height = maximumRows(16) / width + Number(Boolean(overrides.bindingLimitExceeded));
  const tileSize = GPU_SPLAT_MAXIMUM_TILE_SIZE;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const rowCount = maximumRows(4 * GPU_SPLAT_FRAME_RECORD_STRIDE);
  const pixels = width * height;
  const mosaic = context.construct(GPUSplatOrthomosaic, {
    frame: {
      cameraKind: 'orthographic',
      width: overrides.width ?? width,
      height: overrides.height ?? height,
      tileSize: overrides.tileSize ?? tileSize,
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
    },
    scene: {colors: view('float32x4', rowCount)},
    premultiplied: true,
    packedColorTransfer: 'srgb',
    parameters: view('float32', GPU_SPLAT_ORTHOMOSAIC_PARAMETER_LENGTH),
    maximumTileSplats: overrides.maximumTileSplats ?? GPU_SPLAT_MAXIMUM_TILE_SPLATS,
    output: {
      colors: view('float32x4', pixels),
      validity: view('uint32', pixels),
      packedColors: view('uint32', pixels),
      status: {candidateOverflow: view('uint32', 1)}
    }
  });
  context.declare(() => graph.add(mosaic));
}

/** Core binding and walk maxima with all orthomosaic features, and named-limit refusals. */
export const SPLAT_ORTHOMOSAIC_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatOrthomosaic',
    name: 'all outputs with core RGBA binding maximum and 8192-pixel width',
    build: context => buildOrthomosaic(context)
  },
  {
    exportName: 'GPUSplatOrthomosaic',
    name: 'width one above 8192',
    build: context => buildOrthomosaic(context, {width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatOrthomosaic',
    name: 'height one above 8192',
    build: context => buildOrthomosaic(context, {height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatOrthomosaic',
    name: 'tile edge one above 64',
    build: context => buildOrthomosaic(context, {tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1})
  },
  {
    exportName: 'GPUSplatOrthomosaic',
    name: 'walk cap one above 65536',
    build: context =>
      buildOrthomosaic(context, {maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1})
  },
  {
    exportName: 'GPUSplatOrthomosaic',
    name: 'one raster row above the core RGBA binding maximum',
    build: context => buildOrthomosaic(context, {bindingLimitExceeded: true})
  }
];
