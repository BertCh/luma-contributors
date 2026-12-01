// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatDepth,
  getSplatTileLayout,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_DEPTH_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function buildDepth(
  context: KernelAuditContext,
  overrides: {
    bindingOverflow?: boolean;
    expectedOnly?: boolean;
    width?: number;
    height?: number;
    tileSize?: number;
    maximumTileSplats?: number;
  } = {}
): void {
  const {graph, view, maximumRows} = context;
  const width = overrides.expectedOnly
    ? GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS / 2
    : GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
  // The interleaved walk needs one u32 per pixel per requested product.
  const wordsPerPixel = overrides.expectedOnly ? 1 : 4;
  const height =
    maximumRows(wordsPerPixel * 4) / width + Number(overrides.bindingOverflow ?? false);
  const tileSize = GPU_SPLAT_MAXIMUM_TILE_SIZE;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const rowCount = maximumRows(4 * GPU_SPLAT_FRAME_RECORD_STRIDE);
  const pixels = width * height;
  const raster = () => ({depth: view('float32', pixels), validity: view('uint32', pixels)});
  const depth = context.construct(GPUSplatDepth, {
    frame: {
      cameraKind: 'perspective',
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
        overflow: view('uint32', 1),
        invalidCount: view('uint32', 1)
      }
    },
    scene: {
      positions: view('float32x3', rowCount),
      scales: view('float32x3', rowCount),
      rotations: view('float32x4', rowCount),
      opacities: view('float32', rowCount)
    },
    splatDepth: 'ray-maximum',
    depthKind: 'range',
    maximumTileSplats: overrides.maximumTileSplats ?? GPU_SPLAT_MAXIMUM_TILE_SPLATS,
    parameters: view('float32', GPU_SPLAT_DEPTH_PARAMETER_LENGTH),
    output: {
      expected: raster(),
      ...(overrides.expectedOnly
        ? {}
        : {median: raster(), firstSurface: raster(), maximumWeight: raster()}),
      status: {candidateOverflow: view('uint32', 1), invalidCount: view('uint32', 1)}
    }
  });
  graph.add(depth);
}

/** All depth products at the core binding limit and one refusal above each named cap. */
export const SPLAT_DEPTH_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatDepth',
    name: 'all outputs and core binding maximum with 8192-pixel width',
    build: context => buildDepth(context)
  },
  {
    exportName: 'GPUSplatDepth',
    name: 'width one above 8192',
    build: context => buildDepth(context, {width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatDepth',
    name: 'height one above 8192',
    build: context => buildDepth(context, {height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatDepth',
    name: 'tile edge one above 64',
    build: context => buildDepth(context, {tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1})
  },
  {
    exportName: 'GPUSplatDepth',
    name: 'walk cap one above 65536',
    build: context => buildDepth(context, {maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1})
  },
  {
    exportName: 'GPUSplatDepth',
    name: 'first raster row above the core binding limit',
    build: context => buildDepth(context, {bindingOverflow: true})
  },
  {
    exportName: 'GPUSplatDepth',
    name: 'expected depth alone at the core scratch maximum',
    build: context => buildDepth(context, {expectedOnly: true})
  }
];
