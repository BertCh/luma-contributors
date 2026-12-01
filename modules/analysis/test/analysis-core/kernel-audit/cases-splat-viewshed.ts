// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatViewshed,
  getSplatTileLayout,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_VIEWSHED_MAXIMUM_TARGET_COUNT,
  GPU_SPLAT_VIEWSHED_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function buildViewshed(
  context: KernelAuditContext,
  overrides: {
    targetCount?: number;
    width?: number;
    height?: number;
    tileSize?: number;
    rowCount?: number;
    maximumTileSplats?: number;
  } = {}
): void {
  const {graph, view, maximumRows} = context;
  const width = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
  const height = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
  const tileSize = GPU_SPLAT_MAXIMUM_TILE_SIZE;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const rowCount = maximumRows(4 * GPU_SPLAT_FRAME_RECORD_STRIDE);
  const targetCount = overrides.targetCount ?? GPU_SPLAT_VIEWSHED_MAXIMUM_TARGET_COUNT;
  const outputCount = Math.min(targetCount, GPU_SPLAT_VIEWSHED_MAXIMUM_TARGET_COUNT);
  const viewshed = context.construct(GPUSplatViewshed, {
    frame: {
      cameraKind: 'orthographic',
      width: overrides.width ?? width,
      height: overrides.height ?? height,
      tileSize: overrides.tileSize ?? tileSize,
      rowCount: overrides.rowCount ?? rowCount,
      cameraParameters: view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
      records: view('float32', rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE),
      tileOffsets: view('uint32', tileCount + 1),
      sceneRows: view('uint32', maximumRows(4)),
      status: {
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        precisionCullCount: view('uint32', 1),
        overflow: view('uint32', 1)
      }
    },
    targets: view('float32x3', targetCount),
    targetValidity: view('uint32', targetCount),
    targetCount: view('uint32', 1),
    targetStatus: {
      overflow: view('uint32', 1),
      candidateOverflow: view('uint32', 1),
      complete: view('uint32', 1),
      approximation: view('uint32', 1)
    },
    parameters: view('float32', GPU_SPLAT_VIEWSHED_PARAMETER_LENGTH),
    maximumTileSplats: overrides.maximumTileSplats ?? GPU_SPLAT_MAXIMUM_TILE_SPLATS,
    output: {
      transmittance: view('float32', outputCount),
      targetStatus: view('uint32', outputCount),
      occluderRows: view('uint32', outputCount),
      occluderDepths: view('float32', outputCount),
      status: {visibleCount: view('uint32', 1), candidateOverflow: view('uint32', 1)}
    }
  });
  graph.add(viewshed);
}

/** Maximal compositor and target scratch bindings with named-cap refusal cases. */
export const SPLAT_VIEWSHED_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatViewshed',
    name: 'all outputs at the core binding maximum',
    build: context => buildViewshed(context)
  },
  {
    exportName: 'GPUSplatViewshed',
    name: 'empty batch with tile overflow check',
    build: context => buildViewshed(context, {targetCount: 0})
  },
  {
    exportName: 'GPUSplatViewshed',
    name: 'target count one above 8388608',
    build: context =>
      buildViewshed(context, {targetCount: GPU_SPLAT_VIEWSHED_MAXIMUM_TARGET_COUNT + 1})
  },
  {
    exportName: 'GPUSplatViewshed',
    name: 'width one above 8192',
    build: context => buildViewshed(context, {width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatViewshed',
    name: 'height one above 8192',
    build: context => buildViewshed(context, {height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatViewshed',
    name: 'tile edge one above 64',
    build: context => buildViewshed(context, {tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1})
  },
  {
    exportName: 'GPUSplatViewshed',
    name: 'row count one above uint32',
    build: context => buildViewshed(context, {rowCount: 0x100000000})
  },
  {
    exportName: 'GPUSplatViewshed',
    name: 'walk cap one above 65536',
    build: context => buildViewshed(context, {maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1})
  }
];
