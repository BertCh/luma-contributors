// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatToDSM,
  getSplatTileLayout,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_TO_DSM_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function buildDSM(
  context: KernelAuditContext,
  overrides: {
    width?: number;
    height?: number;
    tileSize?: number;
    maximumTileSplats?: number;
    aboveRasterBinding?: boolean;
  } = {}
): void {
  const {graph, view, maximumRows} = context;
  const width = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
  const height = maximumRows(4) / width + Number(Boolean(overrides.aboveRasterBinding));
  const tileSize = GPU_SPLAT_MAXIMUM_TILE_SIZE;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const rowCount = maximumRows(4 * GPU_SPLAT_FRAME_RECORD_STRIDE);
  const pixels = width * height;
  const contributor = context.construct(GPUSplatToDSM, {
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
    scene: {
      positions: view('float32x3', rowCount),
      scales: view('float32x3', rowCount),
      rotations: view('float32x4', rowCount),
      opacities: view('float32', rowCount)
    },
    surface: 'expected',
    maximumTileSplats: overrides.maximumTileSplats ?? GPU_SPLAT_MAXIMUM_TILE_SPLATS,
    parameters: view('float32', GPU_SPLAT_TO_DSM_PARAMETER_LENGTH),
    output: {
      elevations: view('float32', pixels),
      validity: view('uint32', pixels),
      opacity: view('float32', pixels),
      heightRange: view('float32', pixels),
      status: {validCount: view('uint32', 1), candidateOverflow: view('uint32', 1)}
    }
  });
  context.declare(() => graph.add(contributor));
}

/** Maximal DSM with both diagnostics, and refusal companions for the bounded shape. */
export const SPLAT_DSM_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatToDSM',
    name: 'ray maximum with all outputs at the core binding maximum',
    build: context => buildDSM(context)
  },
  {
    exportName: 'GPUSplatToDSM',
    name: 'width one above 8192',
    build: context => buildDSM(context, {width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatToDSM',
    name: 'height one above 8192',
    build: context => buildDSM(context, {height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatToDSM',
    name: 'tile edge one above 64',
    build: context => buildDSM(context, {tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1})
  },
  {
    exportName: 'GPUSplatToDSM',
    name: 'walk cap one above 65536',
    build: context => buildDSM(context, {maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1})
  },
  {
    exportName: 'GPUSplatToDSM',
    name: 'first height above the 128 MiB core raster binding',
    build: context => buildDSM(context, {aboveRasterBinding: true})
  }
];
