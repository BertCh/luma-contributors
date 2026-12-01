// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatDepthVariance,
  getSplatTileLayout,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_DEPTH_VARIANCE_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function buildVariance(
  context: KernelAuditContext,
  overrides: {
    bindingOverflow?: boolean;
    rayMaximum?: boolean;
    width?: number;
    height?: number;
    tileSize?: number;
    rowCount?: number;
    maximumTileSplats?: number;
  } = {}
): void {
  const {graph, view, maximumRows} = context;
  const width = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
  // Ray-maximum with every output uses four interleaved uint32 scratch words per pixel.
  const bytesPerPixel = overrides.rayMaximum ? 16 : 4;
  const height = maximumRows(bytesPerPixel) / width + Number(overrides.bindingOverflow ?? false);
  const tileSize = GPU_SPLAT_MAXIMUM_TILE_SIZE;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const rowCount = maximumRows(4 * GPU_SPLAT_FRAME_RECORD_STRIDE);
  const pixels = width * height;
  const variance = context.construct(GPUSplatDepthVariance, {
    ...(overrides.rayMaximum
      ? {
          splatDepth: 'ray-maximum' as const,
          scene: {
            positions: view('float32x3', rowCount),
            scales: view('float32x3', rowCount),
            rotations: view('float32x4', rowCount),
            opacities: view('float32', rowCount)
          }
        }
      : {splatDepth: 'center' as const}),
    frame: {
      cameraKind: 'orthographic',
      width: overrides.width ?? width,
      height: overrides.height ?? height,
      tileSize: overrides.tileSize ?? tileSize,
      rowCount: overrides.rowCount ?? rowCount,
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
    parameters: view('float32', GPU_SPLAT_DEPTH_VARIANCE_PARAMETER_LENGTH),
    maximumTileSplats: overrides.maximumTileSplats ?? GPU_SPLAT_MAXIMUM_TILE_SPLATS,
    output: {
      variance: view('float32', pixels),
      standardDeviation: view('float32', pixels),
      interval: view('float32', pixels),
      layerCount: view('uint32', pixels),
      ambiguity: view('uint32', pixels),
      validity: view('uint32', pixels),
      status: {ambiguousCount: view('uint32', 1), candidateOverflow: view('uint32', 1)}
    }
  });
  graph.add(variance);
}

/** All variance outputs at core storage and dispatch limits, with named-cap refusals. */
export const SPLAT_VARIANCE_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatDepthVariance',
    name: 'all outputs at the core binding maximum',
    build: context => buildVariance(context)
  },
  {
    exportName: 'GPUSplatDepthVariance',
    name: 'all ray-maximum outputs at the core scratch binding maximum',
    build: context => buildVariance(context, {rayMaximum: true})
  },
  {
    exportName: 'GPUSplatDepthVariance',
    name: 'width one above 8192',
    build: context => buildVariance(context, {width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatDepthVariance',
    name: 'height one above 8192',
    build: context => buildVariance(context, {height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatDepthVariance',
    name: 'tile edge one above 64',
    build: context => buildVariance(context, {tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1})
  },
  {
    exportName: 'GPUSplatDepthVariance',
    name: 'row count one above uint32',
    build: context => buildVariance(context, {rowCount: 0x100000000})
  },
  {
    exportName: 'GPUSplatDepthVariance',
    name: 'walk cap one above 65536',
    build: context => buildVariance(context, {maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1})
  },
  {
    exportName: 'GPUSplatDepthVariance',
    name: 'first raster row above the core binding limit',
    build: context => buildVariance(context, {bindingOverflow: true})
  }
];
