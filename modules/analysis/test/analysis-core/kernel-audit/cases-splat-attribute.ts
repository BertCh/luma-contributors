// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatAttributeRaster,
  getSplatTileLayout,
  GPU_SPLAT_ATTRIBUTE_RASTER_PARAMETER_LENGTH,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function buildRaster(
  {graph, construct, view, maximumRows}: KernelAuditContext,
  overrides: {
    bindingOverflow?: boolean;
    width?: number;
    height?: number;
    tileSize?: number;
    maximumTileSplats?: number;
    components?: 1 | 4;
  } = {}
): void {
  const components = overrides.components ?? 4;
  const format = components === 1 ? 'float32' : 'float32x4';
  const width =
    components === 1
      ? GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS / 2
      : GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
  const bytesPerPixel = format === 'float32' ? 4 : 16;
  const height = maximumRows(bytesPerPixel) / width + Number(overrides.bindingOverflow ?? false);
  const tileSize = GPU_SPLAT_MAXIMUM_TILE_SIZE;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const rowCount = maximumRows(4 * GPU_SPLAT_FRAME_RECORD_STRIDE);
  const pixels = width * height;
  graph.add(
    construct(GPUSplatAttributeRaster, {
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
          overflow: view('uint32', 1)
        }
      },
      components,
      attribute: view(format, rowCount),
      scene: {semanticIds: view('uint32', rowCount)},
      parameters: view('float32', GPU_SPLAT_ATTRIBUTE_RASTER_PARAMETER_LENGTH),
      maximumTileSplats: overrides.maximumTileSplats ?? GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      output: {
        values: view(format, pixels),
        valueValidity: view('uint32', pixels),
        dominantRows: view('uint32', pixels),
        dominantSemanticIds: view('uint32', pixels),
        semanticWeight: view('float32', pixels),
        validity: view('uint32', pixels),
        status: {candidateOverflow: view('uint32', 1)}
      }
    })
  );
}

/** Audits scalar and four-component core storage-binding maxima and above-cap refusals. */
export const SPLAT_ATTRIBUTE_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatAttributeRaster',
    name: 'all outputs at core binding maximum',
    build: buildRaster
  },
  ...(
    [
      ['width', GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1],
      ['height', GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1],
      ['tileSize', GPU_SPLAT_MAXIMUM_TILE_SIZE + 1],
      ['maximumTileSplats', GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1],
      ['components', 5]
    ] as const
  ).map(([property, value]) => ({
    exportName: 'GPUSplatAttributeRaster',
    name: `${property}-above-maximum`,
    build: (context: KernelAuditContext) => buildRaster(context, {[property]: value})
  })),
  {
    exportName: 'GPUSplatAttributeRaster',
    name: 'first raster row above the core binding limit',
    build: context => buildRaster(context, {bindingOverflow: true})
  },
  {
    exportName: 'GPUSplatAttributeRaster',
    name: 'scalar values at the core binding maximum',
    build: context => buildRaster(context, {components: 1})
  }
];
