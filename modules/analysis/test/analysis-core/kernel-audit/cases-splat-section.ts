// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSplatTileLayout,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_CROSS_SECTION_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  GPUSplatCrossSection
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function buildSection(
  context: KernelAuditContext,
  overrides: {
    bindingOverflow?: boolean;
    width?: number;
    height?: number;
    tileSize?: number;
    maximumTileSplats?: number;
  } = {}
): void {
  const {graph, view, maximumRows} = context;
  const width = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
  const height = Math.floor(maximumRows(16) / width) + Number(overrides.bindingOverflow ?? false);
  const tileSize = GPU_SPLAT_MAXIMUM_TILE_SIZE;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const rowCount = maximumRows(4 * GPU_SPLAT_FRAME_RECORD_STRIDE);
  const pixelCount = width * height;
  graph.add(
    context.construct(GPUSplatCrossSection, {
      frame: {
        cameraKind: 'slice',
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
        opacities: view('float32', rowCount),
        colors: view('float32x4', rowCount),
        semanticIds: view('uint32', rowCount)
      },
      parameters: view('float32', GPU_SPLAT_CROSS_SECTION_PARAMETER_LENGTH),
      maximumTileSplats: overrides.maximumTileSplats ?? GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      output: {
        fieldDensity: view('float32', pixelCount),
        occupancy: view('float32', pixelCount),
        validity: view('uint32', pixelCount),
        colors: view('float32x4', pixelCount),
        dominantFieldRows: view('uint32', pixelCount),
        dominantFieldSemanticIds: view('uint32', pixelCount),
        contributingCount: view('uint32', pixelCount),
        status: {candidateOverflow: view('uint32', 1)}
      }
    })
  );
}

/** All cross-section outputs at the core binding limit and refusals above the shape caps. */
export const SPLAT_SECTION_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatCrossSection',
    name: 'all outputs at core binding maximum with 8192-pixel width',
    build: context => buildSection(context)
  },
  {
    exportName: 'GPUSplatCrossSection',
    name: 'width one above 8192',
    build: context => buildSection(context, {width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatCrossSection',
    name: 'height one above 8192',
    build: context => buildSection(context, {height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatCrossSection',
    name: 'tile edge one above 64',
    build: context => buildSection(context, {tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1})
  },
  {
    exportName: 'GPUSplatCrossSection',
    name: 'walk cap one above 65536',
    build: context => buildSection(context, {maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1})
  },
  {
    exportName: 'GPUSplatCrossSection',
    name: 'first raster row above the core binding limit',
    build: context => buildSection(context, {bindingOverflow: true})
  }
];
