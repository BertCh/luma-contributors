// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSplatTileLayout,
  GPUSplatNormals,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_NORMALS_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

type Shape = {
  bindingOverflow?: boolean;
  width?: number;
  height?: number;
  tileSize?: number;
  maximumTileSplats?: number;
};

function makeOutput(context: KernelAuditContext, pixels: number) {
  const {view} = context;
  return {
    normals: view('float32x3', pixels),
    validity: view('uint32', pixels),
    status: {candidateOverflow: view('uint32', 1)}
  };
}

function buildCovariance(context: KernelAuditContext, overrides: Shape = {}): void {
  const {graph, view, maximumRows, construct} = context;
  // 4097 × 2730 fits the exact float32x3 binding maximum. The alternate
  // factorization is one pixel over that maximum with both axes in range.
  const [width, height] = overrides.bindingOverflow ? [4051, 2761] : [4097, 2730];
  const tileSize = GPU_SPLAT_MAXIMUM_TILE_SIZE;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const rowCount = maximumRows(GPU_SPLAT_FRAME_RECORD_STRIDE * 4);
  graph.add(
    construct(GPUSplatNormals, {
      method: 'covariance',
      space: 'scene',
      maximumTileSplats: overrides.maximumTileSplats ?? GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      parameters: view('float32', GPU_SPLAT_NORMALS_PARAMETER_LENGTH),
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
      output: makeOutput(context, width * height)
    })
  );
}

function buildDepth(context: KernelAuditContext, overrides: Shape = {}): void {
  const {graph, view, construct} = context;
  const [width, height] = overrides.bindingOverflow ? [2761, 4051] : [2730, 4097];
  const pixels = width * height;
  graph.add(
    construct(GPUSplatNormals, {
      method: 'depth',
      depthKind: 'z',
      space: 'scene',
      cameraKind: 'perspective',
      width: overrides.width ?? width,
      height: overrides.height ?? height,
      cameraParameters: view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
      parameters: view('float32', GPU_SPLAT_NORMALS_PARAMETER_LENGTH),
      depth: view('float32', pixels),
      validity: view('uint32', pixels),
      depthStatus: {
        overflow: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        complete: view('uint32', 1)
      },
      output: makeOutput(context, pixels)
    })
  );
}

/** Core-binding maxima for both normal methods, with refusal companions for each shape cap. */
export const SPLAT_NORMALS_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatNormals',
    name: 'covariance at core binding and walk limits',
    build: buildCovariance
  },
  {
    exportName: 'GPUSplatNormals',
    name: 'depth at core binding limit with upstream loss',
    build: buildDepth
  },
  {
    exportName: 'GPUSplatNormals',
    name: 'covariance width one above 8192',
    build: context => buildCovariance(context, {width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatNormals',
    name: 'covariance height one above 8192',
    build: context => buildCovariance(context, {height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatNormals',
    name: 'covariance tile edge one above 64',
    build: context => buildCovariance(context, {tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1})
  },
  {
    exportName: 'GPUSplatNormals',
    name: 'covariance walk cap one above 65536',
    build: context =>
      buildCovariance(context, {maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1})
  },
  {
    exportName: 'GPUSplatNormals',
    name: 'depth width one above 8192',
    build: context => buildDepth(context, {width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatNormals',
    name: 'depth height one above 8192',
    build: context => buildDepth(context, {height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatNormals',
    name: 'covariance output one pixel above the core binding limit',
    build: context => buildCovariance(context, {bindingOverflow: true})
  },
  {
    exportName: 'GPUSplatNormals',
    name: 'depth output one pixel above the core binding limit',
    build: context => buildDepth(context, {bindingOverflow: true})
  }
];
