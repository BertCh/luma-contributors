// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUDepthTerrainAnchor,
  GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

export const SPLAT_DEPTH_ANCHOR_CASES: KernelAuditCase[] = [];

for (const configuration of [
  {name: 'core image scratch binding limit', width: 4096, height: 2048, stride: 1, radius: 0},
  {
    name: 'smoothed residuals with tiled RGBA lift',
    width: 1024,
    height: 512,
    stride: 17,
    radius: 65
  }
]) {
  SPLAT_DEPTH_ANCHOR_CASES.push({
    exportName: 'GPUDepthTerrainAnchor',
    name: configuration.name,
    build: ({device, graph, view}: KernelAuditContext) => {
      const {width, height, stride, radius} = configuration;
      const pixelCount = width * height;
      const splatCount = Math.floor(width / stride) * Math.floor(height / stride);
      const binCount = 65;
      graph.add(
        new GPUDepthTerrainAnchor({
          device,
          width,
          height,
          stride,
          binCount,
          correctionRadius: radius,
          parameters: view('float32', GPU_DEPTH_TERRAIN_ANCHOR_PARAMETER_LENGTH),
          predictedDepth: view('float32', pixelCount),
          modelValidity: view('uint32', pixelCount),
          terrainRange: view('float32', pixelCount),
          skyMask: view('uint32', pixelCount),
          objectMask: view('uint32', pixelCount),
          colors: view('uint32', pixelCount),
          normals: view('float32x3', pixelCount),
          modelComplete: view('uint32', 1),
          terrainComplete: view('uint32', 1),
          output: {
            curve: view('float32x2', binCount),
            range: view('float32', pixelCount),
            correction: view('float32', pixelCount),
            validity: view('uint32', pixelCount),
            pixelClasses: view('uint32', pixelCount),
            splats: {
              positions: view('float32x3', splatCount),
              scales: view('float32x3', splatCount),
              rotations: view('float32x4', splatCount),
              opacities: view('float32', splatCount),
              colors: view('float32x4', splatCount),
              semanticIds: view('uint32', splatCount),
              mask: view('uint32', splatCount)
            },
            status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
          }
        })
      );
    }
  });
}
