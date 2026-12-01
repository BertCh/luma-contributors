// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected construction refusals for the ray-grid shape and binding caps. */
export const SPLAT_RAYGRID_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    name: 'columns-above-maximum',
    limit: 8192,
    rejects:
      /^Error: gpu-splat-ray-grid rayGrid\.dimensions\[0\] must be an integer in \[1, 8192\]$/
  },
  {
    name: 'rows-above-maximum',
    limit: 8192,
    rejects:
      /^Error: gpu-splat-ray-grid rayGrid\.dimensions\[1\] must be an integer in \[1, 8192\]$/
  },
  {
    name: 'layers-above-maximum',
    limit: 8192,
    rejects:
      /^Error: gpu-splat-ray-grid rayGrid\.dimensions\[2\] must be an integer in \[1, 8192\]$/
  },
  {
    name: 'cell-count-above-maximum',
    limit: 33554431,
    rejects: /^Error: gpu-splat-ray-grid dimensions cell count must be at most 33554431$/
  },
  {
    name: 'scene-rows-above-maximum',
    limit: 8388608,
    rejects: /^Error: gpu-splat-ray-grid scene rowCount must be an integer in \[0, 8388608\]$/
  },
  {
    name: 'pair-capacity-above-maximum',
    limit: 33554432,
    rejects:
      /^Error: gpu-splat-ray-grid output\.sceneRows\.length must be an integer in \[0, 33554432\]$/
  },
  {
    name: 'row-cell-cap-above-maximum',
    limit: 65536,
    rejects: /^Error: gpu-splat-ray-grid maximumRowCells must be an integer in \[0, 65536\]$/
  }
].map(rejection => ({
  exportName: 'GPUSplatRayGrid',
  kind: 'binding',
  phase: 'construction',
  ...rejection
}));
