// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Constructor refusals for the named frame shape limits. */
export const SPLAT_FRAME_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    name: 'width-above-maximum',
    limit: 8192,
    rejects: /^Error: gpu-splat-frame width must be an integer in \[1, 8192\]$/
  },
  {
    name: 'height-above-maximum',
    limit: 8192,
    rejects: /^Error: gpu-splat-frame height must be an integer in \[1, 8192\]$/
  },
  {
    name: 'tileSize-above-maximum',
    limit: 64,
    rejects: /^Error: gpu-splat-frame frame\.tileSize must be an integer in \[1, 64\]$/
  },
  {
    name: 'tileCount-above-maximum',
    limit: 33554431,
    rejects: /^Error: gpu-splat-frame tile count must be at most 33554431$/
  },
  {
    name: 'rowCount-above-maximum',
    limit: 4194304,
    rejects: /^Error: gpu-splat-frame scene rowCount must be an integer in \[0, 4194304\]$/
  },
  {
    name: 'pairCapacity-above-maximum',
    limit: 33554432,
    rejects:
      /^Error: gpu-splat-frame output\.sceneRows\.length must be an integer in \[0, 33554432\]$/
  }
].map(rejection => ({
  exportName: 'GPUSplatFrame',
  kind: 'binding',
  phase: 'construction',
  ...rejection
}));
