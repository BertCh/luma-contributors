// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected allocation-free refusals above the contribution batch and frame shape limits. */
export const SPLAT_CONTRIBUTION_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    name: 'width one above 8192',
    limit: 8192,
    rejects: /^Error: gpu-splat-contribution width must be an integer in \[1, 8192\]$/
  },
  {
    name: 'height one above 8192',
    limit: 8192,
    rejects: /^Error: gpu-splat-contribution height must be an integer in \[1, 8192\]$/
  },
  {
    name: 'tile edge one above 64',
    limit: 64,
    rejects: /^Error: gpu-splat-contribution frame\.tileSize must be an integer in \[1, 64\]$/
  },
  {
    name: 'walk cap one above 65536',
    limit: 65536,
    rejects: /^Error: gpu-splat-contribution maximumTileSplats must be an integer in \[1, 65536\]$/
  },
  {
    name: 'frame count one above 64',
    limit: 64,
    rejects: /^Error: gpu-splat-contribution frame count must be an integer in \[1, 64\]$/
  },
  {
    name: 'term count one above uint32',
    limit: 4294967295,
    rejects:
      /^Error: gpu-splat-contribution sum of frame width \* height must be an integer in \[1, 4294967295\]$/
  },
  {
    name: 'row count one above core frame binding',
    limit: 4194304,
    rejects: /^Error: gpu-splat-contribution scene rowCount must be an integer in \[0, 4194304\]$/
  }
].map(entry => ({
  ...entry,
  exportName: 'GPUSplatContribution',
  phase: 'construction',
  kind: entry.name === 'row count one above core frame binding' ? 'binding' : 'dispatch'
}));
