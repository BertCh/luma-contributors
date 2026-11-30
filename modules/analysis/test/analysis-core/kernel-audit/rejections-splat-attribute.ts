// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Allocation-free refusals for all attribute raster construction caps. */
export const SPLAT_ATTRIBUTE_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatAttributeRaster',
    name: 'width-above-maximum',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-attribute-raster width must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatAttributeRaster',
    name: 'height-above-maximum',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-attribute-raster height must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatAttributeRaster',
    name: 'tileSize-above-maximum',
    phase: 'construction',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: gpu-splat-attribute-raster frame\.tileSize must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUSplatAttributeRaster',
    name: 'maximumTileSplats-above-maximum',
    phase: 'construction',
    kind: 'dispatch',
    limit: 65536,
    rejects:
      /^Error: gpu-splat-attribute-raster maximumTileSplats must be an integer in \[1, 65536\]$/
  },
  {
    exportName: 'GPUSplatAttributeRaster',
    name: 'components-above-maximum',
    phase: 'construction',
    kind: 'binding',
    limit: 4,
    rejects: /^Error: gpu-splat-attribute-raster components must be an integer in \[1, 4\]$/
  },
  {
    exportName: 'GPUSplatAttributeRaster',
    name: 'first raster row above the core binding limit',
    kind: 'binding',
    limit: 128 * 1024 * 1024,
    rejects: /^Error: gpu-splat-attribute-raster values chunk 0 .*134217728/
  }
];
