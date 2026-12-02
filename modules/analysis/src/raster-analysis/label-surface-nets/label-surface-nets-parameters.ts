// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const LABEL_SURFACE_NETS_ID = 'gpu-label-surface-nets';

// Keep the float32 spacing below 1/8192 of a cell throughout the sample lattice.
export const GPU_LABEL_SURFACE_NETS_MAXIMUM_AXIS_SAMPLES = 1024;
// Bound row-sized scratch: each dense position buffer uses at most 24 MiB.
export const GPU_LABEL_SURFACE_NETS_MAXIMUM_SAMPLES = 2 ** 21;
// Each relaxation sweep adds its own set of graph command nodes.
export const GPU_LABEL_SURFACE_NETS_MAXIMUM_SMOOTHING_ITERATIONS = 32;
// Positions and triangles both have 12-byte packed rows.
export const LABEL_SURFACE_NETS_MAXIMUM_MESH_ROWS = getCoreBindingElementLimit(12);

/** Dimensions of a local unit-spaced lattice of label samples. Each axis has at least two samples. */
export type GPULabelSurfaceNetsGrid = {
  nx: number;
  ny: number;
  nz: number;
};

/** Captures the sample dimensions and validates the sample and cell domains. @internal */
export function getLabelSurfaceNetsShape(id: string, grid: GPULabelSurfaceNetsGrid) {
  validateRequirement(id, grid != null, 'grid must be given');
  const {nx, ny, nz} = grid;
  const dimensions = [nx, ny, nz] as const;
  for (const [name, value] of [
    ['nx', nx],
    ['ny', ny],
    ['nz', nz]
  ] as const) {
    validateCapacity(
      id,
      `grid.${name}`,
      value,
      2,
      GPU_LABEL_SURFACE_NETS_MAXIMUM_AXIS_SAMPLES,
      'GPU_LABEL_SURFACE_NETS_MAXIMUM_AXIS_SAMPLES'
    );
  }
  const sampleCount = nx * ny * nz;
  validateMaximumCount(
    id,
    'grid.nx * grid.ny * grid.nz',
    sampleCount,
    GPU_LABEL_SURFACE_NETS_MAXIMUM_SAMPLES,
    'GPU_LABEL_SURFACE_NETS_MAXIMUM_SAMPLES'
  );
  return {dimensions, sampleCount, cellCount: (nx - 1) * (ny - 1) * (nz - 1)};
}
