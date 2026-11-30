// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const RAY_GRID_CELL_SIZES = [30, 40, 60, 80] as const;

// The demo holds the survey bounds fixed, so changing cellSize also changes grid dimensions.
export const parameters: GpuSceneParameter[] = [
  {
    id: 'cellSize',
    label: 'cellSize',
    min: 0,
    max: 3,
    step: 1,
    default: 1,
    options: RAY_GRID_CELL_SIZES.map(cellSize => `${cellSize} m`)
  },
  {id: 'supportSigma', label: 'supportSigma', min: 1.5, max: 4.5, step: 0.01, default: 3.33}
];
