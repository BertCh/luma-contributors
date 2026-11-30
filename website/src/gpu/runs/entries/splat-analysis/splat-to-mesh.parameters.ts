// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'isovalue', label: 'isovalue', min: 0.05, max: 0.65, step: 0.05, default: 0.15},
  {id: 'cellSize', label: 'cellSize', min: 22, max: 30, step: 2, default: 24, unit: 'm'}
];
