// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const boundaries = ['periodic', 'neumann', 'dirichlet'] as const;

export const parameters: GpuSceneParameter[] = [
  {id: 'alpha', label: 'alpha', min: 0, max: 60, step: 1, default: 12, unit: 'm⁻²'},
  {id: 'boundary', label: 'boundary', min: 0, max: 2, step: 1, default: 0, options: [...boundaries]}
];
