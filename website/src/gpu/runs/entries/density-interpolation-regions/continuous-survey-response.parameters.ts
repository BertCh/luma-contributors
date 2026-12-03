// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'waves', label: 'waves', min: 1, max: 2, step: 1, default: 2},
  {id: 'capacity', label: 'capacity', min: 8, max: 24, step: 4, default: 16, unit: 'sites'}
];
