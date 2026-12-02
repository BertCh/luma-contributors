// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'stepCount', label: 'stepCount', min: 32, max: 64, step: 8, default: 48},
  {id: 'spongeWidth', label: 'spongeWidth', min: 0, max: 12, step: 1, default: 5, unit: 'cells'}
];
