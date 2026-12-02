// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'stepCount', label: 'stepCount', min: 8, max: 64, step: 1, default: 48},
  {id: 'decay', label: 'decay', min: 0.02, max: 0.35, step: 0.01, default: 0.1}
];
