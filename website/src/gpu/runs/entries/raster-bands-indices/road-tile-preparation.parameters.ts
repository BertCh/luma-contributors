// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'lowThreshold', label: 'lowThreshold', min: 0.42, max: 0.68, step: 0.01, default: 0.5},
  {id: 'highThreshold', label: 'highThreshold', min: 0.7, max: 0.96, step: 0.01, default: 0.75},
  {id: 'closingRadius', label: 'closingRadius', min: 0, max: 2, step: 1, default: 1, unit: 'px'}
];
