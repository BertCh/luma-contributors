// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'time', label: 'time', min: 0, max: 1, step: 0.01, default: 0.5},
  {id: 'epsilon', label: 'epsilon', min: 2, max: 32, step: 1, default: 12, unit: 'cell²'}
];
