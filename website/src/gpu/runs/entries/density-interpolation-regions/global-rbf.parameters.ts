// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'epsilon', label: 'epsilon', min: 1.5, max: 8, step: 0.25, default: 4},
  {id: 'smoothing', label: 'smoothing', min: 0, max: 2, step: 0.05, default: 0.2}
];
