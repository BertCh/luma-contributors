// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'mediumKind',
    label: 'mediumKind',
    min: 0,
    max: 1,
    step: 1,
    default: 1,
    options: ['speed', 'slowness']
  },
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 72, step: 8, default: 72}
];
