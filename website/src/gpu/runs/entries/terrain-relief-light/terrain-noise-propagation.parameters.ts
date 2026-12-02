// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'receiverHeight',
    label: 'receiverHeight',
    min: 0.5,
    max: 24,
    step: 0.5,
    default: 1.5,
    unit: ' m'
  },
  {id: 'groundFactor', label: 'groundFactor', min: 0, max: 1, step: 0.05, default: 0.35}
];
