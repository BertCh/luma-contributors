// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'tolerance', label: 'tolerance', min: 0, max: 0.1, step: 0.01, default: 0.05},
  {
    id: 'task.inputs.threshold',
    label: 'task.inputs.threshold',
    min: 3,
    max: 4,
    step: 0.05,
    default: 3.2
  }
];
