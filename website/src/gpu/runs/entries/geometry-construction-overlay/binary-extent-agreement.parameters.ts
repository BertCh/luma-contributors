// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'positiveClassIndex',
    label: 'positiveClassIndex',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['Class 0', 'Class 1']
  },
  {id: 'confusionMatrix', label: 'Data: 0→1 mass', min: 0, max: 8, step: 0.25, default: 3}
];
