// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'localizationRadius',
    label: 'localizationRadius',
    min: 0,
    max: 10,
    step: 0.5,
    default: 5,
    unit: 'cells'
  },
  {id: 'inflation', label: 'inflation', min: 1, max: 3, step: 0.25, default: 1.75}
];
