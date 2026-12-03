// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'maximumTemperature',
    label: 'maximumTemperature',
    min: 0.5,
    max: 2.5,
    step: 0.1,
    default: 1.3
  },
  {id: 'binCount', label: 'binCount', min: 4, max: 16, step: 1, default: 8}
];
