// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'maximumDistance',
    label: 'maximumDistance',
    min: 250,
    max: 1250,
    step: 10,
    default: 900,
    unit: ' m'
  },
  {id: 'eye', label: 'eye', min: 90, max: 270, step: 5, default: 155, unit: ' m'}
];
