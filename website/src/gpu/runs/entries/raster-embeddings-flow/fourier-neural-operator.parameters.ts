// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'layers[0].modeCountX',
    label: 'layers[0].modeCountX',
    min: 2,
    max: 5,
    step: 1,
    default: 4
  },
  {
    id: 'layers[0].modeCountY',
    label: 'layers[0].modeCountY',
    min: 2,
    max: 4,
    step: 1,
    default: 3
  }
];
