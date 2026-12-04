// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {
    id: 'pixelInterpretation',
    label: 'pixelInterpretation',
    min: 0,
    max: 1,
    step: 1,
    default: 0,
    options: ['area', 'point']
  },
  {id: 'output.ids.length', label: 'output.ids.length', min: 24, max: 391, step: 1, default: 250}
];
