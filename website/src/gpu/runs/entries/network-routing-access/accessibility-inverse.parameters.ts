// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'temperature', label: 'temperature', min: 0.015, max: 0.24, step: 0.005, default: 0.06},
  {id: 'learningRate', label: 'learningRate', min: 0.003, max: 0.09, step: 0.001, default: 0.022}
];
