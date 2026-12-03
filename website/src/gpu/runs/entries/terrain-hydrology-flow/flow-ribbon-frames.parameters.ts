// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'ribbonWidth', label: 'ribbon width', min: 0.04, max: 0.24, step: 0.01, default: 0.12},
  {id: 'initialNormal', label: 'initialNormal', min: -75, max: 85, step: 5, default: 25, unit: '°'}
];
