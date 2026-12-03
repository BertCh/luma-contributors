// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'timeStep', label: 'timeStep', min: 0.15, max: 0.65, step: 0.05, default: 0.35, unit: 's'},
  {id: 'releaseTime', label: 'releaseTime', min: 0, max: 24, step: 1, default: 24, unit: 's'}
];
