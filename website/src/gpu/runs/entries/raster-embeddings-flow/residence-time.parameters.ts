// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'timeHorizon', label: 'timeHorizon', min: 1, max: 7, step: 0.25, default: 4, unit: 's'},
  {id: 'startTime', label: 'startTime', min: -1, max: 1, step: 0.25, default: 0, unit: 's'}
];
