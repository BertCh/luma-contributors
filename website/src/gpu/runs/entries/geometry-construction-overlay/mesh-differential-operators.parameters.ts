// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'timeStep', label: 'timeStep', min: 0.5, max: 6, step: 0.25, default: 1.25, unit: 'm²'},
  {id: 'maximumIterations', label: 'maximumIterations', min: 4, max: 128, step: 4, default: 64}
];
