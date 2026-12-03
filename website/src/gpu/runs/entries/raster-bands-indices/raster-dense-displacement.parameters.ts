// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'radius', label: 'radius', min: 1, max: 9, step: 1, default: 4, unit: 'px'},
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 8, step: 1, default: 4}
];
