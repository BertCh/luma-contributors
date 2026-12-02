// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'reflectance', label: 'reflectance', min: 0, max: 0.95, step: 0.05, default: 0.8},
  {id: 'maximumIterations', label: 'maximumIterations', min: 1, max: 8, step: 1, default: 5}
];
