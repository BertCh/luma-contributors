// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'sunIrradiance', label: 'sunIrradiance', min: 0, max: 5, step: 0.1, default: 3.2},
  {id: 'skyRadiance', label: 'skyRadiance', min: 0, max: 0.7, step: 0.01, default: 0.19}
];
