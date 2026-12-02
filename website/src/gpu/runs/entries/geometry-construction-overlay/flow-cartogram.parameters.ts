// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'smoothing', label: 'smoothing', min: 0, max: 1, step: 0.05, default: 0.25},
  {id: 'minimumDensity', label: 'minimumDensity', min: 0.05, max: 1, step: 0.05, default: 0.25}
];
