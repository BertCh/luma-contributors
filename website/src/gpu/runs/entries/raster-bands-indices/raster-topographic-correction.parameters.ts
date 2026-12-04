// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'cCoefficient', label: 'cCoefficient', min: 0, max: 0.6, step: 0.02, default: 0},
  {id: 'minimumCosine', label: 'minimumCosine', min: 0.02, max: 0.42, step: 0.02, default: 0.02}
];
