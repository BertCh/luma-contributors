// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'erodibility', label: 'erodibility', min: 0.02, max: 0.45, step: 0.01, default: 0.16},
  {id: 'thermalRelaxation', label: 'thermalRelaxation', min: 0, max: 1, step: 0.05, default: 0.6}
];
