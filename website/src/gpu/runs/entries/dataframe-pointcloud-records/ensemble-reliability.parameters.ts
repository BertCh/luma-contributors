// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'threshold', label: 'Exceedance threshold', min: -0.9, max: 0.9, step: 0.1, default: 0},
  {id: 'spreadBinWidth', label: 'Spread bin width', min: 0.1, max: 0.5, step: 0.05, default: 0.3}
];
