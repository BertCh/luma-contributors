// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'bits', label: 'bits', min: 3, max: 12, step: 1, default: 5},
  {id: 'tolerances', label: 'tolerances', min: 0, max: 0.15, step: 0.005, default: 0.025}
];
