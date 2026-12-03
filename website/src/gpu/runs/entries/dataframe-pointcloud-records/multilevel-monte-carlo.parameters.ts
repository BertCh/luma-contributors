// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'targetMSE', label: 'targetMSE', min: 0.01, max: 0.12, step: 0.001, default: 0.024},
  {id: 'costs', label: 'costs', min: 1, max: 64, step: 1, default: 8}
];
