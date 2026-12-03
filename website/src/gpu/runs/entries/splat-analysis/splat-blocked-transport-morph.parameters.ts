// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 't', label: 't', min: 0, max: 1, step: 0.01, default: 0.5},
  {id: 'epsilon', label: 'epsilon', min: 0.5, max: 12, step: 0.5, default: 2.5, unit: 'units²'}
];
