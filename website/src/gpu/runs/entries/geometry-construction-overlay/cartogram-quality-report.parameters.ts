// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'values', label: 'Data: values', min: 0.5, max: 3, step: 0.1, default: 1.4},
  {id: 'positionScale', label: 'positionScale', min: 0.05, max: 0.4, step: 0.01, default: 0.15}
];
