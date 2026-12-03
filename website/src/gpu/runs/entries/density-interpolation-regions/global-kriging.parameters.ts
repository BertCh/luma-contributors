// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'range', label: 'range', min: 0.16, max: 0.52, step: 0.01, default: 0.34},
  {id: 'mean', label: 'mean', min: 0, max: 6, step: 0.1, default: 3}
];
