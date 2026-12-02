// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'u.scale', label: 'u.scale', min: 0.35, max: 1.5, step: 0.05, default: 1},
  {id: 'v.scale', label: 'v.scale', min: 0.35, max: 1.5, step: 0.05, default: 1}
];
