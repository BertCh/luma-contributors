// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'weights[0]', label: 'weights[0]', min: 0, max: 4, step: 0.1, default: 1},
  {id: 'exclusionRadius', label: 'exclusionRadius', min: 0, max: 0.65, step: 0.01, default: 0.2}
];
