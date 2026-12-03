// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'targetNodeCount', label: 'targetNodeCount', min: 2, max: 6, step: 1, default: 3},
  {id: 'maximumIterations', label: 'maximumIterations', min: 1, max: 3, step: 1, default: 3}
];
