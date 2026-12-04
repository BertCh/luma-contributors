// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumIterations', label: 'maximumIterations', min: 1, max: 6, step: 1, default: 6},
  {id: 'maximumPathLength', label: 'maximumPathLength', min: 0, max: 2, step: 1, default: 2}
];
