// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'focalCount', label: 'focalCount', min: 2, max: 5, step: 1, default: 5},
  {id: 'maximumIterations', label: 'maximumIterations', min: 1, max: 4, step: 1, default: 4}
];
