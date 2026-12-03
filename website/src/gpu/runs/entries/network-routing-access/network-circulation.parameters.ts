// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 3, step: 1, default: 3},
  {id: 'lowerBounds', label: 'lowerBounds', min: 1, max: 6, step: 1, default: 4}
];
