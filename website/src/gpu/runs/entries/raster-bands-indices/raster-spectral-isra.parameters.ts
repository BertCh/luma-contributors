// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 24, step: 1, default: 10},
  {id: 'tolerance', label: 'tolerance', min: 0.01, max: 1, step: 0.01, default: 0.03}
];
