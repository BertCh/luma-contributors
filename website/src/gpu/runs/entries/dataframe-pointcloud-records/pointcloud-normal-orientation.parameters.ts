// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'capacity', label: 'capacity', min: 1, max: 2, step: 1, default: 2},
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 4, step: 1, default: 4}
];
