// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumIterations', label: 'maximumIterations', min: 4, max: 32, step: 4, default: 24},
  {id: 'batchSize', label: 'batchSize', min: 12, max: 96, step: 12, default: 96}
];
