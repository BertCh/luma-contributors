// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'sampleCount', label: 'sampleCount', min: 4, max: 16, step: 1, default: 8},
  {id: 'domainArea', label: 'domainArea', min: 0.02, max: 1.22, step: 0.04, default: 0.42}
];
