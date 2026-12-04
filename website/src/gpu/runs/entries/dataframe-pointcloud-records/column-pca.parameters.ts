// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'componentCount', label: 'componentCount', min: 1, max: 4, step: 1, default: 2},
  {id: 'maximumIterations', label: 'maximumIterations', min: 0, max: 32, step: 1, default: 24}
];
