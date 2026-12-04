// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'sampleCount', label: 'sampleCount', min: 64, max: 768, step: 32, default: 256},
  {id: 'seed', label: 'seed', min: 1, max: 225, step: 1, default: 113},
  {id: 'sampleIdOffset', label: 'sampleIdOffset', min: 0, max: 256, step: 1, default: 128}
];
