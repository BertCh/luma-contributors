// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'baseSampleCount', label: 'baseSampleCount', min: 128, max: 768, step: 128, default: 512},
  {id: 'resampleCount', label: 'resampleCount', min: 8, max: 64, step: 8, default: 32}
];
