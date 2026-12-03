// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'lowThreshold', label: 'lowThreshold', min: 0.35, max: 0.66, step: 0.01, default: 0.44},
  {id: 'highThreshold', label: 'highThreshold', min: 0.71, max: 0.97, step: 0.01, default: 0.76}
];
