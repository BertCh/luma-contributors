// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'depthSigmaSlope', label: 'depthSigmaSlope', min: 0, max: 0.16, step: 0.01, default: 0},
  {id: 'depthResolution', label: 'depthResolution', min: 0, max: 16, step: 1, default: 0, unit: 'm'}
];
