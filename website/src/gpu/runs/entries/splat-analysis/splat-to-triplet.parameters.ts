// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'scene.scales.x', label: 'X scale', min: 0.2, max: 1, step: 0.05, default: 0.75, unit: 'm'},
  {id: 'scene.scales.y', label: 'Y scale', min: 0.2, max: 1, step: 0.05, default: 0.55, unit: 'm'}
];
