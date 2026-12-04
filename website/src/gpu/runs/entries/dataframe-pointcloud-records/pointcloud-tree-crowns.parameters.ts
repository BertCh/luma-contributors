// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'minimumHeight', label: 'minimumHeight', min: 1, max: 14, step: 0.5, default: 2, unit: 'm'},
  {id: 'radius', label: 'radius', min: 0.75, max: 4, step: 0.25, default: 1.25, unit: 'm'}
];
