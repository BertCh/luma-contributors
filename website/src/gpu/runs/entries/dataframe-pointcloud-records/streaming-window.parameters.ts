// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'start', label: 'start', min: 0, max: 12, step: 1, default: 5, unit: 'h'},
  {id: 'end', label: 'end', min: 12, max: 23, step: 1, default: 18, unit: 'h'}
];
