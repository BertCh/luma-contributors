// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'lagOffset', label: 'lagOffset', min: 0, max: 4, step: 1, default: 1, unit: 'rows'},
  {id: 'leadOffset', label: 'leadOffset', min: 0, max: 4, step: 1, default: 1, unit: 'rows'}
];
