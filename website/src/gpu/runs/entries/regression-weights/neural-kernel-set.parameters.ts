// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'offsets', label: 'offsets', min: -6, max: 6, step: 0.25, default: 0, unit: 'px'},
  {id: 'modulation', label: 'modulation', min: 0.2, max: 1.4, step: 0.05, default: 1}
];
