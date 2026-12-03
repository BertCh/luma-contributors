// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'scale', label: 'scale', min: 0.05, max: 0.9, step: 0.05, default: 0.25},
  {id: 'longScale', label: 'longScale', min: 1, max: 5, step: 0.25, default: 1.5}
];
