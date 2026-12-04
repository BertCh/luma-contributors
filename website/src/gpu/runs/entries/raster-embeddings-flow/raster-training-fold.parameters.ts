// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'heldOutFold', label: 'heldOutFold', min: 0, max: 2, step: 1, default: 0},
  {id: 'samplesPerClass', label: 'samplesPerClass', min: 1, max: 12, step: 1, default: 5}
];
