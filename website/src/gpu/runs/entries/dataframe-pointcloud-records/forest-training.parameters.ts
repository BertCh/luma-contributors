// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'maximumDepth', label: 'maximumDepth', min: 0, max: 4, step: 1, default: 3},
  {id: 'bootstrapRowCount', label: 'bootstrapRowCount', min: 4, max: 96, step: 4, default: 64}
];
