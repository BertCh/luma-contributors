// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'codebookCount', label: 'codebookCount', min: 3, max: 6, step: 1, default: 4},
  {id: 'codebook', label: 'codebook', min: -180, max: 180, step: 5, default: 25, unit: '°'}
];
