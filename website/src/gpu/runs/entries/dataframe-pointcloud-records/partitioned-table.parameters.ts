// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GpuSceneParameter} from '../../../types';

export const parameters: GpuSceneParameter[] = [
  {id: 'batchSize', label: 'batchSize', min: 1, max: 4, step: 1, default: 2},
  {id: 'bbox', label: 'bbox', min: 6, max: 24, step: 1, default: 12, unit: 'east'}
];
